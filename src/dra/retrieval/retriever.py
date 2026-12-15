"""BM25 / dense / hybrid (RRF) retrieval with optional cross-encoder reranking."""
from __future__ import annotations

import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from ..data import fingerprint, read_jsonl
from .dense import load_encoder, make_encoder, resolve_device

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOP = set("""a an the of in on at to for from by with and or but is are was were be been being as that this
these those it its which who whom whose what when where why how did do does done has have had not no yes than
then there their they he she his her him we you your i me my our us also into over under about after before""".split())


def simple_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def doc_text(doc: dict) -> str:
    return doc["title"] + ". " + " ".join(doc["sentences"])


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()


class Corpus:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.idx = {d["doc_id"]: i for i, d in enumerate(docs)}
        self._low = {}
        for i, d in enumerate(docs):
            self._low.setdefault(d["doc_id"].lower().strip(), i)

    @classmethod
    def load(cls, path: str | Path) -> "Corpus":
        return cls(read_jsonl(path))

    def get(self, doc_id: str) -> dict | None:
        doc_id = (doc_id or "").strip()
        if "#" in doc_id and doc_id not in self.idx:   # model passed a sentence id
            doc_id = doc_id.rsplit("#", 1)[0]
        i = self.idx.get(doc_id)
        if i is None:  # tolerate case / whitespace differences from the model
            i = self._low.get(doc_id.lower())
        return None if i is None else self.docs[i]

    def __len__(self) -> int:
        return len(self.docs)


def dense_dir(index_dir: Path, cfg: dict) -> Path:
    backend = cfg.get("dense_backend", "sentence-transformers")
    name = "lsa" if backend == "lsa" else _slug(cfg["dense_model"])
    return index_dir / f"dense-{name}"


# ----------------------------------------------------------------------------- build
def build_index(corpus_path: str | Path, cfg: dict, which: tuple[str, ...] = ("bm25", "dense")) -> None:
    import bm25s
    import Stemmer

    index_dir = Path(cfg["index_dir"])
    index_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus.load(corpus_path)
    texts = [doc_text(d) for d in corpus.docs]
    fp = fingerprint(corpus.docs)
    built = _read_meta(index_dir).get("components", {})
    t0 = time.time()
    if "bm25" in which:
        stem = Stemmer.Stemmer("english")
        bm = bm25s.BM25()
        bm.index(bm25s.tokenize(texts, stopwords="en", stemmer=stem, show_progress=False), show_progress=False)
        bm.save(str(index_dir / "bm25"), show_progress=False)
        # document frequencies for snippet (sentence) scoring
        df = Counter()
        for t in texts:
            df.update(set(simple_tokens(t)))
        with open(index_dir / "df.json", "w", encoding="utf-8") as f:
            json.dump({"n_docs": len(texts), "df": df}, f)
        built["bm25"] = fp
        print(f"[index] bm25 over {len(texts)} docs in {time.time() - t0:.1f}s")
    if "dense" in which:
        t1 = time.time()
        enc = make_encoder(cfg)
        enc.fit(texts)
        emb = enc.encode_docs(texts)
        out = dense_dir(index_dir, cfg)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "emb.npy", emb)
        enc.save(out)
        built[out.name] = fp
        print(f"[index] dense ({out.name}) {emb.shape} in {time.time() - t1:.1f}s")
    with open(index_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"n_docs": len(corpus), "corpus_path": str(corpus_path), "corpus_fingerprint": fp,
                   "components": built, "built": time.strftime("%Y-%m-%d %H:%M:%S")}, f)


def _read_meta(index_dir: Path) -> dict:
    path = index_dir / "meta.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------- search
class Retriever:
    """Loads whatever the config needs, lazily."""

    def __init__(self, corpus: Corpus, cfg: dict):
        self.corpus = corpus
        self.cfg = cfg
        self.index_dir = Path(cfg["index_dir"])
        self._bm25 = None
        self._stem = None
        self._enc = None
        self._emb = None
        self._ce = None
        self._lock = threading.RLock()  # MCP may run tool calls concurrently in threads
        with open(self.index_dir / "df.json", encoding="utf-8") as f:
            d = json.load(f)
        self._n = d["n_docs"]
        self._df = d["df"]
        self._built = _read_meta(self.index_dir).get("components", {})
        self._fp = fingerprint(corpus.docs)

    def _check_fresh(self, component: str) -> None:
        """An index built from another corpus would silently return the wrong documents."""
        if self._built.get(component, self._fp) != self._fp:
            raise RuntimeError(f"the '{component}' index in {self.index_dir} was built from a different "
                               f"corpus: run `dra index` again")

    def validate(self) -> None:
        """Fail at start-up, not in the middle of a run."""
        retriever = self.cfg.get("retriever", "hybrid")
        if retriever in ("bm25", "hybrid"):
            self._check_fresh("bm25")
        if retriever in ("dense", "hybrid"):
            self._check_fresh(dense_dir(self.index_dir, self.cfg).name)

    # -- components ---------------------------------------------------------------
    def _bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        import bm25s
        import Stemmer
        with self._lock:
            if self._bm25 is None:
                self._check_fresh("bm25")
                self._stem = Stemmer.Stemmer("english")
                self._bm25 = bm25s.BM25.load(str(self.index_dir / "bm25"), show_progress=False)
        with self._lock:  # PyStemmer objects are not thread-safe
            q = bm25s.tokenize([query], stopwords="en", stemmer=self._stem, return_ids=False, show_progress=False)
            if not q or not q[0]:
                return []
            n = min(n, len(self.corpus))
            docs, scores = self._bm25.retrieve(q, k=n, show_progress=False, n_threads=1)
        return [(int(i), float(s)) for i, s in zip(docs[0], scores[0]) if s > 0]

    def _dense_search(self, query: str, n: int) -> list[tuple[int, float]]:
        with self._lock:
            if self._emb is None:
                d = dense_dir(self.index_dir, self.cfg)
                self._check_fresh(d.name)
                self._enc = load_encoder(d, self.cfg)
                emb = np.load(d / "emb.npy")
                if len(emb) != len(self.corpus):
                    raise RuntimeError(f"dense index has {len(emb)} rows but the corpus has "
                                       f"{len(self.corpus)} documents: run `dra index` again")
                self._emb = emb
            q = self._enc.encode_queries([query])[0]
        sims = self._emb @ q
        n = min(n, len(sims))
        top = np.argpartition(-sims, n - 1)[:n]
        top = top[np.argsort(-sims[top])]
        return [(int(i), float(sims[i])) for i in top]

    @staticmethod
    def _rrf(lists: list[list[tuple[int, float]]], k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for lst in lists:
            for rank, (i, _) in enumerate(lst):
                scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: -x[1])

    def _rerank(self, query: str, cands: list[tuple[int, float]]) -> list[tuple[int, float]]:
        if not cands:
            return cands
        if self.cfg.get("reranker_backend", "cross-encoder") == "lexical":  # offline tests only
            scored = [(i, self._idf_overlap(query, doc_text(self.corpus.docs[i]))) for i, _ in cands]
            return sorted(scored, key=lambda x: -x[1])
        pairs = [(query, doc_text(self.corpus.docs[i])[:2000]) for i, _ in cands]
        with self._lock:
            if self._ce is None:
                from sentence_transformers import CrossEncoder
                self._ce = CrossEncoder(self.cfg["reranker_model"], max_length=512,
                                        device=resolve_device(self.cfg.get("device", "auto")))
            scores = self._ce.predict(pairs, show_progress_bar=False)
        return sorted(((i, float(s)) for (i, _), s in zip(cands, scores)), key=lambda x: -x[1])

    # -- public ---------------------------------------------------------------------
    def search_ids(self, query: str, k: int | None = None, retriever: str | None = None,
                   rerank: bool | None = None) -> list[tuple[int, float]]:
        k = k or self.cfg.get("k", 5)
        retriever = retriever or self.cfg.get("retriever", "hybrid")
        rerank = self.cfg.get("rerank", False) if rerank is None else rerank
        pool = max(k, self.cfg.get("rerank_pool", 30) if rerank else k)
        if retriever == "bm25":
            cands = self._bm25_search(query, pool)
        elif retriever == "dense":
            cands = self._dense_search(query, pool)
        elif retriever == "hybrid":
            depth = max(pool, 50)
            cands = self._rrf([self._bm25_search(query, depth), self._dense_search(query, depth)],
                              self.cfg.get("rrf_k", 60))[:pool]
        else:
            raise ValueError(f"unknown retriever {retriever}")
        if rerank:
            cands = self._rerank(query, cands)
        return cands[:k]

    def _idf_overlap(self, query: str, text: str) -> float:
        q, toks = set(simple_tokens(query)), set(simple_tokens(text))
        return sum(math.log(1 + self._n / (1 + self._df.get(t, 0))) for t in q & toks)

    def best_sentences(self, query: str, doc: dict, n: int) -> list[int]:
        ranked = sorted(range(len(doc["sentences"])),
                        key=lambda j: (-self._idf_overlap(query, doc["sentences"][j]), j))
        return sorted(ranked[:n])

    def search(self, query: str, k: int | None = None) -> list[dict]:
        hits = []
        for rank, (i, s) in enumerate(self.search_ids(query, k)):
            doc = self.corpus.docs[i]
            sids = self.best_sentences(query, doc, self.cfg.get("snippet_sentences", 2))
            hits.append({
                "rank": rank + 1, "doc_id": doc["doc_id"], "title": doc["title"], "score": round(s, 4),
                "snippet": [{"id": f"{doc['doc_id']}#{j}", "text": doc["sentences"][j]} for j in sids],
            })
        return hits

    def open_document(self, doc_id: str) -> dict | None:
        doc = self.corpus.get(doc_id)
        if doc is None:
            return None
        return {"doc_id": doc["doc_id"], "title": doc["title"],
                "sentences": [{"id": f"{doc['doc_id']}#{j}", "text": s} for j, s in enumerate(doc["sentences"])]}
