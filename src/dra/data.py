"""HotpotQA download + preparation of the evaluation set and the document corpus.

Corpus = Wikipedia paragraphs from the HotpotQA dev set (distractor setting). Each
paragraph is one document (doc_id = Wikipedia title); its sentences keep their
HotpotQA indices so citations can be scored against the gold `supporting_facts`.
By default the corpus pools the paragraphs of *all* 7,405 dev questions (~66k docs),
so the agent must find 2 gold paragraphs among tens of thousands, not among 10.
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

HOTPOT_URL = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
HF_DATASET = ("hotpotqa/hotpot_qa", "distractor", "validation")


def download(dest: str | Path) -> Path:
    dest = Path(dest)
    if dest.exists():
        print(f"[download] already present: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")  # a half-finished download must not look complete
    try:
        print(f"[download] {HOTPOT_URL}")
        with urllib.request.urlopen(HOTPOT_URL, timeout=30) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        load_hotpot(part)  # sanity check
        part.replace(dest)
        return dest
    except Exception as e:  # fall back to the Hugging Face mirror
        print(f"[download] CMU mirror failed ({e}); trying Hugging Face {HF_DATASET[0]}")
        part.unlink(missing_ok=True)
    from datasets import load_dataset  # optional dependency
    ds = load_dataset(HF_DATASET[0], HF_DATASET[1], split=HF_DATASET[2])
    rows = []
    for ex in ds:
        rows.append({
            "_id": ex["id"], "question": ex["question"], "answer": ex["answer"],
            "type": ex["type"], "level": ex["level"],
            "supporting_facts": [[t, int(s)] for t, s in zip(ex["supporting_facts"]["title"],
                                                            ex["supporting_facts"]["sent_id"])],
            "context": [[t, list(s)] for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])],
        })
    with open(part, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    part.replace(dest)
    return dest


def load_hotpot(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fingerprint(rows: list[dict], key: str = "doc_id") -> str:
    """Short hash of the ids in order. Tells whether an index or a result matches the data on disk."""
    h = hashlib.sha256()
    for r in rows:
        h.update(str(r[key]).encode("utf-8") + b"\n")
    return h.hexdigest()[:16]


def sample_eval(examples: list[dict], n: int, seed: int) -> list[dict]:
    """Stratified (by question type) seeded sample, preserving the dev-set type mix."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = {}
    for ex in examples:
        by_type.setdefault(ex["type"], []).append(ex)
    total = len(examples)
    out: list[dict] = []
    types = sorted(by_type)
    for i, t in enumerate(types):
        pool = sorted(by_type[t], key=lambda e: e["_id"])
        rng.shuffle(pool)
        take = n - len(out) if i == len(types) - 1 else round(n * len(pool) / total)
        out.extend(pool[:take])
    rng.shuffle(out)
    return out


def to_eval_row(ex: dict) -> dict:
    sf = [[t, int(s)] for t, s in ex["supporting_facts"]]
    return {
        "id": ex["_id"], "question": ex["question"], "answer": ex["answer"],
        "type": ex["type"], "level": ex.get("level", ""),
        "supporting_facts": sf,
        "gold_titles": sorted({t for t, _ in sf}),
    }


def build_corpus(examples: list[dict], eval_rows: list[dict], corpus_questions) -> list[dict]:
    eval_ids = {r["id"] for r in eval_rows}
    if corpus_questions in (None, "all"):
        pool = examples
    else:
        n = int(corpus_questions)
        pool = [e for e in examples if e["_id"] in eval_ids] + \
               [e for e in examples if e["_id"] not in eval_ids][: max(0, n - len(eval_ids))]
    docs: dict[str, dict] = {}
    for ex in pool:
        for title, sents in ex["context"]:
            if title not in docs:
                docs[title] = {"doc_id": title, "title": title, "sentences": [s.strip() for s in sents]}
    return list(docs.values())


def write_jsonl(rows, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(cfg: dict) -> tuple[list[dict], list[dict]]:
    d = cfg["data"]
    examples = load_hotpot(d["hotpot_path"])
    eval_rows = [to_eval_row(e) for e in sample_eval(examples, cfg["run"]["n_questions"], cfg["run"]["seed"])]
    corpus = build_corpus(examples, eval_rows, d.get("corpus_questions", "all"))
    write_jsonl(eval_rows, d["eval_path"])
    write_jsonl(corpus, d["corpus_path"])
    # every gold title must be in the corpus, otherwise the question is unanswerable
    titles = {doc["doc_id"] for doc in corpus}
    missing = sum(1 for r in eval_rows for t in r["gold_titles"] if t not in titles)
    print(f"[prepare] {len(eval_rows)} eval questions {dict(Counter(r['type'] for r in eval_rows))}; "
          f"{len(corpus)} corpus docs; missing gold docs: {missing}")
    return eval_rows, corpus
