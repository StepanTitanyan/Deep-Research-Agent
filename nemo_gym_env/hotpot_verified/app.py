# NeMo Gym resources server for Project A ("hotpot_verified").
#
# Tools  : POST /search, POST /open_document  (same retrieval as the MCP server, from dra.retrieval)
# Verify : strict answer match (NeMo Gym's own HotpotQA scorer) + citation precision/recall
#          against HotpotQA gold supporting sentences.
# reward = is_correct_strict                       (citation_weight = 0, default)
#        = is_correct_strict * ((1-w) + w * citation_precision)   (citation_weight = w > 0, e.g. for RL)
#
# Written against nemo-gym==0.7.0. Copy this folder into a NeMo Gym checkout's resources_servers/
# (see README.md). DRA_ROOT must point at the project repo so `dra` can be imported.
from __future__ import annotations

import os
import sys
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict

from nemo_gym.base_resources_server import (
    BaseResourcesServerConfig,
    BaseRunRequest,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)

_ROOT = os.environ.get("DRA_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if os.path.join(_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "src"))

from dra.agents.common import normalize_citations, parse_json  # noqa: E402
from dra.eval.hotpot_scoring import answer_exact_match, answer_f1_score, is_correct_strict, normalize_gt  # noqa: E402


class HotpotVerifiedConfig(BaseResourcesServerConfig):
    name: str = "hotpot_verified"
    corpus_path: str = os.path.join(_ROOT, "data/processed/corpus.jsonl")
    index_dir: str = os.path.join(_ROOT, "data/index")
    retriever: str = "hybrid"
    dense_backend: str = "sentence-transformers"
    dense_model: str = "BAAI/bge-small-en-v1.5"
    dense_query_prefix: str = "Represent this sentence for searching relevant passages: "
    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_pool: int = 30
    k: int = 5
    snippet_sentences: int = 2
    citation_weight: float = 0.0


class SearchRequest(BaseModel):
    query: str
    k: Optional[int] = None


class OpenDocumentRequest(BaseModel):
    doc_id: str


class ToolTextResponse(BaseModel):
    text: str
    doc_ids: List[str] = []


class HotpotVerifiedRunRequest(BaseRunRequest):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    supporting_facts: List[List[Any]] = []


class HotpotVerifiedVerifyRequest(HotpotVerifiedRunRequest, BaseVerifyRequest):
    pass


class HotpotVerifiedVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")
    expected_answer: str
    extracted_answer: Optional[str]
    is_correct_strict: float
    answer_em: float
    answer_f1: float
    citation_precision: float
    citation_recall: float
    n_citations: int
    n_tool_calls: int


def score_output(text: str, n_tool_calls: int, expected: str, supporting_facts, w: float = 0.0) -> dict:
    """Pure scoring function (unit-tested without a Gym server)."""
    obj = parse_json(text, require="answer") or {}
    pred = str(obj.get("answer", "")).strip()
    cits = normalize_citations(obj.get("citations", []))
    gold = {f"{t}#{int(s)}" for t, s in supporting_facts or []}
    hit = len([c for c in cits if c in gold])
    prec = hit / len(cits) if cits else 0.0
    rec = hit / len(gold) if gold else 0.0
    correct = float(bool(pred) and is_correct_strict(normalize_gt(expected)["alternatives"], pred))
    return {
        "extracted_answer": pred or None, "is_correct_strict": correct,
        "answer_em": answer_exact_match(pred, expected) if pred else 0.0,
        "answer_f1": answer_f1_score(pred, expected)[0] if pred else 0.0,
        "citation_precision": prec, "citation_recall": rec, "n_citations": len(cits),
        "n_tool_calls": n_tool_calls, "reward": correct * ((1 - w) + w * prec),
    }


class HotpotVerifiedResourcesServer(SimpleResourcesServer):
    ray_enabled = False
    config: HotpotVerifiedConfig
    _retriever: Any = None

    def _r(self):
        if self._retriever is None:
            from dra.retrieval import Corpus, Retriever
            object.__setattr__(self, "_retriever", Retriever(Corpus.load(self.config.corpus_path), self.config.model_dump()))
        return self._retriever

    def setup_webserver(self):
        app = super().setup_webserver()
        app.post("/search")(self.search)
        app.post("/open_document")(self.open_document)
        return app

    async def search(self, body: SearchRequest) -> ToolTextResponse:
        from dra.formatting import format_search
        k = max(1, min(int(body.k or self.config.k), 10))
        hits = self._r().search(body.query, k)
        return ToolTextResponse(text=format_search({"query": body.query, "results": hits}),
                                doc_ids=[h["doc_id"] for h in hits])

    async def open_document(self, body: OpenDocumentRequest) -> ToolTextResponse:
        from dra.formatting import format_document
        doc = self._r().open_document(body.doc_id)
        if doc is None:
            return ToolTextResponse(text=f"ERROR: no document with doc_id '{body.doc_id}'.")
        return ToolTextResponse(text=format_document(doc), doc_ids=[doc["doc_id"]])

    async def verify(self, body: HotpotVerifiedVerifyRequest) -> HotpotVerifiedVerifyResponse:
        parts, n_calls = [], 0
        for item in body.response.output:
            if item.type == "function_call":
                n_calls += 1
            elif item.type == "message":
                parts.extend(c.text for c in item.content if c.type == "output_text")
        s = score_output("".join(parts), n_calls, body.expected_answer, body.supporting_facts,
                         self.config.citation_weight)
        return HotpotVerifiedVerifyResponse(**body.model_dump(), **s)


if __name__ == "__main__":
    HotpotVerifiedResourcesServer.run_webserver()
