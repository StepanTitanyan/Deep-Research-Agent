"""Single-shot RAG baseline: one search with the question, read the top-k docs, answer once."""
from __future__ import annotations

from .. import prompts
from ..tools import ToolClient, docs_in, sentences_in
from .common import Trace, final_from_args, parse_json


def run_rag(question: str, llm, tools: ToolClient, sys_cfg: dict, trace: Trace, sample_key: str,
            crosslingual: bool = False) -> tuple[dict, dict]:
    k = int(sys_cfg.get("rag_k", 5))
    res, lat = tools.call("search", {"query": question, "k": k})
    docs = docs_in("search", res)
    trace.add_tool("rag", "search", {"query": question, "k": k}, lat, True, docs)
    seen: dict[str, str] = {}
    lines = []
    for d in docs:
        doc, lat = tools.call("open_document", {"doc_id": d})
        trace.add_tool("rag", "open_document", {"doc_id": d}, lat, "error" not in doc, [d])
        for sid, text in sentences_in("open_document", doc).items():
            seen[sid] = text
            lines.append(f"[{sid}] {text}")
    system = prompts.RAG_SYSTEM + (prompts.CROSSLING_NOTE if crosslingual else "")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": prompts.RAG_USER.format(question=question, context="\n".join(lines))}]
    resp = llm.chat(messages, json_mode=True, sample_key=f"{sample_key}|rag", tag="rag")
    trace.add_llm("rag", resp)
    obj = parse_json(resp.content, require="answer")
    if obj:
        final, stop = final_from_args(obj), "final_answer"
    else:
        final, stop = {"answer": (resp.content or "").strip().split("\n")[0][:200], "justification": "",
                       "citations": []}, "no_final_answer"
    state = {"retrieved_docs": docs, "opened_docs": docs, "queries": [question], "seen_sentences": sorted(seen),
             "tool_calls_used": 1 + len(docs), "llm_steps": 1, "format_errors": int(obj is None), "tool_errors": 0}
    return {**final, "stop_reason": stop, "tool_calls_used": 1 + len(docs)}, {"state": state, "seen": seen}
