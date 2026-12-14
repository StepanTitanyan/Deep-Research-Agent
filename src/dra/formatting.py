"""Formatting of tool results for the LLM (no MCP dependency, reused by the NeMo Gym server)."""
from __future__ import annotations

import json


# ------------------------------------------------------------------------ formatting
def format_search(res: dict) -> str:
    if "error" in res:
        return f"ERROR: {res['error']}"
    lines = [f"Search results for: {res.get('query', '')!r}"]
    if not res.get("results"):
        lines.append("(no results — try different keywords)")
    for h in res.get("results", []):
        lines.append(f"{h['rank']}. doc_id: {h['doc_id']}")
        for s in h["snippet"]:
            lines.append(f"   [{s['id']}] {s['text']}")
    return "\n".join(lines)


def format_document(res: dict) -> str:
    if "error" in res:
        return f"ERROR: {res['error']}"
    lines = [f"Document: {res['title']}"]
    for s in res["sentences"]:
        lines.append(f"[{s['id']}] {s['text']}")
    return "\n".join(lines)


def format_tool_result(name: str, res: dict, max_chars: int = 4000) -> str:
    text = format_search(res) if name == "search" else format_document(res) if name == "open_document" else json.dumps(res)
    return text if len(text) <= max_chars else text[:max_chars] + "\n...[truncated]"


def sentences_in(name: str, res: dict) -> dict[str, str]:
    """All sentence ids (-> text) a tool result showed to the agent."""
    out: dict[str, str] = {}
    if not isinstance(res, dict) or "error" in res:
        return out
    if name == "search":
        for h in res.get("results", []):
            for s in h["snippet"]:
                out[s["id"]] = s["text"]
    elif name == "open_document":
        for s in res.get("sentences", []):
            out[s["id"]] = s["text"]
    return out


def docs_in(name: str, res: dict) -> list[str]:
    if not isinstance(res, dict) or "error" in res:
        return []
    if name == "search":
        return [h["doc_id"] for h in res.get("results", [])]
    if name == "open_document":
        return [res["doc_id"]]
    return []
