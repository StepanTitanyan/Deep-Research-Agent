"""Export the evaluation questions as a NeMo Gym task JSONL (Responses-API format)."""
from __future__ import annotations

import json
from pathlib import Path

from .data import read_jsonl

GYM_SYSTEM = """You are a careful research agent. You answer multi-hop questions using ONLY a collection of \
Wikipedia paragraphs, through two tools:
- search(query, k): documents (doc_id = title) with their best-matching sentences.
- open_document(doc_id): every sentence of one document, each with a citation id like "Title#2".
Search one entity or fact at a time; for comparison questions look up both entities; you have about \
{budget} tool calls.
When you are done, reply WITHOUT calling a tool, with only this JSON object:
{{"answer": "<shortest possible answer: entity, date, number or yes/no>", \
"justification": "<1-3 sentences>", "citations": ["Title#2", "..."]}}"""

TOOLS = [
    {"type": "function", "name": "search", "strict": False,
     "description": "Search the Wikipedia collection; returns up to k documents with best-matching sentences.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer"}},
                    "required": ["query"], "additionalProperties": False}},
    {"type": "function", "name": "open_document", "strict": False,
     "description": "Open a document by doc_id (exact title from search); returns all sentences with ids.",
     "parameters": {"type": "object", "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"], "additionalProperties": False}},
]


def export_tasks(cfg: dict, out: str | Path, agent_name: str = "hotpot_verified_simple_agent") -> Path:
    rows = read_jsonl(cfg["data"]["eval_path"])
    budget = cfg["system"].get("max_tool_calls", 8)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            task = {
                "responses_create_params": {
                    "input": [{"role": "developer", "content": GYM_SYSTEM.format(budget=budget)},
                              {"role": "user", "content": f"Question: {r['question']}"}],
                    "tools": TOOLS,
                    "temperature": cfg["llm"].get("temperature", 0.6),
                },
                "expected_answer": r["answer"], "supporting_facts": r["supporting_facts"],
                "question": r["question"], "id": r["id"], "type": r["type"],
                "agent_ref": {"type": "responses_api_agents", "name": agent_name},
            }
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    print(f"[gym-export] {len(rows)} tasks -> {out}")
    return out
