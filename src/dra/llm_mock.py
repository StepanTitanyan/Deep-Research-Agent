"""Deterministic heuristic stand-in for an LLM (provider: mock).

Used only for offline tests and smoke runs of the whole pipeline (MCP tools, agent loop,
verifier, metrics, analysis, report) without an API key. Its answers are crude keyword
heuristics: numbers it produces say nothing about any real model.
"""
from __future__ import annotations

import json
import re

from .llm import LLMResponse

_YN = re.compile(r"^(were|was|is|are|did|do|does|has|have|can|could)\b", re.I)
_CAP = re.compile(r"\b([A-Z][\w'’-]+(?:\s+(?:of\s+|the\s+)?[A-Z][\w'’-]+)*)")
_SENT = re.compile(r"^\s*\[([^\]]+#\d+)\]\s*(.+)$", re.M)
_TOK = re.compile(r"\w+")
_STOP = set("the a an of in on at to for by with and or is was were be which what who whom where when how did do does "
            "film born first this that from as its his her their".split())


def _toks(s: str) -> set[str]:
    return {t for t in _TOK.findall(s.lower()) if t not in _STOP}


def _question(messages) -> str:
    for m in messages:
        if m["role"] == "user" and m["content"].startswith("Question:"):
            return m["content"].split("Question:", 1)[1].split("\n")[0].strip()
    return ""


def _observations(messages) -> list[str]:
    return [m["content"] for m in messages
            if m["role"] == "tool" or (m["role"] == "user" and m["content"].startswith("Observation:"))]


def _guess(question: str, sentences: list[tuple[str, str]]) -> tuple[str, list[str]]:
    q = _toks(question)
    ranked = sorted(sentences, key=lambda s: -len(q & _toks(s[1])))
    cits = [sid for sid, _ in ranked[:2]]
    if _YN.match(question):
        return "yes", cits
    for _, text in ranked[:4] + ranked[4:]:
        for span in _CAP.findall(text):
            if not (_toks(span) & q) and len(span) > 2:
                return span, cits
    return (ranked[0][1].split()[0] if ranked else "unknown"), cits


def _resp(content: str = "", tool_calls=None, prompt: str = "") -> LLMResponse:
    out = content + json.dumps(tool_calls or [])
    return LLMResponse(content=content, tool_calls=tool_calls or [], prompt_tokens=len(prompt) // 4,
                       completion_tokens=max(1, len(out) // 4), latency_s=0.0, model="mock")


def mock_chat(req: dict, tag: str) -> LLMResponse:
    msgs = req["messages"]
    prompt = json.dumps(msgs)
    if tag == "agent":
        return _agent(req, prompt)
    user = msgs[-1]["content"]
    if tag == "rag":
        sents = _SENT.findall(user)
        ans, cits = _guess(_question(msgs) or user.split("\n")[0], sents)
        return _resp(json.dumps({"answer": ans, "justification": " ".join(t for s, t in sents if s in cits),
                                 "citations": cits}), prompt=prompt)
    if tag == "closed_book":
        return _resp(json.dumps({"answer": "unknown", "justification": ""}), prompt=prompt)
    if tag == "verify_decompose":
        ans = re.search(r"^Answer:\s*(.*)$", user, re.M).group(1)
        just = re.search(r"^Justification:\s*(.*)$", user, re.M).group(1)
        claims = [c.strip() for c in re.split(r"(?<=\.)\s+", just) if c.strip() and c.strip() != "(none)"]
        return _resp(json.dumps({"claims": claims + [f"The answer is {ans}."]}), prompt=prompt)
    if tag == "verify_judge":
        ev = _SENT.findall(user.split("Claims:")[0])
        claims = re.findall(r"^(\d+)\.\s*(.+)$", user.split("Claims:")[1], re.M)
        verdicts = []
        for n, claim in claims:
            ct = _toks(claim)
            best = max(ev, key=lambda s: len(ct & _toks(s[1])), default=None)
            overlap = len(ct & _toks(best[1])) / max(1, len(ct)) if best else 0.0
            sup = overlap >= 0.5
            verdicts.append({"claim": int(n), "label": "SUPPORTED" if sup else "NOT_ENOUGH_INFO",
                             "evidence": [best[0]] if (best and sup) else [],
                             "support_probability": round(0.5 + overlap / 2 if sup else overlap / 2, 3)})
        return _resp(json.dumps({"verdicts": verdicts}), prompt=prompt)
    if tag == "translate":
        return _resp("[hy-mock] " + user, prompt=prompt)
    return _resp("{}", prompt=prompt)


def _agent(req: dict, prompt: str) -> LLMResponse:
    msgs = req["messages"]
    react = "Observation:" in msgs[0]["content"]
    tool_names = {t["function"]["name"] for t in req.get("tools", [])} if not react else {"search", "open_document"}
    q = _question(msgs)
    obs = _observations(msgs)
    doc_ids = re.findall(r"doc_id: (.+)", obs[0]) if obs else []
    final_only = (not react and tool_names == {"final_answer"}) or "budget exhausted" in msgs[-1]["content"].lower()
    if not obs and not final_only:
        name, args = "search", {"query": q}
    elif len(obs) == 1 and doc_ids and not final_only:
        name, args = "open_document", {"doc_id": doc_ids[0]}
    elif len(obs) == 2 and len(doc_ids) > 1 and not final_only:
        name, args = "open_document", {"doc_id": doc_ids[1]}
    else:
        sents = [s for o in obs for s in _SENT.findall(o)]
        ans, cits = _guess(q, sents)
        just = " ".join(t for s, t in sents if s in cits)
        name, args = "final_answer", {"answer": ans, "justification": just, "citations": cits}
    if react:
        return _resp(json.dumps({"tool": name, "arguments": args}), prompt=prompt)
    return _resp("", [{"id": f"call_{len(obs)}", "name": name, "arguments": json.dumps(args)}], prompt=prompt)
