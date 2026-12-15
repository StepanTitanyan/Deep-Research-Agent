"""Shared helpers: cost/trajectory trace, robust JSON parsing, citation normalisation."""
from __future__ import annotations

import json
import re
import time
from typing import Any


class Trace:
    """Per-question log of every LLM and tool call, with cost counters."""

    def __init__(self):
        self.events: list[dict] = []
        self.llm_calls = 0
        self.cached_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_latency_s = 0.0
        self.tool_calls = 0
        self.tool_latency_s = 0.0
        self.t0 = time.monotonic()
        self.by_stage: dict[str, dict] = {}

    def add_llm(self, tag: str, resp) -> None:
        self.llm_calls += 1
        self.cached_calls += int(resp.cached)
        self.prompt_tokens += resp.prompt_tokens
        self.completion_tokens += resp.completion_tokens
        self.llm_latency_s += resp.latency_s
        st = self.by_stage.setdefault(tag, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
        st["calls"] += 1
        st["prompt_tokens"] += resp.prompt_tokens
        st["completion_tokens"] += resp.completion_tokens
        self.events.append({"type": "llm", "tag": tag, "content": (resp.content or "")[:2000],
                            "tool_calls": resp.tool_calls, "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens, "cached": resp.cached,
                            "finish_reason": resp.finish_reason})

    def add_tool(self, stage: str, name: str, args: dict, latency: float, ok: bool, docs: list[str]) -> None:
        self.tool_calls += 1
        self.tool_latency_s += latency
        self.events.append({"type": "tool", "stage": stage, "name": name, "args": args, "ok": ok, "docs": docs})

    def note(self, **kw) -> None:
        self.events.append({"type": "note", **kw})

    def summary(self) -> dict:
        return {
            "llm_calls": self.llm_calls, "cached_calls": self.cached_calls,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_latency_s": round(self.llm_latency_s, 3), "tool_calls": self.tool_calls,
            "tool_latency_s": round(self.tool_latency_s, 3),
            # wall clock if nothing were cached: model latency (stored with the cache) + tool time
            "est_wall_s": round(self.llm_latency_s + self.tool_latency_s, 3),
            "by_stage": self.by_stage,
        }


# ----------------------------------------------------------------------------- JSON
def _json_candidates(text: str) -> list[str]:
    """Balanced {...} substrings, outermost first, in order of appearance."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start:i + 1])
    return out


def parse_json(text: str | None, require: str | None = None) -> dict | None:
    """Parse the last JSON object in `text` (optionally one containing key `require`).
    Tolerates code fences, <think> blocks and trailing commas."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    for cand in reversed(_json_candidates(text)):
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and (require is None or require in obj):
                return obj
    return None


def parse_args(arguments: Any) -> dict | None:
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        obj = json.loads(arguments)
        return obj if isinstance(obj, dict) else None
    except (json.JSONDecodeError, TypeError):
        return parse_json(str(arguments))


def parse_text_actions(content: str) -> list[dict]:
    """Tool calls written as JSON in the message text (ReAct mode, or models whose
    native tool calls the endpoint failed to parse, e.g. <tool_call>{...}</tool_call>)."""
    actions = []
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S)
    for cand in _json_candidates(content):
        try:
            obj = json.loads(re.sub(r",\s*([}\]])", r"\1", cand))
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name") or obj.get("function") or obj.get("action")
        if isinstance(name, dict):
            name = name.get("name")
        args = obj.get("arguments", obj.get("args", obj.get("parameters", obj.get("action_input", {}))))
        if isinstance(name, str):
            actions.append({"id": f"text_{len(actions)}", "name": name, "arguments": args})
        elif "answer" in obj:  # bare final answer object
            actions.append({"id": "text_final", "name": "final_answer", "arguments": obj})
    return actions[:1] if actions else []   # one action per turn in text mode


# ----------------------------------------------------------------------------- citations
_CIT = re.compile(r"^\[?\s*(.+?)\s*[#,:]\s*(?:sent(?:ence)?\s*)?(\d+)\s*\]?$", re.I)


def normalize_citations(cits: Any) -> list[str]:
    if isinstance(cits, str):
        cits = re.findall(r"\[([^\]]+#\d+)\]", cits) or [c for c in re.split(r"[;\n]", cits)]
    out = []
    for c in cits or []:
        if isinstance(c, dict):
            c = c.get("id") or f"{c.get('title', '')}#{c.get('sentence', c.get('sent_id', ''))}"
        c = str(c).strip().strip("'\"")
        if c.startswith("(") and c.endswith(")"):  # "(Title#0)"; "(500) Days of Summer#1" stays as it is
            c = c[1:-1].strip()
        m = _CIT.match(c)
        if m:
            c = f"{m.group(1).strip()}#{int(m.group(2))}"
        if c and c not in out:
            out.append(c)
    return out


_QUALIFIER = re.compile(r"\s*\([^()]*\)(?=#\d+$)")  # the "(1945 film)" in "Kiss and Tell (1945 film)#0"


def match_ids(citations: list[str], known) -> list[str]:
    """Map citations onto the known sentence ids, ignoring letter case. Models often leave out the
    bracketed part of a title ("Kiss and Tell#0"); that is accepted when only one known id fits."""
    lookup = {k.lower(): k for k in known}
    short: dict[str, set] = {}
    for k in known:
        short.setdefault(_QUALIFIER.sub("", k).lower(), set()).add(k)
    for alias, ids in short.items():
        if len(ids) == 1:
            lookup.setdefault(alias, next(iter(ids)))
    out: list[str] = []
    for c in citations:
        c = lookup.get(c.lower(), c)
        if c not in out:
            out.append(c)
    return out


_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')


def salvage_answer(text: str | None) -> str:
    """Answer from a reply that is not valid JSON (for example one cut off by max_tokens)."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    m = _ANSWER_FIELD.search(text)
    if m:
        try:
            return json.loads(f'"{m.group(1)}"').strip()
        except json.JSONDecodeError:
            return m.group(1).strip()
    lines = [x.strip() for x in text.split("\n") if x.strip() and x.strip()[0] not in "{}`["]
    return lines[0][:200] if lines else ""


def final_from_args(args: dict | None) -> dict:
    args = args or {}
    ans = args.get("answer")
    if isinstance(ans, list) and len(ans) == 1:
        ans = ans[0]
    if ans is None:
        ans = ""
    elif isinstance(ans, bool):  # yes/no questions are sometimes answered with true/false
        ans = "yes" if ans else "no"
    elif isinstance(ans, (list, dict)):
        ans = json.dumps(ans, ensure_ascii=False)
    return {
        "answer": str(ans).strip(),
        "justification": str(args.get("justification", "") or "").strip(),
        "citations": normalize_citations(args.get("citations", [])),
    }
