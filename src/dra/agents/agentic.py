"""Agentic search loop: search -> read -> re-search until the model commits to an answer.

The loop is hand-written on purpose: the tool-call budget, the forced final answer and
the verifier feedback round are the objects of study, and every call must be logged and
costed. Tools are reached through MCP (see dra/tools.py).
"""
from __future__ import annotations

import json

from .. import prompts
from ..tools import ToolClient, docs_in, format_tool_result, sentences_in
from .common import Trace, final_from_args, parse_args, parse_json, parse_text_actions, salvage_answer


class AgentRun:
    """State of one agent episode; `continue_with()` supports the verifier's revise round."""

    def __init__(self, question: str, llm, tools: ToolClient, sys_cfg: dict, llm_cfg: dict,
                 trace: Trace, sample_key: str, crosslingual: bool = False):
        self.question = question
        self.llm = llm
        self.tools = tools
        self.sys_cfg = sys_cfg
        self.react = llm_cfg.get("tool_mode", "native") == "react"
        self.trace = trace
        self.sample_key = sample_key
        self.budget = int(sys_cfg.get("max_tool_calls", 8))
        self.used = 0
        self.steps = 0
        self.seen: dict[str, str] = {}          # sentence id -> text shown to the agent
        self.retrieved: list[str] = []          # doc ids in order of appearance (search)
        self.opened: list[str] = []
        self.queries: list[str] = []
        self.format_errors = 0
        self.tool_errors = 0
        system = prompts.AGENT_SYSTEM.format(budget=self.budget)
        if crosslingual:
            system += prompts.CROSSLING_NOTE
        if self.react:
            system += prompts.REACT_FORMAT
        self.messages: list[dict] = [{"role": "system", "content": system},
                                     {"role": "user", "content": f"Question: {question}"}]
        self.tool_specs = tools.tool_specs + [prompts.FINAL_ANSWER_TOOL]
        self.final_only = [prompts.FINAL_ANSWER_TOOL]

    # ------------------------------------------------------------------ helpers
    def _llm(self, tools):
        key = f"{self.sample_key}|step{self.steps}"
        if self.react:
            resp = self.llm.chat(self.messages, sample_key=key, tag="agent")
            actions = parse_text_actions(resp.content)
            self.messages.append({"role": "assistant", "content": resp.content or ""})
        else:
            resp = self.llm.chat(self.messages, tools=tools, sample_key=key, tag="agent")
            actions = [dict(tc) for tc in resp.tool_calls] or parse_text_actions(resp.content)
            if resp.tool_calls:
                self.messages.append(resp.assistant_message())
            else:
                self.messages.append({"role": "assistant", "content": resp.content or ""})
        self.steps += 1
        self.trace.add_llm("agent", resp)
        return resp, actions

    def _reply(self, action: dict, text: str) -> None:
        if self.react or str(action.get("id", "")).startswith("text_"):
            self.messages.append({"role": "user", "content": f"Observation: {text}"})
        else:
            self.messages.append({"role": "tool", "tool_call_id": action["id"], "content": text})

    def _exec(self, action: dict, args: dict) -> str:
        name = action["name"]
        if self.used >= self.budget:
            return prompts.BUDGET_EXHAUSTED
        self.used += 1
        if name == "search":
            call = {"query": str(args.get("query") or "")}
            try:  # a bad `k` from the model must not fail the tool call and abort the question
                call["k"] = int(args["k"])
            except (KeyError, TypeError, ValueError):
                pass
            args = call
            self.queries.append(args["query"])
        else:
            args = {"doc_id": str(args.get("doc_id") or args.get("title") or args.get("id") or "")}
        # A returned {"error": ...} (e.g. unknown doc_id) is shown to the model; a ToolError means the
        # tool server itself failed, which is an infrastructure error and aborts the question.
        res, lat = self.tools.call(name, args)
        ok = not (isinstance(res, dict) and "error" in res)
        if not ok:
            self.tool_errors += 1
        docs = docs_in(name, res)
        self.trace.add_tool("agent", name, args, lat, ok, docs)
        for d in docs:
            if name == "search" and d not in self.retrieved:
                self.retrieved.append(d)
            if name == "open_document" and d not in self.opened:
                self.opened.append(d)
        text = format_tool_result(name, res, int(self.sys_cfg.get("max_tool_output_chars", 4000)))
        # only sentences that survived truncation were actually shown to the model
        self.seen.update({sid: s for sid, s in sentences_in(name, res).items() if f"[{sid}]" in text})
        return text

    # ------------------------------------------------------------------ main loop
    def run(self, extra_budget: int = 0) -> dict:
        max_steps = int(self.sys_cfg.get("max_steps", 14))
        if extra_budget:  # revision round: exactly `extra_budget` more calls, however many were left
            self.budget = self.used + extra_budget
            max_steps = self.steps + extra_budget + 2
        stop_reason = "max_steps"
        while self.steps < max_steps:
            out_of_budget = self.used >= self.budget
            if out_of_budget and self.messages[-1].get("content") != prompts.BUDGET_EXHAUSTED:
                self.messages.append({"role": "user", "content": prompts.BUDGET_EXHAUSTED})
            resp, actions = self._llm(self.final_only if out_of_budget else self.tool_specs)
            if not actions:
                # plain-text reply: accept a JSON answer, otherwise nudge once per turn
                obj = parse_json(resp.content, require="answer")
                if obj:
                    return self._finish(final_from_args(obj), "final_answer_text")
                self.format_errors += 1
                self.messages.append({"role": "user", "content": prompts.NO_ACTION_NUDGE})
                continue
            for action in actions:
                name = action.get("name")
                args = parse_args(action.get("arguments"))
                if name == "final_answer":
                    if args is None:
                        self.format_errors += 1
                        self._reply(action, "ERROR: final_answer arguments were not valid JSON.")
                        continue
                    return self._finish(final_from_args(args), "final_answer")
                if args is None:
                    self.format_errors += 1
                    self._reply(action, "ERROR: arguments were not valid JSON. Try again.")
                elif name in ("search", "open_document"):
                    self._reply(action, self._exec(action, args))
                else:
                    self.format_errors += 1
                    self._reply(action, f"ERROR: unknown tool '{name}'. Use search, open_document or final_answer.")
        # step cap reached: one forced final answer
        self.messages.append({"role": "user", "content": prompts.BUDGET_EXHAUSTED})
        resp, actions = self._llm(self.final_only)
        for action in actions:
            if action.get("name") == "final_answer":
                return self._finish(final_from_args(parse_args(action.get("arguments"))), stop_reason)
        obj = parse_json(resp.content, require="answer")
        if obj:
            return self._finish(final_from_args(obj), stop_reason)
        return self._finish({"answer": salvage_answer(resp.content), "justification": "", "citations": []},
                            "no_final_answer")

    def _finish(self, final: dict, stop_reason: str) -> dict:
        if stop_reason.startswith("final_answer") and self.used >= self.budget:
            stop_reason = "budget_exhausted"
        self.trace.note(stage="agent", stop_reason=stop_reason, answer=final["answer"])
        return {**final, "stop_reason": stop_reason, "tool_calls_used": self.used}

    def continue_with(self, feedback: str, extra_budget: int) -> dict:
        """Give verifier feedback and resume the episode (one revision round)."""
        # find the last assistant turn; answer any of its tool calls that have no reply yet
        idx = max(i for i, m in enumerate(self.messages) if m["role"] == "assistant")
        last = self.messages[idx]
        answered = {m.get("tool_call_id") for m in self.messages[idx + 1:] if m["role"] == "tool"}
        pending = [tc for tc in last.get("tool_calls") or [] if tc["id"] not in answered]
        if pending:
            for tc in pending:
                self.messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "Received. " + feedback})
        else:
            self.messages.append({"role": "user", "content": feedback})
        return self.run(extra_budget=extra_budget)

    def state(self) -> dict:
        return {"retrieved_docs": self.retrieved, "opened_docs": self.opened, "queries": self.queries,
                "seen_sentences": sorted(self.seen), "tool_calls_used": self.used, "llm_steps": self.steps,
                "format_errors": self.format_errors, "tool_errors": self.tool_errors}


def messages_preview(messages: list[dict], max_chars: int | None = None) -> list[dict]:
    """Transcript for logs (complete by default, it is what error analysis reads)."""
    out = []
    for m in messages:
        c = m.get("content") or ""
        if m.get("tool_calls"):
            c = (c + " " + json.dumps([tc["function"] for tc in m["tool_calls"]], ensure_ascii=False)).strip()
        out.append({"role": m["role"], "content": c[:max_chars]})
    return out
