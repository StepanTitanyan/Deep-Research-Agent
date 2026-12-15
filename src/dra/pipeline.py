"""One question end-to-end: closed book, RAG or agent -> (optional) verifier -> final record."""
from __future__ import annotations

from . import prompts
from .agents.agentic import AgentRun, messages_preview
from .agents.common import Trace, match_ids
from .agents.rag import run_closed_book, run_rag
from .agents.verifier import Verifier, report_text

ABSTAIN_TEXT = ""  # an abstention is an empty answer (scored as not correct, not hallucinated)


def rejects(ver: dict, vcfg: dict) -> bool:
    """Should the answer be withheld because of this verdict?"""
    if ver["verdict"] == "no_answer":  # a format failure, not a rejection by the verifier
        return False
    if ver["verdict"] == "error":  # the verifier's own replies could not be read
        return vcfg.get("on_error", "keep") == "abstain"
    return ver["score"] < float(vcfg.get("abstain_threshold", 0.5))


def answer_question(q: dict, cfg: dict, llm, vllm, tools, run_idx: int = 0, keep_messages: bool = True) -> dict:
    sys_cfg = cfg["system"]
    vcfg = sys_cfg.get("verifier", {}) or {}
    question = q.get("question_translated") or q["question"]
    crossling = cfg["data"].get("question_lang", "en") != "en"
    trace = Trace()
    sample_key = f"{q['id']}|run{run_idx}"
    agent = None
    if sys_cfg["type"] == "rag":
        final, extra = run_rag(question, llm, tools, sys_cfg, trace, sample_key, crossling)
        state, seen = extra["state"], extra["seen"]
    elif sys_cfg["type"] == "closed_book":
        final, extra = run_closed_book(question, llm, trace, sample_key)
        state, seen = extra["state"], extra["seen"]
    elif sys_cfg["type"] == "agentic":
        agent = AgentRun(question, llm, tools, sys_cfg, cfg["llm"], trace, sample_key, crossling)
        final = agent.run()
        state, seen = agent.state(), agent.seen
    else:
        raise ValueError(f"unknown system type {sys_cfg['type']}")
    final["citations"] = match_ids(final["citations"], seen)

    rec = {
        "id": q["id"], "question": q["question"], "question_used": question, "gold_answer": q["answer"],
        "type": q.get("type"), "supporting_facts": q.get("supporting_facts"), "gold_titles": q.get("gold_titles"),
        "run": run_idx, "system": sys_cfg["type"],
        "pre_verifier_answer": final["answer"], "answer": final["answer"], "justification": final["justification"],
        "agent_citations": final["citations"], "citations": final["citations"], "abstained": False,
        "stop_reason": final["stop_reason"], "verification": None, "revised": False,
    }

    if vcfg.get("enabled"):
        verifier = Verifier(vllm, tools, vcfg, trace, sample_key)
        ver = verifier.verify(question, final["answer"], final["justification"], final["citations"], seen)
        action = vcfg.get("action", "abstain")
        if action == "revise" and agent is not None and ver["verdict"] not in ("verified", "error"):
            feedback = prompts.REVISE_FEEDBACK.format(answer=final["answer"], report=report_text(ver),
                                                      budget=int(vcfg.get("revise_budget", 4)))
            first = ver
            final = agent.continue_with(feedback, int(vcfg.get("revise_budget", 4)))
            state, seen = agent.state(), agent.seen
            final["citations"] = match_ids(final["citations"], seen)
            verifier.sample_key = sample_key + "|rev"
            ver = verifier.verify(question, final["answer"], final["justification"], final["citations"], seen)
            ver["first_pass"] = first
            rec.update(answer=final["answer"], justification=final["justification"],
                       agent_citations=final["citations"], citations=final["citations"],
                       stop_reason=final["stop_reason"], revised=True)
        rec["verification"] = ver
        rec["scored_answer"] = final["answer"]  # the answer the verifier's score refers to
        if ver["verdict"] not in ("error", "no_answer"):
            # verified citations = evidence of supported claims (per-claim citations)
            vcits = []
            for v in ver.get("claims", []):
                if v["label"] == "SUPPORTED":
                    vcits += [e for e in v["evidence"] if e not in vcits]
            rec["citations"] = vcits
        if action == "abstain" and rejects(ver, vcfg):
            rec["answer"], rec["abstained"] = ABSTAIN_TEXT, True

    rec.update({"retrieved_docs": state["retrieved_docs"], "opened_docs": state["opened_docs"],
                "queries": state["queries"], "seen_sentences": state["seen_sentences"],
                "tool_calls_used": state["tool_calls_used"], "llm_steps": state["llm_steps"],
                "format_errors": state["format_errors"], "tool_errors": state["tool_errors"],
                "verifier_docs": sorted({d for e in trace.events if e.get("type") == "tool"
                                         and e.get("stage") == "verifier" for d in e.get("docs", [])}),
                "cost": trace.summary()})
    if keep_messages and agent is not None:
        rec["transcript"] = messages_preview(agent.messages)
    rec["events"] = trace.events
    return rec
