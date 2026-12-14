"""Claim-level verifier.

1. Decompose (question, answer, justification) into atomic claims (the last one states the answer).
2. Gather evidence per claim: sentences the agent cited + sentences of the top documents found by
   searching the claim itself (independent retrieval, via the same MCP tools).
3. Judge each claim SUPPORTED / REFUTED / NOT_ENOUGH_INFO with evidence ids and a support probability.
4. Post-check: a SUPPORTED label must cite at least one valid evidence id, else it becomes NEI.
5. Answer score = min over claims of the support probability (a chain is as strong as its weakest hop).
"""
from __future__ import annotations

from .. import prompts
from ..tools import ToolClient, docs_in, sentences_in
from .common import Trace, normalize_citations, parse_json

LABELS = {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}


def _label(x) -> str:
    s = str(x or "").upper().replace(" ", "_").replace("-", "_")
    if s.startswith("SUPPORT"):
        return "SUPPORTED"
    if s.startswith("REFUT") or s.startswith("CONTRADICT"):
        return "REFUTED"
    return "NOT_ENOUGH_INFO"


def _prob(x, label: str) -> float:
    try:
        p = float(x)
        if p > 1.0:  # model answered in percent
            p /= 100.0
        return min(1.0, max(0.0, p))
    except (TypeError, ValueError):
        return {"SUPPORTED": 0.9, "REFUTED": 0.05, "NOT_ENOUGH_INFO": 0.3}[label]


class Verifier:
    def __init__(self, llm, tools: ToolClient, vcfg: dict, trace: Trace, sample_key: str):
        self.llm = llm
        self.tools = tools
        self.cfg = vcfg
        self.trace = trace
        self.sample_key = sample_key
        self._doc_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ steps
    def decompose(self, question: str, answer: str, justification: str) -> list[str]:
        mx = int(self.cfg.get("max_claims", 6))
        messages = [{"role": "system", "content": prompts.DECOMPOSE_SYSTEM.format(max_claims=mx)},
                    {"role": "user", "content": prompts.DECOMPOSE_USER.format(
                        question=question, answer=answer, justification=justification or "(none)")}]
        resp = self.llm.chat(messages, json_mode=True, temperature=0.0, sample_key=f"{self.sample_key}|decompose",
                             tag="verify_decompose")
        self.trace.add_llm("verify_decompose", resp)
        obj = parse_json(resp.content, require="claims")
        claims = [str(c).strip() for c in (obj or {}).get("claims", []) if str(c).strip()]
        if not claims:  # fallback: one claim restating the answer
            claims = [f"The answer to the question '{question}' is {answer}."]
        return claims[:mx]

    def _open(self, doc_id: str) -> dict[str, str]:
        if doc_id not in self._doc_cache:
            res, lat = self.tools.call("open_document", {"doc_id": doc_id})
            self.trace.add_tool("verifier", "open_document", {"doc_id": doc_id}, lat, "error" not in res, [doc_id])
            self._doc_cache[doc_id] = sentences_in("open_document", res)
        return self._doc_cache[doc_id]

    def evidence_for(self, claim: str, cited: dict[str, str]) -> dict[str, str]:
        ev = dict(cited)
        k = int(self.cfg.get("evidence_docs", 3))
        res, lat = self.tools.call("search", {"query": claim, "k": k})
        docs = docs_in("search", res)
        self.trace.add_tool("verifier", "search", {"query": claim, "k": k}, lat, True, docs)
        for d in docs:
            ev.update(self._open(d))
        return ev

    def judge(self, claims: list[str], evidence: dict[str, str], key: str) -> list[dict]:
        ev_text = "\n".join(f"[{sid}] {t}" for sid, t in evidence.items()) or "(no evidence found)"
        cl_text = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        messages = [{"role": "system", "content": prompts.VERIFY_SYSTEM},
                    {"role": "user", "content": prompts.VERIFY_USER.format(evidence=ev_text, claims=cl_text)}]
        resp = self.llm.chat(messages, json_mode=True, temperature=0.0, sample_key=f"{self.sample_key}|{key}",
                             tag="verify_judge")
        self.trace.add_llm("verify_judge", resp)
        obj = parse_json(resp.content, require="verdicts") or {}
        raw = obj.get("verdicts") or []
        out = []
        for i, claim in enumerate(claims):
            v = next((r for r in raw if isinstance(r, dict) and str(r.get("claim")) == str(i + 1)), None)
            if v is None and i < len(raw) and isinstance(raw[i], dict) and "claim" not in raw[i]:
                v = raw[i]
            if v is None:
                out.append({"claim": claim, "label": "NOT_ENOUGH_INFO", "support_probability": 0.0,
                            "evidence": [], "parse_error": True})
                continue
            label = _label(v.get("label"))
            p = _prob(v.get("support_probability", v.get("confidence")), label)
            ev_ids = [e for e in normalize_citations(v.get("evidence", [])) if e in evidence]
            downgraded = False
            if label == "SUPPORTED" and not ev_ids:  # unsupported "supported"
                label, p, downgraded = "NOT_ENOUGH_INFO", min(p, 0.3), True
            out.append({"claim": claim, "label": label, "support_probability": round(p, 4),
                        "evidence": ev_ids, "downgraded": downgraded})
        return out

    # ------------------------------------------------------------------ entry point
    def verify(self, question: str, answer: str, justification: str, citations: list[str],
               seen: dict[str, str]) -> dict:
        if not answer.strip():
            return {"claims": [], "score": 0.0, "verdict": "no_answer"}
        claims = self.decompose(question, answer, justification)
        cited = {c: seen[c] for c in citations if c in seen}
        for c in citations:  # cited but never shown to the agent: look it up
            if c not in cited and "#" in c:
                sents = self._open(c.rsplit("#", 1)[0])
                if c in sents:
                    cited[c] = sents[c]
        per_claim_ev = [self.evidence_for(c, cited) for c in claims]
        if self.cfg.get("batch_claims", True):
            pool: dict[str, str] = {}
            for ev in per_claim_ev:
                pool.update(ev)
            verdicts = self.judge(claims, pool, "judge")
        else:
            verdicts = []
            for i, (c, ev) in enumerate(zip(claims, per_claim_ev)):
                verdicts.extend(self.judge([c], ev, f"judge{i}"))
        score = min(v["support_probability"] for v in verdicts) if verdicts else 0.0
        labels = {v["label"] for v in verdicts}
        verdict = "refuted" if "REFUTED" in labels else "verified" if labels == {"SUPPORTED"} else "unverified"
        return {"claims": verdicts, "score": round(score, 4), "verdict": verdict}


def report_text(verification: dict) -> str:
    return "\n".join(f"- [{v['label']}] {v['claim']}" for v in verification.get("claims", []))
