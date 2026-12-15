"""Claim-level verifier.

1. Decompose (question, answer, justification) into atomic claims (the last one states the answer).
2. Gather evidence per claim: sentences the agent cited + sentences of the top documents found by
   searching the claim itself (independent retrieval, via the same MCP tools).
3. Judge each claim SUPPORTED / REFUTED / NOT_ENOUGH_INFO with evidence ids and a support probability.
4. Post-check: a SUPPORTED label must cite at least one valid evidence id, else it becomes NEI.
5. Answer score = min over claims of the support probability (a chain is as strong as its weakest hop).

A reply that cannot be read is asked for again. If no claim can be read after that, the verdict is
"error" with no score: a broken reply is a verifier failure, not evidence against the answer.
"""
from __future__ import annotations

import json
import re

from .. import prompts
from ..tools import ToolClient, docs_in, sentences_in
from .common import Trace, match_ids, normalize_citations, parse_json

LABELS = {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}
_REF_KEYS = ("claim", "claim_id", "claim_number", "id", "index", "number")


def _label(x) -> str:
    s = str(x or "").upper().strip().replace(" ", "_").replace("-", "_")
    if s.startswith("SUPPORT") or s in ("TRUE", "ENTAILED"):
        return "SUPPORTED"
    if s.startswith("REFUT") or s.startswith("CONTRADICT") or s == "FALSE":
        return "REFUTED"
    return "NOT_ENOUGH_INFO"


def _number(x) -> float | None:
    s = str(x).strip()
    try:
        p = float(s.rstrip("%"))
    except ValueError:
        return None
    if p != p:  # NaN
        return None
    if s.endswith("%") or p > 1.0:
        p /= 100.0
    return min(1.0, max(0.0, p))


def _prob(record: dict, label: str) -> float:
    """Probability that the claim is supported, kept consistent with the label."""
    p = _number(record.get("support_probability"))
    if p is None:
        confidence = _number(record.get("confidence"))  # confidence in the label, not in support
        if confidence is not None:
            p = confidence if label == "SUPPORTED" else 1.0 - confidence
    if p is None:
        p = {"SUPPORTED": 0.9, "REFUTED": 0.05, "NOT_ENOUGH_INFO": 0.3}[label]
    if label != "SUPPORTED":
        p = min(p, 1.0 - p, 0.49)  # a refuted or unproven claim can never look supported
    return p


# ------------------------------------------------------------------ reading model replies
def _clean(content: str | None) -> str:
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S)
    return re.sub(r",\s*([}\]])", r"\1", text)  # trailing commas


def _read_claims(content: str | None) -> list[str]:
    obj = parse_json(content, require="claims")
    raw = obj.get("claims") if obj else None
    if raw is None:  # a bare JSON list
        m = re.search(r"\[.*\]", _clean(content), flags=re.S)
        try:
            raw = json.loads(m.group(0)) if m else None
        except json.JSONDecodeError:
            raw = None
    if not isinstance(raw, list):
        return []
    out = []
    for c in raw:
        if isinstance(c, dict):
            c = c.get("claim") or c.get("text") or ""
        c = str(c).strip()
        if c and not c.lower().startswith("the question"):  # about the task, not about the world
            out.append(c)
    return out


def _is_verdict(x) -> bool:
    return isinstance(x, dict) and ("label" in x or "verdict" in x)


def _records(content: str | None) -> list[dict]:
    """Every verdict object in a reply, also when it is a bare list, keyed by number, or cut off."""
    text = _clean(content)
    decoder = json.JSONDecoder()
    out: list[dict] = []
    pos = text.find("{")
    while pos != -1:
        try:
            obj, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError:
            pos = text.find("{", pos + 1)  # broken outer object: look inside it
            continue
        if _is_verdict(obj):
            out.append(obj)
        else:
            for value in obj.values():
                if isinstance(value, list):
                    out += [r for r in value if _is_verdict(r)]
                elif isinstance(value, dict):
                    out += [{"claim": k, **v} for k, v in value.items() if _is_verdict(v)]
            out += [{"claim": k, **v} for k, v in obj.items() if _is_verdict(v)]
        pos = text.find("{", end)
    return out


def _plain(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().lower()


def _align(records: list[dict], claims: list[str]) -> list[dict | None]:
    """Which record belongs to which claim: by number, by claim text, otherwise by position."""
    refs = [next((r[k] for k in _REF_KEYS if r.get(k) not in (None, "")), None) for r in records]
    numbers = [re.fullmatch(r"(?:claim|c)?\s*#?\s*(\d+)\s*[.):]?", str(x).strip(), flags=re.I) for x in refs]
    first = 0 if any(m and int(m.group(1)) == 0 for m in numbers) else 1
    slots: list[dict | None] = [None] * len(claims)
    loose = []
    for record, ref, m in zip(records, refs, numbers):
        i = None
        if m:
            i = int(m.group(1)) - first
        elif ref is not None:
            t = _plain(str(ref))
            i = next((j for j, c in enumerate(claims)
                      if t and (t == _plain(c) or (len(t) > 20 and (t in _plain(c) or _plain(c) in t)))), None)
        if i is not None and 0 <= i < len(claims) and slots[i] is None:
            slots[i] = record
        else:
            loose.append(record)
    free = [i for i, s in enumerate(slots) if s is None]
    if len(loose) == len(free):  # the rest line up one to one
        for i, record in zip(free, loose):
            slots[i] = record
    return slots


def _evidence_ids(record: dict, evidence: dict[str, str]) -> list[str]:
    raw = record.get("evidence", record.get("evidence_ids", record.get("citations", [])))
    ids = [c for c in match_ids(normalize_citations(raw), evidence) if c in evidence]
    if not ids and raw:  # e.g. "A#0, A#1" written as one string
        text = json.dumps(raw, ensure_ascii=False).lower()
        ids = [sid for sid in evidence if re.search(re.escape(sid.lower()) + r"(?!\d)", text)]
    return ids


class Verifier:
    def __init__(self, llm, tools: ToolClient, vcfg: dict, trace: Trace, sample_key: str):
        self.llm = llm
        self.tools = tools
        self.cfg = vcfg
        self.trace = trace
        self.sample_key = sample_key
        self.max_tokens = int(vcfg.get("max_tokens", 2048))
        self.retries = int(vcfg.get("retries", 1))
        self._doc_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------ steps
    def _ask(self, system: str, user: str, key: str, tag: str, read) -> None:
        """Call the model until `read(content)` is truthy, with more room and a reminder on retry."""
        for attempt in range(self.retries + 1):
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": user + (f"\n\n{prompts.JSON_REMINDER}" if attempt else "")}]
            resp = self.llm.chat(messages, json_mode=True, temperature=0.0,
                                 max_tokens=self.max_tokens * (attempt + 1),
                                 sample_key=f"{self.sample_key}|{key}" + (f"|retry{attempt}" if attempt else ""),
                                 tag=tag)
            self.trace.add_llm(tag, resp)
            if read(resp.content):
                return

    def decompose(self, question: str, answer: str, justification: str) -> list[str]:
        mx = int(self.cfg.get("max_claims", 6))
        claims: list[str] = []

        def read(content):
            claims[:] = _read_claims(content)
            return claims

        self._ask(prompts.DECOMPOSE_SYSTEM.format(max_claims=mx),
                  prompts.DECOMPOSE_USER.format(question=question, answer=answer,
                                                justification=justification or "(none)"),
                  "decompose", "verify_decompose", read)
        if not claims:  # fallback: one claim restating the answer
            claims = [f"The answer to the question '{question}' is {answer}."]
        if len(claims) > mx:  # the last claim states the answer, so it must survive the cut
            claims = claims[:mx - 1] + [claims[-1]]
        # The agent's own answer has to be checked. Models sometimes "correct" it while splitting.
        given = _plain(answer)
        if given not in ("yes", "no") and not any(f" {given} " in f" {_plain(c)} " for c in claims):
            claims = claims[:mx - 1] + [f"The answer to the question '{question}' is {answer}."]
        return claims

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

    def judge(self, claims: list[str], evidence: dict[str, str], key: str, question: str = "") -> list[dict]:
        ev_text = "\n".join(f"[{sid}] {t}" for sid, t in evidence.items()) or "(no evidence found)"
        cl_text = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
        best: list[dict | None] = [None] * len(claims)

        def read(content):
            slots = _align(_records(content), claims)
            if sum(s is not None for s in slots) > sum(s is not None for s in best):
                best[:] = slots
            return all(s is not None for s in slots)

        self._ask(prompts.VERIFY_SYSTEM, prompts.VERIFY_USER.format(question=question, evidence=ev_text, claims=cl_text),
                  key, "verify_judge", read)
        out = []
        for claim, record in zip(claims, best):
            if record is None:
                out.append({"claim": claim, "label": "NOT_ENOUGH_INFO", "support_probability": 0.0,
                            "evidence": [], "parse_error": True})
                continue
            label = _label(record.get("label", record.get("verdict")))
            p = _prob(record, label)
            ev_ids = _evidence_ids(record, evidence)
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
            return {"claims": [], "score": None, "verdict": "no_answer"}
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
            verdicts = self.judge(claims, pool, "judge", question)
        else:
            verdicts = []
            for i, (c, ev) in enumerate(zip(claims, per_claim_ev)):
                verdicts.extend(self.judge([c], ev, f"judge{i}", question))
        judged = [v for v in verdicts if not v.get("parse_error")]
        if not judged:
            return {"claims": verdicts, "score": None, "verdict": "error"}
        score = min(v["support_probability"] for v in judged)
        labels = {v["label"] for v in verdicts}
        verdict = "refuted" if "REFUTED" in labels else "verified" if labels == {"SUPPORTED"} else "unverified"
        return {"claims": verdicts, "score": round(score, 4), "verdict": verdict}


def report_text(verification: dict) -> str:
    return "\n".join(f"- [{v['label']}] {v['claim']}" for v in verification.get("claims", []))
