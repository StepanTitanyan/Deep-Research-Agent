"""Why does the verifier accept or reject? Reads saved results, so it costs no API calls.

Works on results written before and after the verifier fixes.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .metrics import is_correct
from .runner import load_records


def _share(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "0/0"


def summarise(recs: list[dict]) -> dict:
    claims = [c for r in recs for c in r["verification"].get("claims", [])]
    judged = [c for c in claims if not c.get("parse_error")]
    replies = [e for r in recs for e in r.get("events", [])
               if e.get("type") == "llm" and e.get("tag") == "verify_judge"]
    finals = [r["verification"]["claims"][-1] for r in recs if r["verification"].get("claims")]
    bridges = [c for r in recs for c in r["verification"].get("claims", [])[:-1]]
    rejected = [r for r in recs if r.get("abstained")]
    return {
        "records": len(recs),
        "rejected": len(rejected),
        "rejected_but_right": sum(is_correct(r.get("scored_answer", r.get("pre_verifier_answer")) or "",
                                             r.get("gold_answer") or "") for r in rejected),
        "verdicts": Counter(r["verification"]["verdict"] for r in recs),
        "claims": len(claims),
        "labels": Counter(c["label"] for c in judged),
        "unreadable": len(claims) - len(judged),
        "downgraded": sum(bool(c.get("downgraded")) for c in claims),
        "replies": len(replies),
        "empty_replies": sum(not (e.get("content") or "").strip() for e in replies),
        "cut_off": sum(e.get("finish_reason") == "length" for e in replies),
        "final_ok": sum(c["label"] == "SUPPORTED" for c in finals), "finals": len(finals),
        "bridge_ok": sum(c["label"] == "SUPPORTED" for c in bridges), "bridges": len(bridges),
        "scores": [r["verification"].get("score") for r in recs if r["verification"].get("score") is not None],
    }


def causes(s: dict) -> list[str]:
    out = []
    if s["replies"] and s["empty_replies"] / s["replies"] > 0.1:
        out.append("The judge often returns no text. The token budget is being spent on reasoning: turn "
                   "reasoning off (llm.extra_body) or raise system.verifier.max_tokens.")
    if s["claims"] and s["unreadable"] / s["claims"] > 0.1:
        out.append("Many claims have no readable verdict: look at the raw replies below (cut-off or "
                   "unexpected JSON).")
    if s["claims"] and s["downgraded"] / s["claims"] > 0.2:
        out.append("The judge says SUPPORTED without naming a valid evidence id, so the claim is downgraded. "
                   "Compare the ids in the raw replies with the ids in the evidence.")
    if s["finals"] and s["bridges"] and s["final_ok"] / s["finals"] < 0.5 < s["bridge_ok"] / s["bridges"]:
        out.append("Supporting claims pass but the answer claim fails: check how the last claim is worded.")
    if not out:
        out.append("Replies are readable. Rejections come from real NOT_ENOUGH_INFO / REFUTED labels: read "
                   "the examples, check the retrieved evidence, then consider the threshold.")
    return out


def diagnose(results_dir: str | Path, exp: str | None = None, examples: int = 3) -> dict:
    recs = [r for r in load_records(results_dir)
            if not r.get("error") and r.get("verification") and (exp is None or r["exp"] == exp)]
    if not recs:
        print(f"No verifier results under {results_dir}. Try: dra run --exp agentic_verify --limit 10")
        return {}
    out = {}
    for name in sorted({r["exp"] for r in recs}):
        group = [r for r in recs if r["exp"] == name]
        s = out[name] = summarise(group)
        print(f"\n=== {name}: {s['records']} questions")
        print(f"rejected (abstained)   {_share(s['rejected'], s['records'])}, "
              f"of which the answer was right: {s['rejected_but_right']}")
        print(f"verdicts               {dict(s['verdicts'])}")
        print(f"claim labels           {dict(s['labels'])}  ({s['claims']} claims)")
        print(f"claims with no verdict {_share(s['unreadable'], s['claims'])}")
        print(f"SUPPORTED, no evidence {_share(s['downgraded'], s['claims'])}")
        print(f"empty judge replies    {_share(s['empty_replies'], s['replies'])}; cut off: {s['cut_off']}")
        print(f"answer claim supported {_share(s['final_ok'], s['finals'])}; other claims: "
              f"{_share(s['bridge_ok'], s['bridges'])}")
        for t in (0.3, 0.5, 0.7):
            print(f"  threshold {t}: would reject {_share(sum(x < t for x in s['scores']), len(s['scores']))}")
        for line in causes(s):
            print(f"-> {line}")
        for r in [r for r in group if r.get("abstained")][:examples]:
            print(f"\n--- rejected: {r['question']}\n    answer {r.get('pre_verifier_answer')!r}, "
                  f"gold {r.get('gold_answer')!r}")
            for c in r["verification"].get("claims", []):
                flag = " (no verdict)" if c.get("parse_error") else " (no evidence id)" if c.get("downgraded") else ""
                print(f"    [{c['label']}{flag}] {c['claim']}")
            raw = [e.get("content") or "" for e in r.get("events", [])
                   if e.get("type") == "llm" and e.get("tag") == "verify_judge"]
            if raw:
                print(f"    raw judge reply: {raw[-1][:600]!r}")
    return out
