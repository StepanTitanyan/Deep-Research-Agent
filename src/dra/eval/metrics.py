"""Per-question scoring + aggregate statistics (bootstrap CIs, calibration, paired tests).

Definitions (also in the report):
* correct           strict alternative-aware match of the final answer (NeMo Gym HotpotQA `is_correct_strict`)
* em / f1           SQuAD-style exact match / token F1 (official HotpotQA normalisation)
* answered          the system did not abstain and gave a non-empty answer
* hallucination     answered AND not correct   (rate over all questions; abstaining is not hallucinating)
* citation precision (sentence)  |cited ∩ gold supporting sentences| / |cited|, over answered questions with ≥1 citation
                    "cited" is the verifier's evidence for verified systems and the agent's own ids otherwise;
                    `agent_cit_prec` uses the agent's own ids for every system, so it compares like with like
* citation precision (doc)       share of cited sentences that come from a gold paragraph
* citation recall (sentence)     |cited ∩ gold supporting sentences| / |gold supporting sentences|
* gold-doc recall               share of the 2 gold paragraphs that ever appeared in the agent's search results
* invented citations            share of the agent's cited ids that it was never shown (agent_cit_unseen)
* unsupported claims            share of the verifier's claims not judged SUPPORTED, over every verified answer
                                (including withheld ones; over answered ones only it would be zero by construction)
* verifier error                the verifier's replies could not be read (its verdict is then not used)
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .hotpot_scoring import answer_exact_match, answer_f1_score, is_correct_strict, normalize_gt


def is_correct(pred: str, gold: str) -> bool:
    if not pred or not pred.strip():
        return False
    return bool(is_correct_strict(normalize_gt(gold)["alternatives"], pred))


def score_record(rec: dict) -> dict:
    gold, pred = rec["gold_answer"], rec.get("answer") or ""
    answered = (not rec.get("abstained")) and bool(pred.strip())
    correct = answered and is_correct(pred, gold)
    pre = rec.get("pre_verifier_answer") or ""
    gold_sf = {f"{t}#{s}" for t, s in rec.get("supporting_facts") or []}
    gold_titles = set(rec.get("gold_titles") or [])
    cited = rec.get("citations") or []
    seen = set(rec.get("seen_sentences") or [])
    retrieved = set(rec.get("retrieved_docs") or []) | set(rec.get("opened_docs") or [])
    n_hit = len([c for c in cited if c in gold_sf])
    own = rec.get("agent_citations") or []
    ver = rec.get("verification") or {}
    cost = rec.get("cost") or {}
    scored = rec.get("scored_answer", pre) or ""  # differs from `pre` after a revision round
    judged = [c for c in ver.get("claims", []) if not c.get("parse_error")]
    score = ver.get("score")
    out = {
        "id": rec["id"], "run": rec.get("run", 0), "type": rec.get("type"),
        "correct": float(correct), "answered": float(answered), "abstained": float(bool(rec.get("abstained"))),
        "hallucinated": float(answered and not correct),
        "em": answer_exact_match(pred, gold) if answered else 0.0,
        "f1": answer_f1_score(pred, gold)[0] if answered else 0.0,
        "pre_correct": float(is_correct(pre, gold)),
        "scored_correct": float(is_correct(scored, gold)),
        "unsupported_claims": (sum(c.get("label") != "SUPPORTED" for c in judged) / len(judged))
                              if judged else np.nan,
        "verifier_error": float(ver.get("verdict") == "error") if ver else np.nan,
        "n_citations": len(cited),
        "cit_prec_sent": (n_hit / len(cited)) if (cited and answered) else np.nan,
        "cit_prec_doc": (sum(c.rsplit("#", 1)[0] in gold_titles for c in cited) / len(cited)) if (cited and answered) else np.nan,
        "cit_recall_sent": (n_hit / len(gold_sf)) if (gold_sf and answered) else np.nan,
        "agent_cit_prec": (sum(c in gold_sf for c in own) / len(own)) if (own and answered) else np.nan,
        "agent_cit_unseen": (sum(c not in seen for c in rec.get("agent_citations") or []) /
                             max(1, len(rec.get("agent_citations") or []))) if rec.get("agent_citations") else np.nan,
        "gold_doc_recall": (len(gold_titles & retrieved) / len(gold_titles)) if gold_titles else np.nan,
        "all_gold_retrieved": float(bool(gold_titles) and gold_titles <= retrieved),
        "ver_score": np.nan if score is None else score,
        "ver_verdict": ver.get("verdict") if ver else None,
        "stop_reason": rec.get("stop_reason"),
        "revised": float(bool(rec.get("revised"))),
        "answer_changed": float(bool(rec.get("revised")) and (ver.get("first_pass") is not None)
                                and pre.strip().lower() != (rec.get("answer") or "").strip().lower()),
        "llm_calls": cost.get("llm_calls", 0), "tool_calls": cost.get("tool_calls", 0),
        "prompt_tokens": cost.get("prompt_tokens", 0), "completion_tokens": cost.get("completion_tokens", 0),
        "total_tokens": cost.get("total_tokens", 0), "est_wall_s": cost.get("est_wall_s", 0.0),
        "agent_tool_calls": rec.get("tool_calls_used", 0), "format_errors": rec.get("format_errors", 0),
        "tool_errors": rec.get("tool_errors", 0), "error": rec.get("error"),
    }
    if rec.get("system") == "closed_book":  # no retrieval, so these cannot be measured
        out.update(cit_recall_sent=np.nan, gold_doc_recall=np.nan, all_gold_retrieved=np.nan)
    out["error_category"] = error_category(rec, out)
    return out


def error_category(rec: dict, s: dict) -> str:
    """Automatic error taxonomy (first matching rule wins)."""
    if rec.get("error"):
        return "system_error"
    if s["correct"]:
        return "correct"
    if s["abstained"]:
        return "abstained_correct_pre" if s["scored_correct"] else "abstained_wrong_pre"
    if not (rec.get("answer") or "").strip():  # a plain-text reply with an answer is judged by that answer
        return "no_answer_format"
    if rec.get("system") == "closed_book":  # nothing is retrieved, so retrieval cannot be blamed
        return "near_miss_format" if s["f1"] >= 0.5 else "reasoning_error"
    if s["gold_doc_recall"] == 0:
        return "retrieval_miss"          # never saw any gold paragraph
    if s["gold_doc_recall"] < 1:
        return "partial_retrieval"       # found one hop, missed the other (bridge failure)
    if s["f1"] >= 0.5:
        return "near_miss_format"        # right content, answer string not a strict match
    if rec.get("stop_reason") == "budget_exhausted":
        return "reasoning_budget_exhausted"
    return "reasoning_error"             # had both gold paragraphs but answered wrong


# ---------------------------------------------------------------------------- statistics
def bootstrap_ci(values: Iterable[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray([v for v in values if not (isinstance(v, float) and math.isnan(v))], dtype=float)
    if len(x) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0) -> dict:
    """Difference b - a over the same questions; returns mean, 95% CI and a two-sided p-value."""
    d = np.asarray(b, float) - np.asarray(a, float)
    mask = ~np.isnan(d)
    d = d[mask]
    if len(d) == 0:
        return {"diff": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "p": float(min(1.0, p)), "n": int(len(d))}


def calibration(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    """ECE, Brier and AUROC of a confidence score against binary correctness."""
    s, y = np.asarray(scores, float), np.asarray(labels, float)
    m = ~np.isnan(s)
    s, y = s[m], y[m]
    if len(s) == 0:
        return {"ece": np.nan, "brier": np.nan, "auroc": np.nan, "n": 0, "bins": []}
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(s, bins) - 1, 0, n_bins - 1)
    ece, rows = 0.0, []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            conf, acc = s[sel].mean(), y[sel].mean()
            ece += sel.mean() * abs(conf - acc)
            rows.append({"bin": b, "lo": bins[b], "hi": bins[b + 1], "n": int(sel.sum()), "conf": conf, "acc": acc})
    return {"ece": float(ece), "brier": float(np.mean((s - y) ** 2)), "auroc": auroc(s, y), "n": int(len(s)), "bins": rows}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann-Whitney U with ties counted as 0.5
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def risk_coverage(scores: np.ndarray, correct: np.ndarray, thresholds=None) -> list[dict]:
    """Abstain when score < t: coverage, selective accuracy and hallucination rate for each t."""
    s, y = np.asarray(scores, float), np.asarray(correct, float)
    m = ~np.isnan(s)
    s, y = s[m], y[m]
    if thresholds is None:
        thresholds = np.linspace(0, 1, 21)
    out = []
    for t in thresholds:
        keep = s >= t
        out.append({"threshold": float(t), "coverage": float(keep.mean()) if len(s) else np.nan,
                    "accuracy": float((y * keep).mean()) if len(s) else np.nan,
                    "selective_accuracy": float(y[keep].mean()) if keep.any() else np.nan,
                    "hallucination_rate": float(((1 - y) * keep).mean()) if len(s) else np.nan})
    return out
