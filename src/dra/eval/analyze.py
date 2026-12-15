"""Aggregate results/ into tables, paired tests, calibration and figures (results/analysis/)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_experiments
from .metrics import bootstrap_ci, calibration, paired_bootstrap, risk_coverage, score_record
from .runner import load_records

# reference categorical palette (fixed order, see dataviz skill palette)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

METRICS = [  # column, label, fmt
    ("correct", "Acc", "pct"), ("em", "EM", "pct"), ("f1", "F1", "pct"),
    ("hallucinated", "Halluc.", "pct"), ("abstained", "Abstain", "pct"),
    ("cit_prec_sent", "Cit-P (sent)", "pct"), ("cit_prec_doc", "Cit-P (doc)", "pct"),
    ("cit_recall_sent", "Cit-R (sent)", "pct"), ("gold_doc_recall", "Gold-doc recall", "pct"),
    ("agent_cit_prec", "Cit-P (agent's own)", "pct"), ("agent_cit_unseen", "Invented cit.", "pct"), ("unsupported_claims", "Unsupported claims", "pct"),
    ("verifier_error", "Verifier errors", "pct"),
    ("llm_calls", "LLM calls/q", "f1"), ("tool_calls", "Tool calls/q", "f1"),
    ("total_tokens", "Tokens/q", "int"), ("est_wall_s", "Wall s/q", "f1"),
]
# results.md gets every column; the report has a page limit and gets these
REPORT_COLUMNS = ("correct", "hallucinated", "abstained", "cit_prec_sent", "agent_cit_prec", "gold_doc_recall",
                  "llm_calls", "total_tokens", "est_wall_s")
PAIRS = [("closed_book", "rag"), ("closed_book", "agentic"), ("rag", "agentic"), ("agentic", "agentic_verify"), ("rag", "rag_verify"),
         ("agentic", "agentic_verify_annotate"), ("agentic", "agentic_verify_revise"),
         ("agentic_verify", "agentic_verify_per_claim"), ("agentic_verify", "agentic_verify_ultra"), ("ret_hybrid", "agentic"),
         ("ret_bm25", "ret_bm25_rerank"), ("ret_bm25", "ret_dense"), ("ret_bm25", "ret_hybrid"),
         ("budget_4", "agentic"), ("agentic", "budget_16"), ("agentic", "react_mode"),
         ("agentic_verify", "crossling_hy"),
         ("agentic_verify", "crossling_hy_names"), ("crossling_hy_names", "crossling_hy")]
# the report has a page limit: only these comparisons go into its table (results.md has all of them)
REPORT_PAIRS = {("closed_book", "rag"), ("rag", "agentic"), ("agentic", "agentic_verify"), ("agentic", "agentic_verify_revise"),
                ("agentic_verify", "agentic_verify_per_claim"), ("agentic_verify", "agentic_verify_ultra"),
                ("agentic_verify", "crossling_hy"), ("crossling_hy_names", "crossling_hy"), ("agentic", "react_mode")}
GROUP_ORDER = ["main", "retriever", "budget", "verifier", "stretch"]


def score_all(results_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    recs = load_records(results_dir)
    good = [r for r in recs if not r.get("error")]
    errs = pd.DataFrame([{"exp": r["exp"], "run": r["run"], "id": r["id"], "error": r["error"]}
                         for r in recs if r.get("error")])
    rows = []
    for r in good:
        s = score_record(r)
        s["exp"] = r["exp"]
        rows.append(s)
    return pd.DataFrame(rows), errs


def _fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{100 * v:.1f}" if kind == "pct" else f"{v:.1f}" if kind == "f1" else f"{v:,.0f}"


def summarize(df: pd.DataFrame, errs: pd.DataFrame | None = None, seed: int = 0) -> pd.DataFrame:
    out = []
    for exp, g in df.groupby("exp"):
        runs = sorted(g["run"].unique())
        per_q = g.groupby("id").mean(numeric_only=True)       # average runs per question first
        n_failed = 0 if errs is None or errs.empty else int((errs["exp"] == exp).sum())
        row = {"exp": exp, "n_questions": len(per_q), "n_runs": len(runs), "n_errors": n_failed}
        for col, _, _ in METRICS:
            m, lo, hi = bootstrap_ci(per_q[col].values, seed=seed)
            row[col], row[col + "_lo"], row[col + "_hi"] = m, lo, hi
            if len(runs) > 1:
                rm = g.groupby("run")[col].mean()
                row[col + "_run_std"] = float(rm.std(ddof=1))
        # pass^k style consistency: question correct in all runs
        if len(runs) > 1:
            row["pass_all_runs"] = float((g.groupby("id")["correct"].min() == 1).mean())
            row["pass_any_run"] = float((g.groupby("id")["correct"].max() == 1).mean())
        row["selective_acc"] = float(g.loc[g.answered == 1, "correct"].mean()) if (g.answered == 1).any() else np.nan
        row["format_errors_per_q"] = float(g["format_errors"].mean())
        if g["ver_score"].notna().any():
            cal = calibration(g["ver_score"].values, g["scored_correct"].values)
            row.update({"ver_ece": cal["ece"], "ver_brier": cal["brier"], "ver_auroc": cal["auroc"]})
            row["pre_verifier_acc"] = float(g["pre_correct"].mean())
        out.append(row)
    return pd.DataFrame(out).set_index("exp")


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    exps = set(df["exp"])
    for a, b in PAIRS:
        if a not in exps or b not in exps:
            continue
        # only the runs both systems have: a variant judges the agent answers of the same run
        shared = set(df.loc[df.exp == a, "run"]) & set(df.loc[df.exp == b, "run"])
        A = df[(df.exp == a) & df.run.isin(shared)].groupby("id").mean(numeric_only=True)
        B = df[(df.exp == b) & df.run.isin(shared)].groupby("id").mean(numeric_only=True)
        common = A.index.intersection(B.index)
        for col in ("correct", "hallucinated", "cit_prec_sent", "total_tokens"):
            t = paired_bootstrap(A.loc[common, col].values, B.loc[common, col].values)
            rows.append({"a": a, "b": b, "metric": col, **t})
    return pd.DataFrame(rows)


def markdown_table(summ: pd.DataFrame, exps: list[str], cols=None, labels: dict | None = None) -> str:
    cols = cols or [m for m in METRICS]
    labels = labels or {}
    head = "| System | n × runs | Failed | " + " | ".join(lbl for _, lbl, _ in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 3)
    lines = [head, sep]
    for e in exps:
        if e not in summ.index:
            continue
        r = summ.loc[e]
        cells = []
        for col, _, kind in cols:
            v = _fmt(r[col], kind)
            if col == "correct" and not np.isnan(r[col + "_lo"]):
                v += f" [{_fmt(r[col + '_lo'], kind)}, {_fmt(r[col + '_hi'], kind)}]"
            if col == "correct" and f"{col}_run_std" in r and not pd.isna(r.get(f"{col}_run_std")):
                v += f" (±{100 * r[f'{col}_run_std']:.1f})"
            cells.append(v)
        lines.append(f"| `{e}`{labels.get(e, '')} | {int(r['n_questions'])} × {int(r['n_runs'])} | {int(r['n_errors'])} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_markdown(pt: pd.DataFrame) -> str:
    if pt.empty:
        return "_No comparable pairs yet._"
    lines = ["| A → B | Metric | Δ (B − A) | 95% CI | p | n |", "|---|---|---|---|---|---|"]
    for _, r in pt.iterrows():
        scale = 1 if r.metric == "total_tokens" else 100
        unit = "" if r.metric == "total_tokens" else " pp"
        lines.append(f"| `{r.a}` → `{r.b}` | {r.metric} | {scale * r['diff']:+.1f}{unit} | "
                     f"[{scale * r.lo:+.1f}, {scale * r.hi:+.1f}] | {r.p:.3f} | {r.n} |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- figures
def _style(ax, title=None, xlabel=None, ylabel=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def fig_budget(summ, budgets: dict[str, int], out: Path):
    import matplotlib.pyplot as plt
    pts = sorted([(b, e) for e, b in budgets.items() if e in summ.index])
    if len(pts) < 2:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = [b for b, _ in pts]
    for ax, (xcol, xl) in zip(axes, [(None, "Tool-call budget"), ("total_tokens", "Mean tokens per question")]):
        x = xs if xcol is None else [summ.loc[e, xcol] for _, e in pts]
        y = [100 * summ.loc[e, "correct"] for _, e in pts]
        lo = [100 * summ.loc[e, "correct_lo"] for _, e in pts]
        hi = [100 * summ.loc[e, "correct_hi"] for _, e in pts]
        ax.fill_between(x, lo, hi, color=C[0], alpha=0.15, linewidth=0)
        ax.plot(x, y, color=C[0], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=2)
        for xi, yi, (b, _) in zip(x, y, pts):
            ax.annotate(f"{b}", (xi, yi), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8, color=INK2)
        if xcol is None:
            ax.set_xscale("log", base=2)
            ax.set_xticks(xs, [str(v) for v in xs])
        _style(ax, None, xl, "Accuracy (%)")
    axes[0].set_title("Accuracy vs tool-call budget (95% CI)", color=INK, fontsize=11, loc="left")
    axes[1].set_title("Accuracy vs cost", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_pareto(summ, out: Path):
    import matplotlib.pyplot as plt
    if len(summ) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    d = summ.sort_values("total_tokens")
    best, front = -1, []
    for e, r in d.iterrows():
        if r["correct"] > best:
            best = r["correct"]
            front.append(e)
    ax.plot(d.loc[front, "total_tokens"], 100 * d.loc[front, "correct"], color=C[0], linewidth=2, zorder=1)
    for e, r in d.iterrows():
        on = e in front
        ax.scatter(r["total_tokens"], 100 * r["correct"], s=60, color=C[0] if on else "#9c9c9c",
                   edgecolor="white", linewidth=2, zorder=2)
        ax.annotate(e, (r["total_tokens"], 100 * r["correct"]), textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color=INK if on else INK2)
    _style(ax, "All configurations: accuracy vs tokens (blue = Pareto front)", "Mean tokens per question", "Accuracy (%)")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def fig_calibration(df_exp: pd.DataFrame, exp: str, threshold: float, out: Path):
    import matplotlib.pyplot as plt
    g = df_exp[df_exp["ver_score"].notna()]
    if len(g) < 5:
        return None
    cal = calibration(g["ver_score"].values, g["scored_correct"].values)
    rc = risk_coverage(g["ver_score"].values, g["scored_correct"].values)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle="--")
    b = cal["bins"]
    ax.bar([r["conf"] for r in b], [r["acc"] for r in b], width=0.08, color=C[0], edgecolor="white", linewidth=2)
    for r in b:
        ax.annotate(f"n={r['n']}", (r["conf"], r["acc"]), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=7, color=INK2)
    _style(ax, f"Verifier calibration — {exp}\nECE {cal['ece']:.3f} · AUROC {cal['auroc']:.3f} · Brier {cal['brier']:.3f}",
           "Verifier support score", "Fraction of agent answers correct")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.08)
    ax = axes[1]
    t = [r["threshold"] for r in rc]
    ax.plot(t, [100 * r["coverage"] for r in rc], color=C[0], linewidth=2, label="Coverage (answered)")
    ax.plot(t, [100 * r["accuracy"] for r in rc], color=C[1], linewidth=2, label="Accuracy (over all questions)")
    ax.plot(t, [100 * r["hallucination_rate"] for r in rc], color=C[2], linewidth=2, label="Hallucination rate")
    sa = [np.nan if r["selective_accuracy"] is None else 100 * r["selective_accuracy"] for r in rc]
    ax.plot(t, sa, color=C[3], linewidth=2, label="Selective accuracy (answered only)")
    ax.axvline(threshold, color=INK2, linewidth=1, linestyle=":")
    _style(ax, "Abstain when score < threshold", "Abstention threshold", "%")
    ax.legend(fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


ERR_ORDER = [("correct", "Correct"), ("retrieval_miss", "Retrieval miss"),
             ("partial_retrieval", "Partial retrieval (one hop)"), ("reasoning_error", "Reasoning error"),
             ("near_miss_format", "Near miss (F1≥0.5)"), ("no_answer_format", "No answer / format / system"),
             ("abstained_correct_pre", "Abstained (was right)"), ("abstained_wrong_pre", "Abstained (was wrong)")]


def error_table(df: pd.DataFrame) -> pd.DataFrame:
    cat = df["error_category"].replace({"reasoning_budget_exhausted": "reasoning_error",
                                        "system_error": "no_answer_format"})
    t = pd.crosstab(df["exp"], cat, normalize="index")
    return t.reindex(columns=[k for k, _ in ERR_ORDER], fill_value=0.0)


def error_markdown(tab: pd.DataFrame) -> str:
    lines = ["| System | " + " | ".join(lbl for _, lbl in ERR_ORDER) + " |", "|" + "---|" * (len(ERR_ORDER) + 1)]
    for e, r in tab.iterrows():
        lines.append(f"| `{e}` | " + " | ".join(f"{100 * r[k]:.1f}" for k, _ in ERR_ORDER) + " |")
    return "\n".join(lines)


def fig_errors(tab: pd.DataFrame, exps: list[str], out: Path):
    import matplotlib.pyplot as plt
    exps = [e for e in exps if e in tab.index]
    if not exps:
        return None
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(exps) + 1.6))
    left = np.zeros(len(exps))
    for i, (k, lbl) in enumerate(ERR_ORDER):
        v = tab.loc[exps, k].values * 100
        ax.barh(exps, v, left=left, color=C[i], edgecolor="white", linewidth=2, label=lbl, height=0.7)
        left += v
    ax.invert_yaxis()
    _style(ax, "Outcome taxonomy per system (% of questions)", "% of questions")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- entry
def _metas(results_dir: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(results_dir.glob("*/run0/meta*.json")):
        out[f.parent.parent.name] = json.loads(f.read_text(encoding="utf-8"))
    return out


def mixed_settings(results_dir: Path) -> list[str]:
    """Experiments whose parts (teammates' shards, extra runs) were not produced the same way."""
    out = []
    for exp_dir in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        seen: dict[str, set] = {}
        for f in exp_dir.glob("run*/meta*.json"):
            m = json.loads(f.read_text(encoding="utf-8"))
            for key in ("model", "verifier_model", "config_hash", "eval_fingerprint", "corpus_fingerprint"):
                if m.get(key):
                    seen.setdefault(key, set()).add(str(m[key]))
        differing = [f"{k}: {', '.join(sorted(v))}" for k, v in seen.items() if len(v) > 1]
        if differing:
            out.append(f"`{exp_dir.name}` mixes different settings ({'; '.join(differing)})")
    return out


def analyze(results_dir: str | Path, out_dir: str | Path | None = None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    results_dir = Path(results_dir)
    out_dir = Path(out_dir or results_dir / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    df, errs = score_all(results_dir)
    if df.empty:
        raise SystemExit(f"No results found under {results_dir}")
    df.to_csv(out_dir / "per_question.csv", index=False)
    summ = summarize(df, errs)
    summ.to_csv(out_dir / "summary.csv")
    summ0 = summarize(df[df.run == 0], errs)
    summ0.to_csv(out_dir / "summary_run0.csv")
    pt = paired_tests(df)
    pt.to_csv(out_dir / "paired.csv", index=False)
    etab = error_table(df)
    etab.to_csv(out_dir / "errors.csv")
    metas = _metas(results_dir)
    exps_def = load_experiments()
    groups: dict[str, list[str]] = {}
    for e, d in exps_def.items():
        for gname in d.get("group", []):
            groups.setdefault(gname, []).append(e)
    known = set(exps_def)
    extra = [e for e in summ.index if e not in known]
    if extra:
        groups["other"] = extra

    md = [f"# Results ({pd.Timestamp.now():%Y-%m-%d %H:%M})\n",
          "Acc = strict answer match, mean with 95% bootstrap CI over questions (± = std across runs). "
          "All rates in %. Halluc. = answered but wrong (over all questions). Failed = runs that ended in an "
          "error and are not in the other columns.\n"]
    for warning in mixed_settings(results_dir):
        print(f"[analyze] WARNING: {warning}")
        md.append(f"**WARNING: {warning}. Do not report these numbers.**\n")
    tables = {}
    for gname in GROUP_ORDER + [g for g in groups if g not in GROUP_ORDER]:
        exps = [e for e in groups.get(gname, []) if e in summ.index]
        labels = None
        if gname == "stretch":  # the English systems the stretch runs are compared with, first run
            exps = [e for e in ("agentic_verify", "crossling_hy", "crossling_hy_names", "agentic", "react_mode")
                    if e in summ.index]
        if gname == "budget":  # sort by budget and say it in the row, so the default (agentic = 8) is not a puzzle
            size = {e: int(metas[e]["config"]["system"]["max_tool_calls"]) for e in exps if e in metas}
            exps = sorted(exps, key=lambda e: size.get(e, 99))
            labels = {e: f" (= budget {b})" for e, b in size.items() if not e.endswith(f"_{b}")}
        if exps:
            # the main group shows every system's mean over its own runs; the other groups compare single-run
            # variants, so every row there is the first run (the agent answers the variants judge are the same)
            table_summ = summ if gname == "main" else summ0
            tables[gname] = markdown_table(table_summ, exps, [m for m in METRICS if m[0] in REPORT_COLUMNS], labels)
            md += [f"\n## {gname}\n", markdown_table(table_summ, exps, None, labels)]
    md += ["\n## Paired comparisons (paired bootstrap over shared questions)\n", paired_markdown(pt)]
    md += ["\n## Outcome taxonomy (% of questions)\n", error_markdown(etab)]
    figs = {}
    budgets = {e: int(m["config"]["system"]["max_tool_calls"]) for e, m in metas.items()
               if e in set(groups.get("budget", [])) and m["config"]["system"]["type"] == "agentic"}
    figs["budget"] = fig_budget(summ0, budgets, out_dir / "budget_sweep.png")
    other_language = [e for e, m in metas.items() if m.get("config", {}).get("data", {}).get("question_lang", "en") != "en"]
    figs["pareto"] = fig_pareto(summ0.drop(index=other_language, errors="ignore"), out_dir / "pareto_all.png")
    shown = [e for e in ("closed_book", "rag", "agentic", "agentic_verify", "agentic_verify_per_claim",
                         "agentic_verify_ultra", "rag_verify", "crossling_hy", "crossling_hy_names") if e in summ.index]
    figs["errors"] = fig_errors(etab, shown, out_dir / "error_taxonomy.png")  # all systems: results.md
    cal_rows = {}
    for e in summ.index:
        g = df[df.exp == e]
        if g["ver_score"].notna().sum() >= 5:
            thr = float(metas.get(e, {}).get("config", {}).get("system", {}).get("verifier", {}).get("abstain_threshold", 0.5))
            figs[f"calibration_{e}"] = fig_calibration(g, e, thr, out_dir / f"calibration_{e}.png")
            rc = risk_coverage(g["ver_score"].values, g["scored_correct"].values)
            cal_rows[e] = rc
            pd.DataFrame(rc).to_csv(out_dir / f"risk_coverage_{e}.csv", index=False)
    if not errs.empty:
        errs.to_csv(out_dir / "run_errors.csv", index=False)
        md += [f"\n**{len(errs)} questions ended in errors** (excluded; see run_errors.csv). Re-run to resume them."]
    (out_dir / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    info = {"summary": summ.reset_index().to_dict(orient="records"), "tables": tables,
            "paired": paired_markdown(pt[pt.metric.isin(["correct", "hallucinated"]) & pd.Series(
                [(a, b) in REPORT_PAIRS for a, b in zip(pt.a, pt.b)], index=pt.index)] if not pt.empty else pt),
            "figures": {k: str(v) for k, v in figs.items() if v},
            "metas": {e: {k: m.get(k) for k in ("model", "verifier_model", "endpoint", "started", "finished",
                                               "wall_clock_s", "config_hash", "versions")} for e, m in metas.items()},
            "n_errors": int(len(errs))}
    (out_dir / "summary.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(f"[analyze] {len(summ)} experiments -> {out_dir}/results.md")
    return info
