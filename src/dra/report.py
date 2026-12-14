"""Fill report/report_template.md with the numbers from results/analysis/summary.json.

Only factual sentences are generated automatically (deltas, CIs, p-values). Interpretation is
left to the authors in the sections marked ✍️.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .config import ROOT

NOT_RUN = "_Not run yet — run `dra suite --group {g}` then `dra analyze && dra report`._"


def _s(summary: list[dict]) -> dict[str, dict]:
    return {r["exp"]: r for r in summary}


def _pp(x):
    return f"{100 * x:.1f}%"


def key_findings(S: dict[str, dict], paired: list[dict]) -> str:
    out = []
    for exp in ("rag", "agentic", "agentic_verify"):
        if exp in S:
            r = S[exp]
            out.append(f"- `{exp}`: accuracy {_pp(r['correct'])} (95% CI {_pp(r['correct_lo'])}–{_pp(r['correct_hi'])}), "
                       f"hallucination rate {_pp(r['hallucinated'])}, sentence-level citation precision "
                       f"{_pp(r['cit_prec_sent']) if r['cit_prec_sent'] == r['cit_prec_sent'] else '–'}, "
                       f"{r['llm_calls']:.1f} LLM calls and {r['total_tokens']:,.0f} tokens per question.")
    for p in paired:
        if p["metric"] in ("correct", "hallucinated") and (p["a"], p["b"]) in {("rag", "agentic"), ("agentic", "agentic_verify")}:
            sig = "significant at α=0.05" if p["p"] < 0.05 else "not significant at α=0.05"
            out.append(f"- `{p['a']}` → `{p['b']}`: {p['metric']} {100 * p['diff']:+.1f} pp "
                       f"(95% CI {100 * p['lo']:+.1f} to {100 * p['hi']:+.1f}, p={p['p']:.3f}, {sig}).")
    if "agentic_verify" in S and "ver_auroc" in S["agentic_verify"]:
        r = S["agentic_verify"]
        out.append(f"- Verifier score vs. correctness of the agent's answer: AUROC {r['ver_auroc']:.3f}, "
                   f"ECE {r['ver_ece']:.3f}, Brier {r['ver_brier']:.3f}.")
    return "\n".join(out) or "_No results yet._"


def build_report(results_dir: str | Path, out: str | Path | None = None) -> Path:
    results_dir = Path(results_dir)
    info = json.loads((results_dir / "analysis" / "summary.json").read_text())
    import pandas as pd
    paired = pd.read_csv(results_dir / "analysis" / "paired.csv").to_dict(orient="records") \
        if (results_dir / "analysis" / "paired.csv").stat().st_size > 1 else []
    S = _s(info["summary"])
    tpl = (ROOT / "report" / "report_template.md").read_text()
    out = Path(out or ROOT / "report" / "report.md")
    figdir = out.parent / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    figs = {}
    for k, p in info["figures"].items():
        if p and Path(p).exists():
            shutil.copy(p, figdir / Path(p).name)
            figs[k] = f"figures/{Path(p).name}"
    metas = info.get("metas", {})
    m0 = metas.get("agentic_verify") or metas.get("agentic") or (next(iter(metas.values())) if metas else {})
    corpus_meta = ROOT / "data" / "index" / "meta.json"
    n_docs = json.loads(corpus_meta.read_text())["n_docs"] if corpus_meta.exists() else "?"
    n_q = max((r["n_questions"] for r in info["summary"]), default=0)

    def fig(key, caption):
        return f"![{caption}]({figs[key]})\n\n*{caption}*" if key in figs else "_Figure not available yet._"

    cal_figs = "\n\n".join(fig(k, f"Verifier calibration and abstention trade-off ({k.split('_', 1)[1]}).")
                           for k in figs if k.startswith("calibration_")) or "_Run a verifier experiment first._"
    repl = {
        "{{DATE}}": time.strftime("%Y-%m-%d"),
        "{{MODEL}}": str(m0.get("model", "?")),
        "{{VERIFIER_MODEL}}": str(m0.get("verifier_model", "?")),
        "{{ENDPOINT}}": str(m0.get("endpoint", "?")),
        "{{N_QUESTIONS}}": str(n_q),
        "{{N_DOCS}}": f"{n_docs:,}" if isinstance(n_docs, int) else str(n_docs),
        "{{KEY_FINDINGS}}": key_findings(S, paired),
        "{{TABLE_MAIN}}": info["tables"].get("main", NOT_RUN.format(g="main")),
        "{{TABLE_RETRIEVER}}": info["tables"].get("retriever", NOT_RUN.format(g="retriever")),
        "{{TABLE_BUDGET}}": info["tables"].get("budget", NOT_RUN.format(g="budget")),
        "{{TABLE_VERIFIER}}": info["tables"].get("verifier", NOT_RUN.format(g="verifier")),
        "{{TABLE_STRETCH}}": info["tables"].get("stretch", NOT_RUN.format(g="stretch")),
        "{{PAIRED}}": info["paired"],
        "{{FIG_BUDGET}}": fig("budget", "Accuracy against the tool-call budget and against tokens per question."),
        "{{FIG_PARETO}}": fig("pareto", "Accuracy against mean tokens per question for every configuration."),
        "{{FIG_ERRORS}}": fig("errors", "Outcome taxonomy per system."),
        "{{FIG_CALIBRATION}}": cal_figs,
        "{{ERRORS_TABLE}}": (results_dir / "analysis" / "results.md").read_text().split("## Outcome taxonomy (% of questions)")[-1].split("\n**")[0].strip()
        if (results_dir / "analysis" / "results.md").exists() else "",
        "{{VERSIONS}}": "\n".join(f"- `{k}` {v}" for k, v in (m0.get("versions") or {}).items()),
        "{{RUN_DATES}}": "\n".join(f"- `{e}`: {m.get('started')} → {m.get('finished')} "
                                   f"(model `{m.get('model')}`, config `{m.get('config_hash')}`)" for e, m in metas.items()),
        "{{N_ERRORS}}": str(info.get("n_errors", 0)),
    }
    for k, v in repl.items():
        tpl = tpl.replace(k, v)
    out.write_text(tpl)
    print(f"[report] wrote {out} (figures in {figdir})")
    return out
