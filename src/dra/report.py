"""Fill report/report_template.md with the numbers from results/analysis/summary.json.

Only factual sentences are generated automatically (deltas, CIs, p-values). Interpretation is
left to the authors in the sections marked ✍️.
"""
from __future__ import annotations

import hashlib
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


def write_keeping_edits(out: Path, text: str) -> Path:
    """Write the report, but never over a copy that someone has edited by hand."""
    stamp = out.with_name(f".{out.name}.sha256")  # hash of what this command wrote last
    if out.exists():
        current = hashlib.sha256(out.read_bytes()).hexdigest()
        if not stamp.exists() or stamp.read_text(encoding="utf-8").strip() != current:
            fresh = out.with_name(f"{out.stem}.generated{out.suffix}")
            fresh.write_text(text, encoding="utf-8")
            print(f"[report] {out.name} has hand edits and was NOT overwritten. New numbers are in {fresh}")
            return fresh
    out.write_text(text, encoding="utf-8")
    stamp.write_text(hashlib.sha256(out.read_bytes()).hexdigest(), encoding="utf-8")
    return out


def run_summary(metas: dict, detail_path: Path) -> str:
    """One paragraph for the report; the per-experiment list (dates, model, config hash) goes to a file."""
    rows = sorted(metas.items())
    detail_path.write_text("# Run metadata\n\n" + "\n".join(
        f"- `{e}`: {m.get('started')} → {m.get('finished')} (model `{m.get('model')}`, "
        f"verifier `{m.get('verifier_model')}`, config `{m.get('config_hash')}`)" for e, m in rows) + "\n", encoding="utf-8")
    starts = [str(m.get("started")) for _, m in rows if m.get("started")]
    ends = [str(m.get("finished")) for _, m in rows if m.get("finished")]
    models = sorted({str(m.get("model")) for _, m in rows})
    verifiers = sorted({str(m.get("verifier_model")) for _, m in rows if m.get("verifier_model")})
    span = f"from {min(starts)} to {max(ends)}" if starts and ends else "dates not recorded"
    return (f"{len(rows)} experiment folders were run {span}, with policy model {', '.join(f'`{x}`' for x in models)}"
            + (f" and verifier model {', '.join(f'`{x}`' for x in verifiers)}" if verifiers else "")
            + f". Each folder's start and end time, model and configuration hash are listed in "
              f"`report/run_metadata.md` and stored in `results/<experiment>/run*/meta.json`.")


def key_findings(S: dict[str, dict], paired: list[dict]) -> str:
    out = []
    for exp in ("closed_book", "rag", "agentic", "agentic_verify"):
        if exp in S:
            r = S[exp]
            withheld = f", {_pp(r['abstained'])} withheld" if r["abstained"] > 0 else ""
            out.append(f"- `{exp}`: {_pp(r['correct'])} right (95% CI {_pp(r['correct_lo'])}–{_pp(r['correct_hi'])}), "
                       f"{_pp(r['hallucinated'])} wrong{withheld}, {r['total_tokens']:,.0f} tokens per question.")
    return "\n".join(out) or "_No results yet._"


def build_report(results_dir: str | Path, out: str | Path | None = None) -> Path:
    results_dir = Path(results_dir)
    info = json.loads((results_dir / "analysis" / "summary.json").read_text(encoding="utf-8"))
    import pandas as pd
    paired = pd.read_csv(results_dir / "analysis" / "paired.csv").to_dict(orient="records") \
        if (results_dir / "analysis" / "paired.csv").stat().st_size > 1 else []
    S = _s(info["summary"])
    tpl = (ROOT / "report" / "report_template.md").read_text(encoding="utf-8")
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
    n_docs = json.loads(corpus_meta.read_text(encoding="utf-8"))["n_docs"] if corpus_meta.exists() else "?"
    n_q = max((r["n_questions"] for r in info["summary"]), default=0)

    def fig(key, caption):
        return f"![{caption}]({figs[key]})\n\n*{caption}*" if key in figs else "_Figure not available yet._"

    cal_figs = "\n\n".join(fig(k, f"Verifier calibration and abstention trade-off ({k.split('_', 1)[1]}).")
                           for k in figs if k == "calibration_agentic_verify") or "_Run a verifier experiment first._"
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
        "{{ERRORS_TABLE}}": (results_dir / "analysis" / "results.md").read_text(encoding="utf-8").split("## Outcome taxonomy (% of questions)")[-1].split("\n**")[0].strip()
        if (results_dir / "analysis" / "results.md").exists() else "",
        "{{VERSIONS}}": ", ".join(f"{k} {v}" for k, v in (m0.get("versions") or {}).items()),
        "{{RUN_DATES}}": run_summary(metas, out.parent / "run_metadata.md"),
        "{{N_ERRORS}}": str(info.get("n_errors", 0)),
    }
    for k, v in repl.items():
        tpl = tpl.replace(k, v)
    out = write_keeping_edits(out, tpl)
    print(f"[report] wrote {out} (figures in {figdir})")
    return out
