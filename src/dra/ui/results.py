"""Saved test results (from `dra analyze`) for the web app. Reads files only."""
from __future__ import annotations

import csv
import html
from pathlib import Path

SYSTEMS = [  # experiment name, label shown to people; in the order of the chart
    ("closed_book", "No documents (memory only)"),
    ("rag", "Single search"),
    ("rag_verify", "Single search + checker"),
    ("agentic", "Agent"),
    ("agentic_verify", "Agent + checker"),
    ("agentic_verify_per_claim", "Agent + checker, one claim at a time"),
    ("agentic_verify_revise", "Agent + checker, tries again"),
    ("agentic_verify_ultra", "Agent + larger checker model"),
    ("crossling_hy", "Armenian questions, agent + checker"),
    ("crossling_hy_names", "Armenian + English names, agent + checker"),
]
FULL_SET = 200  # rows from a partial run are not comparable, so they are left out


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(row: dict, key: str) -> float | None:
    try:
        v = float(row.get(key, ""))
    except ValueError:
        return None
    return None if v != v else v


def load_stats(results_dir: str | Path) -> dict[str, dict]:
    """Per system: share right / wrong / withheld over all questions, for complete runs only."""
    out = {}
    for r in _rows(Path(results_dir) / "analysis" / "summary.csv"):
        n, right = _num(r, "n_questions"), _num(r, "correct")
        if right is None or n != FULL_SET:
            continue
        s = {"right": right, "lo": _num(r, "correct_lo"), "hi": _num(r, "correct_hi"),
             "wrong": _num(r, "hallucinated") or 0.0, "withheld": _num(r, "abstained") or 0.0,
             "tokens": _num(r, "total_tokens"), "seconds": _num(r, "est_wall_s")}
        before = _num(r, "pre_verifier_acc")
        if s["withheld"] > 0 and before is not None:
            s["passed_right"] = right / (1 - s["withheld"])
            s["withheld_were_right"] = max(0.0, before - right) / s["withheld"]
        out[r["exp"]] = s
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def _bar(label: str, s: dict) -> str:
    parts = [("right", "Right", s["right"]), ("held", "Withheld", s["withheld"]), ("wrong", "Wrong", s["wrong"])]
    segs = "".join(
        f'<span class="seg {cls}" style="flex:{v:.4f}" title="{name}: {_pct(v)} of questions">'
        f'{_pct(v) if v >= 0.07 else ""}</span>' for cls, name, v in parts if v >= 0.005)
    return f'<div class="bar-row"><div class="bar-label">{html.escape(label)}</div><div class="bar">{segs}</div></div>'


def _retrieval_table(results_dir: Path) -> str:
    rows = _rows(results_dir / "retrieval_eval" / "retrieval.csv")
    if not rows:
        return ""
    names = {"bm25": "Keyword (BM25)", "dense": "Meaning (dense vectors)", "hybrid": "Both combined (hybrid)"}
    body = "".join(
        f"<tr><th scope='row'>{html.escape(names.get(r['retriever'], r['retriever']))}</th>"
        f"<td>{'yes' if r['rerank'] == 'True' else 'no'}</td><td>{_pct(float(r['recall@2']))}</td>"
        f"<td>{_pct(float(r['recall@5']))}</td><td>{_pct(float(r['recall@10']))}</td></tr>" for r in rows)
    return ("<section class='panel'><h3>Finding the right paragraphs</h3>"
            "<p class='muted'>Share of the needed paragraphs found in the top 2, 5 and 10 search results, "
            "searching with the question itself.</p><div class='scroll'><table><thead><tr><th>Search method</th>"
            "<th>Reranker</th><th>Top 2</th><th>Top 5</th><th>Top 10</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div></section>")


def render_results(results_dir: str | Path) -> str:
    results_dir = Path(results_dir)
    stats = load_stats(results_dir)
    if not stats:
        return ("<section class='panel'><h3>No saved results yet</h3><p class='muted'>Run the experiments, then "
                "<code>dra analyze</code>, and reload this page.</p></section>")
    shown = [(label, stats[exp]) for exp, label in SYSTEMS if exp in stats]
    legend = ("<div class='legend'><span><i class='right'></i>Right answer</span>"
              "<span><i class='held'></i>Withheld by the checker</span><span><i class='wrong'></i>Wrong answer</span></div>")
    table = "".join(
        f"<tr><th scope='row'>{html.escape(label)}</th><td>{_pct(s['right'])} "
        f"<span class='muted'>({_pct(s['lo'])}–{_pct(s['hi'])})</span></td><td>{_pct(s['withheld'])}</td>"
        f"<td>{_pct(s['wrong'])}</td><td>{s['tokens']:,.0f}</td><td>{s['seconds']:.1f} s</td></tr>"
        for label, s in shown)
    return (f"<section class='panel'><h3>Outcomes on {FULL_SET} test questions</h3>{legend}"
            f"<div class='bars'>{''.join(_bar(label, s) for label, s in shown)}</div>"
            "<details><summary>Show the numbers</summary><div class='scroll'><table><thead><tr><th>System</th>"
            "<th>Right (95% interval)</th><th>Withheld</th><th>Wrong</th><th>Tokens per question</th>"
            f"<th>Time per question</th></tr></thead><tbody>{table}</tbody></table></div></details></section>"
            + _retrieval_table(results_dir))
