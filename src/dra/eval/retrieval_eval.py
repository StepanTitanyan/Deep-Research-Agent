"""Retrieval-only ablation: are the gold paragraphs among the top k results for the question itself?

No LLM calls, so it is free. It is a lower bound for the agent, which can search again with the
bridge entity, but it isolates the effect of the retriever and the reranker.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..data import read_jsonl
from ..retrieval import Corpus, Retriever
from .metrics import bootstrap_ci

VARIANTS = tuple((name, rerank) for name in ("bm25", "dense", "hybrid") for rerank in (False, True))


def evaluate_retrieval(cfg: dict, out_dir: str | Path, ks: tuple[int, ...] = (2, 5, 10),
                       limit: int | None = None, variants=VARIANTS) -> list[dict]:
    questions = read_jsonl(cfg["data"]["eval_path"])[: limit or None]
    corpus = Corpus.load(cfg["data"]["corpus_path"])
    retriever = Retriever(corpus, cfg["retrieval"])
    rows = []
    for name, rerank in variants:
        recall = {k: [] for k in ks}
        both = {k: [] for k in ks}
        for q in questions:
            gold = set(q["gold_titles"])
            hits = retriever.search_ids(q["question"], max(ks), retriever=name, rerank=rerank)
            titles = [corpus.docs[i]["doc_id"] for i, _ in hits]
            for k in ks:
                found = gold & set(titles[:k])
                recall[k].append(len(found) / len(gold))
                both[k].append(float(found == gold))
        row = {"retriever": name, "rerank": rerank, "n": len(questions)}
        for k in ks:
            row[f"recall@{k}"], row[f"recall@{k}_lo"], row[f"recall@{k}_hi"] = bootstrap_ci(recall[k])
            row[f"both@{k}"] = float(np.mean(both[k]))
        rows.append(row)
        print(f"[retrieval] {name:<7} rerank={'on ' if rerank else 'off'} "
              + "  ".join(f"recall@{k} {100 * row[f'recall@{k}']:.1f}" for k in ks))

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "retrieval.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"Gold-paragraph recall for {len(questions)} questions, searching once with the question "
             f"(95% bootstrap CI). `both@k` = share of questions with every gold paragraph in the top k.", "",
             "| Retriever | Reranker | " + " | ".join(f"recall@{k}" for k in ks) + " | "
             + " | ".join(f"both@{k}" for k in ks) + " |",
             "|" + "---|" * (2 + 2 * len(ks))]
    for r in rows:
        cells = [f"{100 * r[f'recall@{k}']:.1f} [{100 * r[f'recall@{k}_lo']:.1f}, {100 * r[f'recall@{k}_hi']:.1f}]"
                 for k in ks] + [f"{100 * r[f'both@{k}']:.1f}" for k in ks]
        lines.append(f"| {r['retriever']} | {'on' if r['rerank'] else 'off'} | " + " | ".join(cells) + " |")
    (out_dir / "retrieval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[retrieval] wrote {out_dir / 'retrieval.md'}")
    return rows
