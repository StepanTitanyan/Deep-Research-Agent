"""Command-line entry point: `dra <command>` (or `python -m dra.cli <command>`)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import DEFAULT_CONFIG, deep_merge, load_config, load_experiments


def _cfg(args, exp=None):
    ov = {}
    if getattr(args, "n", None):
        ov = deep_merge(ov, {"run": {"n_questions": args.n}})
    if getattr(args, "mock", False):
        ov = deep_merge(ov, {"llm": {"provider": "mock", "model": "mock"}})
    if getattr(args, "dense_backend", None):
        ov = deep_merge(ov, {"retrieval": {"dense_backend": args.dense_backend}})
    if getattr(args, "output_dir", None):
        ov = deep_merge(ov, {"run": {"output_dir": args.output_dir}})
    return load_config(args.config, exp=exp if exp is not None else getattr(args, "exp", None), overrides=ov)


def cmd_download(args):
    from .data import download
    download(_cfg(args)["data"]["hotpot_path"])


def cmd_prepare(args):
    from .data import prepare
    prepare(_cfg(args))


def cmd_index(args):
    from .retrieval import build_index
    cfg = _cfg(args)
    build_index(cfg["data"]["corpus_path"], cfg["retrieval"], tuple(args.which.split(",")))


def cmd_serve(args):
    from .mcp_server import main
    main(["--config", str(args.config)] + (["--exp", args.exp] if args.exp else []) + ["--transport", args.transport])


def cmd_check(args):
    """Ping the configured endpoint: plain reply + one function call."""
    from .llm import make_llm
    from .prompts import FINAL_ANSWER_TOOL
    cfg = _cfg(args)
    llm = make_llm(cfg["llm"])
    print(f"model={llm.model} base_url={llm.base_url}")
    t0 = time.time()
    r = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=200,
                 sample_key=f"check-{time.time()}", tag="check")
    print(f"plain reply ({time.time() - t0:.1f}s, {r.prompt_tokens}+{r.completion_tokens} tok): {r.content[:100]!r}")
    r = llm.chat([{"role": "user", "content": "What is the capital of France? Use the final_answer tool."}],
                 tools=[FINAL_ANSWER_TOOL], max_tokens=400, sample_key=f"check-tool-{time.time()}", tag="check")
    if r.tool_calls:
        print(f"native function calling OK: {r.tool_calls[0]['name']}({r.tool_calls[0]['arguments'][:120]})")
    else:
        print(f"NO native tool call returned (content: {r.content[:200]!r}).\n"
              f"-> set `llm.tool_mode: react` (or try another model) for agentic experiments.")


def cmd_ask(args):
    from .llm import make_llm
    from .pipeline import answer_question
    from .tools import ToolClient
    cfg = _cfg(args)
    llm = make_llm(cfg["llm"])
    vllm = make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm
    q = {"id": f"ask-{abs(hash(args.question)) % 10**8}", "question": args.question, "answer": ""}
    with ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], args.transport or cfg["mcp"]["transport"]) as tools:
        rec = answer_question(q, cfg, llm, vllm, tools)
    print_answer(rec)
    if args.json:
        Path(args.json).write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str))


def print_answer(rec: dict) -> None:
    print("\n" + "=" * 80)
    print(f"Q: {rec['question']}")
    if rec["abstained"]:
        print(f"A: [abstained — could not verify '{rec['pre_verifier_answer']}']")
    else:
        print(f"A: {rec['answer']}")
    if rec.get("justification"):
        print(f"   because: {rec['justification']}")
    ver = rec.get("verification")
    if ver:
        print(f"\nVerifier: {ver['verdict']} (support score {ver['score']:.2f})")
        for v in ver["claims"]:
            print(f"  [{v['label']:<15}] p={v['support_probability']:.2f}  {v['claim']}")
            for e in v["evidence"]:
                print(f"        ↳ {e}")
    else:
        print(f"Citations: {', '.join(rec['citations']) or '(none)'}")
    c = rec["cost"]
    print(f"\nCost: {c['llm_calls']} LLM calls, {c['total_tokens']} tokens, {c['tool_calls']} tool calls, "
          f"~{c['est_wall_s']:.1f}s")


def cmd_run(args):
    from .eval.runner import run_experiment
    cfg = _cfg(args)
    run_experiment(cfg, limit=args.limit, runs=args.runs, shard=args.shard, transport=args.transport)


def cmd_suite(args):
    from .eval.runner import run_experiment
    exps = [e for e, d in load_experiments().items() if args.group in d.get("group", [])]
    print(f"[suite] {args.group}: {exps}")
    for e in exps:
        cfg = _cfg(args, exp=e)
        run_experiment(cfg, limit=args.limit, runs=args.runs, shard=args.shard, transport=args.transport)


def cmd_translate(args):
    from .data import read_jsonl, write_jsonl
    from .llm import make_llm
    from .prompts import TRANSLATE_SYSTEM
    cfg = _cfg(args)
    llm = make_llm(cfg["llm"])
    path = Path(cfg["data"]["eval_path"])
    rows = read_jsonl(path)[: args.limit or None]
    for i, r in enumerate(rows):
        resp = llm.chat([{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": r["question"]}],
                        temperature=0.0, sample_key="translate", tag="translate")
        r["question_translated"] = resp.content.strip()
        if i % 20 == 0:
            print(f"[translate] {i}/{len(rows)}: {r['question_translated'][:80]}")
    out = path.with_name(path.stem + f"_{args.lang}.jsonl")
    write_jsonl(rows, out)
    print(f"[translate] wrote {out}. Hand-check a sample (e.g. 30) before reporting cross-lingual results.")


def cmd_analyze(args):
    from .eval.analyze import analyze
    analyze(args.results or _cfg(args)["run"]["output_dir"])


def cmd_report(args):
    from .report import build_report
    build_report(args.results or _cfg(args)["run"]["output_dir"], args.out)


def cmd_estimate(args):
    from .eval.estimate import estimate
    estimate(args.config, args.groups.split(","), args.runs, args.rpm, args.n)


def cmd_gym_export(args):
    from .gym_export import export_tasks
    cfg = _cfg(args)
    export_tasks(cfg, args.out)


def cmd_ui(args):
    from .ui.app import launch
    launch(_cfg(args), share=args.share, port=args.port)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="dra", description="Deep-research agent with verified answers (Project A)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_, exp=False):
        p = sub.add_parser(name, help=help_)
        p.set_defaults(fn=fn)
        if exp:
            p.add_argument("--exp", default=None, help="experiment name from configs/experiments.yaml")
            p.add_argument("--mock", action="store_true", help="use the offline mock LLM (testing only)")
            p.add_argument("--output-dir", default=None)
        return p

    add("download", cmd_download, "download HotpotQA dev (distractor)")
    p = add("prepare", cmd_prepare, "sample eval questions + build the corpus file")
    p.add_argument("--n", type=int, default=None, help="number of eval questions (default: config)")
    p = add("index", cmd_index, "build BM25 + dense indexes")
    p.add_argument("--which", default="bm25,dense")
    p.add_argument("--dense-backend", default=None, choices=["sentence-transformers", "lsa"])
    p = add("serve", cmd_serve, "run the MCP retrieval server standalone", exp=True)
    p.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http", "sse"])
    add("check", cmd_check, "test the LLM endpoint and native function calling", exp=True)
    p = add("ask", cmd_ask, "answer one question (CLI demo)", exp=True)
    p.add_argument("question")
    p.add_argument("--transport", default=None)
    p.add_argument("--json", default=None, help="also save the full record to this file")
    for name, fn, h in [("run", cmd_run, "run one experiment"), ("suite", cmd_suite, "run every experiment in a group")]:
        p = add(name, fn, h, exp=True)
        if name == "suite":
            p.add_argument("--group", required=True)
        p.add_argument("--limit", type=int, default=None, help="only the first N questions (debugging)")
        p.add_argument("--runs", type=int, default=None, help="override run.n_runs")
        p.add_argument("--shard", default=None, help="i/n: this machine runs questions i, i+n, ... (merge is automatic)")
        p.add_argument("--transport", default=None, choices=["stdio", "inprocess"])
    p = add("translate", cmd_translate, "machine-translate eval questions (cross-lingual stretch)", exp=True)
    p.add_argument("--lang", default="hy")
    p.add_argument("--limit", type=int, default=None)
    p = add("analyze", cmd_analyze, "tables, CIs, paired tests, figures -> results/analysis/", exp=True)
    p.add_argument("--results", default=None)
    p = add("report", cmd_report, "fill report/report_template.md with results", exp=True)
    p.add_argument("--results", default=None)
    p.add_argument("--out", default=None)
    p = add("estimate", cmd_estimate, "estimate API calls / time for experiment groups")
    p.add_argument("--groups", default="main,retriever,budget,verifier")
    p.add_argument("--runs", type=int, default=None)
    p.add_argument("--rpm", type=float, default=None)
    p.add_argument("--n", type=int, default=None)
    p = add("gym-export", cmd_gym_export, "export eval tasks as a NeMo Gym JSONL", exp=True)
    p.add_argument("--out", default="nemo_gym_env/hotpot_verified/data/eval.jsonl")
    p = add("ui", cmd_ui, "Gradio chat UI", exp=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
