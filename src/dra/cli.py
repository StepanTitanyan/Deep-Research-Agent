"""Command-line entry point: `dra <command>` (or `python -m dra.cli <command>`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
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
    print(f"plain reply ({time.time() - t0:.1f}s, {r.prompt_tokens}+{r.completion_tokens} tok, "
          f"finish={r.finish_reason}, reasoning={'yes' if r.reasoning else 'no'}): {r.content[:100]!r}")
    r = llm.chat([{"role": "user", "content": "What is the capital of France? Use the final_answer tool."}],
                 tools=[FINAL_ANSWER_TOOL], max_tokens=400, sample_key=f"check-tool-{time.time()}", tag="check")
    if r.tool_calls:
        print(f"native function calling OK: {r.tool_calls[0]['name']}({r.tool_calls[0]['arguments'][:120]})")
    else:
        print(f"NO native tool call returned (content: {r.content[:200]!r}).\n"
              f"-> set `llm.tool_mode: react` (or try another model) for agentic experiments.")
    _check_verifier(cfg, make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm)


def _check_verifier(cfg, llm):
    """One judge call on a trivial case: can the verifier read this model's replies?"""
    from .agents.common import Trace
    from .agents.verifier import Verifier
    vcfg = cfg["system"].get("verifier", {}) or {}
    verifier = Verifier(llm, None, vcfg, Trace(), f"check-{time.time()}")
    claims = ["Paris is the capital of France.", "Paris is located in Germany."]
    t0 = time.time()
    out = verifier.judge(claims, {"Paris#0": "Paris is the capital and largest city of France."}, "judge")
    got = [("unreadable" if v.get("parse_error") else v["label"]) for v in out]
    ok = got == ["SUPPORTED", "REFUTED"]
    print(f"verifier judge ({time.time() - t0:.1f}s): {got} -> "
          f"{'OK' if ok else 'PROBLEM: expected SUPPORTED, REFUTED. Check max_tokens, reasoning or the model'}")


def cmd_ask(args):
    from .llm import make_llm
    from .pipeline import answer_question
    from .tools import ToolClient
    cfg = _cfg(args)
    llm = make_llm(cfg["llm"])
    vllm = make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm
    # a stable id, so that asking the same question again is answered from the cache
    q = {"id": f"ask-{hashlib.sha256(args.question.encode('utf-8')).hexdigest()[:10]}",
         "question": args.question, "answer": ""}
    with ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], args.transport or cfg["mcp"]["transport"]) as tools:
        rec = answer_question(q, cfg, llm, vllm, tools)
    print_answer(rec)
    if args.json:
        Path(args.json).write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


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
        score = "n/a" if ver["score"] is None else f"{ver['score']:.2f}"
        print(f"\nVerifier: {ver['verdict']} (support score {score})")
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


# a bracket that holds Latin letters and no Armenian ones is an English spelling added after a name
_LATIN_BRACKET = re.compile(r"\s*\((?=[^()]*[A-Za-z])[^()԰-֏]*\)")


def _translations_from_table(args):
    """Armenian question files from a hand-checked table: id <TAB> English <TAB> Armenian with English names in brackets.

    Writes `<eval>_hy.jsonl` (Armenian only, names in Armenian script) and `<eval>_hy_names.jsonl` (brackets kept).
    """
    from .data import read_jsonl, write_jsonl
    cfg = _cfg(args)
    path = Path(cfg["data"]["eval_path"])
    rows = read_jsonl(path)
    table = {}
    for line in Path(args.file).read_text(encoding="utf-8").splitlines()[1:]:
        qid, _, text = line.split("\t")
        table[qid] = text
    missing = [r["id"] for r in rows if r["id"] not in table]
    if missing:
        raise SystemExit(f"{len(missing)} questions have no translation in {args.file}, e.g. {missing[:3]}")
    for lang, convert in (("hy", lambda t: _LATIN_BRACKET.sub("", t)), ("hy_names", lambda t: t)):
        out = path.with_name(f"{path.stem}_{lang}.jsonl")
        write_jsonl([{**r, "question_translated": convert(table[r["id"]])} for r in rows], out)
        print(f"[translate] wrote {out} ({len(rows)} questions)")


def cmd_translate(args):
    if args.file:
        return _translations_from_table(args)
    from .data import read_jsonl, write_jsonl
    from .llm import make_llm
    from .prompts import TRANSLATE_SYSTEM
    cfg = _cfg(args)
    llm = make_llm(cfg["llm"])
    path = Path(cfg["data"]["eval_path"])
    rows = read_jsonl(path)[: args.limit or None]
    failed = 0
    for i, r in enumerate(rows):
        resp = llm.chat([{"role": "system", "content": TRANSLATE_SYSTEM}, {"role": "user", "content": r["question"]}],
                        temperature=0.0, sample_key="translate", tag="translate")
        text = resp.content.strip()
        armenian = llm.provider == "mock" or args.lang != "hy" or any("԰" <= ch <= "֏" for ch in text)
        if text and armenian:
            r["question_translated"] = text
        else:
            failed += 1
        if i % 20 == 0:
            print(f"[translate] {i}/{len(rows)}: {text[:80]}")
    if failed:
        print(f"[translate] WARNING: {failed} replies were empty or not Armenian; those questions will be skipped")
    out = path.with_name(path.stem + f"_{args.lang}.jsonl")
    if args.lang == "hy":  # two variants: English spellings of names in brackets (hy_names) and Armenian only (hy)
        write_jsonl(rows, path.with_name(path.stem + "_hy_names.jsonl"))
        rows = [{**r, "question_translated": _LATIN_BRACKET.sub("", r["question_translated"])}
                if r.get("question_translated") else r for r in rows]
    write_jsonl(rows, out)
    print(f"[translate] wrote {out}. Hand-check a sample (e.g. 30) before reporting cross-lingual results.")


def cmd_eval_retrieval(args):
    from .eval.retrieval_eval import evaluate_retrieval
    cfg = _cfg(args)
    evaluate_retrieval(cfg, args.out or str(Path(cfg["run"]["output_dir"]) / "retrieval_eval"), limit=args.limit)


def cmd_diagnose(args):
    from .eval.diagnose import diagnose
    diagnose(args.results or _cfg(args)["run"]["output_dir"], exp=args.only, examples=args.examples)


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
    for stream in (sys.stdout, sys.stderr):  # Windows pipes default to cp1252, which lacks "↳", "≈" ...
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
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
    p = add("translate", cmd_translate, "translate eval questions (cross-lingual stretch)", exp=True)
    p.add_argument("--lang", default="hy")
    p.add_argument("--file", default=None, help="use this hand-checked translation table (TSV) instead of the model")
    p.add_argument("--limit", type=int, default=None)
    p = add("analyze", cmd_analyze, "tables, CIs, paired tests, figures -> results/analysis/", exp=True)
    p.add_argument("--results", default=None)
    p = add("report", cmd_report, "fill report/report_template.md with results", exp=True)
    p.add_argument("--results", default=None)
    p.add_argument("--out", default=None)
    p = add("eval-retrieval", cmd_eval_retrieval, "recall of gold paragraphs per retriever (no API calls)", exp=True)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None)
    p = add("diagnose", cmd_diagnose, "why does the verifier accept or reject? (reads saved results)", exp=True)
    p.add_argument("--results", default=None)
    p.add_argument("--only", default=None, help="one experiment folder, e.g. agentic_verify")
    p.add_argument("--examples", type=int, default=3)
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
