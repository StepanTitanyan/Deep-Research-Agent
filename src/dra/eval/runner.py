"""Run an experiment over the evaluation set: resumable, shardable, throttled, fully logged."""
from __future__ import annotations

import json
import platform
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path
from urllib.parse import urlparse

from ..config import config_hash, llm_settings
from ..data import read_jsonl
from ..llm import LLMError, make_llm
from ..pipeline import answer_question
from ..tools import ToolClient

PKGS = ["openai", "mcp", "bm25s", "sentence-transformers", "transformers", "torch", "numpy", "scikit-learn"]


def versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def eval_questions(cfg: dict) -> list[dict]:
    path = Path(cfg["data"]["eval_path"])
    lang = cfg["data"].get("question_lang", "en")
    if lang != "en":
        tpath = path.with_name(path.stem + f"_{lang}.jsonl")
        if not tpath.exists():
            raise FileNotFoundError(f"{tpath} missing: run `dra translate --lang {lang}` first")
        path = tpath
    return read_jsonl(path)


def run_dir(cfg: dict, run_idx: int) -> Path:
    return Path(cfg["run"]["output_dir"]) / cfg["exp_name"] / f"run{run_idx}"


def _done_ids(d: Path) -> set[str]:
    ids = set()
    for f in d.glob("preds*.jsonl"):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                ids.add(r["id"])
    return ids


def run_experiment(cfg: dict, limit: int | None = None, runs: int | None = None, shard: str | None = None,
                   transport: str | None = None, max_consecutive_errors: int = 5) -> list[Path]:
    questions = eval_questions(cfg)
    if limit:
        questions = questions[:limit]
    part = ""
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        questions = questions[i::n]
        part = f".part{i}of{n}"
    n_runs = runs or int(cfg["run"].get("n_runs", 1))
    llm = make_llm(cfg["llm"])
    vllm = make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm
    s = llm_settings(cfg["llm"])
    paths = []
    with ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], transport or cfg["mcp"]["transport"]) as tools:
        for r in range(n_runs):
            d = run_dir(cfg, r)
            d.mkdir(parents=True, exist_ok=True)
            out_path = d / f"preds{part}.jsonl"
            done = _done_ids(d)
            todo = [q for q in questions if q["id"] not in done]
            meta = {"exp": cfg["exp_name"], "run": r, "config_hash": config_hash(cfg), "model": s["model"],
                    "endpoint": urlparse(s["base_url"] or "").netloc or cfg["llm"].get("provider"),
                    "verifier_model": llm_settings(cfg["verifier_llm"])["model"] if cfg.get("verifier_llm") else s["model"],
                    "started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_questions": len(questions),
                    "versions": versions(), "config": cfg}
            meta_path = d / f"meta{part}.json"
            if meta_path.exists():
                old = json.loads(meta_path.read_text())
                if old.get("config_hash") != meta["config_hash"] or old.get("model") != meta["model"]:
                    raise RuntimeError(f"{d} was produced with a different config or model "
                                       f"({old.get('config_hash')}/{old.get('model')} vs {meta['config_hash']}/"
                                       f"{meta['model']}). Delete it or use --output-dir.")
                meta["started"] = old.get("started", meta["started"])
            meta_path.write_text(json.dumps(meta, indent=1, default=str))
            print(f"[run] {cfg['exp_name']} run{r}: {len(todo)} to do ({len(done)} already done) -> {out_path}")
            lock = threading.Lock()
            state = {"consec": 0, "stop": False, "n": 0}
            t0 = time.time()

            def work(q):
                if state["stop"]:
                    return None
                try:
                    rec = answer_question(q, cfg, llm, vllm, tools, run_idx=r)
                    ok = True
                except LLMError as e:
                    rec = {"id": q["id"], "run": r, "error": f"LLMError: {e}"}
                    ok = False
                except Exception as e:  # keep going, but record the failure
                    rec = {"id": q["id"], "run": r, "error": f"{type(e).__name__}: {e}",
                           "traceback": traceback.format_exc()[-2000:]}
                    ok = False
                with lock:
                    with open(out_path, "a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    state["n"] += 1
                    state["consec"] = 0 if ok else state["consec"] + 1
                    if state["consec"] >= max_consecutive_errors:
                        state["stop"] = True
                        print(f"[run] {max_consecutive_errors} consecutive errors — stopping (last: {rec.get('error')})")
                    if state["n"] % 10 == 0 or not ok:
                        el = time.time() - t0
                        print(f"[run]   {state['n']}/{len(todo)} done, {el:.0f}s elapsed"
                              + ("" if ok else f" | error on {q['id']}: {rec['error'][:200]}"))
                return rec

            with ThreadPoolExecutor(max_workers=int(cfg["run"].get("concurrency", 2))) as ex:
                for _ in as_completed([ex.submit(work, q) for q in todo]):
                    pass
            meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            meta["wall_clock_s"] = round(time.time() - t0, 1)
            meta_path.write_text(json.dumps(meta, indent=1, default=str))
            paths.append(out_path)
            if state["stop"]:
                raise LLMError("Run stopped after repeated errors (quota or endpoint problem). Re-run the same "
                               "command later to resume where it stopped.")
    return paths


def load_records(results_dir: str | Path) -> list[dict]:
    """All records (deduplicated by exp/run/id, last non-error wins) under results/."""
    recs: dict[tuple, dict] = {}
    for f in sorted(Path(results_dir).glob("*/run*/preds*.jsonl")):
        exp, run = f.parent.parent.name, int(f.parent.name[3:])
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (exp, run, r["id"])
            if r.get("error") and key in recs and not recs[key].get("error"):
                continue
            r["exp"], r["run"] = exp, run
            recs[key] = r
    return list(recs.values())
