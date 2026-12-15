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
from ..data import fingerprint, read_jsonl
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
            raise FileNotFoundError(f"{tpath} missing: run `dra translate` first (see README, section 5)")
        path = tpath
    rows = read_jsonl(path)
    if lang != "en":  # never fall back to the English question in a cross-lingual run
        usable = [r for r in rows if r.get("question_translated")]
        if len(usable) < len(rows):
            print(f"[run] WARNING: {len(rows) - len(usable)} questions have no translation and are skipped")
        return usable
    return rows


def run_dir(cfg: dict, run_idx: int) -> Path:
    return Path(cfg["run"]["output_dir"]) / cfg["exp_name"] / f"run{run_idx}"


def _done_ids(d: Path) -> set[str]:
    ids = set()
    for f in d.glob("preds*.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                ids.add(r["id"])
    return ids


def _write_json(path: Path, obj: dict) -> None:
    """Replace in one step: a second process on the same folder must never read half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    for attempt in range(20):
        try:
            tmp.replace(path)
            return
        except PermissionError:  # Windows: someone is reading it right now
            time.sleep(0.1)
    tmp.replace(path)


def _check_compatible(exp_dir: Path, meta: dict) -> None:
    """Refuse to add to an experiment folder that was produced with other settings."""
    for f in sorted(exp_dir.glob("run*/meta*.json")):
        old = json.loads(f.read_text(encoding="utf-8"))
        for key in ("config_hash", "model", "verifier_model", "eval_fingerprint", "corpus_fingerprint"):
            if old.get(key) and meta.get(key) and old[key] != meta[key]:
                raise RuntimeError(f"{f} has {key}={old[key]} but this run has {key}={meta[key]}. Use the same "
                                   f"code, config, model and data, or choose another --output-dir.")


def run_experiment(cfg: dict, limit: int | None = None, runs: int | None = None, shard: str | None = None,
                   transport: str | None = None, max_consecutive_errors: int = 5) -> list[Path]:
    questions = eval_questions(cfg)
    eval_fp = fingerprint(sorted(questions, key=lambda q: q["id"]), "id")
    index_meta = Path(cfg["retrieval"]["index_dir"]) / "meta.json"
    corpus_fp = json.loads(index_meta.read_text(encoding="utf-8")).get("corpus_fingerprint") \
        if index_meta.exists() else None
    if len(questions) < int(cfg["run"]["n_questions"]):
        print(f"[run] WARNING: the evaluation file has {len(questions)} questions, fewer than "
              f"run.n_questions={cfg['run']['n_questions']} (re-run `dra prepare`?)")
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
                    "eval_fingerprint": eval_fp, "corpus_fingerprint": corpus_fp,
                    "versions": versions(), "config": cfg}
            meta_path = d / f"meta{part}.json"
            _check_compatible(d.parent, meta)  # every run and every teammate's shard of this experiment
            previous_wall = 0.0
            if meta_path.exists():
                old = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["started"] = old.get("started", meta["started"])
                previous_wall = old.get("wall_clock_s", 0.0)
            _write_json(meta_path, meta)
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
                    with open(out_path, "a", encoding="utf-8") as f:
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
                for future in as_completed([ex.submit(work, q) for q in todo]):
                    try:
                        future.result()  # e.g. the disk is full: stop loudly, never lose records silently
                    except BaseException:
                        state["stop"] = True
                        raise
            meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            meta["wall_clock_s"] = round(previous_wall + time.time() - t0, 1)  # summed over resumes
            _write_json(meta_path, meta)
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
        for line in open(f, encoding="utf-8"):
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
