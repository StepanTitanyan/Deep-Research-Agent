"""Configuration loading: default.yaml + named experiment overrides + env vars."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
EXPERIMENTS = ROOT / "configs" / "experiments.yaml"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional dependency
        return
    load_dotenv(ROOT / ".env", override=False)


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_experiments(path: Path | str = EXPERIMENTS) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["experiments"]


def load_config(
    config_path: Path | str = DEFAULT_CONFIG,
    exp: str | None = None,
    overrides: dict | None = None,
    experiments_path: Path | str = EXPERIMENTS,
) -> dict:
    """Return the merged config dict. `cfg["exp_name"]` names the experiment."""
    _load_dotenv()
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("_base"):  # a config may extend another one: `_base: default.yaml`
        with open(Path(config_path).parent / cfg["_base"], encoding="utf-8") as f:
            cfg = deep_merge(yaml.safe_load(f), {k: v for k, v in cfg.items() if k != "_base"})
    name = "default"
    if exp:
        exps = load_experiments(experiments_path)
        if exp not in exps:
            raise KeyError(f"Unknown experiment '{exp}'. Known: {sorted(exps)}")
        ov = {k: v for k, v in exps[exp].items() if k != "group"}
        cfg = deep_merge(cfg, ov)
        name = exp
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["exp_name"] = name
    return resolve_paths(cfg)


def resolve_paths(cfg: dict) -> dict:
    """Make relative paths relative to the repo root so commands work from anywhere."""
    def fix(section: str, key: str):
        sec = cfg.get(section) or {}
        if sec.get(key) and not os.path.isabs(sec[key]):
            sec[key] = str(ROOT / sec[key])
    for s, k in [("run", "output_dir"), ("llm", "cache_path"), ("data", "hotpot_path"),
                 ("data", "eval_path"), ("data", "corpus_path"), ("retrieval", "index_dir")]:
        fix(s, k)
    if cfg.get("verifier_llm"):
        cfg["verifier_llm"] = deep_merge(cfg["llm"], cfg["verifier_llm"])
        if not os.path.isabs(cfg["verifier_llm"]["cache_path"]):
            cfg["verifier_llm"]["cache_path"] = str(ROOT / cfg["verifier_llm"]["cache_path"])
    return cfg


def llm_settings(llm_cfg: dict) -> dict:
    """Resolve base_url / api key / model from env (never stored in code or YAML)."""
    model = llm_cfg.get("model") or os.environ.get(llm_cfg.get("model_env", "LLM_MODEL"))
    return {
        "base_url": os.environ.get(llm_cfg.get("base_url_env", "LLM_BASE_URL")),
        "api_key": os.environ.get(llm_cfg.get("api_key_env", "LLM_API_KEY")),
        "model": model,
    }


# Settings that change where or how fast a run happens, not what it produces. Leaving them out of
# the hash lets teammates (and Colab) combine results although their folders and hardware differ.
_LLM_SPEED = ("requests_per_minute", "cache_path", "timeout_s", "max_retries")
_NOT_HASHED = {
    "llm": _LLM_SPEED,
    "verifier_llm": _LLM_SPEED,
    "data": ("hotpot_path", "eval_path", "corpus_path"),
    "retrieval": ("index_dir", "device", "dense_batch_size"),
}


def prompt_fingerprint() -> str:
    from . import prompts
    texts = {k: str(getattr(prompts, k)) for k in dir(prompts) if k.isupper()}
    return hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()[:10]


def config_hash(cfg: dict) -> str:
    """Stable short hash of everything that changes results: settings and prompts."""
    keep = {k: cfg.get(k) for k in ("llm", "verifier_llm", "data", "retrieval", "system")}
    keep = json.loads(json.dumps(keep, default=str))
    for sec, keys in _NOT_HASHED.items():
        if keep.get(sec):
            for key in keys:
                keep[sec].pop(key, None)
    keep["prompts"] = prompt_fingerprint()
    return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:10]


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
