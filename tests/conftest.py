import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def mini_cfg(tmp_path_factory):
    """Prepared fixture corpus + indexes in a temp dir, mock LLM, in-process MCP."""
    from dra.config import load_config
    from dra.data import prepare
    from dra.retrieval import build_index
    subprocess.run([sys.executable, str(ROOT / "tests/fixtures/make_fixture.py")], check=True, capture_output=True)
    d = tmp_path_factory.mktemp("mini")
    cfg = load_config(ROOT / "configs/smoke.yaml", overrides={
        "llm": {"cache_path": str(d / "cache.sqlite")},
        "data": {"eval_path": str(d / "eval.jsonl"), "corpus_path": str(d / "corpus.jsonl")},
        "retrieval": {"index_dir": str(d / "index")},
        "run": {"output_dir": str(d / "results")}, "mcp": {"transport": "inprocess"}})
    prepare(cfg)
    build_index(cfg["data"]["corpus_path"], cfg["retrieval"])
    return cfg
