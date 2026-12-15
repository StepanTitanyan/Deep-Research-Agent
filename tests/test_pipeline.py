"""End-to-end with the mock LLM: retrieval, MCP tools, agent loop, verifier, runner, analysis."""
import json

from dra.config import deep_merge
from dra.data import read_jsonl
from dra.llm import make_llm
from dra.pipeline import answer_question
from dra.retrieval import Corpus, Retriever
from dra.tools import ToolClient


def test_retrievers_find_gold(mini_cfg):
    r = Retriever(Corpus.load(mini_cfg["data"]["corpus_path"]), mini_cfg["retrieval"])
    for ret in ("bm25", "dense", "hybrid"):
        ids = [r.corpus.docs[i]["doc_id"] for i, _ in r.search_ids("Inception film director", 3, retriever=ret)]
        assert "Inception" in ids, ret
    assert r.open_document("yerevan")["doc_id"] == "Yerevan"     # case-insensitive
    assert r.open_document("Yerevan#1")["doc_id"] == "Yerevan"   # sentence id tolerated


def test_mcp_stdio_and_inprocess(mini_cfg):
    for transport in ("inprocess", "stdio"):
        with ToolClient(mini_cfg["retrieval"], mini_cfg["data"]["corpus_path"], transport) as tc:
            assert {t["function"]["name"] for t in tc.tool_specs} == {"search", "open_document"}
            res, _ = tc.call("search", {"query": "Shirley Temple", "k": 2})
            assert res["results"][0]["doc_id"] == "Shirley Temple"
            assert "error" in tc.call("open_document", {"doc_id": "Nope"})[0]


def _run(cfg, overrides, q):
    cfg = deep_merge(cfg, overrides)
    llm = make_llm(cfg["llm"])
    with ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], "inprocess") as tc:
        return answer_question(q, cfg, llm, llm, tc)


def test_systems(mini_cfg):
    q = next(r for r in read_jsonl(mini_cfg["data"]["eval_path"]) if r["id"] == "q3")
    rag = _run(mini_cfg, {"system": {"type": "rag", "verifier": {"enabled": False}}}, q)
    assert rag["cost"]["llm_calls"] == 1 and rag["citations"]
    ag = _run(mini_cfg, {"system": {"type": "agentic", "verifier": {"enabled": False}}}, q)
    assert ag["tool_calls_used"] >= 1 and ag["stop_reason"].startswith("final_answer") and "Inception" in ag["retrieved_docs"]
    b1 = _run(mini_cfg, {"system": {"type": "agentic", "max_tool_calls": 1, "verifier": {"enabled": False}}}, q)
    assert b1["tool_calls_used"] == 1 and b1["stop_reason"] == "budget_exhausted"
    v = _run(mini_cfg, {"system": {"type": "agentic", "verifier": {"enabled": True, "action": "abstain"}}}, q)
    assert v["verification"]["claims"] and 0 <= v["verification"]["score"] <= 1
    rv = _run(mini_cfg, {"system": {"type": "agentic", "verifier": {"enabled": True, "action": "revise"}}}, q)
    assert rv["verification"] is not None
    re = _run(mini_cfg, {"llm": {"tool_mode": "react"}, "system": {"type": "agentic", "verifier": {"enabled": False}}}, q)
    assert re["answer"]


def test_cache_makes_reruns_free(mini_cfg):
    q = read_jsonl(mini_cfg["data"]["eval_path"])[0]
    ov = {"system": {"type": "agentic", "verifier": {"enabled": True}}}
    _run(mini_cfg, ov, q)
    again = _run(mini_cfg, ov, q)
    assert again["cost"]["cached_calls"] == again["cost"]["llm_calls"]


def test_runner_and_analysis(mini_cfg, tmp_path):
    from dra.eval.analyze import analyze
    from dra.eval.runner import run_experiment
    from dra.config import ROOT, load_config
    keep = {k: mini_cfg[k] for k in ("llm", "data", "retrieval", "mcp")}
    for exp in ("rag", "agentic", "agentic_verify", "budget_1"):
        cfg = load_config(ROOT / "configs/smoke.yaml", exp=exp,
                          overrides={**keep, "run": {**mini_cfg["run"], "output_dir": str(tmp_path)}})
        runs = 2 if exp == "agentic_verify" else 1
        run_experiment(cfg, runs=runs, shard="0/2")   # two "teammates" each run half
        run_experiment(cfg, runs=runs, shard="1/2")
    info = analyze(tmp_path)
    s = {r["exp"]: r for r in info["summary"]}
    assert s["agentic_verify"]["n_runs"] == 2 and s["rag"]["n_questions"] == 8
    assert "main" in info["tables"] and (tmp_path / "analysis" / "results.md").exists()
    assert json.loads((tmp_path / "analysis" / "summary.json").read_text(encoding="utf-8"))["n_errors"] == 0
