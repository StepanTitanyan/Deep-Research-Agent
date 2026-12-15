"""Rough API-call budget for experiment groups (plan before burning free-tier quota).

Per-question call counts are estimates (agent ≈ min(budget, 5) tool turns + 1 answer turn;
verifier = 1 decomposition + 1 judge call, or 1 + ~3 claims in per-claim mode). Agent
trajectories shared between configs are counted once because the LLM cache reuses them.
Replace the constants with measured `llm_calls/q` from a 20-question pilot run.
"""
from __future__ import annotations

import json

from ..config import load_config, load_experiments

AVG_TOOL_TURNS = 5
AVG_CLAIMS = 3


def estimate(config_path, groups: list[str], runs: int | None, rpm: float | None, n: int | None) -> None:
    exps = load_experiments()
    agent_runs: dict[str, int] = {}   # runs already paid for, per identical agent configuration
    ver_runs: dict[str, int] = {}     # same for identical verifier passes (abstain/annotate share them)
    total = 0
    print(f"{'experiment':<28}{'agent':>7}{'verify':>8}{'calls/q':>9}{'q×runs':>9}{'new calls':>11}")
    for name, d in exps.items():
        if not set(d.get("group", [])) & set(groups):
            continue
        cfg = load_config(config_path, exp=name)
        sysc, v = cfg["system"], cfg["system"]["verifier"]
        nq = n or cfg["run"]["n_questions"]
        nr = runs or (3 if "main" in d.get("group", []) else cfg["run"]["n_runs"])
        agent = 1 if sysc["type"] in ("rag", "closed_book") else min(sysc["max_tool_calls"], AVG_TOOL_TURNS) + 1
        ver, revise = 0.0, 0.0
        if v.get("enabled"):
            ver = 2 if v.get("batch_claims", True) else 1 + AVG_CLAIMS
            if v.get("action") == "revise":
                revise = 0.5 * (ver + 3)  # ~half the answers get a revision round + re-verification
        akey = json.dumps([sysc["type"], sysc.get("max_tool_calls"), sysc.get("rag_k"), cfg["retrieval"],
                           cfg["llm"]["tool_mode"], cfg["data"]["question_lang"]])
        vkey = json.dumps([akey, v.get("batch_claims", True), v.get("max_claims"), v.get("evidence_docs")])
        new_agent_runs = max(0, nr - agent_runs.get(akey, 0))
        new_ver_runs = max(0, nr - ver_runs.get(vkey, 0)) if ver else 0
        agent_runs[akey] = max(agent_runs.get(akey, 0), nr)
        if ver:
            ver_runs[vkey] = max(ver_runs.get(vkey, 0), nr)
        new = nq * (agent * new_agent_runs + ver * new_ver_runs + revise * nr)
        total += new
        print(f"{name:<28}{agent:>7.0f}{ver + revise:>8.1f}{agent + ver + revise:>9.1f}{nq * nr:>9}{new:>11,.0f}")
    rpm = rpm or load_config(config_path)["llm"]["requests_per_minute"]
    print(f"\nTotal new LLM calls ≈ {total:,.0f}  ->  ≈ {total / rpm / 60:.1f} h at {rpm:.0f} requests/min")
    print("OpenRouter :free routes allow ~50 requests/day per account (more with credits): use build.nvidia.com\n"
          "or shard runs across teammates' own accounts (`dra run --shard i/3`). Pilot with `--limit 20` first.")
