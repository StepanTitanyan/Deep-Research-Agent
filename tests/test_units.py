import numpy as np

from dra.agents.common import normalize_citations, parse_json, parse_text_actions
from dra.eval.metrics import auroc, bootstrap_ci, calibration, is_correct, paired_bootstrap, risk_coverage, score_record
from dra.llm import DiskCache, RateLimiter, request_key


def test_parse_json_variants():
    assert parse_json('```json\n{"answer": "x",}\n```')["answer"] == "x"
    assert parse_json('<think>{"answer": "no"}</think> final: {"answer": "yes"}', require="answer")["answer"] == "yes"
    assert parse_json("no json") is None


def test_text_actions():
    a = parse_text_actions('<tool_call>{"name": "search", "arguments": {"query": "q"}}</tool_call>')
    assert a[0]["name"] == "search" and a[0]["arguments"] == {"query": "q"}
    a = parse_text_actions('{"tool": "final_answer", "args": {"answer": "1"}}')
    assert a[0]["name"] == "final_answer"
    assert parse_text_actions('{"answer": "Paris"}')[0]["name"] == "final_answer"


def test_citations():
    assert normalize_citations(["[Shirley Temple#1]", "Shirley Temple, 1", "Ed Wood: sentence 0", "Ed Wood#0"]) == \
        ["Shirley Temple#1", "Ed Wood#0"]
    assert normalize_citations("see [A#1] and [B#2]") == ["A#1", "B#2"]


def test_correctness():
    assert is_correct("Chief of Protocol", "Chief of Protocol")
    assert is_correct("yes", "yes") and not is_correct("no", "yes")
    assert not is_correct("", "yes")


def test_score_record_rates():
    rec = {"id": "q", "gold_answer": "London", "answer": "Paris", "pre_verifier_answer": "Paris", "abstained": False,
           "supporting_facts": [["A", 0], ["B", 1]], "gold_titles": ["A", "B"], "citations": ["A#0", "C#2"],
           "retrieved_docs": ["A", "C"], "seen_sentences": ["A#0"], "agent_citations": ["A#0"]}
    s = score_record(rec)
    assert s["hallucinated"] == 1 and s["cit_prec_sent"] == 0.5 and s["gold_doc_recall"] == 0.5
    assert s["error_category"] == "partial_retrieval"
    s = score_record({**rec, "answer": "", "abstained": True})
    assert s["hallucinated"] == 0 and s["answered"] == 0 and s["error_category"] == "abstained_wrong_pre"


def test_stats():
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1])
    assert lo <= m <= hi
    t = paired_bootstrap(np.zeros(50), np.ones(50))
    assert t["diff"] == 1 and t["p"] == 0
    assert auroc(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0])) == 1.0
    c = calibration(np.array([0.95, 0.9, 0.1, 0.05]), np.array([1, 1, 0, 0]))
    assert c["ece"] < 0.1
    rc = risk_coverage(np.array([0.9, 0.2]), np.array([1, 0]))
    assert rc[-1]["coverage"] == 0 and rc[0]["coverage"] == 1


def test_cache_roundtrip(tmp_path):
    c = DiskCache(tmp_path / "c.sqlite")
    k = request_key({"a": 1})
    assert c.get(k) is None
    c.put(k, {"a": 1}, {"content": "x"})
    assert c.get(k) == {"content": "x"} and len(c) == 1


def test_rate_limiter_spacing():
    import time
    rl = RateLimiter(600)  # 0.1 s interval
    t0 = time.monotonic()
    for _ in range(3):
        rl.wait()
    assert time.monotonic() - t0 >= 0.19


def test_translation_table_brackets():
    """English spellings added in brackets are dropped for the Armenian-only variant; Armenian brackets stay."""
    from dra.cli import _LATIN_BRACKET
    assert _LATIN_BRACKET.sub("", "Ո՞վ է Շերլոկ (Sherlock) Հոլմսը") == "Ո՞վ է Շերլոկ Հոլմսը"
    assert _LATIN_BRACKET.sub("", "Երևան (մայրաքաղաք) և Gyumri") == "Երևան (մայրաքաղաք) և Gyumri"
