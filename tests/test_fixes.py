"""Regression tests for problems found in review. Fake models and tools: no network, no API key."""
import ast
import contextlib
import json
import types
from pathlib import Path

import pytest

from dra import pipeline, report
from dra.agents.common import Trace, final_from_args, match_ids, normalize_citations
from dra.agents.verifier import Verifier
from dra.config import config_hash, deep_merge, load_config
from dra.llm import LLM, LLMResponse, make_llm

ROOT = Path(__file__).resolve().parents[1]


class Tools:
    """Stands in for the MCP client: one document with one sentence."""
    tool_specs: list = []

    def call(self, name, args):
        if name == "search":
            return {"query": args["query"], "results": [{"doc_id": "A", "snippet": [{"id": "A#0", "text": "t"}]}]}, 0.0
        return {"doc_id": "A", "title": "A", "sentences": [{"id": "A#0", "text": "t"}]}, 0.0


class Judge:
    """Splits into `claims`; answers every judge call with `reply` (a string, or a function of the call)."""

    def __init__(self, claims, reply):
        self.claims, self.reply, self.calls = claims, reply, 0

    def chat(self, messages, tag="", **kw):
        if tag == "verify_decompose":
            return LLMResponse(json.dumps({"claims": self.claims}))
        self.calls += 1
        return LLMResponse(self.reply(self) if callable(self.reply) else self.reply)


def _verify(claims, reply, **cfg):
    judge = Judge(claims, reply)
    return Verifier(judge, Tools(), {"max_claims": 6, **cfg}, Trace(), "k").verify("q", "yes", "j", [], {}), judge


def _verdict(ref, label="SUPPORTED", **extra):
    return {"claim": ref, "label": label, "evidence": ["A#0"], **extra}


def test_every_text_file_call_names_an_encoding():
    """Windows defaults to cp1252, which cannot hold much of Wikipedia."""
    missing = []
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").rglob("*.py")]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            is_open = name == "open" and isinstance(node.func, ast.Name)
            if not (is_open or name in ("read_text", "write_text")):
                continue
            mode = node.args[1].value if is_open and len(node.args) > 1 else ""
            if "b" not in mode and not any(k.arg == "encoding" for k in node.keywords):
                missing.append(f"{path.name}:{node.lineno}")
    assert not missing


def test_cutting_claims_keeps_the_answer_claim():
    claims = [f"bridge {i}" for i in range(7)] + ["final answer claim"]
    ver, _ = _verify(claims, json.dumps({"verdicts": [_verdict(i + 1) for i in range(6)]}))
    assert [c["claim"] for c in ver["claims"]] == claims[:5] + ["final answer claim"]


@pytest.mark.parametrize("extra", [{"confidence": 0.95}, {"support_probability": 0.95}, {}])
def test_refuted_claim_can_never_pass(extra):
    ver, _ = _verify(["x"], json.dumps({"verdicts": [_verdict(1, "REFUTED", **extra)]}))
    assert ver["verdict"] == "refuted" and ver["score"] < 0.5


@pytest.mark.parametrize("reply", [
    json.dumps({"verdicts": [_verdict("The first claim."), _verdict("The second claim.")]}),
    json.dumps({"verdicts": [_verdict("Claim 1"), _verdict("2.")]}),
    json.dumps({"verdicts": [_verdict(0), _verdict(1)]}),
    json.dumps([_verdict(1), _verdict(2)]),
    json.dumps({"results": [_verdict(1), _verdict(2)]}),
    json.dumps({"1": {"label": "SUPPORTED", "evidence": "A#0"}, "2": {"label": "SUPPORTED", "evidence": "[A#0]"}}),
    "<think>{}</think>```json\n" + json.dumps({"verdicts": [_verdict(1), _verdict(2)]})[:-2] + ",]}\n```",
    json.dumps({"verdicts": [_verdict(1), _verdict(2), _verdict(3)]})[:-30],  # cut off by max_tokens
])
def test_verdict_replies_of_different_shapes_are_read(reply):
    ver, _ = _verify(["The first claim.", "The second claim."], reply)
    assert [c["label"] for c in ver["claims"]] == ["SUPPORTED", "SUPPORTED"] and ver["verdict"] == "verified"


def test_reply_seen_from_nemotron_lightning():
    """Claim number and text in one field, and the bracketed part of a title left out of the ids."""
    class Film(Tools):
        def call(self, name, args):
            sid = "Kiss and Tell (1945 film)#0"
            if name == "search":
                hit = {"doc_id": "Kiss and Tell (1945 film)", "snippet": [{"id": sid, "text": "t"}]}
                return {"query": args["query"], "results": [hit]}, 0.0
            return {"doc_id": "Kiss and Tell (1945 film)", "title": "K", "sentences": [{"id": sid, "text": "t"}]}, 0.0

    claim = "Shirley Temple played Corliss Archer in Kiss and Tell."
    reply = json.dumps({"verdicts": [{"claim": f"1. {claim}", "label": "SUPPORTED",
                                      "evidence": ["Kiss and Tell#0"], "support_probability": 1.0}]})
    ver = Verifier(Judge([claim], reply), Film(), {}, Trace(), "k").verify("q", "Shirley Temple", "j", [], {})
    assert ver["verdict"] == "verified" and ver["claims"][0]["evidence"] == ["Kiss and Tell (1945 film)#0"]


def test_the_given_answer_is_checked_even_if_the_splitter_changes_it():
    judge = Judge(["The park is 875 acres."], json.dumps({"verdicts": [_verdict(1), _verdict(2, "REFUTED")]}))
    ver = Verifier(judge, Tools(), {}, Trace(), "k").verify("How big is the park?", "715 acres", "j", [], {})
    assert "715 acres" in ver["claims"][-1]["claim"] and ver["score"] < 0.5


def test_wrapped_ids_and_claims_about_the_question():
    reply = json.dumps({"verdicts": [{"claim": 1, "label": "SUPPORTED", "evidence": ["(A#0)"]}]})
    ver, _ = _verify(["The question asks about a park.", "yes"], reply)
    assert [c["claim"] for c in ver["claims"]] == ["yes"] and ver["claims"][0]["evidence"] == ["A#0"]
    assert normalize_citations(["(500) Days of Summer#1"]) == ["(500) Days of Summer#1"]


def test_shortened_ids_are_only_accepted_when_unambiguous():
    assert match_ids(["x (film)#1", "X#1"], ["X (film)#1"]) == ["X (film)#1"]
    assert match_ids(["X#1"], ["X (1990 film)#1", "X (2001 film)#1"]) == ["X#1"]
    assert match_ids(["X#1"], ["X#1", "X (film)#1"]) == ["X#1"]


def test_unreadable_verifier_is_retried_then_reported_not_counted_as_rejection():
    ver, judge = _verify(["x"], "I think it is probably fine.")
    assert ver["verdict"] == "error" and ver["score"] is None and judge.calls == 2
    assert not pipeline.rejects(ver, {}) and pipeline.rejects(ver, {"on_error": "abstain"})
    ver, judge = _verify(["x"], lambda j: "" if j.calls == 1 else json.dumps({"verdicts": [_verdict(1)]}))
    assert ver["verdict"] == "verified" and judge.calls == 2


def test_no_answer_is_not_a_verifier_rejection():
    ver = Verifier(None, Tools(), {}, Trace(), "k").verify("q", "  ", "", [], {})
    assert ver["verdict"] == "no_answer" and not pipeline.rejects(ver, {})


def test_revision_budget_and_scored_answer():
    class Model:
        def chat(self, messages, tag="", **kw):
            if tag == "agent":
                revising = any("independent verifier" in (m.get("content") or "") for m in messages)
                args = {"answer": "London" if revising else "Paris", "justification": "j", "citations": []}
                return LLMResponse("", [{"id": "c", "name": "final_answer", "arguments": json.dumps(args)}])
            if tag == "verify_decompose":
                return LLMResponse(json.dumps({"claims": [messages[-1]["content"].split("Answer: ")[1].split()[0]]}))
            label = "SUPPORTED" if "London" in messages[-1]["content"].split("Claims:")[1] else "NOT_ENOUGH_INFO"
            return LLMResponse(json.dumps({"verdicts": [_verdict(1, label)]}))

    made = []

    class Spy(pipeline.AgentRun):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline, "AgentRun", Spy)
        cfg = load_config(exp="agentic_verify_revise")
        rec = pipeline.answer_question({"id": "q", "question": "Q?", "answer": "London"}, cfg, Model(), Model(),
                                       Tools())
    assert rec["pre_verifier_answer"] == "Paris" and rec["scored_answer"] == rec["answer"] == "London"
    assert made[0].budget == made[0].used + cfg["system"]["verifier"]["revise_budget"]


def test_odd_answer_types():
    assert final_from_args({"answer": True})["answer"] == "yes"
    assert final_from_args({"answer": None})["answer"] == ""
    assert final_from_args({"answer": ["London"]})["answer"] == "London"


def test_config_hash_ignores_folders_and_hardware_but_not_prompts(monkeypatch):
    cfg = load_config()
    moved = deep_merge(cfg, {"data": {"corpus_path": "/content/x.jsonl"}, "retrieval": {"device": "cpu"}})
    assert config_hash(cfg) == config_hash(moved)
    before = config_hash(cfg)
    monkeypatch.setattr("dra.prompts.VERIFY_SYSTEM", "another prompt")
    assert config_hash(cfg) != before


def test_report_never_overwrites_hand_edits(tmp_path):
    out = tmp_path / "report.md"
    report.write_keeping_edits(out, "v1")
    assert report.write_keeping_edits(out, "v2") == out  # untouched file: refreshed in place
    out.write_text("my analysis", encoding="utf-8")
    fresh = report.write_keeping_edits(out, "v3")
    assert out.read_text(encoding="utf-8") == "my analysis" and fresh.read_text(encoding="utf-8") == "v3"


def _run(tmp_path, monkeypatch, record, **llm):
    from dra.eval import runner
    monkeypatch.setattr(runner, "ToolClient", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(runner, "eval_questions", lambda cfg: [{"id": f"q{i}"} for i in range(4)])
    monkeypatch.setattr(runner, "answer_question", lambda q, *a, **k: record(q))
    cfg = load_config(exp="agentic", overrides={
        "llm": {"provider": "mock", "model": "mock", "cache_path": str(tmp_path / "c.sqlite"), **llm},
        "run": {"output_dir": str(tmp_path / "res"), "n_questions": 4}})
    runner.run_experiment(cfg)
    return tmp_path / "res" / "agentic" / "run0"


def test_runner_keeps_every_record_and_fails_loudly(tmp_path, monkeypatch):
    out = _run(tmp_path, monkeypatch, lambda q: {"id": q["id"], "answer": "Łódź Երևան ≥"})
    assert len((out / "preds.jsonl").read_text(encoding="utf-8").splitlines()) == 4

    def unwritable(q):
        rec = {"id": q["id"]}
        rec["self"] = rec  # cannot be serialised
        return rec

    with pytest.raises(ValueError):
        _run(tmp_path / "bad", monkeypatch, unwritable)


def test_runner_refuses_to_mix_models(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, lambda q: {"id": q["id"]})
    with pytest.raises(RuntimeError, match="model"):
        _run(tmp_path, monkeypatch, lambda q: {"id": q["id"]}, model="another-model")


def test_empty_reply_is_asked_again(tmp_path):
    replies = iter(["", "hello"])

    def create(**kw):
        msg = types.SimpleNamespace(content=next(replies), tool_calls=None, reasoning=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                     usage=None, model="m")

    llm = LLM({"model": "m", "cache_path": str(tmp_path / "c.sqlite"), "requests_per_minute": None})
    llm._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    assert llm.chat([{"role": "user", "content": "hi"}]).content == "hello"


def test_changed_settings_get_a_new_client(tmp_path):
    base = {"provider": "mock", "model": "mock", "cache_path": str(tmp_path / "c.sqlite"), "temperature": 0.6}
    assert make_llm(base) is make_llm(dict(base))
    assert make_llm({**base, "temperature": 0.0}) is not make_llm(base)


def test_stale_index_is_refused(tmp_path):
    from dra.data import write_jsonl
    from dra.retrieval import Corpus, Retriever, build_index
    docs = [{"doc_id": t, "title": t, "sentences": [f"{t} is a river."]} for t in ("Aras", "Hrazdan", "Debed")]
    write_jsonl(docs, tmp_path / "corpus.jsonl")
    cfg = {"index_dir": str(tmp_path / "index"), "retriever": "bm25"}
    build_index(tmp_path / "corpus.jsonl", cfg, ("bm25",))
    assert Retriever(Corpus(docs), cfg).search_ids("Hrazdan river", 1)
    with pytest.raises(RuntimeError, match="different"):
        Retriever(Corpus(docs[::-1]), cfg).search_ids("river", 1)


def test_closed_book_and_retrieval_eval(mini_cfg, tmp_path):
    from dra.data import read_jsonl
    from dra.eval.retrieval_eval import evaluate_retrieval
    q = read_jsonl(mini_cfg["data"]["eval_path"])[0]
    cfg = deep_merge(mini_cfg, {"system": {"type": "closed_book", "verifier": {"enabled": False}}})
    rec = pipeline.answer_question(q, cfg, make_llm(cfg["llm"]), None, None)
    assert rec["cost"]["llm_calls"] == 1 and rec["cost"]["tool_calls"] == 0 and rec["retrieved_docs"] == []
    rows = evaluate_retrieval(mini_cfg, tmp_path, ks=(2, 5))
    assert len(rows) == 6 and all(0 <= r["recall@5"] <= 1 for r in rows)
    assert (tmp_path / "retrieval.md").exists()
