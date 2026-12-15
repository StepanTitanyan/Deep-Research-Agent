"""Run one question for the web app and report progress while it runs.

The pipeline is used unchanged. The model client and the tool client are wrapped so that every
call is announced as it happens; requests are forwarded exactly, so cache keys do not change.
"""
from __future__ import annotations

import hashlib
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Iterator

from ..config import deep_merge, load_experiments
from ..llm import make_llm
from ..pipeline import answer_question
from ..tools import ToolClient, sentences_in, docs_in

_clients: dict[str, ToolClient] = {}
_lock = threading.Lock()

_ACTIVITY = {  # what the system is doing while a model call is in flight, by call tag
    "agent": "The agent is deciding what to do next",
    "rag": "Writing an answer from the paragraphs",
    "closed_book": "Answering from memory",
    "verify_decompose": "The checker is splitting the answer into claims",
    "verify_judge": "The checker is comparing the claims with the evidence",
}


@dataclass
class Update:
    activity: str = ""
    events: list = field(default_factory=list)
    elapsed: float = 0.0
    record: dict | None = None
    sentences: dict = field(default_factory=dict)    # sentence id -> text
    paragraphs: dict = field(default_factory=dict)   # title -> [(sentence id, text)]
    error: Exception | None = None

    @property
    def done(self) -> bool:
        return self.record is not None or self.error is not None


def tools_for(cfg: dict) -> ToolClient:
    """One tool client per retrieval setting, kept for the life of the app."""
    key = repr(sorted(cfg["retrieval"].items()))
    with _lock:
        if key not in _clients:
            _clients[key] = ToolClient(cfg["retrieval"], cfg["data"]["corpus_path"], "inprocess")
        return _clients[key]


def warm_up(base_cfg: dict) -> None:
    """Load the search index and models in the background, so the first question is not slow."""
    def load():
        try:
            tools_for(base_cfg).call("search", {"query": "warm up", "k": 1})
        except Exception as e:  # the same problem is reported properly when a question is asked
            print(f"[ui] could not preload the search index: {type(e).__name__}: {e}")
    threading.Thread(target=load, daemon=True).start()


class _Run:
    """What the worker thread has done so far; read by the generator that draws the page."""

    def __init__(self):
        self.activity = "Loading the search index"
        self.events: list[dict] = []
        self.sentences: dict[str, str] = {}
        self.stage = "agent"
        self.changed: queue.Queue = queue.Queue()

    def set(self, activity: str) -> None:
        self.activity = activity
        self.changed.put(None)


class _WatchedTools:
    def __init__(self, inner: ToolClient, run: _Run):
        self._inner, self._run = inner, run

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def call(self, name: str, args: dict):
        who = "The checker is" if self._run.stage == "verifier" else "The system is"
        what = "searching the paragraphs" if name == "search" else "reading a paragraph"
        self._run.set(f"{who} {what}")
        res, latency = self._inner.call(name, args)
        self._run.sentences.update(sentences_in(name, res))
        self._run.events.append({"type": "tool", "stage": self._run.stage, "name": name, "args": dict(args),
                                 "ok": not (isinstance(res, dict) and "error" in res), "docs": docs_in(name, res)})
        self._run.changed.put(None)
        return res, latency


class _WatchedLLM:
    def __init__(self, inner, run: _Run):
        self._inner, self._run = inner, run

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def chat(self, messages, *args, **kwargs):
        tag = kwargs.get("tag", "")
        if tag.startswith("verify"):
            self._run.stage = "verifier"
        elif tag == "agent":
            self._run.stage = "agent"
        self._run.set(_ACTIVITY.get(tag, "Waiting for the model"))
        resp = self._inner.chat(messages, *args, **kwargs)
        self._run.events.append({"type": "llm", "tag": tag, "content": resp.content or "",
                                 "tool_calls": resp.tool_calls})
        self._run.changed.put(None)
        return resp


def experiment_config(base_cfg: dict, exp: str) -> dict:
    overrides = {k: v for k, v in load_experiments()[exp].items() if k != "group"}
    return deep_merge(base_cfg, overrides)  # keeps the --config the app was started with


def question_id(question: str) -> str:
    return f"ui-{hashlib.sha256(question.encode('utf-8')).hexdigest()[:10]}"  # stable, so demos replay


def _cited_paragraphs(rec: dict, tools: ToolClient) -> dict:
    """Full paragraphs behind every cited sentence, for the "show the whole paragraph" view."""
    ids = list(rec.get("citations") or [])
    for claim in (rec.get("verification") or {}).get("claims", []):
        ids += claim.get("evidence", [])
    paragraphs = {}
    for title in dict.fromkeys(i.rsplit("#", 1)[0] for i in ids if "#" in i):
        res, _ = tools.call("open_document", {"doc_id": title})
        sents = sentences_in("open_document", res)
        if sents:
            paragraphs[title] = list(sents.items())
    return paragraphs


def run_question(question: str, exp: str, base_cfg: dict) -> Iterator[Update]:
    """Yield progress while the question runs, then one final Update with the record or the error."""
    run = _Run()
    result: dict = {}

    def work():
        try:
            cfg = experiment_config(base_cfg, exp)
            llm = make_llm(cfg["llm"])
            vllm = make_llm(cfg["verifier_llm"]) if cfg.get("verifier_llm") else llm
            tools = tools_for(cfg)
            item = {"id": question_id(question), "question": question, "answer": ""}
            rec = answer_question(item, cfg, _WatchedLLM(llm, run), _WatchedLLM(vllm, run), _WatchedTools(tools, run))
            result["paragraphs"] = _cited_paragraphs(rec, tools)
            result["record"] = rec
        except Exception as e:  # shown on the page with advice, instead of a bare "Error"
            result["error"] = e
        finally:
            run.changed.put(None)

    start = time.monotonic()
    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        try:
            run.changed.get(timeout=1.0)  # also wake once a second to move the clock
        except queue.Empty:
            pass
        if worker.is_alive():
            yield Update(activity=run.activity, events=list(run.events), elapsed=time.monotonic() - start)
    worker.join()
    rec = result.get("record")
    sentences = dict(run.sentences)
    for sents in result.get("paragraphs", {}).values():
        sentences.update(sents)
    yield Update(events=(rec or {}).get("events", list(run.events)), elapsed=time.monotonic() - start, record=rec,
                 sentences=sentences, paragraphs=result.get("paragraphs", {}), error=result.get("error"))
