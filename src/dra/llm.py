"""Provider-agnostic chat client with an on-disk cache, throttling and retries.

* Any OpenAI-compatible endpoint (OpenRouter, build.nvidia.com, Ollama, vLLM ...).
* Every call is cached on disk (sha256 of the canonical request -> response), so
  re-running analysis never re-queries the API. `sample_key` lets repeated runs of a
  stochastic config produce distinct (but individually cached) samples.
* Client-side throttle (requests/minute) + exponential backoff on 429/5xx/timeouts.
* Token usage and wall-clock latency are stored with each cached response so cost
  can be reported even for fully cached re-runs.
"""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import llm_settings


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[dict] = field(default_factory=list)   # [{id, name, arguments(str)}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    model: str = ""
    finish_reason: str | None = None
    reasoning: str | None = None

    def assistant_message(self) -> dict:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc["id"], "type": "function",
                 "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in self.tool_calls
            ]
        return msg

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "LLMResponse":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------- cache
class DiskCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=60)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, request TEXT, response TEXT, created REAL)"
        )
        self._conn.commit()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, request: dict, response: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO calls VALUES (?,?,?,?)",
                (key, json.dumps(request), json.dumps(response), time.time()),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]


def request_key(req: dict) -> str:
    return hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# --------------------------------------------------------------------------- throttle
class RateLimiter:
    """Simple thread-safe minimum-interval limiter (requests per minute)."""

    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.interval
        if t > now:
            time.sleep(t - now)


_LIMITERS: dict[tuple, RateLimiter] = {}
_LIMITERS_LOCK = threading.Lock()


def shared_limiter(base_url: str | None, api_key: str | None, rpm: float | None) -> RateLimiter:
    """Rate limits belong to the account, so policy and verifier models on one key share one."""
    with _LIMITERS_LOCK:
        return _LIMITERS.setdefault((base_url, api_key, rpm), RateLimiter(rpm))


# --------------------------------------------------------------------------- client
class LLM:
    """Chat-completions client. Use `make_llm(cfg_llm)` to construct."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        s = llm_settings(cfg)
        self.model = s["model"]
        self.base_url = s["base_url"]
        self.api_key = s["api_key"]
        self.cache = DiskCache(cfg["cache_path"])
        self.limiter = shared_limiter(self.base_url, self.api_key, cfg.get("requests_per_minute"))
        self._client = None
        self._warned_length = False
        self.provider = cfg.get("provider", "openai")
        if self.provider == "openai" and not self.model:
            raise LLMError(f"No model ID: set {cfg.get('model_env', 'LLM_MODEL')} in .env or llm.model in the config")

    # lazily create the OpenAI client so cached-only re-runs work without a key
    @property
    def client(self):
        if self._client is None:
            if not self.api_key:
                raise LLMError(f"Missing API key: set {self.cfg.get('api_key_env', 'LLM_API_KEY')} in .env")
            if not self.base_url:  # the OpenAI SDK would silently send the key to api.openai.com
                raise LLMError(f"Missing endpoint: set {self.cfg.get('base_url_env', 'LLM_BASE_URL')} in .env")
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.api_key,
                                  timeout=self.cfg.get("timeout_s", 120), max_retries=0)
        return self._client

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_choice: Any = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        sample_key: Any = 0,
        tag: str = "",
    ) -> LLMResponse:
        req = {
            "model": self.model,
            "messages": messages,
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.get("max_tokens", 1024),
        }
        if tools:
            req["tools"] = tools
            if tool_choice is not None:
                req["tool_choice"] = tool_choice
        if json_mode and self.cfg.get("json_mode", False):
            req["response_format"] = {"type": "json_object"}
        if self.cfg.get("extra_body"):
            req["extra_body"] = self.cfg["extra_body"]
        key_material = dict(req, sample_key=sample_key, provider=self.provider)
        key = request_key(key_material)
        hit = self.cache.get(key)
        if hit is not None:
            r = LLMResponse.from_dict(hit)
            r.cached = True
            return r
        resp = self._call(req, tag=tag)
        self.cache.put(key, key_material, resp.to_dict())
        return resp

    # -- provider call with retries -------------------------------------------------
    def _call(self, req: dict, tag: str) -> LLMResponse:
        if self.provider == "mock":
            from .llm_mock import mock_chat
            return mock_chat(req, tag)
        import openai
        retryable = (openai.RateLimitError, openai.APITimeoutError, openai.APIConnectionError,
                     openai.InternalServerError, LLMError)
        max_retries = int(self.cfg.get("max_retries", 6))
        last_err: Exception | None = None
        empty_replies = 0
        for attempt in range(max_retries + 1):
            self.limiter.wait()
            t0 = time.monotonic()
            try:
                kwargs = {k: v for k, v in req.items() if k != "extra_body"}
                if "extra_body" in req:
                    kwargs["extra_body"] = req["extra_body"]
                out = self.client.chat.completions.create(**kwargs)
                if not getattr(out, "choices", None):
                    raise LLMError(f"Empty response (no choices): {getattr(out, 'error', out)}")
                resp = self._parse(out, time.monotonic() - t0)
                # an empty reply would be cached for good, so ask again before accepting it
                if not resp.content.strip() and not resp.tool_calls and empty_replies < 2 and attempt < max_retries:
                    empty_replies += 1
                    if resp.finish_reason == "length" and not self._warned_length:
                        self._warned_length = True
                        print("[llm] WARNING: empty reply because max_tokens ran out. Turn reasoning off "
                              "(llm.extra_body) or raise llm.max_tokens / system.verifier.max_tokens.")
                    continue
                return resp
            except retryable as e:  # back off and retry
                last_err = e
                if attempt == max_retries:
                    break
                # short cap: a busy shared endpoint frees up within seconds, and long sleeps leave the quota unused
                wait = min(10.0, 2.0 * (2 ** attempt)) * random.uniform(0.5, 1.5)
                time.sleep(wait)
            except openai.BadRequestError as e:
                raise LLMError(f"Bad request ({tag}): {e}") from e
        raise LLMError(f"LLM call failed after {max_retries} retries ({tag}): {last_err}")

    def _parse(self, out, latency: float) -> LLMResponse:
        ch = out.choices[0]
        msg = ch.message
        tool_calls = []
        for i, tc in enumerate(getattr(msg, "tool_calls", None) or []):
            fn = tc.function
            tool_calls.append({"id": tc.id or f"call_{i}", "name": fn.name,
                               "arguments": fn.arguments or "{}"})
        usage = getattr(out, "usage", None)
        reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
        return LLMResponse(
            content=msg.content or "",
            tool_calls=tool_calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=latency,
            model=getattr(out, "model", self.model) or self.model,
            finish_reason=ch.finish_reason,
            reasoning=reasoning if isinstance(reasoning, str) else None,
        )


_LLM_INSTANCES: dict[str, LLM] = {}
_LOCK = threading.Lock()


def make_llm(cfg_llm: dict) -> LLM:
    """One client per (provider, model, cache) so throttling is shared across threads."""
    s = llm_settings(cfg_llm)
    # the whole config is the key: a changed temperature or extra_body must not reuse the old client
    k = json.dumps([cfg_llm, s["model"], s["base_url"]], sort_keys=True, default=str)
    with _LOCK:
        if k not in _LLM_INSTANCES:
            _LLM_INSTANCES[k] = LLM(cfg_llm)
        return _LLM_INSTANCES[k]
