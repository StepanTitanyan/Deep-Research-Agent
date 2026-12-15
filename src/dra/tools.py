"""Synchronous client for the retrieval MCP server + formatting of tool results for the LLM.

The agent code is synchronous (simpler to read, easy to parallelise with threads), while
the MCP SDK is async. `ToolClient` runs one MCP session on a private event-loop thread and
exposes a thread-safe blocking `call()`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from contextlib import AsyncExitStack

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from .config import ROOT
from .formatting import docs_in, format_document, format_search, format_tool_result, sentences_in  # noqa: F401


class ToolError(RuntimeError):
    pass


class ToolClient:
    def __init__(self, retrieval_cfg: dict, corpus_path: str, transport: str = "stdio"):
        self.retrieval_cfg = retrieval_cfg
        self.corpus_path = corpus_path
        self.transport = transport
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._stack: AsyncExitStack | None = None
        self._client: Client | None = None
        self.tool_specs: list[dict] = []
        self._run(self._connect())

    def _run(self, coro, timeout: float | None = 300):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _connect(self):
        self._stack = AsyncExitStack()
        if self.transport == "inprocess":
            from .mcp_server import build_server
            target = build_server(self.retrieval_cfg, self.corpus_path)
        else:
            env = dict(os.environ)
            env["DRA_RETRIEVAL_JSON"] = json.dumps(self.retrieval_cfg)
            env["DRA_CORPUS_PATH"] = self.corpus_path
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
            target = StdioServerParameters(command=sys.executable, args=["-m", "dra.mcp_server"], env=env)
        self._client = await self._stack.enter_async_context(Client(target, read_timeout_seconds=300))
        tools = await self._client.list_tools()
        self.tool_specs = [
            {"type": "function", "function": {"name": t.name, "description": t.description or "",
                                              "parameters": t.input_schema if hasattr(t, "input_schema") else t.inputSchema}}
            for t in tools.tools
        ]

    async def _call(self, name: str, args: dict):
        res = await self._client.call_tool(name, args)
        is_error = getattr(res, "is_error", None) or getattr(res, "isError", False)
        data = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        if data is None:
            text = "".join(getattr(c, "text", "") for c in (res.content or []))
            try:
                data = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                data = {"text": text}
        if isinstance(data, dict) and set(data) == {"result"}:
            data = data["result"]
        if is_error:
            raise ToolError(str(data))
        return data

    def call(self, name: str, args: dict) -> tuple[dict, float]:
        t0 = time.monotonic()
        out = self._run(self._call(name, args))
        return out, time.monotonic() - t0

    def close(self) -> None:
        if self._stack is not None:
            try:
                self._run(self._stack.aclose(), timeout=30)
            except Exception:
                pass
            self._stack = None
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
