# -*- coding: utf-8 -*-
"""pytest 共享 fixtures。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 环境隔离
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """每次测试隔离环境变量，防止真实 .env 干扰。"""
    monkeypatch.setattr("app.config.Settings.model_config", {
        "env_file": ".env.test",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    })
    # 确保不读真实 .env 中的 LLM_MODELS
    monkeypatch.setenv("LLM_MODELS", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///./data/test_agent.db")
    monkeypatch.setenv("MEMORY_BACKEND", "in_memory")
    monkeypatch.setenv("VECTOR_BACKEND", "in_memory")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")


# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

class FakeLLM:
    """模拟 LLM：按 messages 内容返回预设回复。"""

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = responses or ["Final Answer: 测试结果"]
        self._call_count = 0
        self.calls: list[dict[str, Any]] = []

    async def acomplete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        idx = min(self._call_count, len(self._responses) - 1)
        resp = self._responses[idx]
        self._call_count += 1
        return resp

    async def ainvoke(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return await self.acomplete(messages, **kwargs)

    async def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        return await self.acomplete(messages, **kwargs)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


# ---------------------------------------------------------------------------
# Mock Tool Invoker
# ---------------------------------------------------------------------------

class FakeToolInvoker:
    """模拟工具调用器：按名称返回预设结果。"""

    def __init__(self, responses: dict[str, str] | None = None) -> None:
        self._responses = responses or {}
        self.calls: list[dict[str, Any]] = []

    def list_tool_names(self) -> list[str]:
        return list(self._responses.keys()) or ["calculator", "web_search", "datetime"]

    async def invoke(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append({"name": name, "arguments": arguments})
        return self._responses.get(name, f"[{name}] 执行成功")


@pytest.fixture
def fake_tools() -> FakeToolInvoker:
    return FakeToolInvoker({
        "calculator": "126.0",
        "datetime": "2026-07-24 16:30:00",
        "web_search": "搜索结果...",
    })


# ---------------------------------------------------------------------------
# Mock Memory
# ---------------------------------------------------------------------------

class FakeMemory:
    """模拟记忆管理器。"""

    def __init__(self) -> None:
        self.turns: list[dict[str, Any]] = []
        self.memories: list[str] = []

    async def get_relevant(self, session_id: str, query: str, limit: int = 8) -> list[str]:
        return self.memories[-limit:]

    async def append_turn(
        self, session_id: str, role: str, content: str, metadata: dict[str, Any] | None = None,
    ) -> None:
        self.turns.append({
            "session_id": session_id, "role": role,
            "content": content, "metadata": metadata,
        })


@pytest.fixture
def fake_memory() -> FakeMemory:
    return FakeMemory()


# ---------------------------------------------------------------------------
# Mock Tracer
# ---------------------------------------------------------------------------

class FakeTracer:
    """模拟追踪器。"""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []
        self._counter = 0

    def new_trace_id(self) -> str:
        self._counter += 1
        return f"trace-{self._counter}"

    def start_span(self, name: str, trace_id: str, attributes: dict[str, Any] | None = None) -> dict[str, Any]:
        span = {"name": name, "trace_id": trace_id, "attributes": attributes or {}}
        self.spans.append(span)
        return span

    def end_span(self, span: Any, error: BaseException | None = None) -> None:
        pass

    def log_event(self, trace_id: str, name: str, payload: dict[str, Any]) -> None:
        self.events.append({"trace_id": trace_id, "name": name, "payload": payload})


@pytest.fixture
def fake_tracer() -> FakeTracer:
    return FakeTracer()
