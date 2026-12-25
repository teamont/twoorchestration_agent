# -*- coding: utf-8 -*-
"""LangGraph 集成测试：ReActGraph、OrchestratorGraph。"""

from __future__ import annotations

from typing import Any

import pytest


# ---------------------------------------------------------------------------
# ReActGraph
# ---------------------------------------------------------------------------

class TestReActGraph:
    """ReActGraph (LangGraph StateGraph) 测试。"""

    @pytest.fixture
    def graph_cls(self) -> Any:
        from app.core.agent.graphs.react_graph import ReActGraph
        return ReActGraph

    @pytest.mark.asyncio
    async def test_direct_answer(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, graph_cls: Any,
    ) -> None:
        """LLM 直接返回 Final Answer。"""
        fake_llm._responses = ["Final Answer: 图测试通过"]
        graph = graph_cls(fake_llm, fake_tools, fake_memory, max_steps=3)
        compiled = graph.build_graph()

        result = await compiled.ainvoke({
            "query": "你好",
            "session_id": "g1",
            "tool_names": [],
            "memory_snippets": [],
            "max_steps": 3,
        })

        assert result["success"]
        assert "图测试通过" in result["final_answer"]
        assert result["steps"][-1].get("final") is True

    @pytest.mark.asyncio
    async def test_single_tool_call(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, graph_cls: Any,
    ) -> None:
        """一次工具调用后得出答案。"""
        fake_llm._responses = [
            'Thought: 需要计算\nAction: calculator\nAction Input: {"expression": "40+2"}',
            "Final Answer: 答案是 42",
        ]
        graph = graph_cls(fake_llm, fake_tools, fake_memory, max_steps=5)
        compiled = graph.build_graph()

        result = await compiled.ainvoke({
            "query": "40+2等于几",
            "session_id": "g2",
            "tool_names": ["calculator"],
            "max_steps": 5,
        })

        assert result["success"]
        assert len(result["steps"]) >= 2
        # 应有至少一个含 observation 的步骤
        obs_steps = [s for s in result["steps"] if s.get("observation")]
        assert len(obs_steps) >= 1
        assert len(fake_tools.calls) >= 1

    @pytest.mark.asyncio
    async def test_max_steps_reached(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, graph_cls: Any,
    ) -> None:
        """达到最大步数停止。"""
        fake_llm._responses = [
            'Thought: 继续\nAction: calculator\nAction Input: {"expression": "1+1"}',
        ] * 10
        graph = graph_cls(fake_llm, fake_tools, fake_memory, max_steps=2)
        compiled = graph.build_graph()

        result = await compiled.ainvoke({
            "query": "复杂问题",
            "session_id": "g3",
            "tool_names": ["calculator"],
            "max_steps": 2,
        })

        assert not result["success"]
        assert "最大步数" in (result.get("error") or "")

    @pytest.mark.asyncio
    async def test_memory_saved_on_finalize(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, graph_cls: Any,
    ) -> None:
        """完成时保存答案到记忆。"""
        fake_llm._responses = ["Final Answer: 记忆保存测试"]
        graph = graph_cls(fake_llm, fake_tools, fake_memory, max_steps=3)
        compiled = graph.build_graph()

        await compiled.ainvoke({
            "query": "remember this",
            "session_id": "g_mem",
            "tool_names": [],
            "max_steps": 3,
        })

        assistant_turns = [t for t in fake_memory.turns if t["role"] == "assistant"]
        assert len(assistant_turns) >= 1
        assert "agent" in assistant_turns[0].get("metadata", {})

    @pytest.mark.asyncio
    async def test_llm_call_fails(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, graph_cls: Any,
    ) -> None:
        """LLM 调用失败时返回错误。"""
        class FailingLLM:
            async def acomplete(self, messages: Any, **kwargs: Any) -> str:
                raise RuntimeError("模型不可用")

        graph = graph_cls(FailingLLM(), fake_tools, fake_memory, max_steps=3)
        compiled = graph.build_graph()

        result = await compiled.ainvoke({
            "query": "测试",
            "session_id": "g_err",
            "tool_names": [],
            "max_steps": 3,
        })

        assert not result["success"]
        assert "LLM" in (result.get("error") or "")


# ---------------------------------------------------------------------------
# OrchestratorGraph
# ---------------------------------------------------------------------------

class TestOrchestratorGraph:
    """OrchestratorGraph 编排器测试。"""

    @pytest.fixture
    def orch_graph_cls(self) -> Any:
        from app.core.agent.graphs.orchestrator_graph import OrchestratorGraph
        return OrchestratorGraph

    @pytest.mark.asyncio
    async def test_react_mode_via_graph(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, orch_graph_cls: Any,
    ) -> None:
        """编排器图以 react 模式运行。"""
        fake_llm._responses = ["Final Answer: 编排器图测试通过"]
        orch = orch_graph_cls(
            llm=fake_llm,
            tools=fake_tools,
            memory=fake_memory,
            config={"enable_reflection": False},
        )
        compiled = orch.compile()

        result = await compiled.ainvoke({
            "user_input": "你好",
            "session_id": "og1",
            "mode": "react",
            "intent": {},
        })

        assert result["success"]
        assert "编排器图" in result["final_answer"]

    @pytest.mark.asyncio
    async def test_react_with_intent_restricts_tools(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, orch_graph_cls: Any,
    ) -> None:
        """意图限制工具白名单时应生效。"""
        fake_llm._responses = [
            'Thought: 需要搜索\nAction: web_search\nAction Input: {"query": "test"}',
            "Final Answer: 搜索受限",
        ]
        orch = orch_graph_cls(
            llm=fake_llm,
            tools=fake_tools,
            memory=fake_memory,
            config={"enable_reflection": False},
        )
        compiled = orch.compile()

        result = await compiled.ainvoke({
            "user_input": "搜索一下",
            "session_id": "og2",
            "mode": "react",
            "intent": {"allowed_tools": ["calculator"]},  # 只允许 calculator
        })

        # 应能完成（第一步被拒绝，第二步给 Final Answer）
        assert result["success"]

    @pytest.mark.asyncio
    async def test_no_tools_empty_list(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, orch_graph_cls: Any,
    ) -> None:
        """allowed_tools=[] 表示纯推理无工具。"""
        fake_llm._responses = ["Final Answer: 纯推理回答"]
        orch = orch_graph_cls(
            llm=fake_llm,
            tools=fake_tools,
            memory=fake_memory,
            config={"enable_reflection": False},
        )
        compiled = orch.compile()

        result = await compiled.ainvoke({
            "user_input": "闲聊",
            "session_id": "og_empty",
            "mode": "react",
            "intent": {"allowed_tools": []},  # 不使用任何工具
        })

        assert result["success"]


# ---------------------------------------------------------------------------
# AgentOrchestrator.run_with_graph()
# ---------------------------------------------------------------------------

class TestOrchestratorRunWithGraph:
    """AgentOrchestrator.run_with_graph() 方法测试。"""

    @pytest.fixture
    def orch(self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any) -> Any:
        from app.core.agent.orchestrator import AgentOrchestrator

        class FakeConfig:
            def get(self, key: str, default: Any = None) -> Any:
                defaults = {
                    "enable_reflection": False,
                    "fallback_react_on_plan_failure": True,
                    "react_max_steps": 5,
                    "max_replan_attempts": 2,
                    "reflection_min_quality": 60,
                }
                return defaults.get(key, default)

        class FakeModelRouter:
            def __init__(self, llm: Any) -> None:
                self._llm = llm
            def get_llm(self, purpose: str) -> Any:
                return self._llm

        return AgentOrchestrator(
            config=FakeConfig(),
            model_router=FakeModelRouter(fake_llm),
            memory_manager=fake_memory,
            tool_registry=fake_tools,
            tracer=fake_tracer,
        )

    @pytest.mark.asyncio
    async def test_run_with_graph_react(self, orch: Any, fake_llm: Any) -> None:
        """run_with_graph() 以 react 模式执行。"""
        fake_llm._responses = ["Final Answer: run_with_graph 测试通过"]
        resp = await orch.run_with_graph("你好", session_id="rwg1", mode="react")
        assert resp.success
        assert "run_with_graph" in resp.answer
        assert resp.mode_used == "react"

    @pytest.mark.asyncio
    async def test_run_with_graph_with_intent(self, orch: Any, fake_llm: Any) -> None:
        """带意图上下文执行。"""
        from app.core.agent.orchestrator import IntentContext

        fake_llm._responses = ["Final Answer: 意图感知完成"]
        intent = IntentContext(intent="问答", confidence=0.9, allowed_tools=None)
        resp = await orch.run_with_graph("测试", session_id="rwg2", intent=intent)
        assert resp.success
        assert resp.intent.intent == "问答"

    @pytest.mark.asyncio
    async def test_returns_consistent_response_format(self, orch: Any, fake_llm: Any) -> None:
        """验证 run_with_graph 返回格式与 run() 一致。"""
        fake_llm._responses = ["Final Answer: 格式一致"]
        # 用 run() 和 run_with_graph() 各执行一次
        resp_native = await orch.run("test", session_id="fmt1", mode="react")
        resp_graph = await orch.run_with_graph("test", session_id="fmt2", mode="react")

        # 两者字段应相同
        assert resp_graph.success == resp_native.success
        assert hasattr(resp_graph, "answer")
        assert hasattr(resp_graph, "steps")
        assert hasattr(resp_graph, "trace_id")
        assert hasattr(resp_graph, "mode_used")
        assert hasattr(resp_graph, "reflection")
