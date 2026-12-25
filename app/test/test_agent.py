# -*- coding: utf-8 -*-
"""Agent 编排集成测试：ReAct 循环、Stream、Planner、Reflection。"""

from __future__ import annotations

from typing import Any

import pytest


# ---------------------------------------------------------------------------
# ReActAgent 核心测试
# ---------------------------------------------------------------------------

class TestReActAgent:
    """ReAct Agent 运行测试（使用 Mock LLM + Tools + Memory）。"""

    @pytest.fixture
    def agent_cls(self) -> Any:
        from app.core.agent.react_agent import ReActAgent
        return ReActAgent

    @pytest.mark.asyncio
    async def test_direct_answer_without_tools(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """LLM 直接返回 Final Answer 不调用工具。"""
        fake_llm._responses = ["Final Answer: 你好！有什么可以帮助你的？"]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="s1")
        result = await agent.run("你好", {"tool_names": []})
        assert result.success
        assert "你好" in result.final_answer
        assert len(fake_tools.calls) == 0

    @pytest.mark.asyncio
    async def test_single_tool_call(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """一次工具调用后得出答案。"""
        fake_llm._responses = [
            'Thought: 需要计算\nAction: calculator\nAction Input: {"expression": "1+2"}',
            "Final Answer: 结果是 3",
        ]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="s2")
        result = await agent.run("1+2等于几", {"tool_names": ["calculator"]})
        assert result.success
        assert "3" in result.final_answer
        assert len(fake_tools.calls) == 1

    @pytest.mark.asyncio
    async def test_multi_step_tool_calls(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """多次工具调用后才完成。"""
        fake_llm._responses = [
            'Thought: 第一次搜索\nAction: web_search\nAction Input: {"query": "test1"}',
            'Thought: 第二次搜索\nAction: web_search\nAction Input: {"query": "test2"}',
            "Final Answer: 综合两次搜索的结果",
        ]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=5, session_id="s3")
        result = await agent.run("综合查询", {"tool_names": ["web_search"]})
        assert result.success
        assert len(result.steps) >= 3
        # 两次工具调用 + 一次 final answer
        action_steps = [s for s in result.steps if s.get("action")]
        assert len(action_steps) == 2

    @pytest.mark.asyncio
    async def test_reaches_max_steps(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """达到最大步数仍未得出结果。"""
        # 始终返回需要工具的回复，永远不给 Final Answer
        fake_llm._responses = [
            'Thought: 需要计算\nAction: calculator\nAction Input: {"expression": "1+1"}',
        ] * 10
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="s4")
        result = await agent.run("复杂问题", {"tool_names": ["calculator"]})
        assert not result.success
        assert "最大步数" in (result.error or "")

    @pytest.mark.asyncio
    async def test_tool_not_in_allowlist(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """Agent 尝试调用的工具不在白名单中。"""
        fake_llm._responses = [
            'Thought: 需要搜索\nAction: web_search\nAction Input: {"query": "test"}',
            "Final Answer: 工具受限，无法搜索",
        ]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="s5")
        result = await agent.run("搜索", {"tool_names": ["calculator"]})  # 只允许 calculator
        assert result.success  # 第二轮到 Final Answer
        # 第一步应该收到"错误"observation
        steps = result.steps
        obs_error = next((s["observation"] for s in steps if s.get("action") == "web_search"), "")
        assert "错误" in obs_error or "不在允许列表" in obs_error

    @pytest.mark.asyncio
    async def test_memory_is_saved(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """Agent 完成后将回复保存到记忆。"""
        fake_llm._responses = ["Final Answer: 记住了！"]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="s6")
        await agent.run("记住这个问题", {"tool_names": []})
        # 记忆应有一条 assistant 消息
        assistant_turns = [t for t in fake_memory.turns if t["role"] == "assistant"]
        assert len(assistant_turns) >= 1

    @pytest.mark.asyncio
    async def test_llm_call_fails(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """LLM 调用失败时返回错误。"""
        class FailingLLM:
            async def acomplete(self, messages: Any, **kwargs: Any) -> str:
                raise RuntimeError("LLM 不可用")
        agent = agent_cls(FailingLLM(), fake_tools, fake_memory, max_steps=3, session_id="s7")
        result = await agent.run("测试", {"tool_names": []})
        assert not result.success
        assert "LLM" in (result.error or "")


# ---------------------------------------------------------------------------
# ReActAgent 流式测试
# ---------------------------------------------------------------------------

class TestReActAgentStream:
    """ReAct Agent 流式测试。"""

    @pytest.fixture
    def agent_cls(self) -> Any:
        from app.core.agent.react_agent import ReActAgent
        return ReActAgent

    @pytest.mark.asyncio
    async def test_stream_emits_events(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """流式执行应依次发出 start → think → final 事件。"""
        fake_llm._responses = ["Final Answer: 流式测试通过"]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=3, session_id="ss1")
        events = []
        async for evt in agent.run_stream("测试流式", {"tool_names": []}):
            events.append(evt)

        types = [e["type"] for e in events]
        assert "start" in types
        assert "think" in types
        assert "final" in types

    @pytest.mark.asyncio
    async def test_stream_with_tool_call(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, agent_cls: Any,
    ) -> None:
        """流式执行含工具调用时应 emit observe 事件。"""
        fake_llm._responses = [
            'Thought: 需要计算\nAction: calculator\nAction Input: {"expression": "5*3"}',
            "Final Answer: 结果是 15",
        ]
        agent = agent_cls(fake_llm, fake_tools, fake_memory, max_steps=5, session_id="ss2")
        events = []
        async for evt in agent.run_stream("5*3等于几", {"tool_names": ["calculator"]}):
            events.append(evt)

        types = [e["type"] for e in events]
        assert "observe" in types
        assert "final" in types


# ---------------------------------------------------------------------------
# AgentOrchestrator 集成测试
# ---------------------------------------------------------------------------

class TestAgentOrchestrator:
    """编排器集成测试（使用 Mock 依赖）。"""

    def _build_orch(self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any) -> Any:
        from app.core.agent.orchestrator import AgentOrchestrator

        class FakeConfig:
            def get(self, key: str, default: Any = None) -> Any:
                defaults = {
                    "enable_reflection": False,
                    "fallback_react_on_plan_failure": True,
                    "react_max_steps": 5,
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
    async def test_react_mode(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any,
    ) -> None:
        """编排器以 react 模式运行。"""
        fake_llm._responses = ["Final Answer: 编排器测试通过"]
        orch = self._build_orch(fake_llm, fake_tools, fake_memory, fake_tracer)
        resp = await orch.run("你好", session_id="orch1", mode="react")
        assert resp.success
        assert "编排器" in resp.answer
        assert resp.mode_used == "react"

    @pytest.mark.asyncio
    async def test_save_user_message(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any,
    ) -> None:
        """保存用户消息到记忆。"""
        orch = self._build_orch(fake_llm, fake_tools, fake_memory, fake_tracer)
        await orch.save_user_message("s1", "这是用户消息")
        assert len(fake_memory.turns) == 1
        assert fake_memory.turns[0]["role"] == "user"

    @pytest.mark.asyncio
    async def test_run_with_intent(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any,
    ) -> None:
        """带意图上下文运行。"""
        from app.core.agent.orchestrator import IntentContext

        fake_llm._responses = ["Final Answer: 意图感知测试完成"]
        orch = self._build_orch(fake_llm, fake_tools, fake_memory, fake_tracer)
        intent = IntentContext(intent="问答", confidence=0.8, allowed_tools=None, slots={})
        resp = await orch.run("测试", session_id="orch2", intent=intent)
        assert resp.success
        assert resp.intent.intent == "问答"

    @pytest.mark.asyncio
    async def test_planner_self_heals_on_bad_plan(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any,
    ) -> None:
        """Plan-Execute 的 plan 生成失败时，planner 内部回退为直接回答，不触发编排器降级。"""
        # Planner 内部有容错：plan 解析失败 → 创建 fallback 子任务直接用 LLM 回答
        fake_llm._responses = [
            "NOT_VALID_JSON",  # Planner plan() 解析失败
            "Final Answer: 容错后的回答",
        ]
        orch = self._build_orch(fake_llm, fake_tools, fake_memory, fake_tracer)
        resp = await orch.run("测试容错", session_id="orch_fallback", mode="plan_execute")
        # Planner 内部容错：用 fallback 子任务回答，success=True
        assert resp.success
        assert "容错" in resp.answer

    @pytest.mark.asyncio
    async def test_no_tools_pure_reasoning(
        self, fake_llm: Any, fake_tools: Any, fake_memory: Any, fake_tracer: Any,
    ) -> None:
        """无工具可用时纯推理返回答案。"""
        from app.core.agent.orchestrator import IntentContext

        fake_llm._responses = ["Final Answer: 纯推理回答"]
        orch = self._build_orch(fake_llm, fake_tools, fake_memory, fake_tracer)
        intent = IntentContext(intent="闲聊", confidence=0.9, allowed_tools=[], slots={})
        resp = await orch.run("聊天", session_id="orch4", intent=intent)
        assert resp.success
