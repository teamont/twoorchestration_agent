# -*- coding: utf-8 -*-
"""
LangGraph 编排器图：组合 ReAct + Plan-Execute 为条件路由。

该模块是 orchestator.py 的 LangGraph 替代实现：
- 根据 mode 选择 ReActGraph 或 PlanExecuteGraph 作为子图
- 添加反思节点
- 统一的追踪与错误处理
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, StateGraph
from loguru import logger

from app.core.agent.graphs.plan_execute_graph import PlanExecuteGraph
from app.core.agent.graphs.react_graph import ReActGraph
from app.core.agent.planner import PlannerAgent
from app.core.agent.react_agent import ReActAgent as NativeReActAgent
from app.core.agent.reflection import ReflectionAgent

# ---------------------------------------------------------------------------
# 编排器状态
# ---------------------------------------------------------------------------


class OrchestratorGraphState(TypedDict, total=False):
    """编排器图状态。"""

    user_input: str
    session_id: str
    mode: str  # "react" | "plan_execute"
    intent: Dict[str, Any]

    # 子图输出
    final_answer: str
    success: bool
    steps: List[Dict[str, Any]]
    error: Optional[str]

    # 反思
    reflection_report: Optional[Dict[str, Any]]
    degraded: bool


NODE_AGENT = "agent"
NODE_REFLECTION = "reflection"


class OrchestratorGraph:
    """用 LangGraph 编译的编排器图。

    使用方式：
        orch = OrchestratorGraph(llm, tools, memory, config)
        compiled = orch.compile()
        result = await compiled.ainvoke({"user_input": "...", "session_id": "s1", "mode": "react"})
    """

    def __init__(
        self,
        llm: Any,  # get_llm(purpose) 或直接 LLM
        tools: Any,  # ToolInvoker protocol
        memory: Any = None,  # MemoryLike protocol
        config: Dict[str, Any] | None = None,
    ) -> None:
        self._llm = llm
        self._tools = tools
        self._memory = memory
        cfg = config or {}
        self._enable_reflection = bool(cfg.get("enable_reflection", True))
        self._fallback_on_plan_failure = bool(cfg.get("fallback_react_on_plan_failure", True))
        self._react_max_steps = int(cfg.get("react_max_steps", 10))
        self._max_replan_attempts = int(cfg.get("max_replan_attempts", 2))
        self._reflection_min_quality = int(cfg.get("reflection_min_quality", 60))

        # 懒加载子图
        self._react_graph: Any = None
        self._plan_graph: Any = None
        self._compiled_react: Any = None
        self._compiled_plan: Any = None

    def _get_react_graph(self) -> Any:
        if self._compiled_react is None:
            self._react_graph = ReActGraph(
                llm=self._llm,
                tool_invoker=self._tools,
                memory=self._memory,
                max_steps=self._react_max_steps,
            )
            self._compiled_react = self._react_graph.build_graph()
        return self._compiled_react

    def _get_plan_graph(self) -> Any:
        if self._compiled_plan is None:
            self._plan_graph = PlanExecuteGraph(
                llm=self._llm,
                tool_invoker=self._tools,
                memory=self._memory,
                max_replan_attempts=self._max_replan_attempts,
            )
            self._compiled_plan = self._plan_graph.build_graph()
        return self._compiled_plan

    def compile(self) -> Any:
        """编译编排器图。"""
        builder = StateGraph(OrchestratorGraphState)

        builder.add_node(NODE_AGENT, self._run_agent)
        builder.add_node(NODE_REFLECTION, self._run_reflection)

        builder.set_entry_point(NODE_AGENT)

        # agent → reflection（如果开启）或 END
        builder.add_conditional_edges(
            NODE_AGENT,
            self._route_after_agent,
            {
                "reflection": NODE_REFLECTION,
                "end": END,
            },
        )

        builder.add_edge(NODE_REFLECTION, END)

        return builder.compile()

    async def run_stream(
        self,
        user_input: str,
        session_id: str,
        mode: str = "react",
        intent: Dict[str, Any] | None = None,
    ) -> "AsyncIterator[Dict[str, Any]]":
        """
        流式执行编排器：使用 native Agent 的流式方法，支持 plan_execute 和 react。

        yield 事件类型：
        - plan_execute: intent → plan_start → plan → task_start → task_complete → ... → final
        - react: intent → start → think → observe → ... → final
        """
        intent_ctx = intent or {}
        allowed_tools = intent_ctx.get("allowed_tools")

        # 工具白名单逻辑（与 _run_agent 一致）
        if allowed_tools is not None:
            all_names = []
            if hasattr(self._tools, "list_tool_names"):
                try:
                    all_names = self._tools.list_tool_names()
                except Exception:
                    pass
            tool_names = [n for n in allowed_tools if n in all_names]
        else:
            tool_names = []
            if hasattr(self._tools, "list_tool_names"):
                try:
                    tool_names = self._tools.list_tool_names()
                except Exception:
                    pass

        # 记忆检索
        extra_system = ""
        if intent_ctx.get("intent"):
            extra_system = f"当前识别意图：{intent_ctx.get('intent', '')}，槽位：{intent_ctx.get('slots', {})}"

        yield {
            "type": "intent",
            "intent": intent_ctx.get("intent", "general"),
            "confidence": intent_ctx.get("confidence", 1.0),
        }

        if mode == "plan_execute":
            # 使用 native PlannerAgent 的流式方法
            planner = PlannerAgent(
                llm=self._llm,
                tools=self._tools,
                memory=self._memory,
                max_replan_attempts=self._max_replan_attempts,
            )

            async for event in planner.run_stream(
                query=user_input,
                session_id=session_id,
                tool_names=tool_names,
            ):
                if event["type"] == "final":
                    yield {
                        "type": "final",
                        "answer": event.get("answer", ""),
                        "mode_used": "plan_execute",
                        "success": event.get("success", False),
                        "steps": event.get("steps", []),
                    }
                else:
                    yield event

        else:
            # 使用 native ReActAgent 的流式方法
            react_agent = NativeReActAgent(
                llm=self._llm,
                tools=self._tools,
                memory=self._memory,
                max_steps=self._react_max_steps,
                session_id=session_id,
            )

            ctx: Dict[str, Any] = {
                "session_id": session_id,
                "tool_names": tool_names,
                "extra_system": extra_system,
            }

            async for event in react_agent.run_stream(user_input, ctx):
                yield event

    async def _run_agent(self, state: OrchestratorGraphState) -> OrchestratorGraphState:
        """执行 Agent 子图（含记忆检索）。"""
        mode = state.get("mode", "react")
        user_input = state["user_input"]
        session_id = state.get("session_id", "default")
        intent = state.get("intent", {})

        # 工具名处理：None=全部, []='无工具, 非空=白名单
        # 与手写编排器 _tool_names() 保持一致
        allowed_tools = intent.get("allowed_tools")
        if allowed_tools is not None:
            # 明确指定了工具列表（可能是空列表，表示不使用工具）
            all_names = []
            if hasattr(self._tools, "list_tool_names"):
                try:
                    all_names = self._tools.list_tool_names()
                except Exception:
                    pass
            tool_names = [n for n in allowed_tools if n in all_names]
        else:
            # None = 不限制，使用全部工具
            tool_names = []
            if hasattr(self._tools, "list_tool_names"):
                try:
                    tool_names = self._tools.list_tool_names()
                except Exception:
                    pass

        # 记忆检索
        memory_snippets: List[str] = []
        if self._memory is not None:
            try:
                memory_snippets = await self._memory.get_relevant(session_id, user_input, limit=8)
            except Exception:
                logger.exception("LangGraph 记忆检索失败")

        extra_system = ""
        if intent.get("intent"):
            extra_system = f"当前识别意图：{intent.get('intent', '')}，槽位：{intent.get('slots', {})}"

        try:
            if mode == "plan_execute":
                graph = self._get_plan_graph()
                result = await graph.ainvoke({
                    "query": user_input,
                    "session_id": session_id,
                    "tool_names": tool_names,
                    "memory_snippets": memory_snippets,
                    "max_replan_attempts": self._max_replan_attempts,
                })
                state["success"] = result.get("success", False)
                state["final_answer"] = result.get("final_answer", "")
                state["steps"] = result.get("steps", [])

                # 降级：Plan 失败时回退 ReAct
                if not state["success"] and self._fallback_on_plan_failure:
                    logger.info("LangGraph Plan-Execute 失败，降级为 ReAct")
                    state["degraded"] = True
                    react_graph = self._get_react_graph()
                    react_result = await react_graph.ainvoke({
                        "query": user_input,
                        "session_id": session_id,
                        "tool_names": tool_names,
                        "memory_snippets": memory_snippets,
                        "extra_system": "[降级] " + extra_system,
                        "max_steps": self._react_max_steps,
                    })
                    state["success"] = react_result.get("success", False)
                    state["final_answer"] = react_result.get("final_answer", "")
                    react_steps = react_result.get("steps", [])
                    state["steps"] = state["steps"] + react_steps
            else:
                graph = self._get_react_graph()
                result = await graph.ainvoke({
                    "query": user_input,
                    "session_id": session_id,
                    "tool_names": tool_names,
                    "memory_snippets": memory_snippets,
                    "extra_system": extra_system,
                    "max_steps": self._react_max_steps,
                })
                state["success"] = result.get("success", False)
                state["final_answer"] = result.get("final_answer", "")
                state["steps"] = result.get("steps", [])
        except Exception as e:
            logger.exception("Agent 子图执行失败")
            state["success"] = False
            state["error"] = str(e)
            state["final_answer"] = ""

        return state

    def _route_after_agent(
        self, state: OrchestratorGraphState,
    ) -> Literal["reflection", "end"]:
        if self._enable_reflection and state.get("final_answer"):
            return "reflection"
        return "end"

    async def _run_reflection(self, state: OrchestratorGraphState) -> OrchestratorGraphState:
        """反思节点。"""
        try:
            reflection_llm = self._llm  # 复用同一个 LLM
            agent = ReflectionAgent(
                llm=reflection_llm,
                min_quality_to_pass=self._reflection_min_quality,
            )
            trace_summary = str([
                s.get("phase") or s.get("subtask_id") for s in state.get("steps", [])[-20:]
            ])

            report = await agent.reflect(
                state["user_input"],
                state.get("final_answer", ""),
                evidence_snippets=None,
                trace_summary=trace_summary,
            )

            state["reflection_report"] = {
                "quality_score": report.quality_score,
                "is_complete": report.is_complete,
                "likely_hallucination": report.likely_hallucination,
                "hallucination_reasons": report.hallucination_reasons,
                "completeness_notes": report.completeness_notes,
                "suggestions": report.suggestions,
                "summary": report.summary,
            }
        except Exception as e:
            logger.warning("LangGraph 反思阶段失败，已跳过: %s", e)

        return state
