# -*- coding: utf-8 -*-
"""
Agent 编排器：根据意图与模式选择 ReAct 或 Plan-and-Execute，串联记忆、工具与追踪。
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence

from app.core.agent.planner import PlannerAgent
from app.core.agent.react_agent import AgentResult, ReActAgent
from app.core.agent.reflection import ReflectionAgent, ReflectionReport

logger = logging.getLogger(__name__)

OrchestrationMode = Literal["react", "plan_execute"]


# ---------------------------------------------------------------------------
# 依赖抽象（由基础设施层实现，此处仅约定接口）
# ---------------------------------------------------------------------------
class OrchestratorConfig(Protocol):
    """编排器配置：可从 dict 或配置对象读取。"""

    def get(self, key: str, default: Any = None) -> Any:
        ...


class ModelRouter(Protocol):
    """模型路由：按场景返回可调用的 LLM 封装。"""

    def get_llm(self, purpose: str) -> Any:
        """
        purpose 示例：\"react\"、\"planner\"、\"reflection\"
        返回对象需实现 async def acomplete(messages, **kwargs) -> str
        """
        ...


class MemoryManager(Protocol):
    """记忆管理。"""

    async def get_relevant(self, session_id: str, query: str, limit: int = 8) -> List[str]:
        ...

    async def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        ...


class ToolRegistry(Protocol):
    """工具注册表：列举与调用。"""

    def list_tool_names(self) -> List[str]:
        ...

    async def invoke(self, name: str, arguments: Dict[str, Any]) -> str:
        ...


class Tracer(Protocol):
    """全链路追踪：span + 事件日志。"""

    def new_trace_id(self) -> str:
        ...

    def start_span(self, name: str, trace_id: str, attributes: Optional[Dict[str, Any]] = None) -> Any:
        ...

    def end_span(self, span: Any, error: Optional[BaseException] = None) -> None:
        ...

    def log_event(self, trace_id: str, name: str, payload: Dict[str, Any]) -> None:
        ...


# ---------------------------------------------------------------------------
# 响应与意图上下文
# ---------------------------------------------------------------------------
@dataclass
class IntentContext:
    """
    意图识别结果（由上游 NLU/分类器注入）。
    编排器据此选择策略、工具子集或是否跳过重推理。
    """

    intent: str = "general"
    confidence: float = 1.0
    slots: Dict[str, Any] = field(default_factory=dict)
    preferred_mode: Optional[OrchestrationMode] = None
    allowed_tools: Optional[List[str]] = None


@dataclass
class AgentResponse:
    """编排器对外统一响应。"""

    answer: str
    mode_used: OrchestrationMode
    success: bool
    trace_id: str
    intent: IntentContext
    steps: List[Dict[str, Any]] = field(default_factory=list)
    reflection: Optional[ReflectionReport] = None
    error: Optional[str] = None
    degraded: bool = False


class _LLMAdapter:
    """将 ModelRouter 返回的 llm 统一为 acomplete 调用。"""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    async def acomplete(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> str:
        fn = getattr(self._llm, "acomplete", None)
        if callable(fn):
            return await fn(messages, **kwargs)
        fn2 = getattr(self._llm, "complete", None)
        if callable(fn2):
            # 同步实现时在线程中运行（简化：直接调用）
            import asyncio

            return await asyncio.to_thread(fn2, messages, **kwargs)
        raise TypeError("LLM 需实现 acomplete 或 complete")


class AgentOrchestrator:
    """
    Agent 编排器：
    - 根据 IntentContext 与 mode 选择 ReAct 或 Plan-and-Execute；
    - 管理会话级记忆与工具；
    - 记录全链路 trace；
    - 异常时降级（例如 Plan 失败则回退 ReAct）。
    """

    def __init__(
        self,
        config: OrchestratorConfig,
        model_router: ModelRouter,
        memory_manager: MemoryManager,
        tool_registry: ToolRegistry,
        tracer: Tracer,
    ) -> None:
        self._config = config
        self._model_router = model_router
        self._memory = memory_manager
        self._tools = tool_registry
        self._tracer = tracer
        self._enable_reflection = bool(config.get("enable_reflection", True))
        self._fallback_on_plan_failure = bool(config.get("fallback_react_on_plan_failure", True))

    async def save_user_message(self, session_id: str, content: str) -> None:
        """保存用户消息到记忆系统（供路由层在多轮对话前调用）。"""
        try:
            await self._memory.append_turn(session_id, "user", content)
        except Exception:
            logger.exception("保存用户消息到记忆失败")

    def _tool_names(self, intent: IntentContext) -> List[str]:
        all_names = self._tools.list_tool_names()
        # None = 不限制（使用全部工具）; [] = 不使用任何工具（纯推理）
        if intent.allowed_tools is not None:
            return [n for n in intent.allowed_tools if n in all_names]
        return all_names

    async def run(
        self,
        user_input: str,
        session_id: str,
        mode: str = "react",
        intent: Optional[IntentContext] = None,
        enable_reflection: Optional[bool] = None,
    ) -> AgentResponse:
        """
        执行 Agent 编排：集成记忆、工具、追踪与可选反思。

        :param enable_reflection: 覆盖全局配置的反思开关。
            True=强制开启, False=强制关闭, None=使用全局配置（默认True）
        """
        intent_ctx = intent or IntentContext()
        if intent_ctx.preferred_mode and mode == "react":
            mode = intent_ctx.preferred_mode  # 仅默认 react 时意图推荐才生效

        # 请求级覆盖 > 全局配置
        do_reflection = self._enable_reflection if enable_reflection is None else enable_reflection

        trace_id = self._tracer.new_trace_id()
        span = self._tracer.start_span(
            "orchestrator.run",
            trace_id,
            attributes={"session_id": session_id, "mode": mode, "intent": intent_ctx.intent},
        )

        self._tracer.log_event(
            trace_id,
            "orchestrator.start",
            {"user_input_len": len(user_input), "mode": mode},
        )

        steps: List[Dict[str, Any]] = []
        degraded = False
        error_msg: Optional[str] = None
        result: Optional[AgentResult] = None
        mode_used: OrchestrationMode = "react"

        try:
            if mode == "plan_execute":
                mode_used = "plan_execute"
                result = await self._run_plan_execute(
                    user_input,
                    session_id,
                    intent_ctx,
                    trace_id,
                    steps,
                )
                if not result.success and self._fallback_on_plan_failure:
                    self._tracer.log_event(trace_id, "orchestrator.fallback", {"to": "react"})
                    degraded = True
                    result = await self._run_react(
                        user_input,
                        session_id,
                        intent_ctx,
                        trace_id,
                        steps,
                        suffix="[降级] ",
                    )
                    mode_used = "react"
            else:
                result = await self._run_react(
                    user_input,
                    session_id,
                    intent_ctx,
                    trace_id,
                    steps,
                )

            answer = (result.final_answer if result else "") or ""
            success = bool(result and result.success)

            reflection_report: Optional[ReflectionReport] = None
            if do_reflection and answer:
                try:
                    reflection_report = await self._run_reflection(
                        user_input,
                        answer,
                        trace_id,
                        steps,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("反思阶段失败，已跳过: %s", e)
                    self._tracer.log_event(trace_id, "reflection.skipped", {"error": str(e)})

            resp = AgentResponse(
                answer=answer,
                mode_used=mode_used,
                success=success,
                trace_id=trace_id,
                intent=intent_ctx,
                steps=steps,
                reflection=reflection_report,
                error=result.error if result and not success else None,
                degraded=degraded,
            )
            self._tracer.end_span(span, error=None)
            return resp

        except Exception as e:  # noqa: BLE001
            logger.exception("编排器未捕获异常")
            error_msg = str(e)
            self._tracer.log_event(trace_id, "orchestrator.error", {"error": error_msg})
            self._tracer.end_span(span, error=e)
            return AgentResponse(
                answer="",
                mode_used="react",
                success=False,
                trace_id=trace_id,
                intent=intent_ctx,
                steps=steps,
                error=error_msg,
                degraded=degraded,
            )

    async def _run_react(
        self,
        user_input: str,
        session_id: str,
        intent: IntentContext,
        trace_id: str,
        steps: List[Dict[str, Any]],
        suffix: str = "",
    ) -> AgentResult:
        llm = _LLMAdapter(self._model_router.get_llm("react"))
        max_steps = int(self._config.get("react_max_steps", 10))

        async def trace_cb(rec: Dict[str, Any]) -> None:
            payload = {"ts": time.time(), **rec}
            steps.append(payload)
            self._tracer.log_event(trace_id, "react.step", payload)

        agent = ReActAgent(
            llm=llm,
            tools=self._tools,
            memory=self._memory,
            max_steps=max_steps,
            session_id=session_id,
        )

        ctx: Dict[str, Any] = {
            "session_id": session_id,
            "tool_names": self._tool_names(intent),
            "trace_callback": trace_cb,
            "extra_system": suffix + f"当前识别意图：{intent.intent}，槽位：{intent.slots}",
        }

        self._tracer.log_event(trace_id, "react.begin", {})
        result = await agent.run(user_input, ctx)
        self._tracer.log_event(
            trace_id,
            "react.end",
            {"success": result.success, "steps": len(result.steps)},
        )
        return result

    async def _run_plan_execute(
        self,
        user_input: str,
        session_id: str,
        intent: IntentContext,
        trace_id: str,
        steps: List[Dict[str, Any]],
    ) -> AgentResult:
        llm = _LLMAdapter(self._model_router.get_llm("planner"))

        async def trace_cb(payload: Dict[str, Any]) -> None:
            entry = {"ts": time.time(), **payload}
            steps.append(entry)
            self._tracer.log_event(trace_id, "plan_execute", entry)

        planner = PlannerAgent(
            llm=llm,
            tools=self._tools,
            memory=self._memory,
            max_replan_attempts=int(self._config.get("max_replan_attempts", 2)),
        )

        self._tracer.log_event(trace_id, "planner.begin", {})
        result = await planner.run_with_replan(
            user_input,
            session_id,
            tool_names=self._tool_names(intent),
            trace_callback=trace_cb,
        )
        self._tracer.log_event(
            trace_id,
            "planner.end",
            {"success": result.success, "steps": len(result.steps)},
        )
        return result

    async def _run_reflection(
        self,
        user_query: str,
        answer: str,
        trace_id: str,
        steps: List[Dict[str, Any]],
    ) -> ReflectionReport:
        llm = _LLMAdapter(self._model_router.get_llm("reflection"))
        agent = ReflectionAgent(llm=llm, min_quality_to_pass=int(self._config.get("reflection_min_quality", 60)))
        trace_summary = str([s.get("phase") or s.get("subtask_id") for s in steps[-20:]])
        self._tracer.log_event(trace_id, "reflection.begin", {})
        report = await agent.reflect(
            user_query,
            answer,
            evidence_snippets=None,
            trace_summary=trace_summary,
        )
        self._tracer.log_event(
            trace_id,
            "reflection.end",
            {"quality": report.quality_score, "hallucination": report.likely_hallucination},
        )
        return report

    async def run_with_graph(
        self,
        user_input: str,
        session_id: str,
        mode: str = "react",
        intent: Optional[IntentContext] = None,
        enable_reflection: Optional[bool] = None,
    ) -> AgentResponse:
        """
        使用 LangGraph StateGraph 执行 Agent 编排。

        相比 run()（手写循环），该方法使用 LangGraph 编译后的图：
        - 优点：可视化、checkpoint、human-in-the-loop
        - 缺点：少量序列化开销

        :return: AgentResponse（与 run() 返回格式一致）
        """
        from app.core.agent.graphs.orchestrator_graph import OrchestratorGraph

        intent_ctx = intent or IntentContext()
        if intent_ctx.preferred_mode and mode == "react":
            mode = intent_ctx.preferred_mode  # 仅默认 react 时意图推荐才生效
        do_reflection = self._enable_reflection if enable_reflection is None else enable_reflection

        trace_id = self._tracer.new_trace_id()
        self._tracer.log_event(trace_id, "orchestrator.graph.start", {
            "user_input_len": len(user_input), "mode": mode, "backend": "langgraph",
        })

        # 解析 LLM（与手写循环复用同一份模型路由）
        llm = _LLMAdapter(self._model_router.get_llm("react"))

        graph = OrchestratorGraph(
            llm=llm,
            tools=self._tools,
            memory=self._memory,
            config={
                "enable_reflection": do_reflection,
                "fallback_react_on_plan_failure": self._fallback_on_plan_failure,
                "react_max_steps": int(self._config.get("react_max_steps", 10)),
                "max_replan_attempts": int(self._config.get("max_replan_attempts", 2)),
                "reflection_min_quality": int(self._config.get("reflection_min_quality", 60)),
            },
        )

        compiled = graph.compile()

        try:
            result = await compiled.ainvoke({
                "user_input": user_input,
                "session_id": session_id,
                "mode": mode,
                "intent": {
                    "intent": intent_ctx.intent,
                    "confidence": intent_ctx.confidence,
                    "slots": intent_ctx.slots,
                    "allowed_tools": intent_ctx.allowed_tools,
                },
            })
        except Exception as e:
            logger.exception("LangGraph 编排器执行失败")
            return AgentResponse(
                answer="",
                mode_used=mode,
                success=False,
                trace_id=trace_id,
                intent=intent_ctx,
                steps=[],
                error=str(e),
                degraded=False,
            )

        steps = result.get("steps", [])
        final_answer = result.get("final_answer", "")
        success = result.get("success", False)

        # 构建 Reflection 信息（与 run() 一致）
        reflection_out = None
        if do_reflection and final_answer:
            try:
                reflection_out = await self._run_reflection(
                    user_input, final_answer, trace_id, steps,
                )
            except Exception:
                pass

        return AgentResponse(
            answer=final_answer,
            mode_used=mode,
            success=success,
            trace_id=trace_id,
            intent=intent_ctx,
            steps=steps,
            reflection=reflection_out,
            error=result.get("error"),
            degraded=result.get("degraded", False),
        )

    async def run_stream(
        self,
        user_input: str,
        session_id: str,
        mode: str = "react",
        intent: Optional[IntentContext] = None,
        enable_reflection: Optional[bool] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        流式执行 Agent 编排：每完成一个阶段就 yield 事件（用于 SSE）。

        根据 agent_backend 配置选择后端：
        - langgraph: 委托 OrchestratorGraph.run_stream()
        - native: 使用 native Agent 流式方法

        事件类型：
        - {"type": "intent", "intent": "...", "confidence": 0.8}
        - {"type": "think", "step": 0, "thought": "...", "action": "calculator", "action_input": {...}}
        - {"type": "observe", "step": 0, "observation": "126.0"}
        - {"type": "plan_start"} / {"type": "plan", "subtasks": [...]} / {"type": "task_start", ...} / {"type": "task_complete", ...}
        - {"type": "final", "answer": "...", "mode_used": "...", "steps": [...]}
        - {"type": "reflection", "quality_score": 95, "summary": "..."}
        - {"type": "error", "error": "..."}
        """
        intent_ctx = intent or IntentContext()
        if intent_ctx.preferred_mode and mode == "react":
            mode = intent_ctx.preferred_mode  # 仅默认 react 时意图推荐才生效
        do_reflection = self._enable_reflection if enable_reflection is None else enable_reflection

        # 检查是否使用 LangGraph 后端流式
        from app.config import get_settings
        backend = get_settings().agent_backend
        if backend == "langgraph":
            from app.core.agent.graphs.orchestrator_graph import OrchestratorGraph

            graph = OrchestratorGraph(
                llm=_LLMAdapter(self._model_router.get_llm("react")),
                tools=self._tools,
                memory=self._memory,
                config={
                    "enable_reflection": do_reflection,
                    "fallback_react_on_plan_failure": self._fallback_on_plan_failure,
                    "react_max_steps": int(self._config.get("react_max_steps", 10)),
                    "max_replan_attempts": int(self._config.get("max_replan_attempts", 2)),
                    "reflection_min_quality": int(self._config.get("reflection_min_quality", 60)),
                },
            )

            final_answer = ""
            async for event in graph.run_stream(
                user_input=user_input,
                session_id=session_id,
                mode=mode,
                intent={
                    "intent": intent_ctx.intent,
                    "confidence": intent_ctx.confidence,
                    "slots": intent_ctx.slots,
                    "allowed_tools": intent_ctx.allowed_tools,
                },
            ):
                yield event
                if event["type"] == "final":
                    final_answer = event.get("answer", "")

            # Reflection（可选）
            if do_reflection and final_answer:
                yield {"type": "reflection_start"}
                try:
                    report = await self._run_reflection(
                        user_input, final_answer,
                        self._tracer.new_trace_id(), [],
                    )
                    yield {
                        "type": "reflection",
                        "quality_score": report.quality_score,
                        "is_complete": report.is_complete,
                        "likely_hallucination": report.likely_hallucination,
                        "summary": report.summary,
                    }
                except Exception:
                    yield {"type": "reflection", "quality_score": 0, "summary": "反思阶段失败"}

            yield {"type": "done"}
            return

        # ---- Native 后端 ----
        yield {
            "type": "intent",
            "intent": intent_ctx.intent,
            "confidence": intent_ctx.confidence,
        }

        # Plan-Execute 流式
        if mode == "plan_execute":
            planner_llm = _LLMAdapter(self._model_router.get_llm("planner"))
            planner = PlannerAgent(
                llm=planner_llm,
                tools=self._tools,
                memory=self._memory,
                max_replan_attempts=int(self._config.get("max_replan_attempts", 2)),
            )

            final_answer = ""
            final_success = False
            aggregate_steps: List[Dict[str, Any]] = []

            async for event in planner.run_stream(
                query=user_input,
                session_id=session_id,
                tool_names=self._tool_names(intent_ctx),
            ):
                # 为 plan/task 事件附加 mode_used 信息
                if event["type"] == "final":
                    final_answer = event.get("answer", "")
                    final_success = event.get("success", False)
                    aggregate_steps = event.get("steps", [])
                    yield {
                        "type": "final",
                        "answer": final_answer,
                        "mode_used": "plan_execute",
                        "success": final_success,
                        "steps": aggregate_steps,
                    }
                elif event["type"] == "error":
                    final_success = False
                    yield event
                else:
                    yield event

            steps = aggregate_steps

        else:
            # ReAct 流式
            llm = _LLMAdapter(self._model_router.get_llm("react"))
            max_steps = int(self._config.get("react_max_steps", 10))

            agent = ReActAgent(
                llm=llm,
                tools=self._tools,
                memory=self._memory,
                max_steps=max_steps,
                session_id=session_id,
            )

            ctx: Dict[str, Any] = {
                "session_id": session_id,
                "tool_names": self._tool_names(intent_ctx),
                "extra_system": f"当前识别意图：{intent_ctx.intent}，槽位：{intent_ctx.slots}",
            }

            steps: List[Dict[str, Any]] = []
            final_answer = ""
            final_success = False

            async for event in agent.run_stream(user_input, ctx):
                yield event
                if event["type"] == "final":
                    final_answer = event["answer"]
                    final_success = True
                    steps = event.get("steps", [])
                elif event["type"] == "error":
                    final_success = False

        # Reflection（可选）
        if do_reflection and final_answer:
            yield {"type": "reflection_start"}
            try:
                report = await self._run_reflection(
                    user_input, final_answer,
                    self._tracer.new_trace_id(), steps,
                )
                yield {
                    "type": "reflection",
                    "quality_score": report.quality_score,
                    "is_complete": report.is_complete,
                    "likely_hallucination": report.likely_hallucination,
                    "summary": report.summary,
                }
            except Exception:
                yield {"type": "reflection", "quality_score": 0, "summary": "反思阶段失败"}

        yield {"type": "done"}


# ---------------------------------------------------------------------------
# 简易内存型实现，便于本地测试（可选）
# ---------------------------------------------------------------------------
class InMemoryTracer:
    """内存追踪器实现，用于单测或无基础设施环境。"""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []

    def new_trace_id(self) -> str:
        return str(uuid.uuid4())

    def start_span(self, name: str, trace_id: str, attributes: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {"name": name, "trace_id": trace_id, "attributes": attributes or {}}

    def end_span(self, span: Any, error: Optional[BaseException] = None) -> None:
        self.events.append({"type": "end_span", "span": span, "error": str(error) if error else None})

    def log_event(self, trace_id: str, name: str, payload: Dict[str, Any]) -> None:
        self.events.append({"trace_id": trace_id, "name": name, "payload": payload})
