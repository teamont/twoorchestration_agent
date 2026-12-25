# -*- coding: utf-8 -*-
"""
对话 API：Agent 编排对话（非流式 + 流式）。

路由：
- POST /chat       → Agent 编排非流式对话
- POST /chat/stream → Agent 编排流式对话 (SSE)
- POST /chat/simple → 简单 LLM 对话（绕过 Agent，兼容旧版）
"""

from __future__ import annotations

import json
import uuid
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from loguru import logger

from app.core.agent.wiring import build_orchestrator
from app.core.agent.orchestrator import AgentOrchestrator, AgentResponse, IntentContext
from app.core.intent.recognizer import IntentRecognizer, intent_to_context
from app.infrastructure.database.session import async_session_factory
from app.infrastructure.llm.model_router import ModelConfig, ModelRouter
from app.infrastructure.trace.db_tracer import DBTracer
from app.models.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AgentStep,
    ChatRequest,
    ChatResponse,
    ReflectionInfo,
)

router = APIRouter(tags=["chat"])

# 全局单例：应用启动时惰性初始化
_orchestrator: "AgentOrchestrator | None" = None
_tracer = DBTracer()
_intent_recognizer = IntentRecognizer()


def _get_orchestrator() -> "AgentOrchestrator":
    """惰性获取全局 Orchestrator 单例。RAG 服务在 build_orchestrator 内部自动初始化。"""
    global _orchestrator
    if _orchestrator is None:
        from app.config import get_settings
        settings = get_settings()
        _orchestrator = build_orchestrator(
            memory_backend=settings.memory_backend,  # type: ignore[arg-type]
            tracer=_tracer,
        )
    return _orchestrator


def _recognize_intent(user_text: str) -> IntentContext:
    """
    识别用户意图并转换为编排器上下文。

    流程：
    1. IntentRecognizer.recognize_sync() → IntentResult（关键词规则，无需 I/O）
    2. intent_to_context() → IntentContext（含工具白名单 + 推荐模式 + 置信度）
    """
    intent_result = _intent_recognizer.recognize_sync(user_text)

    # 获取当前注册的所有工具名，用于低置信度时兜底（不限制工具）
    orch = _get_orchestrator()
    all_tools = orch._tools.list_tool_names() if orch._tools else []
    return intent_to_context(intent_result, all_tool_names=all_tools)


@router.post("/chat", response_model=AgentChatResponse)
async def chat(request: AgentChatRequest) -> AgentChatResponse:
    """
    Agent 编排对话：意图识别 → 工具调用 → 记忆检索 → 反思审查 → 返回答案。

    完整链路：
    1. 提取用户消息 → 2. 意图识别（keyword/LLM） → 3. 映射工具白名单+模式
    → 4. AgentOrchestrator 执行 ReAct/Plan-Execute → 5. Reflection 审查 → 返回

    支持两种编排模式（通过 request.mode 指定）：
    - react: ReAct 循环（Thought → Action → Observation）
    - plan_execute: 先生成计划，再逐步执行（失败时自动降级为 ReAct）

    若 request.mode 未指定，意图识别结果中的 preferred_mode 会覆盖默认值。
    """
    orchestrator = _get_orchestrator()

    # 提取用户最后一条消息
    user_text = request.messages[-1].content if request.messages else ""
    session_id = request.session_id or str(uuid.uuid4())

    # 意图识别 → IntentContext（工具白名单 + 推荐模式）
    intent_ctx = _recognize_intent(user_text)

    # 模式优先级：用户指定 > 意图推荐 > 默认 react
    effective_mode = request.mode
    if effective_mode == "react" and intent_ctx.preferred_mode:
        # 用户未显式指定非默认模式时，意图推荐优先
        effective_mode = intent_ctx.preferred_mode

    # 低置信度时：不做工具限制，但记录日志 + 可返回澄清提示
    clarify_msg = ""
    if intent_ctx.confidence < _intent_recognizer.confidence_threshold:
        logger.warning(
            "意图置信度较低 conf={:.2f}，不做工具限制，由 Agent 自行判断",
            intent_ctx.confidence,
        )
        intent_ctx.allowed_tools = None  # 放开工具限制
        # 生成澄清提示（附加到回答前，帮助用户理解）
        clarify_msg = (
            "我不太确定您的具体需求。"
            f"您是想了解「{intent_ctx.intent}」相关吗？"
            "请补充场景或期望的输出格式。\n\n"
        )

    # 保存用户消息到记忆（多轮对话的关键）
    await orchestrator.save_user_message(session_id, user_text)

    # 同步 request.messages 中其余的 assistant 历史到记忆
    # 确保即使用户没传 session_id，完整历史也能被 Agent 检索到
    for msg in request.messages[:-1]:  # 最后一条 user 消息已存
        if msg.role == "user":
            await orchestrator.save_user_message(session_id, msg.content)
        elif msg.role == "assistant":
            try:
                await orchestrator._memory.append_turn(session_id, "assistant", msg.content)
            except Exception:
                pass

    try:
        # 根据配置选择 Agent 后端
        from app.config import get_settings
        backend = get_settings().agent_backend
        if backend == "langgraph":
            result: AgentResponse = await orchestrator.run_with_graph(
                user_input=user_text,
                session_id=session_id,
                mode=effective_mode,
                intent=intent_ctx,
                enable_reflection=request.enable_reflection,
            )
        else:
            result: AgentResponse = await orchestrator.run(
                user_input=user_text,
                session_id=session_id,
                mode=effective_mode,
                intent=intent_ctx,
                enable_reflection=request.enable_reflection,
            )
    except Exception as exc:
        logger.exception("Agent 编排执行失败")
        raise HTTPException(status_code=500, detail=f"Agent 执行失败: {exc!s}") from exc

    # 转换 Agent 内部步骤为 API 模型
    steps_out = _convert_steps(result.steps)

    reflection_out = None
    if result.reflection:
        reflection_out = ReflectionInfo(
            quality_score=result.reflection.quality_score,
            is_complete=result.reflection.is_complete,
            likely_hallucination=result.reflection.likely_hallucination,
            summary=result.reflection.summary,
        )

    # 低置信度时在答案前附加澄清提示
    final_answer = (clarify_msg + result.answer) if clarify_msg else result.answer

    # 持久化本轮对话到数据库（fire-and-forget，失败不影响响应）
    try:
        if async_session_factory is not None:
            async with async_session_factory() as db_session:
                from app.infrastructure.persistence import save_conversation_turn
                await save_conversation_turn(
                    db_session,
                    session_id=session_id,
                    user_message=user_text,
                    assistant_answer=final_answer,
                )
    except Exception:
        logger.exception("持久化本轮对话失败（不影响响应）")

    # 写入 trace span 到 DB
    try:
        await _tracer.flush()
    except Exception:
        pass

    return AgentChatResponse(
        id=str(uuid.uuid4()),
        answer=final_answer,
        mode_used=result.mode_used,
        success=result.success,
        trace_id=result.trace_id,
        session_id=session_id,
        steps=steps_out,
        reflection=reflection_out,
        degraded=result.degraded,
        error=result.error,
    )


@router.post("/chat/simple", response_model=ChatResponse)
async def chat_simple(request: ChatRequest) -> ChatResponse:
    """
    简单 LLM 对话（绕过 Agent 编排器，直接调模型）。

    保留此接口用于：
    - 不需要工具调用/记忆的简单问答
    - 调试与对比测试
    - 兼容旧版 API
    """
    from app.config import get_settings

    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="未配置 OPENAI_API_KEY，无法调用模型")

    cfg = ModelConfig(
        model_id=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_api_base or None,
        priority=0,
        weight=1.0,
    )
    router_llm = ModelRouter([cfg])

    messages = [m.model_dump() for m in request.messages]

    try:
        resp = await router_llm.chat(
            messages,
            model_preference=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        return ChatResponse(
            id=str(uuid.uuid4()),
            model=resp.model_id,
            content=resp.content,
            usage=resp.usage,
        )
    except Exception as exc:
        logger.exception("chat_simple 失败: {}", exc)
        raise HTTPException(status_code=500, detail=f"对话失败: {exc!s}") from exc


@router.post("/chat/stream")
async def chat_stream(request: AgentChatRequest) -> StreamingResponse:
    """
    Agent 编排流式对话 (Server-Sent Events)。

    每步输出 JSON 行：{"type": "step|final|error", "data": {...}}
    """
    trace_id = str(uuid.uuid4())

    async def _agent_stream() -> AsyncIterator[bytes]:
        orchestrator = _get_orchestrator()
        user_text = request.messages[-1].content if request.messages else ""
        session_id = request.session_id or str(uuid.uuid4())

        # 意图识别
        intent_ctx = _recognize_intent(user_text)
        effective_mode = request.mode
        if effective_mode == "react" and intent_ctx.preferred_mode:
            effective_mode = intent_ctx.preferred_mode
        if intent_ctx.confidence < _intent_recognizer.confidence_threshold:
            intent_ctx.allowed_tools = None

        # 保存用户消息到记忆（多轮对话的关键）
        await orchestrator.save_user_message(session_id, user_text)

        # 同步 request.messages 中其余的 assistant 历史到记忆
        for msg in request.messages[:-1]:
            if msg.role == "user":
                await orchestrator.save_user_message(session_id, msg.content)
            elif msg.role == "assistant":
                try:
                    await orchestrator._memory.append_turn(session_id, "assistant", msg.content)
                except Exception:
                    pass

        try:
            # 真正的流式：边执行边 yield，每个事件立即 flush
            async for event in orchestrator.run_stream(
                user_input=user_text,
                session_id=session_id,
                mode=effective_mode,
                intent=intent_ctx,
                enable_reflection=request.enable_reflection,
            ):
                line = json.dumps(event, ensure_ascii=False)
                yield f"data: {line}\n\n".encode()

        except Exception as exc:
            logger.exception("Agent 流式执行失败")
            yield (
                b"data: "
                + json.dumps({"type": "error", "error": str(exc)}, ensure_ascii=False).encode()
                + b"\n\n"
            )

    return StreamingResponse(
        _agent_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Trace-Id": trace_id,
        },
    )


def _convert_steps(raw_steps: list[dict]) -> list[AgentStep]:
    """将 Agent 内部步骤字典列表转为 API 模型列表。"""
    out: list[AgentStep] = []
    for s in raw_steps:
        parsed = s.get("parsed", {}) if isinstance(s.get("parsed"), dict) else {}
        out.append(
            AgentStep(
                step=s.get("step"),
                phase=s.get("phase"),
                thought=parsed.get("thought"),
                action=s.get("action"),
                action_input=s.get("action_input"),
                observation=s.get("observation", "")[:1000] if s.get("observation") else None,
            )
        )
    return out
