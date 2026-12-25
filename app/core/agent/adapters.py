# -*- coding: utf-8 -*-
"""
Agent 协议适配器：将基础设施层实现适配为 Agent 编排器所需的 Protocol 接口。

每个适配器解决一层阻抗 mismatch：
- ModelRouterAdapter: 将 chat() 风格的模型路由适配为 get_llm(purpose) → acomplete()
- MemoryManagerAdapter: 将 get_context()/save() 适配为 get_relevant()/append_turn()
- ToolRegistryAdapter: 将 get_tool()/get_all_tools() 适配为 list_tool_names()/invoke()
- TracerAdapter: 将 start_trace()/end_span() 适配为 new_trace_id()/start_span()/log_event()
- ConfigAdapter: 将 pydantic-settings 配置适配为 get(key, default) 风格
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Sequence

from loguru import logger

from app.models.enums import MessageRole
from app.models.schemas import Message


class ConfigAdapter:
    """将 pydantic-settings / dict 适配为 OrchestratorConfig Protocol。"""

    def __init__(self, source: Any = None) -> None:
        """
        :param source: 可为 dict、pydantic BaseSettings 或任意有 __dict__ 的对象
        """
        self._source = source or {}

    def get(self, key: str, default: Any = None) -> Any:
        if isinstance(self._source, dict):
            return self._source.get(key, default)
        # pydantic BaseSettings / 普通对象
        return getattr(self._source, key, default)


class ModelRouterAdapter:
    """
    将 infrastructure.llm.ModelRouter 适配为编排器 ModelRouter Protocol。

    编排器调用 get_llm(purpose) 获取一个 LLM 实例，然后调用 acomplete(messages)。
    适配器内部为每个 purpose 创建一个轻量包装，委托给基础设施层 chat()。

    可选注入 RedisCache 启用 LLM 语义缓存。
    """

    def __init__(
        self,
        model_router: Any,
        cache: Any = None,
        cache_threshold: float = 0.92,
        cache_ttl: int = 1800,
    ) -> None:
        """
        :param model_router: infrastructure.llm.ModelRouter 实例
        :param cache: 可选 RedisCache 实例，用于 LLM 语义缓存
        :param cache_threshold: 语义缓存相似度阈值
        :param cache_ttl: 缓存 TTL（秒）
        """
        self._router = model_router
        self._redis_cache = cache
        self._cache_threshold = cache_threshold
        self._cache_ttl = cache_ttl
        self._wrappers: Dict[str, Any] = {}

    def get_llm(self, purpose: str) -> Any:
        """返回实现 acomplete(messages, **kwargs) -> str 的可调用对象。"""
        if purpose not in self._wrappers:
            llm = _LLMWrapper(self._router, purpose)
            # 注入语义缓存（如果配置了 RedisCache）
            if self._redis_cache is not None:
                from app.core.agent.cached_llm import CachedLLMWrapper
                llm = CachedLLMWrapper(
                    llm,
                    self._redis_cache,
                    threshold=self._cache_threshold,
                    ttl=self._cache_ttl,
                )
                logger.info("LLM 语义缓存已启用 purpose={} threshold={}", purpose, self._cache_threshold)
            self._wrappers[purpose] = llm
        return self._wrappers[purpose]


class _LLMWrapper:
    """LLM 包装器：将 ModelRouter.chat() 的输出转为 acomplete() -> str。"""

    def __init__(self, router: Any, purpose: str = "default") -> None:
        self._router = router
        self._purpose = purpose

    async def acomplete(
        self,
        messages: Sequence[Dict[str, str]],
        **kwargs: Any,
    ) -> str:
        """调用 chat() 并返回纯文本（供 ReAct/Planner 使用）。"""
        return await self._call(messages, **kwargs)

    async def ainvoke(self, messages: Any, **kwargs: Any) -> str:
        """调用 chat() 并返回纯文本（供 RAGGenerator 使用，兼容 LangChain 接口）。"""
        # RAGGenerator 可能传 list[dict] 或 list[Message]
        if messages and hasattr(messages[0], "model_dump"):
            messages = [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]
        return await self._call(messages, **kwargs)

    async def _call(self, messages: Sequence[Dict[str, str]], **kwargs: Any) -> str:
        try:
            msg_list = list(messages)
            resp = await self._router.chat(msg_list, **kwargs)
            return resp.content
        except Exception:
            logger.exception("LLM 调用失败 purpose={}", self._purpose)
            raise


class MemoryManagerAdapter:
    """
    将 core.memory.MemoryManager 适配为 Agent MemoryManager Protocol。

    Agent 协议期望：
    - get_relevant(session_id, query, limit) -> List[str]
    - append_turn(session_id, role, content, metadata)

    现有实现：
    - get_context(session_id, query) -> MemoryContext
    - save(session_id, Message)

    适配策略：
    - get_relevant: 调用 get_context，从长期记忆中提取文本 + 短期消息摘要
    - append_turn: 构造 Message 后调用 save
    """

    def __init__(self, memory_manager: Any) -> None:
        """
        :param memory_manager: core.memory.MemoryManager 实例
        """
        self._manager = memory_manager

    async def get_relevant(
        self,
        session_id: str,
        query: str,
        limit: int = 8,
    ) -> List[str]:
        """获取与查询相关的记忆文本列表。"""
        try:
            ctx = await self._manager.get_context(session_id, query)
            items: List[str] = []

            # 短期记忆：最近消息的文本摘要
            for msg in ctx.short_term_messages[-limit:]:
                role = getattr(msg.role, "value", str(msg.role))
                items.append(f"[{role}]: {msg.content[:500]}")

            # 长期记忆：向量召回的条目
            for item in ctx.long_term_items[:limit]:
                items.append(f"[长期记忆] {item.content[:500]}")

            return items
        except Exception:
            logger.exception("MemoryManagerAdapter.get_relevant 失败")
            return []

    async def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """将一轮对话追加到记忆系统。"""
        try:
            role_map = {
                "user": MessageRole.USER,
                "assistant": MessageRole.ASSISTANT,
                "system": MessageRole.SYSTEM,
                "tool": MessageRole.TOOL,
            }
            msg = Message(
                role=role_map.get(role, MessageRole.SYSTEM),
                content=content,
                metadata=metadata or {},
            )
            await self._manager.save(session_id, msg)
        except Exception:
            logger.exception("MemoryManagerAdapter.append_turn 失败")


class ToolRegistryAdapter:
    """
    将 core.tools.ToolRegistry 适配为 Agent ToolRegistry Protocol。

    Agent 协议期望：
    - list_tool_names() -> List[str]
    - invoke(name, arguments) -> str
    """

    def __init__(self, tool_registry: Any) -> None:
        """
        :param tool_registry: core.tools.ToolRegistry 实例
        """
        self._registry = tool_registry

    def list_tool_names(self) -> List[str]:
        """返回所有已注册工具的 name 列表。"""
        try:
            tools = self._registry.get_all_tools()
            return [t.name for t in tools]
        except Exception:
            logger.exception("ToolRegistryAdapter.list_tool_names 失败")
            return []

    async def invoke(self, name: str, arguments: Dict[str, Any]) -> str:
        """按名称调用工具并返回字符串化结果。"""
        try:
            tool = self._registry.get_tool(name)
            result = await tool.execute(**arguments)
            return str(result)
        except KeyError:
            msg = f"工具 [{name}] 未注册"
            logger.warning(msg)
            return f"错误: {msg}"
        except Exception as e:
            logger.exception("工具调用失败 name={}", name)
            return f"工具执行异常: {e}"


class TracerAdapter:
    """
    将 infrastructure.trace.Tracer 适配为 Agent Tracer Protocol。

    Agent 协议期望：
    - new_trace_id() -> str
    - start_span(name, trace_id, attributes) -> span
    - end_span(span, error)
    - log_event(trace_id, name, payload)

    现有实现：
    - start_trace(trace_id, operation) -> TraceSpan
    - end_span(span, result, error)
    - get_trace(trace_id) -> TraceRecord
    - 缺少 log_event 方法
    """

    def __init__(self, tracer: Any = None) -> None:
        """
        :param tracer: infrastructure.trace.Tracer 实例；为 None 时使用 InMemoryTracer
        """
        self._tracer = tracer
        # 存储 span 与 trace_id 的关系（用于 end_span 查找）
        self._trace_cache: Dict[str, str] = {}

    def new_trace_id(self) -> str:
        """生成新的 trace_id。"""
        return str(uuid.uuid4())

    def start_span(
        self,
        name: str,
        trace_id: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """开始一个新的 Span。"""
        if self._tracer is None:
            span_id = str(uuid.uuid4())
            span = {
                "span_id": span_id,
                "trace_id": trace_id,
                "name": name,
                "attributes": attributes or {},
            }
            self._trace_cache[span_id] = trace_id
            return span

        try:
            span = self._tracer.start_trace(trace_id, name)
            self._trace_cache[span.span_id] = trace_id
            return span
        except Exception:
            logger.exception("TracerAdapter.start_span 失败")
            return None

    def end_span(
        self,
        span: Any,
        error: Optional[BaseException] = None,
    ) -> None:
        """结束 Span。"""
        if self._tracer is None or span is None:
            return

        try:
            err_str = str(error) if error else None
            self._tracer.end_span(span, error=err_str)
        except Exception:
            logger.exception("TracerAdapter.end_span 失败")

    def log_event(
        self,
        trace_id: str,
        name: str,
        payload: Dict[str, Any],
    ) -> None:
        """记录事件到追踪器。

        现有 Tracer 无独立 log_event，采用创建瞬时子 Span 的方式模拟。
        """
        if self._tracer is None:
            return

        try:
            # 使用 start_child_span + 立即 end_span 模拟事件日志
            child = self._tracer.start_child_span(trace_id, name)
            if child:
                self._tracer.end_span(child, result=payload)
        except Exception:
            # 降级：如果 tracer 不支持 child span，静默跳过
            pass
