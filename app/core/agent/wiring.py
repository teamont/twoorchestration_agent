# -*- coding: utf-8 -*-
"""Agent 依赖注入 Wiring：按后端自动组装记忆、模型、工具等依赖。"""

from __future__ import annotations

from typing import Any, Literal

from loguru import logger

from app.config import get_settings
from app.core.agent.adapters import (
    ConfigAdapter,
    MemoryManagerAdapter,
    ModelRouterAdapter,
    ToolRegistryAdapter,
    TracerAdapter,
)
from app.core.agent.orchestrator import AgentOrchestrator
from app.core.memory.manager import MemoryManager as CoreMemoryManager
from app.core.tools.registry import ToolRegistry as CoreToolRegistry
from app.infrastructure.llm.model_router import ModelConfig, ModelRouter
from app.infrastructure.trace.tracer import Tracer


def build_model_router() -> ModelRouter:
    """根据应用配置构造 LLM 多模型路由器。"""
    settings = get_settings()
    configs_raw = settings.get_llm_model_configs()

    if not configs_raw:
        raise RuntimeError("未配置任何 LLM 模型。请在 .env 中设置 LLM_MODELS 或 OPENAI_API_KEY。")

    configs: list[ModelConfig] = []
    for raw in configs_raw:
        cfg = ModelConfig(
            model_id=raw["model_id"],
            api_key=raw["api_key"],
            base_url=raw.get("base_url") or None,
            priority=int(raw.get("priority", 0)),
            weight=float(raw.get("weight", 1.0)),
        )
        configs.append(cfg)

    return ModelRouter(configs)


def build_memory_manager(
    backend: Literal["in_memory", "redis"] = "in_memory",
) -> CoreMemoryManager:
    """
    按后端类型构建记忆管理器。

    - "in_memory": 进程内 dict 存储，无需外部依赖，重启丢失（默认）
    - "redis": 基于 Redis 的短期记忆 + LLM 摘要压缩（需启动 Redis）
    """
    settings = get_settings()

    if backend == "redis":
        try:
            import redis.asyncio as aioredis
        except ImportError:
            raise RuntimeError("使用 Redis 记忆需要安装: pip install redis>=5")

        from app.core.memory.short_term import ShortTermMemory
        from app.core.memory.manager import MemoryManager
        from app.core.memory.in_memory import InMemoryLongTermMemory

        redis_client = aioredis.from_url(settings.redis_url, decode_responses=True)

        # 复用模型路由的 LLM 做摘要压缩
        model_router = build_model_router()
        summary_llm = ModelRouterAdapter(model_router).get_llm("memory_summary")

        short_term = ShortTermMemory(
            redis_client=redis_client,
            llm=summary_llm,
            window_size=20,
            max_tokens=4000,
        )
        long_term = InMemoryLongTermMemory()

        logger.info("Memory backend: Redis (short-term) + InMemory (long-term)")
        return MemoryManager(short_term=short_term, long_term=long_term)

    # 默认：进程内
    from app.core.memory.in_memory import InMemoryMemoryManager
    logger.info("Memory backend: InMemory (process-local)")
    return InMemoryMemoryManager()


def build_orchestrator(
    model_router: ModelRouter | None = None,
    memory_backend: Literal["in_memory", "redis"] = "in_memory",
    memory_manager: CoreMemoryManager | None = None,
    tool_registry: CoreToolRegistry | None = None,
    tracer: Tracer | None = None,
    config: dict | None = None,
) -> AgentOrchestrator:
    """
    组装 AgentOrchestrator 及其所有依赖。

    :param model_router: 模型路由器（None=自动构建）
    :param memory_backend: 记忆后端 "in_memory" | "redis"
    :param memory_manager: 手动传入记忆管理器（覆盖 memory_backend）
    :param tool_registry: 工具注册中心
    :param tracer: 链路追踪器
    :param config: 编排器配置字典
    """
    orchestrator_config = ConfigAdapter(config or {
        "enable_reflection": True,
        "fallback_react_on_plan_failure": True,
        "react_max_steps": 10,
        "max_replan_attempts": 2,
        "reflection_min_quality": 60,
    })

    # 模型路由（含可选语义缓存）
    if model_router is None:
        model_router = build_model_router()

    # 尝试构建 LLM 语义缓存（仅 Redis 可用时启用）
    redis_cache = None
    settings = get_settings()
    if settings.llm_cache_enabled:
        try:
            import redis.asyncio as aioredis
            from app.infrastructure.cache.redis_cache import RedisCache
            from app.infrastructure.vectordb.embedding import EmbeddingService

            # 确保 Redis 连接可用
            redis_test = aioredis.from_url(settings.redis_url, decode_responses=True)

            embed = EmbeddingService()
            # RedisCache 需要原生 SentenceTransformer（有 encode() 方法）
            # EmbeddingService 是对它的 async 封装，接口不同
            raw_model = embed._load_model()
            redis_cache = RedisCache(
                url=settings.redis_url,
                semantic_embedder=raw_model,
                max_semantic_scan=settings.llm_cache_max_scan,
            )
            logger.info(
                "LLM 语义缓存已创建 threshold={} ttl={}s max_scan={}",
                settings.llm_cache_threshold,
                settings.llm_cache_ttl,
                settings.llm_cache_max_scan,
            )
        except Exception as e:
            logger.warning("LLM 语义缓存初始化失败，将跳过缓存: {}", e)

    router_adapter = ModelRouterAdapter(
        model_router,
        cache=redis_cache,
        cache_threshold=settings.llm_cache_threshold,
        cache_ttl=settings.llm_cache_ttl,
    )

    # 记忆管理
    if memory_manager is None:
        memory_manager = build_memory_manager(backend=memory_backend)
    memory_adapter = MemoryManagerAdapter(memory_manager)

    # 工具注册（含 RAG 检索工具）
    if tool_registry is None:
        tool_registry = CoreToolRegistry()
        # 尝试获取 RAG 服务（如果已初始化）
        rag_svc = None
        try:
            from app.api.routes.rag import get_rag_service
            rag_svc = get_rag_service()
        except Exception:
            pass
        tool_registry.register_builtin_tools(rag_service=rag_svc)
    tool_adapter = ToolRegistryAdapter(tool_registry)

    # 追踪
    trace_adapter = TracerAdapter(tracer)

    return AgentOrchestrator(
        config=orchestrator_config,
        model_router=router_adapter,
        memory_manager=memory_adapter,
        tool_registry=tool_adapter,
        tracer=trace_adapter,
    )
