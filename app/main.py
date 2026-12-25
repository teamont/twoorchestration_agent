# -*- coding: utf-8 -*-
"""FastAPI 应用入口：生命周期内初始化数据库、创建表。"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from app.api.routes import chat, document, health, rag
from app.config import get_settings
from app.infrastructure.database.models import Base
from app.infrastructure.database.session import configure_session, init_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("启动 {} ({})", settings.app_name, settings.app_env)

    # SQLite 需要确保目录存在
    if settings.database_url.startswith("sqlite"):
        db_path = settings.database_url.replace("sqlite+aiosqlite:///", "")
        if db_path.startswith("./"):
            db_path = os.path.join(os.getcwd(), db_path[2:])
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        logger.info("SQLite 数据库路径: {}", db_path)

    engine = init_engine(settings.database_url)
    configure_session(engine)
    app.state.engine = engine

    # 自动创建所有 ORM 表（已存在的跳过，PostgreSQL 用）
    from app.infrastructure.database.session import async_session_factory
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # 确保持久化表存在（SQLite / PG 兼容的 raw SQL）
    async with async_session_factory() as session:
        from app.infrastructure.persistence import ensure_tables
        await ensure_tables(session)
        from app.infrastructure.trace.db_tracer import ensure_trace_table
        await ensure_trace_table(session)

    logger.info("数据库表已就绪")

    # 预加载嵌入模型（后台线程，避免首次请求时阻塞事件循环）
    try:
        import asyncio
        from app.infrastructure.vectordb.embedding import EmbeddingService
        embed = EmbeddingService()
        await asyncio.to_thread(embed._load_model)
        logger.info("嵌入模型已预加载 dim={}", embed.dim)
    except Exception:
        logger.warning("嵌入模型预加载失败，将在首次使用时加载")

    yield

    # 关闭前 flush 积压的 trace span
    if hasattr(app.state, "tracer") and hasattr(app.state.tracer, "flush"):
        try:
            await app.state.tracer.flush()
        except Exception:
            pass

    await engine.dispose()
    logger.info("关闭 {}", settings.app_name)


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        debug=settings.debug,
        lifespan=lifespan,
    )
    application.include_router(health.router, prefix=settings.api_prefix)
    application.include_router(chat.router, prefix=settings.api_prefix)
    application.include_router(document.router, prefix=settings.api_prefix)
    application.include_router(rag.router, prefix=settings.api_prefix)
    return application


app = create_app()
