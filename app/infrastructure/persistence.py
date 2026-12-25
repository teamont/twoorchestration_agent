# -*- coding: utf-8 -*-
"""对话持久化：使用 SQLAlchemy 异步会话写入 PostgreSQL / SQLite。"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from loguru import logger


async def ensure_tables(session: AsyncSession) -> None:
    """确保 conversations / messages 表存在（SQLite 兼容）。"""
    await session.execute(text("""
        CREATE TABLE IF NOT EXISTS conversations (
            id TEXT PRIMARY KEY,
            title TEXT,
            user_id TEXT,
            meta TEXT,
            created_at TEXT,
            updated_at TEXT
        )
    """))
    await session.execute(text("""
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
            role TEXT,
            content TEXT,
            token_count INTEGER,
            meta TEXT,
            created_at TEXT
        )
    """))
    await session.commit()


async def save_conversation_turn(
    session: AsyncSession,
    *,
    session_id: str,
    user_message: str,
    assistant_answer: str,
    title: str | None = None,
    user_id: str | None = None,
    meta: dict[str, Any] | None = None,
) -> str:
    """
    保存一轮完整对话（用户消息 + 助手回答）。

    - 首次调用时创建 conversation 记录
    - 后续调用追加 message 到同一 conversation
    - 返回 conversation_id（即 session_id）
    """
    import json

    now = datetime.now(timezone.utc).isoformat()

    # 检查 conversation 是否已存在
    result = await session.execute(
        text("SELECT id FROM conversations WHERE id = :id"),
        {"id": session_id},
    )
    exists = result.fetchone() is not None

    if not exists:
        await session.execute(
            text("""
                INSERT INTO conversations (id, title, user_id, meta, created_at, updated_at)
                VALUES (:id, :title, :user_id, :meta, :created_at, :updated_at)
            """),
            {
                "id": session_id,
                "title": title or user_message[:100],
                "user_id": user_id,
                "meta": json.dumps(meta or {}, ensure_ascii=False),
                "created_at": now,
                "updated_at": now,
            },
        )
    else:
        await session.execute(
            text("UPDATE conversations SET updated_at = :updated_at WHERE id = :id"),
            {"id": session_id, "updated_at": now},
        )

    # 写入用户消息
    await session.execute(
        text("""
            INSERT INTO messages (id, conversation_id, role, content, token_count, meta, created_at)
            VALUES (:id, :conversation_id, :role, :content, :token_count, :meta, :created_at)
        """),
        {
            "id": str(uuid.uuid4()),
            "conversation_id": session_id,
            "role": "user",
            "content": user_message,
            "token_count": None,
            "meta": None,
            "created_at": now,
        },
    )

    # 写入助手回答
    await session.execute(
        text("""
            INSERT INTO messages (id, conversation_id, role, content, token_count, meta, created_at)
            VALUES (:id, :conversation_id, :role, :content, :token_count, :meta, :created_at)
        """),
        {
            "id": str(uuid.uuid4()),
            "conversation_id": session_id,
            "role": "assistant",
            "content": assistant_answer,
            "token_count": None,
            "meta": None,
            "created_at": now,
        },
    )

    await session.commit()
    logger.info("Persisted turn for session={}", session_id)
    return session_id
