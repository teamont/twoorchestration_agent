# -*- coding: utf-8 -*-
"""
进程内记忆：基于 dict 的短期对话记忆，无需 Redis/Milvus。

适用场景：
- 本地开发测试
- 单机部署且不需要持久化
- 快速验证多轮对话功能
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from loguru import logger

from app.models.enums import MessageRole
from app.models.schemas import MemoryContext, MemoryItem, Message


class InMemoryShortTermMemory:
    """进程内短期记忆：按 session_id 存储对话历史（FIFO，限制条数）。"""

    def __init__(self, max_messages: int = 40) -> None:
        self._store: Dict[str, List[Message]] = {}
        self._max_messages = max(4, max_messages)

    async def get_history(self, session_id: str) -> List[Message]:
        return list(self._store.get(session_id, []))

    async def add_message(self, session_id: str, message: Message) -> None:
        msgs = self._store.setdefault(session_id, [])
        # 去重：跳过与上一条完全相同的消息（防止客户端重复发送历史导致堆积）
        if msgs and msgs[-1].role == message.role and msgs[-1].content == message.content:
            return
        msgs.append(message)
        # FIFO 裁剪
        while len(msgs) > self._max_messages:
            msgs.pop(0)


class InMemoryLongTermMemory:
    """进程内长期记忆：简单按 session_id 过滤的文本存储（无向量检索）。"""

    def __init__(self) -> None:
        self._store: Dict[str, List[MemoryItem]] = {}

    async def recall(self, query: str, session_id: str, top_k: int = 5) -> List[MemoryItem]:
        items = self._store.get(session_id, [])
        # 简单关键词匹配排序（无向量检索时的降级方案）
        keywords = set(query.lower().split())
        scored = []
        for item in items:
            score = sum(1 for kw in keywords if kw in item.content.lower())
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored[:top_k]]

    async def store(self, session_id: str, content: str, metadata: Dict[str, Any]) -> str:
        import uuid
        mid = str(uuid.uuid4())
        items = self._store.setdefault(session_id, [])
        items.append(MemoryItem(id=mid, content=content, metadata=metadata))
        return mid


class InMemoryMemoryManager:
    """
    进程内统一记忆管理器：封装短期 + 长期记忆。

    无需 Redis / Milvus，适合本地开发和单机部署。
    实现了 Agent 编排器所需的 MemoryManager Protocol 接口。
    """

    def __init__(
        self,
        short_term: InMemoryShortTermMemory | None = None,
        long_term: InMemoryLongTermMemory | None = None,
    ) -> None:
        self._stm = short_term or InMemoryShortTermMemory()
        self._ltm = long_term or InMemoryLongTermMemory()

    async def get_context(self, session_id: str, query: str) -> MemoryContext:
        short_msgs = await self._stm.get_history(session_id)
        long_items = await self._ltm.recall(query, session_id, top_k=5)
        return MemoryContext(
            session_id=session_id,
            short_term_messages=short_msgs,
            long_term_items=long_items,
        )

    async def save(self, session_id: str, message: Message) -> None:
        await self._stm.add_message(session_id, message)

        # 长记忆：仅对有意义的内容（非极短消息）做持久化
        if len(message.content.strip()) > 10:
            try:
                await self._ltm.store(
                    session_id,
                    message.content,
                    {"role": message.role.value, "timestamp": time.time()},
                )
            except Exception:
                pass

    # --- Agent Protocol 兼容方法（供 MemoryManagerAdapter 使用） ---

    async def get_relevant(self, session_id: str, query: str, limit: int = 8) -> List[str]:
        """Agent Protocol: 获取与查询相关的记忆文本。"""
        ctx = await self.get_context(session_id, query)
        items: List[str] = []

        # 短期记忆：最近消息（倒序取最新）
        for msg in reversed(ctx.short_term_messages[-limit:]):
            role = getattr(msg.role, "value", str(msg.role))
            items.append(f"[{role}]: {msg.content[:500]}")

        # 长期记忆：关键词匹配的条目
        for item in ctx.long_term_items[:limit]:
            items.append(f"[长期记忆] {item.content[:500]}")

        return items

    async def append_turn(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Agent Protocol: 追加一轮对话。"""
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
        await self.save(session_id, msg)
