# -*- coding: utf-8 -*-
"""
DB 持久化追踪器：在内存 Tracer 基础上，每个 Span 结束时写入数据库。
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from loguru import logger
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database import session as db_session
from app.infrastructure.trace.tracer import TraceSpan, Tracer


class DBTracer(Tracer):
    """
    持久化追踪器 = 内存 Tracer + 每个 Span 结束时异步写 DB。

    用法（直接替换 Tracer）:
        tracer = DBTracer()
        # 其他代码不变
    """

    def __init__(self, max_traces: int = 5000) -> None:
        super().__init__(max_traces=max_traces)
        self._pending: list[dict[str, Any]] = []

    def _enqueue_span(self, span: TraceSpan) -> None:
        """将单个 Span 加入待写入队列（同步，无 I/O）。"""
        duration_ms = None
        if span.start_time and span.end_time:
            duration_ms = int((span.end_time - span.start_time) * 1000)

        payload = span.result or {}
        error_str = span.error

        self._pending.append({
            "id": span.span_id,
            "trace_id": span.trace_id,
            "span_id": span.span_id,
            "operation": span.operation,
            "payload": json.dumps(payload, ensure_ascii=False) if payload else None,
            "error": error_str[:1000] if error_str else None,
            "duration_ms": duration_ms,
        })

    async def flush(self) -> None:
        """将积压的 Span 批量写入数据库。"""
        if not self._pending or db_session.async_session_factory is None:
            self._pending.clear()
            return

        batch = list(self._pending)
        self._pending.clear()

        try:
            async with db_session.async_session_factory() as session:
                for r in batch:
                    await session.execute(
                        text("""
                            INSERT OR REPLACE INTO trace_logs
                                (id, trace_id, span_id, operation, payload, error, duration_ms, created_at)
                            VALUES (:id, :trace_id, :span_id, :operation, :payload, :error, :duration_ms, :created_at)
                        """),
                        {
                            "id": r["id"],
                            "trace_id": r["trace_id"],
                            "span_id": r["span_id"],
                            "operation": r["operation"],
                            "payload": r["payload"],
                            "error": r["error"],
                            "duration_ms": r["duration_ms"],
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                        },
                    )
                await session.commit()
        except Exception:
            logger.exception("TraceLog 批量写入失败，丢弃 {} 条", len(batch))

    def end_span(
        self,
        span: TraceSpan,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """结束 Span，加入待写入队列。"""
        super().end_span(span, result=result, error=error)
        self._enqueue_span(span)


async def ensure_trace_table(session: AsyncSession) -> None:
    """创建 trace_logs 表（SQLite / PG 兼容）。"""
    await session.execute(text("""
        CREATE TABLE IF NOT EXISTS trace_logs (
            id TEXT PRIMARY KEY,
            trace_id TEXT,
            span_id TEXT,
            operation TEXT,
            payload TEXT,
            error TEXT,
            duration_ms INTEGER,
            created_at TEXT
        )
    """))
    await session.execute(text(
        "CREATE INDEX IF NOT EXISTS idx_trace_logs_trace_id ON trace_logs (trace_id)"
    ))
    await session.execute(text(
        "CREATE INDEX IF NOT EXISTS idx_trace_logs_span_id ON trace_logs (span_id)"
    ))
    await session.commit()
    logger.info("trace_logs 表已就绪")
