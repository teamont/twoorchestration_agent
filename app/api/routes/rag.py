# -*- coding: utf-8 -*-
"""RAG API：文档上传、知识库查询。"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from loguru import logger
from pydantic import BaseModel, Field

from app.core.rag.service import RAGService
from app.infrastructure.database.session import get_async_session
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.infrastructure.database.models import Document, DocumentChunk

router = APIRouter(tags=["rag"])


# ---- 全局 RAG 单例 ----
_rag_service: RAGService | None = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        from app.config import get_settings
        settings = get_settings()
        backend = getattr(settings, "vector_backend", "in_memory")
        _rag_service = RAGService.create(vector_backend=backend)
        _inject_llm(_rag_service)
    return _rag_service


def _inject_llm(rag: RAGService) -> None:
    """给 RAG 服务注入 LLM。"""
    try:
        from app.core.agent.wiring import build_model_router
        from app.core.agent.adapters import ModelRouterAdapter
        router = build_model_router()
        llm = ModelRouterAdapter(router).get_llm("rag")
        rag.set_llm(llm)
    except Exception:
        pass


def init_rag_service(llm: Any) -> RAGService:
    global _rag_service
    _rag_service = RAGService(llm=llm)
    return _rag_service


# ---- Request / Response Models ----

class RAGQueryRequest(BaseModel):
    query: str = Field(description="查询问题")
    top_k: int = Field(default=5, description="返回文档数")
    use_rerank: bool = Field(default=True, description="是否重排序")


class RAGQueryResponse(BaseModel):
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    context_count: int = 0


class IngestResponse(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    status: str


# ---- Endpoints ----

@router.post("/rag/upload", response_model=IngestResponse)
async def rag_upload(
    file: UploadFile = File(..., description="上传文档（PDF/TXT）"),
    session: AsyncSession = Depends(get_async_session),
) -> IngestResponse:
    """上传文档并入库到向量存储，同时保存元数据到数据库。"""
    rag = get_rag_service()

    raw = await file.read()
    filename = file.filename or "unnamed"
    doc_id = str(uuid.uuid4())

    try:
        result = await rag.ingest_bytes(
            raw,
            filename=filename,
            mime_type=file.content_type,
            doc_id=doc_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.exception("RAG ingest 失败")
        raise HTTPException(status_code=500, detail=f"文档处理失败: {e}") from e

    # 同步保存文档元数据到数据库（与 /documents/upload 一致）
    try:
        doc = Document(
            id=doc_id,
            filename=filename,
            mime_type=file.content_type,
            storage_path="",
            status="ready",
            meta={"chunk_count": result["chunk_count"], "source": "rag_upload"},
        )
        session.add(doc)
        for i, chunk_id in enumerate(result.get("chunk_ids", [])):
            chunk = DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=doc_id,
                chunk_index=i,
                content="",  # 文本已存 Milvus，DB 仅记录元数据
                vector_id=chunk_id,
                meta={"rag_chunk_id": chunk_id},
            )
            session.add(chunk)
        await session.commit()
    except Exception:
        logger.exception("保存文档元数据到 DB 失败（不影响向量化）")

    logger.info("RAG 上传完成 doc={} chunks={}", doc_id, result["chunk_count"])
    return IngestResponse(
        doc_id=doc_id,
        filename=filename,
        chunk_count=result["chunk_count"],
        status="indexed",
    )


@router.post("/rag/query", response_model=RAGQueryResponse)
async def rag_query(request: RAGQueryRequest) -> RAGQueryResponse:
    """RAG 知识库查询：检索 + 重排 + 生成。"""
    rag = get_rag_service()

    try:
        result = await rag.query(
            query=request.query,
            top_k=request.top_k,
            use_rerank=request.use_rerank,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        logger.exception("RAG query 失败")
        raise HTTPException(status_code=500, detail=f"查询失败: {e}") from e

    citations = [
        {"index": c.index, "result_id": c.result_id, "snippet": c.snippet}
        for c in result.citations
    ]

    return RAGQueryResponse(
        answer=result.answer,
        citations=citations,
        context_count=len(result.raw_contexts),
    )


@router.get("/rag/stats")
async def rag_stats() -> dict[str, Any]:
    """知识库统计。"""
    rag = get_rag_service()
    return {
        "total_chunks": rag.document_count,
        "has_llm": rag._llm is not None,
    }
