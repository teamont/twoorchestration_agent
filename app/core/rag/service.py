# -*- coding: utf-8 -*-
"""RAG 服务：文档索引 + 检索 + 生成，不依赖 Milvus。"""

from __future__ import annotations

import uuid
from typing import Any

from loguru import logger

from app.core.rag.generator import RAGGenerator
from app.core.rag.reranker import Reranker
from app.core.rag.retriever import VectorRetriever
from app.etl.chunker import ChunkStrategy, DocumentChunker
from app.etl.parser import DocumentParser
from app.infrastructure.vectordb.embedding import EmbeddingService
from app.infrastructure.vectordb.in_memory_store import InMemoryVectorStore
from app.models.schemas import RAGResponse, RetrievalResult


class RAGService:
    """
    RAG 服务：解析文档 → 分块 → 向量化 → 入库 → 检索 → 生成。

    使用方式:
        rag = RAGService()
        await rag.ingest_bytes(pdf_bytes, filename="doc.pdf")
        answer = await rag.query("这个文档讲了什么？")
    """

    def __init__(
        self,
        embed: EmbeddingService | None = None,
        vector_store: Any = None,
        llm: Any = None,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.embed = embed or EmbeddingService()
        self.store = vector_store or InMemoryVectorStore()
        self._parser = DocumentParser()
        self._chunker = DocumentChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self._reranker = Reranker()
        self._retriever = VectorRetriever(
            store=self.store,
            embed=self.embed,
            reranker=self._reranker,
        )
        self._llm = llm
        self._generator: RAGGenerator | None = None
        if llm is not None:
            self._generator = RAGGenerator(llm)

    @classmethod
    def create(
        cls,
        vector_backend: str = "in_memory",
        llm: Any = None,
        **kwargs: Any,
    ) -> "RAGService":
        """
        工厂方法：按后端创建 RAG 服务。

        :param vector_backend: "in_memory" (默认) | "milvus"
        :param llm: LLM 实例
        """
        embed = EmbeddingService()
        # 避免同步加载模型（阻塞事件循环），用固定 dim=384
        # paraphrase-multilingual-MiniLM-L12-v2 / all-MiniLM-L6-v2 均为 384 维
        vector_dim = 384

        if vector_backend == "milvus":
            from app.infrastructure.vectordb.milvus_store import MilvusVectorStore
            store = MilvusVectorStore(
                db_path=kwargs.get("milvus_db_path", "./data/milvus.db"),
                collection_name=kwargs.get("collection_name", "rag_documents"),
                dim=vector_dim,
            )
            logger.info("RAG vector backend: Milvus Lite (persistent)")
        else:
            from app.infrastructure.vectordb.in_memory_store import InMemoryVectorStore
            store = InMemoryVectorStore(dim=vector_dim)
            logger.info("RAG vector backend: InMemory")

        return cls(embed=embed, vector_store=store, llm=llm, **kwargs)

    def set_llm(self, llm: Any) -> None:
        self._llm = llm
        self._generator = RAGGenerator(llm)

    # ---- Ingest ----

    async def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        mime_type: str | None = None,
        doc_id: str | None = None,
        strategy: ChunkStrategy = ChunkStrategy.RECURSIVE,
    ) -> dict[str, Any]:
        """
        文档入库：解析 → 分块 → 向量化 → 存入向量库。

        Returns:
            {"doc_id": str, "chunk_count": int, "chunk_ids": list[str]}
        """
        # 1. 解析
        parsed = self._parser.parse_bytes(data, filename, mime_type)
        if not parsed.text.strip():
            raise ValueError(f"文档 {filename} 解析后无文本内容，可能是不支持的格式")

        # 2. 分块
        chunks = self._chunker.chunk(parsed.text, strategy=strategy)
        if not chunks:
            raise ValueError(f"文档 {filename} 分块后为空")

        # 3. 向量化
        vectors = await self.embed.embed(chunks)

        # 4. 入库
        doc_id = doc_id or str(uuid.uuid4())
        chunk_ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        metas = [
            {"doc_id": doc_id, "filename": filename, "chunk_index": i, "mime_type": parsed.mime_type}
            for i in range(len(chunks))
        ]
        self.store.add(chunk_ids, chunks, vectors, metas)

        logger.info(
            "RAG ingest 完成 doc={} file={} chunks={}",
            doc_id, filename, len(chunks),
        )
        return {"doc_id": doc_id, "chunk_count": len(chunks), "chunk_ids": chunk_ids}

    # ---- Retrieve (公开方法，委托给 VectorRetriever) ----

    async def retrieve(
        self,
        query: str,
        top_k: int = 10,
    ) -> list[RetrievalResult]:
        """向量检索（委托给 VectorRetriever）。"""
        return await self._retriever.retrieve(query, top_k=top_k)

    async def rerank(
        self,
        query: str,
        documents: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """重排序（委托给 VectorRetriever）。"""
        return await self._retriever.rerank(query, documents, top_k=top_k)

    # ---- Generate ----

    async def generate(
        self,
        query: str,
        contexts: list[RetrievalResult],
        chat_history: list[Any] | None = None,
    ) -> RAGResponse:
        """基于检索上下文生成带引用的回答。"""
        if self._generator is None:
            raise RuntimeError("RAGService 未设置 LLM，请先调用 set_llm() 或在构造函数传入 llm")

        return await self._generator.generate(
            query=query,
            contexts=contexts,
            chat_history=chat_history or [],
        )

    # ---- Full Pipeline ----

    async def query(
        self,
        query: str,
        top_k: int = 5,
        use_rerank: bool = True,
        chat_history: list[Any] | None = None,
    ) -> RAGResponse:
        """
        完整 RAG 管道：检索 → 重排序 → 生成。

        Returns:
            RAGResponse(answer, citations, raw_contexts, model)
        """
        # Step 1: 检索
        docs = await self._retriever.retrieve(query, top_k=top_k * 2 if use_rerank else top_k)

        if not docs:
            return RAGResponse(
                answer="知识库中没有找到相关内容。请先上传相关文档。",
                citations=[],
                raw_contexts=[],
            )

        # Step 2: 重排（带降级：失败时回退原始向量检索结果）
        if use_rerank and len(docs) > top_k:
            try:
                docs = await self._retriever.rerank(query, docs, top_k=top_k)
            except Exception:
                logger.exception("重排序失败，降级使用原始检索结果")
                docs = docs[:top_k]

        # Step 3: 生成
        return await self.generate(query, docs, chat_history)

    @property
    def document_count(self) -> int:
        return self.store.count
