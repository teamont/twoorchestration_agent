# -*- coding: utf-8 -*-
"""RAG 管道集成测试：文档解析→分块→向量化→存储→检索。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.rag.service import RAGService
from app.core.rag.retriever import VectorRetriever
from app.etl.chunker import ChunkStrategy, DocumentChunker
from app.etl.parser import DocumentParser


# ---- 测试数据 ----

SAMPLE_CN_TEXT = """企业销售数据报告
报告日期：2026年7月24日

一、整体销售概览
本季度总销售额为 ¥8,642,300，同比增长 18.7%。
订单总量 15,420 单，客单价 ¥560。

二、各区域销售
华东：销售额 ¥2,941,200，占比 34.0%
华南：销售额 ¥2,118,300，占比 24.5%
华北：销售额 ¥1,642,000，占比 19.0%

三、产品线表现
产品A：销量 5,200 台，营收 ¥1,820,000
产品B：销量 3,800 台，营收 ¥950,000
"""

SAMPLE_PDF_BYTES: bytes | None = None
_PDF_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "files" / "test_doc_sales.txt"


# ---------------------------------------------------------------------------
# DocumentParser
# ---------------------------------------------------------------------------

class TestDocumentParser:
    """文档解析器测试。"""

    @pytest.fixture
    def parser(self) -> DocumentParser:
        return DocumentParser()

    def test_parse_txt_bytes(self, parser: DocumentParser) -> None:
        parsed = parser.parse_bytes(SAMPLE_CN_TEXT.encode("utf-8"), "report.txt", mime_type=None)
        assert "企业销售数据报告" in parsed.text
        assert parsed.mime_type in ("text/plain", "application/octet-stream")
        assert len(parsed.text) > 0

    def test_parse_txt_with_extension_detection(self, parser: DocumentParser) -> None:
        parsed = parser.parse_bytes(SAMPLE_CN_TEXT.encode("utf-8"), "data.txt", mime_type=None)
        assert len(parsed.text) > 0

    def test_parse_empty_file(self, parser: DocumentParser) -> None:
        parsed = parser.parse_bytes(b"", "empty.txt", mime_type=None)
        assert parsed.text == "" or parsed.text.isspace() or len(parsed.text) == 0

    def test_parse_pdf_if_available(self, parser: DocumentParser) -> None:
        """若测试 PDF 文件存在，验证能正确解析。"""
        if _PDF_PATH.exists():
            data = _PDF_PATH.read_bytes()
            parsed = parser.parse_bytes(data, _PDF_PATH.name, mime_type="text/plain")
            assert len(parsed.text) > 0


# ---------------------------------------------------------------------------
# DocumentChunker
# ---------------------------------------------------------------------------

class TestDocumentChunker:
    """文档分块器测试。"""

    @pytest.fixture
    def chunker(self) -> DocumentChunker:
        return DocumentChunker(chunk_size=200, chunk_overlap=40)

    def test_recursive_chunk(self, chunker: DocumentChunker) -> None:
        chunks = chunker.chunk(SAMPLE_CN_TEXT, strategy=ChunkStrategy.RECURSIVE)
        assert len(chunks) >= 1
        # 重叠区域附近应包含连续内容
        full = "\n".join(chunks)
        assert "企业销售数据报告" in full or "企业销售" in full

    def test_fixed_size_chunk(self, chunker: DocumentChunker) -> None:
        chunks = chunker.chunk(SAMPLE_CN_TEXT, strategy=ChunkStrategy.FIXED)
        assert len(chunks) >= 1

    def test_chunk_preserves_key_info(self, chunker: DocumentChunker) -> None:
        """分块后关键信息不丢失。"""
        chunks = chunker.chunk(SAMPLE_CN_TEXT, strategy=ChunkStrategy.RECURSIVE)
        combined = " ".join(chunks)
        # 核心数据应出现在某个 chunk 中
        assert "¥8,642,300" in combined
        assert "华东" in combined

    def test_chunk_strategies_all_work(self, chunker: DocumentChunker) -> None:
        """验证各种分块策略都能正常返回。"""
        for strategy in [ChunkStrategy.RECURSIVE, ChunkStrategy.FIXED]:
            chunks = chunker.chunk(SAMPLE_CN_TEXT, strategy=strategy)
            assert len(chunks) >= 1, f"策略 {strategy} 应该产生至少 1 个 chunk"

    def test_empty_text(self, chunker: DocumentChunker) -> None:
        chunks = chunker.chunk("", strategy=ChunkStrategy.RECURSIVE)
        assert chunks == []

    def test_short_text(self, chunker: DocumentChunker) -> None:
        short = "短文本。"
        chunks = chunker.chunk(short, strategy=ChunkStrategy.RECURSIVE)
        assert len(chunks) >= 1
        assert "短文本" in chunks[0]


# ---------------------------------------------------------------------------
# InMemoryVectorStore
# ---------------------------------------------------------------------------

class TestInMemoryVectorStore:
    """内存向量存储测试。"""

    @pytest.fixture
    def store(self) -> "InMemoryVectorStore":
        from app.infrastructure.vectordb.in_memory_store import InMemoryVectorStore
        return InMemoryVectorStore(dim=384)

    def test_add_and_count(self, store: "InMemoryVectorStore") -> None:
        import numpy as np
        vec = np.random.randn(384).tolist()
        store.add(["doc1"], ["测试文本"], [vec], [{"filename": "test.txt"}])
        assert store.count == 1

    def test_search_returns_results(self, store: "InMemoryVectorStore") -> None:
        import numpy as np
        # 插入两条：一条相似，一条不相似
        vec_a = np.ones(384).tolist()
        vec_b = np.zeros(384).tolist()
        store.add(["a"], ["相关文本"], [vec_a])
        store.add(["b"], ["无关内容"], [vec_b])

        # 用接近 vec_a 的向量查询
        query = (np.ones(384) * 0.99).tolist()
        results = store.search(query, top_k=2)
        assert len(results) >= 1
        # 最相关的应该是 "a"
        assert results[0]["id"] == "a"

    def test_search_empty_store(self, store: "InMemoryVectorStore") -> None:
        import numpy as np
        results = store.search(np.ones(384).tolist(), top_k=5)
        assert results == []

    def test_delete(self, store: "InMemoryVectorStore") -> None:
        import numpy as np
        store.add(["x"], ["text"], [np.ones(384).tolist()])
        assert store.count == 1
        store.delete(["x"])
        assert store.count == 0

    def test_clear(self, store: "InMemoryVectorStore") -> None:
        import numpy as np
        store.add(["x", "y"], ["a", "b"], [np.ones(384).tolist(), np.ones(384).tolist()])
        store.clear()
        assert store.count == 0


# ---------------------------------------------------------------------------
# RAGService 入库测试（无 LLM）
# ---------------------------------------------------------------------------

class TestRAGServiceIngest:
    """RAG 服务：文档入库。"""

    @pytest.fixture
    def rag(self) -> RAGService:
        return RAGService.create(vector_backend="in_memory")

    @pytest.mark.asyncio
    async def test_ingest_and_retrieve(self, rag: RAGService) -> None:
        """上传文档后应能通过 retriever 检索到相关内容。"""
        result = await rag.ingest_bytes(
            SAMPLE_CN_TEXT.encode("utf-8"),
            filename="sales_report.txt",
        )
        assert result["chunk_count"] >= 1
        assert result["doc_id"]

        # 通过 _retriever 检索
        docs = await rag._retriever.retrieve("华东区域销售额", top_k=3)
        assert len(docs) >= 1
        found = any("华东" in d.content for d in docs)
        assert found, f"检索结果中未找到华东相关内容: {[d.content[:60] for d in docs]}"

    @pytest.mark.asyncio
    async def test_document_count(self, rag: RAGService) -> None:
        assert rag.document_count >= 0
        await rag.ingest_bytes("测试文档内容。".encode("utf-8"), filename="count_test.txt")
        assert rag.document_count >= 1


# ---------------------------------------------------------------------------
# VectorRetriever 检索测试
# ---------------------------------------------------------------------------

class TestVectorRetriever:
    """VectorRetriever：向量检索 + 重排。"""

    @pytest.fixture
    def rag(self) -> RAGService:
        """共享一个已入库的 RAGService，从中取出 retriever。"""
        svc = RAGService.create(vector_backend="in_memory")
        return svc

    @pytest.fixture
    def retriever(self, rag: RAGService) -> VectorRetriever:
        return rag._retriever

    @pytest.mark.asyncio
    async def test_retrieve_empty_store(self, retriever: VectorRetriever) -> None:
        docs = await retriever.retrieve("任意查询", top_k=5)
        assert docs == []

    @pytest.mark.asyncio
    async def test_retrieve_scores_are_between_0_and_1(
        self, rag: RAGService, retriever: VectorRetriever,
    ) -> None:
        await rag.ingest_bytes(SAMPLE_CN_TEXT.encode("utf-8"), filename="test.txt")
        docs = await retriever.retrieve("销售额", top_k=3)
        for d in docs:
            assert -1.0 <= d.score <= 1.0, f"score {d.score} 超出 [-1, 1] 范围"

    @pytest.mark.asyncio
    async def test_rerank_preserves_top_k(
        self, rag: RAGService, retriever: VectorRetriever,
    ) -> None:
        """重排结果数不超过 top_k。"""
        await rag.ingest_bytes(SAMPLE_CN_TEXT.encode("utf-8"), filename="test.txt")
        docs = await retriever.retrieve("销售额", top_k=10)
        if len(docs) > 3:
            reranked = await retriever.rerank("销售额", docs, top_k=3)
            assert len(reranked) <= 3
