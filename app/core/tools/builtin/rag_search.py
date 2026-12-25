# -*- coding: utf-8 -*-
"""RAG 知识库检索工具：让 Agent 在推理循环中自行查询知识库。"""

from __future__ import annotations

from typing import Any

from loguru import logger

from app.core.tools.base import BaseTool, ToolParameter


class RAGSearchTool(BaseTool):
    """
    知识库检索工具：Agent 可在推理过程中调用此工具查找已上传文档中的相关内容。

    与直接调 RAG query 的区别：
    - 此工具只做检索（返回相关文本片段），不做生成
    - Agent 拿到检索结果后自行判断是否足够、是否需要再次搜索
    - Agent 最终用检索到的上下文 + 自身推理来回答用户
    """

    name = "rag_search"
    description = (
        "【优先使用】在本地知识库中检索已上传的文档内容。"
        "当用户询问任何关于公司信息、产品数据、内部文档、报告内容等问题时，"
        "必须先尝试此工具。只有在此工具返回空结果或无相关文档时，才使用 web_search。"
        "返回最相关的文本片段及其来源文档名。"
        "可多次调用以获取更多信息或验证答案。"
    )

    def __init__(self, rag_service: Any = None) -> None:
        super().__init__()
        self._rag = rag_service
        self.parameters = [
            ToolParameter(
                name="query",
                type="string",
                description="在知识库中搜索的关键词或问题",
                required=True,
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="返回的最大片段数（默认5，最多10）",
                required=False,
            ),
        ]

    def set_rag_service(self, rag_service: Any) -> None:
        """注入 RAG 服务（由 wiring 层调用）。"""
        self._rag = rag_service

    async def execute(self, **kwargs: Any) -> str:
        query = str(kwargs.get("query", "")).strip()
        top_k = min(int(kwargs.get("top_k", 5)), 10)

        if not query:
            return "错误: 搜索关键词不能为空"

        if self._rag is None:
            return "错误: 知识库未初始化，请先上传文档。"

        # 走完整 RAG 管道（retrieve → rerank → LLM 生成），
        # 让 Agent 拿到结构化答案而非原始 chunk，提高准确率
        try:
            result = await self._rag.query(
                query=query,
                top_k=top_k,
                use_rerank=True,
            )
        except RuntimeError as e:
            # LLM 未注入时降级为纯检索
            logger.warning("RAG LLM 不可用，降级为纯检索: {}", e)
            return await self._retrieve_only(query, top_k)
        except Exception as e:
            logger.exception("RAG 检索失败")
            return f"知识库检索失败: {e}"

        if not result.answer or "没有找到" in result.answer:
            return (
                f"未在知识库中找到与「{query}」相关的内容。"
                "建议：1) 换个搜索词 2) 检查是否上传了相关文档 3) 直接告知用户知识库中暂无相关信息。"
            )

        # 组装结果：答案 + 引用来源
        lines = [f"知识库检索结果（关键词: {query}）:\n"]
        lines.append(f"📄 {result.answer}\n")
        if result.citations:
            lines.append("来源文档:")
            for c in result.citations:
                src = f"{c.result_id}: {c.snippet[:60]}"
                lines.append(f"  - {src}")

        logger.info("RAG search query={} citations={}", query, len(result.citations))
        return "\n".join(lines)

    async def _retrieve_only(self, query: str, top_k: int) -> str:
        """降级方案：仅原始检索，不生成。"""
        try:
            docs = await self._rag.retrieve(query, top_k=top_k)
        except Exception as e:
            return f"知识库检索失败: {e}"

        if not docs:
            return (
                f"未在知识库中找到与「{query}」相关的内容。"
                "建议：1) 换个搜索词 2) 检查是否上传了相关文档 3) 直接告知用户知识库中暂无相关信息。"
            )

        lines = [f"知识库检索结果（共 {len(docs)} 条，关键词: {query}）:\n"]
        for i, d in enumerate(docs):
            filename = d.metadata.get("filename", "未知")
            score = d.score
            lines.append(
                f"[{i + 1}] (来源: {filename}, 相关度: {score:.2f})\n"
                f"    {d.content[:800]}"
            )
        return "\n\n".join(lines)
