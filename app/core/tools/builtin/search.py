# -*- coding: utf-8 -*-
"""内置网络搜索工具（DuckDuckGo 网页搜索 + JSON API 兜底）。"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from loguru import logger

from app.core.tools.base import BaseTool, ToolParameter


class WebSearchTool(BaseTool):
    """网络搜索工具：优先使用 ddgs 库做网页搜索，降级到 DuckDuckGo JSON API。"""

    def __init__(self, timeout: float = 15.0) -> None:
        super().__init__()
        self.name = "web_search"
        self.description = "搜索互联网获取最新信息。适用场景：查找新闻、实时数据、天气、百科知识等。"
        self.parameters = [
            ToolParameter(
                name="query",
                type="string",
                description="搜索关键词或完整问句",
                required=True,
            ),
            ToolParameter(
                name="max_results",
                type="integer",
                description="最大返回结果数（默认5，最多8）",
                required=False,
            ),
        ]
        self._timeout = timeout

    async def execute(self, **kwargs: Any) -> str:
        query = str(kwargs.get("query", "")).strip()
        max_results = min(int(kwargs.get("max_results", 5)), 8)

        if not query:
            return "错误: 参数 query 不能为空"

        # 策略1: ddgs 库网页搜索（中英文都支持）
        try:
            result = await self._search_with_ddgs(query, max_results)
            if result and "未找到" not in result:
                return result
        except Exception as e:
            logger.warning("ddgs 搜索失败，降级到 JSON API: {}", e)

        # 策略2: DuckDuckGo JSON API（兜底，仅英文效果好）
        try:
            return await self._search_with_api(query, max_results)
        except Exception as e:
            logger.exception("JSON API 搜索也失败")
            return f"搜索暂时不可用: {e}"

    async def _search_with_ddgs(self, query: str, max_results: int) -> str:
        """使用 ddgs 库搜索（支持中英文，结果更全）。"""
        from ddgs import DDGS

        def _sync_search():
            lines: list[str] = []
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))

            if not results:
                return ""

            for i, r in enumerate(results):
                title = r.get("title", "")
                body = r.get("body", "")[:300]
                href = r.get("href", "")
                lines.append(f"[{i + 1}] {title}\n    {body}\n    {href}")

            return "\n\n".join(lines) if lines else ""

        text = await asyncio.to_thread(_sync_search)
        if text:
            logger.info("web_search(ddgs) 完成 query={}", query)
            return text
        return "未找到相关搜索结果。请尝试更换搜索词。"

    async def _search_with_api(self, query: str, max_results: int) -> str:
        """使用 DuckDuckGo JSON API 搜索（兜底方案，英文效果好）。"""
        url = "https://api.duckduckgo.com/"
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.get(
                url,
                params={
                    "q": query, "format": "json", "no_html": "1",
                    "skip_disambig": "1", "t": "enterprise_ai_agent",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        lines: list[str] = []

        abstract = (data.get("AbstractText") or "").strip()
        if abstract:
            src = f"（来源: {data.get('AbstractURL', '')}）" if data.get("AbstractURL") else ""
            lines.append(f"📖 {abstract}{src}")

        answer = (data.get("Answer") or "").strip()
        if answer:
            lines.append(f"📌 即时回答: {answer}")

        related = data.get("RelatedTopics") or []
        count = 0
        for topic in related:
            if count >= max_results:
                break
            if isinstance(topic, dict):
                text = (topic.get("Text") or "").strip()
                url_t = topic.get("FirstURL") or ""
                if text and text != abstract:
                    lines.append(f"🔗 {text}\n   {url_t}")
                    count += 1

        if not lines:
            return (
                f"未找到与「{query}」相关的搜索结果。"
                "请尝试使用英文关键词或更简洁的搜索词。"
            )

        logger.info("web_search(api) 完成 query={} 结果数={}", query, len(lines))
        return "\n\n".join(lines)
