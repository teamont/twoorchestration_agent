# -*- coding: utf-8 -*-
"""
LLM 语义缓存包装器。

在 LLM 调用前后插入语义缓存：
- 调用前：用 (system_prompt + user_query) 的向量相似度查缓存
- 命中：直接返回缓存答案，跳过 LLM 调用
- 未命中：调用 LLM 后将结果写入缓存

策略：
- 仅缓存 assistant 对 user 消息的最终回答（纯推理场景）
- 涉及 web_search 的消息不缓存（搜索结果具有时效性）
- 多轮对话用最后一条 user 消息 + session_id 做 key
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, Optional, Sequence

from loguru import logger


# 跳过缓存的关键词（含这些工具的消息不缓存）
_SKIP_CACHE_TOOLS = {"web_search"}


def _is_final_answer(llm_output: str) -> bool:
    """判断 LLM 输出是 Final Answer 还是 Action（工具调用）。

    只缓存 Final Answer，不缓存 Action。因为 Action 是 ReAct 循环的中间步骤，
    缓存后会导致 Agent 在不同问题间串扰，陷入死循环。
    """
    return bool(re.search(r"Final Answer:\s*", llm_output, re.I))


def _is_cacheable(messages: Sequence[Dict[str, str]]) -> bool:
    """判断消息是否适合缓存：不含 web_search 等时效性工具实际调用。"""
    # 最后一条必须是 user 消息（代表新一轮提问）
    if not messages or messages[-1].get("role") != "user":
        return False

    # 仅检查 assistant 和 tool 消息中的实际工具调用
    # system prompt 中可能提及工具名（如"优先使用 rag_search"），不应跳过缓存
    for m in messages:
        role = str(m.get("role", ""))
        if role not in ("assistant", "tool"):
            continue
        content = str(m.get("content", ""))
        # web_search 的 ReAct Action 行或工具调用结果
        if re.search(r'(?:^|\n)\s*(?:Action|action)\s*:\s*web_search\b', content):
            return False
        # 含搜索结果的 tool 消息（时效性强，不适合缓存）
        if role == "tool" and "web_search" in content.lower():
            return False

    return True


def _build_cache_query(messages: Sequence[Dict[str, str]], session_id: str = "") -> str:
    """
    从消息列表提取缓存查询文本。

    格式: system_hash[:12] + " | " + last_user_content

    设计要点：
    - system prompt 用 12 位 MD5 hash 做精确区分（避免不同 system prompt 间串扰）
    - 用户消息原文参与语义匹配（主导 embedding 方向）
    - 旧方案 system_prefix[:200] 占 embedding 主导，导致不同问题误命中
    - session_id hash 保证不同会话上下文隔离
    """
    system_text = ""
    last_user = ""

    for m in messages:
        role = str(m.get("role", ""))
        content = str(m.get("content", ""))
        if role == "system" and not system_text:
            system_text = content
        elif role == "user":
            last_user = content

    # 系统 prompt 用 hash 精确匹配（短 hash 不影响 embedding 方向）
    system_hash = hashlib.md5(system_text.encode()).hexdigest()[:12] if system_text else ""

    parts = [system_hash, last_user] if system_hash else [last_user]
    if session_id:
        session_hash = hashlib.md5(session_id.encode()).hexdigest()[:8]
        parts.append(session_hash)

    return " | ".join(p for p in parts if p)


class CachedLLMWrapper:
    """
    语义缓存 LLM 包装器：拦截 acomplete() 调用，先查缓存再调 LLM。

    使用方式：
        redis_cache = RedisCache(url="redis://...", semantic_embedder=embed)
        raw_llm = _LLMWrapper(router, purpose="react")
        cached_llm = CachedLLMWrapper(raw_llm, redis_cache)
        answer = await cached_llm.acomplete(messages)
    """

    def __init__(
        self,
        llm: Any,
        cache: Any,  # RedisCache 实例
        *,
        threshold: float = 0.92,
        ttl: int = 1800,
        enabled: bool = True,
    ) -> None:
        """
        :param llm: 原始 LLM（需实现 acomplete(messages, **kwargs) -> str）
        :param cache: RedisCache 实例（含 semantic_get/semantic_set）
        :param threshold: 余弦相似度阈值，>= 该值视为命中（默认 0.92）
        :param ttl: 缓存条目有效期，秒（默认 1800 = 30 分钟）
        :param enabled: 是否启用缓存（方便一键开关）
        """
        self._llm = llm
        self._cache = cache
        self._threshold = threshold
        self._ttl = ttl
        self._enabled = enabled

        # 统计
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    async def acomplete(
        self,
        messages: Sequence[Dict[str, str]],
        **kwargs: Any,
    ) -> str:
        """带语义缓存的 LLM 调用。"""
        if not self._enabled or not _is_cacheable(messages):
            # 不可缓存场景：直接调用 LLM
            return await self._llm.acomplete(messages, **kwargs)

        session_id = str(kwargs.pop("session_id", ""))
        cache_query = _build_cache_query(messages, session_id)

        if not cache_query.strip():
            return await self._llm.acomplete(messages, **kwargs)

        # 1. 查缓存
        try:
            cached = await self._cache.semantic_get(cache_query, threshold=self._threshold)
            if cached is not None:
                self.hits += 1
                logger.info(
                    "LLM 语义缓存命中 (hit_rate={:.1%}) query_preview={}",
                    self.hit_rate, cache_query[:80],
                )
                return cached
        except Exception:
            logger.exception("语义缓存查询失败，降级为直接调用 LLM")

        # 2. 调用 LLM
        self.misses += 1
        result = await self._llm.acomplete(messages, **kwargs)

        # 3. 写入缓存（仅缓存 Final Answer，不缓存工具调用 Action）
        #    因为 Action 是中间步骤，缓存后会导致 Agent 循环僵死
        if _is_final_answer(result):
            try:
                await self._cache.semantic_set(cache_query, result, ttl=self._ttl)
                logger.debug("LLM 语义缓存已写入 query_preview={}", cache_query[:80])
            except Exception:
                logger.exception("语义缓存写入失败（不影响响应）")
        else:
            logger.debug("LLM 返回了 Action 而非 Final Answer，跳过缓存")

        return result

    async def ainvoke(self, messages: Any, **kwargs: Any) -> str:
        """兼容 RAGGenerator 的 ainvoke 接口。"""
        if hasattr(self._llm, "ainvoke"):
            return await self._llm.ainvoke(messages, **kwargs)
        # 回退：把 messages 转成 list[dict] 后走 acomplete
        if messages and hasattr(messages[0], "model_dump"):
            messages = [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]
        return await self.acomplete(messages, **kwargs)
