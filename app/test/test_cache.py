# -*- coding: utf-8 -*-
"""LLM 语义缓存单元测试：CachedLLMWrapper、缓存键构造、缓存策略。"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.core.agent.cached_llm import (
    CachedLLMWrapper,
    _build_cache_query,
    _is_cacheable,
)


# ---------------------------------------------------------------------------
# FakeSemanticCache — 模拟 RedisCache 的语义缓存接口
# ---------------------------------------------------------------------------

class FakeSemanticCache:
    """模拟 RedisCache 语义缓存，进程内 dict 存储。"""

    def __init__(self, threshold: float = 0.92) -> None:
        self._store: dict[str, dict[str, Any]] = {}
        self._threshold = threshold

    async def semantic_get(self, query: str, threshold: float = 0.92) -> str | None:
        """精确匹配（测试中简化：直接按 query 文本查找）。"""
        entry = self._store.get(query)
        if entry is not None:
            return entry["value"]
        return None

    async def semantic_set(self, query: str, value: str, ttl: int = 3600) -> None:
        self._store[query] = {"value": value, "ttl": ttl}


# ---------------------------------------------------------------------------
# _is_cacheable 测试
# ---------------------------------------------------------------------------

class TestIsCacheable:
    """缓存策略测试。"""

    def test_normal_chat_is_cacheable(self) -> None:
        msgs = [
            {"role": "system", "content": "你是一个助手"},
            {"role": "user", "content": "你好"},
        ]
        assert _is_cacheable(msgs) is True

    def test_system_prompt_mentions_tools_still_cacheable(self) -> None:
        """system prompt 中提到工具名（如 web_search）不应阻止缓存。"""
        msgs = [
            {"role": "system", "content": "可用工具：calculator, web_search, datetime"},
            {"role": "user", "content": "你好"},
        ]
        assert _is_cacheable(msgs) is True

    def test_web_search_action_skips_cache(self) -> None:
        """assistant 消息中执行了 web_search → 不缓存。"""
        msgs = [
            {"role": "system", "content": "you are a helpful assistant"},
            {"role": "user", "content": "搜索最新新闻"},
            {"role": "assistant", "content": "Thought: 需要搜索\nAction: web_search\nAction Input: {...}"},
            {"role": "tool", "content": "搜索结果..."},
            {"role": "user", "content": "继续"},
        ]
        assert _is_cacheable(msgs) is False

    def test_assistant_last_not_cacheable(self) -> None:
        msgs = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你好！"},
        ]
        assert _is_cacheable(msgs) is False

    def test_user_last_is_cacheable(self) -> None:
        msgs = [
            {"role": "assistant", "content": "你好！"},
            {"role": "user", "content": "再问一个问题"},
        ]
        assert _is_cacheable(msgs) is True

    def test_empty_messages(self) -> None:
        # 空消息不会传入实际调用链路，但函数不应崩溃
        result = _is_cacheable([])
        # 空消息没有 web_search，没有 assistant 结尾，按逻辑返回 True
        assert isinstance(result, bool)


# ---------------------------------------------------------------------------
# _build_cache_query 测试
# ---------------------------------------------------------------------------

class TestBuildCacheQuery:
    """缓存键构造测试。"""

    def test_user_content_dominates_key(self) -> None:
        """用户消息原文出现在 key 中，主导语义匹配。"""
        msgs = [
            {"role": "system", "content": "你是一个计算助手"},
            {"role": "user", "content": "1+1等于几"},
        ]
        key = _build_cache_query(msgs)
        # 用户消息原文应出现在 key 中
        assert "1+1等于几" in key
        # 系统 prompt 用 hash 代替原文（12 位 hex）
        import re
        assert re.search(r"[a-f0-9]{12}", key), f"key 中应包含 12 位 hex hash: {key}"

    def test_same_system_same_hash_different_user_different_key(self) -> None:
        """相同 system prompt 但不同用户问题 → 不同 key。"""
        system = {"role": "system", "content": "你是一个助手"}
        key1 = _build_cache_query([system, {"role": "user", "content": "你好"}])
        key2 = _build_cache_query([system, {"role": "user", "content": "计算 1+1"}])
        # 不同用户问题 → 不同 key（避免误命中）
        assert key1 != key2

    def test_different_system_different_hash(self) -> None:
        """不同 system prompt 产生不同 hash，彻底隔离。"""
        msgs1 = [
            {"role": "system", "content": "你是 ReAct 助手"},
            {"role": "user", "content": "你好"},
        ]
        msgs2 = [
            {"role": "system", "content": "你是 Planner 助手"},
            {"role": "user", "content": "你好"},
        ]
        key1 = _build_cache_query(msgs1)
        key2 = _build_cache_query(msgs2)
        assert key1 != key2

    def test_with_session_id(self) -> None:
        msgs = [{"role": "user", "content": "你好"}]
        key1 = _build_cache_query(msgs, session_id="session-a")
        key2 = _build_cache_query(msgs, session_id="session-b")
        # 不同 session 应产生不同 key
        assert key1 != key2

    def test_empty_messages(self) -> None:
        key = _build_cache_query([])
        assert key == ""


# ---------------------------------------------------------------------------
# CachedLLMWrapper 测试
# ---------------------------------------------------------------------------

class FakeLLM:
    """模拟 LLM，记录调用。默认返回 Final Answer 格式。"""

    def __init__(self, response: str = "Final Answer: mock response") -> None:
        self.response = response
        self.call_count = 0
        self.last_messages: Any = None

    async def acomplete(self, messages: Any, **kwargs: Any) -> str:
        self.call_count += 1
        self.last_messages = messages
        return self.response

    async def ainvoke(self, messages: Any, **kwargs: Any) -> str:
        return await self.acomplete(messages, **kwargs)


class TestCachedLLMWrapper:
    """CachedLLMWrapper 核心测试。"""

    @pytest.fixture
    def fake_llm(self) -> FakeLLM:
        return FakeLLM(response="Final Answer: 缓存测试回答")

    @pytest.fixture
    def fake_cache(self) -> FakeSemanticCache:
        return FakeSemanticCache()

    @pytest.mark.asyncio
    async def test_cache_miss_then_call_llm(
        self, fake_llm: FakeLLM, fake_cache: FakeSemanticCache,
    ) -> None:
        """缓存未命中 → 调用 LLM → 写入缓存。"""
        wrapper = CachedLLMWrapper(fake_llm, fake_cache)
        msgs = [{"role": "user", "content": "新问题"}]
        result = await wrapper.acomplete(msgs)

        assert result == "Final Answer: 缓存测试回答"
        assert fake_llm.call_count == 1
        # 缓存应已写入
        stored = await fake_cache.semantic_get(
            _build_cache_query(msgs), threshold=0.92,
        )
        assert stored == "Final Answer: 缓存测试回答"

    @pytest.mark.asyncio
    async def test_cache_hit_skips_llm(
        self, fake_llm: FakeLLM, fake_cache: FakeSemanticCache,
    ) -> None:
        """缓存命中 → 直接返回，不调 LLM。"""
        msgs = [{"role": "user", "content": "重复问题"}]
        key = _build_cache_query(msgs)

        # 预热缓存
        await fake_cache.semantic_set(key, "缓存的答案")

        wrapper = CachedLLMWrapper(fake_llm, fake_cache)
        result = await wrapper.acomplete(msgs)

        assert result == "缓存的答案"
        assert fake_llm.call_count == 0  # 没有调 LLM
        assert wrapper.hits == 1
        assert wrapper.misses == 0

    @pytest.mark.asyncio
    async def test_web_search_action_skips_cache(
        self, fake_llm: FakeLLM, fake_cache: FakeSemanticCache,
    ) -> None:
        """assistant 执行了 web_search → 跳过缓存，不写缓存。"""
        msgs = [
            {"role": "system", "content": "你是一个助手，可用工具: web_search, calculator"},
            {"role": "user", "content": "搜索最新的AI新闻"},
            {"role": "assistant", "content": "Thought: 需要搜索\nAction: web_search\nAction Input: {...}"},
            {"role": "tool", "content": "搜索结果..."},
            {"role": "user", "content": "继续"},
        ]
        wrapper = CachedLLMWrapper(fake_llm, fake_cache)
        result = await wrapper.acomplete(msgs)

        assert result == "Final Answer: 缓存测试回答"
        assert fake_llm.call_count == 1
        # 不应写入缓存
        key = _build_cache_query(msgs)
        stored = await fake_cache.semantic_get(key)
        assert stored is None

    @pytest.mark.asyncio
    async def test_miss_increment(
        self, fake_llm: FakeLLM, fake_cache: FakeSemanticCache,
    ) -> None:
        """验证 miss 计数器正确。"""
        wrapper = CachedLLMWrapper(fake_llm, fake_cache)
        await wrapper.acomplete([{"role": "user", "content": "q1"}])
        await wrapper.acomplete([{"role": "user", "content": "q2"}])

        assert wrapper.misses == 2
        assert wrapper.hits == 0
        assert wrapper.hit_rate == 0.0

    @pytest.mark.asyncio
    async def test_disabled_cache_calls_llm_directly(
        self, fake_llm: FakeLLM, fake_cache: FakeSemanticCache,
    ) -> None:
        """禁用缓存时直接调 LLM。"""
        wrapper = CachedLLMWrapper(fake_llm, fake_cache, enabled=False)
        # 预热缓存
        key = _build_cache_query([{"role": "user", "content": "test"}])
        await fake_cache.semantic_set(key, "不应被使用")

        result = await wrapper.acomplete([{"role": "user", "content": "test"}])
        # 即使缓存有值，禁用时也调 LLM
        assert result == "Final Answer: 缓存测试回答"
        assert fake_llm.call_count == 1

    @pytest.mark.asyncio
    async def test_cache_error_falls_back_to_llm(
        self, fake_llm: FakeLLM,
    ) -> None:
        """缓存查询异常时降级为直接调 LLM，不抛异常。"""

        class BrokenCache:
            async def semantic_get(self, query: str, threshold: float = 0.92) -> str | None:
                raise RuntimeError("Redis 不可用")

            async def semantic_set(self, query: str, value: str, ttl: int = 3600) -> None:
                raise RuntimeError("Redis 不可用")

        wrapper = CachedLLMWrapper(fake_llm, BrokenCache())
        result = await wrapper.acomplete([{"role": "user", "content": "test"}])

        assert result == "Final Answer: 缓存测试回答"
        assert fake_llm.call_count == 1
