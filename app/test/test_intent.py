# -*- coding: utf-8 -*-
"""意图识别单元测试：IntentRecognizer 关键词匹配与 IntentContext 映射。"""

from __future__ import annotations

import pytest

from app.core.intent.recognizer import (
    IntentRecognizer,
    IntentResult,
    intent_to_context,
)


# ---------------------------------------------------------------------------
# IntentRecognizer
# ---------------------------------------------------------------------------

class TestIntentRecognizer:
    """意图识别器测试。"""

    @pytest.fixture
    def recognizer(self) -> IntentRecognizer:
        return IntentRecognizer(confidence_threshold=0.55)

    # ---- 知识问答 ----

    @pytest.mark.asyncio
    async def test_knowledge_question(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("什么是机器学习？")
        assert result.intent == "问答"
        assert result.sub_intent == "知识问答"

    @pytest.mark.asyncio
    async def test_why_question(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("为什么天空是蓝色的")
        assert result.sub_intent == "知识问答"

    @pytest.mark.asyncio
    async def test_how_question(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("如何学习Python")
        assert result.sub_intent == "知识问答"

    # ---- 搜索 ----

    @pytest.mark.asyncio
    async def test_search_intent(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("帮我搜索最新AI新闻")
        assert result.sub_intent == "搜索"

    # ---- 计算 ----

    @pytest.mark.asyncio
    async def test_calculation_intent(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("计算 (15+27)*3")
        assert result.sub_intent == "计算"

    # ---- 闲聊 ----

    @pytest.mark.asyncio
    async def test_chitchat_intent(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("你好啊")
        assert result.sub_intent == "闲聊"

    # ---- 未知意图 ----

    @pytest.mark.asyncio
    async def test_unknown_intent_fallback_to_chitchat(self, recognizer: IntentRecognizer) -> None:
        """无关键词命中时应 fallback 为闲聊，不应误判为知识问答。"""
        result = await recognizer.recognize("xyz")
        assert result.confidence < 0.55  # 应低于阈值
        assert result.sub_intent == "闲聊"

    # ---- 闲聊不误判为知识问答 ----

    @pytest.mark.asyncio
    async def test_casual_not_knowledge_qa(self, recognizer: IntentRecognizer) -> None:
        """常见闲聊消息不应被误判为知识问答。"""
        casual_messages = [
            "你在干什么呢",
            "今天天气怎么样",
            "你叫什么名字",
            "有没有好看的电影推荐",
            "哈哈你好搞笑",
            "我好无聊啊",
        ]
        for msg in casual_messages:
            result = await recognizer.recognize(msg)
            assert result.sub_intent != "知识问答", f"「{msg}」不应判为知识问答，实际为 {result.sub_intent}"

    # ---- 同步版 ----

    def test_recognize_sync(self, recognizer: IntentRecognizer) -> None:
        result = recognizer.recognize_sync("请告诉我今天的天气如何")
        assert result.intent in ("问答", "任务")

    # ---- 槽位提取 ----

    @pytest.mark.asyncio
    async def test_number_extraction(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("从100到200有多少个质数")
        assert "numbers" in result.slots
        assert "100" in result.slots["numbers"]
        assert "200" in result.slots["numbers"]

    # ---- 置信度 ----

    @pytest.mark.asyncio
    async def test_high_confidence_on_strong_match(self, recognizer: IntentRecognizer) -> None:
        result = await recognizer.recognize("什么是量子计算为什么如何学习")
        # 多个关键词命中，置信度应较高
        assert result.confidence > 0.5


# ---------------------------------------------------------------------------
# intent_to_context 映射
# ---------------------------------------------------------------------------

class TestIntentToContext:
    """IntentResult → IntentContext 映射测试。"""

    def test_knowledge_qa_maps_to_rag_search(self) -> None:
        result = IntentResult(intent="问答", confidence=0.8, sub_intent="知识问答", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert ctx.allowed_tools == ["rag_search", "web_search"]
        assert ctx.preferred_mode == "react"

    def test_calculation_maps_to_calculator(self) -> None:
        result = IntentResult(intent="任务", confidence=0.9, sub_intent="计算", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert ctx.allowed_tools == ["calculator"]

    def test_search_maps_to_web_search_and_rag(self) -> None:
        result = IntentResult(intent="任务", confidence=0.8, sub_intent="搜索", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert "web_search" in ctx.allowed_tools
        assert "rag_search" in ctx.allowed_tools

    def test_chitchat_no_tools(self) -> None:
        """闲聊意图：allowed_tools=[] 表示不使用任何工具。"""
        result = IntentResult(intent="问答", confidence=0.8, sub_intent="闲聊", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert ctx.allowed_tools == []  # 空列表，不是 None

    def test_low_confidence_no_restriction(self) -> None:
        """低置信度时 allowed_tools=None 表示不限制。"""
        result = IntentResult(intent="问答", confidence=0.3, sub_intent="知识问答", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert ctx.allowed_tools is None  # None = 不限制

    def test_database_maps_to_plan_execute(self) -> None:
        """复杂查询推荐 plan_execute 模式。"""
        result = IntentResult(intent="任务", confidence=0.8, sub_intent="数据库", slots={}, rationale="")
        ctx = intent_to_context(result)
        assert ctx.preferred_mode == "plan_execute"
