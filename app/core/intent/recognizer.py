# -*- coding: utf-8 -*-
"""意图识别：树形分类、置信度与澄清引导。"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger
from pydantic import BaseModel, Field

from app.core.agent.orchestrator import IntentContext


class IntentResult(BaseModel):
    """意图识别结果。"""

    intent: str = Field(description="主意图标签")
    confidence: float = Field(ge=0.0, le=1.0, description="置信度 0~1")
    slots: dict[str, Any] = Field(default_factory=dict, description="槽位信息")
    sub_intent: str | None = Field(default=None, description="子意图（树形第二层）")
    rationale: str = Field(default="", description="简要理由（可给模型或日志用）")


# 简易树形意图：根 -> 子意图（关键词规则，可替换为分类模型）
_INTENT_TREE: dict[str, dict[str, list[str]]] = {
    "问答": {
        "闲聊": [
            "你好", "谢谢", "再见", "聊天", "哈哈", "怎么样啊",
            "你是谁", "你叫什么", "干什么", "天气", "今天",
            "推荐", "喜欢", "爱好", "感觉", "觉得", "累",
            "无聊", "好玩", "有趣", "笑话", "故事",
            "叫什么名字", "你是谁啊",
        ],
        "知识问答": [
            "什么是", "什么意思", "如何", "为什么",
            "解释", "含义", "定义", "原因", "原理",
            "多少", "哪些", "哪年",
            "请问", "根据", "查询", "告诉我",
        ],
    },
    "任务": {
        "搜索": ["搜索", "查一下", "帮我找", "search"],
        "计算": ["计算", "等于", "算", "加", "减"],
        "数据库": ["sql", "查询", "表", "统计"],
    },
    "文档": {
        "上传": ["上传", "文档", "pdf"],
        "总结": ["总结", "摘要", "概括"],
    },
}


class IntentRecognizer:
    """意图识别器：树形分类 + 置信度 + 引导澄清。"""

    def __init__(self, confidence_threshold: float = 0.55) -> None:
        self._threshold = confidence_threshold

    @property
    def confidence_threshold(self) -> float:
        """置信度阈值：低于该值时建议澄清。"""
        return self._threshold

    def _score_branch(self, query: str) -> tuple[str, str | None, float, str]:
        """返回 (根意图, 子意图, 置信度, 理由)。"""
        q = query.strip().lower()
        best_root = "未知"
        best_child: str | None = None
        best_hits = 0
        total_kw = 0

        for root, children in _INTENT_TREE.items():
            for child, kws in children.items():
                hits = sum(1 for kw in kws if kw.lower() in q)
                if hits > best_hits:
                    best_hits = hits
                    best_root = root
                    best_child = child
                total_kw += len(kws)

        if best_hits == 0:
            # 无关键词命中：大概率是闲聊
            conf = 0.35 if "?" in q or "？" in q else 0.25
            return "问答", "闲聊", conf, "未命中关键词，弱规则推断为闲聊"

        conf = min(0.95, 0.45 + 0.12 * best_hits)
        rationale = f"关键词命中 {best_hits} 次，归类为 {best_root}/{best_child}"
        return best_root, best_child, conf, rationale

    async def recognize(self, query: str, context: dict | None = None) -> IntentResult:
        """识别用户意图；context 可包含历史轮次等（当前规则引擎未使用）。"""
        _ = context
        root, child, conf, why = self._score_branch(query)
        slots: dict[str, Any] = {}
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", query)
        if nums:
            slots["numbers"] = nums[:5]

        result = IntentResult(
            intent=root,
            confidence=conf,
            slots=slots,
            sub_intent=child,
            rationale=why,
        )
        logger.info(
            "意图识别 query_preview={} -> {} / {} conf={}",
            query[:100],
            root,
            child,
            conf,
        )
        return result

    def recognize_sync(self, query: str) -> IntentResult:
        """
        同步版意图识别（供非异步上下文或路由层直接调用）。

        当前实现为纯关键词规则匹配，无需异步 I/O。
        若未来替换为 LLM 分类器，此方法内部可改为 asyncio.run() 或保持同步调用。
        """
        import re

        root, child, conf, why = self._score_branch(query)
        slots: dict[str, Any] = {}
        nums = re.findall(r"[-+]?\d*\.\d+|\d+", query)
        if nums:
            slots["numbers"] = nums[:5]

        result = IntentResult(
            intent=root,
            confidence=conf,
            slots=slots,
            sub_intent=child,
            rationale=why,
        )
        logger.info(
            "意图识别 query_preview={} -> {} / {} conf={}",
            query[:100], root, child, conf,
        )
        return result

    async def clarify(self, query: str, intent_result: IntentResult) -> str:
        """置信度不足时生成澄清提示语。"""
        if intent_result.confidence >= self._threshold:
            return ""

        return (
            "我不太确定您的具体需求。"
            f"您是想了解「{intent_result.intent}」相关（当前置信度 {intent_result.confidence:.2f}）吗？"
            "请补充场景、对象或期望的输出格式（例如：只要结论 / 需要步骤）。"
        )


# ---------------------------------------------------------------------------
# IntentResult → IntentContext 映射
# ---------------------------------------------------------------------------

# 子意图 → 推荐工具白名单
_INTENT_TOOL_MAP: dict[str, list[str]] = {
    "知识问答": ["rag_search", "web_search"],  # 优先查知识库，网络兜底
    "闲聊": [],                            # 无需工具
    "搜索": ["web_search", "rag_search"],   # 网络+知识库
    "计算": ["calculator"],                 # 仅计算器
    "数据库": ["database_query"],           # 仅数据库查询
    "上传": ["rag_search"],                 # 文档相关查询，先查知识库
    "总结": ["rag_search"],                 # 总结需查知识库
}

# 子意图 → 推荐编排模式
_INTENT_MODE_MAP: dict[str, str] = {
    "知识问答": "react",
    "闲聊": "react",
    "搜索": "react",
    "计算": "react",
    "数据库": "plan_execute",          # 复杂查询适合先规划再执行
    "上传": "react",
    "总结": "react",
}


def intent_to_context(
    result: "IntentResult",
    all_tool_names: list[str] | None = None,
) -> "IntentContext":
    """
    将 IntentRecognizer 的识别结果转换为编排器可用的 IntentContext。

    映射逻辑：
    - 根据子意图选择工具白名单（缩小 Agent 的 tool 选择范围）
    - 根据子意图推荐编排模式（复杂任务用 plan_execute)
    - 低置信度时保留全部工具（不确定时不限制）

    :param result: 意图识别结果
    :param all_tool_names: 注册表中全部工具名列表，用于低置信度兜底
    :return: IntentContext(dataclass,可直接传入 AgentOrchestrator.run())
    """
    from app.core.agent.orchestrator import IntentContext

    sub = result.sub_intent or ""
    confidence = result.confidence

    # 高置信度：按意图限制工具和推荐模式
    if confidence >= 0.55:
        allowed = _INTENT_TOOL_MAP.get(sub)
        preferred_mode = _INTENT_MODE_MAP.get(sub)
    else:
        # 低置信度：不做限制，交给 Agent 自行判断
        allowed = None
        preferred_mode = None

    # allowed=None 表示不限制（Agent 使用全部工具）
    # allowed=[] 表示不使用任何工具（纯推理）
    return IntentContext(
        intent=result.intent,
        confidence=confidence,
        slots=result.slots,
        preferred_mode=preferred_mode,
        allowed_tools=allowed,
    )

