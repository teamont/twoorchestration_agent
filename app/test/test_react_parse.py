# -*- coding: utf-8 -*-
"""ReAct 解析单元测试：_parse_react_step() 各种输出格式。"""

from __future__ import annotations

import pytest

from app.core.agent.react_agent import _parse_react_step


class TestParseReactStep:
    """ReAct 步骤解析测试。"""

    # ---- Thought + Action ----

    def test_thought_and_action(self) -> None:
        text = (
            "Thought: 用户需要计算一个表达式，我应该使用 calculator 工具。\n"
            "Action: calculator\n"
            'Action Input: {"expression": "(15+27)*3"}'
        )
        parsed = _parse_react_step(text)
        assert parsed["thought"] == "用户需要计算一个表达式，我应该使用 calculator 工具。"
        assert parsed["action"] == "calculator"
        assert parsed["action_input"] == {"expression": "(15+27)*3"}
        assert not parsed.get("done")

    # ---- Final Answer ----

    def test_final_answer(self) -> None:
        text = (
            "Thought: 已经获得了计算结果。\n"
            "Final Answer: 计算结果为 126。"
        )
        parsed = _parse_react_step(text)
        assert parsed["done"] is True
        assert "126" in parsed["final_answer"]

    def test_final_answer_only(self) -> None:
        text = "Final Answer: 你好！有什么可以帮助你的吗？"
        parsed = _parse_react_step(text)
        assert parsed["done"] is True
        assert "你好" in parsed["final_answer"]

    def test_final_answer_multiline(self) -> None:
        text = (
            "Thought: 需要给用户一个详细的回答。\n"
            "Final Answer: 根据分析，结果如下：\n"
            "1. 销售额增长了25%\n"
            "2. 华东区表现最好"
        )
        parsed = _parse_react_step(text)
        assert parsed["done"] is True
        assert "销售额" in parsed["final_answer"]
        assert "华东区" in parsed["final_answer"]

    # ---- 无 Action（解析失败） ----

    def test_no_action_or_final(self) -> None:
        text = "这是一段没有格式的普通文本回复。"
        parsed = _parse_react_step(text)
        assert not parsed.get("done")
        assert not parsed.get("action")
        assert not parsed.get("final_answer")

    # ---- Case Insensitive ----

    def test_case_insensitive(self) -> None:
        text = (
            "thought: 需要搜索\n"
            "action: web_search\n"
            'action input: {"query": "AI news"}'
        )
        parsed = _parse_react_step(text)
        assert parsed["thought"] == "需要搜索"
        assert parsed["action"] == "web_search"

    # ---- JSON 解析失败 ----

    def test_invalid_json_action_input(self) -> None:
        text = (
            "Thought: 需要计算\n"
            "Action: calculator\n"
            "Action Input: {not valid json}"
        )
        parsed = _parse_react_step(text)
        assert parsed["action"] == "calculator"
        assert "parse_error" in parsed
        assert "JSON" in parsed["parse_error"]

    # ---- 无 Action Input ----

    def test_no_action_input(self) -> None:
        text = (
            "Thought: 不需要参数\n"
            "Action: get_time"
        )
        parsed = _parse_react_step(text)
        assert parsed["action"] == "get_time"
        assert parsed.get("action_input") is None

    # ---- 含换行的 Action Input ----

    def test_multiline_action_input(self) -> None:
        text = (
            "Thought: 需要查询数据库\n"
            "Action: database_query\n"
            'Action Input: {"sql": "SELECT * FROM users WHERE id = 1", "limit": 5}'
        )
        parsed = _parse_react_step(text)
        assert parsed["action"] == "database_query"
        assert parsed["action_input"]["sql"] == "SELECT * FROM users WHERE id = 1"
        assert parsed["action_input"]["limit"] == 5

    # ---- 边界：空字符串 ----

    def test_empty_text(self) -> None:
        parsed = _parse_react_step("")
        assert not parsed.get("done")
        assert not parsed.get("action")

    # ---- 边界：只有 Thought ----

    def test_thought_only(self) -> None:
        text = "Thought: 我不确定下一步应该做什么。"
        parsed = _parse_react_step(text)
        assert parsed["thought"] == "我不确定下一步应该做什么。"
        assert not parsed.get("action")
        assert not parsed.get("done")
