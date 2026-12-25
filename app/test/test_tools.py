# -*- coding: utf-8 -*-
"""内置工具单元测试：CalculatorTool, DateTimeTool, WebSearchTool。"""

from __future__ import annotations

import pytest

from app.core.tools.builtin.calculator import CalculatorTool
from app.core.tools.builtin.datetime_tool import DateTimeTool


# ---------------------------------------------------------------------------
# CalculatorTool
# ---------------------------------------------------------------------------

class TestCalculatorTool:
    """计算器工具测试（仅支持 + - * / ** % 和括号）。"""

    @pytest.fixture
    def tool(self) -> CalculatorTool:
        return CalculatorTool()

    def test_name_and_description(self, tool: CalculatorTool) -> None:
        assert tool.name == "calculator"
        assert "计算" in tool.description or "算" in tool.description

    @pytest.mark.asyncio
    async def test_basic_addition(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="1 + 1")
        assert "2" in result or "2.0" in result

    @pytest.mark.asyncio
    async def test_complex_expression(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="(15 + 27) * 3")
        assert "126" in result or "126.0" in result

    @pytest.mark.asyncio
    async def test_power(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="2 ** 10")
        assert "1024" in result or "1024.0" in result

    @pytest.mark.asyncio
    async def test_division(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="10 / 3")
        val = float(result)
        assert 3.33 <= val <= 3.34

    @pytest.mark.asyncio
    async def test_modulo(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="17 % 5")
        assert "2" in result or "2.0" in result

    @pytest.mark.asyncio
    async def test_unary_negative(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="-5 + 3")
        assert "-2" in result or "-2.0" in result

    @pytest.mark.asyncio
    async def test_negative_result(self, tool: CalculatorTool) -> None:
        result = await tool.execute(expression="3 - 10")
        val = float(result)
        assert val == pytest.approx(-7.0)

    def test_invalid_expression_raises(self, tool: CalculatorTool) -> None:
        """import os 等危险语句应直接抛出异常。"""
        with pytest.raises(ValueError):
            import asyncio
            asyncio.run(tool.execute(expression="import os"))

    def test_empty_expression_raises(self, tool: CalculatorTool) -> None:
        with pytest.raises(ValueError):
            import asyncio
            asyncio.run(tool.execute(expression=""))

    def test_unsupported_function_raises(self, tool: CalculatorTool) -> None:
        """sqrt/sin 等函数不在白名单中，应抛出异常。"""
        with pytest.raises(ValueError):
            import asyncio
            asyncio.run(tool.execute(expression="sqrt(16)"))


# ---------------------------------------------------------------------------
# DateTimeTool
# ---------------------------------------------------------------------------

class TestDateTimeTool:
    """日期时间工具测试。"""

    @pytest.fixture
    def tool(self) -> DateTimeTool:
        return DateTimeTool()

    def test_name(self, tool: DateTimeTool) -> None:
        assert tool.name == "datetime"

    @pytest.mark.asyncio
    async def test_current_time(self, tool: DateTimeTool) -> None:
        result = await tool.execute(action="now")
        assert len(result) > 0
        assert any(c.isdigit() for c in result)

    @pytest.mark.asyncio
    async def test_weekday(self, tool: DateTimeTool) -> None:
        result = await tool.execute(action="weekday")
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_date_calc_future(self, tool: DateTimeTool) -> None:
        result = await tool.execute(action="date_add", days="7")
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_date_calc_past(self, tool: DateTimeTool) -> None:
        result = await tool.execute(action="date_add", days="-30")
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_invalid_action(self, tool: DateTimeTool) -> None:
        result = await tool.execute(action="invalid_action")
        assert "不支持" in result or "error" in result.lower()
