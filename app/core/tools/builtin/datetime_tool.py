# -*- coding: utf-8 -*-
"""日期时间工具：获取当前时间、日期计算等。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.core.tools.base import BaseTool, ToolParameter

# 中国时区（东八区）
_CST = timezone(timedelta(hours=8))


class DateTimeTool(BaseTool):
    """日期时间工具：获取当前时间、日期格式化、星期查询。"""

    name = "datetime"
    description = "获取当前日期时间、计算星期、时间差。适用场景：\"今天几号？\"、\"下周三是几号？\"。"

    def __init__(self) -> None:
        super().__init__()
        self.parameters = [
            ToolParameter(
                name="action",
                type="string",
                description="操作类型: now（当前时间）, weekday（查询星期）, days_from_now（N天后日期）",
                required=True,
            ),
            ToolParameter(
                name="days",
                type="integer",
                description="偏移天数（仅 days_from_now 需要），正数=未来，负数=过去",
                required=False,
            ),
            ToolParameter(
                name="date_str",
                type="string",
                description="日期字符串 YYYY-MM-DD（仅 weekday 需要）",
                required=False,
            ),
        ]

    _WEEKDAY_NAMES = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]

    async def execute(self, **kwargs: Any) -> str:
        action = str(kwargs.get("action", "now")).strip().lower()

        if action == "now":
            now = datetime.now(_CST)
            return (
                f"当前时间: {now.strftime('%Y年%m月%d日 %H:%M:%S')} "
                f"({self._WEEKDAY_NAMES[now.weekday()]}) "
                f"时区: UTC+8"
            )

        if action == "weekday":
            date_str = str(kwargs.get("date_str", ""))
            try:
                if date_str:
                    dt = datetime.strptime(date_str, "%Y-%m-%d").date()
                else:
                    dt = datetime.now(_CST).date()
                return f"{dt.strftime('%Y年%m月%d日')} 是 {self._WEEKDAY_NAMES[dt.weekday()]}"
            except ValueError as e:
                return f"日期解析错误: {e}。请使用 YYYY-MM-DD 格式。"

        if action == "days_from_now":
            days = int(kwargs.get("days", 0))
            target = datetime.now(_CST) + timedelta(days=days)
            return (
                f"{'未来' if days >= 0 else '过去'} {abs(days)} 天的日期是: "
                f"{target.strftime('%Y年%m月%d日')} ({self._WEEKDAY_NAMES[target.weekday()]})"
            )

        return f"不支持的操作: {action}。可用: now, weekday, days_from_now。"
