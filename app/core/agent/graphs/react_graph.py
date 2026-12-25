# -*- coding: utf-8 -*-
"""
LangGraph ReAct Agent：用 StateGraph 取代手写 while 循环。

相比手写 ReActAgent 的优势：
- 可视化 DAG 执行图
- 内置状态管理与检查点
- 支持 Human-in-the-loop 中断
- 原生流式输出（astream_events）
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, TypedDict

from langgraph.graph import END, StateGraph
from loguru import logger

from app.core.agent.react_agent import (
    REACT_SYSTEM_PROMPT,
    _parse_react_step,
    build_react_user_prompt,
)

# ---------------------------------------------------------------------------
# 状态定义
# ---------------------------------------------------------------------------


class ReActState(TypedDict, total=False):
    """ReAct 图的状态。"""

    # 输入
    query: str
    session_id: str
    tool_names: List[str]
    extra_system: str
    memory_snippets: List[str]

    # 循环状态
    messages: List[Dict[str, str]]
    history_lines: List[str]
    steps: List[Dict[str, Any]]
    step_idx: int
    max_steps: int

    # 节点间传递（必须声明，否则 LangGraph 1.x 会丢弃）
    _parsed: Dict[str, Any]
    _raw: str
    _current_rec: Dict[str, Any]
    _action: str
    _action_input: Dict[str, Any]

    # 输出
    final_answer: str
    success: bool
    error: Optional[str]


# 节点名称常量
NODE_THINK = "think"
NODE_ACT = "act"
NODE_OBSERVE = "observe"
NODE_FINALIZE = "finalize"


class ReActGraph:
    """用 LangGraph StateGraph 实现 ReAct 循环。"""

    def __init__(
        self,
        llm: Any,  # 实现 acomplete(messages) -> str
        tool_invoker: Any,  # 实现 invoke(name, arguments) -> str
        memory: Any = None,  # 可选记忆
        max_steps: int = 10,
    ) -> None:
        self._llm = llm
        self._tools = tool_invoker
        self._memory = memory
        self.max_steps = max(1, max_steps)

    def build_graph(self) -> Any:
        """构建并编译 ReAct StateGraph。"""
        builder = StateGraph(ReActState)

        builder.add_node(NODE_THINK, self._think)
        builder.add_node(NODE_ACT, self._act)
        builder.add_node(NODE_OBSERVE, self._observe)
        builder.add_node(NODE_FINALIZE, self._finalize)

        builder.set_entry_point(NODE_THINK)

        # think → act (需要工具) 或 finalize (直接回答)
        builder.add_conditional_edges(
            NODE_THINK,
            self._route_after_think,
            {
                "act": NODE_ACT,
                "finalize": NODE_FINALIZE,
                "end": END,
            },
        )

        # act → observe
        builder.add_edge(NODE_ACT, NODE_OBSERVE)

        # observe → think (循环)
        builder.add_edge(NODE_OBSERVE, NODE_THINK)

        # finalize → END
        builder.add_edge(NODE_FINALIZE, END)

        return builder.compile()

    async def _think(self, state: ReActState) -> ReActState:
        """思考节点：调用 LLM 生成下一步 Thought/Action 或 Final Answer。"""
        step_idx = state.get("step_idx", 0)

        if step_idx >= state.get("max_steps", self.max_steps):
            state["error"] = f"已达到最大步数限制 ({state.get('max_steps', self.max_steps)})"
            state["success"] = False
            state["final_answer"] = ""
            return state

        tool_desc = self._tool_catalog_text(state.get("tool_names", []))
        history_block = "\n".join(state.get("history_lines", [])) or "（尚无）"
        user_prompt = build_react_user_prompt(state["query"], tool_desc, history_block)

        mem_block = "\n".join(f"- {s}" for s in state.get("memory_snippets", [])) or "（无）"

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": REACT_SYSTEM_PROMPT
                + ("\n\n" + state.get("extra_system", "") if state.get("extra_system") else "")
                + f"\n\n## 检索记忆摘要\n{mem_block}",
            },
            {"role": "user", "content": user_prompt},
        ]

        state["messages"] = messages

        try:
            raw = await self._llm.acomplete(messages, temperature=0.2)
        except Exception as e:
            state["error"] = f"LLM 调用失败: {e}"
            state["success"] = False
            return state

        parsed = _parse_react_step(raw)
        state["_parsed"] = parsed
        state["_raw"] = raw[:4000]

        return state

    def _route_after_think(self, state: ReActState) -> Literal["act", "finalize", "end"]:
        """条件边：判断下一步是 act / finalize / end。"""
        if state.get("error"):
            return "end"

        parsed = state.get("_parsed", {})
        if parsed.get("done") and parsed.get("final_answer"):
            return "finalize"

        if parsed.get("action"):
            return "act"

        # 无法继续（无 action 且无 final answer）
        state["error"] = parsed.get("parse_error") or "未解析到 Action 或 Final Answer"
        return "end"

    async def _act(self, state: ReActState) -> ReActState:
        """行动节点：解析并准备工具调用参数。"""
        parsed = state.get("_parsed", {})
        action = parsed.get("action", "")
        action_input = parsed.get("action_input", {})

        step_idx = state.get("step_idx", 0)
        rec: Dict[str, Any] = {
            "step": step_idx,
            "phase": "react",
            "raw_llm": state.get("_raw", ""),
            "parsed": {k: v for k, v in parsed.items() if k != "raw"},
            "action": action,
            "action_input": action_input,
        }

        state["_current_rec"] = rec
        state["_action"] = action
        state["_action_input"] = action_input

        return state

    async def _observe(self, state: ReActState) -> ReActState:
        """观察节点：执行工具调用并记录结果。"""
        action = state.get("_action", "")
        action_input = state.get("_action_input", {})
        tool_names = state.get("tool_names", [])
        rec = state.get("_current_rec", {})
        step_idx = state.get("step_idx", 0)

        if tool_names and action not in tool_names:
            obs = f"错误：工具 [{action}] 不在允许列表中。"
        else:
            try:
                obs = await self._tools.invoke(action, action_input or {})
            except Exception as e:
                obs = f"工具执行异常: {e}"
                logger.exception("工具调用失败")

        rec["observation"] = obs[:8000]
        steps = list(state.get("steps", []))
        steps.append(rec)
        state["steps"] = steps

        history_lines = list(state.get("history_lines", []))
        history_lines.append(
            f"Step {step_idx + 1}\n"
            f"Thought: {rec.get('parsed', {}).get('thought', '')}\n"
            f"Action: {action}\nObservation: {obs}\n"
        )
        state["history_lines"] = history_lines
        state["step_idx"] = step_idx + 1

        return state

    async def _finalize(self, state: ReActState) -> ReActState:
        """完成节点：输出最终答案并保存到记忆。"""
        parsed = state.get("_parsed", {})
        answer = str(parsed.get("final_answer", ""))

        rec = state.get("_current_rec", {})
        if not rec:
            rec = {
                "step": state.get("step_idx", 0),
                "phase": "react",
                "raw_llm": state.get("_raw", ""),
                "parsed": {k: v for k, v in parsed.items() if k != "raw"},
                "final": True,
            }
        else:
            rec["final"] = True

        steps = list(state.get("steps", []))
        steps.append(rec)
        state["steps"] = steps
        state["final_answer"] = answer
        state["success"] = True

        # 保存到记忆（与手写 ReActAgent 保持一致）
        if self._memory is not None:
            try:
                await self._memory.append_turn(
                    state.get("session_id", "default"),
                    "assistant",
                    answer,
                    metadata={"agent": "react_graph", "steps": len(steps)},
                )
            except Exception:
                logger.exception("LangGraph ReAct 记忆保存失败")

        return state

    def _tool_catalog_text(self, tool_names: Sequence[str]) -> str:
        lines = [f"- {name}" for name in tool_names]
        return "\n".join(lines) if lines else "（无外部工具，请直接 Final Answer）"
