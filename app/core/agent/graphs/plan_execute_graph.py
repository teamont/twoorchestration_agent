# -*- coding: utf-8 -*-
"""
LangGraph Plan-Execute Agent：用 StateGraph 实现规划→执行→重规划循环。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Literal, Optional, Sequence, TypedDict

from langgraph.graph import END, StateGraph
from loguru import logger

from app.core.agent.planner import (
    PLAN_SYSTEM_PROMPT,
    REPLAN_SYSTEM_PROMPT,
    SubTask,
    _extract_json_object,
    _parse_subtasks,
)

# ---------------------------------------------------------------------------
# 状态定义
# ---------------------------------------------------------------------------


class PlanExecuteState(TypedDict, total=False):
    """Plan-Execute 图的状态。"""

    query: str
    session_id: str
    tool_names: List[str]

    # 规划阶段
    plan: List[Dict[str, Any]]
    current_task_idx: int
    max_replan_attempts: int
    replan_count: int

    # 执行阶段
    results: List[Dict[str, Any]]
    last_error: Optional[str]

    # 输出
    final_answer: str
    success: bool
    steps: List[Dict[str, Any]]


NODE_PLAN = "plan"
NODE_EXECUTE_TASK = "execute_task"
NODE_SUMMARIZE = "summarize"
NODE_REPLAN = "replan"


class PlanExecuteGraph:
    """LangGraph Plan-Execute：规划、执行、重规划。"""

    def __init__(
        self,
        llm: Any,
        tool_invoker: Any,
        memory: Any = None,
        max_replan_attempts: int = 2,
    ) -> None:
        self._llm = llm
        self._tools = tool_invoker
        self._memory = memory
        self.max_replan_attempts = max(0, max_replan_attempts)

    def build_graph(self) -> Any:
        """构建并编译 Plan-Execute StateGraph。"""
        builder = StateGraph(PlanExecuteState)

        builder.add_node(NODE_PLAN, self._plan)
        builder.add_node(NODE_EXECUTE_TASK, self._execute_task)
        builder.add_node(NODE_SUMMARIZE, self._summarize)
        builder.add_node(NODE_REPLAN, self._replan)

        builder.set_entry_point(NODE_PLAN)

        # plan → execute_task（有子任务）或 summarize（空计划）
        builder.add_conditional_edges(
            NODE_PLAN,
            self._route_after_plan,
            {
                "execute": NODE_EXECUTE_TASK,
                "summarize": NODE_SUMMARIZE,
                "end": END,
            },
        )

        # execute_task → execute_task（下一个）或 summarize（全部完成）或 replan（失败且可重试）
        builder.add_conditional_edges(
            NODE_EXECUTE_TASK,
            self._route_after_execute,
            {
                "next_task": NODE_EXECUTE_TASK,
                "summarize": NODE_SUMMARIZE,
                "replan": NODE_REPLAN,
                "end": END,
            },
        )

        # replan → execute_task（有新的子任务）或 summarize（放弃）
        builder.add_conditional_edges(
            NODE_REPLAN,
            self._route_after_replan,
            {
                "execute": NODE_EXECUTE_TASK,
                "summarize": NODE_SUMMARIZE,
                "end": END,
            },
        )

        builder.add_edge(NODE_SUMMARIZE, END)

        return builder.compile()

    async def _plan(self, state: PlanExecuteState) -> PlanExecuteState:
        """规划节点：生成子任务列表。"""
        messages: Sequence[Dict[str, str]] = [
            {"role": "system", "content": PLAN_SYSTEM_PROMPT},
            {"role": "user", "content": f"用户目标：\n{state['query']}\n\n请输出 JSON 计划。"},
        ]
        try:
            raw = await self._llm.acomplete(messages, temperature=0.3)
            data = _extract_json_object(raw)
            subtasks = _parse_subtasks(data)
        except Exception as e:
            logger.exception("LangGraph 规划失败")
            # 降级为单步推理任务
            subtasks = [
                SubTask(
                    id="fallback_1",
                    title="直接回答",
                    description=state["query"],
                    action_type="reasoning",
                )
            ]

        state["plan"] = [t.__dict__ if hasattr(t, "__dict__") else dict(t) for t in subtasks]
        state["current_task_idx"] = 0
        state["results"] = []
        state["replan_count"] = 0
        state["steps"] = []

        return state

    def _route_after_plan(
        self, state: PlanExecuteState,
    ) -> Literal["execute", "summarize", "end"]:
        plan = state.get("plan", [])
        if not plan:
            state["error"] = "计划为空"
            return "end"
        return "execute"

    async def _execute_task(self, state: PlanExecuteState) -> PlanExecuteState:
        """执行单个子任务节点。"""
        idx = state["current_task_idx"]
        plan = state.get("plan", [])
        if idx >= len(plan):
            return state

        task = plan[idx]
        allowed = set(state.get("tool_names", []))

        rec: Dict[str, Any] = {
            "subtask_id": task.get("id", f"t{idx}"),
            "title": task.get("title", ""),
            "action_type": task.get("action_type", "reasoning"),
        }

        try:
            if task.get("action_type") == "tool" and task.get("tool_name"):
                tool_name = task["tool_name"]
                if allowed and tool_name not in allowed:
                    raise RuntimeError(f"工具 {tool_name} 不在允许列表中")
                args = {"hint": task.get("tool_args_hint", ""), "user_query": state["query"]}
                obs = await self._tools.invoke(tool_name, args)
                rec["observation"] = obs[:8000]
                rec["status"] = "ok"
            else:
                ctx = json.dumps(state.get("results", []), ensure_ascii=False, indent=2)[:12000]
                msgs: Sequence[Dict[str, str]] = [
                    {
                        "role": "system",
                        "content": "你是执行专家。根据已有子任务结果，完成当前子任务描述，输出简洁结论。",
                    },
                    {
                        "role": "user",
                        "content": (
                            f"原始问题：{state['query']}\n"
                            f"当前子任务：{task.get('title', '')}\n"
                            f"详情：{task.get('description', '')}\n"
                            f"已有结果：\n{ctx}"
                        ),
                    },
                ]
                text = await self._llm.acomplete(msgs, temperature=0.3)
                rec["llm_output"] = text[:8000]
                rec["status"] = "ok"

            state["last_error"] = None
        except Exception as e:
            logger.exception("子任务执行失败: %s", task.get("id"))
            rec["status"] = "error"
            rec["error"] = str(e)
            state["last_error"] = str(e)

        results = list(state.get("results", []))
        results.append(rec)
        state["results"] = results

        steps = list(state.get("steps", []))
        steps.append({"phase": "execute", "record": rec})
        state["steps"] = steps

        state["current_task_idx"] = idx + 1
        return state

    def _route_after_execute(
        self, state: PlanExecuteState,
    ) -> Literal["next_task", "summarize", "replan", "end"]:
        plan = state.get("plan", [])
        idx = state["current_task_idx"]

        # 有错误且可重规划
        if state.get("last_error") and state.get("replan_count", 0) < state.get("max_replan_attempts", self.max_replan_attempts):
            return "replan"

        # 有错误但不可重试
        if state.get("last_error"):
            return "summarize"

        # 还有子任务未执行
        if idx < len(plan):
            return "next_task"

        # 全部完成
        return "summarize"

    async def _replan(self, state: PlanExecuteState) -> PlanExecuteState:
        """重规划节点。"""
        payload = {
            "previous_plan": state.get("plan", []),
            "results_so_far": state.get("results", []),
            "error": state.get("last_error"),
        }
        messages: Sequence[Dict[str, str]] = [
            {"role": "system", "content": REPLAN_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "上下文：\n"
                + json.dumps(payload, ensure_ascii=False, indent=2)[:16000]
                + "\n\n请输出修订后的 JSON 计划。",
            },
        ]
        try:
            raw = await self._llm.acomplete(messages, temperature=0.3)
            data = _extract_json_object(raw)
            new_plan = _parse_subtasks(data)
        except Exception as e:
            logger.exception("LangGraph 重规划失败")
            # 降级
            new_plan = [
                SubTask(
                    id="replan_fallback",
                    title="降级为单步推理",
                    description="基于已有结果直接整合",
                    action_type="reasoning",
                )
            ]

        if not new_plan:
            state["last_error"] = state.get("last_error") or "重规划后无子任务"
            state["success"] = False
            return state

        state["plan"] = [t.__dict__ if hasattr(t, "__dict__") else dict(t) for t in new_plan]
        state["current_task_idx"] = 0
        state["replan_count"] = state.get("replan_count", 0) + 1

        steps = list(state.get("steps", []))
        steps.append({
            "phase": "replan",
            "attempt": state["replan_count"],
            "new_plan": [t.id if hasattr(t, "id") else t.get("id") for t in new_plan],
        })
        state["steps"] = steps

        return state

    def _route_after_replan(
        self, state: PlanExecuteState,
    ) -> Literal["execute", "summarize", "end"]:
        if state.get("last_error") and state.get("success") is False:
            return "summarize"
        plan = state.get("plan", [])
        if plan:
            return "execute"
        return "summarize"

    async def _summarize(self, state: PlanExecuteState) -> PlanExecuteState:
        """汇总节点：基于所有子任务结果生成最终答案。"""
        results = state.get("results", [])
        try:
            summary_msgs: Sequence[Dict[str, str]] = [
                {
                    "role": "system",
                    "content": "你是总结助手。根据子任务执行记录，给出面向用户的完整最终答案。",
                },
                {
                    "role": "user",
                    "content": (
                        f"问题：{state['query']}\n"
                        f"执行记录：\n{json.dumps(results, ensure_ascii=False, indent=2)[:14000]}"
                    ),
                },
            ]
            final = await self._llm.acomplete(summary_msgs, temperature=0.2)
        except Exception as e:
            logger.exception("LangGraph 汇总失败")
            state["final_answer"] = ""
            state["success"] = False
            state["last_error"] = f"汇总阶段失败: {e}"
            return state

        state["final_answer"] = final.strip()
        state["success"] = True
        return state
