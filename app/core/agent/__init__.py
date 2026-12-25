# -*- coding: utf-8 -*-
"""Agent 编排核心模块：编排器、ReAct、规划、反思、适配器与依赖注入。"""

from .adapters import (
    ConfigAdapter,
    MemoryManagerAdapter,
    ModelRouterAdapter,
    ToolRegistryAdapter,
    TracerAdapter,
)
from .orchestrator import AgentOrchestrator, AgentResponse, IntentContext
from .planner import PlannerAgent, SubTask
from .react_agent import AgentResult, ReActAgent
from .reflection import ReflectionAgent, ReflectionReport
from .wiring import build_model_router, build_orchestrator

__all__ = [
    "AgentOrchestrator",
    "AgentResponse",
    "IntentContext",
    "AgentResult",
    "ReActAgent",
    "PlannerAgent",
    "SubTask",
    "ReflectionAgent",
    "ReflectionReport",
    "ConfigAdapter",
    "MemoryManagerAdapter",
    "ModelRouterAdapter",
    "ToolRegistryAdapter",
    "TracerAdapter",
    "build_model_router",
    "build_orchestrator",
]
