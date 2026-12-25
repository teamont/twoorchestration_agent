# -*- coding: utf-8 -*-
"""API 请求与响应模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.models.enums import MessageRole


class ChatMessage(BaseModel):
    """单条对话消息。"""

    role: str = Field(description="角色：system | user | assistant")
    content: str = Field(description="文本内容")


class ChatRequest(BaseModel):
    """对话请求。"""

    messages: list[ChatMessage] = Field(min_length=1, description="OpenAI 风格消息列表")
    model: str | None = Field(default=None, description="优先使用的模型 ID")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1)
    conversation_id: str | None = Field(default=None, description="可选会话 ID")


class ChatResponse(BaseModel):
    """非流式对话响应。"""

    id: str = Field(description="响应 ID")
    model: str = Field(description="实际使用的模型")
    content: str = Field(description="助手回复正文")
    trace_id: str | None = Field(default=None, description="链路追踪 ID")
    usage: dict[str, Any] | None = Field(default=None, description="Token 用量")


class DocumentUploadResponse(BaseModel):
    """文档上传响应。"""

    document_id: str
    filename: str
    status: str
    chunk_count: int = 0
    message: str = "ok"


class DocumentInfo(BaseModel):
    """文档列表项。"""

    id: str
    filename: str
    mime_type: str | None = None
    status: str
    created_at: str | None = None


class DocumentUploadRequest(BaseModel):
    """文档上传附加元数据（可选）。"""

    tags: list[str] = Field(default_factory=list)


class Message(BaseModel):
    """对话消息（记忆/RAG 内部使用，含角色枚举）。"""

    role: MessageRole
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryItem(BaseModel):
    """长期记忆召回条目。"""

    id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryContext(BaseModel):
    """短期 + 长期记忆合并上下文。"""

    session_id: str
    short_term_messages: list[Message]
    long_term_items: list[MemoryItem]


class RetrievalResult(BaseModel):
    """检索单条结果。"""

    id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    source: str = "vector"


class Citation(BaseModel):
    """答案中的引用标注。"""

    index: int
    result_id: str
    snippet: str


class RAGResponse(BaseModel):
    """RAG 生成结果。"""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    raw_contexts: list[RetrievalResult] = Field(default_factory=list)
    model: str | None = None


# ---------------------------------------------------------------------------
# Agent 对话模型
# ---------------------------------------------------------------------------

class AgentChatRequest(ChatRequest):
    """Agent 编排对话请求：扩展 ChatRequest，增加编排模式与会话控制。"""

    mode: str = Field(
        default="react",
        description="编排模式: react | plan_execute",
    )
    session_id: str | None = Field(
        default=None,
        description="会话 ID，不传则由服务端生成",
    )
    enable_reflection: bool = Field(
        default=True,
        description="是否在生成答案后进行反思审查",
    )


class AgentStep(BaseModel):
    """Agent 执行步骤（简化展示）。"""

    step: int | None = Field(default=None)
    phase: str | None = Field(default=None)
    thought: str | None = Field(default=None)
    action: str | None = Field(default=None)
    action_input: dict[str, Any] | None = Field(default=None)
    observation: str | None = Field(default=None)


class ReflectionInfo(BaseModel):
    """反思审查信息（简化展示）。"""

    quality_score: int = 0
    is_complete: bool = False
    likely_hallucination: bool = False
    summary: str = ""


class AgentChatResponse(BaseModel):
    """Agent 编排对话响应。"""

    id: str = Field(description="响应 ID")
    answer: str = Field(description="助手最终回复")
    mode_used: str = Field(description="实际使用的编排模式")
    success: bool = Field(description="是否成功")
    trace_id: str = Field(description="链路追踪 ID")
    session_id: str = Field(description="会话 ID")
    steps: list[AgentStep] = Field(default_factory=list, description="执行步骤")
    reflection: ReflectionInfo | None = Field(default=None, description="反思审查")
    degraded: bool = Field(default=False, description="是否触发降级")
    error: str | None = Field(default=None, description="错误信息")
