"""应用配置：基于 pydantic-settings，支持环境变量与 .env 文件。"""

from functools import lru_cache
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="enterprise-ai-agent", description="服务名称")
    app_env: str = Field(default="development", description="运行环境")
    debug: bool = Field(default=False, description="调试模式")
    api_prefix: str = Field(default="/api/v1", description="API 前缀")
    host: str = Field(default="0.0.0.0", description="监听地址")
    port: int = Field(default=8000, description="监听端口")

    # ---- 单模型配置（向后兼容） ----
    openai_api_key: str = Field(default="", description="OpenAI API Key")
    openai_api_base: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI 兼容 API Base",
    )
    openai_model: str = Field(default="gpt-4o-mini", description="默认对话模型")

    # ---- 多模型配置（JSON 数组） ----
    # 格式: [{"model_id":"gpt-4o","api_key":"sk-...","priority":0}, ...]
    # 若配置此项，则忽略 openai_api_key / openai_model 等单模型字段
    llm_models: str = Field(
        default="",
        description=(
            "多模型 JSON 配置，每项字段: "
            "model_id(必填), api_key(必填), base_url(可选), "
            "priority(可选,越小越优先), weight(可选,同优先级内权重,默认1.0), "
            "provider(可选,openai/azure/custom)"
        ),
    )

    memory_backend: str = Field(
        default="in_memory",
        description="记忆后端: in_memory (进程内) | redis (需Redis)",
    )
    persistence_backend: str = Field(
        default="sqlite",
        description="持久化后端: sqlite (默认，零配置) | postgresql (需PG)",
    )
    vector_backend: str = Field(
        default="in_memory",
        description="向量后端: in_memory (进程内) | milvus (持久化，需 pip install milvus)",
    )
    agent_backend: str = Field(
        default="native",
        description="Agent 后端: native (手写循环，默认) | langgraph (StateGraph)",
    )
    llm_cache_enabled: bool = Field(
        default=False,
        description="是否启用 LLM 语义缓存（需 Redis，同语义问题命中缓存直接返回）",
    )
    llm_cache_threshold: float = Field(
        default=0.92,
        description="语义缓存相似度阈值（0~1），越高越严格，命中率越低",
    )
    llm_cache_ttl: int = Field(
        default=1800,
        description="语义缓存 TTL（秒），默认 1800 = 30 分钟",
    )
    llm_cache_max_scan: int = Field(
        default=200,
        description="语义缓存检索时最多扫描条目数",
    )

    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/agent.db",
        description="SQLAlchemy 异步数据库 URL",
    )
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis URL")

    milvus_host: str = Field(default="localhost", description="Milvus 主机")
    milvus_port: int = Field(default=19530, description="Milvus 端口")
    milvus_user: str = Field(default="", description="Milvus 用户名")
    milvus_password: str = Field(default="", description="Milvus 密码")
    milvus_collection_name: str = Field(
        default="agent_knowledge",
        description="默认向量集合名",
    )

    log_level: str = Field(default="INFO", description="日志级别")

    def get_llm_model_configs(self) -> list[dict[str, Any]]:
        """
        解析多模型配置；若未配置 llm_models 则回退到单模型字段。

        Returns:
            list of dicts, each compatible with infrastructure.llm.ModelConfig
        """
        import json

        if self.llm_models.strip():
            try:
                configs = json.loads(self.llm_models)
                if not isinstance(configs, list):
                    raise ValueError("llm_models 必须是 JSON 数组")
                return configs
            except (json.JSONDecodeError, ValueError) as e:
                raise ValueError(f"llm_models 解析失败: {e}") from e

        # 回退：单模型
        if not self.openai_api_key:
            return []
        return [
            {
                "model_id": self.openai_model,
                "api_key": self.openai_api_key,
                "base_url": self.openai_api_base or None,
                "priority": 0,
                "weight": 1.0,
            }
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
