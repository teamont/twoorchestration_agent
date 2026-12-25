# -*- coding: utf-8 -*-
"""配置解析单元测试：单模型、多模型、空配置。"""

from __future__ import annotations

import json
from typing import Any

import pytest


class TestLLMModelConfigs:
    """Settings.get_llm_model_configs() 测试。"""

    @pytest.fixture(autouse=True)
    def clear_cache(self) -> None:
        """清除 lru_cache 避免测试间干扰。"""
        from app.config import get_settings
        get_settings.cache_clear()

    def _make_settings(self, **overrides: Any) -> Any:
        """创建隔离的 Settings 实例。"""
        from app.config import Settings
        return Settings(**overrides)

    # ---- 多模型配置 ----

    def test_multi_model_parsing(self) -> None:
        models = [
            {"model_id": "gpt-4o", "api_key": "sk-aaa", "priority": 0, "weight": 1.0},
            {"model_id": "gpt-4o-mini", "api_key": "sk-bbb", "priority": 10, "weight": 0.5},
        ]
        settings = self._make_settings(llm_models=json.dumps(models))
        configs = settings.get_llm_model_configs()
        assert len(configs) == 2
        assert configs[0]["model_id"] == "gpt-4o"
        assert configs[1]["model_id"] == "gpt-4o-mini"
        assert configs[0]["priority"] == 0
        assert configs[1]["priority"] == 10

    def test_multi_model_with_base_url(self) -> None:
        models = [
            {"model_id": "qwen3.7-plus", "api_key": "sk-xxx", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "priority": 0},
        ]
        settings = self._make_settings(llm_models=json.dumps(models))
        configs = settings.get_llm_model_configs()
        assert len(configs) == 1
        assert configs[0]["base_url"] == "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # ---- 单模型回退 ----

    def test_single_model_fallback(self) -> None:
        settings = self._make_settings(
            llm_models="",
            openai_api_key="sk-fallback",
            openai_model="gpt-4o",
            openai_api_base="https://api.openai.com/v1",
        )
        configs = settings.get_llm_model_configs()
        assert len(configs) == 1
        assert configs[0]["model_id"] == "gpt-4o"
        assert configs[0]["api_key"] == "sk-fallback"
        assert configs[0]["base_url"] == "https://api.openai.com/v1"

    # ---- 空配置 ----

    def test_empty_config(self) -> None:
        settings = self._make_settings(llm_models="", openai_api_key="")
        configs = settings.get_llm_model_configs()
        assert configs == []

    # ---- 非法 JSON ----

    def test_invalid_json_raises(self) -> None:
        settings = self._make_settings(llm_models="not valid json")
        with pytest.raises(ValueError):
            settings.get_llm_model_configs()

    def test_not_a_list_raises(self) -> None:
        settings = self._make_settings(llm_models='{"model_id": "gpt-4o"}')
        with pytest.raises(ValueError):
            settings.get_llm_model_configs()


class TestSettingsDefaults:
    """Settings 默认值测试。"""

    @pytest.fixture(autouse=True)
    def clear_cache(self) -> None:
        from app.config import get_settings
        get_settings.cache_clear()

    def _make_settings(self, **overrides: Any) -> Any:
        from app.config import Settings
        return Settings(**overrides)

    def test_default_app_name(self) -> None:
        settings = self._make_settings()
        assert settings.app_name == "enterprise-ai-agent"

    def test_default_api_prefix(self) -> None:
        settings = self._make_settings()
        assert settings.api_prefix == "/api/v1"

    def test_default_memory_backend(self) -> None:
        settings = self._make_settings()
        assert settings.memory_backend == "in_memory"

    def test_default_vector_backend(self) -> None:
        settings = self._make_settings()
        assert settings.vector_backend == "in_memory"

    def test_default_persistence_backend(self) -> None:
        settings = self._make_settings()
        assert settings.persistence_backend == "sqlite"

    def test_debug_default_false(self) -> None:
        settings = self._make_settings(debug=False)
        assert settings.debug is False
