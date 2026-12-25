# -*- coding: utf-8 -*-
"""嵌入服务：封装 sentence-transformers 模型，懒加载，线程池执行。"""

from __future__ import annotations

import asyncio
from typing import Sequence

import numpy as np
from loguru import logger


class EmbeddingService:
    """文本嵌入服务：将文本转为向量。"""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device: str | None = None,
    ) -> None:
        """
        :param model_name: sentence-transformers 模型名
            - paraphrase-multilingual-MiniLM-L12-v2: 多语言（含中文），384维（默认）
            - all-MiniLM-L6-v2: 英文，384维，轻量
            - BAAI/bge-small-zh-v1.5: 中文优化，512维
        :param device: cuda / cpu / mps，None 自动选择
        """
        self._model_name = model_name
        self._device = device
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        from sentence_transformers import SentenceTransformer
        logger.info("加载嵌入模型: {}", self._model_name)
        # local_files_only=True 避免每次启动都连接 HuggingFace Hub
        # 网络不通时会挂起数分钟，模型已缓存到本地则不需要联网
        self._model = SentenceTransformer(
            self._model_name,
            device=self._device,
            local_files_only=True,
        )
        return self._model

    @property
    def dim(self) -> int:
        model = self._load_model()
        try:
            return model.get_embedding_dimension()
        except AttributeError:
            return model.get_sentence_embedding_dimension()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """批量编码文本为向量。"""
        if not texts:
            return []

        import os
        def _run() -> np.ndarray:
            # 禁用 tokenizers 并行 + 使用单进程避免 gRPC fork 警告
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            model = self._load_model()
            return model.encode(
                list(texts),
                convert_to_numpy=True,
                show_progress_bar=False,
            )

        embeddings = await asyncio.to_thread(_run)
        return embeddings.tolist()

    async def embed_query(self, text: str) -> list[float]:
        """编码单个查询文本。"""
        results = await self.embed([text])
        return results[0]
