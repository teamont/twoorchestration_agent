# -*- coding: utf-8 -*-
"""Cross-Encoder 重排序模块。"""

from __future__ import annotations

import asyncio
from typing import Any

from loguru import logger

from app.models.schemas import RetrievalResult


class Reranker:
    """重排序器：使用 Cross-Encoder 对检索结果重新排序。

    默认使用 BAAI/bge-reranker-v2-m3（多语言，含中文优化），
    通过 sentence-transformers 的 CrossEncoder 加载。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str | None = None,
        local_files_only: bool = True,
    ) -> None:
        """
        :param model_name: sentence-transformers CrossEncoder 模型名或路径
        :param device: 如 cuda / cpu / mps，None 表示由库自动选择
        :param local_files_only: 仅使用本地缓存（默认 True）；
            模型不存在时自动回退为 False 尝试下载
        """
        self._model_name = model_name
        self._device = device
        self._local_files_only = local_files_only
        self._model: Any = None

    def _load_model(self) -> Any:
        """懒加载 CrossEncoder。

        策略：
        - local_files_only=True（默认/生产）：仅使用本地缓存，模型不存在时立即失败
          → 触发 reranker.rerank() 的降级路径，不阻塞请求
        - local_files_only=False：先尝试本地，失败后自动下载（开发用）
        """
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise RuntimeError("请安装 sentence-transformers 以使用 Reranker") from e

        kwargs: dict[str, Any] = {}
        if self._device:
            kwargs["device"] = self._device

        if self._local_files_only:
            # 生产模式：仅本地，无网络依赖，失败即降级
            kwargs["local_files_only"] = True
            self._model = CrossEncoder(self._model_name, **kwargs)
            return self._model

        # 开发模式：先本地，失败后下载
        for local_only in (True, False):
            kwargs["local_files_only"] = local_only
            try:
                self._model = CrossEncoder(self._model_name, **kwargs)
                return self._model
            except Exception:
                if not local_only:
                    raise
                logger.warning(
                    "Reranker 本地模型 {} 不存在，尝试自动下载...",
                    self._model_name,
                )

        raise RuntimeError(f"无法加载 Reranker 模型: {self._model_name}")

    async def rerank(
        self,
        query: str,
        documents: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:
        """对文档列表按与 query 相关性重排，返回 top_k。

        失败时降级为原始向量排序，不抛异常，保证 RAG 管道可用。
        """
        if not documents:
            return []
        if top_k <= 0:
            return []

        def _sync_predict() -> list[float]:
            model = self._load_model()
            pairs = [(query, d.content) for d in documents]
            raw = model.predict(pairs)
            if hasattr(raw, "tolist"):
                return list(raw.tolist())  # type: ignore[no-any-return]
            return list(raw)

        try:
            scores = await asyncio.to_thread(_sync_predict)
        except Exception as e:
            logger.warning(
                "CrossEncoder 重排失败，降级为原始向量排序: {}",
                e,
            )
            docs_sorted = sorted(documents, key=lambda d: d.score, reverse=True)
            return docs_sorted[:top_k]

        if len(scores) != len(documents):
            logger.warning("重排序分数数量与文档数量不一致，降级为原始排序")
            docs_sorted = sorted(documents, key=lambda d: d.score, reverse=True)
            return docs_sorted[:top_k]

        ranked = sorted(
            zip(documents, scores, strict=True),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        out: list[RetrievalResult] = []
        for doc, sc in ranked[:top_k]:
            new_doc = doc.model_copy(deep=True)
            new_doc.score = float(sc)
            new_doc.metadata = {**new_doc.metadata, "rerank_score": float(sc)}
            out.append(new_doc)
        return out
