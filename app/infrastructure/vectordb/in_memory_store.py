# -*- coding: utf-8 -*-
"""进程内向量存储：基于 numpy 的余弦相似度检索，无需 Milvus。"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

import numpy as np
from loguru import logger


class InMemoryVectorStore:
    """进程内向量存储：支持插入、检索、删除。"""

    def __init__(self, dim: int = 768) -> None:
        self._dim = dim
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._metas: list[dict[str, Any]] = []

    # ---- CRUD ----

    def add(
        self,
        ids: list[str],
        texts: list[str],
        vectors: list[list[float]] | list[np.ndarray],
        metas: list[dict[str, Any]] | None = None,
    ) -> None:
        """批量插入。"""
        if metas is None:
            metas = [{}] * len(ids)

        for i, tid in enumerate(ids):
            vec = np.asarray(vectors[i], dtype=np.float32)
            # L2 归一化（余弦相似度）
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm

            self._ids.append(tid)
            self._texts.append(texts[i])
            self._vectors.append(vec)
            self._metas.append(metas[i])

        logger.info("VectorStore inserted {} docs, total={}", len(ids), len(self._ids))

    def search(
        self,
        query_vector: list[float] | np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """余弦相似度检索，返回 {id, text, score, meta}。"""
        if not self._vectors:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm

        # 矩阵乘法一次算出所有相似度
        mat = np.stack(self._vectors, axis=0)  # (N, dim)
        scores = np.dot(mat, q)  # (N,)  余弦相似度 ∈ [-1, 1]

        # Top-K
        if len(scores) <= top_k:
            top_indices = np.argsort(-scores)
        else:
            top_indices = np.argpartition(-scores, top_k)[:top_k]
            top_indices = top_indices[np.argsort(-scores[top_indices])]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            results.append({
                "id": self._ids[idx],
                "text": self._texts[idx],
                "score": float(scores[idx]),
                "meta": self._metas[idx],
            })

        return results[:top_k]

    def delete(self, ids: list[str]) -> int:
        """按 id 删除，返回实际删除数。"""
        to_remove = set(ids)
        keep_idx = [i for i, tid in enumerate(self._ids) if tid not in to_remove]
        removed = len(self._ids) - len(keep_idx)

        self._ids = [self._ids[i] for i in keep_idx]
        self._texts = [self._texts[i] for i in keep_idx]
        self._vectors = [self._vectors[i] for i in keep_idx]
        self._metas = [self._metas[i] for i in keep_idx]

        return removed

    @property
    def count(self) -> int:
        return len(self._ids)

    def clear(self) -> None:
        self._ids.clear()
        self._texts.clear()
        self._vectors.clear()
        self._metas.clear()
