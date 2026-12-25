# -*- coding: utf-8 -*-
"""Milvus Lite 向量存储：嵌入式运行，数据持久化到本地文件。"""

from __future__ import annotations

import time
from typing import Any

from loguru import logger
from pymilvus import MilvusClient


class MilvusVectorStore:
    """基于 Milvus Lite 的向量存储，无需 Docker，数据持久化到本地文件。"""

    def __init__(
        self,
        db_path: str = "./data/milvus.db",
        collection_name: str = "rag_documents",
        dim: int = 384,
    ) -> None:
        self._db_path = db_path
        self._collection = collection_name
        self._dim = dim
        self._client = MilvusClient(db_path)

        # 自动建集合
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self._client.has_collection(self._collection):
            return

        # 用 schema 定义 VARCHAR 主键（兼容字符串 ID）
        from pymilvus import DataType
        schema = self._client.create_schema(
            auto_id=False,
            enable_dynamic_field=False,
        )
        schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=256)
        schema.add_field(field_name="vector", datatype=DataType.FLOAT_VECTOR, dim=self._dim)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
        schema.add_field(field_name="meta", datatype=DataType.VARCHAR, max_length=16384)

        self._client.create_collection(
            collection_name=self._collection,
            schema=schema,
            metric_type="COSINE",
        )
        # FLAT 索引：精确搜索，无需训练，适合小规模数据
        index_params = self._client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="FLAT",
            metric_type="COSINE",
        )
        self._client.create_index(
            collection_name=self._collection,
            index_params=index_params,
        )
        logger.info("Milvus 集合 [{}] 已创建 dim={}", self._collection, self._dim)

    # ---- CRUD ----

    def add(
        self,
        ids: list[str],
        texts: list[str],
        vectors: list[list[float]],
        metas: list[dict[str, Any]] | None = None,
    ) -> None:
        """批量插入向量 + 文本 + 元数据。"""
        if metas is None:
            metas = [{}] * len(ids)

        rows = [
            {
                "id": ids[i],
                "vector": vectors[i],
                "text": texts[i],
                "meta": str(metas[i]),  # Milvus 不支持 dict，存 JSON 字符串
            }
            for i in range(len(ids))
        ]

        self._client.insert(collection_name=self._collection, data=rows)
        logger.info("Milvus inserted {} docs", len(ids))

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """向量相似度检索。"""
        self._client.load_collection(self._collection)

        results = self._client.search(
            collection_name=self._collection,
            data=[query_vector],
            limit=top_k,
            output_fields=["id", "text", "meta"],
        )

        if not results or not results[0]:
            return []

        out: list[dict[str, Any]] = []
        for hit in results[0]:
            entity = hit.get("entity", {})
            meta_raw = entity.get("meta", "{}")
            try:
                import json
                meta = json.loads(meta_raw.replace("'", '"')) if isinstance(meta_raw, str) else meta_raw
            except Exception:
                meta = {}

            out.append({
                "id": entity.get("id", ""),
                "text": entity.get("text", ""),
                "score": float(hit.get("distance", 0)),
                "meta": meta if isinstance(meta, dict) else {},
            })

        return out

    def delete(self, ids: list[str]) -> int:
        """按 id 批量删除。"""
        if not ids:
            return 0
        expr = "id in [" + ", ".join(f'"{i}"' for i in ids) + "]"
        self._client.delete(collection_name=self._collection, filter=expr)
        return len(ids)

    def drop(self) -> None:
        """删除整个集合（慎用）。"""
        self._client.drop_collection(self._collection)
        logger.warning("Milvus 集合 [{}] 已删除", self._collection)

    @property
    def count(self) -> int:
        try:
            stats = self._client.get_collection_stats(self._collection)
            return stats.get("row_count", 0)
        except Exception:
            return 0

    def clear(self) -> None:
        """清空集合（重建）。"""
        self._client.drop_collection(self._collection)
        self._ensure_collection()
