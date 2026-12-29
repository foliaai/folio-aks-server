#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : embedding_cache.py
@Author  : caixiongjiang
@Date    : 2026/12/17
@Function:
    请求级稠密向量缓存：并发复用 in-flight Embedding 请求，避免同一路径内
    多个语义路由对同一有效查询文本重复向量化。
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

import asyncio
import time
from typing import List

from src.client.embedding import EmbeddingClient
from src.retrieve.pipeline.types import EmbeddingCacheStats

_Key = tuple[str, int, str]


class RequestEmbeddingCache:
    """单次检索请求内的稠密向量缓存。

    Key 包含模型名、维度与有效查询文本；不同路由重写后的 query_text
    不会被错误合并。失败的请求会从缓存中移除，允许后续调用重试。
    """

    def __init__(self, embedding_client: EmbeddingClient):
        self._client = embedding_client
        self._tasks: dict[_Key, asyncio.Task[List[float]]] = {}
        self._unique_keys: set[_Key] = set()
        self._model_requests = 0
        self._cache_hits = 0
        self._total_wait_ms = 0.0
        self._max_wait_ms = 0.0
        self._total_model_time_ms = 0.0
        self._max_model_time_ms = 0.0

    async def _embed(self, text: str) -> List[float]:
        started = time.perf_counter()
        try:
            return await self._client.aembed(text)
        finally:
            model_time_ms = (time.perf_counter() - started) * 1000
            self._total_model_time_ms += model_time_ms
            self._max_model_time_ms = max(self._max_model_time_ms, model_time_ms)

    def _key(self, text: str) -> _Key:
        return self._client.model_name, self._client.dimension or 0, text

    def _start(self, key: _Key) -> asyncio.Task[List[float]]:
        # 同一请求的任务都在同一事件循环上，查找至写入之间没有 await。
        task = asyncio.create_task(self._embed(key[2]))
        # 预取后若所有路由都初始化失败，可能没有消费者等待该任务。
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        self._tasks[key] = task
        self._unique_keys.add(key)
        self._model_requests += 1
        return task

    def prepare(self, text: str) -> None:
        key = self._key(text)
        if key not in self._tasks:
            self._start(key)

    async def get(self, text: str) -> List[float]:
        key = self._key(text)
        task = self._tasks.get(key)
        if task is None:
            task = self._start(key)
        else:
            self._cache_hits += 1

        started = time.perf_counter()
        try:
            return await asyncio.shield(task)
        finally:
            wait_ms = (time.perf_counter() - started) * 1000
            self._total_wait_ms += wait_ms
            self._max_wait_ms = max(self._max_wait_ms, wait_ms)
            if task.done() and (task.cancelled() or task.exception() is not None):
                if self._tasks.get(key) is task:
                    del self._tasks[key]

    def stats(self) -> EmbeddingCacheStats:
        return EmbeddingCacheStats(
            model_requests=self._model_requests,
            unique_texts=len(self._unique_keys),
            cache_hits=self._cache_hits,
            total_wait_ms=round(self._total_wait_ms, 3),
            max_wait_ms=round(self._max_wait_ms, 3),
            total_model_time_ms=round(self._total_model_time_ms, 3),
            max_model_time_ms=round(self._max_model_time_ms, 3),
        )
