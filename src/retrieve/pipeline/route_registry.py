#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : route_registry.py
@Author  : caixiongjiang
@Date    : 2026/04/03
@Function: 
    路由注册表 — route_name → Capability 实例的映射管理
@Modify History:
         
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
import threading
from typing import Callable, Dict, List, Optional, Type

from loguru import logger

from src.db.milvus.repositories import (
    AtomicQARepository, ChunkRepository, EnhancedChunkRepository,
    FileSummaryRepository, SectionRepository, SectionSummaryRepository,
)
from src.retrieve.capabilities.base import BaseCapability, CapabilityDescriptor
from src.retrieve.pipeline.milvus_repositories import MilvusRepositories


def _register_defaults(repos: MilvusRepositories) -> Dict[str, Callable[[], BaseCapability]]:
    """延迟加载所有内置路由的 Capability 类"""
    from src.retrieve.capabilities.semantic import (
        ChunkVectorSearch,
        EnhancedChunkVectorSearch,
        QAVectorSearch,
        SectionVectorSearch,
        SectionSummaryVectorSearch,
        FileSummaryVectorSearch,
    )
    from src.retrieve.capabilities.lexical import (
        BM25Search,
        BooleanSearch,
        ExactMatch,
    )

    return {
        "chunk_dense": lambda: ChunkVectorSearch(repository=repos.get(ChunkRepository)),
        "enhanced_chunk_dense": lambda: EnhancedChunkVectorSearch(
            repository=repos.get(EnhancedChunkRepository),
        ),
        "section_dense": lambda: SectionVectorSearch(repository=repos.get(SectionRepository)),
        "qa_dense": lambda: QAVectorSearch(repository=repos.get(AtomicQARepository)),
        "section_summary_dense": lambda: SectionSummaryVectorSearch(
            repository=repos.get(SectionSummaryRepository),
        ),
        "file_summary_dense": lambda: FileSummaryVectorSearch(
            repository=repos.get(FileSummaryRepository),
        ),
        "bm25_sparse": lambda: BM25Search(repository=repos.get(ChunkRepository)),
        "exact_match": ExactMatch,
        "boolean_search": BooleanSearch,
    }


class RouteRegistry:
    """路由注册表

    管理 route_name → Capability 实例的映射。
    Capability 实例延迟初始化，首次使用时创建。
    """

    def __init__(self) -> None:
        self.repositories = MilvusRepositories()
        self._definitions: Dict[str, Callable[[], BaseCapability]] = {}
        self._instances: Dict[str, BaseCapability] = {}
        self._route_locks: Dict[str, threading.Lock] = {}
        self._state_lock = threading.Lock()
        self._initialized = False

    def _ensure_defaults(self) -> None:
        if self._initialized:
            return
        with self._state_lock:
            if not self._initialized:
                self._definitions = _register_defaults(self.repositories)
                self._initialized = True

    def _route_lock(self, route_name: str) -> threading.Lock:
        with self._state_lock:
            if route_name not in self._route_locks:
                self._route_locks[route_name] = threading.Lock()
            return self._route_locks[route_name]

    def register(
        self, route_name: str, capability_cls: Type[BaseCapability],
    ) -> None:
        """注册（或覆盖）一条路由"""
        self._ensure_defaults()
        with self._state_lock:
            self._definitions[route_name] = capability_cls
            self._instances.pop(route_name, None)
        logger.debug(f"注册路由: {route_name} -> {capability_cls.__name__}")

    def unregister(self, route_name: str) -> None:
        """注销一条路由"""
        with self._state_lock:
            self._definitions.pop(route_name, None)
            self._instances.pop(route_name, None)

    def get(self, route_name: str) -> BaseCapability:
        """获取 Capability 实例（延迟初始化）"""
        self._ensure_defaults()

        with self._state_lock:
            existing = self._instances.get(route_name)
            factory = self._definitions.get(route_name)
        if existing is not None:
            return existing
        if factory is None:
            raise KeyError(f"未注册的路由: {route_name}")

        # 按路由加锁：同一路由首次初始化只创建一个实例，
        # 不同路由仍可并行初始化，避免首次请求串行加载集合。
        with self._route_lock(route_name):
            with self._state_lock:
                existing = self._instances.get(route_name)
            if existing is not None:
                return existing

            instance = factory()
            with self._state_lock:
                self._instances[route_name] = instance
            return instance

    def has(self, route_name: str) -> bool:
        self._ensure_defaults()
        return route_name in self._definitions

    def list_routes(self) -> List[str]:
        """返回所有已注册的路由名"""
        self._ensure_defaults()
        return list(self._definitions.keys())

    def list_descriptors(self) -> List[CapabilityDescriptor]:
        """返回所有路由的 CapabilityDescriptor（用于生成 LLM₁ prompt）"""
        self._ensure_defaults()
        descriptors: List[CapabilityDescriptor] = []
        for route_name in self._definitions:
            capability = self.get(route_name)
            desc = capability.describe()
            descriptors.append(desc)
        return descriptors

    def get_descriptor(self, route_name: str) -> Optional[CapabilityDescriptor]:
        if not self.has(route_name):
            return None
        return self.get(route_name).describe()
