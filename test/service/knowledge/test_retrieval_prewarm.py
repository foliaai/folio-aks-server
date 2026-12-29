#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""检索默认路由启动预热测试。"""
import asyncio
import sys
import threading
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.db.milvus.repositories import BaseRepository, ChunkRepository
from src.service.knowledge.retrieve_service import RetrieveService


class TestRetrievalPrewarm(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.initializations = []
        self.enterContext(patch("src.db.milvus.repositories.base_repository.get_milvus_manager"))
        self.enterContext(patch(
            "src.retrieve.capabilities.lexical.bm25_search.create_sparse_embedding_client",
        ))
        self.enterContext(patch.object(
            BaseRepository, "_ensure_collection", autospec=True,
            side_effect=lambda repo: self.initializations.append(
                (repo.collection_name, threading.get_ident())
            ),
        ))

    async def test_ac_perf_601_startup_reuses_collections_without_search(self):
        service = RetrieveService()
        with (
            patch("src.service.knowledge.retrieve_service.create_embedding_client") as create,
            patch.object(BaseRepository, "search") as search,
            patch.object(BaseRepository, "search_sparse") as sparse,
        ):
            self.assertEqual(await service.prewarm(), [])
            create.assert_called_once()
            create.return_value.aembed.assert_not_called()
            search.assert_not_called()
            sparse.assert_not_called()
        registry = service._registry
        self.assertEqual(set(registry._instances), {
            "chunk_dense", "enhanced_chunk_dense", "bm25_sparse", "qa_dense",
        })
        self.assertIs(
            registry.get("chunk_dense")._repository,
            registry.get("bm25_sparse")._repository,
        )
        for name in ("section_dense", "section_summary_dense", "file_summary_dense"):
            await asyncio.to_thread(registry.get, name)
        counts = Counter(name for name, _ in self.initializations)
        self.assertEqual(len(counts), 8)
        self.assertEqual(counts.total(), 8)
        self.assertNotIn(threading.get_ident(), [tid for _, tid in self.initializations])

    async def test_ac_perf_602_concurrent_cold_drilldowns_share_worker_initialization(self):
        service = RetrieveService()
        with patch.object(ChunkRepository, "query_by_ids", return_value=[
            {"id": "a", "vector": [0, 1]}, {"id": "b", "vector": [1, 0]},
        ]):
            results = await asyncio.gather(*(
                service._aligner._inmemory_rerank_chunks(["a", "b"], [1, 0], 1)
                for _ in range(3)
            ))
        self.assertEqual(results, [["b"]] * 3)
        self.assertEqual(len(self.initializations), 1)
        self.assertNotEqual(self.initializations[0][1], threading.get_ident())

    async def test_ac_perf_603_partial_failure_reported_and_retryable(self):
        service = RetrieveService(embedding_client=Mock())
        with patch.object(ChunkRepository, "_ensure_collection", side_effect=RuntimeError("offline")):
            self.assertEqual(await service.prewarm(), ["chunk_dense", "bm25_sparse"])
        self.assertEqual(await service.prewarm(), [])
        self.assertEqual(len(self.initializations), 8)

    async def test_ac_perf_604_collection_initialization_has_bounded_parallelism(self):
        service = RetrieveService(embedding_client=Mock())
        active = peak = 0
        lock = threading.Lock()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        started = asyncio.Event()

        def initialize():
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                if active == 4:
                    loop.call_soon_threadsafe(started.set)
            release.wait(timeout=2)
            with lock:
                active -= 1

        with patch.object(BaseRepository, "_ensure_collection", side_effect=initialize):
            task = asyncio.create_task(service.prewarm())
            try:
                await asyncio.wait_for(started.wait(), timeout=1)
            finally:
                release.set()
                await task
        self.assertEqual(peak, 4)


if __name__ == "__main__":
    unittest.main()
