"""Regression tests for blocking retrieval I/O isolation.

The fake repositories sleep synchronously. If capability code calls them on the
event-loop thread, two concurrent capabilities cannot overlap; after the P1 fix
their blocking calls should run in worker threads and overlap.
"""

import asyncio
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.capabilities.base import BaseCapability, CapabilityDescriptor
from src.retrieve.capabilities.lexical.bm25_search import BM25Search
from src.retrieve.capabilities.semantic.base_vector_search import BaseVectorSearch
from src.retrieve.pipeline.granularity_alignment import GranularityAligner
from src.retrieve.pipeline.parallel_recall import ParallelRecallExecutor
from src.retrieve.pipeline.types import RouteConfig
from src.retrieve.types.enums import SemanticTarget
from src.retrieve.types.query import LexicalQuery, MetadataFilter, SemanticQuery
from src.retrieve.types.result import RetrieveResult


class _BlockingRepo:
    scalar_output_fields = ["id"]

    def __init__(self, delay=0.12):
        self.delay = delay
        self.started = []
        self.finished = []

    def _block(self):
        self.started.append(time.monotonic())
        time.sleep(self.delay)
        self.finished.append(time.monotonic())
        return [[]]

    def search(self, **kwargs):
        return self._block()

    def search_sparse(self, **kwargs):
        return self._block()


class _ImmediateEmbedding:
    async def aembed(self, text):
        return [1.0, 0.0]


class _ImmediateSparseEmbedding:
    async def aembed_sparse(self, text):
        return {0: 1.0}


class _BlockingChunkRepo:
    def __init__(self, delay=0.12):
        self.delay = delay
        self.started = []
        self.finished = []

    def query_by_ids(self, ids, output_fields=None):
        self.started.append(time.monotonic())
        time.sleep(self.delay)
        self.finished.append(time.monotonic())
        return [
            {"id": chunk_id, "vector": [1.0, 0.0]}
            for chunk_id in ids
        ]


class _EmptyCapability:
    async def execute(self, **kwargs):
        return RetrieveResult(items=[], total_count=0)


class _BlockingRegistry:
    def __init__(self, delay=0.12):
        self.delay = delay
        self.started = []
        self.finished = []

    def has(self, name):
        return True

    def get(self, name):
        self.started.append(time.monotonic())
        time.sleep(self.delay)
        self.finished.append(time.monotonic())
        return _EmptyCapability()


class _TinyVectorSearch(BaseVectorSearch):
    def _build_result_items(self, hits):
        return []

    def describe(self):
        return CapabilityDescriptor(
            name="tiny",
            display_name="tiny",
            description="",
            input_schema={},
            output_type="chunk",
        )


def _overlap(started, finished):
    return max(started) < min(finished)


class AsyncRetrievalIOTest(unittest.IsolatedAsyncioTestCase):
    async def test_ac_perf_101_dense_milvus_search_does_not_block_event_loop(self):
        """AC-PERF-101: concurrent dense searches overlap instead of serializing on the loop."""
        repo = _BlockingRepo()
        cap1 = _TinyVectorSearch(repo, embedding_client=_ImmediateEmbedding())
        cap2 = _TinyVectorSearch(repo, embedding_client=_ImmediateEmbedding())

        await asyncio.gather(
            cap1.execute(query=SemanticQuery(
                target=SemanticTarget.CHUNK,
                query_text="查询一",
                top_k=1,
            )),
            cap2.execute(query=SemanticQuery(
                target=SemanticTarget.CHUNK,
                query_text="查询二",
                top_k=1,
            )),
        )

        self.assertEqual(len(repo.started), 2)
        self.assertTrue(
            _overlap(repo.started, repo.finished),
            f"dense searches did not overlap: started={repo.started}, finished={repo.finished}",
        )

    async def test_ac_perf_102_sparse_milvus_search_does_not_block_event_loop(self):
        """AC-PERF-102: concurrent sparse searches overlap instead of serializing on the loop."""
        repo = _BlockingRepo()

        def make_capability():
            cap = BM25Search.__new__(BM25Search)
            BaseCapability.__init__(cap)
            cap._repository = repo
            cap._sparse_client = _ImmediateSparseEmbedding()
            return cap

        await asyncio.gather(
            make_capability().execute(query=LexicalQuery(query_text="查询一", top_k=1)),
            make_capability().execute(query=LexicalQuery(query_text="查询二", top_k=1)),
        )

        self.assertEqual(len(repo.started), 2)
        self.assertTrue(
            _overlap(repo.started, repo.finished),
            f"sparse searches did not overlap: started={repo.started}, finished={repo.finished}",
        )

    async def test_ac_perf_103_alignment_milvus_query_does_not_block_event_loop(self):
        """AC-PERF-103: concurrent alignment vector lookups overlap instead of serializing."""
        repo = _BlockingChunkRepo()
        aligner = GranularityAligner()

        with patch.object(aligner._repositories, "get", return_value=repo):
            await asyncio.gather(
                aligner._inmemory_rerank_chunks(["c1", "c2"], [1.0, 0.0], 2),
                aligner._inmemory_rerank_chunks(["c3", "c4"], [1.0, 0.0], 2),
            )

        self.assertEqual(len(repo.started), 2)
        self.assertTrue(
            _overlap(repo.started, repo.finished),
            f"alignment queries did not overlap: started={repo.started}, finished={repo.finished}",
        )

    async def test_ac_perf_104_capability_initialization_does_not_block_event_loop(self):
        """AC-PERF-104: first-use capability/repository initialization overlaps across routes."""
        registry = _BlockingRegistry()

        rows = await ParallelRecallExecutor(registry).execute(
            [
                RouteConfig(route="exact_match", top_k=1),
                RouteConfig(route="boolean_search", top_k=1),
            ],
            "查询",
            MetadataFilter(),
        )

        self.assertEqual(len(rows), 2)
        self.assertTrue(
            all(row.initialization_time_ms >= 100 for row in rows),
            f"initialization timing missing or too small: {rows}",
        )
        self.assertEqual(len(registry.started), 2)
        self.assertTrue(
            _overlap(registry.started, registry.finished),
            "capability initialization did not overlap: "
            f"started={registry.started}, finished={registry.finished}",
        )


if __name__ == "__main__":
    unittest.main()
