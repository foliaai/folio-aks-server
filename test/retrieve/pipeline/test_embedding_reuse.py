"""Request-scoped dense embedding reuse tests.

These tests use only fakes. They pin the P1 performance contract:
same effective query text is embedded once per retrieval request, distinct
rewrites remain distinct, and alignment does not trigger a second embedding
when no section/summary drilldown needs in-memory vector ranking.
"""

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.pipeline.embedding_cache import RequestEmbeddingCache
from src.retrieve.pipeline.granularity_alignment import GranularityAligner
from src.retrieve.pipeline.parallel_recall import ParallelRecallExecutor
from src.retrieve.pipeline.types import RecallResult, RouteConfig, RoutePlan
from src.retrieve.types.query import MetadataFilter
from src.retrieve.types.result import ChunkItem, RetrieveResult
from src.service.knowledge.retrieve_service import RetrieveService


class _CountingEmbeddingClient:
    model_name = "test/embedding"
    dimension = 2

    def __init__(self):
        self.calls = []

    async def aembed(self, text):
        self.calls.append(text)
        if text == "rewrite":
            return [0.0, 1.0]
        return [1.0, 0.0]


class _VectorCapability:
    def __init__(self):
        self.seen_vectors = []

    async def execute(self, **kwargs):
        query = kwargs["query"]
        self.seen_vectors.append(query.query_vector)
        return RetrieveResult(items=[], total_count=0)


class _Registry:
    def __init__(self):
        self.capabilities = {}

    def has(self, name):
        return True

    def get(self, name):
        if name not in self.capabilities:
            self.capabilities[name] = _VectorCapability()
        return self.capabilities[name]


class RequestEmbeddingCacheTest(unittest.IsolatedAsyncioTestCase):
    async def test_ac_perf_006_cancelled_prefetch_can_retry(self):
        """AC-PERF-006: a cancelled producer must not poison later consumers."""
        class CancelOnce(_CountingEmbeddingClient):
            async def aembed(self, text):
                if not self.calls:
                    self.calls.append(text)
                    raise asyncio.CancelledError
                return await super().aembed(text)

        cache = RequestEmbeddingCache(CancelOnce())
        cache.prepare("query")
        with self.assertRaises(asyncio.CancelledError):
            await cache.get("query")
        self.assertEqual(await cache.get("query"), [1.0, 0.0])
        self.assertEqual(cache.stats().model_requests, 2)
        self.assertEqual(cache.stats().unique_texts, 1)

    async def test_ac_perf_001_same_effective_query_shares_one_inflight_embedding(self):
        """AC-PERF-001: concurrent identical query texts share one model request."""
        client = _CountingEmbeddingClient()
        cache = RequestEmbeddingCache(client)

        vectors = await asyncio.gather(*[cache.get("相同查询") for _ in range(3)])

        self.assertEqual(vectors, [[1.0, 0.0]] * 3)
        self.assertEqual(client.calls, ["相同查询"])
        stats = cache.stats()
        self.assertEqual(stats.model_requests, 1)
        self.assertEqual(stats.cache_hits, 2)

    async def test_ac_perf_001b_prepare_starts_one_inflight_embedding_without_waiting(self):
        """AC-PERF-001b: cache warmup can overlap embedding with capability initialization."""
        client = _CountingEmbeddingClient()
        cache = RequestEmbeddingCache(client)

        cache.prepare("相同查询")
        cache.prepare("相同查询")
        vectors = await asyncio.gather(*[cache.get("相同查询") for _ in range(2)])

        self.assertEqual(vectors, [[1.0, 0.0]] * 2)
        self.assertEqual(client.calls, ["相同查询"])

    async def test_ac_perf_002_recall_injects_shared_vector_for_duplicate_dense_routes(self):
        """AC-PERF-002: default duplicate dense routes receive the same request vector."""
        client = _CountingEmbeddingClient()
        cache = RequestEmbeddingCache(client)
        registry = _Registry()
        routes = [
            RouteConfig(route="chunk_dense", top_k=5),
            RouteConfig(route="enhanced_chunk_dense", top_k=5),
            RouteConfig(route="qa_dense", top_k=5),
        ]

        rows = await ParallelRecallExecutor(registry).execute(
            routes,
            "原始问题",
            MetadataFilter(),
            embedding_cache=cache,
        )

        self.assertEqual(len(rows), 3)
        self.assertEqual(client.calls, ["原始问题"])
        for capability in registry.capabilities.values():
            self.assertEqual(capability.seen_vectors, [[1.0, 0.0]])

    async def test_ac_perf_003_route_specific_rewrites_are_not_collapsed(self):
        """AC-PERF-003: route-specific effective query texts remain distinct cache keys."""
        client = _CountingEmbeddingClient()
        cache = RequestEmbeddingCache(client)
        registry = _Registry()
        routes = [
            RouteConfig(route="chunk_dense", top_k=5),
            RouteConfig(
                route="enhanced_chunk_dense",
                top_k=5,
                params={"query_text": "rewrite"},
            ),
        ]

        await ParallelRecallExecutor(registry).execute(
            routes,
            "原始问题",
            MetadataFilter(),
            embedding_cache=cache,
        )

        self.assertEqual(sorted(client.calls), ["rewrite", "原始问题"])
        self.assertEqual(
            registry.capabilities["chunk_dense"].seen_vectors,
            [[1.0, 0.0]],
        )
        self.assertEqual(
            registry.capabilities["enhanced_chunk_dense"].seen_vectors,
            [[0.0, 1.0]],
        )

    async def test_ac_perf_004_qa_only_alignment_does_not_embed_again(self):
        """AC-PERF-004: QA/chunk-only alignment never needs a second query embedding."""
        client = _CountingEmbeddingClient()
        cache = RequestEmbeddingCache(client)
        recall = RecallResult(
            route="qa_dense",
            items=[ChunkItem(
                chunk_id="qa:qa-1",
                score=0.5,
                metadata={
                    "_original_type": "qa",
                    "_qa_id": "qa-1",
                    "chunk_id": "chunk-1",
                },
            )],
            total_count=1,
        )

        aligned = await GranularityAligner().align(
            [recall],
            query_text="原始问题",
            embedding_cache=cache,
        )

        self.assertEqual(aligned[0].items[0].chunk_id, "chunk-1")
        self.assertEqual(client.calls, [])

    async def test_ac_perf_005b_shared_embedding_failure_falls_back_to_capability_embedding(self):
        """AC-PERF-005b: shared-cache failure must not disable every dense route."""
        class FailingEmbeddingClient(_CountingEmbeddingClient):
            async def aembed(self, text):
                raise RuntimeError("gateway transient failure")

        cache = RequestEmbeddingCache(FailingEmbeddingClient())
        registry = _Registry()

        rows = await ParallelRecallExecutor(registry).execute(
            [RouteConfig(route="chunk_dense", top_k=5)],
            "原始问题",
            MetadataFilter(),
            embedding_cache=cache,
        )

        self.assertEqual(len(rows), 1)
        self.assertEqual(registry.capabilities["chunk_dense"].seen_vectors, [None])

    async def test_ac_perf_005_pipeline_reuses_recall_embedding_for_alignment(self):
        """AC-PERF-005: a retrieval request does not pay a second dense embedding for alignment."""
        client = _CountingEmbeddingClient()

        class FakeExecutor:
            async def execute(self, *, routes, query_text, filters, embedding_cache=None):
                assert embedding_cache is not None
                await embedding_cache.get(query_text)
                return [RecallResult(
                    route="qa_dense",
                    items=[ChunkItem(
                        chunk_id="qa:qa-1",
                        score=0.5,
                        metadata={
                            "_original_type": "qa",
                            "_qa_id": "qa-1",
                            "chunk_id": "chunk-1",
                        },
                    )],
                    total_count=1,
                )]

        class FakeReranker:
            async def rerank(self, *, query, candidates, top_k):
                return [
                    ChunkItem(
                        chunk_id=c.chunk_id,
                        score=c.rrf_score,
                        document_id=c.document_id,
                        knowledge_base_id=c.knowledge_base_id,
                        metadata=c.metadata,
                    )
                    for c in candidates[:top_k]
                ]

        service = RetrieveService.__new__(RetrieveService)
        service._embedding_client = client
        service._qa_pin_enabled = False
        service._aligner = GranularityAligner()
        service._recall_executor = FakeExecutor()
        service._rerank_stage = FakeReranker()

        result = await service._execute_pipeline(
            route_plan=RoutePlan(route_plan=[RouteConfig(route="qa_dense", top_k=5)]),
            query_text="原始问题",
            filters=MetadataFilter(),
            top_k=5,
            enable_rerank=True,
        )

        self.assertEqual(client.calls, ["原始问题"])
        self.assertEqual(result.items[0].chunk_id, "chunk-1")
        self.assertIsNotNone(result.recall_stats.embedding_stats)
        self.assertEqual(result.recall_stats.embedding_stats.model_requests, 1)


if __name__ == "__main__":
    unittest.main()
