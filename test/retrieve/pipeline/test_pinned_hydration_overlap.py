"""Pinned QA evidence hydration overlap tests (fakes only)."""

import asyncio
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.pipeline.granularity_alignment import GranularityAligner
from src.retrieve.pipeline.types import RecallResult, RouteConfig, RoutePlan
from src.retrieve.types.query import MetadataFilter
from src.retrieve.types.result import ChunkItem
from src.service.knowledge.retrieve_service import RetrieveService


class _EmbeddingClient:
    model_name = "test/embedding"
    dimension = 2

    async def aembed(self, text):
        return [1.0, 0.0]


class PinnedHydrationOverlapTest(unittest.IsolatedAsyncioTestCase):
    async def test_ac_perf_501_pinned_evidence_hydration_overlaps_rerank(self):
        """AC-PERF-501: independent pinned-evidence Mongo hydration overlaps reranker wait."""
        hydrate_started = []
        hydrate_finished = []
        rerank_started = []
        rerank_finished = []

        class FakeExecutor:
            async def execute(self, *, routes, query_text, filters, embedding_cache=None):
                return [
                    RecallResult(
                        route="qa_dense",
                        items=[ChunkItem(
                            chunk_id="qa:qa-1",
                            score=0.95,
                            metadata={
                                "_original_type": "qa",
                                "_qa_id": "qa-1",
                                "answer": "置顶答案",
                                "source_chunk_ids": ["pinned-chunk"],
                            },
                        )],
                        total_count=1,
                    ),
                    RecallResult(
                        route="chunk_dense",
                        items=[ChunkItem(chunk_id="other-chunk", score=0.5)],
                        total_count=1,
                    ),
                ]

        class FakeReranker:
            async def rerank(self, *, query, candidates, top_k):
                rerank_started.append(time.monotonic())
                await asyncio.sleep(0.1)
                rerank_finished.append(time.monotonic())
                return [
                    ChunkItem(chunk_id=c.chunk_id, score=c.rrf_score)
                    for c in candidates[:top_k]
                ]

        async def fake_hydrate(pinned):
            hydrate_started.append(time.monotonic())
            await asyncio.sleep(0.1)
            hydrate_finished.append(time.monotonic())
            return [ChunkItem(chunk_id="pinned-chunk", score=pinned.score)]

        service = RetrieveService.__new__(RetrieveService)
        service._embedding_client = _EmbeddingClient()
        service._qa_pin_enabled = True
        service._qa_pin_threshold = 0.9
        service._aligner = GranularityAligner()
        service._recall_executor = FakeExecutor()
        service._rerank_stage = FakeReranker()
        service._hydrate_pinned_evidence = fake_hydrate

        result = await service._execute_pipeline(
            route_plan=RoutePlan(route_plan=[
                RouteConfig(route="qa_dense", top_k=5),
                RouteConfig(route="chunk_dense", top_k=5),
            ]),
            query_text="查询",
            filters=MetadataFilter(),
            top_k=5,
            enable_rerank=True,
        )

        self.assertEqual(result.pinned_evidence[0].chunk_id, "pinned-chunk")
        self.assertEqual(len(hydrate_started), 1)
        self.assertEqual(len(rerank_started), 1)
        overlapped = (
            hydrate_started[0] < rerank_finished[0]
            and rerank_started[0] < hydrate_finished[0]
        )
        self.assertTrue(
            overlapped,
            "hydration and rerank did not overlap: "
            f"hydrate=({hydrate_started}, {hydrate_finished}), "
            f"rerank=({rerank_started}, {rerank_finished})",
        )


if __name__ == "__main__":
    unittest.main()
