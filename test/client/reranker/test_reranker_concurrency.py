"""Async reranker batching concurrency tests (mocked LiteLLM, no network)."""

import asyncio
import sys
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.client.reranker import RerankerClient, create_reranker_client


class RerankerConcurrencyTest(unittest.IsolatedAsyncioTestCase):
    async def test_ac_perf_202_default_batches_keep_cross_batch_winners(self):
        """AC-PERF-202: 60 candidates split 32+28; a third batch waits for a slot."""
        sizes = []
        active = peak = 0

        async def score(*, documents, top_n, **kwargs):
            nonlocal active, peak
            self.assertEqual(top_n, len(documents))
            sizes.append(top_n)
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return {"results": [
                {"index": i, "score": int(doc) / 100}
                for i, doc in reversed(list(enumerate(documents)))
            ]}

        with patch.dict(sys.modules, {"litellm": types.SimpleNamespace(arerank=score)}):
            client = create_reranker_client()
            docs = [str(i) for i in range(65)]
            best = await client.arerank("query", docs[:60], top_k=2)
            self.assertEqual(sizes, [32, 28])
            self.assertEqual([(r.index, r.text) for r in best], [(59, "59"), (58, "58")])
            await client.arerank("query", docs, top_k=1)
            self.assertEqual(peak, 2)

    def test_ac_perf_203_invalid_batch_cannot_assign_scores_to_other_chunks(self):
        """AC-PERF-203: reject malformed local results before applying the offset."""
        valid = {"index": 0, "relevance_score": 0.8}
        for results in (
            [valid], [valid, valid], [valid, None], [valid, {"score": 1}],
            [valid, {"index": 1}], [valid, {"index": 1, "score": float("nan")}],
            [valid, {"index": 1, "score": float("inf")}],
            [valid, {"index": 1, "score": True}],
            *([valid, {"index": i, "score": 1}] for i in (-1, 2, 1.5, True, "1")),
        ):
            with self.subTest(results=results), self.assertRaises(ValueError):
                RerankerClient._parse({"results": results}, ["a", "b"], 32)

    async def test_ac_perf_201_async_batches_overlap_and_preserve_global_indexes(self):
        """AC-PERF-201: independent async rerank batches overlap and keep global indexes."""
        started = []
        finished = []

        async def fake_arerank(**kwargs):
            started.append(time.monotonic())
            await asyncio.sleep(0.05)
            finished.append(time.monotonic())
            documents = kwargs["documents"]
            return {
                "results": [
                    {"index": index, "relevance_score": 1.0 - index * 0.01}
                    for index in range(len(documents))
                ],
            }

        fake_litellm = types.SimpleNamespace(arerank=fake_arerank)
        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            client = create_reranker_client(custom_config={
                "model": "test/reranker",
                "batch_size": 1,
                "max_concurrent": 2,
            })
            results = await client.arerank(
                "查询",
                ["文档一", "文档二", "文档三", "文档四"],
                top_k=4,
            )

        self.assertEqual(len(started), 4)
        overlapped = any(
            started[left] < finished[right] and started[right] < finished[left]
            for left in range(len(started))
            for right in range(left + 1, len(started))
        )
        self.assertTrue(
            overlapped,
            f"rerank batches did not overlap: started={started}, finished={finished}",
        )
        self.assertEqual({item.index for item in results}, {0, 1, 2, 3})
        self.assertEqual(
            [item.score for item in results],
            sorted((item.score for item in results), reverse=True),
        )

    async def test_failed_batch_cancels_in_flight_batches(self):
        """A failed batch fails fast and cleans up other in-flight batch tasks."""
        cancelled = asyncio.Event()

        async def fake_arerank(**kwargs):
            if kwargs["documents"] == ["失败批次"]:
                await asyncio.sleep(0.01)
                raise RuntimeError("rerank batch failed")
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return {"results": []}

        fake_litellm = types.SimpleNamespace(arerank=fake_arerank)
        with patch.dict(sys.modules, {"litellm": fake_litellm}):
            client = create_reranker_client(custom_config={
                "model": "test/reranker",
                "batch_size": 1,
                "max_concurrent": 2,
            })
            started_at = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "rerank batch failed"):
                await client.arerank("查询", ["失败批次", "慢批次"], top_k=2)
            elapsed = time.monotonic() - started_at

        self.assertLess(elapsed, 1.0)
        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main()
