"""Internal-only timings: parallel routes, worker context and safe failure logs."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from loguru import logger
from pymilvus import DataType

from src.db.milvus.repositories.base_repository import BaseRepository
from src.retrieve.capabilities.semantic.chunk_vector_search import ChunkVectorSearch
from src.retrieve.pipeline.parallel_recall import ParallelRecallExecutor
from src.retrieve.pipeline.types import RouteConfig
from src.retrieve.types.query import MetadataFilter
from src.service.knowledge.dependency_probe import DependencyProbe
from src.utils.retrieval_trace import observe, stage, trace_pipeline


class RetrievalTraceTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.events = []

        def collect(message):
            line = message.record["message"]
            if line.startswith("retrieval_trace "):
                self.events.append(json.loads(line.split(" ", 1)[1]))

        self.addCleanup(logger.remove, logger.add(collect, level="INFO"))

    async def test_parallel_calls_and_worker_times_are_isolated(self):
        repo = object.__new__(BaseRepository)
        schema = SimpleNamespace(fields=[SimpleNamespace(name="id", dtype=DataType.VARCHAR)])
        repo._collection = SimpleNamespace(schema=schema, search=lambda **kw: [[]])
        repo.schema = SimpleNamespace(get_index_params=lambda: {"metric_type": "COSINE"})
        cap = ChunkVectorSearch(repository=repo)
        executor = ParallelRecallExecutor(SimpleNamespace(has=lambda _: True, get=lambda _: cap))

        async def run(k):
            with observe("search_knowledge_base", "sensitive-turn", f"secret-{k}"):
                return await executor.execute(
                    [RouteConfig(route="chunk_dense", top_k=n) for n in (k, k + 1)],
                    "private query", MetadataFilter(knowledge_base_id="private-kb"),
                )

        with patch.object(cap, "_ensure_query_vector", return_value=[0.1, 0.2]):
            results = await asyncio.gather(run(2), run(7))
        self.assertEqual([len(rows) for rows in results], [2, 2])
        self.assertEqual(len(self.events), 2)
        self.assertEqual(len({e["call"] for e in self.events}), 2)
        self.assertEqual(sorted(sorted(row["top_k"] for row in e["routes"]) for e in self.events),
                         [[2, 3], [7, 8]])
        for e in self.events:
            for row in e["routes"]:
                for key in ("worker_wait_ms", "milvus_rpc_ms", "format_ms", "embedding_ms"):
                    self.assertGreaterEqual(row[key], 0)
        self.assertNotRegex(json.dumps(self.events), "sensitive|secret|private")

    async def test_error_and_cancellation_do_not_leak_context(self):
        for exc in (RuntimeError("sensitive exception"), asyncio.CancelledError()):
            with self.assertRaises(type(exc)):
                with observe("pipeline"):
                    with stage("filter"):
                        raise exc
        with observe("pipeline"):
            pass
        self.assertEqual([e["status"] for e in self.events], ["error", "cancelled", "ok"])
        self.assertIn("filter_ms", self.events[0])
        self.assertNotIn("filter_ms", self.events[2])
        self.assertNotIn("sensitive", json.dumps(self.events))

    async def test_pipeline_in_mcp_logs_one_numeric_summary_not_the_response(self):
        response = SimpleNamespace(
            phase_timings=SimpleNamespace(recall_ms=120, rerank_ms=23, query="secret"),
            recall_stats=SimpleNamespace(embedding_stats=SimpleNamespace(
                model_requests=1, max_wait_ms=4, raw_text="secret")),
            items=["secret"],
        )

        @trace_pipeline
        async def retrieve():
            return response

        with observe("search_knowledge_base"):
            self.assertIs(await retrieve(), response)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.events[0]["phases"], {"recall_ms": 120, "rerank_ms": 23})
        self.assertEqual(self.events[0]["embedding"], {"model_requests": 1, "max_wait_ms": 4})
        self.assertNotIn("secret", json.dumps(self.events))

    async def test_dependency_sampling_is_nonblocking_and_rate_limited(self):
        gate = asyncio.Event()

        async def broken():
            raise RuntimeError("secret")

        probe = DependencyProbe()
        async with probe.enabled({"ready": gate.wait, "down": broken}):
            sample_id = probe.request()
            self.assertTrue(sample_id)
            self.assertEqual(sample_id, probe.request())
            gate.set()
            await probe.task
            self.assertEqual(sample_id, probe.request())
        self.assertIsNone(probe.request())
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.events[0]["sample"], sample_id)
        self.assertTrue(self.events[0]["down_failed"])
        self.assertIn("ready_ms", self.events[0])
        self.assertNotIn("secret", json.dumps(self.events))
