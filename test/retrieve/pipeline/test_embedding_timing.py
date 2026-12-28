"""Embedding/vectorization timing propagation tests."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.capabilities.semantic.base_vector_search import BaseVectorSearch
from src.retrieve.pipeline.parallel_recall import ParallelRecallExecutor
from src.retrieve.pipeline.types import RouteConfig
from src.retrieve.types.enums import SemanticTarget
from src.retrieve.types.query import MetadataFilter, SemanticQuery
from src.retrieve.capabilities.base import CapabilityDescriptor
from src.retrieve.types.result import RetrieveResult


class _FakeEmbedding:
    async def aembed(self, text):
        return [0.1, 0.2]


class _FakeRepo:
    scalar_output_fields = ["id"]

    def search(self, **kwargs):
        return [[]]


class _TinyVectorSearch(BaseVectorSearch):
    def _build_result_items(self, hits):
        return []

    def describe(self):
        return CapabilityDescriptor(name="tiny", display_name="tiny", description="", input_schema={}, output_type="chunk")


class EmbeddingTimingTest(unittest.IsolatedAsyncioTestCase):
    async def test_dense_capability_reports_embedding_time(self):
        capability = _TinyVectorSearch(_FakeRepo(), embedding_client=_FakeEmbedding())
        result = await capability.execute(query=SemanticQuery(
            target=SemanticTarget.CHUNK,
            query_text="查询",
            top_k=1,
        ))
        self.assertGreaterEqual(result.embedding_time_ms, 0.0)
        self.assertGreaterEqual(result.execution_time_ms, result.embedding_time_ms)

    async def test_parallel_recall_preserves_capability_embedding_time(self):
        class Capability:
            async def execute(self, **kwargs):
                return RetrieveResult(items=[], total_count=0, embedding_time_ms=12.5)

        class Registry:
            def has(self, name):
                return True

            def get(self, name):
                return Capability()

        rows = await ParallelRecallExecutor(Registry()).execute(
            [RouteConfig(route="chunk_dense", top_k=1)],
            "查询",
            MetadataFilter(),
        )
        self.assertEqual(rows[0].embedding_time_ms, 12.5)


if __name__ == "__main__":
    unittest.main()
