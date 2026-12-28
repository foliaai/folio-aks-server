"""Summary drilldown metadata-query batching tests (fakes only)."""

import asyncio
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.retrieve.pipeline.granularity_alignment import GranularityAligner
from src.retrieve.types.result import ChunkItem


class _Section:
    def __init__(self, section_id):
        self.section_id = section_id


class _Relation:
    def __init__(self, section_id, chunk_id):
        self.section_id = section_id
        self.chunk_id = chunk_id


class _Session:
    def __enter__(self):
        return object()

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


class _Manager:
    def get_session(self):
        return _Session()


class _SectionRepo:
    def get_by_document_id(self, session, document_id):
        return [_Section("s1"), _Section("s2")]


class _ChunkRepo:
    def __init__(self):
        self.batch_calls = []
        self.single_calls = []

    def get_by_section_ids(self, session, section_ids):
        self.batch_calls.append(list(section_ids))
        return [
            _Relation("s2", "chunk-2"),
            _Relation("s1", "chunk-1"),
        ]

    def get_by_section_id(self, session, section_id):
        self.single_calls.append(section_id)
        return [_Relation(section_id, f"chunk-{section_id}")]


class SummaryDrilldownBatchingTest(unittest.IsolatedAsyncioTestCase):
    async def test_ac_perf_401_summary_drilldown_batches_chunk_relation_lookup(self):
        """AC-PERF-401: summary drilldown uses one chunk-relation query for selected sections."""
        chunk_repo = _ChunkRepo()
        section_module = types.ModuleType("src.db.mysql.repositories.base.section_document_repo")
        section_module.SectionDocumentRepository = lambda: _SectionRepo()
        chunk_module = types.ModuleType("src.db.mysql.repositories.base.chunk_section_document_repo")
        chunk_module.ChunkSectionDocumentRepository = lambda: chunk_repo
        factory_module = types.ModuleType("src.db.mysql.connection.factory")
        factory_module.get_mysql_manager = lambda: _Manager()

        with patch.dict(sys.modules, {
            "src.db.mysql.repositories.base.section_document_repo": section_module,
            "src.db.mysql.repositories.base.chunk_section_document_repo": chunk_module,
            "src.db.mysql.connection.factory": factory_module,
        }):
            items = await GranularityAligner()._drilldown_summary(
                ChunkItem(chunk_id="summary:sum-1", score=1.0, document_id="doc-1"),
                None,
            )

        self.assertEqual([item.chunk_id for item in items], ["chunk-1", "chunk-2"])
        self.assertEqual(chunk_repo.batch_calls, [["s1", "s2"]])
        self.assertEqual(chunk_repo.single_calls, [])


if __name__ == "__main__":
    unittest.main()
