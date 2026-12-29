"""P1-Vector-01/02: bound recall payloads without losing scope or evidence."""
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from pymilvus import DataType

from src.db.milvus.repositories.base_repository import BaseRepository
from src.db.mongodb.models.section_data import SectionData
from src.db.mongodb.repositories import section_data_repository
from src.retrieve.capabilities.lexical.bm25_search import BM25Search
from src.retrieve.capabilities.semantic.chunk_vector_search import ChunkVectorSearch
from src.retrieve.types.enums import SemanticTarget
from src.retrieve.types.query import LexicalQuery, MetadataFilter, SemanticQuery


class RecallProjectionTest(unittest.IsolatedAsyncioTestCase):
    async def test_dense_and_sparse_keep_scalar_fields_without_changing_repository_defaults(self):
        names = ["id", "knowledge_base_id", "document_id", "label_id"]
        fields = [SimpleNamespace(name=name, dtype=DataType.VARCHAR) for name in names]
        fields.extend([
            SimpleNamespace(name="vector", dtype=DataType.FLOAT_VECTOR),
            SimpleNamespace(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        ])
        entity = dict(zip(names, ["c1", "k1", "d1", "tag"]))
        hit = SimpleNamespace(id="c1", distance=0.8, score=0.8, entity=SimpleNamespace(to_dict=lambda: entity))
        search = Mock(return_value=[[hit]])
        repo = object.__new__(BaseRepository)
        repo._collection = SimpleNamespace(schema=SimpleNamespace(fields=fields), search=search)
        repo.schema = SimpleNamespace(get_index_params=lambda: {"metric_type": "COSINE"})
        filters = MetadataFilter(knowledge_base_ids=["k1"], document_ids=["d1"])
        dense = ChunkVectorSearch(repository=repo)
        sparse = BM25Search(repository=repo, sparse_embedding_client=AsyncMock(aembed_sparse=AsyncMock(return_value={1: 1.})))
        results = [
            await dense.execute(query=SemanticQuery(
                target=SemanticTarget.CHUNK, query_vector=[1.], filters=filters, top_k=7)),
            await sparse.execute(query=LexicalQuery(query_text="word", filters=filters, top_k=7)),
        ]
        for call, result in zip(search.call_args_list, results):
            self.assertEqual(call.kwargs["output_fields"], names)
            self.assertEqual(call.kwargs["expr"], filters.to_milvus_filter_expr())
            self.assertEqual(call.kwargs["limit"], 7)
            item = result.items[0]
            self.assertEqual((item.chunk_id, item.score, item.document_id, item.knowledge_base_id),
                             ("c1", 0.8, "d1", "k1"))
            self.assertEqual(item.metadata["label_id"], "tag")

        repo.search([[1.]], "vector")
        self.assertEqual(search.call_args.kwargs["output_fields"], ["*"])
        repo.search_sparse([{1: 1.}], output_fields=["id", "vector"])
        self.assertEqual(search.call_args.kwargs["output_fields"], ["id", "vector"])

    async def test_qa_multiple_matches_per_section_and_literal_ids(self):
        rows = [
            {"_id": "s1", "atomic_qa": [
                {"qa_id": "$q1", "answer": "a", "source_chunk_ids": ["a", "b"]},
                {"qa_id": "q2", "question": "b", "relevance": 0.9},
            ]},
            {"_id": "s2", "atomic_qa": [{"qa_id": "q3", "qa_type": "fact"}]},
        ]
        cursor = Mock(to_list=AsyncMock(return_value=rows))
        with patch.object(SectionData, "get_pymongo_collection") as collection:
            collection.return_value.find.return_value = cursor
            self.assertEqual(await section_data_repository.get_atomic_qa_by_qa_ids([]), {})
            collection.assert_not_called()
            ids = ["$q1", "q2", "q3", "missing"]
            result = await section_data_repository.get_atomic_qa_by_qa_ids(ids + ["q2"])
            query, projection = collection.return_value.find.call_args.args
            self.assertEqual(query, {"deleted": 0, "atomic_qa.qa_id": {"$in": ids}})
            self.assertEqual(projection["atomic_qa"]["$filter"]["cond"]["$in"][1], {"$literal": ids})
            self.assertEqual(result, {
                qa["qa_id"]: {**qa, "section_id": row["_id"]}
                for row in rows for qa in row["atomic_qa"]
            })
