"""P0 fast-path tests for metadata-only homepage knowledge questions."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateTable

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_chat_service import (
    _content_chunks,
    _FakeChatMessageRepo,
    _FakeLLMClient,
    _Scripted,
    _tool_call_chunks,
)

from api.schemas.chat.turn import TurnRunRequest
from src.db.mysql.models.base.chunk_meta_info import ChunkMetaInfo
from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument
from src.db.mysql.models.base.section_document import SectionDocument
from src.db.mysql.models.business.knowledge_base import KnowledgeBase
from src.db.mysql.models.business.team_member import TeamMember
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem
from src.db.mysql.models.business.workspace_folder import WorkspaceFolder
from src.db.mysql.models.conversation.chat_session import ChatSession
from src.retrieve.pipeline.types import RetrieveResponse
from src.retrieve.types.result import ChunkItem
from src.service.chat.chat_service import ChatService
from src.service.chat.headless_turn_service import HeadlessTurnService
from src.service.chat.session_service import ChatSessionService


class CatalogFastPathTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=__import__("sqlalchemy.pool").pool.StaticPool,
        )
        self.addCleanup(engine.dispose)
        for model in (
            KnowledgeBase,
            TeamMember,
            WorkspaceFileSystem,
            ChatSession,
            ChunkMetaInfo,
            ChunkSectionDocument,
            SectionDocument,
        ):
            model.__table__.create(engine)
        with engine.begin() as conn:
            conn.execute(CreateTable(WorkspaceFolder.__table__))
        self.sessions = sessionmaker(engine, expire_on_commit=False)
        stack = self.enterContext(ExitStack())
        for module in (
            "service.chat.chat_service",
            "service.chat.session_service",
            "service.chat.chunk_enricher",
            "service.chat.tools.kit",
            "service.knowledge.catalog_service",
            "service.knowledge.kb_access",
        ):
            stack.enter_context(patch(
                f"src.{module}.get_mysql_manager",
                return_value=SimpleNamespace(get_session=self.sessions),
            ))

    def seed(self, *, with_file=True):
        with self.sessions.begin() as db:
            db.add(TeamMember(team_id="design", user_id="me"))
            db.add(KnowledgeBase(
                knowledge_base_id="team", knowledge_base_name="测试知识库",
                user_id="colleague", visibility="team", team_id="design",
            ))
            if with_file:
                db.add(WorkspaceFileSystem(
                    user_id="colleague", file_id="file-team",
                    file_name="0805Y1_1162650.pdf", file_size=97522,
                    file_suffix=".pdf", file_type="pdf", mime_type="application/pdf",
                    knowledge_base_id="team", knowledge_base_name="测试知识库",
                    document_id="doc-team", status=2,
                ))
                db.add(ChunkSectionDocument(
                    chunk_id="c-team", document_id="doc-team", knowledge_base_id="team",
                ))
                db.add(SectionDocument(
                    section_id="s-team", document_id="doc-team", knowledge_base_id="team",
                ))

    def build_turns(self, llm, retrieve):
        messages = _FakeChatMessageRepo()
        messages.soft_delete_by_session = AsyncMock(return_value=0)
        sessions = ChatSessionService(message_repo=messages)
        sessions.load_full_history = AsyncMock(return_value=[])
        chat = ChatService(
            session_service=sessions,
            retrieve_service=SimpleNamespace(retrieve=retrieve),
        )
        turns = HeadlessTurnService(chat_service=chat, session_service=sessions)
        return chat, turns, messages

    async def run_turn(self, request, llm, retrieve):
        chat, turns, _messages = self.build_turns(llm, retrieve)
        spec = __import__("src.service.chat.context.catalog", fromlist=["ModelContextSpec"]).ModelContextSpec(
            "fake-model", 128000, 8192, "test",
        )
        with (
            patch.object(chat, "_get_llm_client", return_value=llm),
            patch(
                "src.service.chat.context.catalog.ModelContextCatalog.resolve",
                return_value=spec,
            ),
            patch(
                "src.service.chat.chat_service.chat_message_repo",
                turns._chat._session_service._message_repo,
            ),
        ):
            return [frame async for frame in turns.run(request, "me")]

    async def catalog(self, query):
        llm = _FakeLLMClient([])
        frames = await self.run_turn(TurnRunRequest(
            query=query, inline_knowledge=True, strict=True, knowledge_base_ids=["team"],
        ), llm, AsyncMock())
        self.assertEqual(frames[-1][0], "result", frames)
        self.assertEqual(frames[-1][1]["answer_kind"], "catalog")
        self.assertEqual(llm.calls, [])
        return frames[-1][1]

    async def test_inline_copies_and_folders(self):
        """AC-A2/A4: preserve all selected file entries, not every copy of a document."""
        self.seed()
        with self.sessions.begin() as db:
            for fid, parent in [("inside", None), ("nested", "inside"), ("outside", None)]:
                db.add(WorkspaceFolder(
                    user_id="me", knowledge_base_id="team", folder_id=fid,
                    parent_folder_id=parent, folder_name=fid, full_path=f"/{fid}/",
                ))
            for fid in ("inside", "nested"):
                db.add(WorkspaceFileSystem(
                    user_id="me", knowledge_base_id="team", file_id=fid,
                    folder_id=fid, file_name=f"{fid}.pdf", file_size=10,
                    document_id="doc-team", status=3, file_suffix=".pdf", file_type="pdf",
                ))
        folder = "[@inside](kb://team/folder/inside) "
        for query, expected in [
            (folder + "有哪些文档？", {"inside", "nested"}),
            ("[@单份](kb://team/file/file-team) 有什么文件？", {"file-team"}),
            (folder + "[@库](kb://team) 有什么文件？", {"file-team", "inside", "nested"}),
            ("[@库](kb://team) 只列出处理失败的文件", {"inside", "nested"}),
        ]:
            with self.subTest(query=query):
                result = await self.catalog(query)
                self.assertEqual({c["file_id"] for c in result["citations"]}, expected)
                self.assertIn("去重后 1 篇文档", result["answer"])
        folders = await self.catalog(folder + "有哪些文件夹？")
        self.assertIn("nested", folders["answer"])
        self.assertNotIn("outside", folders["answer"])
        self.assertEqual(folders["citations"][0]["source_type"], "catalog_metadata")
        empty = await self.catalog("[@空](kb://team/folder/outside) 有什么文档？")
        self.assertIn("没有可见文件", empty["answer"])

    async def test_explicit_page_and_out_of_range(self):
        """AC-A3: page two does not replay the first page or hide the true total."""
        self.seed(with_file=False)
        with self.sessions.begin() as db:
            for i in range(21):
                db.add(WorkspaceFileSystem(
                    user_id="me", knowledge_base_id="team", file_id=f"f{i}",
                    file_name=f"AC {i}.pdf", file_size=1, document_id=f"d{i}",
                    file_suffix=".pdf", file_type="pdf", status=1,
                ))
        prefix = "[@团队](kb://team) "
        first = await self.catalog(prefix + "列出文件")
        second = await self.catalog(prefix + "列出第二页文件")
        self.assertEqual(len(second["citations"]), 1)
        self.assertNotIn(second["citations"][0]["file_id"], {c["file_id"] for c in first["citations"]})
        self.assertIn("21.", second["answer"])
        third = await self.catalog(prefix + "列出第3页文件")
        self.assertIn("21 个", third["answer"])
        self.assertNotIn("没有可见文件", third["answer"])
        lookup = await self.catalog(prefix + "有没有 AC 1.pdf？")
        self.assertEqual(lookup["citations"][0]["file_id"], "f1")

    async def test_pending_file_in_mixed_inline_folder(self):
        """AC-A2: a visible upload is a file even before it has a document ID."""
        self.seed()
        with self.sessions.begin() as db:
            db.add(WorkspaceFolder(
                user_id="me", knowledge_base_id="team", folder_id="mixed",
                folder_name="mixed", full_path="/mixed/",
            ))
            db.query(WorkspaceFileSystem).filter_by(file_id="file-team").update({"folder_id": "mixed"})
            db.add(WorkspaceFileSystem(
                user_id="me", knowledge_base_id="team", file_id="upload",
                folder_id="mixed", file_name="upload.pdf", file_size=10,
                document_id=None, status=0, file_suffix=".pdf", file_type="pdf",
            ))
        result = await self.catalog("[@混合](kb://team/folder/mixed) 有哪些文档？")
        self.assertIn("共有 2 个文件条目", result["answer"])
        self.assertIn("去重后 1 篇文档", result["answer"])
        pending = await self.catalog("[@上传](kb://team/file/upload) 只列出已上传的文件")
        self.assertEqual([c["file_id"] for c in pending["citations"]], ["upload"])

    async def test_inline_catalog_question_bypasses_llm_and_retrieval(self):
        """AC-ROUTE-010: a whole-library 'what documents' question is answered from metadata."""
        self.seed()
        llm = _FakeLLMClient([])
        retrieve = AsyncMock()
        frames = await self.run_turn(TurnRunRequest(
            query="[@测试知识库](kb://team) 有什么文档？",
            inline_knowledge=True,
            strict=True,
            knowledge_base_ids=["team"],
        ), llm, retrieve)

        self.assertEqual(frames[-1][0], "result", frames)
        result = frames[-1][1]
        self.assertIn("共有 1 个文件条目", result["answer"])
        self.assertIn("0805Y1_1162650.pdf", result["answer"])
        self.assertNotIn("[c", result["answer"])
        self.assertEqual(result.get("answer_kind"), "catalog")
        self.assertEqual(result["stats"]["rounds"], 0)
        self.assertNotIn("llm_round_ms", result["stats"])
        self.assertEqual(result["stats"]["tool_calls"], 0)
        self.assertEqual(llm.calls, [])
        retrieve.assert_not_awaited()
        citation = result["citations"][0]
        self.assertEqual(citation["file_id"], "file-team")
        self.assertEqual(citation["source_type"], "file_metadata")
        self.assertTrue(citation["chunk_id"].startswith("catalog:file:"))
        self.assertEqual(citation["knowledge_base_id"], "team")

    async def test_content_question_still_uses_agent_path(self):
        """AC-ROUTE-011: a content question is not weakened into a filename query."""
        self.seed()
        llm = _FakeLLMClient([
            _Scripted(_tool_call_chunks(
                tool_id="lookup", name="search_knowledge_base", args_str='{"query_text":"内容"}',
            )),
            _Scripted(_content_chunks("文档内容 [c1]")),
        ])
        retrieve = AsyncMock(return_value=RetrieveResponse(
            items=[ChunkItem(chunk_id="c-team", score=1, text="内容")],
        ))
        frames = await self.run_turn(TurnRunRequest(
            query="[@测试知识库](kb://team) 哪些文档支持 5V 供电？",
            inline_knowledge=True,
            strict=True,
            knowledge_base_ids=["team"],
        ), llm, retrieve)
        self.assertEqual(frames[-1][0], "result", frames)
        self.assertNotEqual(llm.calls, [])
        retrieve.assert_awaited()
        self.assertEqual(frames[-1][1]["citations"][0]["file_id"], "file-team")
        # AC-B2: the sum of streamed model rounds excludes intervening tools.
        stats = frames[-1][1]["stats"]
        self.assertEqual(set(stats["llm_round_ms"]), {"1", "2"})
        self.assertAlmostEqual(sum(stats["llm_round_ms"].values()), stats["llm_time_ms"])

    async def test_empty_catalog_is_answered_with_catalog_metadata_source(self):
        """AC-ROUTE-012: empty scoped catalogs produce an explicit empty answer, not retrieval."""
        self.seed(with_file=False)
        llm = _FakeLLMClient([])
        retrieve = AsyncMock()
        frames = await self.run_turn(TurnRunRequest(
            query="[@测试知识库](kb://team) 有什么文档？",
            inline_knowledge=True,
            strict=True,
            knowledge_base_ids=["team"],
        ), llm, retrieve)
        self.assertEqual(frames[-1][0], "result", frames)
        result = frames[-1][1]
        self.assertIn("没有可见文件", result["answer"])
        self.assertNotIn("[c", result["answer"])
        self.assertEqual(result.get("answer_kind"), "catalog")
        self.assertEqual(result["citations"][0]["source_type"], "catalog_metadata")
        self.assertEqual(llm.calls, [])
        retrieve.assert_not_awaited()

    async def test_catalog_aliases_continue_after_existing_history(self):
        """AC-ROUTE-013: catalog fast path must not renumber aliases already used in the session."""
        self.seed()
        llm = _FakeLLMClient([])
        retrieve = AsyncMock()
        chat, turns, _messages = self.build_turns(llm, retrieve)
        chat._session_service.load_alias_metadata = AsyncMock(return_value=[
            {"metadata": {"alias_additions": {"c1": "chunk-existing"}}}
        ])
        spec = __import__("src.service.chat.context.catalog", fromlist=["ModelContextSpec"]).ModelContextSpec(
            "fake-model", 128000, 8192, "test",
        )
        with (
            patch.object(chat, "_get_llm_client", return_value=llm),
            patch(
                "src.service.chat.context.catalog.ModelContextCatalog.resolve",
                return_value=spec,
            ),
            patch(
                "src.service.chat.chat_service.chat_message_repo",
                turns._chat._session_service._message_repo,
            ),
        ):
            frames = [frame async for frame in turns.run(TurnRunRequest(
                query="[@测试知识库](kb://team) 有什么文档？",
                inline_knowledge=True,
                strict=True,
                knowledge_base_ids=["team"],
            ), "me")]
        self.assertEqual(frames[-1][0], "result", frames)
        result = frames[-1][1]
        self.assertNotIn("[c", result["answer"])
        self.assertEqual(result["citations"][0]["alias"], "c2")


if __name__ == "__main__":
    unittest.main()
