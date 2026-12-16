"""P0: exercise the real SQL scope, search tools, citation and preview paths offline."""

import sys
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, main
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from sqlalchemy import create_engine, event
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

from api.routers.knowledge.file import get_file_preview
from api.schemas.chat.turn import TurnRunRequest
from src.db.mysql.models.base.chunk_meta_info import ChunkMetaInfo
from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument
from src.db.mysql.models.base.section_document import SectionDocument
from src.db.mysql.models.business.knowledge_base import KnowledgeBase
from src.db.mysql.models.business.team_member import TeamMember
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem
from src.db.mysql.models.business.workspace_folder import WorkspaceFolder
from src.db.mysql.models.conversation.chat_session import ChatSession
from src.retrieve.capabilities.lexical._filter_helper import (
    resolve_chunk_ids_from_filters,
)
from src.retrieve.types.query import MetadataFilter
from src.retrieve.types.result import ChunkItem
from src.service.chat.chat_service import ChatService
from src.service.chat.chunk_enricher import TurnEnrichCache
from src.service.chat.context.catalog import ModelContextCatalog, ModelContextSpec
from src.service.chat.headless_turn_service import HeadlessTurnService
from src.service.chat.session_service import ChatSessionService
from src.service.chat.tools import KnowledgeNavToolKit
from src.service.chat.tools.handlers import grep_chunks
from src.service.knowledge import tombstone
from src.service.knowledge.kb_access import build_kb_scoped_filter
from src.service.knowledge.inline_scope import resolve_inline_scope, search_assets


class KnowledgeScopeTest(IsolatedAsyncioTestCase):
    def setUp(self):
        engine = create_engine("sqlite://")
        self.addCleanup(engine.dispose)
        for model in (
            KnowledgeBase,
            TeamMember,
            WorkspaceFileSystem,
            ChatSession,
            ChunkSectionDocument,
            ChunkMetaInfo,
            SectionDocument,
        ):
            model.__table__.create(engine)
        # SQLite index names are global; files and folders share a MySQL index name.
        with engine.begin() as conn:
            conn.execute(CreateTable(WorkspaceFolder.__table__))
        self.sessions = sessionmaker(engine, expire_on_commit=False)
        self.engine = engine
        stack = self.enterContext(ExitStack())
        for module in (
            "retrieve.capabilities.lexical._filter_helper",
            "service.chat.chunk_enricher",
            "service.chat.chat_service",
            "service.chat.session_service",
            "service.knowledge.kb_access",
            "service.chat.tools.kit",
            "service.knowledge.tombstone",
        ):
            stack.enter_context(
                patch(
                    f"src.{module}.get_mysql_manager",
                    return_value=SimpleNamespace(get_session=self.sessions),
                )
            )
        stack.enter_context(patch.object(tombstone, "_cache", {}))

    def seed(self):
        with self.sessions.begin() as db:
            db.add(TeamMember(team_id="design", user_id="me"))
            for kb, owner, visibility, team in (
                ("notes", "me", "private", None),
                ("team", "colleague", "team", "design"),
                ("manual", "editor", "public", None),
                ("personal", "colleague", "private", None),
                ("other", "me", "team", "another"),
            ):
                db.add(
                    KnowledgeBase(
                        knowledge_base_id=kb,
                        knowledge_base_name=kb,
                        user_id=owner,
                        visibility=visibility,
                        team_id=team,
                    )
                )
                db.add(
                    ChunkSectionDocument(
                        chunk_id=f"c-{kb}",
                        document_id="same-doc",
                        knowledge_base_id=kb,
                    )
                )
                db.add(
                    SectionDocument(
                        section_id=f"s-{kb}",
                        document_id="same-doc",
                        knowledge_base_id=kb,
                    )
                )
                db.add(
                    WorkspaceFileSystem(
                        file_id=f"file-{kb}",
                        file_name=f"{kb}.pdf",
                        file_path=f"{kb}.pdf",
                        mime_type="application/pdf",
                        file_size=10,
                        user_id=owner,
                        knowledge_base_id=kb,
                        document_id="same-doc",
                    )
                )

    async def test_inline_scope(self):
        """AC-P2-01/02/03: keep inline order and constrain each library independently."""
        self.seed()
        with self.sessions.begin() as db:
            for fid, parent in [("root", None), ("sub", "root"), ("sibling", None)]:
                db.add(WorkspaceFolder(folder_id=fid, parent_folder_id=parent, folder_name=fid,
                                       full_path=f"/{fid}/", user_id="colleague", knowledge_base_id="team"))
            db.query(WorkspaceFileSystem).filter_by(file_id="file-team").update({"folder_id": "sub"})
            db.add(WorkspaceFileSystem(file_id="b", file_name="second.pdf", file_path="/b",
                knowledge_base_id="manual", user_id="editor", file_size=1, mime_type="application/pdf", document_id="second"))
            db.add(ChunkSectionDocument(chunk_id="c-b", document_id="second", knowledge_base_id="manual"))
        query = "根据 [@A](kb://team/folder/root) 检查 [@B](kb://manual/file/b)，再核对 [@A](kb://team/folder/root)"
        with self.sessions() as db:
            scope = resolve_inline_scope(db, "me", ["team", "manual"], query)
            self.assertLess(scope.query.index("root"), scope.query.index("检查"))
            self.assertLess(scope.query.index("second.pdf"), scope.query.index("再核对"))
            self.assertGreater(scope.query.rindex("root"), scope.query.index("再核对"))
            self.assertNotIn("kb://", scope.query)
            self.assertEqual(scope.documents, {"team": ["same-doc"], "manual": ["second"]})
            self.assertEqual({x["id"] for x in search_assets(db, "me", ".pdf", []) if x["kind"] == "file"},
                             {"file-team", "file-notes", "file-manual", "b"})
            for target in ["team/file/b", "team/folder/sibling", "personal", "manual/file/missing"]:
                with self.assertRaises(ValueError):
                    resolve_inline_scope(db, "me", ["team", "manual"], f"查 [@A](kb://{target})")
        kit = KnowledgeNavToolKit([], user_id="me", knowledge_base_ids=["team", "manual"],
                                   documents_by_kb=scope.documents)
        filters = grep_chunks._build_filters(kit, document_id=None, chunk_type=None)
        self.assertCountEqual(resolve_chunk_ids_from_filters(filters), ["c-team", "c-b"])
        self.assertIn("document_id in ['second']", filters.to_milvus_filter_expr())
        self.assertFalse(kit._navigation_in_scope({"chunk_ids": ["c-manual"]}))
        self.assertTrue(kit._navigation_in_scope({"chunk_ids": ["c-b"]}))

    async def test_default_recall(self):
        """AC-P0-001: both tools include other contributors within the same readable set."""
        self.seed()
        retrieve = AsyncMock(
            return_value=SimpleNamespace(
                direct_answer=None,
                pinned_evidence=[],
                items=[],
                planner_model=None,
            )
        )
        kit = KnowledgeNavToolKit(
            [], user_id="me", retrieve_service=SimpleNamespace(retrieve=retrieve)
        )
        await kit.call("search_knowledge_base", {"query_text": "policy"})
        retrieve.assert_awaited_once()
        filters = retrieve.await_args.args[0].filters
        self.assertCountEqual(
            filters.knowledge_base_ids or [], ["notes", "team", "manual"]
        )
        self.assertNotIn("user_id", filters.to_milvus_filter_expr())
        self.assertIn("knowledge_base_id in", filters.to_milvus_filter_expr())
        literal = grep_chunks._build_filters(kit, document_id=None, chunk_type=None)
        self.assertEqual(literal, filters)
        for scope in (literal, MetadataFilter(user_id="me")):
            self.assertCountEqual(
                resolve_chunk_ids_from_filters(scope), ["c-notes", "c-team", "c-manual"]
            )

    def test_explicit_scope(self):
        """AC-P0-002: preserve explicit selection and private owner filtering."""
        self.seed()
        selected = build_kb_scoped_filter(
            "me", None, knowledge_base_ids=["team", "manual"]
        )
        self.assertCountEqual(
            resolve_chunk_ids_from_filters(selected), ["c-team", "c-manual"]
        )
        self.assertIsNone(selected.user_id)
        self.assertEqual(build_kb_scoped_filter("me", "notes").user_id, "me")
        with self.assertRaises(HTTPException):
            build_kb_scoped_filter("me", None, knowledge_base_ids=["team", "personal"])

    def test_membership_change(self):
        """AC-P0-009: refresh auto scope every turn without expanding a selected scope."""
        self.seed()
        sessions = ChatSessionService()
        auto = sessions.resolve_turn_kb_ids(user_id="me", kb_ids=[])
        self.assertNotIn("other", auto)
        with self.sessions.begin() as db:
            db.add(TeamMember(team_id="another", user_id="me"))
        self.assertIn("other", sessions.resolve_turn_kb_ids(user_id="me", kb_ids=[]))
        self.assertEqual(
            sessions.resolve_turn_kb_ids(user_id="me", kb_ids=["team"]), ["team"]
        )
        with self.sessions.begin() as db:
            db.get(TeamMember, ("design", "me")).team_id = "marketing"
        self.assertNotIn("team", sessions.resolve_turn_kb_ids(user_id="me", kb_ids=[]))
        with self.assertRaises(ValueError):
            sessions.resolve_turn_kb_ids(user_id="me", kb_ids=["team", "notes"])

    async def test_no_readable_libraries(self):
        """AC-P0-003: no readable libraries means no retrieval, not an unfiltered query."""
        retrieve = AsyncMock()
        kit = KnowledgeNavToolKit(
            [], user_id="me", retrieve_service=SimpleNamespace(retrieve=retrieve)
        )
        await kit.call("search_knowledge_base", {"query_text": "policy"})
        retrieve.assert_not_awaited()
        self.assertEqual(
            resolve_chunk_ids_from_filters(MetadataFilter(user_id="me")), []
        )

    async def test_citations_and_previews(self):
        """AC-P0-004: shared and private copies of a document keep their own previews."""
        self.seed()
        hits = [
            ChunkItem(chunk_id=f"c-{kb}", score=1, text=kb)
            for kb in ("team", "manual", "notes")
        ]
        citations = await ChatService._build_citations_for_round(
            seed_hits=[],
            added_chunks=hits,
            enrich_cache=TurnEnrichCache(user_id="me"),
        )
        storage = SimpleNamespace(
            get_preview_url=AsyncMock(return_value="https://example.org/file")
        )
        with self.sessions() as db:
            for kb, citation in zip(
                ("team", "manual", "notes"), citations, strict=True
            ):
                self.assertEqual(citation.file_id, f"file-{kb}")
                self.assertEqual(citation.file_name, f"{kb}.pdf")
                self.assertEqual(citation.knowledge_base_id, kb)
                self.assertEqual(citation.document_id, "same-doc")
                preview = await get_file_preview(
                    citation.file_id, 300, "me", db, storage
                )
                self.assertEqual(preview.data.file_name, citation.file_name)
                storage.get_preview_url.assert_awaited_with(f"{kb}.pdf", 300)

    async def test_no_cross_library_fallback(self):
        """AC-P0-005: never substitute a same-document file from a different library."""
        self.seed()
        cache = TurnEnrichCache(user_id="me", knowledge_base_id="team")
        await cache.ensure(
            [ChunkItem(chunk_id="c-other", score=1, document_id="same-doc")]
        )
        self.assertIsNone(cache.get("c-other").file_id)

    async def test_document_outline_preview(self):
        """AC-P0-011: an outline has no chunk row; link only unambiguous documents."""
        self.seed()
        outline = ChunkItem(chunk_id="skeleton:same-doc", score=0, document_id="same-doc")
        for scope, expected in ((["team"], "file-team"), (["team", "notes"], None)):
            cache = TurnEnrichCache(user_id="me", knowledge_base_ids=scope)
            await cache.ensure([outline])
            self.assertEqual(cache.get(outline.chunk_id).file_id, expected)

    def test_batch_deleted_documents(self):
        """AC-P0-006: expanding the default scope must not add a SQL query per library."""
        self.seed()
        with self.sessions.begin() as db:
            db.add(
                WorkspaceFileSystem(
                    user_id="colleague",
                    file_id="old",
                    knowledge_base_id="team",
                    document_id="removed",
                    file_name="old.pdf",
                    deleted=1,
                )
            )
        filters = build_kb_scoped_filter("me", None)
        statements = []
        event.listen(
            self.engine,
            "before_cursor_execute",
            lambda *args: statements.append(args[2]),
        )
        tombstone.exclude_deleted(filters)
        self.assertIn("removed", filters.to_milvus_filter_expr())
        self.assertEqual(len(statements), 1)

    def test_deleted_copy_in_another_library(self):
        """AC-P0-010: a pending deletion applies only to its source library."""
        self.seed()
        with self.sessions.begin() as db:
            db.get(WorkspaceFileSystem, ("colleague", "file-team")).deleted = 1
        filters = tombstone.exclude_deleted(build_kb_scoped_filter("me", None))
        self.assertCountEqual(
            resolve_chunk_ids_from_filters(filters), ["c-notes", "c-manual"]
        )
        self.assertIn("knowledge_base_id", filters.to_milvus_filter_expr())
        self.assertNotIn(
            "document_id not in ['same-doc']", filters.to_milvus_filter_expr()
        )

    async def test_navigation_scope(self):
        """AC-P0-007: a follow-up read uses the same library set as the search."""
        self.seed()
        kit = KnowledgeNavToolKit([], user_id="me", knowledge_base_ids=["team"])
        read = AsyncMock(return_value="team text")
        kit._handlers["read_chunks"] = read
        await kit.call("read_chunks", {"chunk_ids": ["c-team"]})
        read.assert_awaited_once()
        await kit.call("read_chunks", {"chunk_ids": ["c-manual"]})
        read.assert_awaited_once()
        drill = AsyncMock(return_value="section")
        kit._handlers["drill_down"] = drill
        await kit.call("drill_down", {"section_id": "s-team"})
        await kit.call("drill_down", {"section_id": "s-manual"})
        drill.assert_awaited_once_with(section_id="s-team")

    async def test_home_turn(self):
        """AC-P0-008: the existing query-only home request returns a shared citation."""
        await self._home_turn(TurnRunRequest(query="policy"))

    async def test_inline_turn(self):
        """AC-P2-03/06: verify actual model input, vector request and preview, not just parsing."""
        await self._home_turn(TurnRunRequest(
            query="根据[@错名](kb://team/file/file-team)检查政策", inline_knowledge=True, strict=True,
            knowledge_base_ids=["team", "manual"],
        ))

    async def _home_turn(self, request):
        self.seed()
        messages = _FakeChatMessageRepo()
        messages.soft_delete_by_session = AsyncMock(return_value=0)
        sessions = ChatSessionService(message_repo=messages)
        sessions.load_full_history = AsyncMock(return_value=[])
        llm = _FakeLLMClient(
            [
                _Scripted(
                    _tool_call_chunks(
                        tool_id="lookup",
                        name="search_knowledge_base",
                        args_str='{"query_text":"policy"}',
                    )
                ),
                _Scripted(_content_chunks(["Policy [c1]"])),
            ]
        )
        retrieve = AsyncMock(
            return_value=SimpleNamespace(
                items=[ChunkItem(chunk_id="c-team", score=1, text="Policy")],
                pinned_evidence=[],
                direct_answer=None,
                planner_model=None,
                route_plan=None,
                recall_stats=None,
            )
        )
        chat = ChatService(
            session_service=sessions,
            retrieve_service=SimpleNamespace(retrieve=retrieve),
        )
        turns = HeadlessTurnService(chat_service=chat, session_service=sessions)
        spec = ModelContextSpec("fake-model", 128000, 8192, "test")
        with (
            patch.object(ModelContextCatalog, "resolve", return_value=spec),
            patch.object(
                chat,
                "_get_llm_client",
                return_value=llm,
            ),
            patch(
                "src.service.chat.chat_service.chat_message_repo",
                messages,
            ),
        ):
            frames = [
                frame async for frame in turns.run(request, "me")
            ]
        name, result = frames[-1]
        self.assertEqual(name, "result", result)
        filters = retrieve.await_args.args[0].filters
        if request.inline_knowledge:
            self.assertEqual(filters.knowledge_base_ids, ["team"])
            self.assertEqual(filters.documents_by_kb, {"team": ["same-doc"]})
            prompt = str(llm.calls[0]["messages"])
            self.assertRegex(prompt, "根据@.*team.pdf.*检查政策")
            self.assertNotIn("错名", prompt)
            self.assertIn("不得用常识", prompt)
        else:
            self.assertCountEqual(filters.knowledge_base_ids, ["notes", "team", "manual"])
        self.assertEqual(result["citations"][0]["file_id"], "file-team")


if __name__ == "__main__":
    main()
