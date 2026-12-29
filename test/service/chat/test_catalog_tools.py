"""P0 catalog tool tests: tools expose deterministic metadata without retrieval."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.schema import CreateTable

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument
from src.db.mysql.models.base.section_document import SectionDocument
from src.db.mysql.models.business.knowledge_base import KnowledgeBase
from src.db.mysql.models.business.team_member import TeamMember
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem
from src.db.mysql.models.business.workspace_folder import WorkspaceFolder
from src.service.chat.chunk_alias_map import NavAliasMap
from src.service.chat.tools import KnowledgeNavToolKit


class KnowledgeCatalogToolsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        self.addCleanup(engine.dispose)
        for model in (
            KnowledgeBase,
            TeamMember,
            WorkspaceFileSystem,
            ChunkSectionDocument,
            SectionDocument,
        ):
            model.__table__.create(engine)
        with engine.begin() as conn:
            conn.execute(CreateTable(WorkspaceFolder.__table__))
        self.sessions = sessionmaker(engine, expire_on_commit=False)
        stack = self.enterContext(ExitStack())
        for module in (
            "service.knowledge.catalog_service",
            "service.chat.tools.kit",
            "service.knowledge.kb_access",
        ):
            stack.enter_context(
                patch(
                    f"src.{module}.get_mysql_manager",
                    return_value=SimpleNamespace(get_session=self.sessions),
                )
            )
        self.document_data_get = AsyncMock(return_value=None)
        stack.enter_context(patch(
            "src.db.mongodb.repositories.document_data_repository.document_data_repository.get_by_id",
            self.document_data_get,
        ))
        self.seed()

    def seed(self):
        with self.sessions.begin() as db:
            db.add(TeamMember(team_id="design", user_id="me"))
            db.add(KnowledgeBase(
                knowledge_base_id="team", knowledge_base_name="团队库",
                user_id="colleague", visibility="team", team_id="design",
            ))
            db.add(WorkspaceFolder(
                folder_id="root", parent_folder_id=None, folder_name="规格",
                full_path="/规格/", depth=0,
                user_id="colleague", knowledge_base_id="team",
            ))
            for file_id, name, doc, status in (
                ("f1", "spec-a.pdf", "doc-1", 2),
                ("f2", "spec-b.pdf", "doc-2", 1),
            ):
                db.add(WorkspaceFolder(
                    folder_id=f"folder-{file_id}", parent_folder_id="root",
                    folder_name=file_id, full_path=f"/规格/{file_id}/", depth=1,
                    user_id="colleague", knowledge_base_id="team",
                ))
                db.add(WorkspaceFileSystem(
                    user_id="colleague", file_id=file_id, file_name=name,
                    file_size=128, file_suffix=".pdf", file_type="pdf",
                    knowledge_base_id="team", knowledge_base_name="团队库",
                    folder_id=f"folder-{file_id}", document_id=doc, status=status,
                ))
                db.add(ChunkSectionDocument(
                    chunk_id=f"chunk-{file_id}", document_id=doc, knowledge_base_id="team",
                ))
                db.add(SectionDocument(
                    section_id=f"section-{file_id}", document_id=doc, knowledge_base_id="team",
                ))

    def make_kit(self, **kwargs):
        return KnowledgeNavToolKit(
            [],
            user_id="me",
            knowledge_base_ids=["team"],
            alias_map=NavAliasMap(),
            **kwargs,
        )

    async def test_list_documents_tool_returns_metadata_and_document_aliases(self):
        """AC-CAT-010: list_documents is available and does not invoke retrieval."""
        kit = self.make_kit()
        self.assertIn("list_documents", kit.enabled_tools)
        result = await kit.call("list_documents", {"limit": 10})
        self.assertIn("文件条目 2", result)
        self.assertIn("去重文档 2", result)
        self.assertIn("spec-a.pdf", result)
        self.assertIn("spec-b.pdf", result)
        self.assertIn("/规格/f1/", result)
        self.assertIn("chunked", result)
        self.assertIn("indexing", result)
        self.assertIn("d1", result)
        self.assertNotIn("chunk-f1", result)
        self.assertEqual(kit.alias_map.document_size, 2)

    async def test_document_info_accepts_document_alias_and_stays_in_scope(self):
        """AC-CAT-011: document aliases from catalog results resolve in get_document_info."""
        kit = self.make_kit(documents_by_kb={"team": ["doc-2"]})
        listed = await kit.call("list_documents", {})
        self.assertIn("spec-b.pdf", listed)
        self.assertNotIn("spec-a.pdf", listed)
        alias = kit.alias_map.alias_of_document("doc-2")
        self.assertIsNotNone(alias)
        self.document_data_get.return_value = SimpleNamespace(
            get_summary_text=lambda: "这是规格书摘要",
        )
        info = await kit.call("get_document_info", {"document_id": alias})
        self.assertIn("spec-b.pdf", info)
        self.assertIn("这是规格书摘要", info)
        self.assertIn("chunk 数 1", info)
        self.assertIn("section 数 1", info)
        forbidden = await kit.call("get_document_info", {"document_id": "doc-1"})
        self.assertIn("不在当前可读范围", forbidden)


    async def test_folder_scope_restricts_catalog_tools_before_any_listing(self):
        """AC-CAT-013: folder-scoped sessions cannot enumerate sibling folders through catalog tools."""
        kit = self.make_kit(
            scope_kind="folder",
            scope_folder_id="folder-f1",
            include_subfolders=True,
        )
        result = await kit.call("list_documents", {})
        self.assertIn("spec-a.pdf", result)
        self.assertNotIn("spec-b.pdf", result)
        self.assertIn("文件条目 1", result)

        sibling = await kit.call("list_documents", {"folder_id": "folder-f2"})
        self.assertIn("文件条目 0", sibling)
        self.assertNotIn("spec-b.pdf", sibling)

        overview = await kit.call("get_knowledge_base_overview", {})
        self.assertIn("文件夹 1", overview)

    async def test_overview_tool_returns_scope_totals(self):
        """AC-CAT-012: overview reports files, unique documents, folders and status totals."""
        kit = self.make_kit()
        result = await kit.call("get_knowledge_base_overview", {})
        self.assertIn("文件条目 2", result)
        self.assertIn("去重文档 2", result)
        self.assertIn("文件夹 3", result)
        self.assertIn("chunked: 1", result)
        self.assertIn("indexing: 1", result)


if __name__ == "__main__":
    unittest.main()
