"""P0 catalog service tests: metadata answers are deterministic and scope-safe."""

import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
from src.service.knowledge.catalog_service import KnowledgeCatalogService


class KnowledgeCatalogServiceTest(unittest.TestCase):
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
        # MySQL permits duplicate index names across tables; SQLite does not.
        with engine.begin() as conn:
            conn.execute(CreateTable(WorkspaceFolder.__table__))
        self.sessions = sessionmaker(engine, expire_on_commit=False)
        stack = self.enterContext(ExitStack())
        stack.enter_context(
            patch(
                "src.service.knowledge.catalog_service.get_mysql_manager",
                return_value=SimpleNamespace(get_session=self.sessions),
            )
        )
        self.service = KnowledgeCatalogService()
        self.seed()

    def seed_file(self, db, **overrides):
        values = {
            "user_id": "owner",
            "file_id": "file-1",
            "file_name": "spec.pdf",
            "file_size": 100,
            "file_suffix": ".pdf",
            "file_type": "pdf",
            "mime_type": "application/pdf",
            "knowledge_base_id": "team",
            "knowledge_base_name": "团队库",
            "document_id": "doc-1",
            "status": 2,
        }
        values.update(overrides)
        row = WorkspaceFileSystem(**values)
        db.add(row)
        return row

    def seed(self):
        with self.sessions.begin() as db:
            db.add(TeamMember(team_id="design", user_id="me"))
            db.add(KnowledgeBase(
                knowledge_base_id="team", knowledge_base_name="团队库",
                user_id="colleague", visibility="team", team_id="design",
            ))
            db.add(KnowledgeBase(
                knowledge_base_id="private", knowledge_base_name="他人私有库",
                user_id="colleague", visibility="private",
            ))
            db.add(WorkspaceFolder(
                folder_id="root", parent_folder_id=None, folder_name="规格",
                full_path="/规格/", depth=0,
                user_id="colleague", knowledge_base_id="team",
            ))
            db.add(WorkspaceFolder(
                folder_id="child", parent_folder_id="root", folder_name="电容",
                full_path="/规格/电容/", depth=1,
                user_id="me", knowledge_base_id="team",
            ))
            self.seed_file(db, file_id="f-root", file_name="root-spec.pdf", folder_id="root")
            self.seed_file(
                db, file_id="f-child", file_name="MLCC-spec.pdf", folder_id="child",
                document_id="doc-2", file_size=200, status=1,
            )
            self.seed_file(
                db, file_id="f-copy", file_name="copy.pdf", folder_id="child",
                document_id="doc-1", file_size=100,
            )
            self.seed_file(
                db, file_id="f-private", file_name="secret.pdf",
                knowledge_base_id="private", knowledge_base_name="他人私有库",
                document_id="doc-secret",
            )
            self.seed_file(
                db, file_id="f-deleted", file_name="deleted.pdf",
                document_id="doc-deleted", deleted=1,
            )
            for idx in range(3):
                db.add(ChunkSectionDocument(
                    chunk_id=f"chunk-doc1-{idx}", document_id="doc-1", knowledge_base_id="team",
                ))
            db.add(ChunkSectionDocument(
                chunk_id="chunk-doc2", document_id="doc-2", knowledge_base_id="team",
            ))
            db.add(ChunkSectionDocument(
                chunk_id="chunk-secret", document_id="doc-secret", knowledge_base_id="private",
            ))
            for idx in range(2):
                db.add(SectionDocument(
                    section_id=f"section-doc1-{idx}", document_id="doc-1", knowledge_base_id="team",
                ))
            db.add(SectionDocument(
                section_id="section-doc2", document_id="doc-2", knowledge_base_id="team",
            ))

    def test_list_documents_uses_kb_permission_not_uploader(self):
        """AC-CAT-001: team files uploaded by any member are visible; private/deleted rows are not."""
        result = self.service.list_documents(user_id="me", knowledge_base_ids=["team"])
        self.assertEqual(result["total_files"], 3)
        self.assertEqual(result["total_documents"], 2)
        self.assertEqual(result["returned_files"], 3)
        self.assertFalse(result["has_more"])
        names = {item["file_name"] for item in result["items"]}
        self.assertEqual(names, {"root-spec.pdf", "MLCC-spec.pdf", "copy.pdf"})
        self.assertNotIn("secret.pdf", names)
        self.assertNotIn("deleted.pdf", names)
        root = next(item for item in result["items"] if item["file_id"] == "f-root")
        self.assertEqual(root["folder_path"], "/规格/")
        self.assertEqual(root["chunk_count"], 3)
        self.assertEqual(root["section_count"], 2)
        child = next(item for item in result["items"] if item["file_id"] == "f-child")
        self.assertEqual(child["status_label"], "indexing")
        self.assertEqual(child["chunk_count"], 1)
        self.assertTrue(child["has_chunks"])

    def test_filters_and_pagination_are_deterministic(self):
        """AC-CAT-002: keyword/status/folder filters and pagination totals are stable."""
        result = self.service.list_documents(
            user_id="me", knowledge_base_ids=["team"], keyword="mlcc",
        )
        self.assertEqual(result["total_files"], 1)
        self.assertEqual([item["file_id"] for item in result["items"]], ["f-child"])

        with self.sessions.begin() as db:
            row = db.query(WorkspaceFileSystem).filter_by(file_id="f-child").one()
            row.file_suffix = None
            row.file_type = "pdf"
        typed = self.service.list_documents(
            user_id="me", knowledge_base_ids=["team"], file_type="pdf",
        )
        self.assertEqual(typed["total_files"], 3)

        recursive = self.service.list_documents(
            user_id="me", knowledge_base_ids=["team"], folder_id="root", recursive=True,
        )
        self.assertEqual(recursive["total_files"], 3)
        shallow = self.service.list_documents(
            user_id="me", knowledge_base_ids=["team"], folder_id="root", recursive=False,
        )
        self.assertEqual(shallow["total_files"], 1)

        page = self.service.list_documents(
            user_id="me", knowledge_base_ids=["team"], limit=2, offset=2,
        )
        self.assertEqual(page["total_files"], 3)
        self.assertEqual(page["returned_files"], 1)
        self.assertFalse(page["has_more"])

    def test_inline_document_restrictions_and_overview(self):
        """AC-CAT-003: inline restrictions narrow per library while totals remain metadata-only."""
        restricted = self.service.list_documents(
            user_id="me",
            knowledge_base_ids=["team"],
            documents_by_kb={"team": ["doc-2"]},
        )
        self.assertEqual(restricted["total_files"], 1)
        self.assertEqual(restricted["items"][0]["file_id"], "f-child")

        overview = self.service.get_overview(user_id="me", knowledge_base_ids=["team"])
        self.assertEqual(overview["total_files"], 3)
        self.assertEqual(overview["total_documents"], 2)
        self.assertEqual(overview["total_folders"], 2)
        self.assertEqual(overview["status_counts"], {"indexing": 1, "chunked": 2})
        self.assertEqual(overview["type_counts"], {".pdf": 3})
        self.assertEqual(overview["knowledge_bases"][0]["knowledge_base_id"], "team")

    def test_document_info_and_not_found(self):
        """AC-CAT-004: document/file lookup returns exact metadata and content-index counts."""
        info = self.service.get_document_info(user_id="me", document_id="doc-1")
        self.assertEqual(info["file_id"], "f-root")
        self.assertEqual(info["related_file_count"], 2)
        self.assertEqual(info["chunk_count"], 3)
        self.assertEqual(info["section_count"], 2)

        by_file = self.service.get_document_info(user_id="me", file_id="f-copy")
        self.assertEqual(by_file["document_id"], "doc-1")
        self.assertEqual(by_file["file_name"], "copy.pdf")

        with self.assertRaises(LookupError):
            self.service.get_document_info(user_id="me", document_id="doc-secret")


if __name__ == "__main__":
    unittest.main()
