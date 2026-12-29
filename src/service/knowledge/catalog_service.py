#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Knowledge catalog metadata service.

This service answers "what files/documents are visible" from relational
metadata only.  It deliberately does not call embedding, vector search,
reranking, or an LLM.  Authorization is resolved through the same KB access
helper used by retrieval, including team/public visibility and tombstoned
knowledge bases.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Query, Session

from src.db.mysql.connection.factory import get_mysql_manager
from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument
from src.db.mysql.models.base.section_document import SectionDocument
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem
from src.db.mysql.models.business.workspace_folder import WorkspaceFolder
from src.service.knowledge.inline_scope import CatalogSelection
from src.service.knowledge.kb_access import resolve_kb_scope


_STATUS_LABELS = {
    0: "uploaded",
    1: "indexing",
    # Current upload pipeline writes 2 after splitting.  It is intentionally
    # not presented as a stronger vector-readiness guarantee.
    2: "chunked",
    3: "failed",
}


class KnowledgeCatalogService:
    """Relational knowledge-catalog queries scoped by readable knowledge bases."""

    @staticmethod
    def _status_label(status: Optional[int]) -> str:
        return _STATUS_LABELS.get(status, "unknown")

    @staticmethod
    def _iso(value: Optional[datetime]) -> Optional[str]:
        return value.isoformat() if isinstance(value, datetime) else None

    @staticmethod
    def _normalise_suffix(value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().lower()
        if not text:
            return None
        return text if text.startswith(".") else f".{text}"

    def _allowed_kb_ids(
        self,
        db: Session,
        *,
        user_id: str,
        knowledge_base_ids: Optional[Iterable[str]],
    ) -> List[str]:
        requested = list(knowledge_base_ids or [])
        return [
            kb.knowledge_base_id
            for kb in resolve_kb_scope(db, user_id, requested)
        ]

    def _base_file_query(
        self,
        db: Session,
        *,
        user_id: str,
        knowledge_base_ids: Optional[Iterable[str]],
        documents_by_kb: Optional[Dict[str, List[str]]] = None,
        catalog_by_kb: Optional[dict[str, CatalogSelection]] = None,
        scope_folder_id: Optional[str] = None,
        scope_include_subfolders: bool = True,
    ) -> Tuple[Query, List[str]]:
        kb_ids = self._allowed_kb_ids(
            db, user_id=user_id, knowledge_base_ids=knowledge_base_ids,
        )
        query = db.query(WorkspaceFileSystem).filter(
            WorkspaceFileSystem.deleted == 0,
            WorkspaceFileSystem.knowledge_base_id.in_(kb_ids or ["__none__"]),
        )
        if scope_folder_id:
            folder_kb, folder_ids = self._folder_ids(
                db,
                folder_id=scope_folder_id,
                kb_ids=kb_ids,
                recursive=scope_include_subfolders,
            )
            query = query.filter(and_(
                WorkspaceFileSystem.knowledge_base_id == folder_kb,
                WorkspaceFileSystem.folder_id.in_(folder_ids),
            ))
        for kb_id, selection in (catalog_by_kb or {}).items():
            query = query.filter(or_(
                WorkspaceFileSystem.knowledge_base_id != kb_id,
                WorkspaceFileSystem.file_id.in_(selection.file_ids),
                WorkspaceFileSystem.folder_id.in_(selection.folder_ids),
            ))
        for kb_id, document_ids in (documents_by_kb or {}).items():
            if kb_id in (catalog_by_kb or {}):
                # File/folder selections are authoritative for catalog entries.
                continue
            ids = list(document_ids or [])
            if ids:
                query = query.filter(or_(
                    WorkspaceFileSystem.knowledge_base_id != kb_id,
                    WorkspaceFileSystem.document_id.in_(ids),
                ))
            else:
                query = query.filter(WorkspaceFileSystem.knowledge_base_id != kb_id)
        return query, kb_ids

    def _folder_query(
        self, db: Session, kb_ids: List[str], catalog_by_kb: Optional[dict[str, CatalogSelection]],
        scope_folder_id: Optional[str], scope_include_subfolders: bool,
    ) -> Query:
        query = db.query(WorkspaceFolder).filter(
            WorkspaceFolder.deleted == 0, WorkspaceFolder.knowledge_base_id.in_(kb_ids),
        )
        if scope_folder_id:
            kb, ids = self._folder_ids(
                db, folder_id=scope_folder_id, kb_ids=kb_ids, recursive=scope_include_subfolders,
            )
            query = query.filter(
                WorkspaceFolder.knowledge_base_id == kb,
                WorkspaceFolder.folder_id.in_(ids),
            )
        for kb, selection in (catalog_by_kb or {}).items():
            query = query.filter(or_(
                WorkspaceFolder.knowledge_base_id != kb,
                WorkspaceFolder.folder_id.in_(selection.folder_ids),
            ))
        return query

    def list_folders(
        self, *, user_id: str, knowledge_base_ids: List[str],
        catalog_by_kb: dict[str, CatalogSelection], scope_folder_id: Optional[str],
        scope_include_subfolders: bool, offset: int, limit: int,
    ) -> Dict[str, Any]:
        with get_mysql_manager().get_session() as db:
            kb_ids = self._allowed_kb_ids(db, user_id=user_id, knowledge_base_ids=knowledge_base_ids)
            query = self._folder_query(db, kb_ids, catalog_by_kb, scope_folder_id, scope_include_subfolders)
            total = query.count()
            rows = query.order_by(
                WorkspaceFolder.knowledge_base_id, WorkspaceFolder.full_path, WorkspaceFolder.folder_id,
            ).offset(offset).limit(limit).all() if limit else []
            return {
                "knowledge_base_ids": kb_ids, "total_folders": total,
                "items": [row.full_path or row.folder_name for row in rows],
            }

    def _folder_ids(
        self,
        db: Session,
        *,
        folder_id: str,
        kb_ids: List[str],
        recursive: bool,
    ) -> Tuple[str, List[str]]:
        folder = db.query(WorkspaceFolder).filter(
            WorkspaceFolder.folder_id == folder_id,
            WorkspaceFolder.deleted == 0,
        ).first()
        if folder is None or folder.knowledge_base_id not in kb_ids:
            raise LookupError("文件夹不存在或不在当前可读范围内")
        if not recursive:
            return folder.knowledge_base_id, [folder.folder_id]
        rows = db.query(
            WorkspaceFolder.folder_id,
            WorkspaceFolder.parent_folder_id,
        ).filter(
            WorkspaceFolder.deleted == 0,
            WorkspaceFolder.knowledge_base_id == folder.knowledge_base_id,
        ).all()
        children = defaultdict(list)
        for child_id, parent_id in rows:
            children[parent_id].append(child_id)
        seen = {folder.folder_id}
        pending = list(children[folder.folder_id])
        while pending:
            child_id = pending.pop()
            if child_id in seen:
                continue
            seen.add(child_id)
            pending.extend(children[child_id])
        return folder.knowledge_base_id, sorted(seen)

    def _folder_paths(
        self,
        db: Session,
        *,
        kb_ids: List[str],
        folder_ids: Iterable[Optional[str]],
    ) -> Dict[str, str]:
        ids = sorted({fid for fid in folder_ids if fid})
        if not ids:
            return {}
        rows = db.query(
            WorkspaceFolder.folder_id,
            WorkspaceFolder.full_path,
        ).filter(
            WorkspaceFolder.deleted == 0,
            WorkspaceFolder.knowledge_base_id.in_(kb_ids or ["__none__"]),
            WorkspaceFolder.folder_id.in_(ids),
        ).all()
        return {folder_id: path or "/" for folder_id, path in rows}

    @staticmethod
    def _relation_counts(
        db: Session,
        model: Any,
        pairs: Iterable[Tuple[str, str]],
    ) -> Dict[Tuple[str, str], int]:
        unique = sorted(set(pairs))
        if not unique:
            return {}
        kb_ids = sorted({kb for kb, _ in unique})
        doc_ids = sorted({doc for _, doc in unique})
        rows = db.query(
            model.knowledge_base_id,
            model.document_id,
            func.count(),
        ).filter(
            model.deleted == 0,
            model.knowledge_base_id.in_(kb_ids),
            model.document_id.in_(doc_ids),
        ).group_by(model.knowledge_base_id, model.document_id).all()
        return {(kb or "", doc or ""): int(count) for kb, doc, count in rows}

    def _serialise_file(
        self,
        row: WorkspaceFileSystem,
        *,
        folder_paths: Dict[str, str],
        chunk_counts: Dict[Tuple[str, str], int],
        section_counts: Dict[Tuple[str, str], int],
    ) -> Dict[str, Any]:
        key = (row.knowledge_base_id or "", row.document_id or "")
        chunk_count = chunk_counts.get(key, 0) if row.document_id else 0
        section_count = section_counts.get(key, 0) if row.document_id else 0
        suffix = self._normalise_suffix(row.file_suffix or row.file_type)
        return {
            "file_id": row.file_id,
            "file_name": row.file_name,
            "document_id": row.document_id,
            "knowledge_base_id": row.knowledge_base_id,
            "knowledge_base_name": row.knowledge_base_name,
            "folder_id": row.folder_id,
            "folder_path": folder_paths.get(row.folder_id or "", "/") if row.folder_id else "/",
            "file_size": int(row.file_size or 0),
            "file_suffix": suffix,
            "file_type": (row.file_type or "").lower() or None,
            "mime_type": row.mime_type,
            "status": int(row.status or 0),
            "status_label": self._status_label(row.status),
            "has_chunks": chunk_count > 0,
            "chunk_count": chunk_count,
            "section_count": section_count,
            "created_at": self._iso(row.create_time),
            "updated_at": self._iso(row.update_time),
        }

    def list_documents(
        self,
        *,
        user_id: str,
        knowledge_base_ids: Optional[Iterable[str]] = None,
        documents_by_kb: Optional[Dict[str, List[str]]] = None,
        catalog_by_kb: Optional[dict[str, CatalogSelection]] = None,
        scope_folder_id: Optional[str] = None,
        scope_include_subfolders: bool = True,
        keyword: Optional[str] = None,
        file_type: Optional[str] = None,
        status: Optional[str] = None,
        folder_id: Optional[str] = None,
        recursive: bool = True,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """List visible file entries with deterministic pagination metadata."""
        limit = max(1, min(int(limit or 20), 50))
        offset = max(0, int(offset or 0))
        manager = get_mysql_manager()
        with manager.get_session() as db:
            query, kb_ids = self._base_file_query(
                db,
                user_id=user_id,
                knowledge_base_ids=knowledge_base_ids,
                documents_by_kb=documents_by_kb,
                catalog_by_kb=catalog_by_kb,
                scope_folder_id=scope_folder_id,
                scope_include_subfolders=scope_include_subfolders,
            )
            if keyword and keyword.strip():
                query = query.filter(
                    WorkspaceFileSystem.file_name.contains(
                        keyword.strip(), autoescape=True,
                    ),
                )
            suffix = self._normalise_suffix(file_type)
            if suffix:
                suffix_text = suffix.lstrip(".")
                query = query.filter(or_(
                    func.lower(WorkspaceFileSystem.file_suffix) == suffix,
                    func.lower(WorkspaceFileSystem.file_type).in_((suffix, suffix_text)),
                ))
            if status and status != "all":
                reverse = {label: code for code, label in _STATUS_LABELS.items()}
                if status in reverse:
                    query = query.filter(WorkspaceFileSystem.status == reverse[status])
                else:
                    try:
                        query = query.filter(WorkspaceFileSystem.status == int(status))
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"不支持的文件状态过滤值: {status}") from exc
            if folder_id:
                folder_kb, folder_ids = self._folder_ids(
                    db, folder_id=folder_id, kb_ids=kb_ids, recursive=recursive,
                )
                query = query.filter(and_(
                    WorkspaceFileSystem.knowledge_base_id == folder_kb,
                    WorkspaceFileSystem.folder_id.in_(folder_ids),
                ))

            total_files = int(query.count() or 0)
            doc_rows = query.with_entities(
                WorkspaceFileSystem.knowledge_base_id,
                WorkspaceFileSystem.document_id,
            ).filter(
                WorkspaceFileSystem.document_id.isnot(None),
                WorkspaceFileSystem.document_id != "",
            ).distinct().subquery()
            total_documents = int(db.query(func.count()).select_from(doc_rows).scalar() or 0)
            rows = query.order_by(
                WorkspaceFileSystem.create_time.desc(),
                WorkspaceFileSystem.file_id,
            ).offset(offset).limit(limit).all()

            pairs = [
                (row.knowledge_base_id or "", row.document_id or "")
                for row in rows if row.document_id
            ]
            chunk_counts = self._relation_counts(db, ChunkSectionDocument, pairs)
            section_counts = self._relation_counts(db, SectionDocument, pairs)
            folder_paths = self._folder_paths(
                db, kb_ids=kb_ids, folder_ids=[row.folder_id for row in rows],
            )
            items = [
                self._serialise_file(
                    row,
                    folder_paths=folder_paths,
                    chunk_counts=chunk_counts,
                    section_counts=section_counts,
                )
                for row in rows
            ]
            return {
                "knowledge_base_ids": kb_ids,
                "total_files": total_files,
                "total_documents": total_documents,
                "returned_files": len(items),
                "offset": offset,
                "limit": limit,
                "has_more": offset + len(items) < total_files,
                "items": items,
            }

    def get_document_info(
        self,
        *,
        user_id: str,
        knowledge_base_ids: Optional[Iterable[str]] = None,
        documents_by_kb: Optional[Dict[str, List[str]]] = None,
        catalog_by_kb: Optional[dict[str, CatalogSelection]] = None,
        scope_folder_id: Optional[str] = None,
        scope_include_subfolders: bool = True,
        document_id: Optional[str] = None,
        file_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return one visible file entry plus content-index and duplicate counts."""
        if not document_id and not file_id:
            raise ValueError("document_id 与 file_id 至少需要提供一个")
        manager = get_mysql_manager()
        with manager.get_session() as db:
            query, kb_ids = self._base_file_query(
                db,
                user_id=user_id,
                knowledge_base_ids=knowledge_base_ids,
                documents_by_kb=documents_by_kb,
                catalog_by_kb=catalog_by_kb,
                scope_folder_id=scope_folder_id,
                scope_include_subfolders=scope_include_subfolders,
            )
            scoped_files = query
            if file_id:
                query = query.filter(WorkspaceFileSystem.file_id == file_id)
            elif document_id:
                query = query.filter(WorkspaceFileSystem.document_id == document_id)
            row = query.order_by(
                WorkspaceFileSystem.create_time,
                WorkspaceFileSystem.file_id,
            ).first()
            if row is None:
                raise LookupError("文件或文档不存在，或不在当前可读范围内")

            related_count = 0
            if row.document_id:
                related_count = scoped_files.filter(
                    WorkspaceFileSystem.knowledge_base_id == row.knowledge_base_id,
                    WorkspaceFileSystem.document_id == row.document_id,
                ).count()
            pairs = [(row.knowledge_base_id or "", row.document_id or "")] if row.document_id else []
            chunk_counts = self._relation_counts(db, ChunkSectionDocument, pairs)
            section_counts = self._relation_counts(db, SectionDocument, pairs)
            folder_paths = self._folder_paths(db, kb_ids=kb_ids, folder_ids=[row.folder_id])
            item = self._serialise_file(
                row,
                folder_paths=folder_paths,
                chunk_counts=chunk_counts,
                section_counts=section_counts,
            )
            item["related_file_count"] = related_count
            return item

    def get_overview(
        self,
        *,
        user_id: str,
        knowledge_base_ids: Optional[Iterable[str]] = None,
        documents_by_kb: Optional[Dict[str, List[str]]] = None,
        catalog_by_kb: Optional[dict[str, CatalogSelection]] = None,
        scope_folder_id: Optional[str] = None,
        scope_include_subfolders: bool = True,
    ) -> Dict[str, Any]:
        """Aggregate file/document/folder/type/status counts without reading content."""
        manager = get_mysql_manager()
        with manager.get_session() as db:
            query, kb_ids = self._base_file_query(
                db,
                user_id=user_id,
                knowledge_base_ids=knowledge_base_ids,
                documents_by_kb=documents_by_kb,
                catalog_by_kb=catalog_by_kb,
                scope_folder_id=scope_folder_id,
                scope_include_subfolders=scope_include_subfolders,
            )
            # 概览必须在数据库内聚合：大库不能为几个计数把全部文件行拉回
            # Python。类型分布仍保留少量原始 suffix/type 分组，再在内存里归一化。
            file_count_rows = query.with_entities(
                WorkspaceFileSystem.knowledge_base_id,
                func.count(),
                func.coalesce(func.sum(WorkspaceFileSystem.file_size), 0),
            ).group_by(WorkspaceFileSystem.knowledge_base_id).all()
            file_counts = {
                kb: (int(count or 0), int(size or 0))
                for kb, count, size in file_count_rows
            }
            document_count_rows = query.with_entities(
                WorkspaceFileSystem.knowledge_base_id,
                func.count(func.distinct(WorkspaceFileSystem.document_id)),
            ).filter(
                WorkspaceFileSystem.document_id.isnot(None),
                WorkspaceFileSystem.document_id != "",
            ).group_by(WorkspaceFileSystem.knowledge_base_id).all()
            document_counts = {
                kb: int(count or 0) for kb, count in document_count_rows
            }
            status_rows = query.with_entities(
                WorkspaceFileSystem.knowledge_base_id,
                WorkspaceFileSystem.status,
                func.count(),
            ).group_by(
                WorkspaceFileSystem.knowledge_base_id,
                WorkspaceFileSystem.status,
            ).all()
            type_rows = query.with_entities(
                WorkspaceFileSystem.knowledge_base_id,
                WorkspaceFileSystem.file_suffix,
                WorkspaceFileSystem.file_type,
                func.count(),
            ).group_by(
                WorkspaceFileSystem.knowledge_base_id,
                WorkspaceFileSystem.file_suffix,
                WorkspaceFileSystem.file_type,
            ).all()
            folder_query = self._folder_query(
                db, kb_ids, catalog_by_kb, scope_folder_id, scope_include_subfolders,
            ).with_entities(
                WorkspaceFolder.knowledge_base_id,
                func.count(),
            )
            folder_rows = folder_query.group_by(WorkspaceFolder.knowledge_base_id).all()
            folder_counts = {kb: int(count) for kb, count in folder_rows}

            per_kb: Dict[str, Dict[str, Any]] = {
                kb: {
                    "knowledge_base_id": kb,
                    "file_count": 0,
                    "document_count": 0,
                    "folder_count": folder_counts.get(kb, 0),
                    "total_bytes": 0,
                    "status_counts": {},
                    "type_counts": {},
                }
                for kb in kb_ids
            }
            total_status: Dict[str, int] = {}
            total_types: Dict[str, int] = {}
            total_bytes = 0
            total_documents = 0
            for kb in kb_ids:
                file_count, byte_count = file_counts.get(kb, (0, 0))
                bucket = per_kb[kb]
                bucket["file_count"] = file_count
                bucket["total_bytes"] = byte_count
                bucket["document_count"] = document_counts.get(kb, 0)
                total_bytes += byte_count
                total_documents += int(bucket["document_count"])
            for kb, status, count in status_rows:
                status_label = self._status_label(status)
                count = int(count or 0)
                bucket = per_kb.setdefault(kb, {
                    "knowledge_base_id": kb,
                    "file_count": 0,
                    "document_count": 0,
                    "folder_count": folder_counts.get(kb, 0),
                    "total_bytes": 0,
                    "status_counts": {},
                    "type_counts": {},
                })
                bucket["status_counts"][status_label] = (
                    bucket["status_counts"].get(status_label, 0) + count
                )
                total_status[status_label] = total_status.get(status_label, 0) + count
            for kb, suffix, file_type, count in type_rows:
                type_key = self._normalise_suffix(suffix or file_type) or "unknown"
                count = int(count or 0)
                bucket = per_kb.setdefault(kb, {
                    "knowledge_base_id": kb,
                    "file_count": 0,
                    "document_count": 0,
                    "folder_count": folder_counts.get(kb, 0),
                    "total_bytes": 0,
                    "status_counts": {},
                    "type_counts": {},
                })
                bucket["type_counts"][type_key] = bucket["type_counts"].get(type_key, 0) + count
                total_types[type_key] = total_types.get(type_key, 0) + count

            kb_items = []
            total_files = 0
            total_folders = 0
            for kb in kb_ids:
                bucket = per_kb[kb]
                file_count = int(bucket["file_count"])
                total_files += file_count
                total_folders += int(bucket["folder_count"])
                kb_items.append({
                    "knowledge_base_id": kb,
                    "file_count": file_count,
                    "document_count": int(bucket.get("document_count") or 0),
                    "folder_count": int(bucket["folder_count"]),
                    "total_bytes": int(bucket["total_bytes"]),
                    "status_counts": dict(sorted(bucket["status_counts"].items())),
                    "type_counts": dict(sorted(bucket["type_counts"].items())),
                })
            return {
                "knowledge_base_ids": kb_ids,
                "total_files": total_files,
                "total_documents": total_documents,
                "total_folders": total_folders,
                "total_bytes": total_bytes,
                "status_counts": dict(sorted(total_status.items())),
                "type_counts": dict(sorted(total_types.items())),
                "knowledge_bases": kb_items,
            }
