"""Resolve homepage mentions against live KB records, preserving their sentence positions."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field

from fastapi import HTTPException
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem as File
from src.db.mysql.models.business.workspace_folder import WorkspaceFolder as Folder
from src.service.knowledge.kb_access import readable_kbs, resolve_kb_scope

_REF = re.compile(
    r"\[@(?:\\.|[^\\\]\n])+\]\(kb://([A-Za-z0-9_-]{1,64})(?:/(file|folder)/([A-Za-z0-9_-]{1,64}))?\)"
)


@dataclass
class CatalogSelection:
    """File entries and folder subtrees, before document deduplication."""

    file_ids: set[str] = field(default_factory=set)
    folder_ids: set[str] = field(default_factory=set)


@dataclass
class InlineScope:
    query: str
    kb_ids: list[str]
    # Only restricted libraries are present. Whole-library mentions have no document predicate.
    documents: dict[str, list[str]]
    files: dict[str, dict[str, str]]
    catalog: dict[str, CatalogSelection]
    descendants: dict[tuple[str, str], set[str]] = field(default_factory=dict)


def render_task_references(query: str, targets: list[tuple], labels: str) -> str:
    """Preserve positions; the task question never supplies the authorization targets."""
    if [m.groups() for m in _REF.finditer(query)] != targets:
        raise PermissionError
    replacements = iter(labels.split("\n"))
    return _REF.sub(lambda _: next(replacements), query)


def search_assets(db: Session, user_id: str, query: str, kb_ids: list[str]) -> list[dict]:
    """One bounded lookup per asset type, not one request per readable library."""
    requested = set(kb_ids)
    names = {kb.knowledge_base_id: kb.knowledge_base_name for kb in readable_kbs(db, user_id)
             if not requested or kb.knowledge_base_id in requested}
    if not names:
        return []
    items = []
    for model, kind, key, label in (
        (Folder, "folder", Folder.folder_id, Folder.folder_name),
        (File, "file", File.file_id, File.file_name),
    ):
        rows = db.query(model.knowledge_base_id, key, label, Folder.full_path).filter(
            model.deleted == 0, model.knowledge_base_id.in_(names),
        )
        if model is File:
            rows = rows.outerjoin(Folder, and_(
                Folder.knowledge_base_id == File.knowledge_base_id,
                Folder.folder_id == File.folder_id, Folder.deleted == 0,
            )).filter(File.document_id.isnot(None), File.document_id != "")
        if query.strip():
            rows = rows.filter(label.contains(query.strip(), autoescape=True))
        for kb, target, name, path in rows.order_by(model.create_time.desc(), key).limit(30):
            parent = (path or "").strip("/")
            if kind == "folder":
                parent = parent.rpartition("/")[0]
            items.append({"kind": kind, "id": target, "label": name, "kb_id": kb,
                          "kb_name": names[kb], "parent": parent})
    return items


@dataclass
class TargetRows:
    """Rows behind a set of references. Building views from them issues no queries."""

    allowed: list[str]
    names: dict[str, str]
    folders: dict[tuple[str, str], str]
    descendants: dict[tuple[str, str], set[str]]
    files: dict[tuple[str, str], tuple[str | None, str, str | None]]


def _parse(query: str) -> list[tuple]:
    targets = list(dict.fromkeys(m.groups() for m in _REF.finditer(query)))
    if not targets or len(targets) > 20 or "](kb://" in _REF.sub("", query):
        raise ValueError("知识引用无效或超过 20 项，请重新选择")
    return targets


def load_targets(
    db: Session, user_id: str, allowed: list[str], query: str, *,
    names: dict[str, str] | None = None, content_query: str | None = None,
) -> TargetRows:
    """``names`` are libraries the caller already resolved for this user in this session.
    Only folders in ``content_query`` need their documents expanded."""
    targets = _parse(query)
    ids = list(dict.fromkeys(kb for kb, _, _ in targets))
    if not set(ids).issubset(allowed):
        raise ValueError("引用不在所选知识库范围内")
    if names is None or not set(ids).issubset(names):
        try:
            names = {k.knowledge_base_id: k.knowledge_base_name for k in resolve_kb_scope(db, user_id, ids)}
        except HTTPException as exc:
            raise ValueError("引用的知识库已不可用") from exc

    # Walk actual parent links, not LIKE prefixes (names can contain %, _ or the same prefix).
    folder_kbs = {kb for kb, kind, _ in targets if kind == "folder"}
    folders = {}
    children = defaultdict(list)
    if folder_kbs:
        for kb, fid, parent, name in db.query(
            Folder.knowledge_base_id, Folder.folder_id, Folder.parent_folder_id, Folder.folder_name,
        ).filter(Folder.knowledge_base_id.in_(folder_kbs), Folder.deleted == 0):
            folders[kb, fid] = name
            children[kb, parent].append(fid)

    descendants = {}
    for kb, kind, fid in targets:
        if kind != "folder":
            continue
        if (kb, fid) not in folders:
            raise ValueError("引用的文件夹不存在或无权读取")
        seen, pending = set(), [fid]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(children[kb, node])
        descendants[kb, fid] = seen

    file_ids = [fid for _, kind, fid in targets if kind == "file"]
    # A catalog can filter by folder directly, including uploads with no document yet.
    folder_ids = set()
    if content_query:
        for kb, kind, fid in _parse(content_query):
            if kind == "folder":
                folder_ids.update(descendants[kb, fid])
    files = {}
    if file_ids or folder_ids:
        rows = db.query(File.knowledge_base_id, File.file_id, File.folder_id, File.file_name, File.document_id).filter(
            File.deleted == 0, File.knowledge_base_id.in_(ids),
            or_(File.file_id.in_(file_ids), File.folder_id.in_(folder_ids)),
        )
        for kb, fid, parent, name, did in rows:
            files[kb, fid] = (did, name, parent)
    return TargetRows(allowed, names, folders, descendants, files)


def build_scope(query: str, rows: TargetRows, *, metadata_only: bool = False) -> InlineScope:
    """View of ``query``'s references (all or a subset of the loaded ones)."""
    targets = _parse(query)
    ids = list(dict.fromkeys(kb for kb, _, _ in targets))
    if not set(ids).issubset(rows.allowed):
        raise ValueError("引用不在所选知识库范围内")
    files, by_folder = {}, defaultdict(list)
    for (kb, fid), (did, name, parent) in rows.files.items():
        if did or metadata_only:
            files[kb, fid] = (did, name)
        if did:
            by_folder[kb, parent].append((did, fid))
    descendants = {(kb, fid): rows.descendants[kb, fid] for kb, kind, fid in targets if kind == "folder"}
    names, folders = rows.names, rows.folders

    whole = {kb for kb, kind, _ in targets if not kind}
    catalog = {kb: CatalogSelection() for kb in ids if kb not in whole}
    selected: dict[str, dict[str, str]] = defaultdict(dict)
    labels = {}
    for kb, kind, fid in targets:
        info = {"知识库": names[kb]}
        if kind == "file":
            if (kb, fid) not in files:
                raise ValueError("引用的文件已不可用或尚未完成索引")
            did, name = files[kb, fid]
            if kb in catalog:
                catalog[kb].file_ids.add(fid)
            if did:
                selected[kb][did] = fid
            info.update({"文件": name, "document_id": did})
        elif kind == "folder":
            if kb in catalog:
                catalog[kb].folder_ids.update(descendants[kb, fid])
            info["文件夹（含子目录）"] = folders[kb, fid]
            if not metadata_only:
                pairs = [pair for child in sorted(descendants[kb, fid]) for pair in by_folder[kb, child]]
                if not pairs:
                    raise ValueError("引用的文件夹暂无已索引资料")
                for did, file_id in pairs:
                    selected[kb].setdefault(did, file_id)
                info["文档数"] = len({d for d, _ in pairs})
                # Distinguish small folders being compared without expanding large trees in the prompt.
                if len(pairs) <= 5:
                    info["document_ids"] = [did for did, _ in pairs]
        labels[kb, kind, fid] = "@" + json.dumps(info, ensure_ascii=False)
    return InlineScope(
        query=_REF.sub(lambda match: labels[match.groups()], query),
        kb_ids=ids,
        documents={kb: sorted(docs) for kb, docs in selected.items() if kb not in whole},
        files=dict(selected),
        catalog=catalog,
        descendants=descendants,
    )


def resolve_inline_scope(
    db: Session, user_id: str, allowed: list[str], query: str, *, metadata_only: bool = False,
) -> InlineScope:
    rows = load_targets(db, user_id, allowed, query, content_query=None if metadata_only else query)
    return build_scope(query, rows, metadata_only=metadata_only)
