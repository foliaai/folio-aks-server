"""Structured knowledge operations. No chat session or model-generated locators."""
import asyncio

from sqlalchemy import and_

from api.routers.chat.ws import get_chat_service
from src.db.mongodb.repositories.document_data_repository import document_data_repository
from src.db.mysql.connection.factory import get_mysql_manager
from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument as Relation
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem as File
from src.service.chat.tools.handlers import grep_chunks
from src.service.chat.tools.handlers.read_chunks import read_texts
from src.service.chat.tools.handlers.search_knowledge_base import search_request
from src.service.chat.tools.helpers import extract_match_snippet
from src.service.chat.tools.kit import KnowledgeNavToolKit
from src.service.knowledge.catalog_service import KnowledgeCatalogService
from src.service.knowledge.inline_scope import InlineScope
from src.utils.retrieval_trace import stage

CATALOG = {"list_documents", "get_document_info", "get_knowledge_base_overview"}
catalog = KnowledgeCatalogService()


def _file_source(item):
    return {**{k: item[k] for k in ("knowledge_base_id", "file_id", "file_name", "document_id", "folder_id")},
            "source_type": "file_metadata", "chunk_id": "catalog:file:" + item["file_id"], "score": 1.0}


def _source_rows(scope, user, chunk_ids):
    with get_mysql_manager().get_session() as db:
        selectable, _ = catalog._base_file_query(
            db, user_id=user, knowledge_base_ids=scope.kb_ids, documents_by_kb=scope.documents,
            catalog_by_kb=scope.catalog,
        )
        rows = selectable.join(Relation, and_(
            Relation.document_id == File.document_id, Relation.knowledge_base_id == File.knowledge_base_id,
        )).filter(Relation.deleted == 0, Relation.chunk_id.in_(chunk_ids)).with_entities(
            File.knowledge_base_id, File.file_id, File.file_name, File.folder_id, File.document_id, Relation.chunk_id,
        ).order_by(File.file_id)
        return [dict(row._mapping) for row in rows]


def _match(rows, locator):
    for row in rows:
        if all(row[k] == v for k, v in locator.items()):
            return {**row, "source_type": "chunk", "score": 1.0}
    raise PermissionError


async def _file(args, kwargs):
    locator = args["file"]
    item = await asyncio.to_thread(catalog.get_document_info, **kwargs, file_id=locator["file_id"])
    if item["knowledge_base_id"] != locator["knowledge_base_id"]:
        raise PermissionError
    return item


async def _catalog(name, args, kwargs):
    if name == "list_documents":
        data = await asyncio.to_thread(catalog.list_documents, **kwargs, **args)
        sources = [_file_source(item) for item in data["items"]]
        for i, item in enumerate(data["items"]):
            item["source_keys"] = [f"s{i+1}"]
    elif name == "get_document_info":
        data = await _file(args, kwargs)
        sources = [_file_source(data)]
        data["source_keys"] = ["s1"]
        summary = None
        if data["document_id"]:
            doc = await document_data_repository.get_by_id(data["document_id"])
            summary = doc.get_summary_text() if doc else None
        data.update(summary=summary, summary_available=bool(summary))
    else:
        result = await asyncio.to_thread(catalog.get_overview, **kwargs)
        per_kb = result.pop("knowledge_bases")
        result.pop("knowledge_base_ids")
        data = {"totals": result, "per_kb": per_kb}
        sources = []
    if not sources:
        sources = [{"source_type": "catalog_metadata", "knowledge_base_id": kb,
                    "chunk_id": f"catalog:kb:{kb}", "score": 1.0} for kb in kwargs["knowledge_base_ids"]]
    return data, sources


async def _read(args, scope, user):
    ids = [c["chunk_id"] for c in args["chunks"]]
    with stage("source_lookup"):
        rows = await asyncio.to_thread(_source_rows, scope, user, ids)
    sources = [_match(rows, loc) for loc in args["chunks"]]
    with stage("read_texts"):
        texts = await read_texts(ids)
    start = args.get("offset_chars", 0)
    if start and len(ids) != 1:
        raise ValueError
    size = min(args.get("max_chars", 12000), 24000 // len(ids))
    items = []
    for i, cid in enumerate(ids):
        if cid not in texts:
            raise PermissionError
        text = texts[cid]
        if start > len(text):
            raise ValueError
        end = min(start + size, len(text))
        sources[i]["preview"] = text[start:end][:200]
        items.append({"text": text[start:end], "start": start, "end": end, "length": len(text),
                      "complete": end == len(text), "next_offset": end if end < len(text) else None,
                      "source_keys": [f"s{i+1}"]})
    return {"items": items}, sources


async def _find(name, args, scope, user, kwargs):
    kit = KnowledgeNavToolKit([], **kwargs)
    chunk_type = args.get("chunk_type")
    grep = name == "grep_chunks"
    top_k = args.get("top_k", 15 if grep else 10)
    file = None
    if grep:
        file = await _file(args, kwargs) if "file" in args else None
        if file and not file["document_id"]:
            raise ValueError
        if file:
            kit.knowledge_base_ids = [file["knowledge_base_id"]]
        with stage("filter"):
            filters = await asyncio.to_thread(grep_chunks._build_filters, kit,
                                             document_id=file["document_id"] if file else None, chunk_type=chunk_type)
        mode = args.get("mode", "literal")
        with stage("lexical"):
            items = await grep_chunks._run_lexical_search(
                resolved_mode=mode, query=args["query"], filters=filters, top_k=top_k)
    else:
        with stage("filter"):
            req = await asyncio.to_thread(search_request, kit, args["query_text"], top_k, chunk_type)
        response = await get_chat_service().retrieve_service.retrieve(req)
        items = list(response.pinned_evidence or []) + list(response.items or [])
    with stage("source_lookup"):
        rows = await asyncio.to_thread(_source_rows, scope, user, [item.chunk_id for item in items])
    hits, sources = [], []
    for item in items:
        locator = {key: getattr(item, key) for key in ("chunk_id", "knowledge_base_id", "document_id")
                   if getattr(item, key, None)}
        if not locator.get("chunk_id"):
            continue
        if file:
            locator["file_id"] = file["file_id"]
        source = _match(rows, locator)
        text = item.text or ""
        preview = (extract_match_snippet(text, args["query"], mode, context_chars=args.get("context_chars", 80))
                   if grep else text[:200])
        source.update(preview=preview[:200], score=item.score)
        page = (item.metadata or {}).get("page_index")
        if isinstance(page, int) and page >= 0:
            source["page_index"] = page
        sources.append(source)
        hits.append({"preview": preview, "truncated": preview != text, "score": item.score,
                     "source_keys": [f"s{len(sources)}"]})
    return {"hits": hits, "limit_reached": len(hits) >= top_k}, sources


async def execute(name: str, args: dict, scope: InlineScope, user: str) -> dict:
    if not scope.kb_ids:
        raise PermissionError
    kwargs = dict(user_id=user, knowledge_base_ids=scope.kb_ids, documents_by_kb=scope.documents,
                  catalog_by_kb=scope.catalog)
    if name in CATALOG:
        data, sources = await _catalog(name, args, kwargs)
    elif name == "read_chunks":
        data, sources = await _read(args, scope, user)
    elif name in {"search_knowledge_base", "grep_chunks"}:
        data, sources = await _find(name, args, scope, user, kwargs)
    else:
        raise ValueError
    for idx, source in enumerate(sources, 1):
        source["key"] = f"s{idx}"
    truncated = any(i.get("truncated") or i.get("complete") is False
                    for i in data.get("hits", data.get("items", [])))
    empty = data.get("items") == [] or data.get("hits") == []
    return {"data": data, "sources": sources, "kind": "catalog" if name in CATALOG else "content",
            "truncated": truncated, "status": "empty" if empty else "partial" if truncated else "ok"}
