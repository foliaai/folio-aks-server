#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Deterministic user-facing answers for metadata-only catalog questions."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from src.db.mongodb.models.conversation.chat_message import Citation
from src.service.knowledge.catalog_router import CatalogIntent
from src.service.knowledge.catalog_service import KnowledgeCatalogService

if TYPE_CHECKING:
    from src.service.chat.chunk_alias_map import NavAliasMap

_PAGE_SIZE = 20


@dataclass(frozen=True)
class CatalogAnswer:
    text: str
    citations: List[Citation]
    result: Dict[str, Any]


def _format_size(size: int) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _catalog_kwargs(ctx: Any) -> Dict[str, Any]:
    return {
        "user_id": ctx.user_id,
        "knowledge_base_ids": ctx.knowledge_base_ids,
        "catalog_by_kb": ctx.catalog_by_kb,
        "scope_folder_id": ctx.folder_id if ctx.scope_kind == "folder" else None,
        "scope_include_subfolders": ctx.include_subfolders,
    }


def _file_citation(item: Dict[str, Any], alias_map: Optional[NavAliasMap], index: int) -> Citation:
    file_id = str(item.get("file_id") or "unknown")
    source_id = f"catalog:file:{file_id}"
    alias = alias_map.alias_for(source_id) if alias_map is not None else f"c{index}"
    preview = (
        f"文件元数据：{item.get('file_suffix') or item.get('file_type') or '-'} · "
        f"{_format_size(int(item.get('file_size') or 0))} · "
        f"状态 {item.get('status_label') or 'unknown'} · "
        f"路径 {item.get('folder_path') or '/'}"
    )
    return Citation(
        chunk_id=source_id,
        document_id=item.get("document_id"),
        knowledge_base_id=item.get("knowledge_base_id"),
        score=1.0,
        alias=alias,
        file_id=file_id,
        file_name=item.get("file_name"),
        preview=preview,
        source_type="file_metadata",
    )


def _catalog_citations(
    kb_ids: List[str],
    alias_map: Optional[NavAliasMap],
    result: Dict[str, Any],
) -> List[Citation]:
    citations: List[Citation] = []
    if "total_files" in result:
        preview = (
            f"知识目录查询结果：文件条目 {result['total_files']}，"
            f"去重文档 {result['total_documents']}"
        )
    else:
        preview = f"知识目录查询结果：文件夹 {result['total_folders']}"
    for index, kb_id in enumerate(kb_ids[:5], start=1):
        source_id = f"catalog:kb:{kb_id}"
        alias = alias_map.alias_for(source_id) if alias_map is not None else f"c{index}"
        citations.append(Citation(
            chunk_id=source_id,
            knowledge_base_id=kb_id,
            score=1.0,
            alias=alias,
            file_name="知识库目录",
            preview=preview,
            source_type="catalog_metadata",
        ))
    return citations


async def build_catalog_answer(
    *,
    ctx: Any,
    intent: CatalogIntent,
    alias_map: Optional[NavAliasMap],
) -> CatalogAnswer:
    """Build a deterministic catalog answer from relational metadata."""
    service = KnowledgeCatalogService()
    kwargs = _catalog_kwargs(ctx)
    offset = (intent.page - 1) * _PAGE_SIZE
    if intent.action in ("folders", "folder_count"):
        result = await asyncio.to_thread(
            service.list_folders, **kwargs, offset=offset,
            limit=_PAGE_SIZE if intent.action == "folders" else 0,
        )
        total = result["total_folders"]
        lines = [f"当前范围内共有 {total} 个文件夹。"]
        if intent.action == "folders" and total:
            if offset >= total:
                lines.append(f"第 {intent.page} 页超出范围。")
            lines.extend(f"{i}. {path}" for i, path in enumerate(result["items"], offset + 1))
            if offset + _PAGE_SIZE < total:
                lines.append(f"可继续查询第 {intent.page + 1} 页文件夹。")
        citations = _catalog_citations(result["knowledge_base_ids"], alias_map, result)
        return CatalogAnswer(text="\n".join(lines), citations=citations, result=result)

    kwargs["documents_by_kb"] = ctx.documents_by_kb
    if intent.action == "overview" and not (intent.file_type or intent.status):
        result = await asyncio.to_thread(service.get_overview, **kwargs)
        citations = _catalog_citations(
            list(result.get("knowledge_base_ids") or []), alias_map, result,
        )
        status = "、".join(
            f"{key} {value}" for key, value in (result.get("status_counts") or {}).items()
        ) or "无"
        text = (
            f"当前范围内共有 {result['total_files']} 个文件条目，"
            f"去重后 {result['total_documents']} 篇文档，"
            f"{result['total_folders']} 个文件夹。\n"
            f"索引状态分布：{status}。"
        )
        return CatalogAnswer(text=text, citations=citations, result=result)

    list_kwargs: Dict[str, Any] = {
        **kwargs,
        "limit": _PAGE_SIZE,
        "offset": offset,
        "status": intent.status,
    }
    if intent.file_type:
        list_kwargs["file_type"] = intent.file_type
    if intent.keyword:
        list_kwargs["keyword"] = intent.keyword
    result = await asyncio.to_thread(service.list_documents, **list_kwargs)
    items = list(result.get("items") or [])
    citations = [
        _file_citation(item, alias_map, index)
        for index, item in enumerate(items, start=1)
    ]

    if not items:
        citations = _catalog_citations(
            list(result.get("knowledge_base_ids") or []), alias_map, result,
        )
        if result["total_files"]:
            text = f"当前范围内共有 {result['total_files']} 个匹配文件，第 {intent.page} 页超出范围。"
        elif intent.keyword:
            text = f"当前范围内没有文件名包含“{intent.keyword}”的可见文件。"
        elif intent.file_type or intent.status:
            text = "当前范围内没有符合筛选条件的可见文件。"
        else:
            text = "当前范围内没有可见文件。"
        return CatalogAnswer(text=text, citations=citations, result=result)

    type_text = f"{intent.file_type} " if intent.file_type else ""
    if intent.action == "lookup":
        header = (
            f"当前范围内找到 {result['total_files']} 个文件名包含“{intent.keyword}”的文件条目"
        )
    else:
        header = f"当前范围内共有 {result['total_files']} 个{type_text}文件条目"
    header += f"（去重后 {result['total_documents']} 篇文档）"
    if intent.action == "overview":
        citations = _catalog_citations(result["knowledge_base_ids"], alias_map, result)
        return CatalogAnswer(text=header + "。", citations=citations, result=result)

    lines = [header + "："]
    for index, item in enumerate(items, start=offset + 1):
        details = [
            item.get("file_suffix") or item.get("file_type") or "未知类型",
            _format_size(int(item.get("file_size") or 0)),
            f"状态 {item.get('status_label') or 'unknown'}",
        ]
        if item.get("folder_path") and item.get("folder_path") != "/":
            details.append(f"路径 {item['folder_path']}")
        lines.append(
            f"{index}. {item.get('file_name') or '(未命名文件)'}"
            f"（{'，'.join(details)}）"
        )
    if result["has_more"]:
        lines.append(f"当前为第 {intent.page} 页，每页 {_PAGE_SIZE} 条；可继续指定页码查看。")
    return CatalogAnswer(text="\n".join(lines), citations=citations, result=result)
