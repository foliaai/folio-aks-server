#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Knowledge catalog tools backed by relational metadata only."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Dict, Optional

from src.client.llm.types import ToolSchema
from src.service.chat.tools.base import ToolDefinition
from src.service.knowledge.catalog_service import KnowledgeCatalogService
from src.service.knowledge.grants import delegation

if TYPE_CHECKING:
    from src.service.chat.tools.kit import KnowledgeNavToolKit


def _service() -> KnowledgeCatalogService:
    return KnowledgeCatalogService()


def _format_size(size: int) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _doc_ref(kit: "KnowledgeNavToolKit", item: Dict[str, Any]) -> str:
    document_id = item.get("document_id")
    if not document_id:
        return "-"
    if kit.alias_map is not None:
        return kit.alias_map.alias_for_document(document_id)
    return str(document_id)


def _catalog_kwargs(kit: "KnowledgeNavToolKit") -> Dict[str, Any]:
    return {
        "user_id": kit.user_id,
        "knowledge_base_ids": kit.knowledge_base_ids,
        "documents_by_kb": kit.documents_by_kb,
        "catalog_by_kb": kit.catalog_by_kb,
        "scope_folder_id": kit.scope_folder_id if kit.scope_kind == "folder" else None,
        "scope_include_subfolders": kit.include_subfolders,
    }


def _format_file_line(kit: "KnowledgeNavToolKit", index: int, item: Dict[str, Any]) -> str:
    parts = [
        f"{index}. {item.get('file_name') or '(未命名文件)'}",
        f"file_id={item.get('file_id') or '-'}",
        f"document={_doc_ref(kit, item)}",
        f"知识库={item.get('knowledge_base_name') or item.get('knowledge_base_id') or '-'}",
        f"路径={item.get('folder_path') or '/'}",
        f"类型={item.get('file_suffix') or item.get('file_type') or '-'}",
        f"大小={_format_size(int(item.get('file_size') or 0))}",
        f"状态={item.get('status_label') or 'unknown'}",
        f"chunk={int(item.get('chunk_count') or 0)}",
        f"section={int(item.get('section_count') or 0)}",
    ]
    return "；".join(parts)


LIST_NAME = "list_documents"
LIST_SCHEMA: ToolSchema = {
    "type": "function",
    "function": {
        "name": LIST_NAME,
        "description": (
            "查询当前可读范围内的知识目录：文件列表、去重文档数、所在文件夹、"
            "类型、大小、索引状态和 chunk/section 计数。"
            "只读 MySQL 元数据，不做向量检索；优先用于「有什么文档/多少文件/列出 PDF/"
            "某文件是否存在」等目录问题。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "可选：按文件名子串过滤（大小写按数据库语义）",
                },
                "file_type": {
                    "type": "string",
                    "description": "可选：文件类型或后缀，如 pdf / .pdf / docx",
                },
                "status": {
                    "type": "string",
                    "description": "可选：uploaded/indexing/chunked/failed/all",
                },
                "folder_id": {
                    "type": "string",
                    "description": "可选：限制到某个文件夹；未知或无权限时返回错误说明",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "folder_id 过滤时是否包含子文件夹，默认 true",
                    "default": True,
                },
                "limit": {
                    "type": "integer",
                    "description": "每页文件条目数（1-50），默认 20",
                    "default": 20,
                    "minimum": 1,
                    "maximum": 50,
                },
                "offset": {
                    "type": "integer",
                    "description": "分页偏移，默认 0",
                    "default": 0,
                    "minimum": 0,
                },
            },
        },
    },
}


async def list_documents_handle(
    kit: "KnowledgeNavToolKit",
    keyword: Optional[str] = None,
    file_type: Optional[str] = None,
    status: Optional[str] = None,
    folder_id: Optional[str] = None,
    recursive: bool = True,
    limit: int = 20,
    offset: int = 0,
) -> str:
    try:
        result = await asyncio.to_thread(
            _service().list_documents,
            **{
                **_catalog_kwargs(kit),
                "keyword": keyword,
                "file_type": file_type,
                "status": status,
                "folder_id": folder_id,
                "recursive": recursive,
                "limit": limit,
                "offset": offset,
            },
        )
    except (LookupError, ValueError) as exc:
        return str(exc)

    items = result.get("items") or []
    if task := delegation.get():
        task.catalog_results.append(result)
    kit.note_result_count(int(result.get("returned_files") or 0))
    header = (
        f"知识目录：文件条目 {result['total_files']}，去重文档 {result['total_documents']}；"
        f"本次返回 {result['returned_files']} 条"
        f"（offset={result['offset']}，limit={result['limit']}，"
        f"has_more={str(result['has_more']).lower()}）。"
    )
    if not items:
        return header + "\n当前范围内没有符合条件的文件。"
    lines = [header]
    start = int(result.get("offset") or 0) + 1
    lines.extend(
        _format_file_line(kit, start + index, item)
        for index, item in enumerate(items)
    )
    return "\n".join(lines)


INFO_NAME = "get_document_info"
INFO_SCHEMA: ToolSchema = {
    "type": "function",
    "function": {
        "name": INFO_NAME,
        "description": (
            "按 document_id（可用目录工具返回的 dN）或 file_id 查询单个文件/文档的"
            "元数据、索引状态、chunk/section 计数和可用的文档摘要。"
            "只读元数据与摘要，不做向量检索。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "目标 document 的 ID 或目录工具返回的 dN alias",
                },
                "file_id": {
                    "type": "string",
                    "description": "目标文件条目 ID；同时提供时优先使用 file_id",
                },
            },
        },
    },
}


async def get_document_info_handle(
    kit: "KnowledgeNavToolKit",
    document_id: Optional[str] = None,
    file_id: Optional[str] = None,
) -> str:
    try:
        item = await asyncio.to_thread(
            _service().get_document_info,
            **{
                **_catalog_kwargs(kit),
                "document_id": document_id,
                "file_id": file_id,
            },
        )
    except (LookupError, ValueError) as exc:
        return str(exc)

    summary_text: Optional[str] = None
    if task := delegation.get():
        task.catalog_results.append({"items": [item], "total_files": 1, "total_documents": int(bool(item["document_id"]))})
    if item.get("document_id"):
        try:
            from src.db.mongodb.repositories.document_data_repository import (
                document_data_repository,
            )

            doc = await document_data_repository.get_by_id(item["document_id"])
            if doc is not None:
                summary_text = doc.get_summary_text()
        except Exception:
            summary_text = None

    kit.note_result_count(1)
    lines = [
        "文件/文档信息：",
        f"文件名：{item.get('file_name') or '-'}",
        f"file_id：{item.get('file_id') or '-'}",
        f"document：{_doc_ref(kit, item)}",
        f"知识库：{item.get('knowledge_base_name') or item.get('knowledge_base_id') or '-'}",
        f"路径：{item.get('folder_path') or '/'}",
        f"类型：{item.get('file_suffix') or item.get('file_type') or '-'}",
        f"大小：{_format_size(int(item.get('file_size') or 0))}",
        f"状态：{item.get('status_label') or 'unknown'}",
        f"chunk 数 {int(item.get('chunk_count') or 0)}",
        f"section 数 {int(item.get('section_count') or 0)}",
        f"同内容文件条目数：{int(item.get('related_file_count') or 0)}",
    ]
    if summary_text:
        lines.append(f"摘要：{summary_text}")
    else:
        lines.append("摘要：暂不可用")
    return "\n".join(lines)


OVERVIEW_NAME = "get_knowledge_base_overview"
OVERVIEW_SCHEMA: ToolSchema = {
    "type": "function",
    "function": {
        "name": OVERVIEW_NAME,
        "description": (
            "获取当前可读知识库范围的目录概览：文件条目、去重文档、文件夹、"
            "文件类型、索引状态和总大小。只读元数据，不做向量检索。"
        ),
        "parameters": {"type": "object", "properties": {}},
    },
}


async def get_overview_handle(kit: "KnowledgeNavToolKit") -> str:
    try:
        result = await asyncio.to_thread(
            _service().get_overview,
            **_catalog_kwargs(kit),
        )
    except (LookupError, ValueError) as exc:
        return str(exc)

    if task := delegation.get():
        task.catalog_results.append(result)
    kit.note_result_count(int(result.get("total_files") or 0))
    status = "、".join(
        f"{key}: {value}" for key, value in (result.get("status_counts") or {}).items()
    ) or "无"
    types = "、".join(
        f"{key}: {value}" for key, value in (result.get("type_counts") or {}).items()
    ) or "无"
    lines = [
        "知识库目录概览：",
        f"文件条目 {result['total_files']}；去重文档 {result['total_documents']}；"
        f"文件夹 {result['total_folders']}；总大小 {_format_size(int(result.get('total_bytes') or 0))}",
        f"状态：{status}",
        f"类型：{types}",
    ]
    for kb in result.get("knowledge_bases") or []:
        lines.append(
            f"- {kb['knowledge_base_id']}：文件 {kb['file_count']}，"
            f"去重文档 {kb['document_count']}，文件夹 {kb['folder_count']}，"
            f"大小 {_format_size(int(kb.get('total_bytes') or 0))}",
        )
    return "\n".join(lines)


LIST_DEFINITION = ToolDefinition(name=LIST_NAME, schema=LIST_SCHEMA, handler=list_documents_handle)
INFO_DEFINITION = ToolDefinition(name=INFO_NAME, schema=INFO_SCHEMA, handler=get_document_info_handle)
OVERVIEW_DEFINITION = ToolDefinition(name=OVERVIEW_NAME, schema=OVERVIEW_SCHEMA, handler=get_overview_handle)
