#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""KnowledgeNavToolKit ── Chat Agent 工具编排器。"""

from __future__ import annotations

from functools import partial
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from loguru import logger
from sqlalchemy import and_

from src.client.llm.types import ToolSchema
from src.db.mysql.connection.factory import get_mysql_manager
from src.db.mysql.models.base.chunk_section_document import ChunkSectionDocument
from src.db.mysql.models.base.section_document import SectionDocument
from src.db.mysql.models.business.workspace_file_system import WorkspaceFileSystem
from src.retrieve.types.result import ChunkItem
from src.service.chat.chunk_alias_map import NavAliasMap
from src.service.chat.tools.handlers import ALL_TOOL_DEFINITIONS
from src.service.chat.tools.registry import BUILTIN_NAV_SCHEMAS, DEFAULT_NAV_TOOLS
from src.service.chat.tools.runtime import get_current_tool_call_id, set_current_tool_call_id
from src.service.knowledge.inline_scope import CatalogSelection
from src.service.knowledge.grants import delegation
from src.service.knowledge.kb_access import resolve_kb_scope


class KnowledgeNavToolKit:
    """知识库导航工具集（编排层）。

    各工具的具体实现位于 ``src/service/chat/tools/handlers/`` 下，
    新增工具时只需添加 handler 模块并在 ``handlers/__init__.py`` 注册。
    """

    _CHUNK_ID_ARG_KEYS: Sequence[str] = ("chunk_id",)
    _CHUNK_ID_LIST_ARG_KEYS: Sequence[str] = ("chunk_ids",)
    _SECTION_ID_ARG_KEYS: Sequence[str] = ("section_id", "parent_section_id")
    _DOCUMENT_ID_ARG_KEYS: Sequence[str] = ("document_id",)

    def __init__(
        self,
        supplemented_items: List[ChunkItem],
        *,
        enabled_tools: Optional[Sequence[str]] = None,
        alias_map: Optional[NavAliasMap] = None,
        retrieve_service: Optional[Any] = None,
        on_progress: Optional[
            Callable[..., Awaitable[None]]
        ] = None,
        user_id: str = "",
        knowledge_base_ids: Optional[List[str]] = None,
        scope_document_ids: Optional[List[str]] = None,
        documents_by_kb: Optional[dict[str, list[str]]] = None,
        catalog_by_kb: Optional[dict[str, CatalogSelection]] = None,
        scope_kind: str = "kb",
        scope_label: Optional[str] = None,
        scope_folder_id: Optional[str] = None,
        include_subfolders: bool = True,
        enable_route_planner: bool = False,
    ) -> None:
        self.supplemented = supplemented_items
        self.alias_map = alias_map
        self.retrieve_service = retrieve_service
        self.on_progress = on_progress
        self.user_id = user_id
        self.knowledge_base_ids = knowledge_base_ids or []
        self.enable_route_planner = enable_route_planner

        self.scope_document_ids: Optional[List[str]] = (
            list(scope_document_ids) if scope_document_ids is not None else None
        )
        self.scope_doc_id_set: frozenset = frozenset(self.scope_document_ids or [])
        self.documents_by_kb = documents_by_kb or {}
        self.catalog_by_kb = catalog_by_kb or {}
        self.scope_kind = scope_kind
        self.scope_folder_id = scope_folder_id
        self.include_subfolders = include_subfolders
        if scope_label:
            self.scope_label = scope_label
        elif scope_kind == "folder":
            self.scope_label = f"folder/{scope_label}"
        elif scope_kind == "document":
            self.scope_label = "document"
        else:
            self.scope_label = "kb"

        self.search_results: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[Dict[str, Any]]]] = {}
        self._result_counts: Dict[str, int] = {}
        self._execution_models: Dict[str, str] = {}
        self._capabilities: Dict[str, Any] = {}

        self._handlers: Dict[str, Callable[..., Awaitable[str]]] = {
            definition.name: partial(definition.handler, self)
            for definition in ALL_TOOL_DEFINITIONS
        }

        candidate = list(enabled_tools) if enabled_tools is not None else list(DEFAULT_NAV_TOOLS)
        unknown = [name for name in candidate if name not in self._handlers]
        if unknown:
            logger.warning(
                f"KnowledgeNavToolKit: 跳过未注册的 enabled_tools={unknown}; "
                f"已注册 handlers={sorted(self._handlers)}",
            )
        self._enabled: List[str] = [
            name for name in candidate if name in self._handlers
        ]

    @property
    def enabled_tools(self) -> List[str]:
        return list(self._enabled)

    def has(self, name: str) -> bool:
        return name in self._enabled

    def note_result_count(self, count: int) -> None:
        if count < 0:
            return
        tc_id = get_current_tool_call_id()
        if tc_id:
            self._result_counts[tc_id] = count

    def items_added_for(self, tool_call_id: str) -> int:
        return self._result_counts.pop(tool_call_id, 0) if tool_call_id else 0

    def note_execution_model(self, model: str) -> None:
        if not model:
            return
        tc_id = get_current_tool_call_id()
        if tc_id:
            self._execution_models[tc_id] = model

    def execution_model_for(self, tool_call_id: str) -> Optional[str]:
        if not tool_call_id:
            return None
        return self._execution_models.pop(tool_call_id, None)

    async def emit_progress(
        self,
        stage: str,
        *,
        model: Optional[str] = None,
        channel: str = "retrieval",
    ) -> None:
        if self.on_progress is None:
            return
        tc_id = get_current_tool_call_id()
        if not tc_id:
            return
        try:
            await self.on_progress(
                tc_id,
                stage,
                model=model,
                channel=channel,
            )
        except Exception:
            pass

    def schemas(self) -> List[ToolSchema]:
        index = {schema["function"]["name"]: schema for schema in BUILTIN_NAV_SCHEMAS}
        return [index[name] for name in self._enabled if name in index]

    async def call(
        self,
        name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        tool_call_id: str = "",
    ) -> str:
        if name not in self._enabled:
            return f"工具未启用或不可用: {name}"
        handler = self._handlers[name]
        set_current_tool_call_id(tool_call_id)
        unwrapped = self._unwrap_alias_in_args(args or {})

        catalog_tool = name in {
            "list_documents",
            "get_knowledge_base_overview",
            "get_document_info",
        }
        task = delegation.get()
        if task:
            await task.authorize_tool(catalog_tool)
        scope_msg = None if catalog_tool else self._enforce_scope(name, unwrapped)
        if scope_msg is not None:
            logger.info(
                f"工具 {name} 被 scope 守卫拦截: kind={self.scope_kind}, "
                f"label={self.scope_label}, reason={scope_msg!r}",
            )
            return scope_msg

        try:
            # 直接阅读/导航不像搜索工具那样经过 MetadataFilter，按解析后的锚点校验。
            if self.user_id and name not in (
                "grep_chunks",
                "search_knowledge_base",
                "list_documents",
                "get_knowledge_base_overview",
                "get_document_info",
            ):
                if not self._navigation_in_scope(unwrapped):
                    return "目标资料不在本轮可读范围内，请在当前范围重新检索。"
            result = await handler(**unwrapped)
            if task and (name in {"search_knowledge_base", "get_knowledge_base_overview"}
                         or (name == "grep_chunks" and not unwrapped.get("document_id"))
                         or (name == "list_documents" and not unwrapped.get("folder_id"))):
                task.queried_scope = True
            return result
        except TypeError as e:
            logger.warning(f"工具 {name} 入参不匹配: {type(e).__name__}")
            return f"工具 {name} 入参非法: {e}"
        except Exception as e:  # noqa: BLE001
            logger.warning(f"工具 {name} 执行异常: {e}")
            return f"工具执行失败: {e}"

    def _navigation_in_scope(self, args: Dict[str, Any]) -> bool:
        chunk_ids = set(args.get("chunk_ids") or [])
        if args.get("chunk_id"):
            chunk_ids.add(args["chunk_id"])
        section_id = args.get("section_id")
        document_id = args.get("document_id")
        with get_mysql_manager().get_session() as db:
            allowed = resolve_kb_scope(db, self.user_id, self.knowledge_base_ids)
            files = db.query(WorkspaceFileSystem).filter(
                WorkspaceFileSystem.knowledge_base_id.in_([kb.knowledge_base_id for kb in allowed]),
                WorkspaceFileSystem.deleted == 0,
            )
            if self.scope_doc_id_set:
                files = files.filter(WorkspaceFileSystem.document_id.in_(self.scope_doc_id_set))
            for kb, ids in self.documents_by_kb.items():
                files = files.filter((WorkspaceFileSystem.knowledge_base_id != kb) |
                                     WorkspaceFileSystem.document_id.in_(ids))
            if document_id:
                files = files.filter(WorkspaceFileSystem.document_id == document_id)
            if not chunk_ids and not section_id:
                return bool(document_id) and files.first() is not None

            relation = ChunkSectionDocument if chunk_ids else SectionDocument
            key = relation.chunk_id if chunk_ids else relation.section_id
            requested = chunk_ids or {section_id}
            rows = files.join(relation, and_(
                relation.document_id == WorkspaceFileSystem.document_id,
                relation.knowledge_base_id == WorkspaceFileSystem.knowledge_base_id,
            )).filter(relation.deleted == 0, key.in_(requested)).with_entities(key).all()
            return {row[0] for row in rows} == requested

    def _enforce_scope(
        self,
        name: str,
        args: Dict[str, Any],
    ) -> Optional[str]:
        # folder / document 两种 scope 都需要硬约束导航工具的 document_id 越界
        if self.scope_kind not in ("folder", "document"):
            return None

        if not self.scope_doc_id_set:
            scope_desc = (
                f"文件 {self.scope_label or '(未知)'}"
                if self.scope_kind == "document"
                else f"文件夹 {self.scope_label or '(未知)'}"
            )
            return (
                f"当前会话锁定在{scope_desc}，"
                "但该范围内没有可检索的文档。"
                "请告知用户：当前范围为空或文档尚未完成索引，"
                "无法基于知识回答；可建议用户上传文档或切换范围后再问。"
            )

        explicit_doc_id = args.get("document_id")
        if isinstance(explicit_doc_id, str) and explicit_doc_id:
            if explicit_doc_id not in self.scope_doc_id_set:
                scope_desc = (
                    f"document={self.scope_label}"
                    if self.scope_kind == "document"
                    else f"folder={self.scope_label}"
                )
                return (
                    f"document_id={explicit_doc_id} 不在当前 scope "
                    f"（{scope_desc}，共 "
                    f"{len(self.scope_doc_id_set)} 篇）内。"
                    "请先用 search_knowledge_base / drill_down 在本范围内"
                    "拿到合法的 document_id 后再调用本工具。"
                )
        return None

    def _unwrap_alias_in_args(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.alias_map is None or not args:
            return dict(args)
        out: Dict[str, Any] = dict(args)

        # chunk_id
        for key in self._CHUNK_ID_ARG_KEYS:
            value = out.get(key)
            if not isinstance(value, str) or not value:
                continue
            if not self.alias_map.is_alias(value):
                continue
            real = self.alias_map.resolve_alias(value)
            if real is not None:
                out[key] = real
                logger.debug(f"alias unwrap: {key} {value} -> {real[:16]}...")
            else:
                logger.warning(
                    f"alias unwrap 失败：{key}={value} 不在 alias_map 中；"
                    f"已知 size={self.alias_map.size}",
                )

        # chunk_ids
        for key in self._CHUNK_ID_LIST_ARG_KEYS:
            raw = out.get(key)
            if not isinstance(raw, list) or not raw:
                continue
            unwrapped: List[Any] = []
            for value in raw:
                if isinstance(value, str) and value and self.alias_map.is_alias(value):
                    real = self.alias_map.resolve_alias(value)
                    if real is not None:
                        unwrapped.append(real)
                        continue
                    logger.warning(
                        f"alias unwrap 失败（列表项）：{key} 中 {value} 不在 alias_map；"
                        f"size={self.alias_map.size}",
                    )
                unwrapped.append(value)
            out[key] = unwrapped

        # section_id / parent_section_id
        for key in self._SECTION_ID_ARG_KEYS:
            value = out.get(key)
            if not isinstance(value, str) or not value:
                continue
            if not self.alias_map.is_section_alias(value):
                continue
            real = self.alias_map.resolve_section_alias(value)
            if real is not None:
                out[key] = real
                logger.debug(f"section alias unwrap: {key} {value} -> {real[:16]}...")
            else:
                logger.warning(
                    f"section alias unwrap 失败：{key}={value} 不在 alias_map 中；"
                    f"已知 section_size={self.alias_map.section_size}",
                )

        # document_id
        for key in self._DOCUMENT_ID_ARG_KEYS:
            value = out.get(key)
            if not isinstance(value, str) or not value:
                continue
            if not self.alias_map.is_document_alias(value):
                continue
            real = self.alias_map.resolve_document_alias(value)
            if real is not None:
                out[key] = real
                logger.debug(f"document alias unwrap: {key} {value} -> {real[:16]}...")
            else:
                logger.warning(
                    f"document alias unwrap 失败：{key}={value} 不在 alias_map 中；"
                    f"已知 document_size={self.alias_map.document_size}",
                )

        return out

    def cap(self, key: str) -> Any:
        if not self._capabilities:
            from src.retrieve.capabilities.navigation import (
                ContextWindow,
                DrillDown,
                RollUp,
                Skeleton,
            )

            self._capabilities.update(
                {
                    "context_window": ContextWindow(),
                    "drill_down": DrillDown(),
                    "roll_up": RollUp(),
                    "skeleton": Skeleton(),
                },
            )
        return self._capabilities[key]
