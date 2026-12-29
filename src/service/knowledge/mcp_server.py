"""Folio-only MCP Streamable HTTP provider. Connections carry no navigation state."""
import asyncio
import json
import os
import secrets
import time

from fastapi import HTTPException
from jsonschema import Draft202012Validator
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.transport_security import TransportSecuritySettings
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

from src.service.knowledge.dependency_probe import dependency_probe
from src.service.knowledge.grants import Access, file_coverage
from src.service.knowledge.operations import CATALOG, execute
from src.utils.retrieval_trace import observe, stage


def _object(fields, required=()):
    return {"type": "object", "properties": fields, "required": list(required), "additionalProperties": False}


def _integer(low, high):
    return {"type": "integer", "minimum": low, "maximum": high}


def _string(size):
    return {"type": "string", "minLength": 1, "maxLength": size}


def _tool(name, description, fields, required=()):
    return types.Tool(
        name=name, description=description, input_schema=_object(fields, required),
        output_schema={"type": "object", "properties": {"v": {"const": 1}}, "required": ["v"]},
        annotations=types.ToolAnnotations(read_only_hint=True),
    )


_file = {"knowledge_base_id": _string(64), "file_id": _string(255)}
_locator = {**_file, "document_id": _string(255), "chunk_id": _string(255)}
_target = {"target_pos": _integer(0, 199)}
_search = {**_target, "top_k": _integer(1, 30),
           "chunk_type": {"type": "string", "enum": ["text", "image", "table", "code_block"]}}
definitions = {t.name: t for t in (
    _tool("list_documents", "列出文件与索引状态。默认每页20条，offset从0起。", {
        **_target, "keyword": _string(255), "file_type": _string(64), "recursive": {"type": "boolean"},
        "status": {"type": "string", "enum": ["all", "uploaded", "indexing", "chunked", "failed"]},
        "limit": _integer(1, 50), "offset": _integer(0, 2**31-1)}),
    _tool("get_knowledge_base_overview", "统计文件、去重文档、目录、类型与索引状态。", _target),
    _tool("get_document_info", "查单个文件信息及已有摘要，摘要仅用于定位。", {
        "file": _object(_file, _file)}, ["file"]),
    _tool("search_knowledge_base", "语义检索原文预览，预览不完整时补读。", {
        **_search, "query_text": _string(2000)}, ["query_text"]),
    _tool("read_chunks", "按命中定位批量补读正文，续读单段传next_offset为offset_chars。", {
        "chunks": {"type": "array", "items": _object(_locator, _locator), "minItems": 1, "maxItems": 10},
        "offset_chars": _integer(0, 2**31-1), "max_chars": _integer(1, 12000)}, ["chunks"]),
    _tool("grep_chunks", "精确定位型号、术语和数值，结果有上限。", {
        **_search, "query": _string(500), "file": _object(_file, _file), "context_chars": _integer(20, 300),
        "mode": {"type": "string", "enum": ["literal", "regex", "boolean"]}}, ["query"]),
)}
_validators = {name: Draft202012Validator(tool.input_schema) for name, tool in definitions.items()}


async def list_tools(ctx, params):
    return types.ListToolsResult(tools=list(definitions.values()))


async def call_tool(ctx, params):
    meta = params.meta or {}
    name = params.name if params.name in definitions else "unknown"
    with observe(name, meta.get("folio.ai/turn_id"), meta.get("folio.ai/call_id")) as event:
        event["sample"] = dependency_probe.request()
        result = await _call_tool(ctx, params)
        data = result.structured_content
        event["status"] = data["error"]["code"] if result.is_error else data["status"]
        return result


async def _call_tool(ctx, params):
    started = time.monotonic()
    meta = params.meta or {}
    turn, call = meta.get("folio.ai/turn_id"), meta.get("folio.ai/call_id")
    result = {"v": 1, "turn_id": turn, "call_id": call, "tool": params.name}
    args = dict(params.arguments or {})
    access = None
    code = None
    try:
        if not turn or not call or params.name not in definitions or not _validators[params.name].is_valid(args):
            raise ValueError
        with stage("redis_pre"):
            access = await Access.from_token(ctx.request.headers.get("X-Folio-Knowledge-Grant", ""), turn, consume=True)
        pos = args.pop("target_pos", None)
        metadata = params.name in CATALOG
        async with asyncio.timeout(access.expires - time.time()):
            with stage("scope_pre"):
                scope = await access.resolve(metadata=metadata, pos=pos)
            with stage("operation"):
                payload = await execute(params.name, args, scope, access.user)
            with stage("recheck"):
                if await access.check(metadata=metadata, pos=pos) != scope:
                    raise PermissionError
        if pos is not None:
            coverage = [pos]
        elif "file" in args or "chunks" in args:
            coverage = file_coverage(access.body.targets, scope, payload["sources"])
        else:
            coverage = [t.pos for t in access.body.targets]
        for source in payload["sources"]:
            source.pop("folder_id", None)
        if len(json.dumps(payload, ensure_ascii=False).encode()) > 255 * 1024:
            code = "RESULT_TOO_LARGE"
        else:
            result.update(payload, coverage=coverage, elapsed_ms=round((time.monotonic()-started)*1000))
    except (PermissionError, HTTPException, LookupError):
        if access:
            await access.deny()
        code = "SCOPE_DENIED"
    except ValueError:
        code = "INVALID_ARGUMENT"
    except TimeoutError:
        code = "BUDGET_EXHAUSTED"
    except Exception:
        code = "AKS_UNAVAILABLE"
    if code:
        result["error"] = {"code": code, "message": code}
    return types.CallToolResult(is_error=bool(code), structured_content=result,
                                content=[types.TextContent(type="text", text=code or result["status"])])


def require_service(headers, role):
    expected = os.getenv(f"KNOWLEDGE_{role}_TOKEN", "")
    if not expected or not secrets.compare_digest(expected.encode(), headers.get("X-Folio-Workload", "").encode()):
        raise HTTPException(403, "FORBIDDEN")


server = Server("folio-knowledge", on_list_tools=list_tools, on_call_tool=call_tool)
transport = server.streamable_http_app(
    streamable_http_path="/mcp", stateless_http=True, json_response=True,
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=os.getenv("KNOWLEDGE_MCP_HOSTS", "localhost:*,127.0.0.1:*,aks:8000").split(","),
        allowed_origins=[],
    ),
)


async def internal_mcp(scope, receive, send):
    headers = Headers(scope=scope)
    try:
        require_service(headers, "SKILL_AKS")
    except HTTPException:
        await JSONResponse({"detail": "FORBIDDEN"}, status_code=403)(scope, receive, send)
        return
    await transport(scope, receive, send)
