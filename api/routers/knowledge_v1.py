"""Internal control plane. Tool operations are available only over MCP."""
import asyncio
import json
import time
from datetime import datetime, timezone

from auth_core.deps import get_current_user
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import Field

from api.routers.chat.turns import _get_service
from api.schemas.chat.turn import TurnRunRequest
from src.service.knowledge.catalog_answer import _catalog_citations, _file_citation
from src.service.knowledge.dependency_probe import dependency_probe
from src.service.knowledge.grants import Access, Delegation, GrantRequest, delegation, file_coverage, resolve_scope
from src.service.knowledge.inline_scope import render_task_references
from src.service.knowledge.mcp_server import require_service
from src.service.knowledge.operations import _match, _source_rows
from src.utils.retrieval_trace import observe, stage


def agent_only(request: Request):
    require_service(request.headers, "AGENT_AKS")


router = APIRouter(prefix="/internal/knowledge/v1", dependencies=[Depends(agent_only)])


class TaskRequest(GrantRequest):
    task: str = Field(min_length=1, max_length=16000)
    original_query: str = Field(min_length=1)
    call_id: str = Field(min_length=1, max_length=128)
    prior_refs: list[dict] = Field(default_factory=list, max_length=10)


async def _bind(body, user):
    try:
        return await Access.bind(user.user_id, body, float(user.claims.get("exp") or 0))
    except PermissionError:
        raise HTTPException(403, "SCOPE_DENIED") from None
    except Exception:
        raise HTTPException(503, "GRANT_STORE_UNAVAILABLE") from None


@router.post("/grants")
async def grants(body: GrantRequest, user=Depends(get_current_user)):
    with observe("grant", body.turn_id) as event:
        event["sample"] = dependency_probe.request()
        access = await _bind(body, user)
        with stage("redis_issue"):
            grant = await access.issue()
        return JSONResponse({"v": 1, "grant": grant,
                             "expires_at": datetime.fromtimestamp(access.expires, timezone.utc).isoformat()},
                            status_code=201, headers={"Cache-Control": "no-store"})


def _frame(name, data):
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _validate_refs(refs, task):
    if not refs:
        return []
    rows = await asyncio.to_thread(_source_rows, task.scope, task.access.user, [r["chunk_id"] for r in refs])
    return [_match(rows, {k: ref[k] for k in ("knowledge_base_id", "document_id", "file_id", "chunk_id")})
            for ref in refs]


async def _finish(data, task, body):
    access = task.access
    rows = []
    if await access.check(metadata=True) != task.metadata:
        raise PermissionError
    if task.content_read:
        if await access.check(metadata=False) != task.scope:
            raise PermissionError
        rows = await _validate_refs(data.get("citations", []), task)
    elif task.catalog_results:
        citations = []
        for result in task.catalog_results:
            items = result.get("items", [])
            rows.extend(items)
            citations.extend([_file_citation(item, None, i) for i, item in enumerate(items, 1)]
                             or _catalog_citations(task.scope.kb_ids, None, result))
        data.update(answer_kind="catalog", citations=[c.model_dump() for c in citations],
                    catalog_results=task.catalog_results)
    else:
        data.update(citations=[], answer="未取得资料依据。")
    coverage = ([t.pos for t in body.targets] if task.queried_scope and data.get("citations")
                else file_coverage(body.targets, task.scope, rows))
    return {**data, "v": 1, "turn_id": body.turn_id, "call_id": body.call_id,
            "coverage": coverage, "gaps": [t.pos for t in body.targets if t.pos not in coverage]}


@router.post("/tasks")
async def tasks(request: Request, body: TaskRequest, user=Depends(get_current_user)):
    access = await _bind(body, user)
    try:
        grant = request.headers.get("X-Folio-Knowledge-Grant")
        if grant and (await Access.from_token(grant, body.turn_id)).root != access.root:
            raise PermissionError
        metadata = await access.check(metadata=True)
        # A folder with no indexed files still has a valid, bounded catalog.
        metadata_only = False
        try:
            scope = await asyncio.to_thread(
                resolve_scope, access.user, access.body, access.upper, None, metadata=False,
            )
        except PermissionError:
            if await access.check(metadata=True) != metadata:
                raise
            metadata_only = True
            scope = metadata
        task = Delegation(access, scope, metadata, metadata_only=metadata_only)
        await _validate_refs(body.prior_refs, task)
        task.prior_chunks = [ref["chunk_id"] for ref in body.prior_refs]
        ordered = [(t.kb_id, None if t.kind == "kb" else t.kind, t.id) for t in body.targets]
        original = render_task_references(body.original_query, ordered, scope.query)
    except (PermissionError, KeyError):
        raise HTTPException(403, "SCOPE_DENIED") from None

    goal = body.task
    if body.targets:
        goal += "\n用户原句（仅用于理解引用关系，不追加任务）：" + original
    query = TurnRunRequest(query=goal, knowledge_base_ids=scope.kb_ids, strict=body.scope.strict)

    async def stream():
        token = delegation.set(task)
        try:
            async with asyncio.timeout(access.expires - time.time()):
                async for name, data in _get_service().run(query, access.user, trace_id=body.call_id):
                    if name == "result":
                        data = await _finish(data, task, body)
                    elif name == "error":
                        data = {"phase": "task", "error": "TASK_FAILED"}
                    elif body.scope.strict and name != "phase":
                        continue
                    yield _frame(name, data)
        except (PermissionError, KeyError):
            await access.deny()
            yield _frame("error", {"phase": "scope", "error": "SCOPE_DENIED"})
        except TimeoutError:
            yield _frame("error", {"phase": "budget", "error": "BUDGET_EXHAUSTED"})
        finally:
            delegation.reset(token)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})
