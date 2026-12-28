"""Short-lived MCP authorization. A connection and a user id are not grants."""
import asyncio
import hashlib
import json
import secrets
import time
from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Literal, Self

from fastapi import HTTPException
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from src.db.mysql.connection.factory import get_mysql_manager
from src.db.redis.connection.factory import get_redis_manager
from src.service.knowledge.inline_scope import InlineScope, build_scope, load_targets
from src.service.knowledge.kb_access import readable_kbs, resolve_kb_scope
from src.utils.retrieval_trace import stage

Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Scope(Contract):
    mode: Literal["auto", "selected"]
    knowledge_base_ids: list[Id] = Field(default_factory=list)
    strict: bool = False


class Target(Contract):
    pos: int
    kb_id: Id
    kind: Literal["kb", "folder", "file"]
    id: Id | None = None

    def mention(self) -> str:
        suffix = "" if self.kind == "kb" else f"/{self.kind}/{self.id}"
        return f"[@{self.pos}](kb://{self.kb_id}{suffix})"


class Budget(Contract):
    deadline_at: AwareDatetime
    remaining_calls: int = Field(ge=0, le=12)


class GrantRequest(Contract):
    v: Literal[1]
    session_id: str = Field(min_length=1, max_length=255)
    turn_id: str = Field(min_length=1, max_length=128)
    scope: Scope
    targets: list[Target] = Field(max_length=200)
    budget: Budget

    @model_validator(mode="after")
    def validate_targets(self) -> Self:
        selected = self.scope.mode == "selected"
        if selected != bool(self.scope.knowledge_base_ids):
            raise ValueError("invalid selection")
        if self.scope.strict and not (selected or self.targets):
            raise ValueError("strict scope required")
        if len({(t.kb_id, t.kind, t.id) for t in self.targets}) > 20:
            raise ValueError("too many targets")
        for i, t in enumerate(self.targets):
            if i != t.pos or (t.kind == "kb") != (t.id is None):
                raise ValueError("invalid target")
            if selected and t.kb_id not in self.scope.knowledge_base_ids:
                raise ValueError("target outside selection")
        return self


def resolve_scope(user: str, body: GrantRequest, upper: list[str] | None,
                  pos: int | None, *, metadata: bool) -> InlineScope:
    if upper == [] or (pos is not None and not 0 <= pos < len(body.targets)):
        raise PermissionError
    with get_mysql_manager().get_session() as db:
        try:
            if upper is None and body.scope.mode == "auto" and body.targets:
                kbs = readable_kbs(db, user, list(dict.fromkeys(t.kb_id for t in body.targets)))
            else:
                kbs = resolve_kb_scope(db, user, upper if upper is not None else body.scope.knowledge_base_ids)
            allowed = [k.knowledge_base_id for k in kbs]
            if not allowed:
                raise PermissionError
            if not body.targets:
                return InlineScope("", allowed, {}, {}, {})
            refs = "\n".join(t.mention() for t in body.targets)
            # One read of all referenced rows serves every view checked below.
            selected = refs if pos is None else body.targets[pos].mention()
            rows = load_targets(
                db, user, allowed, refs, names={k.knowledge_base_id: k.knowledge_base_name for k in kbs},
                content_query=None if metadata else selected,
            )
            if pos is None:
                # A content view applies every metadata check and also requires indexed documents.
                return build_scope(refs, rows, metadata_only=metadata)
            # Validate all references even when this operation selects a subset.
            build_scope(refs, rows, metadata_only=True)
            return build_scope(selected, rows, metadata_only=metadata)
        except (HTTPException, ValueError) as exc:
            raise PermissionError from exc


def _key(namespace: str, value: str) -> str:
    return f"folio:knowledge:v1:{namespace}:{hashlib.sha256(value.encode()).hexdigest()}"


# Hints only locate Redis keys for batching. Never cache a grant or a permission decision.
_root_hints: OrderedDict[tuple[str, str], str] = OrderedDict()


def _remember(key: str, access: "Access") -> None:
    _root_hints[key, access.body.turn_id] = access.root
    if len(_root_hints) > 4096:
        _root_hints.popitem(last=False)


def file_coverage(targets: list[Target], scope: InlineScope, rows: list[dict]) -> list[int]:
    """A locator narrows the operation even when no explicit target_pos was supplied."""
    return [t.pos for t in targets if any(
        row["knowledge_base_id"] == t.kb_id and (
            t.kind == "kb" or (t.kind == "file" and t.id == row["file_id"])
            or (t.kind == "folder" and row.get("folder_id") in scope.descendants[t.kb_id, t.id])
        ) for row in rows
    )]


@dataclass
class Access:
    user: str
    body: GrantRequest
    upper: list[str]
    root: str
    expires: float
    grant_key: str | None = None

    @classmethod
    async def bind(cls, user: str, body: GrantRequest, expires: float) -> "Access":
        body = GrantRequest.model_validate(body.model_dump(include=set(GrantRequest.model_fields)))
        deadline = min(body.budget.deadline_at.timestamp(), expires)
        if not 0 < deadline - time.time() <= 121:
            raise PermissionError
        with stage("scope_bind"):
            scope = await asyncio.to_thread(resolve_scope, user, body, None, None, metadata=True)
        root = _key("root", json.dumps([user, body.session_id, body.turn_id]))
        redis = await get_redis_manager()
        value = {"user": user, "body": body.model_dump(mode="json"), "upper": scope.kb_ids,
                 "root": root, "expires": deadline}
        with stage("redis_bind"):
            await redis.execute("SET", root, json.dumps(value), nx=True, ex=180)
            access = await cls.load(root)
        if access.user != user or access.body != body or access.expires > expires:
            raise PermissionError
        return access

    @classmethod
    async def load(cls, root: str, *, key: str | None = None, consume: bool = False) -> "Access":
        redis = await get_redis_manager()
        async with redis.get_connection() as conn:
            pipe = conn.pipeline(transaction=True)
            pipe.get(root)
            pipe.exists(root + ":denied")
            if key:
                pipe.get(key)
            if consume:
                # All workers share the counter. Failed attempts never refund a slot.
                pipe.set(root + ":calls", "0", ex=180, nx=True)
                pipe.incr(root + ":calls")
            state = await pipe.execute()
        raw, denied = state[:2]
        if not raw or denied or (key and state[2] not in (root, root.encode())):
            raise PermissionError
        value = json.loads(raw)
        if value["root"] != root or time.time() >= value["expires"]:
            raise PermissionError
        body = GrantRequest.model_validate(value["body"])
        if consume and int(state[-1]) > body.budget.remaining_calls:
            raise TimeoutError
        return cls(**{**value, "body": body, "grant_key": key})

    async def issue(self) -> str:
        token = secrets.token_urlsafe(32)
        key = _key("mcp", token)
        redis = await get_redis_manager()
        await redis.execute("SET", key, self.root, ex=max(1, int(self.expires-time.time())))
        _remember(key, self)
        return token

    @classmethod
    async def from_token(cls, token: str, turn_id: str, *, consume: bool = False) -> "Access":
        if not token:
            raise PermissionError
        key = _key("mcp", token)
        root = _root_hints.get((key, turn_id))
        if root is None:
            # A different worker may have issued the grant. Verify the turn before charging it.
            redis = await get_redis_manager()
            root = await redis.execute("GET", key)
            if not root:
                raise PermissionError
            if isinstance(root, bytes):
                root = root.decode()
            access = await cls.load(root, key=key)
            if access.body.turn_id != turn_id:
                raise PermissionError
            _remember(key, access)
            if not consume:
                return access
        access = await cls.load(root, key=key, consume=consume)
        if access.body.turn_id != turn_id:
            raise PermissionError
        return access

    async def deny(self):
        redis = await get_redis_manager()
        await redis.execute("SET", self.root + ":denied", "1", ex=180)

    async def resolve(self, *, metadata: bool, pos: int | None = None) -> InlineScope:
        try:
            return await asyncio.to_thread(resolve_scope, self.user, self.body, self.upper, pos, metadata=metadata)
        except PermissionError:
            await self.deny()
            raise

    async def check(self, *, metadata: bool, pos: int | None = None, consume: bool = False):
        with stage("redis_recheck"):
            if await self.load(self.root, key=self.grant_key, consume=consume) != self:
                raise PermissionError
        with stage("scope_recheck"):
            return await self.resolve(metadata=metadata, pos=pos)


@dataclass
class Delegation:
    access: Access
    scope: InlineScope
    metadata: InlineScope
    prior_chunks: list[str] = field(default_factory=list)
    metadata_only: bool = False
    catalog_results: list[dict] = field(default_factory=list)
    content_read: bool = False
    queried_scope: bool = False

    async def authorize_tool(self, catalog: bool) -> None:
        if self.metadata_only and not catalog:
            raise PermissionError
        current = await self.access.check(metadata=catalog, consume=True)
        if current != (self.metadata if catalog else self.scope):
            await self.access.deny()
            raise PermissionError
        if not catalog:
            self.content_read = True


# Set only by the internal task endpoint; never populated from a chat request field.
delegation: ContextVar[Delegation | None] = ContextVar("knowledge_task", default=None)
