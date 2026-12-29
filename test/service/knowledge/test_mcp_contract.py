"""AC-AKS-002/003/004: use real catalog, permission and relation queries."""
import asyncio
import json
import os
import unittest
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import test_catalog_service as catalog
import httpx2
from fastapi import HTTPException
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from sqlalchemy import event
from src.service.knowledge.grants import Access, GrantRequest, _key, _root_hints, resolve_scope
from src.service.knowledge.mcp_server import call_tool, definitions, internal_mcp, require_service, server
from src.service.knowledge.operations import execute


class ContractTest(unittest.TestCase):
    setUp = catalog.KnowledgeCatalogServiceTest.setUp
    seed = catalog.KnowledgeCatalogServiceTest.seed
    seed_file = catalog.KnowledgeCatalogServiceTest.seed_file

    def test_internal_routes_require_distinct_workload_tokens(self):
        with patch.dict(os.environ, KNOWLEDGE_AGENT_AKS_TOKEN="agent", KNOWLEDGE_SKILL_AKS_TOKEN="skill"):
            for role, valid, other in (("AGENT_AKS", "agent", "skill"), ("SKILL_AKS", "skill", "agent")):
                require_service({"X-Folio-Workload": valid}, role)
                for invalid in ("", other):
                    with self.assertRaises(HTTPException) as caught:
                        require_service({"X-Folio-Workload": invalid}, role)
                    self.assertEqual(caught.exception.status_code, 403)
                del os.environ[f"KNOWLEDGE_{role}_TOKEN"]
                with self.assertRaises(HTTPException):
                    require_service({"X-Folio-Workload": valid}, role)

    def scope(self, file_id="f-copy"):
        body = GrantRequest(
            v=1, turn_id="root", session_id="s", scope={"mode": "selected", "knowledge_base_ids": ["team"]},
            targets=[{"pos": 0, "kb_id": "team", "kind": "file", "id": file_id}],
            budget={"deadline_at": datetime.now(timezone.utc) + timedelta(seconds=60), "remaining_calls": 12},
        )
        self.enterContext(patch("src.service.knowledge.grants.get_mysql_manager",
                                return_value=SimpleNamespace(get_session=self.sessions)))
        self.enterContext(patch("src.service.knowledge.operations.get_mysql_manager",
                                return_value=SimpleNamespace(get_session=self.sessions)))
        return resolve_scope("me", body, ["team"], None, metadata=True)

    def test_discovery_and_scope(self):
        self.assertEqual(len(definitions), 6)
        data = asyncio.run(execute("list_documents", {}, self.scope(), "me"))
        self.assertEqual([s["file_id"] for s in data["sources"]], ["f-copy"])
        self.assertEqual(data["data"]["total_files"], 1)
        with self.assertRaises(PermissionError):
            self.scope("f-private")

    def test_narrowing_revalidates_other_targets_and_repeated_positions(self):
        """AC-AKS-003: a deleted comparison target must not turn into a smaller search."""
        self.scope()
        body = GrantRequest(
            v=1, turn_id="root", session_id="s", scope={"mode": "auto"},
            targets=[{"pos": pos, "kb_id": "team", "kind": "file", "id": fid}
                     for pos, fid in enumerate(("f-copy", "f-root", "f-copy"))],
            budget={"deadline_at": datetime.now(timezone.utc) + timedelta(seconds=60), "remaining_calls": 12},
        )
        selected = resolve_scope("me", body, ["team"], 2, metadata=False)
        self.assertEqual(selected.files["team"]["doc-1"], "f-copy")
        with self.sessions.begin() as db:
            db.query(catalog.WorkspaceFileSystem).filter_by(file_id="f-root").one().deleted = 1
        with self.assertRaises(PermissionError):
            resolve_scope("me", body, ["team"], 2, metadata=False)
        with self.assertRaises(PermissionError):
            resolve_scope("me", body, [], None, metadata=True)

    def test_mcp_transport(self):
        scope = self.scope()
        access = SimpleNamespace(check=AsyncMock(return_value=scope), resolve=AsyncMock(return_value=scope), user="me",
                                 expires=(datetime.now(timezone.utc) + timedelta(seconds=40)).timestamp())

        async def run():
            async with server.session_manager.run(), httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=internal_mcp),
                headers={"X-Folio-Workload": "fixture", "X-Folio-Knowledge-Grant": "grant"},
            ) as http, Client(streamable_http_client("http://localhost:8000/mcp", http_client=http)) as client:
                self.assertEqual(len((await client.list_tools()).tools), 6)
                out = await client.call_tool("list_documents", {"target_pos": 0},
                                             meta={"folio.ai/turn_id": "root", "folio.ai/call_id": "one"})
                self.assertEqual(out.structured_content["data"]["total_files"], 1)
                self.assertFalse(out.is_error)
        with patch.dict(os.environ, KNOWLEDGE_SKILL_AKS_TOKEN="fixture"), patch(
            "src.service.knowledge.mcp_server.Access.from_token", return_value=access,
        ) as resolve:
            asyncio.run(run())
            resolve.assert_awaited_once_with("grant", "root", consume=True)

    def test_mixed_batch_rejected_before_read(self):
        loc = dict(knowledge_base_id="team", document_id="doc-1", file_id="f-copy", chunk_id="chunk-doc1-0")
        with patch("src.service.knowledge.operations.read_texts", new_callable=AsyncMock) as read:
            read.return_value = {"chunk-doc1-0": "0123456789"}
            with self.assertRaises(PermissionError):
                asyncio.run(execute("read_chunks", {"chunks": [loc, dict(loc, file_id="f-root")]}, self.scope(), "me"))
            read.assert_not_called()
            result = asyncio.run(execute("read_chunks", {"chunks": [loc], "max_chars": 3}, self.scope(), "me"))
            self.assertEqual(result["data"]["items"][0]["next_offset"], 3)
            self.assertTrue(result["truncated"])

    def test_single_file_read_does_not_cover_other_copy(self):
        """AC-E2E-002: a chunk in one copy cannot prove the other file was queried."""
        self.scope()
        body = GrantRequest(
            v=1, turn_id="root", session_id="s", scope={"mode": "auto"},
            targets=[{"pos": 0, "kb_id": "team", "kind": "file", "id": "f-copy"},
                     {"pos": 1, "kb_id": "team", "kind": "file", "id": "f-root"},
                     {"pos": 2, "kb_id": "team", "kind": "folder", "id": "child"}],
            budget={"deadline_at": datetime.now(timezone.utc) + timedelta(seconds=60), "remaining_calls": 12},
        )
        scope = resolve_scope("me", body, ["team"], None, metadata=False)
        access = SimpleNamespace(body=body, user="me", check=AsyncMock(return_value=scope),
                                 resolve=AsyncMock(return_value=scope),
                                 expires=body.budget.deadline_at.timestamp())
        loc = dict(knowledge_base_id="team", document_id="doc-1", file_id="f-copy", chunk_id="chunk-doc1-0")
        params = SimpleNamespace(name="read_chunks", arguments={"chunks": [loc]},
                                 meta={"folio.ai/turn_id": "root", "folio.ai/call_id": "one"})
        with patch("src.service.knowledge.mcp_server.Access.from_token", return_value=access), patch(
            "src.service.knowledge.operations.read_texts", return_value={"chunk-doc1-0": "text"},
        ):
            out = asyncio.run(call_tool(SimpleNamespace(request=SimpleNamespace(headers={})), params))
        self.assertEqual(out.structured_content["coverage"], [0, 2])


class Redis:
    """Counts network round trips: one per command, one per pipeline execution."""

    def __init__(self):
        self.values, self.trips = {}, 0

    def apply(self, command, key, *args, **kwargs):
        if command == "SET":
            if kwargs.get("nx") and key in self.values:
                return None
            self.values[key] = args[0]
            return True
        if command == "INCR":
            self.values[key] = int(self.values.get(key, 0)) + 1
            return self.values[key]
        if command == "EXISTS":
            return int(key in self.values)
        assert command == "GET"
        return self.values.get(key)

    async def execute(self, command, key, *args, **kwargs):
        self.trips += 1
        return self.apply(command, key, *args, **kwargs)

    @asynccontextmanager
    async def get_connection(self):
        redis = self

        class Pipeline:
            def __init__(self):
                self.queued = []

            def __getattr__(self, name):
                return lambda key, *args, **kwargs: self.queued.append((name.upper(), key, args, kwargs))

            async def execute(self):
                redis.trips += 1
                return [redis.apply(c, k, *a, **kw) for c, k, a, kw in self.queued]

        yield SimpleNamespace(pipeline=lambda transaction=False: Pipeline())


class CallCostTest(unittest.TestCase):
    """A tool call pays bounded authorization overhead, without weakening its checks."""

    setUp = catalog.KnowledgeCatalogServiceTest.setUp
    seed = catalog.KnowledgeCatalogServiceTest.seed
    seed_file = catalog.KnowledgeCatalogServiceTest.seed_file

    def call(self, token, turn, name="search_knowledge_base", args=None, effect=None):
        payload = {"data": {"hits": []}, "sources": [], "kind": "content", "status": "empty", "truncated": False}

        async def execute(*_):
            if effect:
                effect()
            return payload

        self.redis.trips, self.sql[:] = 0, []
        params = SimpleNamespace(name=name, arguments=dict(args or {"query_text": "x"}),
                                 meta={"folio.ai/turn_id": turn, "folio.ai/call_id": "c"})
        ctx = SimpleNamespace(request=SimpleNamespace(headers={"X-Folio-Knowledge-Grant": token}))
        with patch("src.service.knowledge.mcp_server.execute", execute):
            out = asyncio.run(call_tool(ctx, params)).structured_content
        return out.get("error", {}).get("code"), self.redis.trips, len(self.sql)

    def grant(self, turn, targets, calls=12):
        if not hasattr(self, "sql"):
            self.sql = []
            event.listen(self.sessions.kw["bind"], "before_cursor_execute", lambda *a: self.sql.append(a[2]))
        self.redis = Redis()
        for name in ("grants", "operations"):
            self.enterContext(patch(f"src.service.knowledge.{name}.get_mysql_manager",
                                    return_value=SimpleNamespace(get_session=self.sessions)))
        self.enterContext(patch("src.service.knowledge.grants.get_redis_manager", AsyncMock(return_value=self.redis)))
        body = GrantRequest(v=1, turn_id=turn, session_id="s", scope={"mode": "auto"}, targets=targets,
                            budget={"deadline_at": datetime.now(timezone.utc) + timedelta(seconds=60),
                                    "remaining_calls": calls})
        access = asyncio.run(Access.bind("me", body, (datetime.now(timezone.utc) + timedelta(seconds=90)).timestamp()))
        return asyncio.run(access.issue()), access

    def test_round_trips_and_permission_queries_are_bounded(self):
        file_and_folder = [{"pos": 0, "kb_id": "team", "kind": "file", "id": "f-copy"},
                           {"pos": 1, "kb_id": "team", "kind": "folder", "id": "child"}]
        for turn, targets, args, sql_limit in [
            ("kb", [{"pos": 0, "kb_id": "team", "kind": "kb"}], None, 4),
            ("auto", [], None, 4),
            ("pos", file_and_folder, {"query_text": "x", "target_pos": 0}, 8),
            ("all", file_and_folder, None, 8),
        ]:
            token, _ = self.grant(turn, targets)
            issued = self.call(token, turn, args=args)
            _root_hints.pop((_key("mcp", token), turn))
            cold, warm = self.call(token, turn, args=args), self.call(token, turn, args=args)
            self.assertEqual((issued[0], cold[0], warm[0]), (None, None, None), turn)
            # Baseline before P0: 9 round trips and up to 18 permission statements per call.
            self.assertLessEqual(cold[1], 4, turn)
            self.assertLessEqual(issued[1], 2, turn)
            self.assertLessEqual(warm[1], 2, turn)
            self.assertLessEqual(warm[2], sql_limit, turn)

    def test_denial_budget_and_lost_root_still_fail_closed(self):
        token, access = self.grant("deny", [{"pos": 0, "kb_id": "team", "kind": "kb"}], calls=2)
        self.assertIsNone(self.call(token, "deny")[0])
        self.assertIsNone(self.call(token, "deny")[0])
        self.assertEqual(self.call(token, "deny")[0], "BUDGET_EXHAUSTED")
        token, access = self.grant("denied", [{"pos": 0, "kb_id": "team", "kind": "kb"}])
        self.assertIsNone(self.call(token, "denied")[0])
        asyncio.run(access.deny())
        self.assertEqual(self.call(token, "denied")[0], "SCOPE_DENIED")
        token, access = self.grant("lost", [{"pos": 0, "kb_id": "team", "kind": "kb"}])
        self.assertIsNone(self.call(token, "lost")[0])
        del self.redis.values[access.root]
        self.assertEqual(self.call(token, "lost")[0], "SCOPE_DENIED")
        self.assertEqual(self.call(token, "other-turn")[0], "SCOPE_DENIED")

    def test_revocation_during_execution_and_other_targets_are_rechecked(self):
        targets = [{"pos": 0, "kb_id": "team", "kind": "file", "id": "f-copy"},
                   {"pos": 1, "kb_id": "team", "kind": "file", "id": "f-root"}]

        def delete(file_id):
            with self.sessions.begin() as db:
                db.query(catalog.WorkspaceFileSystem).filter_by(file_id=file_id).one().deleted = 1

        token, _ = self.grant("revoke", targets)
        self.assertEqual(self.call(token, "revoke", args={"query_text": "x", "target_pos": 0},
                                   effect=lambda: delete("f-copy"))[0], "SCOPE_DENIED")
        self.assertEqual(self.call(token, "revoke", args={"query_text": "x", "target_pos": 0})[0], "SCOPE_DENIED")
        with self.sessions.begin() as db:
            db.query(catalog.WorkspaceFileSystem).filter_by(file_id="f-copy").one().deleted = 0
        token, _ = self.grant("other", targets)
        delete("f-root")
        self.assertEqual(self.call(token, "other", args={"query_text": "x", "target_pos": 0})[0], "SCOPE_DENIED")

    def test_token_and_root_remain_authoritative(self):
        """AC-AKS-003: even a just-issued token must still exist in Redis."""
        token, access = self.grant("missing", [])
        del self.redis.values[_key("mcp", token)]
        with self.assertRaises(PermissionError):
            asyncio.run(Access.from_token(token, "missing"))
        self.assertEqual(self.call(token, "missing")[0], "SCOPE_DENIED")

        token, access = self.grant("expired", [])
        record = json.loads(self.redis.values[access.root])
        record["expires"] = 0
        self.redis.values[access.root] = json.dumps(record)
        self.assertEqual(self.call(token, "expired")[0], "SCOPE_DENIED")

        token, access = self.grant("removed", [])
        self.assertEqual(self.call(token, "removed", effect=lambda: self.redis.values.pop(
            _key("mcp", token)))[0], "SCOPE_DENIED")

    def test_wrong_turn_does_not_spend_budget(self):
        token, _ = self.grant("mine", [], calls=1)
        self.assertEqual(self.call(token, "other")[0], "SCOPE_DENIED")
        self.assertIsNone(self.call(token, "mine")[0])
        self.assertEqual(self.call(token, "mine")[0], "BUDGET_EXHAUSTED")

    def test_auto_batches_membership_and_rechecks_all_libraries(self):
        """AC-AKS-003: bound both permission snapshots, including auto follow-ups."""
        with self.sessions.begin() as db:
            db.add(catalog.KnowledgeBase(knowledge_base_id="manual", knowledge_base_name="Manual",
                                         visibility="public", user_id="other"))
        token, access = self.grant("auto-multi", [])
        self.assertCountEqual(access.upper, ["team", "manual"])
        self.assertEqual(len(self.sql), 1)
        self.assertEqual(self.call(token, "auto-multi"), (None, 2, 2))

        def revoke():
            with self.sessions.begin() as db:
                db.query(catalog.TeamMember).filter_by(user_id="me").one().user_id = "other"

        self.assertEqual(self.call(token, "auto-multi", effect=revoke)[0], "SCOPE_DENIED")

    def test_narrowing_does_not_expand_unselected_folder(self):
        targets = [{"pos": 0, "kb_id": "team", "kind": "kb"},
                   {"pos": 1, "kb_id": "team", "kind": "folder", "id": "root"}]
        token, _ = self.grant("folder", targets)
        error, _, sql = self.call(token, "folder", args={"query_text": "x", "target_pos": 0})
        self.assertIsNone(error)
        # KB, team membership and folder existence, twice; no file enumeration.
        self.assertLessEqual(sql, 6)

    def test_single_pass_scope_matches_both_views(self):
        """A content scope still requires indexed documents; metadata accepts unindexed files."""
        self.scope_body = lambda targets: GrantRequest(
            v=1, turn_id="v", session_id="s", scope={"mode": "auto"}, targets=targets,
            budget={"deadline_at": datetime.now(timezone.utc) + timedelta(seconds=60), "remaining_calls": 12})
        self.enterContext(patch("src.service.knowledge.grants.get_mysql_manager",
                                return_value=SimpleNamespace(get_session=self.sessions)))
        with self.sessions.begin() as db:
            self.seed_file(db, file_id="f-raw", file_name="raw.pdf", folder_id="child", document_id=None)
        body = self.scope_body([{"pos": 0, "kb_id": "team", "kind": "file", "id": "f-copy"},
                                {"pos": 1, "kb_id": "team", "kind": "file", "id": "f-raw"}])
        self.assertEqual(resolve_scope("me", body, ["team"], 0, metadata=False).files, {"team": {"doc-1": "f-copy"}})
        self.assertEqual(resolve_scope("me", body, ["team"], None, metadata=True).catalog["team"].file_ids,
                         {"f-copy", "f-raw"})
        with self.assertRaises(PermissionError):
            resolve_scope("me", body, ["team"], None, metadata=False)
        with self.assertRaises(PermissionError):
            resolve_scope("me", body, ["team"], 1, metadata=False)
        folder = self.scope_body([{"pos": 0, "kb_id": "team", "kind": "folder", "id": "root"}])
        self.assertEqual(resolve_scope("me", folder, ["team"], None, metadata=False).files,
                         {"team": {"doc-1": "f-copy", "doc-2": "f-child"}})
