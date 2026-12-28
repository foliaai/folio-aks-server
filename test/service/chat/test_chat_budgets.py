"""P0 execution-budget tests for the agent tool loop."""

import sys
import unittest
from pathlib import Path
from typing import List
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_chat_service import (
    _build_service,
    _consume,
    _content_chunks,
    _FakeSession,
    _Scripted,
    _tool_call_chunks,
)
from src.client.llm.types import StreamChunk, TokenUsage, ToolCallDelta
from src.service.chat.headless_turn_service import _TurnAggregate
from src.retrieve.types.result import ChunkItem
from src.service.chat.types import ChatEventType, ChatRequest
from src.service.chat.tools import KnowledgeNavToolKit


def _two_tool_call_chunks() -> List[StreamChunk]:
    """One assistant response containing two parallel tool calls."""
    model = "fake/fake-model"
    return [
        StreamChunk(delta="", model=model, tool_call_delta=ToolCallDelta(
            index=0, id="call_a", name="context_window", arguments_delta='{"chunk_id":"ck_a"}',
        )),
        StreamChunk(delta="", model=model, tool_call_delta=ToolCallDelta(
            index=1, id="call_b", name="context_window", arguments_delta='{"chunk_id":"ck_b"}',
        )),
        StreamChunk(delta="", finish_reason="tool_calls", model=model),
    ]


class ChatBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def test_rejected_round_usage(self):
        """AC-AKS-001: discarded calls are billed without a synthetic assistant message."""
        first, last = _two_tool_call_chunks(), _content_chunks(["done"])
        first[-1].usage = TokenUsage(prompt_tokens=13000, completion_tokens=333, total_tokens=13333)
        last[-1].usage = TokenUsage(prompt_tokens=700, completion_tokens=100, total_tokens=800)
        _, _, events, turn = await self.run_chat(
            session=_FakeSession(session_id="usage", user_id="u"),
            scripts=[_Scripted(first), _Scripted(last)],
            config_mutator=lambda cfg: setattr(cfg, "tool_loop_max_tool_calls", 1),
        )
        agg = _TurnAggregate()
        for event in events:
            if event.type == ChatEventType.MESSAGE_DONE:
                agg.add_usage(event.data["usage"])
        self.assertEqual(agg.usage["total_tokens"], 800)
        agg.set_stats(turn.data)
        self.assertEqual((agg.rounds, agg.tool_calls, agg.usage["total_tokens"]), (2, 0, 14133))

    async def run_chat(self, *, session, scripts, config_mutator=None, query="检查片段"):
        service, _sess, _title, _retrieve, llm, _repo = _build_service(
            session=session,
            llm_scripts=scripts,
            hits=[],
        )
        if config_mutator:
            config_mutator(service._cfg)
        events = await _consume(service.chat_stream(ChatRequest(
            session_id=session.session_id,
            user_id=session.user_id,
            query=query,
        )))
        turn = [ev for ev in events if ev.type == ChatEventType.TURN_DONE][0]
        return service, llm, events, turn

    async def test_max_tool_rounds_rejects_next_batch_and_forces_final_answer(self):
        """AC-BUDGET-001: max_tool_rounds is a hard cap, followed by one no-tool final answer."""
        session = _FakeSession(session_id="s-rounds", user_id="u", max_tool_rounds=1)
        scripts = [
            _Scripted(_tool_call_chunks(
                tool_id="call_1", name="context_window", args_str='{"chunk_id":"ck_a"}',
            )),
            _Scripted(_tool_call_chunks(
                tool_id="call_2", name="context_window", args_str='{"chunk_id":"ck_b"}',
            )),
            _Scripted(_content_chunks("基于已有证据回答 [c1]")),
        ]
        calls = []
        original = KnowledgeNavToolKit.call

        async def fake_call(kit, name, args=None, tool_call_id=""):
            calls.append((name, dict(args or {})))
            if name == "context_window":
                kit.supplemented.append(ChunkItem(chunk_id="ck_a", score=1, text="证据"))
                return "证据片段"
            return await original(kit, name, args, tool_call_id=tool_call_id)

        with patch.object(KnowledgeNavToolKit, "call", fake_call):
            _service, llm, _events, turn = await self.run_chat(session=session, scripts=scripts)

        self.assertEqual(len(calls), 1)
        self.assertEqual(turn.data["tool_rounds"], 1)
        self.assertEqual(turn.data["tool_calls_count"], 1)
        self.assertEqual(turn.data["budget_stop_reason"], "max_tool_rounds")
        self.assertIsNone(llm.calls[-1]["tools"])
        self.assertEqual(turn.data["rounds"], 3)
        budget_rejected_completion = [
            ev for ev in _events
            if ev.type == ChatEventType.TOOL_CALL_COMPLETED and ev.data.get("id") == "call_2"
        ]
        self.assertEqual(len(budget_rejected_completion), 1)
        self.assertTrue(budget_rejected_completion[0].data["skipped"])
        self.assertEqual(budget_rejected_completion[0].data["items_added"], 0)

    async def test_max_tool_calls_rejects_overlarge_parallel_batch(self):
        """AC-BUDGET-002: a batch that would exceed the total tool-call budget is not partially executed."""
        session = _FakeSession(session_id="s-count", user_id="u", max_tool_rounds=5)
        scripts = [
            _Scripted(_two_tool_call_chunks()),
            _Scripted(_content_chunks("没有足够的补充证据，无法继续确认。")),
        ]

        def configure(cfg):
            cfg.tool_loop_max_tool_calls = 1

        calls = []

        async def fake_call(kit, name, args=None, tool_call_id=""):
            calls.append(name)
            return "unexpected"

        with patch.object(KnowledgeNavToolKit, "call", fake_call):
            _service, llm, _events, turn = await self.run_chat(
                session=session,
                scripts=scripts,
                config_mutator=configure,
            )

        self.assertEqual(calls, [])
        self.assertEqual(turn.data["tool_rounds"], 0)
        self.assertEqual(turn.data["tool_calls_count"], 0)
        self.assertEqual(turn.data["budget_stop_reason"], "max_tool_calls")
        self.assertIsNone(llm.calls[-1]["tools"])

    async def test_wall_clock_budget_stops_tool_execution(self):
        """AC-BUDGET-003: elapsed wall-clock budget prevents additional paid tool execution."""
        session = _FakeSession(session_id="s-time", user_id="u", max_tool_rounds=5)
        scripts = [
            _Scripted(_tool_call_chunks(
                tool_id="call_1", name="context_window", args_str='{"chunk_id":"ck_a"}',
            )),
            _Scripted(_content_chunks("当前证据不足，无法确认。")),
        ]

        def configure(cfg):
            cfg.tool_loop_time_budget_ms = 0.001

        async def fake_call(kit, name, args=None, tool_call_id=""):
            raise AssertionError("time budget must stop before tool execution")

        with patch.object(KnowledgeNavToolKit, "call", fake_call):
            _service, llm, _events, turn = await self.run_chat(
                session=session,
                scripts=scripts,
                config_mutator=configure,
            )
        self.assertEqual(turn.data["budget_stop_reason"], "time_budget")
        self.assertEqual(turn.data["tool_calls_count"], 0)
        self.assertIsNone(llm.calls[-1]["tools"])


    async def test_tool_execution_is_cancelled_at_wall_clock_deadline(self):
        """AC-BUDGET-005: an in-flight tool does not run far beyond the remaining time budget."""
        import asyncio
        import time
        from types import SimpleNamespace

        from src.client.llm.types import ToolCall
        from src.service.chat.chat_service import ChatService

        async def slow_call(kit, name, args=None, tool_call_id=""):
            await asyncio.sleep(0.3)
            return "too late"

        kit = SimpleNamespace(
            has=lambda name: True,
            call=slow_call,
            items_added_for=lambda tool_call_id: 0,
        )
        started = time.perf_counter()
        rows = await ChatService._exec_tools_parallel(
            kit,
            [ToolCall(id="slow", name="read_image_chunks", arguments={})],
            deadline_at=started + 0.02,
        )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.2)
        self.assertIn("超时", rows[0][1])


    async def test_exact_duplicate_batch_converges_without_reexecuting(self):
        """AC-BUDGET-006: a wholly repeated tool batch produces no new evidence and converges."""
        session = _FakeSession(session_id="s-dupe", user_id="u", max_tool_rounds=5)
        args = '{"query_text":"重复查询"}'
        scripts = [
            _Scripted(_tool_call_chunks(
                tool_id="call_1", name="search_knowledge_base", args_str=args,
            )),
            _Scripted(_tool_call_chunks(
                tool_id="call_2", name="search_knowledge_base", args_str=args,
            )),
            _Scripted(_content_chunks("重复查询没有新增证据，只能基于现有资料回答。")),
        ]
        calls = []

        async def fake_call(kit, name, args=None, tool_call_id=""):
            calls.append((name, dict(args or {})))
            return "相同结果"

        with patch.object(KnowledgeNavToolKit, "call", fake_call):
            _service, llm, _events, turn = await self.run_chat(session=session, scripts=scripts)
        self.assertEqual(len(calls), 1)
        self.assertEqual(turn.data["budget_stop_reason"], "duplicate_tool_batch")
        self.assertIsNone(llm.calls[-1]["tools"])

    async def test_image_tool_requires_multimodal_and_visual_intent(self):
        """AC-BUDGET-004: expensive image reading is hidden unless enabled and clearly visual."""
        scripts = [_Scripted(_content_chunks("回答"))]
        cases = [
            (False, "请看这张图片里写了什么", False, "s-img-off"),
            (True, "规格参数是多少", False, "s-img-nonvisual"),
            (True, "请看这张图片里写了什么", True, "s-img-visual"),
        ]
        for enabled, query, expect_schema, session_id in cases:
            with self.subTest(enabled=enabled, query=query):
                session = _FakeSession(
                    session_id=session_id,
                    user_id="u",
                    enable_multimodal=enabled,
                )
                _service, llm, _events, _turn = await self.run_chat(
                    session=session,
                    scripts=[_Scripted(_content_chunks("回答"))],
                    query=query,
                )
                names = {
                    item["function"]["name"]
                    for item in (llm.calls[0]["tools"] or [])
                }
                self.assertEqual("read_image_chunks" in names, expect_schema)


if __name__ == "__main__":
    unittest.main()
