#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : test_headless_turn.py
@Date    : 2026/12/07
@Function:
    HeadlessTurnService（一次性对话轮）单元测试

    覆盖目标
    --------
    1. **多轮脚本**（照真实时序缩写：tool_call.started 早于同一轮的
       message.done）：旁白在它的工具之前发出；最后一轮的正文只进 result；
       result 的 answer / citations / stats / usage 汇总正确；步骤帧按
       白名单取字段（result_brief 截到 300 字，检索大字段不下发）；
       传给 chat_stream 的 ChatRequest 带 skip_title=True；逐字流、
       tool_round.done、session.ready 不下发；流结束后会话被软删。
    2. **中间轮没有正文**：不产出 note。
    3. **error 事件**：流以 error 结束，没有 result，会话被软删。
    4. **客户端提前断开**（aclose 生成器）：会话仍被软删。
    5. **流走完但没有最终回答**：以 error(headless) 结束，没有 result。
    6. **建会话失败**：以 error(create_session) 结束，不软删（没有会话）。
    7. **skip_title 开关**（复用 test_chat_service 的脚手架）：
       首轮带 skip_title=True 时不调度起标题，不带时调度。
    8. **默认模型**（12-08）：服务端配了默认模型时建会话带 ``model``，思考档位
       取该模型在清单里的默认档位；没配时沿用后台默认档 + off（原有行为）。
    9. **请求覆盖**：请求里的 ``model`` / ``thinking_level`` 优先于配置和模型默认档位。
    10. **清单外兜底**：模型不在清单里 → 退回后台默认档；清单拿不到 → 照常使用。
    11. **_model_info 读清单**：在清单里 / 不在 / 清单为空 / 清单报错 四种情况。
    12. **默认模型按角色名配置**（12-11）：config.toml 只写角色名，同一个角色在不同网关
        下解析出各自的模型 id；没配、配错、角色没绑定模型时返回 None（沿用后台默认档）。
    13. **真实配置**：角色在两个网关档案里都绑定了模型，config.toml 不再写死模型 id。

    运行::
        uv run python test/service/chat/test_headless_turn.py

@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

import asyncio
import sys
import traceback
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent))  # 复用 test_chat_service 的测试装配

from api.schemas.chat.turn import TurnRunRequest  # noqa: E402
import src.service.chat.headless_turn_service as hts_mod  # noqa: E402
from src.service.chat.headless_turn_service import HeadlessTurnService  # noqa: E402
from src.service.chat.types import (  # noqa: E402
    ChatEvent,
    ChatEventType,
    ChatRequest,
)


# ============================================================
# 输出辅助
# ============================================================


def _hr(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _ok(msg: str) -> None:
    print(f"  ✅ {msg}")


def _fail(msg: str) -> None:
    print(f"  ❌ {msg}")


# ============================================================
# 假对象
# ============================================================


class _FakeChatService:
    """按脚本产出 ChatEvent 的假 ChatService；记录收到的 ChatRequest"""

    def __init__(self, script: List[ChatEvent]) -> None:
        self.script = list(script)
        self.requests: List[ChatRequest] = []

    async def chat_stream(self, request: ChatRequest) -> AsyncIterator[ChatEvent]:
        self.requests.append(request)
        for ev in self.script:
            yield ev


class _FakeTurnSession:
    """create_session 返回的最小会话对象"""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id


class _FakeSessionService:
    """记录 create / soft_delete 调用的假会话服务"""

    def __init__(
        self,
        *,
        session: Optional[_FakeTurnSession] = None,
        create_exc: Optional[Exception] = None,
    ) -> None:
        self.session = session
        self.create_exc = create_exc
        self.create_calls: List[Dict[str, Any]] = []
        self.soft_delete_calls: List[Dict[str, Any]] = []

    def create_session(self, **kwargs) -> Optional[_FakeTurnSession]:
        self.create_calls.append(kwargs)
        if self.create_exc is not None:
            raise self.create_exc
        return self.session

    async def soft_delete_session(self, *, session_id: str, user_id: str) -> bool:
        self.soft_delete_calls.append({"session_id": session_id, "user_id": user_id})
        return True


# ============================================================
# 脚本构造与收集辅助
# ============================================================


def _ev(t: ChatEventType, **data: Any) -> ChatEvent:
    return ChatEvent(t, data)


def _usage(prompt: int, completion: int, cached: int) -> Dict[str, int]:
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "cached_tokens": cached,
    }


async def _await_pending_cleanups() -> None:
    """等待模块里还挂着的会话软删后台任务结束（测试断言前置条件）"""
    tasks = [t for t in hts_mod._pending_cleanup_tasks if not t.done()]  # noqa: SLF001
    if tasks:
        await asyncio.gather(*tasks)


async def _collect(
    service: HeadlessTurnService,
    body: TurnRunRequest,
    user_id: str,
    *,
    trace_id: str = "",
) -> List[Tuple[str, Dict[str, Any]]]:
    """消费完整事件流并等后台软删落地，返回 (event_name, data) 帧"""
    frames = [
        (name, data)
        async for name, data in service.run(body, user_id, trace_id=trace_id)
    ]
    await _await_pending_cleanups()
    return frames


def _names(frames: List[Tuple[str, Dict[str, Any]]]) -> List[str]:
    return [name for name, _ in frames]


# ============================================================
# 公共脚本：三轮对话（前两轮正文 + 工具调用，第三轮只有正文）
# ============================================================

_NOTE_1 = "我先分别查两份合同的付款条款。"
_NOTE_2 = "这些片段不够具体，我再查一下。"
_ANSWER = "A 合同约定验收后 30 天付款，B 合同要求预付 50%。[c1]"
_FINAL_CITATIONS = [{"chunk_id": "ck_pay_1", "alias": "c1", "file_name": "合同A.pdf"}]
_LONG_BRIEF = "长" * 500


def _three_round_script() -> List[ChatEvent]:
    """照真实时序缩写：同一轮里 tool_call.started 早于 message.done"""
    return [
        # 第 1 轮：正文 + search_knowledge_base
        _ev(ChatEventType.SESSION_READY, session_id="sess_x", user_message_id="m0"),
        _ev(ChatEventType.THINKING_DELTA, text="想"),
        _ev(ChatEventType.CONTENT_DELTA, text="我先分别查"),
        _ev(ChatEventType.CONTENT_DELTA, text="两份合同的付款条款。"),
        _ev(ChatEventType.TOOL_CALL_ARGS_DELTA, index=0, text='{"que'),
        _ev(ChatEventType.TOOL_CALL_STARTED, index=0, id="call_1", name="search_knowledge_base"),
        _ev(
            ChatEventType.MESSAGE_DONE,
            round=0, tool_calls_count=1,
            citations=[{"chunk_id": "ck_pay_1", "alias": "c1"}],
            usage=_usage(100, 20, 10),
        ),
        _ev(ChatEventType.RETRIEVAL_PROGRESS, stage="searching", tool_call_id="call_1", extra="应被丢弃"),
        _ev(
            ChatEventType.TOOL_CALL_COMPLETED,
            id="call_1", name="search_knowledge_base",
            args={"query_text": "付款条款"},
            result_brief=_LONG_BRIEF,
            items_added=8, time_ms=1900.5,
            retrieval_chunks=[{"chunk_id": "ck_pay_1"}],
            retrieval_params={
                "top_k": 8,
                "execution_time_ms": 1800.0,
                "phase_timings": {
                    "planning_ms": 100.0,
                    "recall_ms": 1200.0,
                    "alignment_ms": 200.0,
                    "fusion_ms": 50.0,
                    "rerank_ms": 250.0,
                },
            },
            recall_stats={
                "hits": 8,
                "routes": [
                    {"route": "chunk_dense", "execution_time_ms": 1200.0, "embedding_time_ms": 300.0},
                    {"route": "qa_dense", "execution_time_ms": 900.0, "embedding_time_ms": 200.0},
                ],
            },
            tool_message_id="tm_1",
            execution_model="fast",
        ),
        _ev(ChatEventType.TOOL_ROUND_DONE, round=0, tool_calls=[]),
        # 第 2 轮：正文 + read_chunks
        _ev(ChatEventType.THINKING_DELTA, text="再想"),
        _ev(ChatEventType.CONTENT_DELTA, text=_NOTE_2),
        _ev(ChatEventType.TOOL_CALL_STARTED, id="call_2", name="read_chunks"),
        _ev(
            ChatEventType.MESSAGE_DONE,
            round=1, tool_calls_count=1,
            citations=[{"chunk_id": "ck_pay_1", "alias": "c1"}],
            usage=_usage(200, 30, 20),
        ),
        _ev(
            ChatEventType.TOOL_CALL_COMPLETED,
            id="call_2", name="read_chunks",
            args={"chunk_id": "ck_pay_1"},
            result_brief="片段原文",
            items_added=0, time_ms=120.0,
            tool_message_id="tm_2",
        ),
        _ev(ChatEventType.TOOL_ROUND_DONE, round=1, tool_calls=[]),
        # 第 3 轮：只有正文（最终回答）
        _ev(ChatEventType.THINKING_DELTA, text="整理"),
        _ev(ChatEventType.CONTENT_DELTA, text="A 合同约定验收后 30 天付款，"),
        _ev(ChatEventType.CONTENT_DELTA, text="B 合同要求预付 50%。[c1]"),
        _ev(
            ChatEventType.MESSAGE_DONE,
            round=2, tool_calls_count=0,
            citations=_FINAL_CITATIONS,
            usage=_usage(300, 50, 30),
        ),
        _ev(
            ChatEventType.TURN_DONE,
            rounds=3, tool_calls_count=2, total_time_ms=9400.5,
            llm_time_ms=6800.0, retrieval_time_ms=0.0, tool_time_ms=2020.5,
            citation_time_ms=45.0, persistence_time_ms=90.0, scope_time_ms=12.0,
            user_message_id="m0", assistant_message_ids=["a1", "a2", "a3"],
        ),
    ]


# ============================================================
# Test 1: 多轮脚本（事件序列 / 白名单 / 汇总 / skip_title / 软删）
# ============================================================


async def test_three_rounds_frames() -> bool:
    _hr("Test 1 · 三轮对话：旁白、白名单、汇总、软删")

    sessions = _FakeSessionService(session=_FakeTurnSession("sess_turn_1"))
    chat = _FakeChatService(_three_round_script())
    service = HeadlessTurnService(chat_service=chat, session_service=sessions)
    body = TurnRunRequest(
        query="对比 A、B 两份供应商合同的付款条款",
        knowledge_base_ids=["kb_1"],
    )
    frames = await _collect(service, body, "u_turn", trace_id="trace-headless-test")

    expected_names = [
        "phase", "phase", "note", "tool_call.started", "retrieval.progress",
        "tool_call.completed",
        "phase", "phase", "note", "tool_call.started",
        "tool_call.completed",
        "phase", "phase", "result",
    ]
    if _names(frames) != expected_names:
        _fail(f"事件序列不正确: {_names(frames)}")
        return False
    _ok(f"事件序列正确（{len(frames)} 帧）")

    # note 在同一轮的 tool_call.started 之前
    if frames[2] != ("note", {"text": _NOTE_1}) or frames[8] != ("note", {"text": _NOTE_2}):
        _fail(f"note 内容不正确: {frames[2]} / {frames[8]}")
        return False
    if frames[2][0] != "note" or frames[3][0] != "tool_call.started":
        _fail("旁白应出现在它的工具之前")
        return False
    _ok("两段旁白都先于同一轮的 tool_call.started 发出")

    # 步骤帧按白名单取字段
    if frames[3][1] != {"index": 0, "id": "call_1", "name": "search_knowledge_base"}:
        _fail(f"tool_call.started 白名单不正确: {frames[3][1]}")
        return False
    if frames[4][1] != {"stage": "searching", "tool_call_id": "call_1"}:
        _fail(f"retrieval.progress 白名单不正确: {frames[4][1]}")
        return False
    if frames[9][1] != {"id": "call_2", "name": "read_chunks"}:
        _fail(f"无 index 的 tool_call.started 应省略 index: {frames[9][1]}")
        return False
    completed = frames[5][1]
    brief = completed.get("result_brief")
    if brief != _LONG_BRIEF[:300] or len(brief) != 300:
        _fail(f"result_brief 应截到前 300 字，实际长度 {len(brief or '')}")
        return False
    dropped = {"retrieval_chunks", "retrieval_params", "recall_stats",
               "tool_message_id", "execution_model"}
    if dropped & set(completed.keys()):
        _fail(f"tool_call.completed 泄漏了大字段: {dropped & set(completed.keys())}")
        return False
    if completed.get("items_added") != 8 or completed.get("time_ms") != 1900.5:
        _fail(f"tool_call.completed 数值字段不正确: {completed}")
        return False
    _ok("步骤帧白名单正确；result_brief 截到 300 字；检索大字段未下发")

    # result 汇总
    result = frames[-1][1]
    if result.get("answer") != _ANSWER:
        _fail(f"answer 应等于第三轮正文: {result.get('answer')!r}")
        return False
    if result.get("citations") != _FINAL_CITATIONS:
        _fail(f"citations 应为最后一个 message.done 的引用: {result.get('citations')}")
        return False
    expected_stats = {
        "rounds": 3,
        "tool_calls": 2,
        "time_ms": 9400.5,
        "llm_time_ms": 6800.0,
        "retrieval_time_ms": 0.0,
        "tool_time_ms": 2020.5,
        "citation_time_ms": 45.0,
        "persistence_time_ms": 90.0,
        "scope_time_ms": 12.0,
        "trace_id": "trace-headless-test",
        "search_calls": 1,
        "search_tool_time_ms_total": 1900.5,
        "search_tool_time_ms_max": 1900.5,
        "retrieval_execution_ms_total": 1800.0,
        "retrieval_execution_ms_max": 1800.0,
        "retrieval_planning_ms_total": 100.0,
        "retrieval_embedding_ms_total": 500.0,
        "retrieval_recall_ms_total": 1200.0,
        "retrieval_alignment_ms_total": 200.0,
        "retrieval_fusion_ms_total": 50.0,
        "retrieval_rerank_ms_total": 250.0,
    }
    actual_stats = dict(result.get("stats") or {})
    session_create_ms = actual_stats.pop("session_create_time_ms", None)
    if not isinstance(session_create_ms, (int, float)) or session_create_ms < 0:
        _fail(f"stats 应包含建会话耗时: {result.get('stats')}")
        return False
    if actual_stats != expected_stats:
        _fail(f"stats 应包含 turn 与检索分阶段耗时: {result.get('stats')}")
        return False
    if result.get("usage") != {
        "prompt_tokens": 600, "completion_tokens": 100,
        "total_tokens": 700, "cached_tokens": 60,
    }:
        _fail(f"usage 应为三轮之和: {result.get('usage')}")
        return False
    _ok("result：answer=第三轮正文、citations 原样透传、stats/usage 汇总正确")

    # 内部事件不下发
    forbidden = {"thinking.delta", "content.delta", "tool_round.done",
                 "session.ready", "tool_call.args_delta", "message.done",
                 "turn.done"}
    leaked = forbidden & set(_names(frames))
    if leaked:
        _fail(f"内部事件被下发: {leaked}")
        return False
    _ok("thinking/content 逐字流、session.ready、tool_round.done 均未下发")

    # 传给 chat_stream 的请求
    if len(chat.requests) != 1:
        _fail(f"chat_stream 应只被调用 1 次，实际 {len(chat.requests)}")
        return False
    req = chat.requests[0]
    if req.skip_title is not True:
        _fail("传给 chat_stream 的 ChatRequest 应带 skip_title=True")
        return False
    if req.session_id != "sess_turn_1" or req.user_id != "u_turn":
        _fail(f"ChatRequest 的 session/user 不正确: {req.session_id} / {req.user_id}")
        return False
    if req.query != body.query:
        _fail(f"query 未透传: {req.query!r}")
        return False
    _ok("chat_stream 收到 skip_title=True 与正确的 session_id / user_id / query")

    # 建会话参数
    create = sessions.create_calls[0]
    if create.get("title") != "[首页助手] 知识查询" or create.get("mode") != "agent":
        _fail(f"建会话参数不正确: {create}")
        return False
    if create.get("knowledge_base_ids") != ["kb_1"] or create.get("folder_id") is not None:
        _fail(f"建会话 scope 参数不正确: {create}")
        return False
    if create.get("enable_multimodal") is not True:
        _fail(f"首页一次性会话应允许服务端按任务启用读图工具: {create}")
        return False
    if create.get("thinking_level") != "off":
        _fail(f"thinking_level=None 应落默认 off: {create.get('thinking_level')}")
        return False

    # 流结束后会话被软删
    if sessions.soft_delete_calls != [{"session_id": "sess_turn_1", "user_id": "u_turn"}]:
        _fail(f"会话未被软删: {sessions.soft_delete_calls}")
        return False
    _ok("建会话参数正确；流结束后会话已软删")
    return True


# ============================================================
# Test 2: 中间轮没有正文 → 不产出 note
# ============================================================


async def test_no_note_without_intermediate_content() -> bool:
    _hr("Test 2 · 中间轮没有正文时不产出 note")

    script = [
        _ev(ChatEventType.SESSION_READY, session_id="sess_x", user_message_id="m0"),
        _ev(ChatEventType.TOOL_CALL_STARTED, index=0, id="call_1", name="search_knowledge_base"),
        _ev(ChatEventType.MESSAGE_DONE, round=0, tool_calls_count=1,
            citations=[], usage=_usage(10, 5, 0)),
        _ev(ChatEventType.TOOL_CALL_COMPLETED, id="call_1", name="search_knowledge_base",
            args={}, result_brief="x", items_added=1, time_ms=10.0),
        _ev(ChatEventType.TOOL_ROUND_DONE, round=0, tool_calls=[]),
        _ev(ChatEventType.THINKING_DELTA, text="想"),
        _ev(ChatEventType.CONTENT_DELTA, text="最终回答正文"),
        _ev(ChatEventType.MESSAGE_DONE, round=1, tool_calls_count=0,
            citations=[{"chunk_id": "ck_1"}], usage=_usage(20, 10, 0)),
        _ev(ChatEventType.TURN_DONE, rounds=2, tool_calls_count=1, total_time_ms=100.0),
    ]
    sessions = _FakeSessionService(session=_FakeTurnSession("sess_turn_2"))
    chat = _FakeChatService(script)
    service = HeadlessTurnService(chat_service=chat, session_service=sessions)
    frames = await _collect(service, TurnRunRequest(query="问题"), "u_turn2")

    expected = [
        "tool_call.started", "tool_call.completed",
        "phase", "phase", "result",
    ]
    if _names(frames) != expected:
        _fail(f"事件序列不正确: {_names(frames)}")
        return False
    if any(name == "note" for name in _names(frames)):
        _fail("中间轮没有正文时不应产出 note")
        return False
    if frames[-1][1].get("answer") != "最终回答正文":
        _fail(f"answer 不正确: {frames[-1][1].get('answer')!r}")
        return False
    _ok("中间轮无正文时无 note；最终回答仍正确进 result")
    return True


# ============================================================
# Test 3: error 事件 → 流以 error 结束，没有 result，会话被软删
# ============================================================


async def test_error_event_stops_stream() -> bool:
    _hr("Test 3 · error 事件即收尾")

    script = [
        _ev(ChatEventType.SESSION_READY, session_id="sess_turn_3", user_message_id="m0"),
        _ev(ChatEventType.THINKING_DELTA, text="想"),
        _ev(ChatEventType.CONTENT_DELTA, text="半截正文"),
        _ev(ChatEventType.ERROR, phase="llm_stream", error="模型连接中断"),
    ]
    sessions = _FakeSessionService(session=_FakeTurnSession("sess_turn_3"))
    chat = _FakeChatService(script)
    service = HeadlessTurnService(chat_service=chat, session_service=sessions)
    frames = await _collect(service, TurnRunRequest(query="问题"), "u_turn3", trace_id="trace-error-test")

    if frames != [
        ("phase", {"value": "thinking"}),
        ("phase", {"value": "writing"}),
        ("error", {"phase": "llm_stream", "error": "模型连接中断", "trace_id": "trace-error-test"}),
    ]:
        _fail(f"事件序列不正确: {frames}")
        return False
    if sessions.soft_delete_calls != [{"session_id": "sess_turn_3", "user_id": "u_turn3"}]:
        _fail("出错后会话未被软删")
        return False
    _ok("error 帧原样透传、没有 result、会话已软删")
    return True


# ============================================================
# Test 4: 客户端提前断开（aclose）→ 会话仍被软删
# ============================================================


async def test_client_disconnect_still_hides_session() -> bool:
    _hr("Test 4 · 客户端提前断开（aclose 生成器）")

    script = [_ev(ChatEventType.THINKING_DELTA, text=f"片段{i}") for i in range(20)]
    sessions = _FakeSessionService(session=_FakeTurnSession("sess_turn_4"))
    chat = _FakeChatService(script)
    service = HeadlessTurnService(chat_service=chat, session_service=sessions)

    gen = service.run(TurnRunRequest(query="问题"), "u_turn4")
    name, data = await gen.__anext__()
    if name != "phase" or data != {"value": "thinking"}:
        _fail(f"第一帧应为 phase(thinking): {name} {data}")
        return False
    # 模拟客户端断开：关闭仍在挂起状态的生成器
    await gen.aclose()
    await _await_pending_cleanups()

    if sessions.soft_delete_calls != [{"session_id": "sess_turn_4", "user_id": "u_turn4"}]:
        _fail(f"断开后会话未被软删: {sessions.soft_delete_calls}")
        return False
    _ok("生成器被关闭后，会话仍被后台软删")
    return True


# ============================================================
# Test 5: 流走完但没有最终回答 → error(headless)，没有 result
# ============================================================


async def test_stream_without_answer_yields_headless_error() -> bool:
    _hr("Test 5 · 流走完但没有最终回答")

    script = [
        _ev(ChatEventType.SESSION_READY, session_id="sess_turn_5", user_message_id="m0"),
        _ev(ChatEventType.THINKING_DELTA, text="想"),
        _ev(ChatEventType.MESSAGE_DONE, round=0, tool_calls_count=1,
            citations=[], usage=_usage(10, 5, 0)),
        _ev(ChatEventType.TURN_DONE, rounds=1, tool_calls_count=1, total_time_ms=50.0),
    ]
    sessions = _FakeSessionService(session=_FakeTurnSession("sess_turn_5"))
    chat = _FakeChatService(script)
    service = HeadlessTurnService(chat_service=chat, session_service=sessions)
    frames = await _collect(service, TurnRunRequest(query="问题"), "u_turn5")

    if frames != [
        ("phase", {"value": "thinking"}),
        ("error", {"phase": "headless", "error": "对话结束但没有产生最终回答"}),
    ]:
        _fail(f"事件序列不正确: {frames}")
        return False
    if sessions.soft_delete_calls != [{"session_id": "sess_turn_5", "user_id": "u_turn5"}]:
        _fail("边界情况后会话未被软删")
        return False
    _ok("无最终回答时以 error(headless) 收尾，没有 result，会话已软删")
    return True


# ============================================================
# Test 6: 建会话失败 → error(create_session)，没有 result，不软删
# ============================================================


async def test_create_session_failure() -> bool:
    _hr("Test 6 · 建会话失败（返回 None / 抛异常）")

    sessions = _FakeSessionService(session=None)
    service = HeadlessTurnService(chat_service=_FakeChatService([]), session_service=sessions)
    frames = await _collect(service, TurnRunRequest(query="问题"), "u_turn6a")
    if frames != [("error", {"phase": "create_session", "error": "创建会话失败"})]:
        _fail(f"返回 None 时的事件序列不正确: {frames}")
        return False

    sessions_exc = _FakeSessionService(create_exc=RuntimeError("数据库连不上"))
    chat = _FakeChatService([])
    service_exc = HeadlessTurnService(chat_service=chat, session_service=sessions_exc)
    frames_exc = await _collect(service_exc, TurnRunRequest(query="问题"), "u_turn6b")
    if frames_exc != [("error", {"phase": "create_session", "error": "数据库连不上"})]:
        _fail(f"抛异常时的事件序列不正确: {frames_exc}")
        return False
    if chat.requests:
        _fail("建会话失败时不应调用 chat_stream")
        return False
    if sessions.soft_delete_calls or sessions_exc.soft_delete_calls:
        _fail("没有会话时不应触发软删")
        return False
    _ok("建会话失败（None / 异常）都以 error 帧收尾；不跑对话、不软删")
    return True


# ============================================================
# Test 7: skip_title 开关（复用 test_chat_service 的脚手架）
# ============================================================


async def test_skip_title_suppresses_title_scheduling() -> bool:
    _hr("Test 7 · 首轮 skip_title=True 不调度起标题")
    from test_chat_service import (
        _build_service,
        _consume,
        _content_chunks,
        _FakeSession,
        _Scripted,
    )

    # 对照组：首轮、不带 skip_title → 调度起标题 1 次
    sess_on = _FakeSession(session_id="sess_title_on", user_id="u_title", message_count=0)
    service_on, _s, title_on, _r, _l, _p = _build_service(
        session=sess_on, llm_scripts=[_Scripted(_content_chunks(["回答"]))],
    )
    await _consume(service_on.chat_stream(ChatRequest(
        session_id="sess_title_on", user_id="u_title", query="上海天气",
    )))
    if title_on.schedule_count != 1:
        _fail(f"不带 skip_title 时应调度起标题 1 次，实际 {title_on.schedule_count}")
        return False

    # 实验组：同样的首轮、带 skip_title=True → 不调度
    sess_off = _FakeSession(session_id="sess_title_off", user_id="u_title", message_count=0)
    service_off, _s, title_off, _r, _l, _p = _build_service(
        session=sess_off, llm_scripts=[_Scripted(_content_chunks(["回答"]))],
    )
    await _consume(service_off.chat_stream(ChatRequest(
        session_id="sess_title_off", user_id="u_title", query="上海天气",
        skip_title=True,
    )))
    if title_off.schedule_count != 0:
        _fail(f"skip_title=True 时不应调度起标题，实际 {title_off.schedule_count}")
        return False
    _ok("skip_title=True 时不调度起标题；对照组（缺省）照常调度")
    return True


# ============================================================
# Test 8–11: 用哪个模型、哪个思考档位
# （12-08：调用方没带 model 时用服务端配置的默认模型；思考档位取该模型在清单里的默认档位）
# ============================================================


_DEEPSEEK = "openai/deepseek/deepseek-v4.1-flash"
_QWEN = "openai/qwen/qwen3.7-flash"
_GHOST = "openai/not-a-model"


def _use_catalog(catalog: Dict[str, Optional[str]]) -> Any:
    """把模型清单换成一张表：{模型 id: 默认思考档位}，表里没有的模型 = 不在清单里。

    返回原来的 ``_model_info``，测试在 finally 里还原。
    """
    original = hts_mod._model_info  # noqa: SLF001
    hts_mod._model_info = lambda model: (  # noqa: SLF001
        (True, catalog[model]) if model in catalog else (False, None)
    )
    return original


async def _create_kwargs(default_model: Optional[str], **request: Any) -> Dict[str, Any]:
    """跑一轮只有最终回答的对话，返回建会话时收到的参数"""
    script = [
        _ev(ChatEventType.CONTENT_DELTA, text="回答"),
        _ev(ChatEventType.MESSAGE_DONE, round=0, tool_calls_count=0,
            citations=[], usage=_usage(1, 1, 0)),
        _ev(ChatEventType.TURN_DONE, rounds=1, tool_calls_count=0, total_time_ms=1.0),
    ]
    sessions = _FakeSessionService(session=_FakeTurnSession("sess_model"))
    service = HeadlessTurnService(
        chat_service=_FakeChatService(script), session_service=sessions,
        default_model=default_model,
    )
    await _collect(service, TurnRunRequest(query="问题", **request), "u_model")
    return sessions.create_calls[0]


async def test_default_model_and_its_default_thinking_level() -> bool:
    _hr("Test 8 · 配置了默认模型：建会话带 model，思考档位取该模型的默认档")
    original = _use_catalog({_DEEPSEEK: "high", _QWEN: "medium"})
    try:
        deepseek = await _create_kwargs(_DEEPSEEK)
        qwen = await _create_kwargs(_QWEN)
    finally:
        hts_mod._model_info = original  # noqa: SLF001
    none = await _create_kwargs(None)

    if (deepseek.get("model"), deepseek.get("thinking_level")) != (_DEEPSEEK, "high"):
        _fail(f"默认模型应写进会话、思考档位取模型默认: {deepseek}")
        return False
    if (qwen.get("model"), qwen.get("thinking_level")) != (_QWEN, "medium"):
        _fail(f"换一个默认模型后思考档位应跟着变: {qwen}")
        return False
    if (none.get("model"), none.get("thinking_level")) != (None, "off"):
        _fail(f"没配默认模型时应是后台默认档 + off（原有行为）: {none}")
        return False
    _ok("默认模型生效、思考档位跟随模型；没配时保持原有行为")
    return True


async def test_request_overrides_the_configured_default() -> bool:
    _hr("Test 9 · 请求里的 model / thinking_level 优先")
    original = _use_catalog({_DEEPSEEK: "high", _QWEN: "medium"})
    try:
        other = await _create_kwargs(_DEEPSEEK, model=_QWEN)
        explicit = await _create_kwargs(_DEEPSEEK, thinking_level="low")
        both = await _create_kwargs(_DEEPSEEK, model=_QWEN, thinking_level="off")
        blank = await _create_kwargs(_DEEPSEEK, model="   ")
    finally:
        hts_mod._model_info = original  # noqa: SLF001

    if (other.get("model"), other.get("thinking_level")) != (_QWEN, "medium"):
        _fail(f"请求指定模型后应使用它，思考档位取它的默认档: {other}")
        return False
    if (explicit.get("model"), explicit.get("thinking_level")) != (_DEEPSEEK, "low"):
        _fail(f"请求指定思考档位时不再取模型默认档: {explicit}")
        return False
    if (both.get("model"), both.get("thinking_level")) != (_QWEN, "off"):
        _fail(f"模型和思考档位都应以请求为准: {both}")
        return False
    if (blank.get("model"), blank.get("thinking_level")) != (_DEEPSEEK, "high"):
        _fail(f"请求里的空白模型名等于没指定: {blank}")
        return False
    _ok("请求里的 model / thinking_level 优先于配置和模型默认档位")
    return True


async def test_model_missing_from_the_catalog_falls_back() -> bool:
    _hr("Test 10 · 模型不在清单里 → 退回后台默认档；清单拿不到 → 照常使用")
    original = _use_catalog({_DEEPSEEK: "high"})
    try:
        configured = await _create_kwargs(_GHOST)
        requested = await _create_kwargs(_DEEPSEEK, model=_GHOST)
        forced = await _create_kwargs(_GHOST, model=_GHOST, thinking_level="high")
        # 清单拿不到（网关不可达、没有缓存）：没法判断，模型照常使用；没有默认档位 → off
        hts_mod._model_info = lambda model: (True, None)  # noqa: SLF001
        unreachable = await _create_kwargs(_DEEPSEEK)
    finally:
        hts_mod._model_info = original  # noqa: SLF001

    for name, create in (("配置的", configured), ("请求的", requested)):
        if (create.get("model"), create.get("thinking_level")) != (None, "off"):
            _fail(f"{name}模型不在清单里时应退回后台默认档 + off: {create}")
            return False
    if (forced.get("model"), forced.get("thinking_level")) != (None, "high"):
        _fail(f"模型退回默认档时，请求显式给的思考档位应保留: {forced}")
        return False
    if (unreachable.get("model"), unreachable.get("thinking_level")) != (_DEEPSEEK, "off"):
        _fail(f"清单拿不到时模型应照常使用: {unreachable}")
        return False
    _ok("清单外的模型退回后台默认档；清单拿不到时照常使用")
    return True


async def test_model_info_reads_the_registry_catalog() -> bool:
    _hr("Test 11 · _model_info 读知识系统的模型清单")
    import types

    import src.client.llm.registry as registry_mod

    class _Registry:
        def __init__(self, items: Optional[List[Any]] = None, exc: Optional[Exception] = None) -> None:
            self.items, self.exc = items, exc

        def list_models(self) -> List[Any]:
            if self.exc is not None:
                raise self.exc
            return self.items or []

    original = registry_mod.get_litellm_registry
    found = types.SimpleNamespace(id=_DEEPSEEK, default_thinking_level="high")
    plain = types.SimpleNamespace(id=_QWEN, default_thinking_level=None)
    cases = [
        ("在清单里", _Registry([found, plain]), _DEEPSEEK, (True, "high")),
        ("在清单里但没有默认档位", _Registry([found, plain]), _QWEN, (True, None)),
        ("不在非空清单里", _Registry([found]), _GHOST, (False, None)),
        ("清单为空（网关不可达）", _Registry([]), _GHOST, (True, None)),
        ("清单报错", _Registry(exc=RuntimeError("网关不可达")), _GHOST, (True, None)),
    ]
    try:
        for label, registry, model, expected in cases:
            registry_mod.get_litellm_registry = lambda registry=registry: registry
            got = hts_mod._model_info(model)  # noqa: SLF001
            if got != expected:
                _fail(f"{label}: 期望 {expected}，实际 {got}")
                return False
    finally:
        registry_mod.get_litellm_registry = original
    _ok("在清单里 / 没有默认档位 / 不在 / 清单为空 / 清单报错 五种情况都正确")
    return True


# ============================================================
# Test 12–13: 默认模型按角色名配置
# （12-11：config.toml [chat] headless_model_preset 只写角色名，模型 id 随网关档案走，
#  各环境的代码与 config.toml 完全相同）
# ============================================================


class _FakeConfigManager:
    """只回答默认模型解析会问的两件事：[chat] 段、LLM 角色"""

    def __init__(self, chat: Dict[str, Any], presets: Dict[str, Dict[str, Any]]) -> None:
        self._chat, self._presets = chat, presets

    def get_section(self, name: str) -> Dict[str, Any]:
        return self._chat if name == "chat" else {}

    def get_llm_preset(self, name: str) -> Optional[Dict[str, Any]]:
        return self._presets.get(name)

    def get_llm_presets(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._presets)


def _use_default_model_config(chat: Dict[str, Any], presets: Dict[str, Any], gateway: str) -> Any:
    """把配置与网关换成给定的一份；返回还原函数"""
    import api.routers.chat.turns as turns_mod
    import src.client.llm.client as client_mod
    import src.utils.config_manager as config_manager_mod

    saved = (
        config_manager_mod.get_config_manager,
        turns_mod.get_config_manager,
        client_mod._proxy_defaults,
    )
    fake = _FakeConfigManager(chat, presets)
    config_manager_mod.get_config_manager = lambda: fake
    turns_mod.get_config_manager = lambda: fake
    client_mod._proxy_defaults = lambda: {"gateway_type": gateway}

    def restore() -> None:
        (
            config_manager_mod.get_config_manager,
            turns_mod.get_config_manager,
            client_mod._proxy_defaults,
        ) = saved

    return restore


async def test_default_model_follows_the_gateway_profile() -> bool:
    _hr("Test 12 · 默认模型按角色名配置：同一个角色在不同网关下解析出各自的模型 id")
    import api.routers.chat.turns as turns_mod
    import src.client.llm.client as client_mod

    model_lake = {
        "headless": {"model": "deepseek/deepseek-v4.1-flash"},
        "fast": {"model": "qwen/qwen3.7-flash"},
    }
    litellm = {
        "headless": {"model": "deepseek-v4-flash"},
        "fast": {"model": "qwen3.7-flash"},
    }
    cases = [
        ("ModelNexus", "model_lake", model_lake, "headless", "openai/deepseek/deepseek-v4.1-flash"),
        ("LiteLLM Proxy", "litellm", litellm, "headless", "litellm_proxy/deepseek-v4-flash"),
        ("换成别的角色", "model_lake", model_lake, "fast", "openai/qwen/qwen3.7-flash"),
    ]
    for label, gateway, presets, role, expected in cases:
        restore = _use_default_model_config({"headless_model_preset": role}, presets, gateway)
        try:
            got = turns_mod._default_model()  # noqa: SLF001
        finally:
            restore()
        if got != expected:
            _fail(f"{label}: 期望 {expected}，实际 {got}")
            return False

    # 角色在档案里有段落、但没写 model（空字典的角色 ConfigManager 当作不存在，不算这种情况）
    unbound = {"headless": {"temperature": 0.5}}
    falls_back = [
        ("没配角色", {}, model_lake),
        ("配成空白", {"headless_model_preset": "   "}, model_lake),
        ("角色不存在", {"headless_model_preset": "no-such-role"}, model_lake),
        ("角色没绑定模型", {"headless_model_preset": "headless"}, unbound),
    ]
    for label, chat, presets in falls_back:
        restore = _use_default_model_config(chat, presets, "model_lake")
        try:
            got = turns_mod._default_model()  # noqa: SLF001
        finally:
            restore()
        if got is not None:
            _fail(f"{label}: 应返回 None（沿用后台默认档），实际 {got!r}")
            return False

    restore = _use_default_model_config({}, model_lake, "model_lake")
    try:
        client_mod.resolve_preset_model("no-such-role")
        _fail("resolve_preset_model 对不存在的角色应抛 ValueError")
        return False
    except ValueError as e:
        if "fast" not in str(e):
            _fail(f"报错里应列出可用角色: {e}")
            return False
    finally:
        restore()
    restore = _use_default_model_config({}, unbound, "model_lake")
    try:
        client_mod.resolve_preset_model("headless")
        _fail("resolve_preset_model 对没绑定 model 的角色应抛 ValueError")
        return False
    except ValueError as e:
        if "未绑定" not in str(e):
            _fail(f"报错应说明没绑定 model: {e}")
            return False
    finally:
        restore()

    _ok("同一个角色随网关解析出各自的模型 id；配不上时返回 None；换算函数的报错可读")
    return True


async def test_headless_role_is_bound_in_both_profiles() -> bool:
    _hr("Test 13 · 真实配置：角色在两个网关档案里都绑定了模型，且不再写死模型 id")
    import toml

    import api.routers.chat.turns as turns_mod
    from src.client.llm.client import resolve_preset_model
    from src.utils.config_profile import CONFIG_ROOT

    chat = toml.load(CONFIG_ROOT / "config.toml").get("chat") or {}
    role = str(chat.get("headless_model_preset") or "").strip()
    if not role:
        _fail("config.toml [chat] 应配置 headless_model_preset")
        return False
    if "headless_model" in chat:
        _fail("config.toml [chat] 不应再出现写死模型 id 的 headless_model")
        return False
    for profile in ("litellm", "model_lake"):
        presets = toml.load(CONFIG_ROOT / "profiles" / profile / "models.toml").get("presets") or {}
        model = str((presets.get(role) or {}).get("model") or "").strip()
        if not model:
            _fail(f"档案 {profile} 的 [presets.{role}] 没有绑定 model")
            return False

    # 当前环境的真实解析：与直接按角色换算的结果一致，且是带网关前缀的模型 id
    real = turns_mod._default_model()  # noqa: SLF001
    expected = resolve_preset_model(role)
    if real != expected or "/" not in str(real):
        _fail(f"当前环境下解析出的默认模型不对: {real!r}（应为 {expected!r}）")
        return False
    _ok(f"角色 {role} 在两个档案里都绑定了模型；当前环境解析出 {real}")
    return True


# ============================================================
# 主入口
# ============================================================


def main() -> int:
    print("=" * 70)
    print("  HeadlessTurnService 单元测试")
    print("=" * 70)

    tests = [
        ("three_rounds_frames", test_three_rounds_frames),
        ("no_note_without_intermediate_content", test_no_note_without_intermediate_content),
        ("error_event_stops_stream", test_error_event_stops_stream),
        ("client_disconnect_still_hides_session", test_client_disconnect_still_hides_session),
        ("stream_without_answer_yields_headless_error", test_stream_without_answer_yields_headless_error),
        ("create_session_failure", test_create_session_failure),
        ("skip_title_suppresses_title_scheduling", test_skip_title_suppresses_title_scheduling),
        ("default_model_and_its_default_thinking_level", test_default_model_and_its_default_thinking_level),
        ("request_overrides_the_configured_default", test_request_overrides_the_configured_default),
        ("model_missing_from_the_catalog_falls_back", test_model_missing_from_the_catalog_falls_back),
        ("model_info_reads_the_registry_catalog", test_model_info_reads_the_registry_catalog),
        ("default_model_follows_the_gateway_profile", test_default_model_follows_the_gateway_profile),
        ("headless_role_is_bound_in_both_profiles", test_headless_role_is_bound_in_both_profiles),
    ]
    results: List[tuple] = []
    for name, fn in tests:
        try:
            ok = asyncio.run(fn())
            results.append((name, ok))
        except Exception as e:  # noqa: BLE001
            print(f"\n❌ {name} 异常：{e}")
            traceback.print_exc()
            results.append((name, False))

    print("\n" + "=" * 70)
    passed = sum(1 for _, ok in results if ok)
    print(f"  汇总: {passed}/{len(results)} 通过")
    for name, ok in results:
        print(f"    {'✅' if ok else '❌'} {name}")
    print("=" * 70)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
