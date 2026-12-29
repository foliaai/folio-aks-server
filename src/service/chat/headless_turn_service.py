#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : headless_turn_service.py
@Author  : caixiongjiang
@Date    : 2026/12/07
@Function:
    HeadlessTurnService ── 一次性对话轮的编排

    面向程序化调用方（如 agent-server 的"知识子 agent"）：一次请求跑完
    "建会话 → 一轮对话 → 隐藏会话"的完整闭环，把 ``ChatService.chat_stream``
    的完整事件流压缩成一个精简的 (event_name, data) 序列：

    - ``phase``：每轮最多两帧（thinking / writing），逐字内容不外传；
    - ``note``：中间轮的旁白——一段正文后面只要还有步骤事件，它就是旁白；
    - ``retrieval.progress`` / ``tool.progress`` / ``tool_call.started`` /
      ``tool_call.completed``：现有步骤帧按白名单取字段后原样下发；
    - ``error``：任何失败只发这一帧，后面不再有 result；
    - ``result``：最终回答 + 引用 + 统计 + 用量，正文只在这里出现一次。

    会话在流结束后**无论成败**（含客户端断开导致生成器被关闭）都会在
    独立后台任务里软删，不出现在用户的会话列表里。
@Modify History:
    2026-12-07 - 首版
    2026-12-08 - 模型：请求指定 > 服务端配置的默认（[chat] headless_model）；
                 思考档位缺省取该模型在知识库界面的默认档位
    2026-12-11 - 服务端默认模型改按角色名配置（[chat] headless_model_preset），
                 模型 id 随网关档案走；本类的行为不变（收到的仍是一个模型 id）
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

import asyncio
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

from loguru import logger

from src.service.chat.chat_service import ChatService
from src.service.chat.session_service import ChatSessionService
from src.service.chat.retrieval_timing import build_retrieval_timing
from src.service.chat.types import ChatEvent, ChatEventType, ChatRequest


# 会话隐藏动作（软删）在后台任务里执行的强引用集合：
# create_task 产出的任务只有被强引用才不会被垃圾回收，结束后自行移除。
_pending_cleanup_tasks: Set["asyncio.Task[None]"] = set()

# 会外发的步骤事件类型（其余事件不下发）
_STEP_EVENT_TYPES = frozenset({
    ChatEventType.RETRIEVAL_PROGRESS,
    ChatEventType.TOOL_PROGRESS,
    ChatEventType.TOOL_CALL_STARTED,
    ChatEventType.TOOL_CALL_COMPLETED,
})

# tool_call.completed 的 result_brief 在 AKS 侧是工具输出全文，下发前截断
_RESULT_BRIEF_MAX_CHARS = 300


async def _soft_delete_session_later(
    session_id: str,
    user_id: str,
    sessions: ChatSessionService,
) -> None:
    """软删一次性会话；失败只记日志，不影响已经产出的帧"""
    try:
        ok = await sessions.soft_delete_session(
            session_id=session_id, user_id=user_id,
        )
        if not ok:
            logger.warning(
                f"一次性对话轮会话软删失败（不存在或无权限）: "
                f"session_id={session_id}, user={user_id}"
            )
    except Exception as e:  # noqa: BLE001
        logger.error(
            f"一次性对话轮会话软删异常: session_id={session_id}, "
            f"user={user_id}, err={e}"
        )


def _schedule_session_cleanup(
    session_id: str,
    user_id: str,
    sessions: ChatSessionService,
) -> None:
    """把会话软删安排到独立后台任务

    不能在生成器的 ``finally`` 里 ``await``：客户端断开时生成器在
    ``GeneratorExit`` / ``CancelledError`` 下关闭，finally 里再 await 会
    出错；后台任务也不随请求任务一起被打断，保证软删一定执行。
    """
    task = asyncio.create_task(
        _soft_delete_session_later(session_id, user_id, sessions),
    )
    _pending_cleanup_tasks.add(task)
    task.add_done_callback(_pending_cleanup_tasks.discard)


def _error_payload(data: Dict[str, Any], trace_id: Optional[str]) -> Dict[str, Any]:
    payload = dict(data)
    if trace_id:
        payload["trace_id"] = trace_id
    return payload


def _project_step_event(ev: ChatEvent) -> Tuple[str, Dict[str, Any]]:
    """步骤事件按白名单取字段；大字段（检索 chunks 等）一律丢弃"""
    data = ev.data or {}
    if ev.type is ChatEventType.TOOL_PROGRESS:
        frame: Dict[str, Any] = {
            "stage": data.get("stage"),
            "tool_call_id": data.get("tool_call_id"),
        }
        if data.get("model"):
            frame["model"] = data["model"]
    elif ev.type is ChatEventType.TOOL_CALL_STARTED:
        frame = {"id": data.get("id"), "name": data.get("name")}
        if "index" in data:
            frame["index"] = data["index"]
    elif ev.type is ChatEventType.TOOL_CALL_COMPLETED:
        brief = str(data.get("result_brief") or "")
        frame = {
            "id": data.get("id"),
            "name": data.get("name"),
            "args": data.get("args"),
            "result_brief": brief[:_RESULT_BRIEF_MAX_CHARS],
            "items_added": data.get("items_added"),
            "time_ms": data.get("time_ms"),
        }
        params = data.get("retrieval_params")
        if data.get("skipped"):
            frame["skipped"] = True
        timing = data.get("retrieval_timing")
        if not isinstance(timing, dict):
            timing = build_retrieval_timing(
                params if isinstance(params, dict) else None,
                data.get("recall_stats") if isinstance(data.get("recall_stats"), dict) else None,
            )
        if timing:
            frame["retrieval_timing"] = timing
    else:  # retrieval.progress
        frame = {
            "stage": data.get("stage"),
            "tool_call_id": data.get("tool_call_id"),
        }
    return ev.type.value, frame


class _TurnAggregate:
    """一轮对话的汇总：最终回答 / 引用 / 统计 / 用量"""

    def __init__(self, *, session_create_time_ms: float = 0.0, trace_id: str = "") -> None:
        self.answer: Optional[str] = None
        self.answer_kind = ""
        self.citations: List[Dict[str, Any]] = []
        self.rounds = 0
        self.tool_calls = 0
        self.time_ms = 0.0
        self.session_create_time_ms = float(session_create_time_ms or 0.0)
        self.trace_id = trace_id
        self.turn_stats: Dict[str, Any] = {}
        self.search_calls = 0
        self.search_tool_times: List[float] = []
        self.retrieval_execution_times: List[float] = []
        self.retrieval_embedding_ms_total = 0.0
        self.retrieval_phase_totals: Dict[str, float] = {
            "planning_ms": 0.0,
            "recall_ms": 0.0,
            "alignment_ms": 0.0,
            "fusion_ms": 0.0,
            "rerank_ms": 0.0,
        }
        self.usage: Dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cached_tokens": 0,
        }

    def add_usage(self, usage: Optional[Dict[str, Any]]) -> None:
        """累加一条 message.done 的用量（缺字段按 0 计）"""
        for key in self.usage:
            self.usage[key] += int((usage or {}).get(key) or 0)

    def capture_answer(
        self,
        text: str,
        citations: Optional[List[Dict[str, Any]]],
        *,
        answer_kind: str = "",
    ) -> None:
        """最后一轮（无工具调用）的正文即为最终回答"""
        self.answer = text
        self.citations = list(citations or [])
        self.answer_kind = answer_kind

    def add_tool_completed(self, data: Dict[str, Any]) -> None:
        """累计 search_knowledge_base 的外层耗时与检索器内部分阶段耗时。"""
        if data.get("name") != "search_knowledge_base" or data.get("skipped"):
            return
        self.search_calls += 1
        tool_ms = data.get("time_ms")
        if isinstance(tool_ms, (int, float)) and not isinstance(tool_ms, bool):
            self.search_tool_times.append(float(tool_ms))
        params = data.get("retrieval_params")
        if not isinstance(params, dict):
            return
        execution_ms = params.get("execution_time_ms")
        if isinstance(execution_ms, (int, float)) and not isinstance(execution_ms, bool):
            self.retrieval_execution_times.append(float(execution_ms))
        phase_timings = params.get("phase_timings")
        if isinstance(phase_timings, dict):
            for key in self.retrieval_phase_totals:
                value = phase_timings.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self.retrieval_phase_totals[key] += float(value)
        recall_stats = data.get("recall_stats")
        if isinstance(recall_stats, dict):
            for route in recall_stats.get("routes") or []:
                if not isinstance(route, dict):
                    continue
                embedding_ms = route.get("embedding_time_ms")
                if isinstance(embedding_ms, (int, float)) and not isinstance(embedding_ms, bool):
                    self.retrieval_embedding_ms_total += float(embedding_ms)

    def set_stats(self, data: Dict[str, Any]) -> None:
        """取 turn.done 帧里的轮数 / 工具次数 / 总耗时与各阶段耗时。"""
        self.rounds = int(data.get("rounds") or 0)
        if data.get("model_usage"):
            # Replace the per-message fallback, never add the same calls twice.
            self.usage = {key: int(data["model_usage"].get(key) or 0) for key in self.usage}
        self.tool_calls = int(data.get("tool_calls_count") or 0)
        self.time_ms = float(data.get("total_time_ms") or 0.0)
        for key in (
            "scope_time_ms",
            "retrieval_time_ms",
            "llm_time_ms",
            "llm_first_token_ms_total",
            "llm_first_token_ms_max",
            "tool_time_ms",
            "citation_time_ms",
            "persistence_time_ms",
        ):
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.turn_stats[key] = float(value)
        if data.get("llm_round_ms"):
            self.turn_stats["llm_round_ms"] = data["llm_round_ms"]
        if data.get("budget_stop_reason"):
            self.turn_stats["budget_stop_reason"] = str(data["budget_stop_reason"])

    def as_result(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "rounds": self.rounds,
            "tool_calls": self.tool_calls,
            "time_ms": self.time_ms,
            "session_create_time_ms": self.session_create_time_ms,
        }
        stats.update(self.turn_stats)
        if self.search_calls:
            stats["search_calls"] = self.search_calls
        if self.search_tool_times:
            stats["search_tool_time_ms_total"] = sum(self.search_tool_times)
            stats["search_tool_time_ms_max"] = max(self.search_tool_times)
        if self.retrieval_execution_times:
            stats["retrieval_execution_ms_total"] = sum(self.retrieval_execution_times)
            stats["retrieval_execution_ms_max"] = max(self.retrieval_execution_times)
        for key, value in self.retrieval_phase_totals.items():
            if value:
                stats[f"retrieval_{key}_total"] = value
        if self.retrieval_embedding_ms_total:
            stats["retrieval_embedding_ms_total"] = self.retrieval_embedding_ms_total
        if self.trace_id:
            stats["trace_id"] = self.trace_id
        result = {
            "answer": self.answer or "",
            "citations": self.citations,
            "stats": stats,
            "usage": dict(self.usage),
        }
        if self.answer_kind:
            result["answer_kind"] = self.answer_kind
        return result


def _model_info(model: str) -> Tuple[bool, Optional[str]]:
    """问模型清单：这个模型在不在知识库对话的可选清单里、它默认的思考档位是什么。

    清单拿不到（网关不可达、还没有缓存）时没法判断，按"在清单里、没有默认档位"处理：
    模型原样交给后面的对话，成不成由模型网关说了算。
    """
    from src.client.llm.registry import get_litellm_registry

    try:
        items = get_litellm_registry().list_models()
    except Exception as e:  # noqa: BLE001 —— 清单只用来校验和取默认档位，拿不到不拦对话
        logger.warning(f"一次性对话轮拿不到模型清单，模型原样使用: {e}")
        return True, None
    for item in items:
        if item.id == model:
            return True, item.default_thinking_level
    return not items, None


class HeadlessTurnService:
    """一次性对话轮编排（会话建了就藏，用完即删）

    ``chat_service`` / ``session_service`` 由构造函数注入，便于测试替换假对象；
    生产环境复用 WS 端点的进程级 ``ChatService`` 单例与 REST 端点的会话服务。
    ``default_model`` 是调用方没指定模型时用的模型 id（路由按 config.toml
    ``[chat] headless_model_preset`` 指的角色、在当前网关下解析出来的），
    思考档位随之取该模型在知识库界面的默认档；不传则沿用后台默认档（``agent_model_preset``）。
    """

    def __init__(
        self,
        *,
        chat_service: ChatService,
        session_service: ChatSessionService,
        default_model: Optional[str] = None,
    ) -> None:
        self._chat = chat_service
        self._sessions = session_service
        self._default_model = (default_model or "").strip() or None

    async def _resolve_model(self, body: Any) -> Tuple[Optional[str], str]:
        """本轮用哪个模型、哪个思考档位。

        模型：请求指定 > 服务端配置的默认。不在知识库对话可选清单里的退回后台默认档——
        配置里的模型名换了环境对不上时，对话照常能跑，只打一条警告（请求里显式给的
        思考档位保留）。
        思考档位：请求指定 > 该模型的默认档位（与知识库界面一致）> off。
        """
        model = (body.model or "").strip() or self._default_model
        level = (body.thinking_level or "").strip()
        if model:
            known, default_level = await asyncio.to_thread(_model_info, model)
            if not known:
                logger.warning(
                    f"一次性对话轮的模型不在知识库对话的清单里，退回后台默认档: model={model}"
                )
                model = None
            elif not level:
                level = default_level or ""
        return model, level or "off"

    async def run(
        self,
        body: Any,
        user_id: str,
        *,
        trace_id: Optional[str] = None,
    ) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
        """执行一轮对话，逐项产出 (event_name, data_dict)

        Args:
            body: 请求体，需要 ``query`` / ``knowledge_base_ids`` /
                ``folder_id`` / ``model`` / ``thinking_level``（TurnRunRequest）。
            user_id: 发起调用的用户 ID；知识库可读性与文件夹归属沿用
                ``create_session`` 的现有校验。

        Yields:
            (event_name, data) 序列；``event_name ∈ {phase, note,
            retrieval.progress, tool.progress, tool_call.started,
            tool_call.completed, error, result}``。
        """
        session_id: Optional[str] = None
        try:
            # ---- 1) 建会话：失败即收尾，后面不再有 result ----
            model, thinking_level = await self._resolve_model(body)
            create_t0 = time.perf_counter()
            try:
                session = self._sessions.create_session(
                    user_id=user_id,
                    title="[首页助手] 知识查询",
                    mode="agent",
                    knowledge_base_ids=list(body.knowledge_base_ids or []),
                    folder_id=body.folder_id,
                    model=model,
                    thinking_level=thinking_level,
                    # 读图由独立 VLM 执行，不依赖主对话模型本身多模态。
                    # 这里只表示“允许该能力”；真正的成本闸门在 ChatService：
                    # 用户问题明确涉及图片/图表/截图时才暴露 read_image_chunks。
                    enable_multimodal=True,
                )
            except Exception as e:  # noqa: BLE001
                logger.error(f"一次性对话轮建会话失败: user={user_id}, err={e}")
                yield ("error", _error_payload({"phase": "create_session", "error": str(e)}, trace_id))
                return
            if session is None:
                yield ("error", _error_payload({"phase": "create_session", "error": "创建会话失败"}, trace_id))
                return
            session_id = session.session_id
            session_create_time_ms = (time.perf_counter() - create_t0) * 1000

            # ---- 2) 跑一轮对话，逐事件转译 ----
            agg = _TurnAggregate(
                session_create_time_ms=session_create_time_ms,
                trace_id=trace_id or "",
            )
            phase: Optional[str] = None
            text = ""
            try:
                async for ev in self._chat.chat_stream(ChatRequest(
                    session_id=session_id,
                    user_id=user_id,
                    query=body.query,
                    inline_knowledge=getattr(body, "inline_knowledge", False),
                    strict_knowledge=getattr(body, "strict", False),
                    skip_title=True,
                )):
                    if ev.type is ChatEventType.ERROR:
                        # 出错即收尾：chat_stream 各出错分支都是发完 error 就返回
                        yield ("error", _error_payload(dict(ev.data), trace_id))
                        return
                    elif ev.type is ChatEventType.THINKING_DELTA:
                        # 思考内容不外传，只报"在思考"；每轮第一个增量报一次
                        if phase != "thinking":
                            phase = "thinking"
                            yield ("phase", {"value": phase})
                    elif ev.type is ChatEventType.CONTENT_DELTA:
                        if phase != "writing":
                            phase = "writing"
                            yield ("phase", {"value": phase})
                        # 正文只累积不下发，等旁白 / 最终回答的判定
                        text += ev.data.get("text") or ""
                    elif ev.type is ChatEventType.MESSAGE_DONE:
                        agg.add_usage(ev.data.get("usage"))
                        if not ev.data.get("tool_calls_count"):
                            # 没有工具调用 = 最后一轮：缓冲的正文就是最终回答
                            agg.capture_answer(
                                text,
                                ev.data.get("citations"),
                                answer_kind=str(ev.data.get("answer_kind") or ""),
                            )
                            text = ""
                    elif ev.type in _STEP_EVENT_TYPES:
                        # 后面还有步骤：已累积的正文是旁白；阶段清零，下一轮重新报
                        phase = None
                        if text:
                            yield ("note", {"text": text})
                            text = ""
                        if ev.type is ChatEventType.TOOL_CALL_COMPLETED:
                            agg.add_tool_completed(ev.data)
                        yield _project_step_event(ev)
                    elif ev.type is ChatEventType.TURN_DONE:
                        agg.set_stats(ev.data)
                    # session.ready / thinking.delta / content.delta /
                    # tool_call.args_delta / tool_round.done 等不下发
            except Exception as e:  # noqa: BLE001
                logger.error(f"一次性对话轮事件流异常: session={session_id}, err={e}")
                yield ("error", _error_payload({"phase": "chat_stream", "error": str(e)}, trace_id))
                return

            # ---- 3) 汇总：流走完却没有最终回答属于边界情况 ----
            if agg.answer is None:
                yield ("error", _error_payload({"phase": "headless", "error": "对话结束但没有产生最终回答"}, trace_id))
                return
            yield ("result", agg.as_result())
        finally:
            # 无论以什么方式结束（正常 / 出错 / 客户端断开），会话都软删掉，
            # 不出现在用户的会话列表里
            if session_id:
                _schedule_session_cleanup(session_id, user_id, self._sessions)
