#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : turns.py
@Author  : caixiongjiang
@Date    : 2026/12/07
@Function:
    一次性对话轮 SSE 路由

    端点
    ----
      POST /turns  - 建临时会话跑完一轮对话，以 text/event-stream 逐帧返回

    供 agent-server 的"知识子 agent"等程序化调用方使用：鉴权沿用
    ``get_current_user_id``；事件帧只有八种（phase / note / 四种步骤帧 /
    error / result），最终回答只在 result 帧里出现一次；会话在流结束后
    被后台软删，不出现在用户的会话列表里。帧协议见
    ``src.service.chat.headless_turn_service``。
@Modify History:
    2026-12-07 - 首版
    2026-12-08 - 调用方没带 model 时用 config.toml [chat] headless_model
    2026-12-11 - 默认模型改按角色名配置（[chat] headless_model_preset），模型 id 随网关档案走，
                各环境代码相同
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

import json
import re
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from loguru import logger

from api.dependencies.auth import get_current_user_id
from api.routers.chat.sessions import _get_service as _get_session_service
from api.routers.chat.ws import get_chat_service
from api.schemas.chat import TurnRunRequest
from src.service.chat.headless_turn_service import HeadlessTurnService
from src.utils.config_manager import get_config_manager


router = APIRouter(tags=["Chat / Turns"])

_TRACE_ID_RE = re.compile(r"[A-Za-z0-9._:-]{1,128}")


def _resolve_trace_id(raw: Optional[str]) -> str:
    if raw and _TRACE_ID_RE.fullmatch(raw):
        return raw
    return f"aks-turn-{uuid.uuid4().hex[:16]}"


# ============================================================
# 单例服务（复用 WS 端点的 ChatService 单例与会话服务，不另起实例）
# ============================================================

_turn_service: Optional[HeadlessTurnService] = None


def _default_model() -> Optional[str]:
    """一次性对话轮的默认模型：``[chat] headless_model_preset`` 写的角色在当前网关下的模型 id。

    角色名到模型 id 的换算跟配置档案走（config/profiles/<网关>/models.toml），所以代码与
    config.toml 在各环境相同。没配角色、角色没绑定模型或解析失败都返回 None——沿用后台
    默认档（``agent_model_preset``），不让接口起不来。
    """
    chat = get_config_manager().get_section("chat") or {}
    preset = str(chat.get("headless_model_preset") or "").strip()
    if not preset:
        return None
    try:
        from src.client.llm.client import resolve_preset_model

        return resolve_preset_model(preset) or None
    except Exception as e:  # noqa: BLE001
        logger.warning(f"一次性对话轮的默认模型解析不了，沿用后台默认档: preset={preset}, {e}")
        return None


def _get_service() -> HeadlessTurnService:
    global _turn_service
    if _turn_service is None:
        _turn_service = HeadlessTurnService(
            chat_service=get_chat_service(),
            session_service=_get_session_service(),
            default_model=_default_model(),
        )
    return _turn_service


# ============================================================
# 端点
# ============================================================


@router.post("/turns/scoped", summary="支持行内范围与严格资料模式的对话轮（旧版本返回 404）")
@router.post("/turns", summary="一次性对话轮（SSE）")
async def run_turn(
    body: TurnRunRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id),
) -> StreamingResponse:
    """建临时会话跑完一轮对话，以 SSE 逐帧返回

    流里的帧都是 ``event: <名字>\\ndata: <一行 JSON>\\n\\n``；收到 ``error``
    或 ``result`` 后流结束。建会话失败也以 ``error`` 帧表达，HTTP 状态码
    始终 200。
    """
    service = _get_service()
    trace_id = _resolve_trace_id(request.headers.get("x-trace-id"))
    logger.info(
        f"POST /turns: user={user_id}, kbs={len(body.knowledge_base_ids)}, "
        f"folder={body.folder_id or '-'}, model={body.model or '-'}, "
        f"trace_id={trace_id}"
    )

    async def event_stream():
        async for name, data in service.run(body, user_id, trace_id=trace_id):
            yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Trace-Id": trace_id},
    )
