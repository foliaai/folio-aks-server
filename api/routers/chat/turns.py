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
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from loguru import logger

from api.dependencies.auth import get_current_user_id
from api.routers.chat.sessions import _get_service as _get_session_service
from api.routers.chat.ws import _get_chat_service
from api.schemas.chat import TurnRunRequest
from src.service.chat.headless_turn_service import HeadlessTurnService
from src.utils.config_manager import get_config_manager


router = APIRouter(tags=["Chat / Turns"])


# ============================================================
# 单例服务（复用 WS 端点的 ChatService 单例与会话服务，不另起实例）
# ============================================================

_turn_service: Optional[HeadlessTurnService] = None


def _default_model() -> Optional[str]:
    """一次性对话轮的默认模型（config.toml ``[chat] headless_model``）；没配或配成空白返回 None"""
    raw = (get_config_manager().get_section("chat") or {}).get("headless_model")
    return str(raw or "").strip() or None


def _get_service() -> HeadlessTurnService:
    global _turn_service
    if _turn_service is None:
        _turn_service = HeadlessTurnService(
            chat_service=_get_chat_service(),
            session_service=_get_session_service(),
            default_model=_default_model(),
        )
    return _turn_service


# ============================================================
# 端点
# ============================================================


@router.post("/turns", summary="一次性对话轮（SSE）")
async def run_turn(
    body: TurnRunRequest,
    user_id: str = Depends(get_current_user_id),
) -> StreamingResponse:
    """建临时会话跑完一轮对话，以 SSE 逐帧返回

    流里的帧都是 ``event: <名字>\\ndata: <一行 JSON>\\n\\n``；收到 ``error``
    或 ``result`` 后流结束。建会话失败也以 ``error`` 帧表达，HTTP 状态码
    始终 200。
    """
    service = _get_service()
    logger.info(
        f"POST /turns: user={user_id}, kbs={len(body.knowledge_base_ids)}, "
        f"folder={body.folder_id or '-'}, model={body.model or '-'}"
    )

    async def event_stream():
        async for name, data in service.run(body, user_id):
            yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )
