#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : turn.py
@Author  : caixiongjiang
@Date    : 2026/12/07
@Function:
    一次性对话轮（POST /api/chat/turns，SSE）请求 / 结果模型

    供 agent-server 的"知识子 agent"等程序化调用方使用：一次请求跑完
    一整轮对话，事件流里不下发逐字增量，最终回答只在 ``result`` 帧里
    出现一次（帧结构见 ``src.service.chat.headless_turn_service``）。
@Modify History:
    2026-12-07 - 首版
    2026-12-08 - 请求可带 model；没带时用服务端配置的默认模型，
                 thinking_level 缺省改为取该模型在知识库界面的默认档位
    2026-12-11 - 服务端默认模型改按角色名配置（[chat] headless_model_preset），
                 模型 id 随网关档案走
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TurnRunRequest(BaseModel):
    """一次性对话轮请求"""

    query: str = Field(..., min_length=1, description="本轮用户输入")
    inline_knowledge: bool = False
    strict: bool = False
    knowledge_base_ids: List[str] = Field(
        default_factory=list,
        description="本会话允许检索的知识库 ID 列表；空表示用户全部可读的知识库",
    )
    folder_id: Optional[str] = Field(
        None,
        description="可选：会话绑定的文件夹 ID；传入后检索范围限定在该文件夹下文档",
    )
    model: Optional[str] = Field(
        None,
        min_length=1,
        max_length=255,
        description=(
            "本轮对话用的模型（知识库界面 /api/chat/models 清单里的 id）；"
            "None 表示用服务端配置的默认模型（config.toml [chat] headless_model_preset "
            "指向的角色在当前网关下的模型）"
        ),
    )
    thinking_level: Optional[str] = Field(
        None,
        description=(
            "思考强度档位（off/minimal/low/medium/high/xhigh/max）；"
            "None 表示沿用该模型在知识库界面的默认档位（模型不支持思考时为 off）"
        ),
    )


    @model_validator(mode="after")
    def check_scoped_turn(self):
        if (self.strict or self.inline_knowledge) and not self.knowledge_base_ids:
            raise ValueError("指定资料模式必须传入非空知识库范围")
        return self


class TurnRunStats(BaseModel):
    """对话轮的执行统计（来自 turn.done 事件与检索工具汇总）"""

    rounds: int = Field(0, description="实际 LLM 调用次数")
    tool_calls: int = Field(0, description="工具被调用的总次数")
    time_ms: float = Field(0.0, description="整轮耗时（毫秒）")
    session_create_time_ms: float = Field(0.0, description="临时会话创建耗时")
    scope_time_ms: float = Field(0.0, description="授权与范围解析耗时")
    retrieval_time_ms: float = Field(0.0, description="服务端初始检索耗时（当前通常为 0）")
    llm_time_ms: float = Field(0.0, description="各次模型流式调用耗时合计")
    llm_round_ms: dict[str, float] = Field(default_factory=dict, description="按调用序号（从 1 开始）记录模型流式耗时")
    llm_first_token_ms_total: float = Field(0.0, description="各次模型首个输出事件耗时合计")
    llm_first_token_ms_max: float = Field(0.0, description="单次模型首个输出事件最大耗时")
    tool_time_ms: float = Field(0.0, description="工具执行墙钟耗时合计")
    citation_time_ms: float = Field(0.0, description="引用补全耗时合计")
    persistence_time_ms: float = Field(0.0, description="消息持久化耗时合计")
    search_calls: int = Field(0, description="正文检索工具调用次数")
    search_tool_time_ms_total: float = Field(0.0, description="检索工具外层耗时合计")
    search_tool_time_ms_max: float = Field(0.0, description="单次检索工具外层最大耗时")
    retrieval_execution_ms_total: float = Field(0.0, description="检索器内部总耗时合计")
    retrieval_execution_ms_max: float = Field(0.0, description="单次检索器内部最大耗时")
    retrieval_embedding_ms_total: float = Field(0.0, description="各路查询向量化耗时合计（并行通道成本口径）")
    retrieval_planning_ms_total: float = Field(0.0, description="查询规划耗时合计")
    retrieval_recall_ms_total: float = Field(0.0, description="召回耗时合计")
    retrieval_alignment_ms_total: float = Field(0.0, description="跨粒度对齐耗时合计")
    retrieval_fusion_ms_total: float = Field(0.0, description="融合耗时合计")
    retrieval_rerank_ms_total: float = Field(0.0, description="精排耗时合计")
    budget_stop_reason: Optional[str] = Field(None, description="工具预算触发原因")
    trace_id: Optional[str] = Field(None, description="跨服务关联 ID")

    model_config = ConfigDict(extra="allow")


class TurnRunUsage(BaseModel):
    """所有 message.done 帧用量逐字段求和"""

    prompt_tokens: int = Field(0, description="输入 token 总数")
    completion_tokens: int = Field(0, description="输出 token 总数")
    total_tokens: int = Field(0, description="token 总数")
    cached_tokens: int = Field(0, description="命中缓存的输入 token 数")


class TurnRunResult(BaseModel):
    """result 帧载荷：最终回答 + 引用 + 统计 + 用量"""

    answer: str = Field(..., description="最终回答正文；正文证据回答含 [cN] 引用标记，目录元数据答案不含")
    answer_kind: Optional[str] = Field(None, description="答案类型；catalog 表示确定性知识目录元数据答案")
    citations: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="最后一个 message.done 帧的 citations，原样透传",
    )
    stats: TurnRunStats = Field(default_factory=TurnRunStats)
    usage: TurnRunUsage = Field(default_factory=TurnRunUsage)


__all__ = [
    "TurnRunRequest",
    "TurnRunStats",
    "TurnRunUsage",
    "TurnRunResult",
]
