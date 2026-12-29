#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Execution-time tool exposure policy for chat."""

from __future__ import annotations

import re
from typing import List, Sequence

from src.service.chat.tools.registry import AGENT_ENABLED_TOOLS

_IMAGE_INTENT_RE = re.compile(
    r"(图片|图像|照片|截图|图中|上图|下图|图示|示意图|流程图|曲线图|图表|版面|"
    r"image|figure|chart|diagram|picture|screenshot)",
    re.IGNORECASE,
)
_EXPENSIVE_IMAGE_TOOL = "read_image_chunks"


def has_image_understanding_intent(query: str) -> bool:
    """Return true only when the user explicitly asks for visual understanding."""
    return bool(_IMAGE_INTENT_RE.search(query or ""))


def effective_agent_tools(
    *,
    query: str,
    enable_multimodal: bool,
    require_visual_intent: bool = True,
) -> List[str]:
    """Compute the tool schema exposed for one turn.

    ``read_image_chunks`` invokes a second VLM and is deliberately not part of
    the default exploration surface. It is exposed only when the session opted
    into multimodal reading and the user question clearly concerns an image.
    """
    tools = list(AGENT_ENABLED_TOOLS)
    visual = has_image_understanding_intent(query)
    image_allowed = bool(enable_multimodal) and (visual or not require_visual_intent)
    if not image_allowed:
        tools = [name for name in tools if name != _EXPENSIVE_IMAGE_TOOL]
    return tools


def image_tool_available(enabled_tools: Sequence[str]) -> bool:
    return _EXPENSIVE_IMAGE_TOOL in set(enabled_tools)
