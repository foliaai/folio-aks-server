#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""Conservative intent detection for relational knowledge-catalog questions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class CatalogIntent:
    """A metadata-only catalog request."""

    action: Literal["list", "overview", "lookup", "folders", "folder_count"]
    keyword: Optional[str] = None
    file_type: Optional[str] = None
    status: Optional[str] = None
    page: int = 1


_MARKDOWN_KB_REF_RE = re.compile(
    r"\[@(?:\\.|[^\\\]\n])+\]\(kb://[A-Za-z0-9_-]{1,64}(?:/(?:file|folder)/[A-Za-z0-9_-]{1,64})?\)"
)
_INLINE_JSON_RE = re.compile(r"@\{[^{}\n]*\}")
_FILE_EXTENSIONS = (
    "pdf", "docx", "doc", "xlsx", "xls", "csv", "txt", "md", "pptx", "ppt",
)
_EXT = "|".join(_FILE_EXTENSIONS)
_FILENAME_RE = re.compile(
    rf"(?:有没有|是否有|是否存在|找一下|查找|查询)\s*([^，。？?；;：:\n]+?\.(?:{_EXT}))",
    re.IGNORECASE,
)
_STATUS = {
    "失败": "failed", "处理失败": "failed", "索引失败": "failed",
    "处理中": "indexing", "索引中": "indexing", "已上传": "uploaded",
    "切分完成": "chunked", "已切分": "chunked",
}
_PAGE = re.compile(r"第([1-9][0-9]{0,5}|[一二三四五六七八九十])页")
_REQUEST = re.compile(
    r"(?:(?P<count>有?(?:多少|几)[个份篇]?)|(?P<list>都有哪些|有哪些|哪些|有什么|什么|有啥|列出|罗列|查看|看看|查询))?"
    r"(?:(?:全部|所有)的?)?"
    rf"(?:(?P<status>{'|'.join(_STATUS)})的?)?"
    rf"(?:(?P<folder>文件夹)|文档|文件|资料|(?P<ext>{_EXT})(?:文件|文档)?)"
    r"(?P<suffix>列表|清单|(?:的)?(?:总数|数量)(?:是|有)?(?:多少|几)?)?",
    re.IGNORECASE,
)


def _strip_reference_markup(query: str) -> str:
    text = _MARKDOWN_KB_REF_RE.sub(" ", query or "")
    text = _INLINE_JSON_RE.sub(" ", text)
    return text.strip().rstrip("？?。！!").strip()


def detect_catalog_intent(query: str) -> Optional[CatalogIntent]:
    """Return a catalog intent only when the whole question is metadata-only.

    The detector is intentionally conservative: false negatives merely keep the
    existing agentic path, while false positives would bypass evidence retrieval
    for a content question.
    """
    text = _strip_reference_markup(query)
    if not text or len(text) > 80:
        return None
    text = re.sub(r"^(?:请问|请)?(?:帮我)?(?:只)?\s*", "", text)
    text = re.sub(
        r"^(?:这个|当前|该|本)?(?:知识库|库|文件夹)(?:里面|里|中|下|内|的)?\s*(?=有|列出|都有哪些)",
        "", text,
    )
    filename = _FILENAME_RE.fullmatch(text)
    if filename:
        if re.search(rf"\.(?:{_EXT})\b", filename[1].rsplit(".", 1)[0], re.IGNORECASE):
            return None
        return CatalogIntent(action="lookup", keyword=filename[1])

    compact = re.sub(r"[ \t]+", "", text)
    page = 1
    page_match = _PAGE.search(compact)
    if page_match:
        number = page_match[1]
        page = int(number) if number.isascii() else "一二三四五六七八九十".index(number) + 1
        compact = compact[:page_match.start()] + compact[page_match.end():]
    match = _REQUEST.fullmatch(compact)
    if not match or not (match["list"] or match["count"] or match["suffix"]):
        return None
    count = bool(match["count"] or (match["suffix"] and match["suffix"] not in ("列表", "清单")))
    if count and page_match:
        return None
    status = _STATUS.get(match["status"])
    if match["folder"]:
        if status:
            return None
        return CatalogIntent(action="folder_count" if count else "folders", page=page)
    return CatalogIntent(
        action="overview" if count else "list",
        file_type=f".{match['ext'].lower()}" if match["ext"] else None,
        status=status,
        page=page,
    )
