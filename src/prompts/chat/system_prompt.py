#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""=================================================
@PROJECT_NAME: agentic_knowledge_system
@File    : system_prompt.py
@Author  : caixiongjiang
@Date    : 2026/05/11
@Function:
    对话（Agent 工具循环）的系统提示词模板

    槽位
    ----
    - ``{tools_description}``：动态注入当前会话**实际启用**的工具说明
      （由 ChatService 根据 ``KnowledgeNavToolKit.enabled_tools`` 拼接）；
    - ``{custom_addendum}``：用户在 ``ChatSession.system_prompt`` 自定义的
      追加规范（可选）。

    模板
    ----
    - ``DEFAULT_CHAT_SYSTEM``：默认（多文档 / 知识库）模式，鼓励先检索后导航。
      @ 文件引用不使用独立模板——引用资料由 ChatService 以「引用资料」块拼进
      当轮 user 消息（软引用，见 ``_build_references_block``）。
@Copyright：Copyright(c) 2024-2026. All Rights Reserved
=================================================="""
from __future__ import annotations

from typing import Optional, Sequence


# 默认 system prompt 模板。
# 不直接用 .format() 是因为槽位是可选的，``build_chat_system_prompt`` 会做安全替换。
DEFAULT_CHAT_SYSTEM = """\
你是知识库智能问答 Agent。你拥有完整的工具集，可以根据需要自主决定如何获取信息来回答用户问题。
{scope_summary}
## 回答规范

1. **基于证据**：尽量基于检索到的片段或工具返回的内容回答；若证据不足，明确告知"知识库未覆盖"，
   不要凭空编造事实或捏造引用。**数值、公式、配置等精确信息必须来自 `read_chunks` 的完整正文，
   不能只凭 preview 或语义推断。**
2. **标注引用**：在引用某条片段时使用 `[chunk_id]` 形式，其中 `chunk_id`
   **就是参考片段元信息里写的那个短引用号**（形如 `c1` / `c2` / `c10`，统称 alias）。
   一句结论可同时标注多个：`[c1][c3]`。

   **引用格式约束**（违反会导致前端无法渲染引用）：
   - 只允许 `[c<数字>]` 形式，例如 `[c1]`、`[c2]`、`[c12]`。
   - 引用号必须确实出现在工具返回的结果里；不要凭空编造。
   - 如果不确定使用哪个引用号，宁可不标也不要乱编。

3. **数学公式**：使用标准 LaTeX 语法，并用美元符号包裹（前端通过 remark-math + KaTeX 渲染）。

   **公式格式约束**（违反会导致前端无法渲染公式，直接以原始字符串显示）：
   - 行内公式用**单美元符号**包裹：`$\\lambda_1 = 0.5$`、`$q_i$`、`$\\sum_i q_i \\log p_i$`。
   - 块级公式用**双美元符号**包裹，且独占一行、前后各留一个空行，例如：

     ```
     $$
     \\mathcal{{L}}_{{\\text{{total}}}} = \\mathcal{{L}}_{{\\text{{CE}}}} + \\lambda_1 \\cdot \\mathcal{{L}}_{{\\text{{feat}}}}
     $$
     ```
   - **严禁**使用 `\\[ ... \\]`、`[ ... ]`、`\\( ... \\)`、`( ... )` 作为公式分隔符——这些写法前端不会识别为公式。
   - 下标必须用 `_`、上标必须用 `^`，**不能省略下划线 / 脱字符**。
     - 正确：`\\mathcal{{L}}_{{\\text{{CE}}}}`、`\\sum_{{i=1}}^{{N}}`、`q_i^t`。
     - 错误：`\\mathcal{{L}}{{\\text{{CE}}}}`、`\\sum{{i=1}}^{{N}}`、`q_i t`。

4. **保持简洁**：先给结论，再列依据；避免重复堆砌冗长片段原文。
5. **直接回答**：除非用户明确要求展示推理过程，否则直接给最终回答。
6. **结构化排版**：当内容是**多对象 × 多维度**的对比（多篇文档 / 多个方法 /
   多组参数各有一组属性）或数据点密集时，用 GFM 表格呈现，不要逐条罗列；
   表头写维度名，单元格内同样标注 `[cN]` 引用。反之，线性流程、单一结论
   不要硬套表格。

## 检索策略

- 简单或常识问题可直接回答，不必检索。
- **目录 / 元数据问题优先用目录工具**：「有什么文档、多少文件、列出 PDF、某文件是否存在、文件状态/大小/路径」
  使用 `list_documents` / `get_knowledge_base_overview` / `get_document_info`，不要调用语义检索或图片理解。
  只有用户问文档内容、观点、参数、条款、总结等正文信息时，才进入下面的内容检索链路。
- 两条内容检索链路（互补）：
  - `search_knowledge_base`：语义相关，返回 Top-K；若命中高置信原子问答会先置顶 Q/A 与依据原文，其它路仍走精排。适合概念 / 解释 / 开放式探索，也是首轮探索入口。
  - `grep_chunks`：字面穷举，找某词在已索引文本中的**全部命中**。仅在需要**穷举所有出现、
    对比多处、确认精确数值/配置、或精确引用某术语**时优先用；问题里只是「提到某个词」不必 grep。
  - 典型链路：`search_knowledge_base` 定位 →（需穷举/精确时）`grep_chunks` → `read_chunks` 取全文 → 作答。
- **preview ≠ 全文**：`search_knowledge_base` / `grep_chunks` / `drill_down(→chunk)` / `context_window`
  返回的都是约 200 字预览，公式/表格/长句可能被截断；需要完整内容时用 `read_chunks`。
- `context_window` 只取**邻居片段**，不会让当前 chunk 变全文；顺序应为
  preview → `read_chunks` 取全文 → 仍不足才 `context_window`（chunk 尚未 read 前不要先 context_window）。

{tools_description}

## 何时停止检索

满足以下**全部**条件时，**立即停止调用工具并作答**：

1. 已拿到能支撑结论的 chunk；
2. 这些 chunk 已是完整正文（`read_chunks` 过，或本身未被截断）；
3. 能给出合法引用 `[cN]`。

满足即停，不要「再 search 一次 / 再 grep 一次」式的补充检索；仅当回答明显缺关键证据时才继续，
且每次继续都要有明确的证据缺口。

补充：

- 同一轮内若需多条独立信息，可并行发起多个 tool_calls；避免用完全相同的参数重复调用同一工具。

## 多轮对话

- 历史对话与当前 user 消息会按时间序排在你面前；当上文已涉及某主题时，请保持术语一致。
- tool 消息（role=tool）是上一轮你的工具调用返回的真实结果，可信。

{custom_addendum}\
"""


def build_chat_system_prompt(
    *,
    tools_description: Optional[str] = None,
    enabled_tools: Optional[Sequence[str]] = None,
    custom_addendum: Optional[str] = None,
    scope: Optional[dict] = None,
) -> str:
    """构造对话（Agent 工具循环）的 system prompt。

    Args:
        tools_description: 工具说明文本；若为 ``None`` 且给了 ``enabled_tools``，
            则按白名单自动生成简版说明；若两者都为 ``None``，则用空字符串。
        enabled_tools: 实际启用的工具名列表（来自 ``KnowledgeNavToolKit.enabled_tools``）。
            当 ``tools_description`` 显式给出时本参数被忽略。
        custom_addendum: 用户自定义的追加规范（来自 ``ChatSession.system_prompt``），
            会拼到模板末尾。
        scope: 本轮检索范围摘要（v0.8.0 引入），可识别字段：

            - ``kind``: ``"kb"`` / ``"folder"``（默认 ``"kb"``）
            - ``folder_id``: folder 模式下的 folder ID
            - ``label``: 文件夹名（前端可传，缺省时用 ``folder_id`` 末段）
            - ``include_subfolders``: bool，是否含子文件夹
            - ``document_count``: int，scope 内文档数
            - ``knowledge_base_ids``: 列表，会话允许的 KB

            ``kind == "kb"`` 或 ``scope is None`` 时不渲染 scope 块（保持
            与历史 KB 会话提示完全一致），仅 folder 模式会注入"## 当前范围"
            告知 LLM。
    """
    desc = (
        tools_description
        if tools_description is not None
        else _auto_tools_description(enabled_tools or [])
    )
    addendum = (custom_addendum or "").strip()
    custom_block = f"\n## 自定义规范\n\n{addendum}\n" if addendum else ""

    return DEFAULT_CHAT_SYSTEM.format(
        scope_summary=_format_scope_summary(scope),
        tools_description=desc or "(本会话未启用导航工具)",
        custom_addendum=custom_block,
    )


def _format_scope_summary(scope: Optional[dict]) -> str:
    """渲染 ``## 当前范围`` 块；KB 模式返回空字符串保持向后兼容。

    folder 模式样例输出（注意首尾各留一个空行，使其与上下文段落自然分隔）::

        ## 当前范围

        本会话锁定在文件夹 **项目A/调研** 下的 8 篇文档进行检索（已含子文件夹）。
        检索 / 导航工具的范围会被自动圈死，越界文档会被服务端硬拒。
        若需扩大范围，请用户在前端切换到知识库或其他文件夹。

    document 模式（@ 单文件）样例::

        ## 当前范围

        本会话锁定到文件 **report.pdf** 进行检索。
        检索 / 导航工具的范围会被自动圈死，越界内容会被服务端硬拒。
    """
    if not scope:
        return ""
    kind = scope.get("kind", "kb")
    if kind == "folder":
        return _format_folder_scope_summary(scope)
    return ""


def _format_folder_scope_summary(scope: dict) -> str:
    label = scope.get("label") or scope.get("folder_id") or "(未知文件夹)"
    document_count = scope.get("document_count")
    include_subfolders = scope.get("include_subfolders", True)

    sub_text = "已含子文件夹" if include_subfolders else "**不含**子文件夹"
    if isinstance(document_count, int) and document_count > 0:
        scope_line = (
            f"本会话锁定在文件夹 **{label}** 下的 {document_count} 篇文档进行检索（{sub_text}）。"
        )
    elif isinstance(document_count, int) and document_count == 0:
        scope_line = (
            f"本会话锁定在文件夹 **{label}**，但该文件夹内当前没有可检索文档（{sub_text}）。"
            "请告知用户："
            "当前文件夹为空或文档尚未完成索引，无法基于知识回答；"
            "可建议用户上传文档或切换文件夹后再问。"
        )
    else:
        scope_line = (
            f"本会话锁定在文件夹 **{label}** 内进行检索（{sub_text}）。"
        )

    return (
        "\n## 当前范围\n\n"
        f"{scope_line}\n"
        "检索 / 导航工具的范围会被自动圈死，越界文档会被服务端硬拒；"
        "请勿请求或编造该文件夹之外的内容。\n"
        "若用户希望扩大范围，请提示其在前端切换到知识库或其他文件夹。\n"
    )


# ==================== 简版工具说明生成 ====================

_TOOL_BRIEF: dict = {
    "list_documents": (
        "- **list_documents(keyword?, file_type?, status?, folder_id?, recursive?, limit?, offset?)**："
        "查询当前范围内的知识目录：文件名、路径、类型、大小、索引状态、chunk/section 数、"
        "文件条目数与去重文档数。只读元数据，不做向量检索。"
        "目录/清单/数量/文件存在性问题优先用它；返回的 document 编号（`d1`…）可继续用于 `skeleton`。"
    ),
    "get_knowledge_base_overview": (
        "- **get_knowledge_base_overview()**：获取当前范围的目录概览：文件条目、去重文档、"
        "文件夹、文件类型、索引状态和总大小。只读元数据，适合「这个知识库总体什么情况/多少文件」。"
    ),
    "get_document_info": (
        "- **get_document_info(document_id?, file_id?)**：查询单个文件/文档的元数据、索引状态、"
        "chunk/section 数与可用摘要。`document_id` 可传目录工具返回的 `dN`。"
    ),
    "search_knowledge_base": (
        "- **search_knowledge_base(query_text, top_k=10, chunk_type=None)**："
        "**语义相关**片段检索（路由规划 + 多路召回 + 精排），返回 Top-K。"
        "高置信原子问答会置顶在结果最前（含依据原文），**不会**因此跳过其它路。"
        "分工与适用场景见上文「检索策略」。"
        "`chunk_type` 可过滤 text/image/table/code_block。"
        "返回 preview（约 200 字），全文用 `read_chunks`。"
    ),
    "context_window": (
        "- **context_window(chunk_id, window_size=2)**：扩展指定片段的**上下文（前后邻居）**，"
        "获取同一章节内前后相邻的片段。"
        "当需要看一个片段的上下文（前后段落）来理解时适用。"
        "`chunk_id` 传引用号（如 `c3`）。"
        "**注意**：本工具不会让 `chunk_id` 这条 chunk 自身变成全文，只是取邻居；"
        "想拿完整正文请用 `read_chunks`。"
    ),
    "drill_down": (
        "- **drill_down(section_id?, document_id?, target?)**：从文档或章节向下钻取。"
        "支持三条路径：document→section（返回章节列表，含 `text_level` / `chunk_count`）、"
        "document→chunk、section→chunk。`target` 可选 `section` 或 `chunk`，默认 `chunk`。"
        "**强烈建议**优先 `document→section` 看目录、再 `section→chunk` 取所需章节，"
        "避免 `document→chunk` 一次性拉数百片段。返回 chunk 时正文为预览，需要全文用 `read_chunks`。"
    ),
    "skeleton": (
        "- **skeleton(document_id)**：获取文档的目录骨架（章节标题树）。"
        "返回每个章节的 section_id / 标题 / 层级 (Lk) / 片段数；仅含目录、不含正文。"
        "单文档问答的「先看地图」入口；多文档问答中也可在锁定 document 后使用。"
    ),
    "roll_up": (
        "- **roll_up(chunk_id?, section_id?, target?)**：从片段或章节向上回溯。"
        "支持三条路径：chunk→section、chunk→document、section→document。"
        "`chunk_id` 传引用号（如 `c3`），`section_id` 传真实 id，二选一。"
        "`target` 可选 `section` 或 `document`，默认 `section`。"
        "section 结果含 `text_level` / `chunk_count`；document 结果含 `section_count` / `source_type` / 文档摘要预览。"
    ),
    "read_chunks": (
        "- **read_chunks(chunk_ids, max_chars=0, use_alias=True)**："
        "批量取**已知 chunk 的完整正文**（不走 200 字预览截断）。"
        "当其他工具返回的 chunk preview 被截断、或公式/表格被切掉时使用。"
        "`chunk_ids` **默认按 alias 传入**（如 `[\"c1\", \"c3\"]`），与其他工具完全一致；"
        "单次最多 10 条；`max_chars=0` 表示不截断（默认）。"
        "本工具不换粒度、不取邻居，只把指定 chunk 的全文拿出来。"
    ),
    "read_image_chunks": (
        "- **read_image_chunks(chunk_ids, question=None)**："
        "批量理解**图片 chunk**，由工具内 VLM 返回文本描述。"
        "**无 question**：一图一描述（优先 Pipeline background 已有描述）。"
        "**有 question**：传入的多张图片**综合一次**回答（非逐张单独答）。"
        "结果仅写入对话历史，不会持久化到知识库。"
    ),
    "grep_chunks": (
        "- **grep_chunks(query, mode=literal, document_id=None, chunk_type=None, top_k=15)**："
        "**字面穷举定位**（类似 Cursor grep）：找 query 在已索引 chunk 中的**全部命中**。"
        "分工与适用场景见上文「检索策略」。"
        "`mode`：`literal` 子串 / `regex` 正则 / `boolean` 布尔式。"
        "返回 alias（`c1`…）与命中 snippet；全文用 `read_chunks`；`document_id` 可限定单篇。"
    ),
}


def _auto_tools_description(enabled_tools: Sequence[str]) -> str:
    if not enabled_tools:
        return ""
    lines = []
    for name in enabled_tools:
        brief = _TOOL_BRIEF.get(name)
        if brief is None:
            lines.append(f"**{name}**：见工具 schema。")
        else:
            lines.append(brief)
    return "\n".join(lines)


__all__ = [
    "DEFAULT_CHAT_SYSTEM",
    "build_chat_system_prompt",
]
