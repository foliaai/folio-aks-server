# 01 · 线上接口与信任边界（提案 v1）

[总览](../README.md) · [时序](02_data_flow.md)。以下新路径、配置和数据结构均为拟议契约。除 MCP 自身外，以 UTF-8 JSON 传输，时间为毫秒；不改通用外部工具的 `McpCallResponse`。领域版本 `v:1` 不代表 MCP 协议版本。

## 1. 身份流和接口清单

| 调用方 → 目标 | 拟议接口 | 权限与响应 |
| --- | --- | --- |
| Agent → AKS | `POST /internal/knowledge/v1/grants` | 仅受信 Agent 服务身份 + 现有用户 Bearer，AKS 经 auth-core 验签。创建短期授权，不查询正文 |
| Agent → Skill | `GET /internal/knowledge/v1/tools` | Agent 服务身份，返回 `{v,revision,tools}`；只含六套模型定义，不含用户数据 |
| Agent → Skill | `POST /internal/knowledge/v1/call` | Agent 服务身份 + `X-Folio-Knowledge-Grant`，请求 `{v,turn_id,call_id,tool,arguments}`；成功直接返回下文结构化结果 |
| Skill → AKS | `/internal/knowledge/mcp` | MCP Streamable HTTP，认证 Skill 工作负载，调用时另带同一授权头；握手和工具发现无需用户授权 |
| Agent → AKS | `POST /internal/knowledge/v1/tasks` | 服务身份 + 用户 Bearer，同范围独立委托，沿用现有 SSE 投影；不通过 Skill。若本根已申请授权，须附同一授权头并交叉核验 |
| Web → Skill | 现有 `GET /mcp-servers`、`GET /mcp-servers/{name}` | 登录可见。新前端管理请求附 `?include_builtin=true` 才返回内置项；默认仍为原视图 |

生产和 JP 采用 C+：各仓库独立发布，经预建的受信 Docker 外部网络按容器名 HTTP 直连，三个链路分别校验 `X-Folio-Workload`。HTTP 不提供机密性和传输完整性；只允许受信工作负载加入网络，外部入口禁止转发内部接口。未满足内网隔离条件前不开启。需要强制加密时改用各服务独立的 mTLS Sidecar（方案 B）。通用 `X-Folio-Service-Token` 和审计 `X-Folio-User-Id` 不能代替专用服务身份或用户授权。服务令牌、授权、用户 Bearer、完整查询及原文均不得进模型参数、日志、遥测、历史工具摘要或普通外部连接器。

### 1.1 授权请求

```json
{
  "v": 1,
  "turn_id": "turn-17",
  "session_id": "session-2",
  "budget": {"deadline_at":"2026-12-22T03:02:00Z","remaining_calls":12},
  "scope": {"mode":"selected","knowledge_base_ids":["kb-a"],"strict":false},
  "targets": [{"pos":0,"kb_id":"kb-a","kind":"folder","id":"folder-9"}]
}
```

`turn_id` 是本次用户请求的稳定根 ID，跨子任务唤醒保持不变；`session_id` 由运行时填充。`pos` 为出现序号，从 0 连续递增，保留原句重复提及的语义位置；`kind=kb|folder|file`，整库无 `id`。仅 Agent 解析原句结构，AKS 校验目标归属、有效性、最多 20 个不同目标，清单去重只用于查库。`off` 禁用；`auto` 不带 ID；`selected` 必须非空；严格 auto 必须有显式目标。未选中与选择结果为空是两个不同状态。禁止从模型改写后的字符串重新推导授权。

成功 `201` 返回 `{v:1,grant:string,expires_at:UTC时间}`。授权由 AKS 生成，使用成熟安全随机数库创建不透明句柄。AKS 在既有 Redis 的专用命名空间仅存授权查找键、用户、会话、本轮 ID、`aud=knowledge-mcp`、允许工具、范围快照、有效期；不存登录凭证、文档或正文。有效期建议 180s 且不超过终端凭证剩余有效期。首次直查才申请，同根并行调用合并申请，绝不跨轮共享；已知临近过期可在发请求前凭同一用户重新申请并重新授权。收到拒绝不自动重发。根任务终止后释放本地句柄，服务端 TTL 回收；敏感响应 `no-store`。

AKS 首次固定允许的库及显式目标上界；每次操作按该上界和实时可读范围校验。显式库、文件、目录失权或已删除直接失败，不能悄悄删掉不可读目标继续比较。目录子树按真实父子关系在执行时重算；移动出界的文件不可再读。`auto` 无目标时以首次全部可读库为上限，后续只能缩小；变空显式结束。`metadata_only` 由所选工具类别决定，不通过问句正则：空文件夹、待索引文件可列；文件目录范围与正文按库限定的文档集合分别处理。

### 1.2 MCP 传输

网关是协议客户端，AKS 是服务端。按 SDK 协商版本，支持对应初始化、能力发现、`tools/list` 和 `tools/call`。不手造 `/mcp/call` REST 冒充 MCP。工具清单 `revision` 来自已验证的六项有序定义，清单变更需兼容评审。服务标识保留 `folio_knowledge`，首页名为 `mcp_folio_knowledge__<name>`；协议端只收裸名。只读注解 `readOnlyHint=true` 不是授权。工具调用的 `_meta` 由 Skill 写入跟踪信息，不接受模型定义的 `_meta`，AKS 验证其 `turn_id` 与当前授权一致。授权放 HTTP 请求头，不能放 JSON-RPC 参数。

```json
{
  "jsonrpc":"2.0","id":27,"method":"tools/call",
  "params":{
    "name":"list_documents","arguments":{"limit":20,"offset":0},
    "_meta":{"folio.ai/turn_id":"turn-17","folio.ai/call_id":"call-4"}
  }
}
```

## 2. 六工具契约

所有输入均为对象，拒绝未知字段；下表 `!` 必填。网关不接受任意目标 URL、调用身份或范围覆盖。API 稳定名与模型短引用投影分开。输入约束在 Agent 和 AKS 两端检查，AKS 是最终裁决方。

| MCP 名称 | 参数与限制 | `data` 主要返回 | 证据级别 |
| --- | --- | --- | --- |
| `list_documents` | `keyword?` 文件名，`file_type?`，`status?` 沿用目录枚举，`limit=20` 1–50，`offset=0` 非负，`recursive=true`；`target_pos?` 指向已选目标 | `items[]` 文件名、路径、类型、大小、索引状态、资源与来源键；`total_files,total_documents,returned_files,limit,offset,has_more` | 文件或目录元数据 |
| `get_knowledge_base_overview` | `target_pos?` | `totals,per_kb[]` 文件/去重文档/文件夹数、字节数、状态与类型分布；保留各库口径 | 目录元数据 |
| `get_document_info` | `file!` 文件定位对象 | `file,name,path,status,summary?,summary_available`；不因摘要缺失伪造内容 | 文件元数据；摘要仅作线索 |
| `search_knowledge_base` | `query_text!` 非空 ≤2,000 字，`top_k=10` 1–30，`chunk_type?`，`target_pos?` | `hits[]` 片段定位、预览、分数、页码、来源键、`truncated`；置顶问答须携带相应原文，否则仅作线索 | 候选；不能把截断表格当完整数值依据 |
| `read_chunks` | `chunks!` 1–10 个片段定位，`offset_chars=0`、`max_chars?` 1–12,000/段；偏移非零时仅单段 | `items[]` 原文窗口、起止位置、全文长度、`complete,next_offset?`、来源键；按请求顺序 | 已读原文；非完整需明确显示 |
| `grep_chunks` | `query!` 1–500 字，`mode=literal` 或 `regex/boolean`，`top_k=15` 1–30，`context_chars=80` 20–300，`file?`、`chunk_type?`、`target_pos?` | `hits[]` 命中片段、窗口、来源键；`limit_reached`，不能据 Top-K 得出“全部” | 命中窗口 |

`target_pos` 只允许缩小到已验证的目标，缺省使用完整本轮范围。`chunk_type` 为 `text|image|table|code_block`，只读现成资料，不启动图片解读。文件定位为 `{knowledge_base_id,file_id}`，片段另含 `document_id,chunk_id`；所有字段为非空字符串。AKS 必须验证整个关联，不能只按 `document_id` 取任意文件。定位对象只在受信服务间传递。

**模型侧适配**：`get_document_info.file`、`grep_chunks.file` 使用本轮 `fN`，`read_chunks.chunks` 使用 `kN[]`，按本轮映射还原后才发给 Skill；直接引用的文件可在入口分配 `fN`，列表和命中返回新引用。`target_pos` 在模型侧显示为位置标签，不能由模型提供真实库 ID。其余字段相同。模型提示展示操作编号和可用于作答的 `[cN]`，但两者不可互换。AKS 内部原有 `dN/sN/cN` 仍只属于子任务。无需依赖同一 TCP 连接、MCP session 或同一 worker。模型工具定义由发现的协议定义按白名单投影，不能复制一套失去约束的手写 schema。

## 3. 返回结果

成功示例为 JSON-RPC `result`。MCP 线上的 `structuredContent` 对应 Python SDK 的 `structured_content`；Skill 返回其对象而非 `result_to_text`。`content` 只有简短说明，不把两份内容同时放进提示词。

```json
{
  "isError":false,
  "content":[{"type":"text","text":"当前范围内无文件。"}],
  "structuredContent":{
    "v":1,"turn_id":"turn-17","call_id":"call-4","tool":"list_documents",
    "kind":"catalog","status":"empty","truncated":false,
    "data":{"items":[],"total_files":0,"total_documents":0,"returned_files":0,"offset":0,"limit":20,"has_more":false},
    "sources":[{"key":"s1","source_type":"catalog_metadata","knowledge_base_id":"kb-a","chunk_id":"catalog:kb:kb-a","score":1.0}],
    "coverage":[0],"elapsed_ms":42
  }
}
```

本例对应 2026-12-22 03:00 UTC 发起的空文件夹查询。`kind=catalog|content`，`status=ok|empty|partial`；`coverage` 是被实际查询的资料位置集合，无显式目标为 `[]`，并非所有命中都支持用户结论。`sources` 中每行有响应内唯一 `key`、`source_type`（`file_metadata|catalog_metadata|chunk`）、`knowledge_base_id,chunk_id,score`；文件需 `file_id,file_name`，正文还需 `document_id`，可带 `section_title,page_index,preview`。`page_index` 从 0 开始，前端展示加一。正文在写入现有 Citation 时将 `chunk` 转旧格式缺省类型。行内 `source_keys` 必须可解。`empty` 是授权查询正常完成，不等于支持任意否定结论。

建议结构化返回最大 256 KiB，原文合计每次最多 24,000 字符。先按完整条目或原文窗口裁剪，再序列化；`partial` 给出未返回定位或续读偏移，不能截断 JSON 或割裂来源。单条无法在上限内表达则返回 `RESULT_TOO_LARGE`。前端只看摘要和经登记的来源，正文工具输出不进入进度帧。

## 4. 委托与故障

`POST /internal/knowledge/v1/tasks` 请求沿用授权请求字段，增加 `call_id,task,original_query,prior_refs?`。`original_query` 是用户原句，保留资料出现关系；`task` 是主模型委托的单一子目标，不能增加范围。`prior_refs` 只传定位和已查缺口，按原范围重验。旧 `/api/chat/turns[/scoped]` 不改，新模式不向旧接口塞可能被忽略的字段。新 SSE 维持 `phase/note/tool_call.*/result/error`，最终 `result` 保留 `answer,answer_kind,citations,stats,usage`，加 `v,turn_id,call_id,coverage,gaps`；结论只能由主模型作为本轮证据使用。目标超范围、协议不兼容或身份不明均禁止回落宽接口。

MCP 工具业务失败用 `isError=true` 与 `structuredContent.error={code,message}`，网关统一转下表 HTTP 状态和 `{v,turn_id,call_id,error}`。认证及传输错误可在 HTTP 或协议层提前失败。不得根据 `message` 文本猜类别。

| 状态 / 代码 | 处理 |
| --- | --- |
| 400/422 `INVALID_ARGUMENT`，413 `RESULT_TOO_LARGE` | 可在同权限、剩余预算下修正参数或缩小窗口；不自动委托 |
| 401 `UNAUTHENTICATED/GRANT_EXPIRED`，403 `FORBIDDEN/SCOPE_DENIED`，404 `TARGET_UNAVAILABLE` | 本根请求知识通道终止，取消未完成知识分支，禁止切换、重试或凭历史补答；用户重新登录或选择后另开请求 |
| 409 `REVISION_MISMATCH/RESULT_MISMATCH`，502 `INVALID_RESULT` | 拒绝未验证结果，告警；新路径不降级为旧协议 |
| 503 `GATEWAY_UNAVAILABLE`，504 `GATEWAY_TIMEOUT` | 仅明确网关不可用或到网关连接失败，且无拒绝、原范围可重验时，模型可选择一次同范围委托；先取消原调用并丢弃迟到结果 |
| 503 `AKS_UNAVAILABLE/GRANT_STORE_UNAVAILABLE`，未知 5xx、取消、额度耗尽 | 明确失败，不假借网关故障换路 |

同一根请求拒绝优先于暂不可用。已下发但状态不明的超时先核实是否有授权失败；无法区分时不自动放行。授权失败永远不是“未查到文件”。

同根后续申请和委托使用 AKS 内部 `(用户,会话,turn_id)` 绑定的首份范围上界。首次进入任一路径时原子创建，竞争者读取同一份；此记录与 grant 分开，保留至根执行截止后，禁止旧根在记录失效后重建。直接委托无须先向 Agent 签发 MCP grant。网关故障不影响 AKS 读取上界。授权存储故障则拒绝新路径，不转用旧接口。`budget.deadline_at`（UTC）和 `budget.remaining_calls`（非负整数）由 Agent 填入授权与委托请求；AKS 取本地限额和传入值的较小者，不接受模型覆盖。
