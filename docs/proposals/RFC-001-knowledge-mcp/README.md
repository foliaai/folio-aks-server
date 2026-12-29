# RFC-001：Folio Knowledge MCP 与主子智能体协作

| 字段 | 值 |
| --- | --- |
| 编号 / 日期 | RFC-001 / 2026-12-22 |
| 状态 | 已实现首版，默认关闭；本地联调通过，未通过发布验收。见[实测与待验项](00_shared/07_local_validation.md) |
| 一句话 | 主模型选操作或委托；Skill Server 代理标准 MCP；AKS 控制资料边界；子任务交付有出处的结论；只有主智能体发布正式回答。 |
| 建议先看 | 本页产品决策、[两条回答路径](00_shared/02_data_flow.md)、[协议的授权部分](00_shared/01_protocol.md) |

本仓库维护共享协议、跨系统验收和 AKS 设计。各项目在各自的 `docs/proposals/RFC-001-knowledge-mcp/` 下维护 `01_design.md` 和 `02_testing_and_acceptance.md`。第 2.1 节的跨仓库链接指向 `dev` 分支。

**部署与设计的区别**：本文的“网关”指 Skill Server 的 MCP 客户端职责。生产和 JP 使用 [C+ 独立部署方案](../../../deploy/knowledge/README.md)，不额外部署 Knowledge TLS 网关。下文的代码行号和建设缺口记录实施前的状态，当前进度见[任务清单](00_shared/06_task_checklist.md)。

## 0. 背景

### 0.1 为什么需要改变

`@测试知识库 有哪些文档？` 指定了资料，不等于“请启动另一个智能体”。目前普通首页把二者绑定；严格模式又绕过首页常规工具选择。结果是主模型想自己列文件也没有工具可用。目标不是把目录问题改成零模型，而是像 `web_search` 与 `ask_research_agent` 一样，允许主模型决定要数据还是独立结论。

### 0.2 核对基线

本地工作树 2026-12-22：Agent `ec877b8`、AKS `242b08e`、Skill Server `d64aac0`、Web `01345fe`、Skill Core `1b5e667`。**包含未提交的范围、目录和计时变更**，尤其 AKS 的 `catalog_service.py` 等文件尚未纳入当前 HEAD；不能只凭上述提交号还原基线。实现前应确认前置改动已进入目标分支，不能覆盖它们。

[五题测量](https://github.com/foliaai/folio-agent-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/background/D2-D3-D4-20261221/%E9%80%90%E8%BD%AE%E6%98%8E%E7%BB%86.md)为前一天的隔离样本，未加载外部 MCP。目录有 3 次首页请求、0 次 AKS 模型请求，合计 8,607 Token、5.75s。四道正文题中三个首批候选未覆盖全部最终来源。新路径尚无实测，不据此承诺收益。

### 0.3 代码现实核对（实施前基线）

**已经存在**

| 能力 | 当前工作树证据（路径相对于各仓库） |
| --- | --- |
| 主模型工具、委托和收件箱 | Agent `src/tools/registry.py:26-83`、`src/subagent/profile.py:41-79`、`src/runtime/session_runtime.py:359-406` |
| 用户授权、资料解析、目录及 11 种知识能力 | AKS `api/dependencies/auth.py:26-67`、`src/service/knowledge/inline_scope.py:70-163`、`catalog_service.py:272-377`、`src/service/chat/tools/registry.py:22-44` |
| 外部 MCP 发现、代理、管理员启停 | Skill `api/routers/mcp.py:111-157,247-276`、`mcp_service.py:609-693`；Agent `src/tools/external.py:126-154,265-320` |
| 实时步骤、后台状态、引用和回放 | Web `lib/hooks/useAgentChat.ts:129-163,517-575`；Agent `db/mongodb/repositories/agent_message_repo.py:79-180,252-278` |

**尚未建设**

| 缺口 | 为什么不能直接复用现状 |
| --- | --- |
| AKS MCP 服务端、受限授权和跨调用阅读 | AKS `main.py:43-95` 未挂载 MCP，`pyproject.toml` 未声明 SDK；现有工具依赖 `KnowledgeNavToolKit` 和会话映射 |
| 可信第一方网关、结构化证据 | Skill `api/schemas.py:212-221` 仅返回文本与状态，`mcp_manager.py:258-300` 会拼接、截断结构化结果 |
| 普通和严格模式的共同选择器与发布检查 | Agent `src/runtime/agent_loop.py:377-443,478-529` 是两条路径，既没有六工具入口也没有直查证据归属 |
| 不可编辑的系统服务 | Web `lib/api/mcp.ts:30-99` 只有全局 `can_manage`，输入菜单也消费服务列表 |

**与旧文档或假设的偏差**

| 假设 | 实际 | 本 RFC 处理 |
| --- | --- | --- |
| ADR-0005 的两个聊天端都消费外部 MCP | AKS `0c53740`、Web `67a591f` 将通用能力移到首页 | AKS 新增的是服务端，不恢复外部 MCP 客户端 |
| 上次分析优先内置 HTTP 工具、严格模式不变 | 本次已选择标准 MCP、严格模式同版统一 | 取代旧建议；不得另设同义 REST 直查工具 |
| 已有用户 ID 请求头就是资料授权 | Skill `api/dependencies/service_token.py:30-52` 校验服务令牌，`mcp_service.py:665-693` 的用户 ID 供审计 | 需要 AKS 验证的终端用户委托，不信模型参数和审计头 |
| 把当前 `query` 改成子任务描述即可 | Agent `src/subagent/knowledge/runner.py:183-207` 覆盖任务，AKS `chat_service.py:514-525` 从原句解析范围 | 分开传目标与可信引用，旧服务不得静默忽略新范围 |

### 0.4 已确认产品决策（实现不得自行替换）

| ID | 决策 | 目的 |
| --- | --- | --- |
| D01 | AKS 提供标准 Knowledge MCP，首版只供 Folio，经 Skill Server | 兑现标准接口；本期不开放外部登录或第三方直连 |
| D02 | 首页开放 `list_documents`、`get_knowledge_base_overview`、`get_document_info`、`search_knowledge_base`、`read_chunks`、`grep_chunks` | 覆盖目录、定位、精确查找和全文核实 |
| D03 | 自动模式无 `@` 仍直接提供六项；不引入按需发现模型轮 | 主模型自主选择，接受固定工具输入代价 |
| D04 | 明确 `@资料` 的资料事实必须查证；程序不按问句类型选工具 | 约束证据，不指定执行者 |
| D05 | 普通和严格模式均可选 MCP 或委托；严格正文保留独立隔离复核与逐段校验 | 统一选择权，不削弱严格模式 |
| D06 | 子智能体只回传结论、依据及缺口；主智能体负责最终回答 | 不新增子答案接管通道，不强制逐句重写 |
| D07 | 管理页内置只读，管理员同样不能更改 | 可信地址不由普通连接器配置 |
| D08 | 网关暂不可用时允许模型同范围委托；权限拒绝、范围无效禁止换路 | 区分可用性与授权 |

## 1. 目标、边界和原则

| 维度 | 覆盖 | 评审入口 |
| --- | --- | --- |
| 产品 WHY | 已确认 | 上表；目录、资料比较、混合任务、严格查证 |
| 架构 WHAT | 已设计 | §2；主模型按任务决定谁执行，AKS 的一次工具操作不启动问答循环 |
| 技术 HOW | 需联调 | 协议、各项目设计、测试样例；SDK 版本联调和内网入口为上线门槛 |
| 演进 WHEN/IF | 已设计 | 分批发布、旧客户端、在途请求与回退 |

**不做**：问题正则路由、额外分类模型、所有工具 MCP 化、开放外部客户端、重建 AKS 独立聊天、上传索引或检索参数改造。现有严格模式禁止外部来源、资料范围不可扩大、现有会话回放均是约束。识别结构化 `kb://` 标记不是意图分类。

| 原则 | 设计符合度 | 依据 |
| --- | --- | --- |
| Agent ADR-0004 原生内置工具保留 | PASS | 原生六项不搬迁，不平行提供新的 HTTP 知识直查 |
| ADR-0005 网关集中管理 MCP | PARTIAL，需增补 ADR | Skill 仍是 MCP 客户端；第一方服务由部署预置，区别于管理员添加的全员外部服务 |
| AKS 最终判权、目录与正文分离 | PASS（设计） | 不将“空集合”解释为自动范围；元数据不充当段落证据 |
| Web App Router、严格 TS、Tailwind、现有 WS | PASS（设计） | 沿用原组件、帧与回放，不新增第二个聊天客户端 |

## 2. 总体架构

```text
Web ── WS ── Agent 主模型 ── 选择直接操作 ── Skill 第一方连接器 ── MCP ──┐
                  │                                                    │
                  ├─ 用户身份换本轮授权（无业务数据）───────────────────┤ AKS
                  └─ 选择委托 ── 受限任务 SSE ── Knowledge Agent ───────┘
                                                       同一范围、目录、检索、阅读实现
主智能体 ← 直接证据 / 子任务结论 → 本轮发布校验 → 严格正文独立复核 → 正式消息
```

**提议而非既定要求**：使用 AKS 短期不透明授权、既有 Redis 存储和专用网关分支；工具使用标准 Streamable HTTP，用户授权交换与既有委托是控制面，不是另一条直查路径。严格委托在隔离轮内等结果，普通委托保留后台执行。超时、限额、工期与性能数字均为待测建议。

### 2.1 项目与文档索引

| 仓库 | 技术与范围 | 详细文档 |
| --- | --- | --- |
| `folio-aks-server` | FastAPI、MCP SDK、Redis、MySQL/MongoDB；范围、证据及六工具 | [设计](01_design.md) · [测试和验收](02_testing_and_acceptance.md) |
| `folio-skill-server` | FastAPI、MCP Client；可信连接器与只读视图 | [设计](https://github.com/foliaai/folio-skill-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/01_design.md) · [测试和验收](https://github.com/foliaai/folio-skill-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/02_testing_and_acceptance.md) |
| `folio-agent-server` | Agents SDK、WS、MongoDB；自主选择、引用、委托与发布 | [设计](https://github.com/foliaai/folio-agent-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/01_design.md) · [测试和验收](https://github.com/foliaai/folio-agent-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/02_testing_and_acceptance.md) |
| `folio-web` | Next.js、TS；只读服务、消息回放、来源 | [设计](https://github.com/foliaai/folio-web/blob/dev/docs/proposals/RFC-001-knowledge-mcp/01_design.md) · [测试和验收](https://github.com/foliaai/folio-web/blob/dev/docs/proposals/RFC-001-knowledge-mcp/02_testing_and_acceptance.md) |

`folio-skill-core` 不管 MCP，`folio-auth-core`/`folio-auth-server` 沿用现有签发验签，不新增跨仓库依赖。部署侧需配置内网访问限制；根目录 `Caddyfile.dev` 和本地 `folio-infra/caddy/Caddyfile` 仅作路由现状参考，实际生产网关位置待上线前确认。

### 2.2 兼容风险

| 风险 | 等级 | 处理 |
| --- | --- | --- |
| I1 空范围扩大、身份错配、网关失败被误当授权 | CRITICAL | 逐次判权、类型化错误与同范围委托 |
| I2 中间流、旧引用或并发结果误作证据 | CRITICAL | 发布前缓冲、按原始请求归属、严格复核 |
| I3 旧网关、同名服务与只读入口被当作外部配置 | HIGH | 新路由隔离、冲突阻断、后端拒写 |
| I4 后台终态与回放时序 | HIGH | 保留持久化屏障、去重、取消优先 |
| I5 工具输入和额外服务跳数 | MEDIUM | 本地缓存已验证的定义，数据调用不缓存权限；独立计时 |

## 3. 相关材料与实施入口

[首页五题基线](https://github.com/foliaai/folio-agent-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/background/D2-D3-D4-20261221/README.md)和[工具与委托的选型分析](https://github.com/foliaai/folio-agent-server/blob/dev/docs/proposals/RFC-001-knowledge-mcp/background/knowledge-tools-and-agents.md)记录决策过程，不是本期规范。冲突以 D01–D08 和本期协议为准。原计划先独立校正计量，再联调 AKS、Skill、Agent、Web，最后按会话灰度。

1. [协议与六工具](00_shared/01_protocol.md)
2. [执行时序、状态与影响](00_shared/02_data_flow.md)
3. [性能基准与目标](00_shared/03_performance_targets.md)
4. [实施计划、发布和回退](00_shared/04_implementation_plan.md)
5. [跨系统验收](00_shared/05_acceptance_overview.md)
6. [TDD 任务清单](00_shared/06_task_checklist.md)
7. [本地联调记录与发布差距](00_shared/07_local_validation.md)
