# 04 · 实施顺序、依赖与发布

[TDD 清单](06_task_checklist.md) · [验收](05_acceptance_overview.md)。估算单人 12 个工程日，按每天约 6h 的实现和测试时间；不含生产接入审批、等待环境、长时模型采样。每个任务的路径、工时和 AC 详见清单；并行团队可在协议冻结后用同一 fixture 联调。不是开工或上线授权。

| 日 | 阶段 / 任务 | 输入和交付 |
| --- | --- | --- |
| 1 | Phase 0 · T01–02 | 确认工作树基线，复现 AKS 预算拒绝漏计并修复。与功能解耦 |
| 2 | Phase 0 · T03–04 | 首页实际请求数及跨服务去重。以五题对账为出口，可独立提交用于建立对照；不同时调整模型策略 |
| 3 | Phase 1 · T05–06 | 冻结六工具与错误样本，验证 SDK 生命周期、协商及网络身份；不满足则先停在夹具阶段 |
| 4 | Phase 1 · T07–08 | AKS 授权、原位目标、空集与并发拒绝状态，对照旧路径 |
| 5 | Phase 1 · T09–10 | 六项结构化操作、跨连接补读、旧 kit 渲染差异测试 |
| 6 | Phase 1 · T11–12 | 新任务入口及共享预算；独立验证新旧 SSE，不从新入口回落旧范围 |
| 7 | Phase 2 · T13–14 | Skill 第一方连接器、错误分类、只读视图与命名隔离 |
| 8 | Phase 3 · T15–16 | Agent 模式矩阵、认证材料、工具装配、可观测性和授权复用 |
| 9 | Phase 3 · T17–18 | 资源映射、主子范围、同根证据与普通后台汇报 |
| 10 | Phase 3 · T19–20 | 严格复核、全出口发布保护、终态竞态与历史回放 |
| 11 | Phase 4 · T21–22 | Web 只读管理、名称与来源、交互回归 |
| 12 | Phase 5 · T23–24 | 跨系统脚本、真实登录冒烟、灰度和回退演练；正式 P95 另计 |

**关键路径**：Phase 0 与协议夹具可并行。AKS 服务端 → Skill 确认协议传输 → Agent 直查。AKS 任务入口 → Agent 新委托。两条路径会合后才能验证严格模式；Web 用固定事件样本先行。禁止将阶段性代码直接上线为“普通模式已开、严格模式以后再做”的产品状态。

## 配置和上线顺序（拟议）

| 负责方 | 新增开关或前置 | 失败时 |
| --- | --- | --- |
| 部署 | 配置 Agent→AKS、Agent→Skill、Skill→AKS 的服务身份、固定内部地址与入口 ACL。根目录 `Caddyfile.dev` 的 `/skill-api/*` 会剥前缀转发，必须在该规则前拒绝 `/skill-api/internal/*`，同步核对实际入口、直接服务端口与路由前缀 | 不满足则不启用；不能仅信 Caddy 一层 |
| AKS | `KNOWLEDGE_MCP_ENABLED=false` 默认关闭；验证锁文件、Redis TTL、权限服务与生命周期后开启内部接口 | 原聊天和 `/api/chat/turns[/scoped]` 仍可用 |
| Skill | `KNOWLEDGE_MCP_URL` 默认空；预检保留名与服务认证，验证六项清单及只读管理视图 | 不能阻塞通用 MCP 或自动切换到管理员配置目标 |
| Web | 部署向后兼容的可选字段读取及显式管理视图请求 | 老界面不传 opt-in，不出现错误编辑入口 |
| Agent | `KNOWLEDGE_PATH` 取 `legacy`（默认）或 `mcp_v1`；先测试用户再按稳定会话白名单开启 | 仅新根决定版本，子任务和被抢占的汇报保持根版本 |

```python
# Proposed: version selected once, never in response to a tool error
root.version = choose_rollout_version(session_id)
driver = {"legacy": legacy_turn, "mcp_v1": knowledge_turn}[root.version]
return await driver(root)
```

**运行中不可达不同于回退部署**。新模式分支内，明确网关不可用可由模型同范围委托；授权拒绝一律失败，不执行 `legacy_turn`。滚动部署若缺任一 v1 服务，旧客户端继续旧协议，新客户端不发送窄范围给宽接口。同一会话在途任务按根版本分组，不把旧通知与新证据合并。系统只读条目不由 Agent 功能开关写库启停。

## 停止与回退

1. 范围越界、未审核泄露、来源串轮、协议不一致均停止放量。安全事件时先阻断相应新路径并终止在途执行，不能依赖等 TTL 解决。普通性能问题先关闭新根灰度，保留已开始任务的原服务直至自然排空或停止。
2. 反序退 Agent → Skill → AKS；保留兼容 Web 与新增可选字段读取，不清库、不删历史。回退后切回发布前产品行为，包括旧严格模式与行内委托，不声称旧版仍具备自主直查。
3. 回放 v1 目录、正文、取消与 strict 记录；检查旧版 `items`、`citations`、会话计数、`turn.done` 解锁。记录旧接口调用量与未完成任务，在旧客户端仍依赖时不删除 API。

## 代码保留与退出清单

保留 AKS `catalog_service.py`、旧 `catalog_router.py/catalog_answer.py`、`KnowledgeNavToolKit`、独立聊天、检索优化及 Agent 的 `ask_knowledge_agent`、Research、`CitationRegistry`、后台管理和通用外部 MCP。提取的是六项操作、范围和结果转换，不重写搜索与数据库访问。新模式移除强制委托、原句覆盖和旧严格早退；旧分支只为兼容保留。正式验收且所有调用方迁移后另开清理评审，当前无删除任务。
