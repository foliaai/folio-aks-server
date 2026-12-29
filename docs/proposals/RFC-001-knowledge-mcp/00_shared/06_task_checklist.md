# 06 · 可执行开发清单

`D2-D3-D4-20261221/` 指原多仓工作区的专项目录，不是 AKS 仓库内的目录。跨项目脚本和原始样本未随设计文档归档。

[实施计划](04_implementation_plan.md) · [验收场景](05_acceptance_overview.md) · [本地实测与差距](07_local_validation.md)。勾选表示对应实现及本地回归已完成，不代表整项发布验收已通过。未勾选项已有实现或脚本，仍缺环境验证。路径均相对标明的仓库。

## Phase 0 · 独立计量修复

- [x] T01 · 2h · AKS `test/service/chat/test_chat_budgets.py`：复现被拒绝轮漏记与收尾请求，AC-AKS-001。
- [x] T02 · 4h · AKS `src/service/chat/{chat_service,headless_turn_service}.py`：先记账再分支，去重汇总，AC-AKS-001。
- [x] T03 · 4h · Agent `src/runtime/{agent_loop,model_client}.py`、`test/unit/test_subagent_background.py`：记录真实请求与原逻辑轮，AC-AGT-006。
- [x] T04 · 2h · 联调 `D2-D3-D4-20261221/{observe,check}.py`：追加独立对账用例，不覆盖旧样本，AC-E2E-007。

## Phase 1 · AKS

- [x] T05 · 3h · AKS `pyproject.toml`、`uv.lock`、`test/service/knowledge/test_mcp_contract.py`：锁定 SDK，固定发现、授权、业务错误与返回样本，AC-AKS-002。
- [ ] T06 · 3h · AKS `main.py`、`src/service/knowledge/mcp_server.py`；部署 `Caddyfile.dev` 与实际入口：验证 mount、内部访问、关闭与公有路径隔离，AC-AKS-002、AC-E2E-005。
  - [x] C+：生产与 JP 保持独立流水线，预建外部网络按容器名直连，逐跳凭证和授权隔离。见 [部署手册](../../../../deploy/knowledge/README.md)；远程入口 ACL 和真实发布验收待执行。
- [ ] T07 · 3h · AKS `api/routers/knowledge_v1.py`、`src/service/knowledge/grants.py`：auth-core、TTL、身份和根上界，AC-AKS-003。
  - [x] P0 开发环境子项：授权批处理、范围查询复用、令牌撤销与跨轮拒绝、真实 Redis 并发预算及 MySQL 只读分段对照，见[验证记录](07_local_validation.md)。部署环境验证仍待完成。
- [x] T08 · 3h · AKS `src/service/knowledge/{inline_scope,kb_access}.py`：目标顺序、空集、缩小、复制件和撤权测试，AC-AKS-003、AC-E2E-002。
- [x] T09 · 3h · AKS `src/service/knowledge/operations.py`、`src/service/chat/tools/handlers/catalog.py`：目录三操作结构化、统计与旧适配，AC-AKS-002。
- [x] T10 · 3h · AKS `src/service/chat/tools/{kit,handlers/search_knowledge_base,handlers/grep_chunks,handlers/read_chunks}.py`：共享正文操作和窗口，AC-AKS-004。
  - [x] P1-Vector-01/02：在线稠密、稀疏召回不返回向量；MongoDB 只回填匹配 QA。开发库只读对照与一致性检查见[验证记录](07_local_validation.md)，不替代 T24。
- [x] T11 · 3h · AKS `src/service/knowledge/mcp_server.py`、`test/service/knowledge/test_mcp_contract.py`：六项真实跨连接调用、来源闭合及预算，AC-AKS-002、AC-AKS-004。
- [x] T12 · 3h · AKS `api/routers/knowledge_v1.py`、`src/service/chat/{chat_service,headless_turn_service}.py`：任务与范围分离、SSE 兼容，AC-AKS-005。

## Phase 2 · Skill Server

- [ ] T13 · 3h · Skill `knowledge_connector.py`、`api/routers/knowledge.py`、`main.py`：发现、内网直连与开发 mTLS 兼容、并发身份隔离、错误分类与计时，AC-SKL-002、AC-SKL-003、AC-SKL-004。
- [x] T14 · 3h · Skill `api/{schemas,routers/mcp}.py`、`mcp_service.py`、`tests/test_mcp_api.py`：保留名预检、只读管理与旧清单隔离，AC-SKL-001、AC-E2E-005。

## Phase 3 · Agent

- [x] T15 · 3h · Agent `api/routes/ws/chat.py`、`src/runtime/{knowledge_scope,session_runtime}.py`：绑定已验主体和根，校验授权来源，AC-AGT-001、AC-E2E-002。
- [x] T16 · 3h · Agent `src/tools/knowledge_mcp.py`、`src/runtime/agent_loop.py`、`src/subagent/profile.py`：六项声明、模式表与自主选择，AC-AGT-001。
- [x] T17 · 3h · Agent `src/runtime/citations.py`、`src/tools/knowledge_mcp.py`：本轮资源表与来源集合、补读、拒绝旧标号，AC-AGT-002、AC-AGT-005。
- [x] T18 · 3h · Agent `src/subagent/{knowledge/client,knowledge/runner,background,local}.py`：可验证委托、统一结果、拒绝优先与同范围故障处理，AC-AGT-004。
- [x] T19 · 3h · Agent `src/runtime/agent_loop.py`：隔离选择、独立复核及所有公开输出检查，AC-AGT-003、AC-E2E-003。
- [ ] T20 · 3h · Agent `src/runtime/session_runtime.py`、`db/mongodb/{models/agent_message,repositories/agent_message_repo}.py`、`api/routes/v1/sessions.py`：抢占、屏障、压缩、重启回放，AC-AGT-005、AC-E2E-006。

## Phase 4 · Web

- [x] T21 · 3h · Web `lib/api/mcp.ts`、`app/skills/page.tsx`、`components/mcp/{McpServerList,McpServerDetail}.tsx`、`components/agent/slash/useSlashCatalog.ts`：内置只读与输入入口去重，AC-WEB-001、AC-WEB-002。
- [ ] T22 · 3h · Web `components/agent/AgentChatPanel.tsx`、`lib/hooks/useAgentChat.ts`、`lib/agent-subagent.ts`：名称、引用、旧历史、移动端与停止，AC-WEB-003、AC-WEB-004。

## Phase 5 · 验收

- [ ] T23 · 3h · 联调拟新增 `D2-D3-D4-20261221/acceptance/test_knowledge_mcp.py`：真实 SDK、登录 WS、范围、混合任务、断线和回退，AC-E2E-001、AC-E2E-002、AC-E2E-003、AC-E2E-004、AC-E2E-005、AC-E2E-006。
- [ ] T24 · 3h 准备，采样另计 · 联调拟新增 `D2-D3-D4-20261221/acceptance/benchmark.py`：冒烟通过后另行执行五题新旧冷暖对照、复核成本和发布门槛，AC-E2E-007。
