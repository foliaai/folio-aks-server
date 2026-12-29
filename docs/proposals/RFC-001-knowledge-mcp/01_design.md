# AKS · 共享知识操作和标准 MCP 服务端

[返回 RFC-001](README.md) · [实测与待验项](00_shared/07_local_validation.md)

设计中的代码片段用于说明方案，行号以提案时的代码为准。当前实现见 [MCP 服务端](../../../src/service/knowledge/mcp_server.py)、[授权与范围](../../../src/service/knowledge/grants.py)和[契约测试](../../../test/service/knowledge/test_mcp_contract.py)。

[协议](00_shared/01_protocol.md) · [验收](02_testing_and_acceptance.md)

**范围**：新增标准 MCP 服务端、授权与受限委托适配器；改造六项操作共享返回值。独立知识聊天、旧 SSE、其余五个工具、上传与检索算法不改。无新 MySQL 表或持久聊天 session 用于直查。

## 1. 入口和依赖

本地 Skill 环境安装 `mcp 2.3.0`，AKS 尚无该包。拟在 AKS `pyproject.toml` 增加与网关一致的 SDK 兼容范围并锁定已验证版本。该 SDK 客户端依赖 `httpx2`；不要替换 AKS 自己的 `httpx`。下面仅为已核对 API 签名的装配草图，未在 AKS 启动。

```python
# Proposed: main.py + src/service/knowledge/mcp_server.py
from mcp.server import MCPServer

server = MCPServer("folio-knowledge")
transport = server.streamable_http_app(
    streamable_http_path="/mcp", stateless_http=True, json_response=True,
)
```

在 `main.py` 的 FastAPI lifespan 中把 `server.session_manager.run()` 与现有初始化、预热、释放嵌套，避免以为 mount 后会自动启动子应用 lifespan。将授权和委托 HTTP 路由先注册，最后挂载 `/internal/knowledge` 子应用，组合结果恰为 `/internal/knowledge/mcp`。限制 Host、Origin 和内网服务身份，ASGI 边界对 MCP 请求独立认证，不能假定 FastAPI 的 HTTP Depends 覆盖 mount。确认 SDK 2.3 实际接受的协商版本、`_meta` 访问、连接关闭和结构化错误；若高层工具装饰器不能保留业务错误，使用同 SDK 的低层 handler，不拼装自定义 MCP。

## 2. 共享调用边界

```python
# CURRENT CODE — src/service/chat/tools/handlers/grep_chunks.py:24-25 — DO NOT MODIFY HERE
_MAX_PATTERN_LEN = 500
_MAX_TOP_K = 30
```

```text
原来：ChatService → KnowledgeNavToolKit → handler → 业务查询 → 文本 + kit 副作用
目标：Kit handler → 结构化操作 → 本地 formatter（原 alias、进度、证据）
      MCP handler → 同一操作  → MCP formatter（稳定定位、来源、上下限）
```

```python
# Proposed: src/service/knowledge/operations.py
async def execute(op, args, scope):
    checked = await scope.for_operation(op, args)
    result = await OPERATIONS[op](checked, args)
    return validate_sources(result, checked)
```

| 操作 | 复用 | 要抽离或补足 |
| --- | --- | --- |
| list / overview / info | `src/service/knowledge/catalog_service.py`、`src/service/chat/tools/handlers/catalog.py` | 在同步工作线程建立、关闭 DB session。保留按文件条目计数、去重文档数、独立空目录统计；摘要加载不能改变来源级别 |
| search | `src/service/chat/tools/handlers/search_knowledge_base.py`、`src/service/knowledge/retrieve_service.py` | 复用已预热的检索服务、原有 planner 开关、`documents_by_kb`、置顶依据与删除过滤；结果先结构化再截预览。直查不调用 `ChatService.chat_stream` |
| grep | `src/service/chat/tools/handlers/grep_chunks.py` | 复用字面、正则、布尔和片段关联过滤；同一超时内执行，提供是否达到上限。绑定 file 时核验库与文件副本，不把文档 ID 当授权 |
| read | `src/service/chat/tools/handlers/read_chunks.py`、`tools/kit.py` 导航检查 | 将定位验证与批量读取提取为共享操作，整批预先验权，混入越界项整批拒绝。并发阅读和数据库工作不阻塞事件循环 |

`src/service/knowledge/inline_scope.py` 将目标解析和用户原句替换拆开。旧入口保留原解析函数，内部调用同一组范围查询。`resolve_kb_scope` 接受空列表表示自动，必须在调用前明确区分 `all_readable / bounded / empty`；只有自动初始化可传全范围。目录操作按 `catalog_by_kb` 筛交集，正文按每库 `documents_by_kb` 及 file 映射做索引状态与墓碑检查，不把 `status=2` 当可读正文。引用重复内容时优先选当前范围内真实文件，不在所有副本间随机选一个。无索引、已删除、无权限三种结果分开。

## 3. 任务与执行状态

`api/routers` 下新增内部 `knowledge_v1.py`。授权控制器复用 auth-core 和 `src/db/redis/connection/factory.py`，授权及根上界分别使用带过期的命名空间。范围记录仅存库 ID 和原始目标、严格标记与截止时间，不缓存整棵目录或用户名下的资料。新任务与新 MCP 请求共用范围解析、预算预留和拒绝状态；新请求不能复用老凭证或改换主体。多进程同根计数用 Redis 原子条件更新，失败即拒绝新执行，不能重置。

`tasks` 适配 `HeadlessTurnService`，沿用临时会话清理和事件聚合。保留原句用于定位；模型只收到受委托的目标和必要的目标标签，不把原句内其他任务变成新指令。`prior_refs` 先批量重验再转本地别名。结果 `coverage` 由实际操作计算；`answer_kind=catalog` 必须同时带可验证目录字段和真实元数据来源。正文引用预览不够核实时允许主模型补读相同目标。禁止让子任务绕回 Skill 调自己。

新任务调用 AKS 现有问答循环时不启用 `detect_catalog_intent` 选择执行路径；保留旧 `catalog_router.py` 与 `catalog_answer.py` 服务独立对话与旧接口。任务内部若只使用目录操作，以已完成的操作类别和结构化结果返回目录证据，而不是用问句猜类别。`src/service/chat/chat_service.py` 的模型 `acc.finalize()` 后先记账再校验预算；收尾请求也计入 `headless_turn_service.py`，不改变成功答案的存储语义。
