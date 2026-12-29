# Knowledge MCP：生产与 JP 独立部署（C+）

每个仓库仍由自己的 GitHub Actions 和 Compose 发布、重建及回退。没有统一启动命令、TLS 网关或证书挂载。生产 Web 仍由 SSH/PM2 发布；JP Web 的 Next 服务端转发使用 Docker DNS。工作区开发编排不参与发布。

## 1. 一次性网络准备

| 环境 | 触发分支 | 环境文件 | 各项目 Compose | 预建外部网络 |
| --- | --- | --- | --- | --- |
| 生产 | `main` | `.env.production` | `docker-compose.yml` | `mysql_default` |
| JP | `jp_model_lake_adapt` | `.env.jp` | `docker-compose.jp.yml` | `folio-backend-jp` |

同一环境的服务必须在同一 Docker Engine 上，Runner 标签本身不保证这一点。生产用 `docker network inspect mysql_default` 确认已有网络及成员，勿重建数据库网络。JP 在**首次发布任何一个新 Compose 前**执行：

```bash
docker network inspect folio-backend-jp >/dev/null 2>&1 || docker network create --driver bridge folio-backend-jp
```

外部网络不随单个项目的 `compose down` 删除。生产后续迁移到专用网络时，先接入所有服务再切换解析；只要这些服务还共用 `mysql_default`，就不能认为后端流量已与数据库网络隔离。

**安全边界**：HTTP 明文传输服务令牌、用户 Bearer、Grant 和知识内容，Token 不是加密。仅限受信同机网络；检查成员、限制 Docker 管理权限和宿主机 8000/8001 的可达范围。公网反向代理、隧道和其他入口禁止转发 `/internal/knowledge/*` 和带前缀的等价路径，不能靠容器名或 Host 白名单鉴权。若要求传输加密，不启用 C+，改用各个服务管理的 mTLS Sidecar。

## 2. 分发配置

在本地维护每个仓库的完整配置，核对数据库、模型及认证配置后，安全传输并替换部署机同仓库的 `.env.production` 或 `.env.jp`（部署用户持有，权限 `0600`）。令牌已包含在各自的环境文件里，不需要额外分发令牌文件、证书或目录。

| 仓库 | 使用方 | 启用 MCP 时需要的令牌 |
| --- | --- | --- |
| `folio-aks-server` | AKS API，Worker 显式置空 | `KNOWLEDGE_AGENT_AKS_TOKEN`、`KNOWLEDGE_SKILL_AKS_TOKEN` |
| `folio-skill-server` | Skill | `KNOWLEDGE_AGENT_SKILL_TOKEN`、`KNOWLEDGE_SKILL_AKS_TOKEN` |
| `folio-agent-server` | Agent | `KNOWLEDGE_AGENT_AKS_TOKEN`、`KNOWLEDGE_AGENT_SKILL_TOKEN` |

每个环境使用三个不同的随机值，同名值只在对应两端一致。轮换时同步更新该链路两端的环境文件并重建对应容器。不要在构建、日志或 Web 中注入令牌。授权和任务仍需用户 Bearer，工具调用仍需受限 Knowledge Grant。

### JP 常规服务地址（即使 MCP 关闭也要改）

| 仓库 | `.env.jp` 配置 |
| --- | --- |
| Auth | 无新增变量；先发布接入网络 |
| Skill、AKS、Agent | `AUTH_SERVER_URL=http://folio-auth-api-jp:8003` |
| AKS、Agent、Web | `SKILL_SERVICE_URL=http://skill-service-jp:8001` |
| Agent | `AKS_BASE_URL=http://aks-api-jp:8000` |
| Web | `AUTH_SERVICE_URL=http://folio-auth-api-jp:8003` |

Web 的 `NEXT_PUBLIC_*` 仍用浏览器可达的地址。Next rewrites 在构建时读取配置，改完用 Web 自己的流水线重新构建。JP 首次迁移先发布 Auth，再发布 Skill、AKS、Agent 和 Web，确保服务提供方在调用方切换地址之前已接入网络。生产原有常规服务地址无需调整。

### Knowledge MCP 配置

| 仓库 / 变量 | 生产 | JP |
| --- | --- | --- |
| AKS `KNOWLEDGE_MCP_HOSTS` | `aks-api:8000` | `aks-api-jp:8000` |
| Agent `KNOWLEDGE_AKS_URL` | `http://aks-api:8000` | `http://aks-api-jp:8000` |
| Agent `KNOWLEDGE_SKILL_URL` | `http://skill-service:8001` | `http://skill-service-jp:8001` |
| Skill `KNOWLEDGE_MCP_URL`（启用后） | `http://aks-api:8000/internal/knowledge/mcp` | `http://aks-api-jp:8000/internal/knowledge/mcp` |

先保持 AKS `KNOWLEDGE_MCP_ENABLED=false`、Skill `KNOWLEDGE_MCP_URL=`、Agent `KNOWLEDGE_PATH=legacy`。在各仓库目录使用 `docker compose config -q` 或 `docker compose -f docker-compose.jp.yml config -q`，不要打印包含真实令牌的完整配置。

## 3. 启用、验收和回退

1. 确认普通登录、Web 转发、聊天和原知识助手正常，服务名在目标网络可解析，外部入口不可访问内部接口。
2. AKS 设 `KNOWLEDGE_MCP_ENABLED=true`，仅重新部署 AKS。再为 Skill 填写表中的完整 URL，单独发布 Skill。
3. 在 Agent 项目目录执行以下只读检查。JP 把 `docker-compose.yml` 改成 `docker-compose.jp.yml`。Agent 无需提前开启 `mcp_v1`。

```bash
docker compose -f docker-compose.yml exec -T agent-api /opt/venv/bin/python - <<'PY'
import asyncio
from src.tools.knowledge_mcp import BASE, client

async def check():
    async with client("SKILL", 12) as http:
        response = await http.get(BASE + "/tools")
        response.raise_for_status()
        assert len(response.json()["tools"]) == 6
        print("Agent -> Skill: six tools")

asyncio.run(check())
PY
```

4. 在 Agent 填写 `KNOWLEDGE_USER_ALLOWLIST` 或 `KNOWLEDGE_SESSION_ALLOWLIST`，再设 `KNOWLEDGE_PATH=mcp_v1` 并单独发布。两者同时设置取交集，均空表示全量。验证有权限和无权限的账号、委托任务和续读后再放量。
5. 回退先恢复 Agent `legacy`，等已派发任务结束，再清空 Skill MCP 地址、关闭 AKS 开关。每一步只需重建对应服务，单纯 `restart` 不会重载环境变量。网络迁移与 MCP 开关无关，回退 MCP 不必撤销网络。
