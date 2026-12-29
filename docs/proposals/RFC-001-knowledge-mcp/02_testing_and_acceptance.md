# AKS · 验收与测试先行

[返回 RFC-001](README.md) · [实测与待验项](00_shared/07_local_validation.md)

以下是验收标准与测试草案，不是测试结果。

[设计](01_design.md) · [跨系统](00_shared/05_acceptance_overview.md)。这些是实施时先落地的测试样例，尚未运行。`aks` 为拟建的异步夹具：真实 ASGI + MCP Client，隔离 Redis，受控用户与同文档副本，替换检索、LLM 及单调时钟。`ac` 需在 pytest 配置注册。

| ID | 优先级 | Given | When | Then |
| --- | --- | --- | --- | --- |
| AC-AKS-001 | P0 | 预算拒绝一次工具提议并收尾 | 聚合实际调用 | 两次 usage 都计入，未执行工具不计 |
| AC-AKS-002 | P0 | 标准连接器、空目录、同文档两个文件 | 发现并调用目录 | 恰六项；目录按文件统计、空页不扩库；0 问答请求 |
| AC-AKS-003 | P0 | 限定文件，另一副本不在目标内 | 读取混合批、移出目录、撤权或重放到其他根 | 整批拒绝，0 条越界内容 |
| AC-AKS-004 | P0 | 预览、精确词、长片段 | 跨连接检索、grep、续读 | 定位和来源可复现，裁剪显式，旧 kit 行为不变 |
| AC-AKS-005 | P0 | 原句有 A/B，任务仅核对差异 | 分别调用新任务与旧 scoped SSE | 原位范围不变，任务不被覆盖，旧协议兼容 |

```python
import pytest

@pytest.mark.ac("AC-AKS-001")
def test_budget_rejection(aggregate_budget_run):
    out = aggregate_budget_run(rejected_tokens=13333, final_tokens=800)
    assert (out.model_requests, out.total_tokens, out.executed) == (2, 14133, 0)

@pytest.mark.ac("AC-AKS-002")
async def test_list(aks):
    assert set(await aks.tools()) == aks.expected_six
    page = await aks.list_at("empty-folder")
    assert (page.total_files, aks.chat_calls) == (0, 0)
    copies = await aks.list_at("two-copies")
    assert (copies.total_files, copies.total_documents) == (2, 1)

@pytest.mark.ac("AC-AKS-003")
@pytest.mark.parametrize("change", ["other-copy", "revoked", "moved", "other-turn"])
async def test_scope(aks, change):
    result = await aks.mixed_batch_after(change)
    assert result.code in {"FORBIDDEN", "SCOPE_DENIED", "TARGET_UNAVAILABLE"}
    assert not result.items

@pytest.mark.ac("AC-AKS-004")
async def test_cross_connection(aks):
    hit = await aks.search("training")
    exact = await aks.grep("0.001")
    assert hit.locator == exact.locator
    parts = await aks.read_in_new_connections(hit.locator, max_chars=32)
    assert parts[0].next_offset == 32
    assert "".join(p.text for p in parts) == aks.original

@pytest.mark.ac("AC-AKS-005")
async def test_task(aks):
    task = await aks.compare_targets(["A", "B"], task="only compare")
    assert task.coverage == [0, 1] and aks.delegated_goal == "only compare"
    assert (await aks.old_scoped_turn()).event == "result"
```

沿用 `test/service/chat/test_kb_scope.py`、`test_catalog_tools.py`、`test_headless_turn.py`、`test_chat_budgets.py` 夹具。再覆盖未索引文件、特殊字符文件夹、并发预算、授权过期、服务重启和 ASGI 退出清理。零模型直查只指问答请求，检索向量化单独记录。
