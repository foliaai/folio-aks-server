# 05 · 跨系统验收

[性能指标](03_performance_targets.md) · [清单](06_task_checklist.md)。本页为将来实施的验收规范，非执行报告。P0 阻断发布；P1 阻断扩大灰度，需在复测或专项评审后放行。

| ID | 优先级 | Given | When | Then |
| --- | --- | --- | --- | --- |
| AC-E2E-001 | P0 | 普通 `@库`、21 个文件、重复副本及空目录 | 模型选择列第 2 页或查空目录 | 正确条目、总数、状态、分页和元数据来源；无子卡及后台唤醒，回放一致 |
| AC-E2E-002 | P0 | A/B 两个目标，文件同内容不同副本，换轮或撤权 | 直查、跨连接补读、任务缩小、与另一用户并发 | 正文、来源与文件副本全在授权范围，旧编号不授权，拒绝后换路次数为 0 |
| AC-E2E-003 | P0 | 严格资料模式和带历史的老会话 | 用脚本分别选直查、委托；审核拒绝、段落缺证、纯目录、混合结果 | 两选项都能使用；复核看不到历史/外部工具，未核正文零外流，合法目录不伪造片段 |
| AC-E2E-004 | P0 | 有同范围委托条件或知识库已关闭 | 模拟网关不可用、用户拒绝、AKS 失败、混合 `@资料` 和外部服务 | 仅明确网关故障可自主委托一次；off 两路关闭；正常外部调用无资料授权 |
| AC-E2E-005 | P0 | 老前端、管理员、老 Agent、新网关，或已存在同名服务 | 滚动上线、尝试编辑内置项、切回旧版本 | 服务只读、旧清单无内置项、冲突不覆盖，普通外部 MCP 继续可用 |
| AC-E2E-006 | P0 | 并发子任务、直查来源、早完成和用户插话 | 抢占、停止、断线、切范围、重连回放 | 同一 `call_id` 不重复，停止无迟到正文，不混来源，输入框可继续使用 |
| AC-E2E-007 | P1 | 原五题、固定快照、正式登录和同窗口对照 | 冷暖分组重放并核对 HTTP 次数、模型用量、检索和前端 | 达到 P1–P6 对应门槛；严格与普通分开，给出失败样本和性能结论 |

## 证据要求

测试数据包含私有、团队和公共库，两个不同用户，空文件夹、未索引/失败的副本、同名与重复内容、索引有效的长表格、互相矛盾或未报告的数值。不能用真实私有资料填入公开报告。记录源文档、页码及事实核对结论，不把模型答案当标准答案。

| 场景 | 必查的事实 |
| --- | --- |
| 目录 | 文件条目数和去重文档数分开，状态、分页、空结果均可解释 |
| 概述 | 摘要与原文区分；主要方法和数据与来源吻合 |
| 训练 | 数据集、训练配置、单位与具体实验对应 |
| 速度 | 型号、硬件、尺度、单位、测试条件不串组 |
| 对比 | 每格可追溯，未查到不自动等于论文未报告；主子不重复搜索同一已查目标 |

脚本化模型只为分别命中两条路径，不作为真实自主选择率。建议在隔离联调工程编写以下测试，`stack` 提供真实网关与 AKS、隔离存储和脚本化模型，`benchmark` 读取另行采集的匿名样本：

```python
import pytest

@pytest.mark.ac("AC-E2E-001")
async def test_page(stack):
    r = await stack.catalog(page=2)
    assert (r.files, r.total, r.child_calls, r.metadata_sources) == (1, 21, 0, 1)
    assert r.replay == r.live

@pytest.mark.ac("AC-E2E-002")
async def test_isolation(stack):
    r = await stack.concurrent_copies_with_revocation()
    assert not r.foreign_sources and not r.calls_after_denial

@pytest.mark.ac("AC-E2E-003")
@pytest.mark.parametrize("path", ["direct", "delegated"])
async def test_review(stack, path):
    r = await stack.reject_strict_draft(path)
    assert not r.draft_in_ws_or_history and r.reviewer_isolated

@pytest.mark.ac("AC-E2E-004")
async def test_fallback(stack):
    assert await stack.child_counts_after(["offline","deny","aks-down","off"]) == [1,0,0,0]

@pytest.mark.ac("AC-E2E-005")
async def test_rolling(stack):
    r = await stack.upgrade_and_rollback()
    assert r.legacy_unchanged and r.system_readonly and r.conflict_blocked

@pytest.mark.ac("AC-E2E-006")
async def test_interruption(stack):
    r = await stack.interrupt_and_reconnect()
    assert r.live == r.replay and not r.duplicates and r.input_ready

@pytest.mark.ac("AC-E2E-007")
def test_evidence(benchmark):
    assert benchmark.complete_cells and not benchmark.failed_thresholds
```

交付清单：脱敏 `trace` 关联表、每题分组时延与用量、错误分类、人工来源核对表、浏览器实时与回放对照、回退演练记录。不将模型选择不同但质量正确的单个样本判为违规。
