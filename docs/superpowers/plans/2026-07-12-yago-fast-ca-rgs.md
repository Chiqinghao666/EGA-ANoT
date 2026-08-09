# YAGO Fast CA-RGS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不运行 RGS 的前提下，提供一条可在一小时预算内完成的 YAGO ANoT + CA-RGS 实验链路，并保证所有 CA-RGS 调参只发生在 valid 上。

**Architecture:** ANoT 的图与基础分数在每个 split 只计算一次，落盘为可复用的 score cache。CA-RGS 的三类证据由缓存行批量补充，valid 选择固定规则和融合参数，test 仅读取冻结产物。运行器在每阶段记录预算和输入摘要，超过上限即中止并说明原因。

**Tech Stack:** Python 3、NumPy、scikit-learn、pytest、现有 ANoT/CA-RGS 模块。

---

### Task 1: 明确 YAGO 数据与预算配置

**Files:**
- Create: `yago_experiment_config.py`
- Test: `tests/test_yago_experiment_config.py`

- [ ] **Step 1: 写失败测试**

```python
from yago_experiment_config import YAGO_BUDGET, yago_params

def test_yago_budget_is_below_one_hour_and_disables_rgs():
    assert YAGO_BUDGET.total_seconds <= 3600
    assert yago_params()["run_rgs"] is False
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest -q tests/test_yago_experiment_config.py`
Expected: FAIL because module does not exist.

- [ ] **Step 3: 最小实现配置**

```python
@dataclass(frozen=True)
class RuntimeBudget:
    total_seconds: int = 3600
    model_seconds: int = 600
    mining_seconds: int = 1200
    evaluation_seconds: int = 1200

def yago_params() -> dict:
    return {"run_rgs": False, "hop": 10, "span": 50, "span_t": 50, "span_m": 50}
```

- [ ] **Step 4: 运行测试并确认通过**

Run: `pytest -q tests/test_yago_experiment_config.py`
Expected: PASS.

### Task 2: 将 ANoT 基础分数缓存为 split 级输入

**Files:**
- Create: `scripts/build_anot_score_cache.py`
- Test: `tests/test_anot_score_cache.py`

- [ ] **Step 1: 写失败测试**

```python
def test_cache_key_changes_when_anot_parameters_change():
    assert cache_key("YAGO", {"hop": 10}) != cache_key("YAGO", {"hop": 9})
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest -q tests/test_anot_score_cache.py::test_cache_key_changes_when_anot_parameters_change`
Expected: FAIL because `cache_key` is absent.

- [ ] **Step 3: 实现确定性缓存键与原始分数行写入**

缓存必须包含 `dataset`、split、ANoT 参数、异常 pickle 哈希和模型哈希；每行写 `kind,s,r,o,t,label,anot_score`，不得写 test 阈值或 test 调参结果。

- [ ] **Step 4: 运行缓存单元测试**

Run: `pytest -q tests/test_anot_score_cache.py`
Expected: PASS.

### Task 3: 使 CA-RGS 从缓存行计算证据并冻结 valid 选择

**Files:**
- Modify: `scripts/evaluate_ca_rgs.py`
- Modify: `contrastive_conflict_mining.py`
- Test: `tests/test_atomic_ca_rgs_integration.py`
- Test: `tests/test_protocol_guard.py`

- [ ] **Step 1: 写失败测试**

```python
def test_test_split_uses_frozen_valid_artifacts_and_never_searches_weights(tmp_path):
    result = run_cached_ca_rgs(..., split="test", frozen_from=valid_artifact)
    assert result["weight_search_calls"] == 0
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest -q tests/test_atomic_ca_rgs_integration.py -k frozen_valid_artifacts`
Expected: FAIL because cached path is absent.

- [ ] **Step 3: 最小实现**

新增 `--score-cache-dir`、`--reuse-score-cache`、`--runtime-budget-seconds` 参数；valid 允许建规则/选择融合，test 强制读取 valid 冻结 rules、weights、threshold。YAGO 时间规则只从 YAGO train facts 挖掘。

- [ ] **Step 4: 运行协议与集成测试**

Run: `pytest -q tests/test_atomic_ca_rgs_integration.py tests/test_protocol_guard.py`
Expected: PASS.

### Task 4: 添加一小时运行器与 YAGO smoke 验证

**Files:**
- Create: `scripts/run_yago_ca_rgs.py`
- Modify: `scripts/README_REPRO.md`
- Test: `tests/test_yago_experiment_config.py`

- [ ] **Step 1: 写失败测试**

```python
def test_runner_plan_contains_anot_and_ca_rgs_but_not_rgs():
    stages = planned_stages(dataset="YAGO")
    assert "anot" in stages and "ca_rgs" in stages and "rgs" not in stages
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest -q tests/test_yago_experiment_config.py -k runner_plan`
Expected: FAIL because runner does not exist.

- [ ] **Step 3: 实现运行器**

运行器顺序为 `verify-inputs -> build/reuse-model -> generate/verify-anomalies -> build score caches -> mine valid rules -> evaluate valid -> evaluate frozen test -> report`。每阶段将 wall time 写入 JSON；预算超限抛出错误且不产出最终结果。

- [ ] **Step 4: 运行 smoke 与代码质量检查**

Run: `pytest -q tests/test_yago_experiment_config.py tests/test_anot_score_cache.py && python -m py_compile yago_experiment_config.py scripts/build_anot_score_cache.py scripts/run_yago_ca_rgs.py`
Expected: PASS and exit 0.

### Task 5: 在真实 YAGO 产物上做短剖析，不跑全量

**Files:**
- Create: `scripts/profile_yago_ca_rgs.py`
- Modify: `scripts/README_REPRO.md`

- [ ] **Step 1: 写失败测试**

```python
def test_profile_reports_per_stage_seconds_and_sample_throughput():
    report = summarize_profile([{"stage": "score_cache", "seconds": 2.0, "rows": 100}])
    assert report["score_cache"]["rows_per_second"] == 50.0
```

- [ ] **Step 2: 运行测试并确认失败**

Run: `pytest -q tests/test_yago_experiment_config.py -k profile_reports`
Expected: FAIL because profile module is absent.

- [ ] **Step 3: 实现剖析摘要并运行 10 个时间桶 smoke**

Run: `python scripts/run_yago_ca_rgs.py --limit-times 10 --runtime-budget-seconds 300 --dry-run false`
Expected: 输出每阶段耗时和预测全量耗时；不声称全量一小时达标，直到真实全量计时完成。

