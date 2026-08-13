# YAGO 原版时间异常协议对齐 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让本地 YAGO 在未显式指定模式时使用 ANoT 作者公开协议的 `early` 时间异常构造，并使生成产物带有可审计的协议元数据。

**Architecture:** `scripts/generate_anomalies.py` 是唯一的异常数据写入入口。它将取消 YAGO 的隐式 `before_span` 分支，并在写出 pickle 后写入同目录 JSON 清单。该清单只描述输入与生成参数，不读取标签、不参与模型训练或评分。

**Tech Stack:** Python 3、argparse、pickle、json、hashlib、pytest。

---

## 文件结构

- 修改：`scripts/generate_anomalies.py`。统一模式默认值、生成和写入协议清单。
- 修改：`tests/test_yago_time_generation.py`。将旧的 YAGO 特殊默认值测试替换为原版 `early` 默认值和显式替代模式测试。
- 新增：`tests/test_anomaly_generation_manifest.py`。在临时最小数据集上验证清单内容与 SHA256。
- 修改：`scripts/README_REPRO.md`。记录 YAGO 的固定原版运行命令，以及 `before_span` 不能用于论文直接对比的限制。

### Task 1: 锁定 YAGO 的默认时间模式

**Files:**
- Modify: `scripts/generate_anomalies.py:21-47`
- Test: `tests/test_yago_time_generation.py`

- [ ] **Step 1: 写出失败的回归测试**

将 YAGO 默认行为断言改为：

```python
def test_yago_implicit_mode_uses_original_early_pool():
    args = parse_args(["--dataset", "YAGO"])
    assert args.time_candidate_mode == "early"
```

并保留显式模式优先级：

```python
def test_explicit_candidate_mode_takes_priority_over_default():
    assert resolve_time_candidate_mode("YAGO11k", "before_span") == "before_span"
```

- [ ] **Step 2: 运行测试，确认旧实现失败**

Run: `pytest tests/test_yago_time_generation.py -v`

Expected: 第一个测试失败，因为旧代码返回 `before_span`。

- [ ] **Step 3: 实现统一默认值**

将函数替换为：

```python
def resolve_time_candidate_mode(dataset, requested_mode):
    """Return the ANoT-compatible default unless the CLI explicitly overrides it."""
    del dataset
    return requested_mode if requested_mode is not None else "early"
```

同时把 CLI help 改成：

```python
help="Time-error source timestamps. Defaults to the original ANoT early pool for every dataset."
```

- [ ] **Step 4: 运行回归测试**

Run: `pytest tests/test_yago_time_generation.py -v`

Expected: PASS，且 YAGO `early` 的候选时间数量为 10。

- [ ] **Step 5: 提交**

```bash
git add scripts/generate_anomalies.py tests/test_yago_time_generation.py
git commit -m "fix: restore original YAGO early time anomalies"
```

### Task 2: 为生成异常文件写入协议清单

**Files:**
- Modify: `scripts/generate_anomalies.py:1-10, 229-282`
- Create: `tests/test_anomaly_generation_manifest.py`

- [ ] **Step 1: 写出失败的清单测试**

在 `tmp_path / "data" / "YAGO"` 中写入包含四列整数的最小 `train.txt`、`valid.txt`、`test.txt`。调用生成入口后断言 `anomaly_generation_manifest.json` 存在，并检查：

```python
assert manifest["protocol"]["time_candidate_mode"] == "early"
assert manifest["protocol"]["seed"] == 42
assert manifest["inputs"]["train.txt"]["sha256"]
assert manifest["outputs"]["time_errors.pickle"]["sha256"]
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `pytest tests/test_anomaly_generation_manifest.py -v`

Expected: FAIL，文件不存在。

- [ ] **Step 3: 实现确定性清单写入**

添加：

```python
def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

在四个 pickle 均落盘后构造并写入 `dataset_dir / "anomaly_generation_manifest.json"`：

```python
manifest = {
    "schema_version": 1,
    "dataset": args.dataset,
    "protocol": {
        "seed": args.seed,
        "conceptual_ratio": args.conceptual_ratio,
        "time_ratio": args.time_ratio,
        "missing_ratio": args.missing_ratio,
        "time_span": time_span,
        "time_candidate_mode": args.time_candidate_mode,
    },
    "inputs": {name: {"sha256": sha256_file(dataset_dir / name)} for name in ("train.txt", "valid.txt", "test.txt")},
    "outputs": {name: {"sha256": sha256_file(dataset_dir / name)} for name in output_names},
    "counts": {
        "valid": {
            "positive_facts": sum(len(items) for items in data["valid_by_time"].values()),
            "conceptual_errors": sum(len(items) for items in valid_c.values()),
            "time_errors": sum(len(items) for items in valid_t.values()),
            "missing_positive_errors": sum(len(items) for items in valid_m[1].values()),
            "missing_negative_errors": sum(len(items) for items in valid_m[0].values()),
        },
        "test": {
            "positive_facts": total_pos,
            "conceptual_errors": sum(len(items) for items in test_c.values()),
            "time_errors": sum(len(items) for items in test_t.values()),
            "missing_positive_errors": sum(len(items) for items in test_m[1].values()),
            "missing_negative_errors": sum(len(items) for items in test_m[0].values()),
        },
    },
}
```

使用 `json.dump(manifest, handle, indent=2, sort_keys=True)`，并打印清单路径和 SHA256。

- [ ] **Step 4: 运行清单测试和现有生成测试**

Run: `pytest tests/test_anomaly_generation_manifest.py tests/test_yago_time_generation.py -v`

Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add scripts/generate_anomalies.py tests/test_anomaly_generation_manifest.py
git commit -m "feat: record anomaly generation protocol manifests"
```

### Task 3: 更新复现实验说明与完整轻量验证

**Files:**
- Modify: `scripts/README_REPRO.md`

- [ ] **Step 1: 添加固定 YAGO 命令和限制说明**

新增命令：

```bash
PYTHONUNBUFFERED=1 python scripts/generate_anomalies.py \
  --dataset YAGO --seed 42 \
  --conceptual-ratio 0.6 --time-ratio 0.3 --missing-ratio 0.6 \
  --time-span 50 --time-candidate-mode early
```

紧跟说明：`before_span` 与 `all_before` 仅用于额外研究性实验，不能直接与原版 ANoT YAGO 结果比较。

- [ ] **Step 2: 运行语法检查与相关测试**

Run:

```bash
python -m py_compile scripts/generate_anomalies.py
pytest tests/test_yago_time_generation.py tests/test_anomaly_generation_manifest.py -v
git diff --check
```

Expected: 三条命令均成功；不运行完整 YAGO 生成或评估。

- [ ] **Step 3: 代码审查**

检查项：默认模式没有数据集特例；清单中不存在 valid/test 标签或分数；清单写入发生在所有 pickle 成功后；README 命令显式指定 `early`。

- [ ] **Step 4: 提交**

```bash
git add scripts/README_REPRO.md
git commit -m "docs: document original YAGO evaluation protocol"
```

## 服务器运行顺序

在项目根目录执行：

```bash
mkdir -p logs
PYTHONUNBUFFERED=1 python scripts/generate_anomalies.py \
  --dataset YAGO --seed 42 \
  --conceptual-ratio 0.6 --time-ratio 0.3 --missing-ratio 0.6 \
  --time-span 50 --time-candidate-mode early \
  2>&1 | tee logs/yago_original_anomalies_$(date +%Y%m%d_%H%M%S).log
```

确认输出出现 `time_candidate_mode: early` 和 `manifest_path: data/YAGO/anomaly_generation_manifest.json` 后，再执行原有 AnoT / CA-RGS 的 valid、test 评估命令。规则文件、权重和测试阈值必须按 valid 阶段冻结。
