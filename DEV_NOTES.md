# 开发记录

## Frozen HDTB Evidence for CA-RGS

本目录的 HDTB 只作为 CA-RGS 的附加证据，绝不单独替代 AnoT/CA-RGS 打分。`scripts/build_hdtb_evidence.py` 从 `graph.pickle` 的训练事实单次构建并冻结 artifact；每个目标事实仅使用严格早于其时间戳的训练历史，同一时间戳、valid、test 事实均不可见。

五类关系级局部模式为 `strict`、`weak`、`single_x`、`single_y`、`bind`。模式不包含实体 ID 或具体时间，且单个事实对同一模式最多计一次。构建过程只保留聚合统计，不保留 grounding/hit 列表，并通过 `--max-patterns` 限制常驻模式数。

评估必须显式启用已冻结的 artifact：

```bash
python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --enable-hdtb-evidence \
  --hdtb-evidence-path hdtb_evidence_artifacts/ICEWS14s_hdtb_evidence.pkl \
  ...
```

若不传 `--enable-hdtb-evidence`，原 CA-RGS 特征集合和结果路径保持不变。artifact 的训练文件、训练图和 artifact SHA256 都写入 metadata/result registry；HDTB 权重仍由既有 CA-RGS valid 搜索确定，test 不参与规则构建或权重选择。

ICEWS14s 强基线复现使用 `conceptual_error_rules/ICEWS14s_conceptual_filtered_relaxed.json`、Missing temporal OOF 的 `--missing-oof-folds 4` 与 C 网格 `0.01,0.03,0.1,0.3,1.0`。HDTB 比较必须保持这些设置，不能用普通 grid 融合器代替。

## MDL-guided Conflict Rule Mining

第一阶段只挖 relation-level pair conflict rules。训练图上的 MDL suppression 只负责生成候选规则；候选规则必须再经过 valid 集异常富集筛选，test 集只用于最终一次评估。

服务器运行：

```bash
cd /home/chiqh24/ANoT
. /home/chiqh24/miniconda3/etc/profile.d/conda.sh
conda activate anot

python scripts/build_mdl_conflict_graph.py \
  --dataset ICEWS14s \
  --window 180 \
  --min-support 20 \
  --min-suppression 0.05 \
  --max-after-rate 0.35 \
  --max-rules 500
```

只在 valid 集采集逐规则命中。该脚本通过参数限制禁止读取 test：

```bash
PYTHONUNBUFFERED=1 python scripts/collect_conflict_rule_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --conflict-rules-path mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts.json \
  --show-progress true \
  2>&1 | tee logs/collect_conflict_hits_icews14s_$(date +%Y%m%d_%H%M%S).log
```

根据 valid 命中筛选规则：

```bash
python scripts/select_conflict_rules.py \
  --dataset ICEWS14s \
  --min-positive-hits 20 \
  --min-lift 1.25 \
  --min-auc 0.52 \
  --max-rules 200
```

筛选后先查看终端摘要和以下文件：

- `mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts_filtered.json`：最终可加载规则。
- `mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts_filtered.csv`：最终规则及 MDL、valid 统计和最终权重。
- `mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts_selection.json`：完整筛选报告。
- `mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts_selection.csv`：逐规则命中率、lift、AUC、拒绝原因和最终权重。
- `mdl_conflict_rules/ICEWS14s_valid_conflict_rule_hits.csv`：逐样本逐规则证据，便于人工审计。

只有同时满足以下条件，才运行最终 CA-RGS：

```text
selected_rules > 0
selected_union.positive_hit_rate > selected_union.negative_hit_rate
selected_union.auc > 0.52
```

最终评估：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --conflict-rules-path mdl_conflict_rules/ICEWS14s_pair_mdl_conflicts_filtered.json \
  --no-manual-conflict-rules \
  --write-rows \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_validated_mdl_conflict_icews14s_$(date +%Y%m%d_%H%M%S).log
```

重点观察 `ca_rgs.time.weights.pair_relation_conflict_feature` 是否大于 0，以及 time 任务的 `Precision`、`F_beta score` 和 `AUC`。当前筛选结果为空，因此 relation-pair 路线已停止，后续使用下述 atomic-rule conflict graph。

## Atomic-rule MDL Conflict Graph

relation-level valid 筛选已经确认失败：500 条候选中没有规则通过，说明纯关系抑制主要描述正常转换。下一阶段改用 AnoT atomic rule：

```text
(subject_type, relation, object_type, direction)
```

训练图构建 atomic conflict candidates：

```bash
cd /home/chiqh24/ANoT
source /home/chiqh24/miniconda3/etc/profile.d/conda.sh
conda activate anot
mkdir -p logs

PYTHONUNBUFFERED=1 python scripts/build_atomic_mdl_conflict_graph.py \
  --dataset ICEWS14s \
  --window 180 \
  --min-support 20 \
  --min-suppression 0.05 \
  --max-after-rate 0.35 \
  --max-rules 1000 \
  --show-progress true \
  2>&1 | tee logs/build_atomic_mdl_$(date +%Y%m%d_%H%M%S).log
```

只在 valid 集采集逐 atomic conflict edge 命中：

```bash
PYTHONUNBUFFERED=1 python scripts/collect_atomic_conflict_rule_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --atomic-conflict-rules-path atomic_conflict_rules/ICEWS14s_atomic_mdl_candidates.json \
  --show-progress true \
  2>&1 | tee logs/collect_atomic_hits_$(date +%Y%m%d_%H%M%S).log
```

使用 anomaly enrichment 与 Beta-Binomial 后验筛选：

```bash
python scripts/select_atomic_conflict_rules.py \
  --dataset ICEWS14s \
  --min-positive-hits 10 \
  --min-lift 1.25 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --min-rate-difference-lower 0.0 \
  --credibility 0.95 \
  --max-rules 500
```

只有同时满足以下条件才运行最终评估：

```text
selected_rules > 0
selected_union.positive_hit_rate > selected_union.negative_hit_rate
selected_union.auc > 0.505
selected_union.posterior_direction_probability >= 0.90
```

最终 CA-RGS：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --atomic-conflict-rules-path atomic_conflict_rules/ICEWS14s_atomic_mdl_filtered.json \
  --no-manual-conflict-rules \
  --write-rows \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_atomic_mdl_$(date +%Y%m%d_%H%M%S).log
```

atomic 特征消融：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --atomic-conflict-rules-path atomic_conflict_rules/ICEWS14s_atomic_mdl_filtered.json \
  --no-manual-conflict-rules \
  --ablation no_atomic \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_atomic_no_atomic_$(date +%Y%m%d_%H%M%S).log
```

主要输出：

- `atomic_conflict_rules/ICEWS14s_atomic_mdl_candidates.json/csv`
- `atomic_conflict_rules/ICEWS14s_valid_atomic_conflict_hits.csv`
- `atomic_conflict_rules/ICEWS14s_valid_atomic_conflict_hits.meta.json`
- `atomic_conflict_rules/ICEWS14s_atomic_mdl_filtered.json/csv`
- `atomic_conflict_rules/ICEWS14s_atomic_mdl_selection.json/csv`

## ANoT-protocol Contrastive Conflict Mining

relation-level 与 atomic suppression mining 均在 valid 上失败。新流程不再把 suppression 当成异常，而是严格按照 ANoT 原始 notebook 生成 train time errors，并与 train 正常事实做对比挖掘。

构建训练对比候选：

```bash
cd /home/chiqh24/ANoT
source /home/chiqh24/miniconda3/etc/profile.d/conda.sh
conda activate anot
mkdir -p logs

PYTHONUNBUFFERED=1 python scripts/build_contrastive_conflict_graph.py \
  --dataset ICEWS14s \
  --seed 42 \
  --anomaly-ratio 0.3 \
  --time-span 200 \
  --early-timestamps 10 \
  --gap-bounds 0,30,90,180,365 \
  --min-anomaly-hits 10 \
  --min-total-hits 20 \
  --min-lift 1.25 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --min-rate-difference-lower 0.0 \
  --credibility 0.95 \
  --max-rules 2000 \
  --show-progress true \
  2>&1 | tee logs/build_contrastive_$(date +%Y%m%d_%H%M%S).log
```

收集 valid 命中：

```bash
PYTHONUNBUFFERED=1 python scripts/collect_contrastive_conflict_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --contrastive-rules-path contrastive_conflict_rules/ICEWS14s_train_contrastive_candidates.json \
  --show-progress true \
  2>&1 | tee logs/collect_contrastive_valid_$(date +%Y%m%d_%H%M%S).log
```

valid 二次筛选：

```bash
python scripts/select_contrastive_conflict_rules.py \
  --dataset ICEWS14s \
  --min-anomaly-hits 10 \
  --min-lift 1.25 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --min-rate-difference-lower 0.0 \
  --credibility 0.95 \
  --max-rules 500
```

只有以下条件同时满足才运行最终评估：

```text
selected_rules > 0
selected_union.anomaly_hit_rate > selected_union.normal_hit_rate
selected_union.auc > 0.505
selected_union.posterior_direction_probability >= 0.90
```

最终 CA-RGS：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --contrastive-conflict-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --no-manual-conflict-rules \
  --write-rows \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_contrastive_$(date +%Y%m%d_%H%M%S).log
```

消融：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --contrastive-conflict-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --no-manual-conflict-rules \
  --ablation no_contrastive \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_no_contrastive_$(date +%Y%m%d_%H%M%S).log
```

## Missing Support Graph（ANoT-fair 主线）

Missing errors 的正类是 held-out 真实事实，负类是人工生成的 time/conceptual 错误候选。因此 Missing 主线不再做 conflict graph，而是做 train-facts-only 的事实支持图。

公平性边界：

```text
rule_source = train_facts_only
uses_test_facts = false
uses_valid_facts = false
uses_synthetic_train_labels = false
threshold_source = valid_only_in_evaluation
final_metric_source = test_only_in_evaluation
```

构建 Missing support rules：

```bash
cd /home/chiqh24/ANoT
source /home/chiqh24/miniconda3/etc/profile.d/conda.sh
conda activate anot
mkdir -p logs

PYTHONUNBUFFERED=1 python scripts/build_missing_support_graph.py \
  --dataset ICEWS14s \
  --gap-bounds 0,30,90,150,365 \
  --max-context-gap 365 \
  --max-context-events-per-role 25 \
  --min-support 10 \
  --min-context-count 20 \
  --min-lift 1.10 \
  --max-rules 3000 \
  --show-progress true \
  2>&1 | tee logs/build_missing_support_$(date +%Y%m%d_%H%M%S).log
```

最终 CA-RGS 评估：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_support_rules.json \
  --contrastive-conflict-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --no-manual-conflict-rules \
  --write-rows \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_missing_support_$(date +%Y%m%d_%H%M%S).log
```

只看 Missing support 信号：

```bash
python scripts/analyze_missing_support_signal.py \
  --rows-path ca_rgs_outputs/ICEWS14s_test_rows_full.csv \
  --output-path ca_rgs_outputs/ICEWS14s_missing_support_signal.json
```

注意：Missing 的融合符号不同于 time/conceptual。对 Missing 来说，`support_feature` 和 `missing_support_*` 是真实缺失事实的正向证据；`missing_precursor_feature`、`temporal_gap_feature` 和 conflict 类特征是负向证据。

## Error-Aware Agentic Rule Graph（本期实现）

本期没有改原版 `AnomalyDetector` 主体，也没有恢复 multi-view Time。整体结构是：

```text
ANoT normal rule graph = shared backbone
Time = 现有单视角 contrastive temporal displacement
Conceptual = train conceptual perturbation -> valid enrichment -> conceptual evidence
Missing = train support positives vs hard negatives -> valid enrichment -> support evidence
CARGO = 候选组织 / 证据检索 / 程序验证 / 解释审计 / update routing
```

新增协议与可复现文件：

- `protocol_guard.py`：检查 train mining、valid selection、frozen test evaluation 和 Missing leave-one-out。
- `result_registry.py`：`evaluate_ca_rgs.py` 每次运行写 `*_result_registry_*.json`，包含命令、参数 hash、规则文件 SHA256、指标、git dirty 状态和 protocol flags。

Conceptual 主线：

```bash
PYTHONUNBUFFERED=1 python scripts/build_conceptual_error_graph.py \
  --dataset ICEWS14s \
  --seed 42 \
  --conceptual-ratio 0.3 \
  --max-rules 2000 \
  --show-progress true \
  2>&1 | tee logs/build_conceptual_error_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/collect_conceptual_error_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --conceptual-rules-path conceptual_error_rules/ICEWS14s_train_conceptual_candidates.json \
  --output-path conceptual_error_rules/ICEWS14s_valid_conceptual_hits.json \
  --show-progress true \
  2>&1 | tee logs/collect_conceptual_valid_$(date +%Y%m%d_%H%M%S).log

python scripts/select_conceptual_error_rules.py \
  --dataset ICEWS14s \
  --hits-path conceptual_error_rules/ICEWS14s_valid_conceptual_hits.json \
  --output-path conceptual_error_rules/ICEWS14s_conceptual_filtered.json \
  --min-anomaly-hits 10 \
  --min-lift 1.25 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --max-rules 500
```

Missing contrastive support 主线：

```bash
PYTHONUNBUFFERED=1 python scripts/build_missing_contrastive_support_graph.py \
  --dataset ICEWS14s \
  --seed 42 \
  --missing-ratio 0.3 \
  --time-span 200 \
  --max-rules 3000 \
  --show-progress true \
  2>&1 | tee logs/build_missing_contrastive_support_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/collect_missing_contrastive_support_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_contrastive_support_candidates.json \
  --output-path missing_support_rules/ICEWS14s_valid_missing_contrastive_hits.json \
  --show-progress true \
  2>&1 | tee logs/collect_missing_contrastive_valid_$(date +%Y%m%d_%H%M%S).log

python scripts/select_missing_contrastive_support_rules.py \
  --dataset ICEWS14s \
  --hits-path missing_support_rules/ICEWS14s_valid_missing_contrastive_hits.json \
  --output-path missing_support_rules/ICEWS14s_missing_contrastive_filtered.json \
  --min-positive-hits 10 \
  --min-lift 1.10 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --max-rules 500
```

Unified evaluation：

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --contrastive-conflict-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --conceptual-error-rules-path conceptual_error_rules/ICEWS14s_conceptual_filtered.json \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_support_rules.json \
  --missing-contrastive-support-rules-path missing_support_rules/ICEWS14s_missing_contrastive_filtered.json \
  --no-manual-conflict-rules \
  --write-rows \
  --show-progress true \
  2>&1 | tee logs/ca_rgs_error_aware_unified_$(date +%Y%m%d_%H%M%S).log
```

默认安全性：

- 不传 `--conceptual-error-rules-path` 时，Conceptual 新特征完全关闭。
- 不传 `--missing-contrastive-support-rules-path` 时，Missing contrastive support 完全关闭。
- `--ablation no_contrastive` 只影响 Time 的 `contrastive_conflict_feature`。
- `--ablation no_conceptual_error` 只影响 Conceptual error-aware features。
- `--ablation no_missing_contrastive_support` 只影响 Missing contrastive support features。
- Conceptual/Missing 规则筛选结果为 0 时，不应并入 full method；保留为 optional evidence channel 或 negative ablation。
