# 投稿前可复现实验 Runbook

本文件用于重新产出 CA-RGS 三类异常结果和 CARGO workflow 指标。所有规则挖掘只使用 train，规则筛选只使用 valid，test 只在 CA-RGS 最终评估中读取。AnoT/RGS 指标复用已保存的历史 summary，不重新计算。

## 0. 固定环境

```bash
cd /home/chiqh24/ANoT
source /home/chiqh24/miniconda3/etc/profile.d/conda.sh
conda activate anot
mkdir -p logs
git status --short
```

记录本次提交使用的 commit、`git status --short` 输出和所有日志文件名。最终每次评估会写入 `result_registry`，其中包含规则哈希和完整 Python 源码快照哈希。

## 1. 重新冻结 Time 规则

```bash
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
  2>&1 | tee logs/01_build_time_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/collect_contrastive_conflict_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --contrastive-rules-path contrastive_conflict_rules/ICEWS14s_train_contrastive_candidates.json \
  --show-progress true \
  2>&1 | tee logs/02_collect_time_valid_$(date +%Y%m%d_%H%M%S).log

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

## 2. 重新冻结 Conceptual 规则

```bash
PYTHONUNBUFFERED=1 python scripts/build_conceptual_error_graph.py \
  --dataset ICEWS14s \
  --seed 42 \
  --conceptual-ratio 0.3 \
  --max-rules 2000 \
  --show-progress true \
  2>&1 | tee logs/03_build_conceptual_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/collect_conceptual_error_hits.py \
  --dataset ICEWS14s \
  --split valid \
  --conceptual-rules-path conceptual_error_rules/ICEWS14s_train_conceptual_candidates.json \
  --output-path conceptual_error_rules/ICEWS14s_valid_conceptual_hits.json \
  --show-progress true \
  2>&1 | tee logs/04_collect_conceptual_valid_$(date +%Y%m%d_%H%M%S).log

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

若 `selected_rules=0`，不要把 Conceptual error-aware channel 放进 full 方法；只保留为负结果消融。

## 3. 重新冻结 Missing support 规则

```bash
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
  2>&1 | tee logs/05_build_missing_support_$(date +%Y%m%d_%H%M%S).log
```

Missing contrastive support 是可选通道。只有其 valid 筛选规则非空且 valid 指标优于基础 Missing support 时，再把 `missing_support_rules/ICEWS14s_missing_contrastive_filtered.json` 传给最终评估；否则使用下面的 `--no-missing-contrastive-support`。

## 4. 直接 Error-Aware CA-RGS 主结果

这条命令只重新计算 CA-RGS；AnoT/RGS 直接从历史 summary 读取，同时写出无真值标签的预测 CSV，供解释 workflow 使用。

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_ca_rgs.py \
  --dataset ICEWS14s \
  --contrastive-conflict-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --conceptual-error-rules-path conceptual_error_rules/ICEWS14s_conceptual_filtered.json \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_support_rules.json \
  --reuse-baseline-rgs-from ca_rgs_outputs/ICEWS14s_ca_rgs_full.json \
  --no-missing-contrastive-support \
  --no-manual-conflict-rules \
  --conceptual-fusion-model fair_select \
  --run-name direct_final \
  --write-rows \
  --write-predictions \
  --show-progress true \
  2>&1 | tee logs/06_direct_final_$(date +%Y%m%d_%H%M%S).log
```

检查：

```bash
python - <<'PY'
import json
path = 'ca_rgs_outputs/ICEWS14s_result_registry_full_direct_final.json'
data = json.load(open(path))
print(data['protocol_flags'])
print(data['git'])
print(data['source_snapshot']['tree_sha256'])
PY
```

必须看到 `frozen_test_evaluation=true`、`test_update_disabled=true`，并保留该 registry、对应 summary、两份 prediction CSV 与日志。

## 5. CARGO 的独立量化 workflow

此阶段只使用 train/valid evidence。`--anomaly-kind auto` 会让 Time、Conceptual、Missing 候选分别按各自 ANoT 异常协议验证，不能改为统一的 `time`。

```bash
PYTHONUNBUFFERED=1 python scripts/build_cargo_candidates.py \
  --dataset ICEWS14s \
  --sources contrastive,conceptual,missing_support \
  --contrastive-rules-path contrastive_conflict_rules/ICEWS14s_contrastive_filtered.json \
  --conceptual-error-rules-path conceptual_error_rules/ICEWS14s_conceptual_filtered.json \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_support_rules.json \
  --show-progress true \
  2>&1 | tee logs/07_cargo_candidates_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/retrieve_cargo_evidence.py \
  --dataset ICEWS14s \
  --candidates-path cargo_outputs/ICEWS14s/candidates/full.jsonl \
  --splits train,valid \
  --anomaly-kind auto \
  --name final \
  --show-progress true \
  2>&1 | tee logs/08_cargo_evidence_$(date +%Y%m%d_%H%M%S).log

PYTHONUNBUFFERED=1 python scripts/validate_cargo_rules.py \
  --dataset ICEWS14s \
  --candidates-path cargo_outputs/ICEWS14s/candidates/full.jsonl \
  --summaries-path cargo_outputs/ICEWS14s/evidence/final_summary.jsonl \
  --validation-split valid \
  --anomaly-kind auto \
  --name final \
  --min-anomaly-hits 10 \
  --min-lift 1.25 \
  --min-auc 0.505 \
  --min-direction-probability 0.90 \
  --min-rate-difference-lower 0.0 \
  --credibility 0.95 \
  --show-progress true \
  2>&1 | tee logs/09_cargo_validate_$(date +%Y%m%d_%H%M%S).log
```

## 6. CARGO-CA-RGS、解释审计与 workflow 表

```bash
PYTHONUNBUFFERED=1 python scripts/evaluate_cargo_agentic.py \
  --dataset ICEWS14s \
  --candidates-path cargo_outputs/ICEWS14s/candidates/full.jsonl \
  --validation-path cargo_outputs/ICEWS14s/validation/final.jsonl \
  --missing-support-rules-path missing_support_rules/ICEWS14s_train_missing_support_rules.json \
  --baseline-rgs-summary-path ca_rgs_outputs/ICEWS14s_ca_rgs_full.json \
  --run-name cargo_final \
  --write-rows \
  --write-predictions \
  --show-progress true \
  2>&1 | tee logs/10_cargo_final_$(date +%Y%m%d_%H%M%S).log

python scripts/explain_cargo_predictions.py \
  --dataset ICEWS14s \
  --evidence-path cargo_outputs/ICEWS14s/evidence/final.jsonl \
  --validation-path cargo_outputs/ICEWS14s/validation/final.jsonl \
  --predictions-path ca_rgs_outputs/ICEWS14s_valid_predictions_full_cargo_final.csv \
  --name final

python scripts/verify_cargo_explanations.py \
  --dataset ICEWS14s \
  --explanations-path cargo_outputs/ICEWS14s/explanations/final.jsonl \
  --evidence-path cargo_outputs/ICEWS14s/evidence/final.jsonl \
  --validation-path cargo_outputs/ICEWS14s/validation/final.jsonl \
  --name final

python scripts/summarize_cargo_workflow.py \
  --dataset ICEWS14s \
  --candidates-path cargo_outputs/ICEWS14s/candidates/full.jsonl \
  --validation-path cargo_outputs/ICEWS14s/validation/final.jsonl \
  --evidence-path cargo_outputs/ICEWS14s/evidence/final.jsonl \
  --explanations-path cargo_outputs/ICEWS14s/explanations/final.jsonl \
  --explanation-verification-path cargo_outputs/ICEWS14s/reports/final_explanation_verification.json \
  --ca-summary-path ca_rgs_outputs/ICEWS14s_ca_rgs_full_cargo_final.json \
  --name final
```

`cargo_outputs/ICEWS14s/reports/final.json` 中的 explanation faithfulness 与 hallucination rate 必须来自独立 verifier report；不要从解释文本自身的布尔字段计算。

## 7. 投稿前结论边界

- ICEWS14s 已被反复查看，本轮只能作为开发结果。冻结代码和参数后，必须在从未用于方法选择的第二数据集或新划分上复现步骤 1–6。
- 主表应同时给出 AnoT、RGS、Direct Error-Aware CA-RGS 和 CARGO-CA-RGS；不能把 Direct CA-RGS 的增益写成 CARGO 单独带来的增益。
- 若 Conceptual 或 Missing 未稳定提升，正文写成 validated optional evidence channel，并在消融或附录报告负结果；不要声称三类异常均显著提升。
