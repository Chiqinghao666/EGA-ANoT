# ANoT / EGA-ANoT 复现命令

所有命令都在仓库根目录下执行。

## 必要文件

本仓库只提交源码和较小的文本数据。模型 pickle、异常样本 pickle、日志和输出目录都属于生成文件，不提交到 git，需要按下面命令重新生成。

对 `ICEWS14s` 来说，clone 后仓库里应当已经包含这些必要输入文件：

```text
data/ICEWS14s/train.txt
data/ICEWS14s/valid.txt
data/ICEWS14s/test.txt
data/ICEWS14s/entity2id.txt
data/ICEWS14s/relation2id.txt
data/ICEWS14s/stat.txt
```

下面这些文件是复现过程中生成的，不需要手动复制，也不会提交到仓库：

```text
data/ICEWS14s/types.txt
data/ICEWS14s/e2types.txt
data/ICEWS14s/types_bad.txt
data/ICEWS14s/e2types_bad.txt
data/ICEWS14s/graph.pickle
data/ICEWS14s/static_model.pickle
data/ICEWS14s/temporal_model.pickle
data/ICEWS14s/conceptual_errors.pickle
data/ICEWS14s/time_errors.pickle
data/ICEWS14s/missing_errors.pickle
data/ICEWS14s/test_and_valid_triples.pickle
```

## 1. 安装环境

```bash
python -m pip install -r requirements.txt
```

其中 `prefixspan` 是复刻作者 notebook 生成实体类型时需要的依赖。

## 2. 生成 ICEWS14s 实体类型文件

### 2.1 外部数据集的整数 ID 规范化

`Graph`、异常生成和 CA-RGS 都要求 `train.txt`、`valid.txt`、`test.txt`
中的四元组为整数 ID。部分公开 ICEWS/GDELT 版本保留实体和关系名称，例如
`Abdul_Kalam\tMake_statement\tIndia\t123`；不能直接用于本项目。

先确认数据目录同时包含 `entity2id.txt`、`relation2id.txt`，再执行：

```bash
python scripts/prepare_anot_dataset.py --dataset ICEWS05-15
```

该命令将三个 split 原子地转换为整数四元组，并将原始命名文件保留在
`data/ICEWS05-15/raw_named/`。如果输入本来已经是整数 ID，它不修改任何文件。
对 GDELT 同理：

```bash
python scripts/prepare_anot_dataset.py --dataset GDELT
```

### 2.2 生成实体类型文件

使用复刻作者 notebook 逻辑的脚本：

```bash
python scripts/generate_types_from_notebook.py \
  --dataset ICEWS14s \
  --k 10
```

该命令会生成：

```text
data/ICEWS14s/types.txt
data/ICEWS14s/e2types.txt
data/ICEWS14s/types_bad.txt
data/ICEWS14s/e2types_bad.txt
```

我们已经改过 `graph.py`，它既能读取 `types_bad/e2types_bad`，也能回退读取 `types/e2types`。

## 3. 构建 Graph、静态模型和时态模型

```bash
python scripts/build_temporal_model.py \
  --dataset ICEWS14s \
  --verbosity 10000 \
  --static-passes 2 \
  --temporal-passes 1
```

该命令会生成：

```text
data/ICEWS14s/graph.pickle
data/ICEWS14s/graph_new.pickle
data/ICEWS14s/static_model.pickle
data/ICEWS14s/static_model_new.pickle
data/ICEWS14s/temporal_model.pickle
data/ICEWS14s/temporal_model_new.pickle
```

ICEWS14s 构建完成后的 sanity check 大致应为：

```text
temporal rule edges 约为 5064
explained facts 约为 0.767
```

## 4. 生成 ICEWS14s 异常样本

这里使用我们复现论文时确认的比例：

```bash
python scripts/generate_anomalies.py \
  --dataset ICEWS14s \
  --seed 42 \
  --conceptual-ratio 0.3 \
  --time-ratio 0.3 \
  --missing-ratio 0.3 \
  --time-span 200
```

该命令会生成：

```text
data/ICEWS14s/conceptual_errors.pickle
data/ICEWS14s/conceptual_errors_new.pickle
data/ICEWS14s/time_errors.pickle
data/ICEWS14s/missing_errors.pickle
data/ICEWS14s/test_and_valid_triples.pickle
```

## 5. 评估原版 ANoT 协议

```bash
python scripts/evaluate_anot_valid_protocol.py \
  --dataset ICEWS14s \
  --valid-update true \
  --test-update true
```

该命令使用 valid set 选择阈值，并在扫描过程中进行 online update，用于复现原版 ANoT 的检测指标。

## 6. 评估我们新增的 Rule-Graph Evidence Scoring

先跑一个小规模 smoke test：

```bash
python scripts/evaluate_rule_graph_scoring.py \
  --dataset ICEWS14s \
  --limit-times 10 \
  --limit-samples-per-kind 40 \
  --show-progress false \
  --write-rows \
  --max-evidence-rules 20
```

完整运行：

```bash
python scripts/evaluate_rule_graph_scoring.py \
  --dataset ICEWS14s \
  --show-progress true \
  --write-rows \
  --max-evidence-rules 50 \
  --max-common-entities 50
```

输出文件会写到：

```text
rule_graph_scoring_outputs/
```

## 7. 评估 Safe-AnoT 规则漂移感知与安全更新

先跑一个小规模 smoke test：

```bash
python scripts/evaluate_safe_anot.py \
  --dataset ICEWS14s \
  --limit-times 10 \
  --show-progress false \
  --write-rows
```

完整运行：

```bash
python scripts/evaluate_safe_anot.py \
  --dataset ICEWS14s \
  --show-progress true \
  --write-rows
```

该脚本会输出三类结果：

```text
baseline_temporal：原版 ANoT time error 分数
safe_temporal：加入 rule drift / validity 后的 time error 分数
safe_update：update / reject / quarantine 以及污染率等安全更新指标
```

输出文件会写到：

```text
safe_anot_outputs/
```

## 可选：YAGO

本仓库的 `data/YAGO` 与 ANoT 作者公开仓库的 YAGO 输入文件一致。为与作者公开的时间异常构造协议对齐，必须先按下面命令重新生成异常文件：

```bash
mkdir -p logs
PYTHONUNBUFFERED=1 python scripts/generate_anomalies.py \
  --dataset YAGO \
  --seed 42 \
  --conceptual-ratio 0.6 \
  --time-ratio 0.3 \
  --missing-ratio 0.6 \
  --time-span 50 \
  --time-candidate-mode early \
  2>&1 | tee logs/yago_original_anomalies_$(date +%Y%m%d_%H%M%S).log
```

该命令固定从训练集最早的 10 个时间点抽取 Time errors 的错位来源。完成后检查输出中的：

```text
time_candidate_mode: early
manifest_path: data/YAGO/anomaly_generation_manifest.json
```

`before_span` 和 `all_before` 仅适用于额外研究性实验；它们改变了时间异常的分布，不能直接与原版 ANoT 的 YAGO 结果比较。之后运行 AnoT 或 CA-RGS 时，使用现有的 `YAGO` 参数即可。
