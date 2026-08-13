# YAGO 原版时间异常协议对齐设计

## 目标

以仓库现有 `data/YAGO` 为固定输入数据，恢复与 ANoT 作者公开 YAGO 实验一致的时间异常生成方式，并在该固定协议上重新评估 AnoT 与 CA-RGS。该工作不改变 CA-RGS/HDTB 的规则、特征、模型权重或评分函数。

## 已确认的差异

当前 `scripts/generate_anomalies.py` 对 `YAGO` 和 `YAGO11k` 默认返回 `before_span`：对于目标时间 `t`，只能从 `t - 50` 及更早的训练时间中取错误事实。

ANoT 作者公开的 YAGO 异常构造使用 `early`：始终从训练集最早的十个时间点中抽取时间错位事实。当前本地 `data/YAGO` 已与作者公开仓库的文件哈希一致，因此只需要修正异常生成协议，不需要替换数据集。

## 设计

1. 删除 YAGO/YAGO11k 的 `before_span` 隐式默认值；所有数据集在未显式传参时默认 `early`。
2. 保留 `before_span` 和 `all_before` 作为明确的研究性可选模式，但其输出不得标记为原版 ANoT 可比结果。
3. 为每次异常生成写入 JSON 协议清单，至少包含数据文件 SHA256、seed、三类异常比例、`time_span`、`time_candidate_mode`、每个 split 的正负样本数量。评估入口读取并在输出中记录该清单哈希。
4. 增加测试：YAGO 默认解析为 `early`；显式 `before_span` 仍可用；协议清单稳定记录生成参数。

## 固定实验口径

```bash
python scripts/generate_anomalies.py \
  --dataset YAGO \
  --seed 42 \
  --conceptual-ratio 0.6 \
  --time-ratio 0.3 \
  --missing-ratio 0.6 \
  --time-span 50 \
  --time-candidate-mode early
```

随后在 valid 上选择 CA-RGS 权重和阈值；test 只加载已冻结的规则、权重与阈值。不会使用 test 标签或 test 指标决定任何参数。

## 验证边界

本地只运行语法检查和相关单元测试，不运行完整 YAGO 实验。完整运行由用户在服务器执行。

## 成功标准

- 未显式指定模式时，YAGO 生成 `early` 异常。
- 每一份生成异常文件都能追溯到唯一的协议清单。
- 之后报告的 YAGO 数字可以说明为“与作者公开代码的数据和时间异常生成协议对齐”。
- 结果是否高于论文表格由冻结协议下的实际实验决定，不预设或承诺数值。
