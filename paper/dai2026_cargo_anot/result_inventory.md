# DAI 2026 论文结果清单

本文档记录论文草稿中每个数字的来源状态。当前版本只区分“已在开发过程中报告”和“待最终核验”，不是最终投稿证据。

## 已写入草稿的开发结果

| Dataset | Model | Anomaly | Precision | F_beta | AUC | 当前来源状态 |
|---|---|---|---:|---:|---:|---|
| ICEWS14s | AnoT | Conceptual errors | 0.806 | 0.790 | 0.910 | 用户此前贴出的 paper-style metrics，待从结果文件核验 |
| ICEWS14s | AnoT | Time errors | 0.672 | 0.672 | 0.788 | 用户此前指定的当前对比值，待从结果文件核验 |
| ICEWS14s | AnoT | Missing errors | 0.729 | 0.660 | 0.729 | 用户此前贴出的 paper-style metrics，待从结果文件核验 |
| ICEWS14s | Rule-graph scoring | Conceptual errors | 0.805 | 0.790 | 0.930 | 用户此前贴出的 paper-style metrics，待从结果文件核验 |
| ICEWS14s | Rule-graph scoring | Time errors | 0.736 | 0.714 | 0.784 | 用户此前贴出的 paper-style metrics，待从结果文件核验 |
| ICEWS14s | Rule-graph scoring | Missing errors | 0.729 | 0.660 | 0.729 | 用户此前贴出的 paper-style metrics，待从结果文件核验 |
| ICEWS14s | CARGO-AnoT | Time errors | 0.779 | 0.775 | 0.866 | 用户当前给出的最好 Time errors 对比值，待从结果文件核验 |

## 投稿前必须补齐

1. 每个数字对应的命令、日志路径、JSON/CSV 路径和运行时间。
2. CARGO-AnoT 在 Conceptual errors 和 Missing errors 上的最终结果。
3. 至少一组冻结参数后的 fresh dataset 或 fresh split 结果，用于降低 test-set feedback 风险。
4. Ablation：去掉 temporal displacement mining、去掉 conflict-aware evidence、去掉 agentic verifier、single-view 与 multi-view 对比。
5. Agentic evidence 质量指标：evidence retrieval coverage、verifier pass rate、explanation faithfulness、update/reject/quarantine 分布。
6. Agentic candidate source 表：symbolic、contrastive、agent-assisted 的 #Candidates、#Accepted、Mean MDL gain、Valid lift、Test Time AUC gain。
7. Safe update case 表：update、reject、quarantine 各至少一个真实 ICEWS14s 或其他数据集例子。

## 写作边界

当前论文草稿可以使用开发结果说明研究方向，但最终投稿版不能把未核验数字写成正式结论。最终主表中不能出现 Pending、TODO、空图或未核验 citation。

## 冻结实验要求

1. 所有 test 结果必须来自 frozen rules、frozen weights 和 frozen thresholds。
2. 所有阈值和权重只允许在 valid split 上选择，并在 test 前锁定。
3. 如果使用 LLM/agent 生成候选规则，必须记录 prompt version、model name、candidate file hash、生成时间和 verifier 输出。
4. 如果 fresh split 或 fresh dataset 结果与开发结果不一致，论文应优先报告 frozen/fresh 结果，并把开发结果降级为分析。
