### DAI-Ready Error-Aware CA-RGS Runbook

#### 目标

在保留当前单视角 Time temporal displacement 结果的基础上，新增 Conceptual 和 Missing 的可选 error-aware evidence channel，并让 CARGO 产出可量化 agentic workflow 指标。

#### 不变边界

- 不改 `AnomalyDetector` 主体。
- 不恢复 multi-view Time。
- train mining 不读取 valid/test 标签。
- valid selection 不读取 test。
- test evaluation 只加载 frozen selected rules/weights。
- Missing evidence extraction 使用 leave-one-out，不能让 target fact 自我支持。

#### 推荐执行顺序

1. 先跑 Time 单视角旧链路，确认当前锚点仍在。
2. 跑 Conceptual build/collect/select。
3. 跑 Missing contrastive support build/collect/select。
4. 跑 unified evaluation。
5. 查看 `ca_rgs_outputs/*_result_registry_*.json`，确认每个数字都有规则 hash 和 protocol flags。
6. 如果 Conceptual/Missing selected rules 为 0，或者 test 指标不升，论文只把它们作为 optional/negative ablation，不并入主方法。

#### CARGO 表

CARGO 不直接判异常标签。它的 DAI-facing 指标来自 `cargo_agentic/evaluation_agent.py`：

- evidence retrieval coverage
- verifier pass rate
- verifier rejection rate
- explanation faithfulness
- trace completeness
- hallucination rate
- update / reject / quarantine distribution

这些指标用于说明 agentic evidence workflow 是否可靠，不用于替代 anomaly detector 的 Precision、F_beta、AUC。
