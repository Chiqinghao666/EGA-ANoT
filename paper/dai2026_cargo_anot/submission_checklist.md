# DAI 2026 投稿前检查清单

## 论文内容

- [ ] 题目保持为 `An Agentic Conflict-Aware Rule Graph Framework for Interpretable Online Anomaly Detection in Temporal Knowledge Graphs`。
- [ ] 摘要中的所有数字都能从冻结结果文件追溯。
- [ ] Introduction 不夸大成“解决所有 TKG 异常检测问题”。
- [ ] Method 同时覆盖 normal rule graph、conflict-aware evidence、temporal displacement mining、agentic workflow 和 safe update routing。
- [ ] Experiments 中所有 Pending 都已替换为真实结果或整行删除。
- [ ] Limitations 保留 test-set feedback、扰动构造偏差、Missing errors 证据不足等风险说明。

## 结果与实验

- [ ] 主表中的每个数字都有 JSON/CSV/log 来源。
- [ ] Time errors 的最好结果使用冻结参数重新跑出。
- [ ] Conceptual errors 和 Missing errors 有最终可解释结果。
- [ ] 至少完成一个新数据集或新划分验证。
- [ ] 完成 ablation 表。
- [ ] 完成 agentic evidence workflow 的案例或指标。

## 图表

- [ ] Figure 1 替换为正式框架图。
- [ ] Figure 2 替换为 temporal displacement mining 图。
- [ ] Figure 3 替换为 agentic evidence workflow 图。
- [ ] 所有图 caption 可以独立读懂。
- [ ] 表格使用统一小数位和指标方向。

## 引用与格式

- [ ] 所有 citation 都从 arXiv、DOI、CrossRef、Semantic Scholar 或官方页面核验。
- [ ] `references.bib` 中没有手写猜测的 BibTeX。
- [ ] ACM 模板可从 clean checkout 编译。
- [ ] 不修改 `acmart.cls`。
- [ ] PDF 中没有 TODO、Pending、placeholder、草稿备注。

## 人工化写作检查

- [ ] 删除机械连接词堆叠，如 moreover、furthermore、additionally。
- [ ] 删除过度宣传词，如 crucial、significant、underscores、pivotal。
- [ ] 保持技术表述具体，不写空泛的 broader impact 套话。
- [ ] 每节段落节奏自然，避免句式完全一致。
