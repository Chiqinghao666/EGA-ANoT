# 当前方法原理详解：CARGO-AnoT 的三类错误感知规则图与 Agentic 证据工作流

> 本文只解释**当前代码中已经实现的方法原理**，不讨论历史尝试、实验结果或后续计划。目标读者具备计算机基础，但不需要预先理解时态知识图谱、规则挖掘或异常检测代码。
>
> 代码根目录：`ANoT_act/ca-rgs`。统一评估入口：`scripts/evaluate_ca_rgs.py`。核心实现：`rule_graph_features.py`、`contrastive_conflict_*`、`conceptual_error_*`、`missing_*` 与 `cargo_agentic/`。

## 1. 一句话概括

当前方法不替换 ANoT 的三套原始检测函数，而是在其原始异常分数之外，增加一组可以逐条追溯的**规则图证据**：

- 对 **Time errors**，寻找“同一类事件序列在这个时间间隔下不合理”的证据；
- 对 **Conceptual errors**，寻找“这个实体类型、关系和对象类型的组合不合理”的证据；
- 对 **Missing errors**，寻找“这个候选事实被历史上下文强烈支持，因此它更可能是一个被遗漏的真实事实”的证据；
- 用 **CARGO** 把候选规则、实际命中的证据、程序验证结果和解释组织成可审计的 agentic workflow。

最终，三个任务都先保留 ANoT 的原始打分，再按运行配置采用显式权重融合或只在 valid 上训练的校准器组合对应证据。CARGO 不直接改写标签，也不替代最终检测器；它负责把“规则为什么被接受、某个样本为什么命中、解释是否真的有证据”变成结构化产物。

## 2. 问题与数据表示

### 2.1 时态知识图谱事实

系统处理的一个事实写成四元组：

```text
(s, r, o, t)
```

- `s`：subject，主语实体；
- `r`：relation，关系类型；
- `o`：object，宾语实体；
- `t`：离散时间桶。

例如，ICEWS14 中可以把一条事件抽象成：

```text
(John_Kerry, Demand, Benjamin_Netanyahu, 305)
```

它表示：在第 `305` 个时间桶，John Kerry 对 Benjamin Netanyahu 发出了 `Demand` 事件。代码内部通常使用整数 ID，而不是字符串名称；原理上二者完全等价。

### 2.2 原子规则：规则图里的“节点”

ANoT 的规则图不是简单地把关系名当节点，而是使用带类型和方向的原子规则：

```text
atomic rule = (subject_type, relation, object_type, direction)
```

其中 `direction` 可以是：

- `out`：按原三元组方向 `(s, r, o)` 解释；
- `in`：按反向 `(o, r, s)` 解释。

举例：如果 `John_Kerry` 的类型包含“政府人物”，`Benjamin_Netanyahu` 的类型也包含“政府人物”，那么上面的事实可投影为类似：

```text
(GovernmentPerson, Demand, GovernmentPerson, out)
```

这一步很关键。单独看 `Demand` 太粗糙；把主体类型、宾语类型和方向带上后，系统可以区分“国家对国家的 Demand”和“媒体对个人的 Demand”。

> 代码细节：Missing support 的原子规则投影会跳过 `subject_type == object_type` 的组合；其余 Time/Conceptual 投影保留图中确实存在的四元组规则。也就是说，规则不是任意拼接出来的，必须在 ANoT 时序模型节点集合中存在。

### 2.3 三类异常的标签语义不同

三类任务不要混为一种“坏事实”。它们的正类含义不同，因此证据方向也不同：

| 任务 | 被判定为正类的对象 | 高分意味着什么 | 核心证据方向 |
|---|---|---|---|
| Conceptual | 语义/类型不合理的事件 | 该事实越像概念错误，分越高 | incompatibility / novelty |
| Time | 时间被错置的事件 | 该事实越像时间错误，分越高 | temporal conflict |
| Missing | 被保留但未观测到的真实事实 | 该事实越像应当存在的事实，分越高 | support / completion |

因此，Time 和 Conceptual 中的“冲突越多越可疑”可以加分；Missing 则相反，历史支持越充分，越说明候选事实可能是真的、只是缺失了。

## 3. 总体架构

```mermaid
flowchart TD
    A[训练集时态事实] --> B[ANoT 原始规则图与时序模型]
    A --> C1[Time: 时间错位对比挖掘]
    A --> C2[Conceptual: 类型/关系扰动挖掘]
    A --> C3[Missing: 支持规则与硬负例对比挖掘]

    C1 --> D1[候选 temporal conflict rules]
    C2 --> D2[候选 conceptual incompatibility rules]
    C3 --> D3[候选 missing support rules]

    D1 --> E[验证集：命中统计、富集筛选、冻结规则]
    D2 --> E
    D3 --> E

    B --> F[原始 ANoT 分数]
    E --> G[RuleGraphEvidenceExtractor]
    F --> H[按错误类型融合]
    G --> H
    H --> I[冻结阈值后的测试分数]

    E --> J[CARGO CandidateAgent]
    J --> K[EvidenceAgent]
    K --> L[Verifier/ValidationAgent]
    L --> M[ExplanationAgent]
    M --> N[Evaluation/Reflection/Scoring artifacts]
```

这个图中有两条并行但相连的主线：

1. **检测主线**：ANoT 原始分数 + 规则图证据，输出每个样本的最终异常分数；
2. **Agentic 审计主线**：把已冻结的规则当成候选，检索它们在样本上的真实命中，验证其统计条件，生成只引用已验证证据的解释，并输出审计指标。

## 4. 共同底座：ANoT 原始分数与普通规则图证据

### 4.1 ANoT 原始分数保留在最终方法中

`scripts/evaluate_ca_rgs.py` 为每个任务先调用原检测器：

- Conceptual：`detector.score_edge(...)`；
- Time：`detector.score_edge_temporal(...)`；
- Missing：`detector.score_edge_missing(...)`。

原始返回值经过 sigmoid 变换为 `anot_score`。这意味着新增模块不是从零判断一个样本是否异常，而是在 ANoT 已有判断之上补充可解释证据。

对任意样本 (x)，可把最终融合思想写为：

\[
S_k(x)=\alpha S_{\text{ANoT},k}(x)+\sum_{j\in\mathcal F_k}\sigma(k,j)w_j f_j(x),
\]

其中：

- (k\in\{\text{conceptual},\text{time},\text{missing}\}\)；
- (S_{\text{ANoT},k}\) 是 ANoT 的原始分数；
- (f_j(x)\in[0,1]) 是某种规则图特征；
- (w_j\) 是在验证集确定的权重；
- (σ(k,j)) 是特征方向：对 Conceptual/Time 的冲突证据通常为正，对 Missing 的支持证据为正而“缺前因、时间不匹配、冲突”通常为负。

代码中的 `apply_fusion(...)` 正是在执行这件事。权重搜索和阈值选择只使用 valid；将冻结的权重和阈值应用到 test。

### 4.2 原始规则图已经提供哪些基础证据

`RuleGraphEvidenceExtractor` 会先把目标事实投影到适用的原子规则，并检查其前驱、后继和历史时间。它输出的基础特征包括：

- `support_feature`：预期前驱规则中，有多少在合理时间范围内被历史事实支持；
- `missing_precursor_feature = 1 - support_feature`：预期前驱缺失程度；
- `temporal_gap_feature`：实际间隔偏离该规则历史间隔分布的程度；
- `rule_successor_conflict_feature`：目标事件之前是否已经出现本应发生在其后的后继事件；
- `rule_coverage_feature`：当前事实可投影到多少有效规则。

例如，如果历史规律显示“先发生 `Consult`，再发生 `Make_statement`”，而当前候选是在很晚的时刻出现 `Make_statement`，系统会检查同一实体对是否有 `Consult`，并计算两者间隔是否偏离历史分布。这里不是硬编码“超过多少天一定错”，而是将当前间隔和该规则组合自己的历史间隔分布比较。

### 4.3 从候选到冻结规则的统一筛选原则

Time、Conceptual、Missing 三条扩展通道的结构不同，但共享同一原则：

1. **训练集挖掘候选**：不读取 valid/test 标签；
2. **验证集统计命中**：对每条候选规则计算正、负样本命中率；
3. **验证集筛选**：规则必须在目标正类上更富集，满足最小命中数、lift、AUC、Beta-Binomial 后验方向概率和可信下界；
4. **冻结后测试**：test 只读取已筛选的规则和已确定的参数。

在当前代码的常用配置中，三个模块都使用 `seed=42`、最小 lift `1.25`、最小 AUC `0.505`、后验方向概率至少 `0.90`、可信度 `0.95`。不同模块还有各自的样本构造和特征。

### 4.4 最终融合不是固定一种模型，而是受运行参数控制

规则挖掘与证据抽取是固定的；最终如何把 `anot_score` 和特征合成一个分数，则由 `evaluate_ca_rgs.py` 的参数控制。当前实现支持三类方式：

| 方式 | 核心形式 | 适用位置 |
|---|---|---|
| `grid` | 显式线性加权，α 和各特征权重从有限网格中选择 | Time 默认主线，也可用于三类任务 |
| `logistic` | 在 valid 上拟合标准化后的 Logistic Regression | Conceptual/Missing 的可选校准 |
| 专项校准 | Conceptual `fair_select` / `boosted_type`；Missing `temporal_oof` | 仅在明确开启相应参数时使用 |

`grid` 的默认候选为 `alpha ∈ {0.5, 1.0, 1.5}`，单特征权重为 `{0, 0.25, 0.5, 1.0}`。若组合数不超过 `250000`，代码使用穷举搜索；否则使用最多 `3` 轮 coordinate search。所有候选按照 valid 上的 `F_0.5`、Precision、PR-AUC 和更小的权重范数依次比较。

需要特别理解：专项校准并不改变某条规则如何命中，也不读取 test 标签；它改变的是如何把已经抽取好的 `anot_score + rule-graph features` 映射为最终分数。结果文件会记录实际使用的 `calibrator`、特征集合、权重/模型参数和阈值，不能只凭方法名称猜测某次运行用了哪一种融合器。

## 5. Time errors：时间错位的对比冲突规则

### 5.1 Time error 到底是什么

Time error 指事件本身可以成立，但发生时间与历史上下文不协调。例如：

```text
真实历史：Consult -> Make_statement，通常相隔较短时间
候选事件：在很久以后再次放置 Make_statement
```

此时“Make_statement”这个关系并不一定语义错误；问题是它被放到了不符合这条事件演化规律的时间点。

### 5.2 训练期如何得到时间错位样本

实现位于 `contrastive_conflict_mining.py` 的 `generate_anot_train_time_samples(...)`。它遵循 ANoT 风格的早期事实池构造：

1. 读取训练集的所有时间桶；
2. 取最早的 `early_timestamps=10` 个时间桶，形成早期事实池；
3. 对每个当前训练时刻 (t)，仅保留最后出现时间小于 (t-200) 的早期事实；
4. 从这些“很早以前才出现过”的事实中随机抽取，数量为当前时刻正常事实数量的 `anomaly_ratio=0.3`；
5. 将抽到的三元组放到当前时刻 (t)，形成时间错位候选；
6. 排除与 valid/test 中已知事实撞库的候选，避免把已知真实事实当成伪异常。

设早期事实是 ((s,r,o,t_0))，若它的最后出现时间满足 (t_0<t-200)，则构造：

\[
(s,r,o,t).
\]

三元组没有变，变的只有时间。因此这类训练对比样本明确表达的是“事件内容合理，但发生时刻可疑”。

Time 挖掘的默认参数如下：

| 参数 | 值 | 含义 |
|---|---:|---|
| `seed` | `42` | 可复现的随机抽样 |
| `anomaly_ratio` | `0.3` | 每个时间桶伪时间错误相对正常训练事实的比例 |
| `time_span` | `200` | 候选早期事实至少与当前时刻相隔的时间跨度 |
| `early_timestamps` | `10` | 早期事实池使用的最早时间桶数 |
| `max_rules` | `2000` | 训练候选规则保留上限 |
| `min_anomaly_hits / min_total_hits` | `10 / 20` | 训练期规则最低异常命中/总命中要求 |
| `min_weight` | `0.05` | 冻结规则的最低权重 |

### 5.3 Time 规则长什么样

时间规则 `ContrastiveConflictRule` 的格式为：

```text
(predecessor_rule, target_rule, gap_lower, gap_upper, weight)
```

其中：

- `predecessor_rule`：先发生的原子规则；
- `target_rule`：当前要判断的原子规则；
- `gap_lower, gap_upper`：允许/关注的间隔桶；
- `weight`：规则强度。

时间间隔被离散为：

```text
[0, 30), [30, 90), [90, 180), [180, 365), [365, +inf)
```

因此一条规则可以读作：

```text
若同一实体对先命中 predecessor_rule，
再命中 target_rule，且二者间隔落在 [180, 365)，
则这是一条时间冲突证据。
```

### 5.4 如何从训练对比样本挖掘规则

对每个正常样本和时间错位样本，`TrainPatternExtractor` 都做同一件事：

1. 将目标事实投影为 `out` 和 `in` 两个方向上的原子规则；
2. 在相同有向实体对上寻找当前事件之前的最近关系；
3. 将前驱关系和目标关系各自带上实体类型，得到前驱原子规则与目标原子规则；
4. 根据二者时间差放入一个 gap bucket；
5. 把 `(predecessor_rule, target_rule, gap_bucket)` 记为该样本命中的模式。

随后，对每个模式统计：

- 正常训练样本命中次数 (h_N)；
- 时间错位样本命中次数 (h_A)；
- 正常/异常命中率；
- anomaly lift；
- 单特征 AUC；
- 二元分区的 MDL gain；
- Beta-Binomial 后验中“异常命中率高于正常命中率”的概率。

MDL gain 的作用不是直接给样本打分，而是评价“单独用这条规则区分正常与时间错位样本，是否比把所有样本混在一起更节省描述长度”。只有真正带来压缩收益的模式才保留。

### 5.5 验证和测试时如何给 Time 样本加分

在 valid/test 中，`ContrastiveConflictEvidenceExtractor` 对候选事实：

1. 投影其目标原子规则；
2. 找到冻结规则中以该原子规则为目标的规则；
3. 在同一实体对的历史里找对应前驱规则的最近发生时间；
4. 检查实际间隔是否落在规则指定区间；
5. 对每个命中规则累加权重。

输出为：

```text
contrastive_conflict_weight_sum = 所有命中规则的权重和
contrastive_conflict_count      = 命中规则数
contrastive_conflict_feature    = 1 - exp(-weight_sum)
```

最后一个公式将无限增大的权重和压进 `[0, 1)`：第一条强规则提升显著，多条相似规则不会无限放大分数。该特征在 Time 任务中是正向异常证据。

## 6. Conceptual errors：类型-关系不相容规则

### 6.1 Conceptual error 是什么

Conceptual error 不是“时间不对”，而是“谁对谁做了什么”在概念上可疑。它通常表现为主体类型、宾语类型或关系角色的组合不符合训练图中学到的类型化规律。

例如，若训练图中 `Demand` 通常出现在“政治实体/政府人物 -> 政治实体/政府人物”的规则下，那么把主体换成一个与该关系角色不匹配的实体，或把关系换成该实体对从未出现过的关系，就会形成 conceptual corruption。

这不是手工写“某类实体绝不能做某事”。系统从训练图中已经存在的原子规则、实体邻接结构和关系共现中产生候选。

### 6.2 训练期如何构造概念扰动

实现位于 `conceptual_error_mining.py`。对训练事实 ((s,r,o,t))，系统产生最多三种候选：

```text
subject_type_corruption: (s', r, o, t)
object_type_corruption:  (s, r, o', t)
relation_corruption:     (s, r', o, t)
```

具体做法如下：

- 对主体替换，候选 `s'` 优先来自原宾语 `o` 的实体邻域 `e2e[o]`；
- 对宾语替换，候选 `o'` 优先来自原主体 `s` 的实体邻域 `e2e[s]`；
- 对关系替换，候选 `r'` 优先来自主体 `s` 曾参与的关系集合 `e2r[s]`；
- 每个轴最多先抽 3 个替代项，再随机打乱，单个原始事实最终最多留下 3 个扰动；
- 每个时间桶的伪异常数量约为正常训练事实数的 `conceptual_ratio=0.3`；
- 随机种子为 `42`。

这里的“邻域替换”比从全体实体随机乱换更难：替代实体本身在局部图中出现过，表面上不至于完全荒谬，但它与当前关系/类型组合仍可能不合理。

Conceptual 挖掘的默认参数为：`seed=42`、`conceptual_ratio=0.3`、`max_rules=2000`、`min_anomaly_hits=10`、`min_total_hits=20`、`min_lift=1.25`、`min_auc=0.505`。后验方向概率、可信下界和权重下限沿用 `ConceptualMiningConfig` 的统一约束。

### 6.3 为什么需要已知事实碰撞过滤

`known_fact_set(...)` 收集 train、valid、test 中出现过的事实，只用于一个目的：**如果扰动候选恰好是数据集中已经存在的真实事实，就不把它当作伪异常**。

过滤条件同时检查四元组 `(s,r,o,t)` 和三元组 `(s,r,o)`。这不是使用 valid/test 标签训练模型；它是一个 collision filter，防止“把真实事实标错”为伪错误。候选规则的统计、阈值和权重仍只来自 train/valid 的规定阶段。

### 6.4 Conceptual 规则的格式

`ConceptualErrorRule` 包含：

```text
bad_rule                 当前可疑的原子规则
normal_counterparts      该扰动前原始事实可投影到的正常原子规则集合
conflict_axis            subject_type_corruption / object_type_corruption / relation_corruption
feature_type             type_relation_incompatibility / coverage_deficit
counterpart_support      正常对应规则在训练对比中的支持次数
bad_rule_normal_support  可疑规则在正常训练事实中的支持次数
counterpart_margin       正常对应规则相对可疑规则的优势
weight                   冻结后的规则权重
```

一条规则表达的含义不是“这个关系绝对错误”，而是：

> 当当前事实投影到 `bad_rule`，同时与其原始正常对应规则相比表现出某个扰动轴上的不相容性或覆盖缺失时，它是 Conceptual error 的证据。

### 6.5 如何挖掘 Conceptual 规则

对正常训练事实，系统记录其命中的目标原子规则并累计 `normal_support`。对 conceptual perturbation，系统记录：

- 扰动事实命中的 `bad_rule`；
- 原始事实命中的 `normal_counterparts`；
- 扰动轴 `axis`。

然后对每个 `(bad_rule, axis)` 比较其在正常样本和扰动样本中的命中率。候选仍需要通过：最小异常命中数、总命中数、方向正确性、lift、AUC、MDL gain、后验方向概率和可信下界。

被接受后，验证集还会再进行一次独立命中统计和筛选。权重根据规则的初始训练强度和 valid lift 共同调整，并受 `min_weight`、`max_weight` 限制。

### 6.6 Conceptual 特征如何计算

`ConceptualErrorEvidenceExtractor` 在待评估事实上抽取两层特征。

**第一层：冻结 conceptual rule 的直接命中。**

如果当前事实投影到某条 `bad_rule`，就收集该规则的：权重、`counterpart_margin`、覆盖缺失、类型不相容性与类型稀有度。主要输出包括：

```text
conceptual_error_feature
conceptual_counterpart_margin_feature
conceptual_bad_rule_support_feature
conceptual_coverage_deficit_feature
conceptual_type_incompatibility_feature
conceptual_type_rarity_feature
```

这些特征共同回答：当前原子规则是否是训练中少见或偏离正常对应规则的组合。

**第二层：不依赖某条单一规则的局部新颖性。**

实现还计算：

```text
conceptual_pair_unseen_feature
conceptual_pair_relation_unseen_feature
conceptual_generation_novelty_feature
conceptual_subject_relation_unseen_feature
conceptual_object_relation_unseen_feature
conceptual_entity_relation_unseen_feature
conceptual_relation_role_support_feature
conceptual_low_neighbor_overlap_feature
```

它们的直观含义如下：

| 特征 | 直观问题 |
|---|---|
| `pair_unseen` | 这对实体是否几乎从未在训练历史中共同出现？ |
| `pair_relation_unseen` | 这对实体是否从未以当前关系出现？ |
| `generation_novelty` | 当前关系/实体组合相对生成历史是否新颖？ |
| `subject_relation_unseen` | 主体是否从未承担过当前关系？ |
| `object_relation_unseen` | 宾语是否从未承担过当前关系？ |
| `entity_relation_unseen` | 主体或宾语对当前关系是否缺少历史支持？ |
| `relation_role_support` | 当前实体类型是否得到该关系角色的训练支持？ |
| `low_neighbor_overlap` | 当前实体与训练中该关系相关实体的邻域是否缺少重叠？ |

除 `conceptual_relation_support_feature` 与 `conceptual_relation_role_support_feature` 外，大部分 `conceptual_*` 特征在融合时为正向异常证据；关系/角色支持越高则越不像 conceptual error，因此这两个特征以负方向进入分数。

### 6.7 Conceptual 的可选专项融合：为什么还会看到 fair-select 或 boosted-type

Conceptual 的规则和特征抽取始终按前文执行；在最后融合阶段，代码额外提供两种可选的专项校准器：

1. `boosted_type`：只使用 `anot_score` 和优先的类型/关系新颖性特征，训练一个 `GradientBoostingClassifier(max_depth=3, learning_rate=0.02, n_estimators=80, random_state=42)`。模型在 valid 上拟合并选择阈值，随后固定地对 test 打分。
2. `fair_select`：先按时间把 valid 的早半段作为选择训练段、后半段作为时间 holdout；在有限候选集合中选择表现最好且复杂度较低的融合方式，再用完整 valid 重新拟合被选模型。

`fair_select` 的候选不是无限搜索：

- 线性候选只枚举少量新颖性、实体-关系、邻域重叠和角色支持权重；
- Logistic Regression 的 `C` 只枚举 `0.01, 0.03, 0.1, 0.3, 1.0`；
- Gradient Boosting 只枚举深度 `1, 2, 3` 与学习率 `0.02, 0.05, 0.1`，树数固定 `80`、随机种子固定 `42`；
- 候选按时间 holdout 的 `F_0.5 -> Precision -> AUC -> 更低复杂度` 排序。

因此，`fair_select` 的含义不是在 test 上寻找“最好看的分数”，而是在 valid 内部加入一个时间顺序的模型选择隔离层。是否使用这类校准器由命令行参数决定；文中应以 result registry 记录的实际 `calibrator` 为准。

## 7. Missing errors：从“冲突”改为“支持/补全”

### 7.1 Missing 任务和前两类任务的根本区别

Missing task 中的正类不是“错误事实”，而是**原本应存在但被从观测图中移除的真实事实**。所以正确问题不是：

```text
它哪里矛盾？
```

而是：

```text
它是否被已有历史强烈支持，以至于像一条被漏掉的真实事实？
```

这就是为什么 Missing 通道的规则极性是 `support`，而不是 `conflict`。

### 7.2 基础 Missing Support Graph

基础实现位于 `missing_support_mining.py` 和 `missing_support_evidence.py`。它从训练图中挖掘如下形式的规则：

```text
(context_rule, target_rule, role, gap_lower, gap_upper, weight)
```

其中 `role` 用来描述上下文绑定方式，例如：

- `pair`：相同主体-宾语对的前序事实；
- `subject`：主体历史；
- `object`：宾语历史；
- 代码中还会结合实体-关系历史和局部时间上下文。

直观读法是：

> 若某个实体对/主体/宾语曾在合适时间间隔内出现 `context_rule`，则 `target_rule` 的可信度提高。

例如，对候选 `(s, r, o, t)`，若同一对 `(s,o)` 之前曾出现与目标原子规则稳定共现的上下文关系，并且间隔落在该规则指定的桶中，这就是“该目标事实可能真的缺失”的支持。

### 7.3 关键防泄漏：leave-one-out

Missing 中最危险的错误是让待判断事实自己成为证明自己的证据。例如要判断：

```text
(s, r, o, t)
```

是否应存在，如果索引里仍包含这条事实，那么系统当然能“找到它”，得到虚假的高支持。

因此 `MissingSupportEvidenceExtractor._leave_one_out_context_times(...)` 在每次抽取证据时都会：

1. 构建上下文时间集合；
2. 移除与候选 `(s,r,o,t)` 相同的目标事实；
3. 再调用 `guard_no_self_support(...)`；
4. 只用剩余历史检查间隔和规则命中。

这意味着 Missing support 是“其他事实支持我”，而不是“我自己证明我自己”。该约束同时用于 train、valid、test 的证据抽取。

### 7.4 Missing Contrastive Support：正样本与困难负样本的对比

基础 support graph 描述什么样的历史能支持目标。`missing_contrastive_support_mining.py` 在此基础上增加了对比机制：让规则不仅常出现在真实训练事实中，还要比“看上去很像但不应被支持”的困难候选更常出现。

训练中，原始训练事实作为 `positive`，每个时间桶约构造其数量 `missing_ratio=0.3` 的困难负样本。每个原始事实可产生四类候选：

```text
same_relation_hard_negative
same_atomic_rule_hard_negative
support_broken_hard_negative
temporal_local_hard_negative
```

它们分别对应：

| 类型 | 构造方式 | 想排除的错误支持 |
|---|---|---|
| `same_relation_hard_negative` | 保持关系，替换宾语 | 不能因为“关系相同”就认为候选真实 |
| `same_atomic_rule_hard_negative` | 保持关系和宾语，替换主体 | 不能因为“规则类型相同”就认为候选真实 |
| `support_broken_hard_negative` | 将同一三元组移到超过最大上下文间隔的更早时刻 | 不能忽略时间支持已经断裂 |
| `temporal_local_hard_negative` | 将同一三元组平移到相邻时间桶 `t+1` | 不能把相邻时刻都无差别地当作真实 |

所有困难负样本都经过已知事实过滤：若候选已经出现在 train/valid/test 的已知事实集合中，就不将其视为负样本。

Missing contrastive support 的默认参数为：`seed=42`、`missing_ratio=0.3`、上下文最大跨度 `365`（运行脚本中可用 `--time-span` 覆盖）、每个 role 最多保留 `25` 条最近上下文、间隔桶为 `[0,30), [30,90), [90,150), [150,365), [365,+inf)`、`min_support=10`、`min_context_count=20`、`min_lift=1.10`、`max_rules=3000`、`min_weight=0.05`、`max_weight=1.0`。

### 7.5 Missing contrastive rule 如何被接受

对每个样本，系统组合：

```text
(role, context_rule, target_rule, gap_lower, gap_upper)
```

然后统计这条支持模式在真实训练事实和困难负样本中的出现率。只有“正样本命中率高于困难负样本命中率”的模式才可能被接受；筛选还需要满足：

- 最小正样本支持数；
- 最小上下文总数；
- lift；
- AUC；
- Beta-Binomial 后验方向概率；
- 正的可信率差下界。

规则权重使用：

\[
\text{score}=\log_2(\max(\text{lift},1))\sqrt{\max(\text{positive hits},1)}.
\]

这会同时偏好“正负差异更明显”的规则和“有足够正样本支持”的规则，而不是只选偶然命中一两次的模式。

### 7.6 Missing 最终特征与分数方向

当前 Missing 分支既使用基础 support 特征，也使用 contrastive support 特征：

```text
missing_support_feature
missing_context_coverage
missing_entity_history_feature
missing_relation_prior_feature
missing_temporal_support_feature
missing_broad_support_feature
missing_pair_history_feature
missing_entity_relation_support_feature
missing_recent_context_feature
missing_contrastive_support_feature
missing_contrastive_context_coverage
missing_contrastive_hard_negative_margin
```

其中：

- `missing_support_feature`：命中基础支持规则的平均强度；
- `missing_broad_support_feature`：由 pair history、entity-relation history、200 时间窗口内的 recent history 加权构成，权重为 `0.35 / 0.40 / 0.25`；
- `missing_contrastive_support_feature`：命中对比支持规则的平均权重；
- `missing_contrastive_hard_negative_margin`：命中规则在正样本相对困难负样本上的可信优势。

这些是**正向**特征：支持越多，候选越可能是被遗漏的真实事实。相反，`missing_precursor_feature`、`temporal_gap_feature` 和 conflict 类特征在 Missing 中以负方向进入最终分数。

### 7.7 Missing 的验证集校准

`evaluate_ca_rgs.py` 支持两类 Missing 融合方式：

- 网格权重融合；
- `temporal_oof`：按时间顺序把 valid 划分为 `missing_oof_folds=4` 个折，在前面的折训练/选择，在后面的折预测，形成 out-of-fold 分数，再确定模型和阈值。

后者的目的不是学习 test 标签，而是避免“在同一份 valid 上既训练又挑阈值”导致过于乐观。最终阈值按 OOF 的正类比例映射到冻结模型分数，并对大量相同分数采用更严格的 tie break，避免一下子把过多样本判成 Missing。

在 `temporal_oof` 中，系统不是只试一个模型。它枚举几个有明确含义的特征子集，如 `anot_only`、`rule_support`、`history_support`、`rule_history`、`contrastive_support` 和 `all_support`；每个子集尝试 Logistic Regression，此外对非空子集尝试深度 `1/2`、学习率 `0.02/0.05`、树数 `80` 的 Gradient Boosting。每个候选在时间顺序 OOF 上按：

```text
OOF F_0.5 -> OOF Precision -> 最差折 F_0.5 -> PR-AUC -> 更低复杂度
```

进行选择。选定后才在完整 valid 上重拟合，并将 OOF 预测出的正类比例映射为最终阈值。这是一个“只依赖验证期历史顺序”的选择过程，不在 test 上做模型或阈值选择。

## 8. 三类 error-aware 通道如何统一成一个方法

### 8.1 统一点：都是“类型化规则 + 上下文证据 + 验证筛选”

虽然三类异常使用不同直觉，但它们在工程和方法层面可统一为 Error-Aware Rule Graph：

| 组成 | Time | Conceptual | Missing |
|---|---|---|---|
| 目标 | 时间错位 | 类型/关系不相容 | 真实事实补全 |
| 训练对比 | 正常事实 vs 时间错位事实 | 正常事实 vs 类型/关系扰动 | 真实事实 vs 困难负候选 |
| 规则 | 前驱-目标-间隔 | bad rule vs normal counterparts | context-target-role-间隔 |
| 证据极性 | conflict | incompatibility | support |
| 样本级输出 | 冲突强度 | 概念可疑度 | 存在支持度 |

统一形式可写成：

\[
\mathcal R_k = \text{Select}_{\text{valid}}\big(\text{Mine}_{\text{train}}(D_{\text{normal}},D_{\text{contrast},k})\big),
\]

\[
F_k(x)=\text{Aggregate}\big(\text{Match}(x,\mathcal R_k)\big),
\]

\[
S_k(x)=\text{Fuse}\big(S_{\text{ANoT},k}(x),F_k(x),F_{\text{base}}(x)\big).
\]

区别只在 (D_{\text{contrast},k}) 如何构造、规则是否表示 conflict 还是 support，以及特征符号。

### 8.2 统一评估如何避免“把三类特征串错”

`evidence_config(params, args, kind)` 对不同任务显式开关通道：

- Time：启用 `contrastive_conflict` 和时间冲突证据；
- Conceptual：启用 `conceptual_error`；
- Missing：启用 `missing_support` 与 `missing_contrastive_support`。

`active_ca_features(args, kind)` 也按 kind 返回不同的特征集合。这样不会把 Missing support 当成 Time conflict，也不会把 Conceptual 的 novelty 特征混进 Time 分数。

## 9. CARGO：Agentic Evidence Workflow

### 9.1 CARGO 不是什么

CARGO 不在当前实现中直接做以下事情：

- 不直接读取 test 标签决定规则是否保留；
- 不直接用大语言模型判断“这个事实异常吗”；
- 不覆盖 ANoT 或 CA-RGS 的最终分数；
- 不在 test 阶段更新规则图。

因此更准确地说，CARGO 是一个**证据驱动、程序验证、可审计的 agentic workflow**，而不是另一个不可解释分类器。

### 9.2 Agent 角色与数据流

```mermaid
flowchart LR
    A[冻结的规则文件] --> B[CandidateAgent]
    B --> C[CargoCandidate JSONL]
    C --> D[EvidenceAgent]
    D --> E[CargoEvidence JSONL]
    E --> F[ValidationAgent]
    F --> G[CargoValidation JSONL]
    E --> H[ExplanationAgent]
    F --> H
    H --> I[解释 JSONL]
    I --> J[解释验证报告]
    G --> K[EvaluationAgent]
    K --> L[ScoringAgent]
    L --> M[workflow 指标与 update routing]
    M --> N[ReflectionAgent]
```

各 agent 的职责如下。

#### CandidateAgent：提出的是“规则候选”，不是“异常标签”

`CandidateAgent` 将不同来源的规则转换成统一的 `CargoCandidate` schema。候选可来自：

- symbolic relation-pair / atomic-rule 假设；
- Time 的 contrastive atomic-gap rules；
- Conceptual 的 conceptual atomic rules；
- Missing 的 support rules；
- 可选的外部/冻结 LLM JSONL 候选。

一个 `CargoCandidate` 至少带有：`candidate_id`、数据集哈希、来源、scope、极性、前驱规则、目标规则、时间方向、绑定方式、间隔范围、先验置信度和提出理由。`candidate_id` 是确定性哈希，保证同一候选可在后续所有 JSONL 中追踪。

#### EvidenceAgent：只检索真正存在的图证据

`EvidenceAgent` 读取候选和评估事实，用与 CA-RGS 相同的规则 matcher 检索命中证据。它按照候选 scope 路由：

- `relation_pair` -> relation conflict matcher；
- `atomic_rule` -> atomic conflict matcher；
- `atomic_gap` -> contrastive temporal matcher；
- `conceptual_atomic` -> conceptual matcher；
- `missing_support` -> Missing support matcher。

当前性能实现采用 **row-first** 模式：对每个事实调用一次 `match_all(edge, candidate_ids)`，一次性匹配该事实相关的候选，而不是“每条候选都扫描全量事实”。这不会改变证据定义，只避免 `candidate × fact × rule` 的重复扫描。

每条 `CargoEvidence` 都绑定：候选 ID、sample ID、split、错误类型、事实、是否命中、具体规则 ID、证据数值和 provenance。它是后续验证和解释的唯一证据来源。

#### ValidationAgent / Verifier：验证统计条件，而不是相信文字理由

`ValidationAgent` 以 valid evidence summary 为输入，按候选的实际 `anomaly_kind` 聚合正/负命中率，计算：

- 正负命中数；
- 正负命中率；
- lift；
- 单规则 AUC；
- Beta-Binomial 后验方向概率；
- 可信率差区间；
- 通过/拒绝原因。

它根据阈值输出：

```text
accepted / rejected / quarantined
```

因此，“某个候选看起来合理”不能自动进入检测规则；必须有图中真实命中和 valid 的统计支持。

#### ExplanationAgent：解释只能引用已验证证据

`ExplanationAgent` 读取 evidence、validation 和不含真标签的 prediction artifact。解释至少要能指出：

- 当前样本的最终预测及分数；
- 命中了哪些已接受且已验证的规则；
- 每条证据的规则 ID、时间间隔或支持值；
- 该证据属于冲突还是支持。

它不能凭空补一个未在 `CargoEvidence` 中出现的关系、实体或规则。解释验证阶段会检查解释引用的 evidence ID 是否真实存在，形成 explanation faithfulness / hallucination 相关报告。

#### EvaluationAgent、ScoringAgent 与 ReflectionAgent：输出可量化 workflow 结果

这些 agent 不改异常分数，而是汇总工作流本身的可审计指标，例如：

- candidate 数量与 accepted 数量；
- evidence retrieval coverage；
- verifier pass/rejection rate；
- trace completeness；
- explanation faithfulness；
- hallucination rate；
- update/reject/quarantine 的分布。

这里需要精确区分当前代码已经实现的内容：

- `ScoringAgent` 将 **已通过** validation 的候选转换回 CA-RGS 能加载的各类规则 JSON；
- `EvaluationAgent` 根据 validation 结果统计 `update / reject / quarantine` 的**分布**：通过者计为 `update`，因可信率差下界不为正而拒绝者计为 `quarantine`，其余拒绝者计为 `reject`；
- `ReflectionAgent` 输出失败候选、异常的已接受规则、拒绝原因汇总、下一轮候选策略和 memory update 摘要。

当前没有一个会自动写回或修改规则图的独立 `UpdateRouter` 类。上述路由是审计和下一轮决策建议；test 阶段的冻结规则不会被它自动改写。

### 9.3 为什么 CARGO 仍然和检测主线有关

CARGO 不改变规则定义，但它把原本散落在 JSON/CSV、终端输出和代码中的过程统一成可追溯链：

```text
候选规则
  -> 在哪些样本上命中
  -> 为什么被 valid 接受或拒绝
  -> 某个预测使用了哪些真实证据
  -> 解释是否忠实引用这些证据
  -> 该候选应 update、reject 还是 quarantine
```

因此 CARGO 的贡献是提高规则图方法的可审计性、可验证性和可复现性，而不是把一个“语言模型意见”直接塞进最终异常分数。当前所谓的多个 Agent 是一组职责明确、通过 JSONL artifact 串联的 Python agent modules；不是自由对话、自动规划并无限制调用工具的自治 LLM 多智能体系统。

## 10. 训练、验证、测试边界与防泄漏设计

### 10.1 三个阶段各自允许做什么

| 阶段 | 允许做的事 | 不允许做的事 |
|---|---|---|
| train mining | 构造训练对比样本、挖规则、统计训练模式 | 读取 valid/test 标签、阈值、命中统计或已筛规则 |
| valid selection | 收集候选规则命中、筛规则、选择权重/阈值/校准器 | 读取 test 标签或 test 结果来挑规则 |
| test evaluation | 加载冻结规则、冻结参数、输出分数与指标 | 更新规则图、用 test 再选规则或重新调阈值 |

`protocol_guard.py` 的 `guard_train_mining`、`guard_valid_selection` 和 `guard_test_evaluation` 在脚本入口检查这些边界。对 Conceptual 模块而言，读取 valid/test 的事实集合仅允许用于碰撞过滤，不能读取其标签。

### 10.2 Missing 的自支持保护

如前所述，`guard_no_self_support` 保证待测 Missing 事实不在自身证据索引中。这是 Missing 通道比一般 rule matching 多出的必要协议约束。

### 10.3 可复现结果登记

每次统一评估都会生成 result registry，记录：

- 完整命令；
- 参数及稳定哈希；
- 加载的每个规则文件及 SHA-256；
- 指标；
- 协议 flags；
- git commit、分支和 dirty status；
- 全部 Python 源文件快照哈希；
- 输出 artifact 路径。

这样一条表格中的分数可以反向追溯到“当时跑的哪条命令、加载了哪份规则、代码是否发生改动”。

## 11. 最终对一个样本的完整处理过程

以候选事实 (x=(s,r,o,t)) 为例，当前系统的完整逻辑可以顺序理解为：

1. **ANoT 先打原始分**：根据任务调用 `score_edge`、`score_edge_temporal` 或 `score_edge_missing`。
2. **投影为原子规则**：根据主体/宾语的类型、关系和方向，找出该事实可对应的原子规则。
3. **抽取基础时序证据**：检查前驱、后继、支持比例和时间间隔偏差。
4. **按任务抽取专属证据**：
   - Time：当前前驱-目标组合是否落入冻结的异常时间间隔桶；
   - Conceptual：当前是否命中可疑类型-关系组合，局部实体/关系组合是否新颖或缺乏角色支持；
   - Missing：在移除目标自身后，剩余历史是否提供足够 pair/entity/relation/temporal support。
5. **融合为最终分数**：使用 valid 确定的权重、校准器和阈值，不在 test 中重新选择。
6. **可选 CARGO 审计**：将样本命中的规则证据写成 JSONL，验证证据、生成带引用解释，并输出 workflow 指标。

## 12. 阅读代码时的推荐顺序

如果要从代码理解实现，不建议直接从 `evaluate_ca_rgs.py` 的一千多行开始。建议按如下顺序：

1. `rule_graph_features.py`：理解“一个事实怎样变成基础规则图特征”；
2. `contrastive_conflict_rules.py`、`contrastive_conflict_evidence.py`：理解 Time 规则格式和命中方式；
3. `conceptual_error_rules.py`、`conceptual_error_mining.py`、`conceptual_error_evidence.py`：理解 Conceptual 的扰动和特征；
4. `missing_support_rules.py`、`missing_support_evidence.py`、`missing_contrastive_support_*`：理解 Missing 的支持极性、leave-one-out 和硬负例；
5. `scripts/evaluate_ca_rgs.py`：理解三类特征怎样按任务路由、融合和固定到 test；
6. `cargo_agentic/schemas.py`、`candidate_agent.py`、`evidence_agent.py`、`validation_agent.py`、`explanation_agent.py`：理解 agentic artifact 链。

## 13. 最后用最通俗的话再总结一次

可以把整个方法想成一个“会查历史档案的异常审计员”。

- 对 **Time**，它问：这件事之前发生了什么？这个间隔在类似事件中是否反常？
- 对 **Conceptual**，它问：这种人/机构类型，真的会以这种关系作用于这种对象类型吗？这组搭配在训练历史中是否异常陌生？
- 对 **Missing**，它问：把这条候选暂时从记录里拿掉后，周围历史是否仍然强烈暗示它本来应该出现？
- 对 **CARGO**，它问：这条规则是谁提出的？在哪些事实中真的命中了？统计上是否通过验证？解释里引用的证据是否真实存在？若不可靠，是拒绝还是隔离？

因此，当前方法的核心不是“给三类错误各写一套完全独立的模型”，而是：在同一 ANoT 规则图骨架上，为不同错误类型设计不同的对比样本、规则语义和证据方向，并用统一的验证冻结协议与 agentic 审计流程把它们连接起来。
