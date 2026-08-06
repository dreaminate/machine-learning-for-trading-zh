# 第 7 章：定义学习任务

本章说明，特征研究早在建模前就已经开始。经过验证的原始市场数据仍需通过仅在训练集拟合、规范的异常值处理、明确的表示选择和可见的缺失数据规则，转化为稳定且符合协议的输入。目标不是表面上的数据整洁，而是可比性、可审计性，以及防止泄漏，否则后续信号评估将失去意义。

<p align="center">
  <img src="../assets/chapter_figures/figure_7_2_triple_barrier_method.jpeg" width="760" alt="三重障碍标签方法">
</p>

<p align="center"><em>三重障碍方法用最先触发的障碍给事件打标签：止盈、止损或最大持有期。</em></p>

## 学习目标

* 构建 split-aware preprocessing pipelines，为标签和特征计算生成稳定、可审计的输入。
* 定义与执行一致的标签，包括固定 horizon 和事件式构造，并诊断 overlap、resolution behavior 和隐含交易强度。
* 按 fold 评估 feature-label bundles，针对连续和离散目标使用合适诊断，包括稳定性、形态和可行性。
* 使用 turnover、break-even cost、流动性或容量检查，筛选具备实现可行性的候选信号。
* 通过定义 searched sets、区分探索与确认，并对 fold-level summaries 应用合适的多重检验调整，处理 search bias。
* 使用机制合理性检查，区分潜在稳定信号通道与混杂代理、时序伪影和聚合效应。

## 章节结构

### 7.1 数据预处理与编码

本节说明，特征研究早在建模前就已经开始。经过验证的原始市场数据仍需通过仅在训练集拟合、规范的异常值处理、明确的表示选择和可见的缺失数据规则，转化为稳定且符合协议的输入。目标不是表面上的数据整洁，而是可比性、可审计性，以及防止泄漏，否则后续信号评估将失去意义。

- [`01_data_quality_diagnostics`](01_data_quality_diagnostics.ipynb)（约 9 GB RAM）：对所有 ML4T 数据集提供标准化诊断巡检。不做清洗，只做评估。
- [`02_preprocessing_pipeline`](02_preprocessing_pipeline.ipynb)（约 12 GB RAM）：对需要清洗的数据集做实操处理，并演示 split-aware preprocessing 机制。核心教学产物是 `SplitAwarePreprocessor` 类，用于防止 lookahead bias。
- [`10_ml4t_library_ecosystem`](10_ml4t_library_ecosystem.ipynb)：介绍第 7-12 章使用的 ml4t 库生态：data loaders (`ml4t-data`)、feature computation (`ml4t-engineer`) 和 evaluation tools (`ml4t-diagnostic`)。使用 `etfs` 数据。

### 7.2 标签工程

本节从交易现实出发定义预测目标。内容从与执行一致的 fixed-horizon label，扩展到 thresholded、adaptive 和 event-style label，并说明 overlap、resolution time 和隐含交易强度如何决定标签在实务中的含义。一个 bar 的时间错位、不恰当的阈值选择或被忽略的重叠，都可能制造一旦进入实盘就会消失的信号。

- [`03_label_methods`](03_label_methods.ipynb)：用真实 ETF 数据演示 ML 交易策略的主要标签方法，是后续所有建模章节选择和配置标签的规范参考。
- [`04_maximum_favorable_adverse_excursion`](04_maximum_favorable_adverse_excursion.ipynb)：通过分析真实价格 excursions 为三重障碍的 barrier width 提供实证依据，避免任意设定阈值。
- `case_studies/etfs/02_labels`
- `case_studies/crypto_perps_funding/02_labels`
- `case_studies/nasdaq100_microstructure/02_labels`
- `case_studies/sp500_equity_option_analytics/02_labels`
- `case_studies/cme_futures/02_labels`
- `case_studies/sp500_options/02_labels`
- `case_studies/us_equities_panel/02_labels`
- `case_studies/us_firm_characteristics/02_labels`
- `case_studies/fx_pairs/02_labels`

### 7.3 单变量 Feature-Label 评估

本节建立全书第一层严格的候选信号筛选。检查顺序是：特征在决策时点是否正确、是否与标签相关、其形态能否支持合理的头寸映射，以及在计入 turnover、成本和流动性后是否具有经济可行性。因子研究由此成为可审计的筛选流程，而不是寻找单个亮眼统计量。

- [`05_signal_evaluation`](05_signal_evaluation.ipynb)：使用 Information Coefficient（IC）、分位数组合收益和 spread metrics 评估单因子，判断其横截面预测力及有效 horizon。使用 `etfs` 数据。
- [`06_ic_inference`](06_ic_inference.ipynb)：处理 IC 的统计推断：我们有多大把握认为信号 IC 不是噪声？内容包括对自相关 IC 序列的 HAC adjustment，以及用于稳健置信区间的 block bootstrap。

### 7.4 Search Accounting 与多重检验

本节处理量化研究的一项核心失效模式：在大规模搜索后相信表现最好的候选。通过定义 searched set、区分探索与确认，并引入 FWER 和 FDR 类校正，本节说明显著性取决于尝试过多少变体，以及这些变体如何被选择。反过拟合由此从口号落实为具体的研究记账纪律。

- [`07_multiple_testing`](07_multiple_testing.ipynb)：处理 factor zoo 问题：当测试很多信号时，即便推断方法正确，“最好”的结果也会因选择偏差被抬高。内容包括 FDR control 和 complexity-aware corrections。

### 7.5 从相关到因果

本节把因果思维作为统计筛选后的一层证伪机制。通过小型 DAG 和机制合理性检查，判断信号反映的是稳定通道，还是混杂代理、时序伪影或聚合错误。它并不“证明因果关系”，而是帮助研究者尽早排除薄弱叙事，并把定义更清楚的假设带入后续多变量研究。

- [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：实现轻量级特征评估证伪测试。这些测试补充 §7.3 的 correlation-based IC 分析，用于检查 feature-outcome association 是否与提出的机制一致。

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 07_defining_the_learning_task/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "07_defining_the_learning_task"
```

### 内存与运行时间提示

> Memory：`01_data_quality_diagnostics` 峰值约 9 GB RSS；建议系统内存 ≥16 GB。
> Memory：`02_preprocessing_pipeline` 峰值约 12 GB RSS；建议系统内存 ≥24 GB。
> Runtime：`08_causal_sanity_checks` 约 6 分钟（对多个特征和 horizon 执行 200-permutation null）。
