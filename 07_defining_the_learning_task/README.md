<a id="chapter-7-defining-the-learning-task"></a>

# 第 7 章：定义学习任务

本章说明，特征研究早在建模前就已经开始。经过验证的原始市场数据仍需通过仅在训练集拟合、规范的异常值处理、明确的表示选择和可见的缺失数据规则，转化为稳定且符合协议的输入。目标不是表面上的数据整洁，而是可比性、可审计性，以及防止泄漏，否则后续信号评估将失去意义。

<a id="learning-objectives"></a>

## 学习目标

* 构建适配数据划分的预处理流水线，为标签和特征计算生成稳定、可审计的输入。
* 定义与执行一致的标签，包括固定预测期和事件式构造，并诊断标签重叠、标签确定时间和隐含交易强度。
* 逐折评估特征-标签组合，针对连续和离散目标使用合适的诊断指标，包括稳定性、分布形态和可行性。
* 使用换手率、盈亏平衡成本、流动性或容量检查，筛选具备实现可行性的候选信号。
* 通过定义搜索集合、区分探索与确认，并对折级汇总结果应用合适的多重检验调整，处理搜索偏差。
* 使用机制合理性检查，区分潜在稳定信号通道与混杂代理、时序伪影和聚合效应。

<a id="sections"></a>

## 章节结构

<a id="71-data-preprocessing-and-encodings"></a>

### 7.1 数据预处理与编码

本节说明，特征研究早在建模前就已经开始。经过验证的原始市场数据仍需通过仅在训练集拟合、规范的异常值处理、明确的表示选择和可见的缺失数据规则，转化为稳定且符合协议的输入。目标不是表面上的数据整洁，而是可比性、可审计性，以及防止泄漏，否则后续信号评估将失去意义。

- [`01_data_quality_diagnostics`](01_data_quality_diagnostics.ipynb)（约 9 GB RAM）：对所有 ML4T 数据集提供标准化诊断巡检。不做清洗，只做评估。
- [`02_preprocessing_pipeline`](02_preprocessing_pipeline.ipynb)（约 12 GB RAM）：对需要清洗的数据集做实操处理，并演示适配数据划分的预处理机制。核心教学产物是 SplitAwarePreprocessor 类，用于防止前视偏差。
- [`10_ml4t_library_ecosystem`](10_ml4t_library_ecosystem.ipynb)：介绍第 7-12 章使用的 ml4t 库生态：数据加载器（ml4t-data）、特征计算（ml4t-engineer）和评估工具（ml4t-diagnostic）。使用 etfs 数据。

<a id="72-label-engineering"></a>

### 7.2 标签工程

本节从交易现实出发定义预测目标。内容从与执行一致的固定预测期标签，扩展到阈值型、自适应和事件式标签，并说明标签重叠、标签确定时间和隐含交易强度如何决定标签在实务中的含义。一个 bar 的时间错位、不恰当的阈值选择或被忽略的重叠，都可能制造一旦进入实盘就会消失的信号。

- [`03_label_methods`](03_label_methods.ipynb)：用真实 ETF 数据演示 ML 交易策略的主要标签方法，是后续所有建模章节选择和配置标签的规范参考。
- [`04_maximum_favorable_adverse_excursion`](04_maximum_favorable_adverse_excursion.ipynb)：通过分析真实价格走幅，为三重障碍法的障碍宽度提供实证依据，避免任意设定阈值。
- `case_studies/etfs/02_labels`
- `case_studies/crypto_perps_funding/02_labels`
- `case_studies/nasdaq100_microstructure/02_labels`
- `case_studies/sp500_equity_option_analytics/02_labels`
- `case_studies/cme_futures/02_labels`
- `case_studies/sp500_options/02_labels`
- `case_studies/us_equities_panel/02_labels`
- `case_studies/us_firm_characteristics/02_labels`
- `case_studies/fx_pairs/02_labels`

<a id="73-univariate-feature-label-evaluation"></a>

### 7.3 单变量特征与标签评估

本节建立全书第一层严格的候选信号筛选。检查顺序是：特征在决策时点是否正确、是否与标签相关、其形态能否支持合理的头寸映射，以及在计入换手率、成本和流动性后是否具有经济可行性。因子研究由此成为可审计的筛选流程，而不是寻找单个亮眼统计量。

- [`05_signal_evaluation`](05_signal_evaluation.ipynb)：使用信息系数（IC）、分位数组合收益和价差指标评估单因子，判断其横截面预测力及有效预测期。使用 etfs 数据。
- [`06_ic_inference`](06_ic_inference.ipynb)：处理 IC 的统计推断：我们有多大把握认为信号 IC 不是噪声？内容包括对自相关 IC 序列的 HAC 校正，以及用于稳健置信区间的区块自助法。

<a id="74-search-accounting-and-multiple-testing"></a>

### 7.4 搜索过程核算与多重检验

本节处理量化研究的一项核心失效模式：在大规模搜索后相信表现最好的候选。通过定义搜索集合、区分探索与确认，并引入 FWER 和 FDR 类校正，本节说明显著性取决于尝试过多少变体，以及这些变体如何被选择。反过拟合由此从口号落实为具体的研究记账纪律。

- [`07_multiple_testing`](07_multiple_testing.ipynb)：处理“因子动物园”问题：当测试很多信号时，即便推断方法正确，“最好”的结果也会因选择偏差被抬高。内容包括 FDR 控制和考虑复杂度的校正。

<a id="75-from-correlation-to-causality"></a>

### 7.5 从相关到因果

本节把因果思维作为统计筛选后的一层证伪机制。通过小型 DAG 和机制合理性检查，判断信号反映的是稳定通道，还是混杂代理、时序伪影或聚合错误。它并不“证明因果关系”，而是帮助研究者尽早排除薄弱叙事，并把定义更清楚的假设带入后续多变量研究。

- [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：实现轻量级特征评估证伪测试。这些测试补充 §7.3 的相关性 IC 分析，用于检查特征与结果之间的关联是否与提出的机制一致。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 07_defining_the_learning_task/<notebook>.py

# 测试模式（Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "07_defining_the_learning_task"
```

<a id="memory-and-runtime-callouts"></a>

### 内存与运行时间提示

> 内存：`01_data_quality_diagnostics` 峰值约为 9 GB RSS，建议系统内存至少 16 GB。
> 内存：`02_preprocessing_pipeline` 峰值约为 12 GB RSS，建议系统内存至少 24 GB。
> 运行时间：`08_causal_sanity_checks` 约需 6 分钟（对多个特征和预测期进行 200 次置换，构造零分布）。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [因果、混杂与看似有效信号的误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [动量与均值回归](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [多重检验与研究者陷阱](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益与对数收益](https://ml4trading.io/primer/simple-returns-vs-log-returns/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [交易成本：价差、滑点与市场冲击](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)
- [已实现波动率、隐含波动率与波动聚集](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

**进阶**

- [相关数据的区块 bootstrap 与置换检验](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [文本信号的覆盖率评估与事件时间对齐](https://ml4trading.io/primer/coverage-aware-evaluation-and-event-time-alignment-for-text-signals/)
- [从信息系数到信息比率](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [HAC 标准误与稳健推断](https://ml4trading.io/primer/hac-standard-errors-and-robust-inference/)
- [标签重叠：有效样本为何少于表面数量](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [因子研究中的多重检验与搜索代价](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [多重检验、复现与因子动物园](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [解读信息系数：稳定性、ICIR 与期限衰减](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- [A Simple Sequentially Rejective Multiple Test Procedure on JSTOR](https://www.jstor.org/stable/4615733?seq=1).
- **Clifford S. Asness et al.** (2013). [Value and Momentum Everywhere](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Yoav Benjamini and Yosef Hochberg** (1995). [Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing](https://www.jstor.org/stable/2346101). *Journal of the Royal Statistical Society. Series B (Methodological)*.
- **Andrew Y. Chen and Tom Zimmermann** (2021). [Open Source Cross-Sectional Asset Pricing](https://doi.org/10.2139/ssrn.3604626).
- **Carlos Cinelli and Chad Hazlett** (2020). [Making sense of sensitivity: extending omitted variable bias](https://www.jstor.org/stable/26895067). *Journal of the Royal Statistical Society. Series B (Statistical Methodology)*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [Momentum crashes](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **Paul Glasserman et al.** (2025). [Does Overnight News Explain Overnight Returns?](https://doi.org/10.48550/arXiv.2507.04481).
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). Active portfolio management: A quantitative approach for providing superior returns and controlling risk. *McGraw-Hill*.
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Kewei Hou et al.** (2020). [Replicating Anomalies](https://doi.org/10.1093/rfs/hhy131). *The Review of Financial Studies*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **Theis Ingerslev Jensen et al.** (2022). Is There a Replication Crisis in Finance?.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Whitney K. Newey and Kenneth D. West** (1986). [A Simple, Positive Semi-Definite, Heteroskedasticity and AutocorrelationConsistent Covariance Matrix](https://papers.ssrn.com/abstract=225071).
- **Judea Pearl** (2019). [The seven tools of causal inference, with reflections on machine learning](https://doi.org/10.1145/3241036). *Communications of the ACM*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
