<a id="chapter-6-strategy-research-framework"></a>

# 第 6 章：策略研究框架

本章确立一个核心观点：交易策略不只是信号或模型，而是一套必须按决策时点定义，并像实盘一样评估的可执行决策过程。本章区分实盘交易循环与研究循环，说明如果希望历史测试能够解释未来行为，为什么必须进行有纪律的迭代。案例研究覆盖不同资产类别、运行频率和市场结构，使读者从一开始就看到，同一套研究逻辑必须经受不同实施环境的检验。

<a id="learning-objectives"></a>

## 学习目标

* 把策略想法放到策略地图上，连接到策略家族、合理的超额收益来源，以及主导可行性的约束和失效模式。
* 用决策时点语言定义版本化交易方案：交易什么、何时决策、哪些信息可用、分数如何转化为持仓，以及哪些约束和成本是实质性的。
* 从经济意义上定义“更好”，并在研究和评估中区分模型诊断、信号诊断和策略结果各自的作用。
* 设计保持时间顺序、防止重叠泄漏，并区分模型选择与最终表现估计的时间序列评估协议。
* 在扩展搜索空间前，建立精简的基线检查点，包括时点、覆盖度和交易强度合理性检查。
* 使用简洁的试验分类和自动运行记录，让搜索过程可审计、可复现、可计数。

<a id="sections"></a>

## 章节结构

<a id="61-from-idea-to-evidence-with-the-ml4t-workflow"></a>

### 6.1 用 ML4T 工作流从想法走向证据

本节确立本章的核心观点：交易策略不只是信号或模型，而是一套必须按决策时点定义，并像实盘一样评估的可执行决策过程。本节区分实盘交易循环与研究循环，说明如果希望历史测试能够解释未来行为，为什么必须进行有纪律的迭代。案例研究覆盖不同资产类别、运行频率和市场结构，使读者从一开始就看到，同一套研究逻辑必须经受不同实施环境的检验。

<a id="62-mapping-strategies-and-sources-of-edge"></a>

### 6.2 映射策略与超额收益来源

本节为读者提供一种在建模前对想法进行分类的方法。策略家族充当可行性筛选器，超额收益来源充当持久性筛选器：两者共同促使研究者不仅判断一种规律能否回测，还要判断它在经济上是否合理、能否实施，以及计入成本、约束和竞争后是否可能持续。因此，本节很重要，因为它将策略设计从宽泛叙事转向带有明确失效模式、可供检验的经济假设。

<a id="63-defining-the-trading-setup"></a>

### 6.3 定义交易设定

本节将策略地图转化为版本化交易方案。其关键在于：要保证可比性，就必须固定一组不变量，包括可交易规则、决策日程、信号到持仓的映射、约束和实质性成本项。区分参数调优与机制变更尤其有价值，因为这为“仍在改进同一策略”和“已经悄然改变策略结构”划定了有原则的边界。

<a id="64-setting-objectives-and-evaluation-metrics"></a>

### 6.4 设定目标与评估指标

本节说明策略研究中的“更好”究竟指什么。核心是区分模型诊断、信号诊断和策略结果，避免用一个指标回答互不相容的问题。这种区分可减少把每个局部决策都直接按模拟组合结果优化的冲动，而后者是造成回测过拟合最直接的路径之一。

<a id="65-evaluation-protocol-for-time-series"></a>

### 6.5 时间序列评估协议

这是本章的方法中心。本节解释为什么标准独立同分布验证不适用于金融时间序列，再介绍滚动前推评估、标签缓冲区与特征缓冲区（隔离）、封存留出集、嵌套滚动前推和组合式变体。读者应重视本节，因为它把“样本外”从口号落实为一套真正的协议，包括信息可用性规则、时间顺序，以及围绕模型选择与最终表现估计的治理要求。

<a id="66-establishing-a-baseline-checkpoint"></a>

### 6.6 建立基线检查点

本节强调，精简基线不是薄弱的起点，而是一项治理工具。在大规模搜索前先完成时点、覆盖度和交易强度合理性检查，可以尽早排除脆弱方案，并在以后有依据地扩大特征集或模型类别。这能避免在无效或经济上不合理的研究方向上浪费工作。

<a id="67-search-accounting-and-run-logging"></a>

### 6.7 搜索过程核算与运行记录

本节使实验过程可审计。它的作用不只是软件工程意义上的可复现性，还包括统计意义上的可计数搜索。若要让迭代后的表现主张仍然可信，研究者必须知道尝试过什么、选择了什么，以及哪些内容留作确认。试验分类为策略、试验类别、试验和运行提供一套具体术语。

<a id="notebooks"></a>

## Notebook

| Notebook | 学习内容 | 章节 |
|----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|---------|
| [`01_where_ideas_come_from`](01_where_ideas_come_from.ipynb) | 从想法到可测量的表现：说明策略超额收益的来源（SLOW/WRONG/RISK 分类），再通过五分位条件收益排序、分时期压力检验和换手率检查，检验跨资产动量是否有效。 | §6.1–§6.2 |
| [`02_cv_foundations`](02_cv_foundations.ipynb) | 从原理出发学习滚动前推交叉验证：决策时点准入、标签缓冲区（清除）、特征缓冲区（禁运期）、日历感知切分、嵌套滚动前推和 CPCV。 | §6.5 |
| [`03_case_study_overview`](03_case_study_overview.ipynb) | 汇总九个案例研究的策略：资产类别、资产池、成本类别、评估协议和预测覆盖时间线（图 6.5）。 | §6.3 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 06_strategy_definition/<notebook>.py

# 测试模式（Papermill 会缩减数据量）
uv run pytest tests/test_chapter_notebooks.py -v -k "06_strategy_definition"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [时间序列的滚动前推验证](https://ml4trading.io/primer/walk-forward-validation-for-time-series/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Brian Hurst et al.** A Century of Evidence on Trend-Following Investing.
- **Christoph Bergmeir et al.** (2018). [A note on the validity of cross-validation for evaluating autoregressive time series prediction](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*.
- **Clifford S. Asness et al.** (2013). [Value and Momentum Everywhere](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [Momentum crashes](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Ron Kohavi** (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *Morgan Kaufmann Publishers Inc.*.
- **Stephen Bates et al.** (2021). [Cross-validation: what does it estimate and how well does it do it?](https://doi.org/10.1080/01621459.2023.2197686).
- **Tobias J. Moskowitz et al.** (2011). [Time Series Momentum](https://doi.org/10.2139/ssrn.2089463).
