# 第 6 章：策略研究框架

本章确立一个核心观点：交易策略不只是信号或模型，而是一套必须按决策时点定义，并像实盘一样评估的可执行决策过程。本章区分实盘交易循环与研究循环，说明如果希望历史测试能够解释未来行为，为什么必须进行有纪律的迭代。案例研究覆盖不同资产类别、运行频率和市场结构，使读者从一开始就看到，同一套研究逻辑必须经受不同实施环境的检验。

<p align="center">
  <img src="../assets/chapter_figures/figure_6_1_research_loop.jpeg" width="760" alt="实盘交易循环与研究循环">
</p>

<p align="center"><em>本章区分实盘交易循环和研究循环。实盘循环按固定节奏运行；研究循环则在固定 setup 与评估协议之下改进流水线。</em></p>

## 学习目标

* 把策略想法放到策略地图上，连接到策略家族、合理 edge 来源，以及主导可行性的约束和失效模式。
* 用决策时点语言定义一个版本化 trading setup：什么可交易、何时决策、哪些信息可用、score 如何转化为 position，以及哪些约束和成本是实质性的。
* 从经济意义上定义“更好”，并在研究和评估中区分模型诊断、信号诊断和策略结果的角色。
* 设计保持时间顺序、防止重叠泄漏、并区分模型选择与最终表现估计的时间序列评估协议。
* 在扩展搜索空间前，建立窄基线检查点，包括 timing、coverage 和 trading-intensity sanity checks。
* 使用简单 trial taxonomy 和自动 run logging，让搜索可审计、可复现、可计数。

## 章节结构

### 6.1 用 ML4T 工作流从想法走向证据

本节确立本章的核心观点：交易策略不只是信号或模型，而是一套必须按决策时点定义，并像实盘一样评估的可执行决策过程。本节区分实盘交易循环与研究循环，说明如果希望历史测试能够解释未来行为，为什么必须进行有纪律的迭代。案例研究覆盖不同资产类别、运行频率和市场结构，使读者从一开始就看到，同一套研究逻辑必须经受不同实施环境的检验。

### 6.2 映射策略与 Edge 来源

本节提供一种在建模前对想法进行分类的方法。策略家族充当可行性筛选器，edge 来源充当持久性筛选器。两者要求研究者不仅判断一种规律能否回测，还要判断它在经济上是否合理、能否实施，以及在计入成本、约束和竞争后是否可能持续。这使策略设计从宽泛叙事转向具有明确失效模式的可检验经济假设。

### 6.3 定义 Trading Setup

本节把策略地图转化为版本化 trading setup。可比性要求固定一组不变量：可交易规则、决策日程、score-to-trade 映射、约束和重要成本项。区分参数调优与机制变更尤其重要，因为它为“仍在改进同一策略”和“已经悄然改变策略结构”划定原则边界。

### 6.4 设定目标与评估指标

本节说明策略研究中的“更好”究竟指什么。核心是区分模型诊断、信号诊断和策略结果，避免用一个指标回答互不相容的问题。这种区分可减少把每个局部决策都直接按模拟组合结果优化的冲动，而后者是造成回测过拟合最直接的路径之一。

### 6.5 时间序列评估协议

这是本章的方法中心。本节解释为什么标准 iid validation 不适用于金融时间序列，再介绍 walk-forward evaluation、label 与 feature buffer、sealed holdout、nested walk-forward 和组合式变体。这里把“样本外”从口号落实为一套真正的协议，包括信息可用性规则、时间顺序，以及围绕模型选择和最终表现估计的治理要求。

### 6.6 建立基线检查点

本节强调，窄基线不是薄弱的起点，而是一项治理工具。在大规模搜索前先完成 timing、coverage 和 trading-intensity sanity check，可以尽早排除脆弱的 setup，并在以后有依据地扩大特征集或模型类别。这能避免在无效或经济上不合理的研究方向上浪费工作。

### 6.7 Search Accounting 与 Run Logging

本节使实验过程可审计。它的作用不只是软件工程意义上的可复现性，还包括统计意义上的可计数搜索。若要让迭代后的表现主张仍然可信，研究者必须知道尝试过什么、选择了什么，以及哪些内容留作确认。trial taxonomy 为 strategy、trial family、trial 和 run 提供一套具体术语。

## Notebook 索引

| Notebook | 学习内容 | 章节 |
|----------|----------|------|
| [`01_cv_foundations`](01_cv_foundations.ipynb) | 从一阶原理讲解 walk-forward CV：决策时点可用性、label buffer（purging）、feature buffer（embargo）、日历感知 split、nested walk-forward 和 CPCV。 | §6.5 |
| [`02_case_study_overview`](02_case_study_overview.ipynb) | 九个案例研究的跨策略摘要：资产类别、universe、成本类别、评估协议和预测覆盖时间线（Figure 6.5）。 | §6.3 |

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 06_strategy_definition/<notebook>.py

# 测试模式（通过 Papermill 使用缩减数据）
uv run pytest tests/test_notebooks.py -v -k "06_strategy_definition"
```

## 参考文献

- **Clifford S. Asness et al.** (2013). [Value and Momentum Everywhere](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Stephen Bates et al.** (2021). [Cross-validation: what does it estimate and how well does it do it?](https://doi.org/10.1080/01621459.2023.2197686).
- **Christoph Bergmeir et al.** (2018). [A note on the validity of cross-validation for evaluating autoregressive time series prediction](https://doi.org/10.1016/j.csda.2017.11.003). *Computational Statistics & Data Analysis*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [Momentum crashes](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Tobias J. Moskowitz et al.** (2011). [Time Series Momentum](https://doi.org/10.2139/ssrn.2089463).
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
