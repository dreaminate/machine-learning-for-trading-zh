<a id="chapter-8-financial-feature-engineering"></a>

# 第 8 章：金融特征工程

本章的核心价值，是提供一套从交易叙事走向特征规格的严谨方法。预测周期对齐、驱动因素假设和角色区分组成三步筛选，把特征设计从收集指标转化为明确的假设设计；参考框架、表示方式和聚合设置则说明，哪些决策真正改变含义，哪些只是在平滑噪声。

<a id="learning-objectives"></a>

## 学习目标

* 使用预测周期对齐、驱动因素假设和角色区分，把交易假设转化为有文档记录的特征规格。
* 选择与经济主张和执行周期匹配的参考框架、表示方式和聚合方法，并区分改变假设的选择与控制噪声的选择。
* 区分信号特征与状态变量，并识别何时应把它们作为边际项、交互项或条件变量使用。
* 为价格派生、结构性/跨工具和上下文数据家族设计有代表性的特征规格，并明确时序假设和失效模式。
* 使用门控、缩放和条件变体把信号与状态变量组合，并评估交互是否增加增量信息。
* 对慢变量和被修订数据应用时点正确性要求，包括报告滞后、事件时间和考虑数据版本的可用性规则。
* 使用每次只改变一个参数的探索、家族内去重和考虑多重检验的筛选，控制特征搜索自由度。

<a id="sections"></a>

## 章节结构

<a id="81-capturing-and-configuring-the-economic-drivers"></a>

### 8.1 捕捉并配置经济驱动因素

本节提供一套从交易叙事走向特征规格的严谨方法。预测周期对齐、驱动因素假设和角色区分组成三步筛选，把特征设计从收集指标转化为明确的假设设计；参考框架、表示方式和聚合设置则说明，哪些决策真正改变含义，哪些只是在平滑噪声。

<a id="82-price-derived-features"></a>

### 8.2 价格派生特征

本节使用最低限度的市场数据构建可复用的特征家族：趋势、反转、波动率、流动性和微观结构。重点不只是列举常用信号，而是说明每个家族如何编码具体的经济主张、在哪些预测周期上发挥作用，以及忽略成本、延迟或市场状态切换时会如何失效。

- [`01_price_volume_features`](01_price_volume_features.ipynb)：从单一资产的价格和成交量历史构造常用特征家族，适用于多数可交易工具。
- [`02_microstructure_features`](02_microstructure_features.ipynb)：微观结构特征捕捉日频 OHLCV 中不可见的市场动态，用来代理流动性、信息流和执行质量。

<a id="83-structural-and-cross-instrument-features"></a>

### 8.3 结构性与跨工具特征

本节从单序列变换扩展到只存在于合约、资产和衍生品市场相互关系中的信息。持有收益、相对价值、领先—滞后结构和期权隐含特征，以具有经济含义的方式扩展特征空间。期限对齐、同业集合定义和期权曲面处理政策等构造选择属于假设本身，不是实施细节。

- [`03_structural_cross_instrument_features`](03_structural_cross_instrument_features.ipynb)：演示需要超越单一资产价格序列的数据特征：期限结构、跨工具关系和衍生品隐含量。这些特征编码了任何单个价格历史中不可见的信息。

<a id="84-contextual-and-slow-moving-features"></a>

### 8.4 上下文与慢变量特征

本节说明基本面、日历和宏观变量如何主要以状态变量的形式进入 ML 系统，对变化更快的信号施加条件。实务上的核心是把时点正确性作为首要约束：慢数据往往比快数据更危险，因为报告发布滞后、修订和重复值很容易制造虚假证据。

- [`04_fundamentals_macro_calendar`](04_fundamentals_macro_calendar.ipynb)：调节更快信号的慢变量特征：SEC XBRL 基本面（价值/质量因子按时点规则进行 ASOF 对齐）、FRED 宏观指标（收益率曲线、VIX 状态、信用利差与发布时间滞后处理），以及日历编码（周期性 sin/cos、距事件时间）。

<a id="85-cross-cutting-feature-types-and-the-limits-of-direct-aggregation"></a>

### 8.5 跨领域特征类型与直接聚合的局限

本节划定本章的概念边界：什么时候确定性滚动变换已经足够，什么时候潜在状态、条件动态、周期强度或路径形态等隐藏结构需要拟合模型与学习型表示。这样既自然引出第 9 章，也避免重复其内容。

<a id="86-combining-features-and-controlling-search"></a>

### 8.6 组合特征并控制搜索

这是继特征设计语法之后，本章的第二项主要贡献。实务改进经常来自信号与状态变量的交互，但这类交互会迅速放大自由度。因此必须使用门控、缩放、条件变体、去重和逐次只调一个参数的纪律，才能保持搜索结果可信。

- [`05_feature_selection`](05_feature_selection.ipynb)：特征工程流水线会产生大量候选，包括不同回看窗口、变换和交互变体。该 Notebook 演示如何通过系统化选择和去重，把候选缩减为聚焦、生产可用的集合。
- [`06_robustness_sensitivity`](06_robustness_sensitivity.ipynb)：稳健信号应在合理的参数、市场状态和实现选择变化下保持表现。该 Notebook 讲解如何通过参数扫描、状态条件化和信号×状态交互评估稳健性。
- [`07_event_studies`](07_event_studies.ipynb)：事件研究度量特定事件（信号触发、宏观公告、财报）附近的异常收益，用于评估预测力。这是交易信号验证中的关键技术。
- [`case_study_feature_summary`](case_study_feature_summary.ipynb)：跨案例研究的特征清单：各案例研究的特征数量、家族热力图（动量/波动率/收益特征几乎处处存在；期货/外汇案例中有持有收益；期权案例中有期权隐含特征），以及特征广度与 IC 的关系视角，把登记表中各案例表现最佳的 IC 与投资范围规模元数据结合（基本定律：IR ≈ IC × √BR）。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 从仓库根目录执行
uv run python 08_financial_features/<notebook>.py

# 测试模式（Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "08_financial_features"
```

> 内存：`03_structural_cross_instrument_features` 在扫描 AlgoSeek S&P-500 期权曲面时峰值约为 7.4 GB RSS；§8.3 建议系统内存至少 8 GB。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [因果、混杂与看似有效信号的误导](https://ml4trading.io/primer/causality-confounding-and-why-good-signals-can-be-misleading/)
- [动量与均值回归](https://ml4trading.io/primer/momentum-and-mean-reversion/)
- [历史时点数据与决策时点正确性](https://ml4trading.io/primer/point-in-time-data-and-decision-time-correctness/)
- [简单收益与对数收益](https://ml4trading.io/primer/simple-returns-vs-log-returns/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [已实现波动率、隐含波动率与波动聚集](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶**

- [期货与永续合约中的 carry、基差和展期收益](https://ml4trading.io/primer/carry-basis-and-roll-yield-across-futures-and-perpetuals/)
- [金融机器学习中避免泄漏的类别编码](https://ml4trading.io/primer/leakage-safe-categorical-encoding-for-financial-ml/)
- [微观结构噪声与买卖价反弹](https://ml4trading.io/primer/microstructure-noise-and-bid-ask-bounce/)
- [时点特征构造与数据版本](https://ml4trading.io/primer/point-in-time-feature-construction-and-data-vintages/)
- [基于 OHLC 区间的波动率估计](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [Continuous Auctions and Insider Trading](https://doi.org/10.2307/1913210). *Econometrica*.
- **Andrew Ang and Allan Timmermann** (2011). [Regime Changes and Financial Markets](https://doi.org/10.2139/ssrn.1919497).
- **Ari Levine and Lasse Heje Pedersen** (2016). [Which Trend Is Your Friend?](https://doi.org/10.2469/faj.v72.n3.3). *Financial Analysts Journal*.
- **Brian Hurst et al.** A Century of Evidence on Trend-Following Investing.
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **Clifford S. Asness et al.** (2013). [Value and Momentum Everywhere](https://www.jstor.org/stable/42002613). *The Journal of Finance*.
- **David Easley et al.** (2021). [Microstructure in the Machine Age](https://doi.org/10.1093/rfs/hhaa078). *The Review of Financial Studies*.
- **Dennis Yang and Qiang Zhang** (2000). [Drift‐Independent Volatility Estimation Based on High, Low, Open, and Close Prices](https://doi.org/10.1086/209650). *The Journal of Business*.
- **Eugene F. Fama and Kenneth R. French** (1992). [The Cross-Section of Expected Stock Returns](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x). *The Journal of Finance*.
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Joseph D. Piotroski** (2000). [Value Investing: The Use of Historical Financial Statement Information to Separate Winners from Losers](https://doi.org/10.2307/2672906). *Journal of Accounting Research*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Mark B. Garman and Michael J. Klass** (1980). [On the Estimation of Security Price Volatilities from Historical Data](https://www.jstor.org/stable/2352358). *The Journal of Business*.
- **Michael Parkinson** (1980). [The Extreme Value Method for Estimating the Variance of the Rate of Return](https://doi.org/10.1086/296071). *The Journal of Business*.
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **Peter Carr and Liuren Wu** (2009). [Variance Risk Premiums](https://doi.org/10.1093/rfs/hhn038). *The Review of Financial Studies*.
- **Rama Cont et al.** (2014). [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.
- **Robert Novy-Marx** (2015). [Fundamentally, Momentum is Fundamental Momentum](https://doi.org/10.3386/w20984).
- **Yakov Amihud** (2002). [Illiquidity and stock returns: cross-section and time-series effects](https://doi.org/10.1016/S1386-4181(01)00024-6). *Journal of Financial Markets*.
- **Zura Kakushadze et al.** (2015). [101 Formulaic Alphas](https://doi.org/10.2139/ssrn.2701346).
