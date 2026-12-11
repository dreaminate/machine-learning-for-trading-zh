<a id="chapter-16-strategy-simulation"></a>

# 第 16 章：策略仿真

回测不能证明策略有效。它是一种有组织的检验，尝试在现实假设下证伪策略；经受住检验的结果，才值得报告。本章的所有内容都建立在这一理解上：数据泄漏检查、真实执行假设、成本敏感性分析和市场状态诊断并非事后清理，它们本身就是证据。

本章先构建仿真器，再构建策略，以便后续每个结果都能追溯到关于时序、成交、成本和会计处理的明确规则。接着衡量每条规则的影响，这样两个引擎之间出现结果差异时就有据可查，而非令人困惑。本章最后讨论一个会推翻许多已报告 Sharpe 比率的问题：关键不只是这个策略看起来如何，还要看在选中它之前一共考察了多少个策略。

<a id="learning-objectives"></a>

## 学习目标

- 将回测形式化为明确的交易协议，涵盖信号时序、执行、再平衡、仓位规模、成本、约束、数据可用性和基准选择
- 从协议语义、状态依赖和适用场景角度区分向量化与事件驱动回测，而不预设某种方式在所有情境下都更优
- 构建并解读透明的非机器学习基线策略，为后续模型比较提供稳定参照
- 使用核心报告指标评估策略，包括毛收益与净收益、回撤、换手率、基线比较、成本敏感性和按市场状态划分的诊断
- 判断已报告的 Sharpe 比率是否可信：利用置信区间、Deflated Sharpe Ratio 和 Rademacher Anti-Serum 界限，将固定策略的估计误差与考虑搜索过程的推断区分开来
- 解释预测质量与交易质量为何可能背离，以及信息系数为什么不足以单独用于选择可部署策略

<a id="sections"></a>

## 各节内容

<a id="161-backtesting-as-falsification"></a>

### 16.1 将回测视作证伪

本节确立本章的证据标准：结果要经受住证伪尝试才算数，而不是因为看起来很亮眼。没有哪个 notebook 只属于本节；后续每个 notebook 都体现了这一标准。

<a id="162-specifying-your-backtest-protocol"></a>

### 16.2 明确回测协议

本节将证伪原则转化为操作检查清单。只有在明确写出时序、再平衡、仓位规模、成交、成本和约束之后，结果才有可解释性。许多已发表结果之间的争议，最终并非对信号质量有分歧，而是所采用的回测协议不同。

- [`01_backtest_first_principles`](01_backtest_first_principles.ipynb) - 使用 Polars 和 NumPy 构建投资组合仿真器，设定次日开盘成交、比例手续费和现金约束，然后在相同日期范围内执行一个适用于 10 只 ETF 的风险调整动量规则，并与 60/40 基准比较。按照运行前写明的通过/失败标准评分，其中两项未通过。
- [`08_signal_method_comparison`](08_signal_method_comparison.ipynb) - 使用三种方式将已登记的模型预测转化为仓位：固定的零阈值以及两种百分位规则，并衡量每种规则触发的频率和状态变化的频率。两者都不是换手率，本 notebook 会解释原因。
- [`02_futures_backtesting`](02_futures_backtesting.ipynb) - 同时介绍期货特有的回测协议问题：合约乘数、每张合约的手续费和隔夜交易时段边界。

<a id="163-vectorized-and-event-driven-backtesting"></a>

### 16.3 向量化与事件驱动回测

本节比较基于数组的仿真与顺序仿真，关注仿真语义，而非程序库之别。现金释放、订单顺序、成交约定和状态依赖都会改变结果，即使策略本身看起来没有变化。

- [`03_single_asset_vectorbt`](03_single_asset_vectorbt.ipynb) - 在 VectorBT 中对 BTC/USDT 日线数据执行 RSI 均值回复规则，以相同资金和成本进行买入并持有比较，并扫描阈值，观察参数曲面在一个方向上较平坦、另一个方向上则不同。
- [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb) - 在事件驱动的 `ml4t-backtest` 引擎中执行相同规则，并将结果逐根 bar 与向量化运行相匹配；此外还核对交易日志，并计算每笔已平仓交易的最大有利和不利变动。
- [`05_stateful_strategies`](05_stateful_strategies.ipynb) - 介绍三种无法用数组操作表达逻辑的策略：根据自身已实现盈亏调整仓位的 Kelly 策略；根据主腿实际成交为对冲腿确定仓位的双腿配对交易；以及回撤熔断机制。
- [`02_futures_backtesting`](02_futures_backtesting.ipynb) - 进行考虑合约乘数的期货仿真，并与单位乘数的反事实情况比较；后者重放相同的目标合约数量。
- [`06_framework_parity`](06_framework_parity.ipynb) - 使用数组运算和顺序引擎运行同一个 ETF 策略，并匹配每单位成交额的成本。两种结果之间的差距逐渐累积，而非上下波动。
- [`07_engine_divergence_anatomy`](07_engine_divergence_anatomy.ipynb) - 每次只修改一个配置字段，并衡量各自影响：股份取整、手续费余量、成交顺序和再平衡模式。有一个字段的测量结果正好为零，因为执行器使该情形无法发生；“不可能发生”和“影响很小”并不是一回事。
- [`15_lean_engine_parity`](15_lean_engine_parity.ipynb)、
  [`17_backtrader_zipline_engine_parity`](17_backtrader_zipline_engine_parity.ipynb)、
  [`18_vectorbt_engine_parity`](18_vectorbt_engine_parity.ipynb) - 跨框架审计中 LEAN、Backtrader/Zipline 和
  VectorBT 的结果：与相应的 ML4T 配置档案比较成交、估值和期末价值，并明确披露不支持的资产模型，不作近似代替。
- [`16_case_study_lean_parity`](16_case_study_lean_parity.ipynb) - 汇总完整审计内容，包括全部五种引擎和五个案例研究之间只比较引擎的运行时间。

<a id="164-an-auditable-non-ml-baseline"></a>

### 16.4 可审计的非机器学习基线

本节使用刻意保持简单的 ETF 规则作为本章基准，使后续模型结果有一个可信的参照点，而不是对照薄弱或不断变化的基线。

- [`01_backtest_first_principles`](01_backtest_first_principles.ipynb) - 构建该基线，并按照统一协议将其与 60/40 组合进行比较。

<a id="165-understanding-performance-metrics"></a>

### 16.5 理解绩效指标

本节定义本书其余部分采用的报告指标体系。重点不在于公式，而在于坚持要求将毛收益与净收益、Sharpe 不确定性、换手率和基线比较纳入同一份报告。

- [`09_performance_reporting`](09_performance_reporting.ipynb) - 根据协议一致的 BTC 回测汇总报告：相对基准的累计收益、风险敞口、回撤、滚动 Sharpe、月度收益和日收益分布。
- [`04_single_asset_ml4t_backtest`](04_single_asset_ml4t_backtest.ipynb) - 还会将交易日志与引擎自身的会计处理相核对，这使报告具备可审计性。

<a id="166-diagnosing-the-economic-value"></a>

### 16.6 诊断经济价值

总体表现可能遗漏重要信息，并带来风险。两项诊断可揭示它掩盖的内容：结果在不同市场条件下如何分布，以及提高成本假设后有多少收益仍然保留。

- [`10_regime_backtest_analysis`](10_regime_backtest_analysis.ipynb) - 按波动和趋势状态切分基线，以对数收益按状态分解最大回撤，并发现危机尾部的表现并不比普通时期更差。原因在于，收益率曲线平坦时买入债券的规则，几乎没有多少额外的股市危机日会使其蒙受损失。
- [`14_cost_sensitivity`](14_cost_sensitivity.ipynb) - 按网格逐项改变成本并重新运行策略，以两种方式报告盈亏平衡费用，并用金额核算毛收益与净收益之间的差距。已支付的手续费并非手续费造成的全部成本。

<a id="167-statistical-inference-and-backtest-overfitting"></a>

### 16.7 统计推断与回测过拟合

本节将过拟合问题从模型阶段拓展到策略阶段：即使没有任何优势，经过众多策略变体筛选后，表面上的 Sharpe 也会膨胀。推断必须考虑曾经搜索的整个策略族，而不仅是最终胜出的候选策略。

- [`11_sharpe_ratio_inference`](11_sharpe_ratio_inference.ipynb) - 介绍单一固定策略的 Sharpe 抽样分布、偏度和峰度下的标准误，以及达到何种历史样本长度后，目标 Sharpe 才能与零值区分开来。
- [`12_dsr_validation`](12_dsr_validation.ipynb) - 介绍 Deflated Sharpe Ratio 和回测过拟合概率：根据被测试策略数量对同一个观测 Sharpe 进行折减，并通过组合对称交叉验证估计过拟合概率。
- [`13_ras_protocol`](13_ras_protocol.ipynb) - 介绍 Rademacher Anti-Serum 界限：按整个候选策略类的复杂度，而不是试验次数来计罚，因此每个候选策略都会受到惩罚，而非只惩罚最大的那个。

<a id="168-summary"></a>

### 16.8 小结

本节重申回测是一种证伪纪律，并将基线交给第 17 至 19 章继续使用。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 16_strategy_simulation/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "16_strategy_simulation"

# 无界面模式（不显示图形）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 16_strategy_simulation/<notebook>.py
```

> 四个一致性 notebook（15 至 18）读取已提交的审计产物
> `resources/framework_parity_audit.json`，不调用外部引擎。重新生成该产物需要安装 LEAN、Backtrader、Zipline Reloaded 和两个版本的 VectorBT，这超出了 `ml4t` 镜像的范围。

<a id="dependencies"></a>

## 依赖关系

**前置内容**：第 6 章定义了本章回测所依据的策略条款表；第 7 章（§7.5）介绍信息系数，而信息系数与交易质量之间可能存在的背离，是本章反复讨论的主题之一。

**后续应用**：第 17 章（投资组合构建）、第 18 章（交易成本）和第 19 章（风险管理）都以本章建立的仿真器和报告指标体系为基础。第 18 章将 §16.6 中使用的固定成本率替换为取决于订单规模和市场成交量的模型。

**主要程序库**：`ml4t-backtest` 提供事件驱动引擎、配置接口和交易分析；`ml4t-diagnostic` 提供投资组合统计、Sharpe 推断、Deflated Sharpe Ratio、Rademacher 界限和报告图表；`vectorbt` 用于向量化比较；此外各处还使用 `polars`、`numpy` 和 `plotly`。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [假设检验与 p 值](https://ml4trading.io/primer/hypothesis-testing-and-p-values/)
- [多重检验与研究者陷阱](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [Sharpe 比率的定义、年化与估计噪声](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)
- [交易成本：价差、滑点与市场冲击](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)

**进阶**

- [相关数据的区块 bootstrap 与置换检验](https://ml4trading.io/primer/block-bootstrap-and-permutation-testing-for-dependent-data/)
- [从信息系数到信息比率](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [留出表现衰减与失败模式诊断](https://ml4trading.io/primer/holdout-decay-and-failure-mode-diagnosis/)
- [标签重叠：有效样本为何少于表面数量](https://ml4trading.io/primer/label-overlap-why-your-sample-is-smaller-than-you-think/)
- [因子研究中的多重检验与搜索代价](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [多重检验、复现与因子动物园](https://ml4trading.io/primer/multiple-testing-replication-and-the-factor-zoo-after-the-replication-wars/)
- [模型调参中的选择偏差](https://ml4trading.io/primer/selection-bias-in-model-tuning-why-your-best-validation-score-lies/)
- [用换手率诊断策略对成本的承受力](https://ml4trading.io/primer/turnover-as-a-cost-survival-diagnostic/)
- [策略家族的 White Reality Check 与 SPA bootstrap 推断](https://ml4trading.io/primer/whites-reality-check-and-spa-bootstrap-inference-for-strategy-families/)
- [相同权重为何可能代表不同策略](https://ml4trading.io/primer/why-identical-weights-can-mean-different-strategies/)

**高级**

- [折减 Sharpe 与考虑搜索偏差的回测推断](https://ml4trading.io/primer/deflated-sharpe-ratio-and-search-aware-backtest-inference/)
- [自相关及非正态收益下的 Sharpe 比率](https://ml4trading.io/primer/sharpe-ratio-under-autocorrelation-and-non-normal-returns/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **Andrew W. Lo** (2002). [The Statistics of Sharpe Ratios](https://doi.org/10.2469/faj.v58.n4.2453).
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.
- **Campbell R. Harvey et al.** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059). *Review of Financial Studies*.
- **David H. Bailey and Marcos Lopez de Prado** (2012). [The Sharpe Ratio Efficient Frontier](https://doi.org/10.2139/ssrn.1821643).
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **David H. Bailey et al.** (2014). [Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance](https://doi.org/10.1090/noti1105). *Notices of the American Mathematical Society*.
- **David H. Bailey et al.** (2015). [The Probability of Backtest Overfitting](https://doi.org/10.2139/ssrn.2326253).
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Halbert White** (2000). [A Reality Check for Data Snooping](https://www.jstor.org/stable/2999444). *Econometrica*.
- **Jacques Joubert et al.** (2024). [Enhanced Backtesting for Practitioners](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.
- **Jacques Joubert et al.** (2024). [The Three Types of Backtests](https://doi.org/10.2139/ssrn.4897573).
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Marcos Lopez de Prado et al.** (2025). [How to Use the Sharpe Ratio](https://doi.org/10.2139/ssrn.5520741).
- **Narasimhan Jegadeesh and Sheridan Titman** (1993). [Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x). *The Journal of Finance*.
- **Peter Reinhard Hansen** (2005). [A Test for Superior Predictive Ability](https://doi.org/10.1198/073500105000000063). *Journal of Business & Economic Statistics*.
- **R. David McLean and Jeffrey Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365). *Journal of Finance*.
- **Sture Holm** (1979). [A Simple Sequentially Rejective Multiple Test Procedure](https://www.jstor.org/stable/4615733). *Scandinavian Journal of Statistics*.
- **Yoav Benjamini and Yosef Hochberg** (1995). [Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing](https://www.jstor.org/stable/2346101). *Journal of the Royal Statistical Society. Series B (Methodological)*.
