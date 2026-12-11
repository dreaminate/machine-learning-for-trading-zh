<a id="chapter-18-transaction-costs"></a>

# 第 18 章：交易成本

本章将交易成本从回测调整项重新界定为工作流中的约束；它会影响因子评估、仿真、投资组合构建、风险管理和生产监控。读者应关注本章，因为它提出了一个核心观点：许多策略失效并非预测错误，而是因为忽视了实施问题。

<a id="learning-objectives"></a>

## 学习目标

- 识别交易成本在 ML4T 工作流中出现的环节，从因子评估、回测到投资组合构建、风险管理和生产监控
- 区分显性、隐性和容量相关交易成本，并将每项成本对应到相关的建模选择
- 解释执行成本为何会随市场状态、日内流动性、波动率和执行紧迫程度而变化
- 选择和校准基线回测成本模型，涵盖基于价差的假设、线性冲击模型和平方根冲击模型；缺乏直接执行数据时，采用审慎的研究默认值
- 从冲击、时序风险和信号衰减角度比较常见执行方法，包括 TWAP、VWAP、自适应参与率和 Almgren-Chriss 式最优执行
- 使用交易成本分析分解实际成本、诊断模型设定错误，并重新校准事前假设
- 运用盈亏平衡换手率、最低必要优势、alpha-to-go、容量分析和预先约定的停止标准，判断策略计入成本后是否仍有经济可行性

<a id="sections"></a>

## 各节内容

<a id="181-where-costs-enter-the-ml4t-workflow"></a>

### 18.1 成本在 ML4T 工作流中的作用

本节将交易成本从回测调整项重新界定为工作流中的约束；它会影响因子评估、仿真、投资组合构建、风险管理和生产监控。读者应关注本节，因为它提出了本章的核心观点：许多策略失效并非预测错误，而是因为忽视了实施问题。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 本 notebook 比较七类资产中的交易成本构成，包括交易所费率结构、价差状态，以及每个案例对应的盈亏平衡 alpha 要求。使用 cme_futures、crypto_perps、etfs 和其他 3 组数据。
- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 本 notebook 使用真实市场数据校准市场冲击模型，根据 NASDAQ-100 交易方向分类数据估计 Kyle's lambda，绘制日内成交量分布，并估计各资产类别下的策略容量上限。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。

<a id="182-a-cost-taxonomy-for-practitioners"></a>

### 18.2 从业者的成本分类

本节将成本分为显性、隐性和容量相关部分，并说明每一类都需要不同的建模方法。它的实用价值在于，不再将所有成本都混为笼统的滑点假设，而是帮助读者理解毛收益到净收益之间损耗的实际来源。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 本 notebook 比较七类资产中的交易成本构成，包括交易所费率结构、价差状态，以及每个案例对应的盈亏平衡 alpha 要求。使用 cme_futures、crypto_perps、etfs 和其他 3 组数据。
- [`02_spread_estimation`](02_spread_estimation.ipynb) — 本 notebook 使用两种经典估计方法根据 OHLCV 数据估算买卖价差，再与真实微观结构数据校验，并将方法应用于全部七类资产。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。
- [`12_commission_slippage_comparison`](12_commission_slippage_comparison.ipynb) — 并列比较 ml4t.backtest.models 中的全部 6 种佣金模型和 5 种滑点模型。我们对不同规模的相同交易计算成本，定义 4 类资产成本构成，并衡量模型选择对盈亏和交易频率的敏感性。

<a id="183-the-microstructure-regime-link"></a>

### 18.3 微观结构与市场状态的联系

本节解释了成本参数为何并非平稳，而必须根据时段、波动率、流动性和市场压力等条件进行估计。这一点很重要，因为即使成本模型设计得当，若将危机期间的执行视同正常时期，或假设当前价差和深度是稳定输入，也会导致危险结果。

- [`02_spread_estimation`](02_spread_estimation.ipynb) — 本 notebook 使用两种经典估计方法根据 OHLCV 数据估算买卖价差，再与真实微观结构数据校验，并将方法应用于全部七类资产。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。
- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 本 notebook 使用真实市场数据校准市场冲击模型，根据 NASDAQ-100 交易方向分类数据估计 Kyle's lambda，绘制日内成交量分布，并估计各资产类别下的策略容量上限。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。

<a id="184-baseline-backtesting-cost-models"></a>

### 18.4 回测成本基线模型

本节为读者提供一套实用的成本模型阶梯，从仅基于价差的假设，到线性滑点和平方根冲击模型。它提供具体的研究回测建模工具，同时说明简单模型何时可接受、何时过于乐观，以及为什么审慎校准通常是合适的默认选择。

- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 本 notebook 使用真实市场数据校准市场冲击模型，根据 NASDAQ-100 交易方向分类数据估计 Kyle's lambda，绘制日内成交量分布，并估计各资产类别下的策略容量上限。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。
- [`06_ml4t_execution_demo`](06_ml4t_execution_demo.ipynb) — 本 notebook 演示如何使用 ml4t.backtest.execution 模块构建更贴近实际的执行成本模型。该程序库提供四种市场冲击模型：使用 etfs 数据。

<a id="185-execution-algorithms-as-controls-not-magic"></a>

### 18.5 将执行算法作为控制手段，而非灵丹妙药

本节通过介绍 TWAP、VWAP 和依据市场状态调整参与率，说明执行算法用于管理权衡，而非消除成本，从而消解其神秘感。读者应关注本节，因为它将执行设计与信号半衰期、紧迫性和容量联系起来，说明执行选择属于策略设计的一部分，而不应留到最后交由交易台处理。

- [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb) — 本 notebook 实现最常见的两种执行基准：使用合成数据。
- [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) — 本 notebook 演示如何使用 ml4t.backtest.execution 中的 VolumeParticipationLimit 模拟更贴近实际的机构订单执行：使用合成数据。
- [`08_ml_dynamic_execution`](08_ml_dynamic_execution.ipynb) — 本 notebook 探索如何根据实时市场状况，使用机器学习动态调整执行策略。模型不再遵循固定的 VWAP/TWAP 计划，而是用 ML 预测最优执行参数。

<a id="186-optimizing-execution-with-almgren-chriss-as-a-unifying-framework"></a>

### 18.6 以 Almgren-Chriss 统一框架优化执行

本节介绍 Almgren-Chriss，作为在同一模型中思考市场冲击、时序风险和紧迫性的清晰框架。该方法的价值不在于推导完美的交易计划，而在于为读者提供有纪律的方法来思考执行可行性，并将投资组合意图与实际执行情况联系起来。

- [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb) — 本 notebook 实现 Almgren-Chriss（2001）提出的最优交易执行经典框架。我们推导执行策略的有效前沿，计算最优轨迹，并演示交易成本分析（TCA）方法。

<a id="187-transaction-cost-analysis-and-model-validation"></a>

### 18.7 交易成本分析与模型验证

本节通过实施差额、成本分解、按市场状态设定基准和校准，将实际成交结果转化为模型反馈。这一环节很重要，因为它形成了闭环：成本假设不再是静态研究输入，而成为可以依据实际证据检验、分解和修订的假设。

- [`01_cost_taxonomy`](01_cost_taxonomy.ipynb) — 本 notebook 比较七类资产中的交易成本构成，包括交易所费率结构、价差状态，以及每个案例对应的盈亏平衡 alpha 要求。使用 cme_futures、crypto_perps、etfs 和其他 3 组数据。
- [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb) — 本 notebook 提供完整框架，用于分析策略毛表现（理论值）和净表现（实际值）之间的差距。这是检验任何交易策略的最终现实考验。

<a id="188-designing-practical-cost-guardrails"></a>

### 18.8 设计实用的成本护栏

本节提供一系列决策规则，包括盈亏平衡换手率、最低必要优势、alpha-to-go、容量分析和停止标准。读者应关注本节，因为它让本章进入实际操作层面：当如实考虑交易摩擦后，如何判断一个策略是否可以部署、扩大规模、修改或放弃。

- [`03_market_impact_calibration`](03_market_impact_calibration.ipynb) — 本 notebook 使用真实市场数据校准市场冲击模型，根据 NASDAQ-100 交易方向分类数据估计 Kyle's lambda，绘制日内成交量分布，并估计各资产类别下的策略容量上限。使用 cme_futures、crypto_perps、etfs 和其他 5 组数据。
- [`09_frequency_tradeoff`](09_frequency_tradeoff.ipynb) — 本 notebook 展示不同再平衡频率下，信号质量和交易成本之间的关键权衡。使用合成数据。
- [`10_gross_vs_net_performance`](10_gross_vs_net_performance.ipynb) — 本 notebook 提供完整框架，用于分析策略毛表现（理论值）和净表现（实际值）之间的差距。这是检验任何交易策略的最终现实考验。
- [`11_cost_cliff`](11_cost_cliff.ipynb) — 本 notebook 展示交易成本对日内交易策略的巨大影响。毛收益出色的策略，在计入现实成本后往往会变得无利可图或只剩微薄利润。

跨案例研究的成本存续比较见第 20 章：[`20_strategy_synthesis/06_cost_survival`](../20_strategy_synthesis/06_cost_survival.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 18_transaction_costs/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "18_transaction_costs"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [交易成本：价差、滑点与市场冲击](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)

**进阶**

- [执行损耗与交易成本分析](https://ml4trading.io/primer/implementation-shortfall-and-transaction-cost-analysis/)
- [适合具体交易工具的交易成本模型](https://ml4trading.io/primer/instrument-appropriate-transaction-cost-models/)
- [用换手率诊断策略对成本的承受力](https://ml4trading.io/primer/turnover-as-a-cost-survival-diagnostic/)

**高级**

- [Almgren–Chriss 最优执行](https://ml4trading.io/primer/almgren-chriss-optimal-execution/)
- [缺乏弹性的市场与资金流驱动的价格](https://ml4trading.io/primer/inelastic-markets-and-flow-driven-prices/)
- [平方根市场冲击与参与率成本模型](https://ml4trading.io/primer/square-root-market-impact-and-participation-based-cost-models/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Albert S. Kyle** (1985). [Continuous Auctions and Insider Trading](https://doi.org/10.2307/1913210). *Econometrica*.
- **Ananth Madhavan** (2002). [Market Microstructure: A Practitioner's Guide](https://www.jstor.org/stable/4480415). *Financial Analysts Journal*.
- **Andrea Frazzini et al.** (2018). [Trading Costs](https://doi.org/10.2139/ssrn.3229719).
- **Anna A. Obizhaeva and Jiang Wang** (2013). [Optimal trading strategy and supply/demand dynamics](https://doi.org/10.1016/j.finmar.2012.09.001). *Journal of Financial Markets*.
- **Bence Toth et al.** (2011). [Anomalous price impact and the critical nature of liquidity in financial markets](https://doi.org/10.1103/PhysRevX.1.021006). *Physical Review X*.
- **Christopher Schwarz et al.** (2022). [The 'Actual Retail Price' of Equity Trades](https://doi.org/10.2139/ssrn.4189239).
- **Damian Eduardo Taranto et al.** (2018). [Linear models for the impact of order flow on prices. I. History dependent impact models](https://doi.org/10.1080/14697688.2017.1395903). *Quantitative Finance*.
- **Dmitriy Muravyev and Neil D. Pearson** (2020). [Option Trading Costs Are Lower than You Think](https://doi.org/10.2139/ssrn.2580548).
- **Emilio Said** (2022). [Market Impact: Empirical Evidence, Theory and Practice](http://arxiv.org/abs/2205.07385).
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Hector Chan** (2022). [Market Impact Decay and Capacity](https://doi.org/10.3905/jpm.2022.1.382). *The Journal of Portfolio Management*.
- **James O'Donovan and Gloria Yang Yu** (2024). [A Transaction Cost Perspective on Option Anomalies](https://doi.org/10.2139/ssrn.4806038).
- **Jean-Philippe Bouchaud** (2022). [The inelastic market hypothesis: a microstructural interpretation](https://doi.org/10.1080/14697688.2022.2068052). *Quantitative Finance*.
- **Joel Hasbrouck** (1991). [Measuring the Information Content of Stock Trades](https://doi.org/10.2307/2328693). *The Journal of Finance*.
- **Marco Avellaneda and Sasha Stoikov** (2008). [High-frequency trading in a limit order book](https://doi.org/10.1080/14697680701381228). *Quantitative Finance*.
- **Nikolaus Hautsch and Ruihong Huang** (2012). [The market impact of a limit order](https://doi.org/10.1016/j.jedc.2011.09.012). *Journal of Economic Dynamics and Control*.
- **Nina Karnaukh et al.** (2015). [Understanding FX Liquidity](https://doi.org/10.2139/ssrn.2329738).
- **Rama Cont et al.** (2014). [The Price Impact of Order Book Events](https://doi.org/10.1093/jjfinec/nbt003). *Journal of Financial Econometrics*.
- **Robert Almgren and Neil Chriss** (2001). [Optimal execution of portfolio transactions](https://doi.org/10.21314/jor.2001.041). *The Journal of Risk*.
- **Ryan Donnelly** (2022). [Optimal Execution: A Review](https://doi.org/10.1080/1350486X.2022.2161588). *Applied Mathematical Finance*.
- **Steven L. Heston et al.** (2023). [Option Momentum](https://papers.ssrn.com/abstract=4113680).
- **Tarun Chordia et al.** (2000). [Commonality in liquidity](https://doi.org/10.1016/S0304-405X(99)00057-4). *Journal of Financial Economics*.
- **Thomas Ho and Hans R. Stoll** (1981). [Optimal dealer pricing under transactions and return uncertainty](https://doi.org/10.1016/0304-405X(81)90020-9). *Journal of Financial Economics*.
- **Xavier Gabaix and Ralph S. J. Koijen** (2021). [In Search of the Origins of Financial Fluctuations: The Inelastic Markets Hypothesis](https://doi.org/10.3386/w28967).
- **Yakov Amihud** (2002). [Illiquidity and stock returns: cross-section and time-series effects](https://doi.org/10.1016/S1386-4181(01)00024-6). *Journal of Financial Markets*.
- **Yuki Sato and Kiyoshi Kanazawa** (2024). [Does the square-root price impact law belong to the strict universal scalings?: quantitative support by a complete survey of the Tokyo stock exchange market](https://doi.org/10.48550/arXiv.2411.13965).
- **Yuriy Nevmyvaka et al.** (2006). [Reinforcement learning for optimized trade execution](https://doi.org/10.1145/1143844.1143929). *Association for Computing Machinery*.
- **Zoltan Eisler et al.** (2010). [The price impact of order book events: market orders, limit orders and cancellations](https://doi.org/10.48550/arXiv.0904.0900).
