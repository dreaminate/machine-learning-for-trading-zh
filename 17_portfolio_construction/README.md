<a id="chapter-17-portfolio-construction"></a>

# 第 17 章：投资组合构建

本章解释了为什么好的预测结果还不是投资组合。配置需要将预期收益、风险估计和可接受的风险约束结合起来，进而形成实际权重、杠杆和再平衡方案。这一步非常关键，因为细小的建模选择都可能通过集中持仓、不稳定的仓位规模或过度换手放大微弱优势，也可能毁掉强劲优势。

<a id="learning-objectives"></a>

## 学习目标

- 从预期收益、协方差、约束、杠杆和再平衡方案角度，形式化定义投资组合构建
- 识别可补充第 16 章回测报告的配置器专属评估指标，特别是相对基准表现、集中度、分散度和实施稳定性
- 解释等权、逆波动率及相关启发式配置器等简单基线为何依然是有力的评估基准
- 运用带收缩、现实约束和考虑换手率正则化的均值-方差优化
- 将 Kelly 仓位规模法（尤其是 fractional Kelly）理解为对数增长原则，用于将信号强度转化为仓位规模
- 构建和评估分层配置方法，使分散化结构保持稳定，而非直接求逆协方差矩阵
- 在统一研究协议下比较各配置器，同时减少配置器选择偏差和其他形式的过拟合

<a id="sections"></a>

## 各节内容

<a id="171-defining-the-allocation-problem"></a>

### 17.1 定义配置问题

本节解释了为什么好的预测结果还不是投资组合。配置需要将预期收益、风险估计和可接受的风险约束结合起来，进而形成实际权重、杠杆和再平衡方案。这一步非常关键，因为细小的建模选择都可能通过集中持仓、不稳定的仓位规模或过度换手放大微弱优势，也可能毁掉强劲优势。

<a id="172-a-portfolio-construction-workflow"></a>

### 17.2 投资组合构建工作流

本节将投资组合构建变成有文档记录的研究工作流，而不是隐藏在 notebook 代码中的优化器调用。配置器定义表、数据泄漏控制、匹配的估计窗口，以及预测与仓位设定的分离，使配置环节可审计、更易诊断。读者应关注这一节，因为它能防止投资组合设计成为新的隐性过拟合来源。

<a id="173-portfolio-evaluation-metrics"></a>

### 17.3 投资组合评估指标

本节在第 16 章的回测报告中加入区分不同配置器所需的指标：相对基准表现、集中度、分散度和实施稳定性。它解释了在比较配置器时，为什么仅凭 Sharpe 不够，以及报告为何应包括信息比率、主动份额、HHI、风险贡献和杠杆稳定性。这些指标很重要，因为配置器的质量不仅体现在总体收益上，也体现在投资组合的形态和稳定性上。

- [`01_portfolio_metrics`](01_portfolio_metrics.ipynb) — 使用 `ml4t-diagnostic` 计算已登记 ETF 配置回测的风险收益、回撤和相对基准统计指标；该程序库取代了已停止维护的 pyfolio。本 notebook 介绍每项指标无法揭示的内容、如何解读其滚动值，以及如何将结果汇总为可分享的报告。使用 etfs 数据。

<a id="174-defining-baseline-allocators"></a>

### 17.4 定义配置器基线

本节先建立稳健的基线，再转向计算量更大的优化方法。等权、逆波动率、波动率目标、分数加权、风险平价、conformal 仓位规模和 Kelly 式仓位规模，都作为有竞争力的方案进行比较，而非轻易击败的弱对手。读者应关注这一点，因为本章提出了一个重要的实践主张：如果复杂配置器无法稳定胜过这些简单规则，那么额外的估计负担便很难证明是合理的。

- [`04_kelly_criterion`](04_kelly_criterion.ipynb) — 从二元投注推导 Kelly criterion，并将其扩展到连续收益和多资产投资组合，展示持有相应的杠杆头寸需要承受什么。使用 etfs 数据。
- [`05_factor_allocation_evidence`](05_factor_allocation_evidence.ipynb) — 使用近一个世纪的 AQR 和 Fama-French 因子收益数据，分析不同收益来源之间是否互为分散工具。本 notebook 涵盖适用于数百个候选因子的文献显著性阈值、八类资产中的价值-动量相关性，以及事后选取的危机区间能够与不能够证明什么。
- [`07_conformal_position_sizing`](07_conformal_position_sizing.ipynb) — 根据每个实体的 conformal 预测区间宽度而非协方差矩阵确定仓位规模，并使用已登记的 ETF 和 CME 期货预测，与等权和分数加权规则进行比较。使用 etfs 和 cme_futures 数据。

<a id="175-mean-variance-optimization-and-the-markowitz-curse"></a>

### 17.5 均值-方差优化与 Markowitz 困境

本节介绍 MVO 这一经典但脆弱的优化框架。它说明噪声较大的预期收益和不稳定的协方差求逆为何会产生极端权重，随后解释收缩、因子结构和明确约束如何发挥正则化作用，而非只是表面修饰。这一点很重要，因为 MVO 在金融领域仍居核心地位，但本章强调应现实地使用它，而非照搬教科书。

- [`02_mean_variance_optimization`](02_mean_variance_optimization.ipynb) — 从头构建有效前沿，以及最大 Sharpe 和最小方差解；随后冻结一个窗口估计出的权重，在较后的窗口进行评分，并与三种无需预期收益估计的启发式方法比较。使用 etfs 数据。
- [`03_robust_optimization`](03_robust_optimization.ipynb) — 实现应对估计问题的两类方法：Ledoit-Wolf 收缩可改进估计，而风险平价、最小方差和最小条件回撤则通过改变目标函数来减少估计需求。使用 etfs 数据。

<a id="176-optimizing-for-stability-with-hierarchical-risk-parity"></a>

### 17.6 使用层次风险平价优化稳定性

本节介绍 HRP，将其作为优先考虑稳定性、不同于基于矩阵求逆优化的替代方法。它通过对相关资产聚类并按层次进行配置，强调分散化结构，避免了 MVO 的一些严重估计问题。读者应关注本节，因为它为一个反复出现的实践问题提供了具体且现代的答案：当协方差估计含噪、优化器不稳定代价较高时，如何构建分散化投资组合？

- [`06_hierarchical_risk_parity`](06_hierarchical_risk_parity.ipynb) — 按三个步骤（聚类、准对角化、递归二分）构建 HRP，追踪权重集中出现的原因，并通过 walk-forward 比较 shrinkage MVO 和两种启发式方法。使用 etfs 数据。

<a id="177-comparing-allocator-performance"></a>

### 17.7 比较配置器表现

要公平比较前面介绍的配置器，需要使用完全相同的输入和回测协议，并考虑各方法所消耗的自由度，同时避免反复尝试配置器、直到某个方法奏效而造成的过拟合。本节固定所有其他条件，只改变配置方法。

- [`08_library_comparison`](08_library_comparison.ipynb) — 使用同一组估计矩，通过 PyPortfolioOpt、Riskfolio-Lib 和 skfolio 拟合可比较的配置方案；检验目标相同时各解是否在求解器容差范围内一致，并在相同的后续窗口对所有冻结配置进行评分。使用 etfs 数据。
- [`09_allocator_comparison`](09_allocator_comparison.ipynb) — _运行时间约 6 分钟。_ 使用同一个 Ridge 信号比较等权、逆波动率、shrinkage MVO 和 HRP；在打开留出集前选定配置器，留出集仅用于描述该选择后续产生的表现。使用 etfs 数据。

<a id="178-deep-learning-for-portfolio-construction"></a>

### 17.8 用于投资组合构建的深度学习

端到端投资组合学习将模块化的“先预测、再优化”流程，替换为直接将特征映射到仓位，并以投资组合层面目标训练的策略。这样做的优势是，梯度会根据经过风险缩放并计入成本后的投资组合收益来调整模型；代价是预测误差、仓位规模、换手率和敞口控制会纠缠在同一个损失面上。这些配置器使用的预测流与经典方法不同，因此它们与简单启发式方法比较，而不直接与 MVO 对战。

- [`11_dl_portfolio_allocation`](11_dl_portfolio_allocation.ipynb) — 训练一个 LSTM，通过 softmax 头直接输出仅做多的权重，并使用可微 Sharpe 比率损失；再与等权和逆波动率比较。方法遵循 Zhang、Zohren 和 Roberts（2020）。使用 etfs 数据。
- [`12_vlstm_portfolio`](12_vlstm_portfolio.ipynb) — 在 LSTM 编码器前加入 TFT 风格的变量选择网络，并输出一个由波动率目标层转换为多空仓位的标量信号；换手率成本直接计入训练损失。使用 etfs 数据。
- [`13_deepm_regime_robust`](13_deepm_regime_robust.ipynb) — 实现 DeePM 框架（Wood、Roberts 和 Zohren，2026）。其 SoftMin 目标会惩罚表现最差的滚动窗口，而非平均表现；本 notebook 还将这一惩罚与不含此项惩罚、但使用相同架构训练的结果进行消融比较。使用 etfs 数据。

跨案例研究的配置器比较见第 20 章：[`20_strategy_synthesis/05_portfolio_allocation`](../20_strategy_synthesis/05_portfolio_allocation.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 17_portfolio_construction/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "17_portfolio_construction"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [协方差矩阵、估计及其失效原因](https://ml4trading.io/primer/covariance-matrices-estimation-and-why-they-break/)
- [特征值、特征向量与协方差几何](https://ml4trading.io/primer/eigenvalues-eigenvectors-and-the-geometry-of-covariance/)
- [Sharpe 比率的定义、年化与估计噪声](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [偏差与方差的权衡](https://ml4trading.io/primer/the-bias-variance-tradeoff/)
- [交易成本：价差、滑点与市场冲击](https://ml4trading.io/primer/trading-costs-spread-slippage-and-market-impact/)
- [已实现波动率、隐含波动率与波动聚集](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶**

- [CAPM、APT 与 Fama–French：从 beta 到多因子定价](https://ml4trading.io/primer/capm-apt-and-fama-french-from-beta-to-multifactor-pricing/)
- [组合配置中的协方差收缩](https://ml4trading.io/primer/covariance-shrinkage-for-portfolio-allocation/)
- [估计误差与 Markowitz 诅咒](https://ml4trading.io/primer/estimation-error-and-the-markowitz-curse/)
- [金融市场中的干扰、溢出与 SUTVA 违反](https://ml4trading.io/primer/interference-spillovers-and-sutva-violations-in-financial-markets/)
- [多资产组合的 Kelly 准则与部分 Kelly](https://ml4trading.io/primer/kelly-criterion-and-fractional-kelly-for-multi-asset-portfolios/)
- [将预测转化为持仓的组合构建](https://ml4trading.io/primer/portfolio-construction-as-the-translation-layer/)
- [正则化几何：Ridge、LASSO 与 Elastic Net 的工作原理](https://ml4trading.io/primer/regularization-geometry-how-ridge-lasso-and-elastic-net-actually-work/)

**高级**

- [Black–Litterman 与基于观点的资产配置](https://ml4trading.io/primer/black-litterman-and-views-based-allocation/)
- [因子模拟组合](https://ml4trading.io/primer/factor-mimicking-portfolios/)
- [参数不确定性下的对冲](https://ml4trading.io/primer/hedging-under-parameter-uncertainty/)
- [层次风险平价：聚类、准对角化与递归二分](https://ml4trading.io/primer/hierarchical-risk-parity-clustering-quasi-diagonalization-and-recursive-bisection/)
- [金融 PCA 的随机矩阵理论](https://ml4trading.io/primer/random-matrix-theory-for-pca-in-finance/)
- [风险贡献、风险平价与资本权重的误导](https://ml4trading.io/primer/risk-contribution-risk-parity-and-why-capital-weights-mislead/)
- [自相关及非正态收益下的 Sharpe 比率](https://ml4trading.io/primer/sharpe-ratio-under-autocorrelation-and-non-normal-returns/)
- [统计金融网络与过滤相关图](https://ml4trading.io/primer/statistical-financial-networks-and-filtered-correlation-graphs/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Adir Saly-Kaufmann et al.** (2026). [Deep Learning for Financial Time Series: A Large-Scale Benchmark of Risk-Adjusted Performance](https://doi.org/10.48550/arXiv.2603.01820).
- **Alexandre Antonov et al.** (2024). [Overcoming Markowitz's Instability with the Help of the Hierarchical Risk Parity (HRP): Theoretical Evidence](https://doi.org/10.2139/ssrn.4748151).
- **Andrew Ang and Geert Bekaert** (2002). [International Asset Allocation With Regime Shifts](https://doi.org/10.1093/rfs/15.4.1137). *Review of Financial Studies*.
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.
- **Brian Hurst** (2010). Understanding Risk Parity.
- **Clifford Asness et al.** (2017). [Contrarian Factor Timing Is Deceptively Difficult](https://doi.org/10.3905/jpm.2017.43.5.072). *Journal of Portfolio Management*.
- **Gautier Marti et al.** (2021). [A Review of Two Decades of Correlations, Hierarchies, Networks and Clustering in Financial Markets](https://doi.org/10.1007/978-3-030-65459-7_10). *Springer International Publishing*.
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **Harry Markowitz** (1952). Portfolio selection. *The journal of finance*.
- **Jacques Joubert et al.** (2024). [Enhanced Backtesting for Practitioners](https://doi.org/10.3905/jpm.2024.1.637). *The Journal of Portfolio Management*.
- **Kieran Wood et al.** (2026). [DeePM: Regime-Robust Deep Learning for Systematic Macro Portfolio Management](https://doi.org/10.48550/arXiv.2601.05975).
- **Marcos Lopez de Prado** (2016). [A Robust Estimator of the Efficient Frontier](https://doi.org/10.2139/ssrn.3469961).
- **Marcos Lopez de Prado** (2016). [Building Diversified Portfolios that Outperform Out-of-Sample](https://doi.org/10.2139/ssrn.2708678).
- **Olaf Korn et al.** (2022). [Drawdown Measures: Are They All the Same?](https://doi.org/10.3905/jpm.2022.1.346). *The Journal of Portfolio Management*.
- **Olivier Ledoit and Michael Wolf** (2003). [Improved estimation of the covariance matrix of stock returns with an application to portfolio selection](https://doi.org/10.1016/S0927-5398(03)00007-0). *Journal of Empirical Finance*.
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). Active portfolio management: A quantitative approach for providing superior returns and controlling risk. *McGraw-Hill*.
- **Ross French** (2024). [Sizing Matters: Optimal Scaling of Long and Short Exposures in Equity Portfolios](https://doi.org/10.3905/jpm.2024.1.596). *The Journal of Portfolio Management*.
- **Sébastien Maillard et al.** (2008). [On the Properties of Equally-Weighted Risk Contributions Portfolios](https://doi.org/10.2139/ssrn.1271972). *SSRN Electronic Journal*.
- **Theis Ingerslev Jensen et al.** (2024). [Machine Learning and the Implementable Efficient Frontier](https://doi.org/10.2139/ssrn.4187217).
- **Thomas Raffinot** (2016). [Hierarchical Clustering Based Asset Allocation](https://papers.ssrn.com/abstract=2840729).
- **Tom Liu and Stefan Zohren** (2023). [Multi-Factor Inception: What to Do with All of These Features?](https://doi.org/10.48550/arXiv.2307.13832).
- **Victor DeMiguel et al.** (2009). [Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?](https://doi.org/10.1093/rfs/hhm075). *The Review of Financial Studies*.
- **Vincent Tan and Stefan Zohren** (2025). [Estimation of Large Financial Covariances: A Cross-Validation Approach](https://doi.org/10.3905/jpm.2024.1.669). *The Journal of Portfolio Management*.
- **Yijie Wang et al.** (2025). [Machine Learning Meets Markowitz](https://doi.org/10.2139/ssrn.5947774).
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.
- **Zihao Zhang et al.** (2020). [Deep Learning for Portfolio Optimization](https://doi.org/10.3905/jfds.2020.1.042). *The Journal of Financial Data Science*.
