<a id="chapter-19-risk-management"></a>

# 第 19 章：风险管理

本章开篇将风险管理重新定位为系统设计的一部分，而非事后报告。它解释了策略为何必须预先明确限额、升级规则和治理文档，并确保这些内容可审计、符合时点要求，之后才可部署。

<a id="learning-objectives"></a>

## 学习目标

- 使用 VaR 和 CVaR 衡量尾部风险，包括按市场状态估计，并结合流动性进行解读
- 使用回撤深度、回撤持续时间、恢复时间及其他路径依赖指标评估路径风险
- 将投资组合风险分解为市场、因子、行业、地域和宏观敞口，区分有意承担与无意承担的风险
- 设计并解读历史、假设和反向压力测试，综合检验收益、成本、波动率和相关性假设
- 仅使用决策时可用的信息，构建自适应风险控制，包括波动率目标、敞口上限和头寸层面的退出机制
- 明确熔断机制、漂移监控和治理文档，将回测策略转化为可部署的交易系统

<a id="sections"></a>

## 各节内容

<a id="191-turning-your-backtest-winner-into-a-tradable-system"></a>

### 19.1 将回测胜出策略转化为可交易系统

本节开篇将风险管理重新定位为系统设计的一部分，而非事后报告。它解释了策略为何必须预先明确限额、升级规则和治理文档，并确保这些内容可审计、符合时点要求，之后才可部署。

- [`01_var_cvar`](01_var_cvar.ipynb) — 本 notebook 演示 VaR 与 CVaR 的计算方法，包括历史模拟、参数法和 Cornish-Fisher 法，并通过回测将估计与实际损失进行验证。这些尾部风险指标构成风险预算和监管报告的基础。
- [`06_stress_testing`](06_stress_testing.ipynb) — 本 notebook 演示压力测试方法，包括重演历史危机、设定假设情景和 Monte Carlo 仿真。我们将历史危机视作市场状态范例，用来揭示策略在极端条件下的表现。

<a id="192-a-practical-risk-taxonomy-for-quant-strategies"></a>

### 19.2 量化策略的实用风险分类

本节为读者提供生产环境中可能出现问题的实用分类图。它将市场、因子、杠杆、集中度、流动性、模型和运营风险，与可观察的代理指标和控制措施对应起来，把抽象的风险类别转化为实际监控和投资组合规则。

- [`04_factor_exposure`](04_factor_exposure.ipynb) — 本 notebook 使用基于回归的方法将投资组合风险分解为因子成分。我们估计市场、规模、价值、盈利能力和投资因子的敞口，并追踪这些敞口随时间的变化。
- [`06_stress_testing`](06_stress_testing.ipynb) — 本 notebook 演示压力测试方法，包括重演历史危机、设定假设情景和 Monte Carlo 仿真。我们将历史危机视作市场状态范例，用来揭示策略在极端条件下的表现。

<a id="193-measuring-the-tail-var-and-cvar"></a>

### 19.3 衡量尾部风险：VaR 和 CVaR

本节从一般波动转向真正的下行风险。它解释了单独使用 VaR 为什么不够、损失超过阈值后 CVaR 为何能提供更多信息，以及按状态估计并考虑流动性的尾部风险比单一无条件数值更贴近现实。

- [`01_var_cvar`](01_var_cvar.ipynb) — 本 notebook 演示 VaR 与 CVaR 的计算方法，包括历史模拟、参数法和 Cornish-Fisher 法，并通过回测将估计与实际损失进行验证。这些尾部风险指标构成风险预算和监管报告的基础。

<a id="194-drawdowns-path-risk-and-time-to-recovery"></a>

### 19.4 回撤、路径风险和恢复时间

本节将重点从单次亏损转向投资者的实际体验。它讨论回撤深度、持续时间、恢复时间及其他路径风险指标，说明策略的失败不仅源于亏损，也源于其亏损方式无法为配置者和运营者所接受。

- [`01_var_cvar`](01_var_cvar.ipynb) — 本 notebook 演示 VaR 与 CVaR 的计算方法，包括历史模拟、参数法和 Cornish-Fisher 法，并通过回测将估计与实际损失进行验证。这些尾部风险指标构成风险预算和监管报告的基础。
- [`02_exit_strategies`](02_exit_strategies.ipynb) — 本 notebook 探索保护利润、限制亏损的退出策略。我们比较固定止损、移动止损、波动率调整退出和混合方法，并分析止损震荡成本，以及保护和过早退出之间的权衡。
- [`03_position_sizing_mae_mfe`](03_position_sizing_mae_mfe.ipynb) — 本 notebook 演示仓位规模确定方法，以及用于校准止损的 MAE/MFE 分析。我们实现固定比例和基于波动率的仓位规模方法，再利用交易偏移分析优化止损位置。
- [`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb) — 演示 ml4t.backtest.risk 模块，即该程序库对第 19 章风险管理概念的实现。模块提供可用于生产环境的止损规则、规则组合方式和投资组合层面的熔断机制。

<a id="195-decomposing-factor-sector-and-macro-exposures"></a>

### 19.5 分解因子、行业和宏观敞口

本节探究投资组合风险的实际来源，并展示因子、行业、地域和宏观分解如何揭示绩效究竟反映了预期敞口、意外押注，还是从未纳入原始论点的风险。

- [`04_factor_exposure`](04_factor_exposure.ipynb) — 本 notebook 使用基于回归的方法将投资组合风险分解为因子成分。我们估计市场、规模、价值、盈利能力和投资因子的敞口，并追踪这些敞口随时间的变化。
- [`05_trade_shap_diagnostics`](05_trade_shap_diagnostics.ipynb) — 本 notebook 演示 ml4t.diagnostic.evaluation 中的 TradeShapAnalyzer，它将 SHAP 解释与交易结果关联，以便系统性改进。交易层面的 SHAP 分析可以帮助回答关键的风险问题：这笔交易为什么会失败？

<a id="196-stress-testing-and-scenario-analysis"></a>

### 19.6 压力测试和情景分析

本节将风险衡量从匹配历史行情拓展到其他情景。通过重演危机、构造假设冲击矩阵并进行反向压力测试，它展示了如何在市场迫使我们实时应对之前，先行识别脆弱点。

- [`06_stress_testing`](06_stress_testing.ipynb) — 本 notebook 演示压力测试方法，包括重演历史危机、设定假设情景和 Monte Carlo 仿真。我们将历史危机视作市场状态范例，用来揭示策略在极端条件下的表现。

<a id="197-adaptive-risk-controls-without-leakage"></a>

### 19.7 不发生数据泄漏的自适应风险控制

这是本章在实盘实施方面的核心内容。本节解释波动率目标、敞口上限、收紧换手限制和头寸层面的退出机制如何适应环境变化，同时避免将未来信息带入回测。

- [`02_exit_strategies`](02_exit_strategies.ipynb) — 本 notebook 探索保护利润、限制亏损的退出策略。我们比较固定止损、移动止损、波动率调整退出和混合方法，并分析止损震荡成本，以及保护和过早退出之间的权衡。
- [`07_drift_detection`](07_drift_detection.ipynb) — 本 notebook 演示用于生产级机器学习交易系统的漂移检测方法。当实盘数据分布偏离训练数据时，模型会悄然退化。
- [`08_ml_exit_signals`](08_ml_exit_signals.ipynb) — 本 notebook 演示用于确定退出时机的双模型架构。入场模型预测高收益机会，退出模型预测不利走势。
- [`09_deep_hedging`](09_deep_hedging.ipynb) — 本 notebook 演示深度对冲（Buehler 等，2019）：神经网络学习在交易成本下使期末盈亏 CVaR 最小的对冲仓位。第 19.7 节用规则（波动率目标、市场状态上限、止损）构建自适应风险控制；本 notebook 则展示如何使用神经网络端到端优化相同的风险目标，连接了风险衡量（第 19.3 节）与学习式控制。
- [`11_systematic_risk_sweep`](11_systematic_risk_sweep.ipynb) — 演示如何通过一维扫描、二维网格搜索和根据 MAE/MFE 校准的止损，系统性优化头寸层面的退出规则（StopLoss、TakeProfit、TrailingStop）。我们不手动挑选 3 到 5 种配置，而是扫描完整参数空间，并用热图展示 Sharpe/Calmar 权衡，让数据揭示最优风险状态。

<a id="198-applying-kill-switches-and-risk-governance"></a>

### 19.8 应用熔断机制和风险治理

本节将指标和控制措施转化为机构流程。它定义失效条件、升级流程、需要重新研究的情况，以及为什么漂移检测和书面风险治理是任何希望经受真实市场检验的策略所必需的。

- [`07_drift_detection`](07_drift_detection.ipynb) — 本 notebook 演示用于生产级机器学习交易系统的漂移检测方法。当实盘数据分布偏离训练数据时，模型会悄然退化。
- [`10_ml4t_backtest_risk_demo`](10_ml4t_backtest_risk_demo.ipynb) — 演示 ml4t.backtest.risk 模块，即该程序库对第 19 章风险管理概念的实现。模块提供可用于生产环境的止损规则、规则组合方式和投资组合层面的熔断机制。

跨案例研究的附加风险控制比较见第 20 章：[`20_strategy_synthesis/07_regime_risk`](../20_strategy_synthesis/07_regime_risk.ipynb)。

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录运行
uv run python 19_risk_management/<notebook>.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "19_risk_management"
```

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [已实现波动率、隐含波动率与波动聚集](https://ml4trading.io/primer/volatility-realized-implied-and-why-it-clusters/)

**进阶**

- [相关金融时间序列的 bootstrap 方法](https://ml4trading.io/primer/bootstrap-methods-for-dependent-financial-time-series/)
- [漂移检测与触发规则设计](https://ml4trading.io/primer/drift-detection-and-trigger-design/)
- [带噪声波动率代理下的预测评估](https://ml4trading.io/primer/forecast-evaluation-with-noisy-volatility-proxies/)
- [多资产组合的 Kelly 准则与部分 Kelly](https://ml4trading.io/primer/kelly-criterion-and-fractional-kelly-for-multi-asset-portfolios/)
- [基于 OHLC 区间的波动率估计](https://ml4trading.io/primer/range-based-volatility-estimators-from-ohlc-data/)
- [系统化组合的压力测试与反向压力测试](https://ml4trading.io/primer/stress-testing-and-reverse-stress-testing-for-systematic-portfolios/)
- [结构突变诊断与距突变时间特征](https://ml4trading.io/primer/structural-break-diagnostics-and-time-since-break-features/)
- [有限样本下的尾部风险估计](https://ml4trading.io/primer/tail-risk-estimation-under-finite-samples/)
- [系统化策略的 VaR、CVaR 与预期短缺](https://ml4trading.io/primer/value-at-risk-cvar-and-expected-shortfall-for-systematic-strategies/)
- [风险控制中的波动率预测机制](https://ml4trading.io/primer/volatility-forecasting-mechanics-for-risk-control/)
- [作为特征提取器的 GARCH、EGARCH 与 HAR 波动率模型](https://ml4trading.io/primer/volatility-models-as-feature-extractors-garch-egarch-and-har/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Aaron Brixton et al.** (2022). [A Changing Stock-Bond Correlation](https://www.aqr.com/Insights/Research/Journal-Article/A-Changing-Stock-Bond-Correlation). *AQR Alternative Thinking*.
- **A. E. Whalley and P. Wilmott** (1997). [An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs](https://doi.org/10.1111/1467-9965.00034). *Mathematical Finance*.
- **Alan Moreira and Tyler Muir** (2017). [Volatility-Managed Portfolios](https://doi.org/10.1111/jofi.12513). *The Journal of Finance*.
- **Andrew Ang and Allan Timmermann** (2011). [Regime Changes and Financial Markets](https://doi.org/10.2139/ssrn.1919497).
- **Andrew J. Patton** (2011). [Volatility forecast comparison using imperfect volatility proxies](https://doi.org/10.1016/j.jeconom.2010.03.034). *Journal of Econometrics*.
- **Ashwin Alankar et al.** (2023). [Fairy Tails: Lessons from 150 Years of Drawdowns](https://doi.org/10.3905/jpm.2023.1.503). *The Journal of Portfolio Management*.
- **{Board of Governors of the Federal Reserve System** (2011). [Supervisory Guidance on Model Risk Management - SR Letter 11-7](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm).
- **Brian Hurst** (2010). Understanding Risk Parity.
- **Campbell R. Harvey et al.** (2022). [An Investor’s Guide to Crypto](https://doi.org/10.2139/ssrn.4124576).
- **Giuseppe A. Paleologo** (2025). The Elements of Quantitative Investing. *John Wiley & Sons*.
- **G. William Schwert** (1989). [Why Does Stock Market Volatility Change Over Time?](https://doi.org/10.1111/j.1540-6261.1989.tb02647.x). *The Journal of Finance*.
- **H. Buehler et al.** (2019). [Deep hedging](https://doi.org/10.1080/14697688.2019.1571683). *Quantitative Finance*.
- **Hervé Zumbach and Gilles Zumbach** (2025). [A Quantitative Approach to Historical Stress Tests](https://doi.org/10.3905/jpm.2025.1.742). *The Journal of Portfolio Management*.
- **Kent Daniel and Tobias J. Moskowitz** (2016). [Momentum crashes](https://doi.org/10.1016/j.jfineco.2015.12.002). *Journal of Financial Economics*.
- **Kevin Khang** (2022). [Toward Regime-Aware Risk Forecasts](https://doi.org/10.3905/jpm.2022.48.5.049). *The Journal of Portfolio Management*.
- **Marcos Lopez de Prado** (2018). Advances in Financial Machine Learning. *John Wiley & Sons*.
- **Michele Leonardo Bianchi et al.** (2023). [Fat and Heavy Tails in Asset Management](https://doi.org/10.3905/jpm.2023.1.501). *The Journal of Portfolio Management*.
- **Peter Reinhard Hansen and Asger Lunde** (2006). [Consistent ranking of volatility models](https://doi.org/10.1016/j.jeconom.2005.01.005). *Journal of Econometrics*.
- **R. Cont** (2001). [Empirical properties of asset returns: stylized facts and statistical issues](https://doi.org/10.1080/713665670). *Quantitative Finance*.
- **R. Douglas Martin et al.** (2024). [Minimum Downside Risk Portfolios](https://doi.org/10.3905/jpm.2024.1.642). *The Journal of Portfolio Management*.
- **R. Tyrrell Rockafellar and Stanislav Uryasev** (2000). [Optimization of conditional value-at-risk](https://doi.org/10.21314/JOR.2000.038). *The Journal of Risk*.
- **Samir Varma** (2025). [The False Promise of Drawdown Rules: New Evidence and a Better Framework](https://doi.org/10.3905/jpm.2025.1.765). *The Journal of Portfolio Management*.
- **Sid Browne et al.** (2023). [Timing and Sizing Skills of Systematic Strategies across Time and Economic Regimes](https://doi.org/10.3905/jpm.2023.1.505). *The Journal of Portfolio Management*.
- **Tim Bollerslev** (1986). [Generalized autoregressive conditional heteroskedasticity](https://doi.org/10.1016/0304-4076(86)90063-1). *Journal of Econometrics*.
- **Yizhan Shu and John M. Mulvey** (2025). [Dynamic Factor Allocation Leveraging Regime-Switching Signals](https://doi.org/10.3905/jpm.2024.1.649). *The Journal of Portfolio Management*.
