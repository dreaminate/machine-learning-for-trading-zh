<a id="chapter-20-strategy-synthesis"></a>

# 第 20 章：策略综合

本章将九个案例研究按照同一套标准化流程处理（数据、特征、标签、模型、预测、投资组合、成本和风险叠加），并据此分析横截面结果所揭示的机器学习预测向交易策略转化的情况。比较单位是每个案例研究从信号到冻结留出集的完整链条，而不是 Sharpe 比率的排行榜。本章用于诊断：它会指出工作流在哪些环节放大或削弱了信号、哪些约束在不同交易场景中起决定作用，以及在哪些方面进一步迭代最可能取得成效。

<a id="learning-objectives"></a>

## 学习目标

1. 将特征筛选台账用作后续策略研究的筛查工具，认识到特征层面的存续何时能预测策略层面的存续，以及何时不能
2. 将信号质量、投资组合转化、成本后的存续和时间稳定性区分为独立的评估阶段
3. 比较不同模型家族经过完整工作流后的表现，并识别多个配置何时在测量误差范围内聚集
4. 通过区分预测质量漂移、投资组合转化漂移和结构突变，诊断验证集与留出集结果差异的不同成因
5. 在现实约束下评估策略，包括适用于相应工具的成本模型、容量上限和多重检验调整
6. 在第 6 章的迭代工作流中确定下一轮优先事项（重新设计标签、集成、特征工程、配置器研究）
7. 运用从数据与诊断、信号生成到策略构建和冻结留出集验证的从业者工作流

<a id="chapter-sections"></a>

## 章节

| #     | 标题 | 核心内容 |
|-------|-------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| 20.1 | 九个案例研究：端到端流程 | 各案例从信号到投资组合再到留出集的完整链条；适用时分析排名第一的模型簇 |
| 20.2 | 各案例研究中的设定与特征评估 | 使用 FDR 控制进行特征筛选；特征存续仅作筛查工具，不能预测策略存续 |
| 20.3 | 信号质量与预测不确定性 | IC 与稳定性指标组合（ICIR、正向折比例、检查点敏感性）；标签工程 |
| 20.4 | 从信号到策略 | 基本定律映射；决策频率/广度/胜率；模型家族排名在工作流各阶段会发生变化 |
| 20.5 | 跨案例研究的投资组合配置 | 配置器横截面比较：信号广泛时 HRP 占优；信号较弱时配置器之间的差距增大 |
| 20.6 | 交易现实：成本、容量与执行 | 按各案例假设成本计算盈亏平衡点；SP500 期权 HTM 递进分析；期权成本无法仅用名义金额的 bps 表示 |
| 20.7 | 风险叠加与不同市场状态下的稳定性 | 三种衰减机制（预测、转化、市场状态）；叠加层的效果取决于具体策略 |
| 20.8 | 因果可信度与混杂偏差 | 将 DML 估计作为脆弱性指标；采用发表标准阈值；配套证伪分析 |
| 20.9 | 局限与从业者工作流 | 约束清单；集成机会；分阶段工作流；各案例的后续步骤 |

<a id="notebooks"></a>

## Notebook 清单

| Notebook | 用途 |
|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| [`01_aggregate_synthesis`](01_aggregate_synthesis.ipynb) | 将各案例 registry 汇总为章节级 parquet 文件，并写入 `output/` |
| [`02_feature_evaluation`](02_feature_evaluation.ipynb) | 构建跨案例特征筛选漏斗（表 20.3）和特征存续与策略存续关系图 |
| [`03_signal_quality`](03_signal_quality.ipynb) | 各案例的模型家族平均 IC 表（表 20.4）；IC 与 Sharpe 散点图（图 20.2） |
| [`04_signal_to_strategy`](04_signal_to_strategy.ipynb) | 模型家族递进表（表 20.5）；基本定律诊断（图 20.3）；top-K 扫描（图 20.4） |
| [`05_portfolio_allocation`](05_portfolio_allocation.ipynb) | 配置器优胜结果（表 20.6）；最佳与最差配置器之差（表 20.7）；配置器与信号的相互作用 |
| [`06_cost_survival`](06_cost_survival.ipynb) | 盈亏平衡评分卡（表 20.8）；成本瀑布图（图 20.5）；HTM 递进分析 |
| [`07_regime_risk`](07_regime_risk.ipynb) | 验证集到留出集的衰减（图 20.6）；风险叠加影响（图 20.7） |
| [`08_recommendations`](08_recommendations.ipynb) | 工作流证据摘要（表 20.11）；各案例后续步骤台账；集成说明 |

<a id="running-the-notebooks"></a>

## 运行 Notebook

```bash
# 在仓库根目录按依赖顺序运行
uv run python 20_strategy_synthesis/01_aggregate_synthesis.py
uv run python 20_strategy_synthesis/02_feature_evaluation.py
# ... through 08_recommendations.py

# 无界面模式（不显示图形）
MPLBACKEND=Agg PLOTLY_RENDERER=json uv run python 20_strategy_synthesis/03_signal_quality.py

# 测试模式（通过 Papermill 使用缩减后的数据）
uv run pytest tests/test_chapter_notebooks.py -v -k "20_strategy_synthesis"
```

<a id="dependencies"></a>

## 依赖关系

上游依赖：`case_studies/` 下的每个案例都必须有已填充的 `run_log/registry.db`，其中包含训练、预测、回测记录，以及主标签对应的（§20.8）`causal_runs` 记录。以下 notebook 所读取的留出集切分记录，由各案例自身的 `NN_holdout_predictions` 和 `NN_holdout_backtest` 配对任务写入，而不是由本章写入；第 20 章读取结果，不生成结果。

下游依赖：无。第 20 章是整条工作流的综合收尾。

<!-- primers start -->
<a id="background-primers"></a>

## 背景知识导读

[ml4trading.io/primer](https://ml4trading.io/primer/) 从基础解释本章使用的方法。每篇可独立阅读，注册账户后可免费阅读全文。

**基础**

- [多重检验与研究者陷阱](https://ml4trading.io/primer/multiple-testing-and-the-researchers-trap/)
- [Sharpe 比率的定义、年化与估计噪声](https://ml4trading.io/primer/sharpe-ratio-definition-annualization-and-estimation-noise/)
- [信息系数](https://ml4trading.io/primer/the-information-coefficient/)

**进阶**

- [从信息系数到信息比率](https://ml4trading.io/primer/from-information-coefficient-to-information-ratio/)
- [留出表现衰减与失败模式诊断](https://ml4trading.io/primer/holdout-decay-and-failure-mode-diagnosis/)
- [执行损耗与交易成本分析](https://ml4trading.io/primer/implementation-shortfall-and-transaction-cost-analysis/)
- [适合具体交易工具的交易成本模型](https://ml4trading.io/primer/instrument-appropriate-transaction-cost-models/)
- [损失函数、误差指标及其盲点](https://ml4trading.io/primer/loss-functions-error-metrics-and-what-they-hide/)
- [因子研究中的多重检验与搜索代价](https://ml4trading.io/primer/multiple-testing-in-factor-research-the-search-tax-on-discovery/)
- [将预测转化为持仓的组合构建](https://ml4trading.io/primer/portfolio-construction-as-the-translation-layer/)
- [解读信息系数：稳定性、ICIR 与期限衰减](https://ml4trading.io/primer/reading-the-information-coefficient-stability-icir-and-horizon-decay/)
- [策略家族的 White Reality Check 与 SPA bootstrap 推断](https://ml4trading.io/primer/whites-reality-check-and-spa-bootstrap-inference-for-strategy-families/)

**高级**

- [平方根市场冲击与参与率成本模型](https://ml4trading.io/primer/square-root-market-impact-and-participation-based-cost-models/)

<!-- primers end -->

<a id="references"></a>

## 参考文献

- **Avramov, Cheng, and Metzker** (2020). [Machine Learning vs. Economic Restrictions](https://doi.org/10.2139/ssrn.3450322).
- **Bailey and López de Prado** (2014). [The Deflated Sharpe Ratio](https://doi.org/10.2139/ssrn.2460551).
- **Bryan T. Kelly and Dacheng Xiu** (2023). [Financial Machine Learning](https://doi.org/10.2139/ssrn.4501707).
- **Campbell R. Harvey and Yan Liu** (2019). [A Census of the Factor Zoo](https://doi.org/10.2139/ssrn.3341728).
- **Chernozhukov et al.** (2018). [Double/Debiased Machine Learning for Treatment and Structural Parameters](https://doi.org/10.1111/ectj.12097).
- **David H. Bailey and Marcos Lopez de Prado** (2014). [The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality](https://doi.org/10.2139/ssrn.2460551).
- **Doron Avramov et al.** (2021). [Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability](https://doi.org/10.2139/ssrn.3450322).
- **Frazzini, Israel, and Moskowitz** (2018). [Trading Costs](https://doi.org/10.2139/ssrn.3229719).
- **Grinold and Kahn** (2000). *Active Portfolio Management*. Second edition.
- **Gu, Kelly, and Xiu** (2020). [Empirical Asset Pricing via Machine Learning](https://doi.org/10.1093/rfs/hhaa009).
- **Harvey, Liu, and Zhu** (2016). [...and the Cross-Section of Expected Returns](https://doi.org/10.1093/rfs/hhv059).
- **Joachim Freyberger et al.** (2020). [Dissecting Characteristics Nonparametrically](https://doi.org/10.1093/rfs/hhz123). *The Review of Financial Studies*.
- **López de Prado** (2016). [Building Diversified Portfolios that Outperform Out-of-Sample](https://doi.org/10.3905/jpm.2016.42.4.059).
- **McLean and Pontiff** (2016). [Does Academic Research Destroy Stock Return Predictability?](https://doi.org/10.1111/jofi.12365).
- **Novy-Marx and Velikov** (2016). [A Taxonomy of Anomalies and Their Trading Costs](https://doi.org/10.1093/rfs/hhv063).
- **O'Donovan and Yu** (2025). *Transaction Costs and Cost Mitigation in Option Investment Strategies*.
- **Richard C.. Grinold and Ronald N.. Kahn** (2000). Active portfolio management: A quantitative approach for providing superior returns and controlling risk. *McGraw-Hill*.
