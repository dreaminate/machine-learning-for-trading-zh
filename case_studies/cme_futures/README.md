<a id="case-study-cme-futures"></a>

# 案例研究：CME 期货

本案例研究使用 Databento 提供的 CME 30 种期货产品日频数据，覆盖七个板块（股票指数、国债、能源、金属、货币、农产品和畜牧业），检验 carry 和期限结构信号在周频下能否产生可交易的 alpha。期货收益可分解为现货和展期收益两个部分；天然的板块分组会限制分散化，而固有杠杆会同时放大信号和交易摩擦。

该流程运行按 carry 排名的多空策略，周五收盘时决策、周一开盘时执行；交易 30 个经比率回溯调整构建的近月连续合约，并计入佣金、买卖价差和展期滑点。这里要讲解的是平均秩相关与实际交易表现之间的区别：组合 Sharpe 来自截面顶部的收益幅度，而非平均 IC，因此 IC 排名最佳的模型家族未必与选择规则最终采用的家族相同。留出集覆盖两年的周频决策；窗口较短，因此任何估计值的区间天然都很宽。

<a id="at-a-glance"></a>

## 概览

| 属性 | 值 |
|----------|-------|
| 资产类别 | CME 期货（30 种产品，7 个板块） |
| 频率 | 日频数据，周频决策 |
| 资产池 | 30 个近月连续合约 |
| 历史区间 | 2011–2025 |
| 主要标签 | fwd_ret_5d |
| 交叉验证折数 | 5（训练集 8 年，验证集 1 年） |
| 成本模型 | 成本较高（佣金 + 价差 + 展期滑点） |

<a id="pipeline"></a>

## 流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 每个决策日的资产池广度、各产品往返价差、价格变动与价差的比例、carry 持续性，以及声明的走步验证折 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 根据经比率回溯调整的连续数据生成 5 日和 21 日前向收益 | `labels/fwd_ret_5d.parquet`、`labels/fwd_ret_21d.parquet`，各附带一个 `.digest.json` 文件 |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 期限结构、carry、动量和展期收益特征 | `features/financial.parquet` |
| 时序模型特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 通过 statsforecast 生成扩展窗口 ARIMA 和 HMM 特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7–9 章 | 对 30 种产品和 7 个板块进行特征与标签的 IC 诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 对 carry 和动量信号使用 Ridge、LASSO、ElasticNet | 训练运行和预测集记录在 `run_log/registry.db`；系数位于 `run_log/training/{hash}/`，得分位于 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 使用 LightGBM 检验 carry 与动量的非线性交互 | 训练运行和预测集；boosters、`learning_curves.parquet` 和 `fold_metrics.parquet` 位于 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 基于扁平特征的 TabM rank-1 adapter MLP 集成 | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 在 30 种产品的日频面板上使用门控循环结构 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 潜在因子（索引） | [`10_latent_factors`](10_latent_factors.ipynb) | 第 14 章 | 下方两份潜在因子笔记本的索引 | 无——只读取注册表 |
| PCA | [`10a_pca`](10a_pca.ipynb) | 第 14 章 | 对截面特征面板进行主成分分析 | 训练运行和预测集 |
| SDF | [`10b_stochastic_discount_factor`](10b_stochastic_discount_factor.ipynb) | 第 14 章 | 在同一面板上估计随机贴现因子 | 训练运行和预测集 |
| 因果 DML | [`11_causal_dml`](11_causal_dml.ipynb) | 第 15 章 | carry 信号会导致未来收益，还是仅代理风险？ | 在注册表的 `causal_runs` 中写入一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | 第 11–15 章 | 跨模型 IC 比较和折稳定性诊断 | 无——只读取注册表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | 第 16 章 | 按 carry 排名的多空策略模拟 | 每个预测集和入场机制各运行一次回测；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | 第 17 章 | 等风险、得分加权和行业约束配置 | 每种配置方法运行一次回测，产物布局相同 |
| 风险管理 | [`15_risk_management`](15_risk_management.ipynb) | 第 19 章 | 仓位级风险覆盖（止损、移动止损、时间退出） | 每种风险覆盖变体运行一次回测，产物布局相同 |
| 成本 | [`16_costs`](16_costs.ipynb) | 第 18 章 | 佣金、价差和展期滑点影响分析 | 每个成本水平运行一次回测，产物布局相同 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | 第 20 章 | 在留出集上通过留出折重新拟合已解析主干并生成 2024–2025 年预测 | 以新身份运行一次训练，其交叉验证定义留出折；并生成一个 `split='holdout'` 预测集 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | 第 20 章 | 在留出集预测集上重放主干自身的策略规格 | 在 `stage='holdout'` 下运行一次回测，产物布局相同 |
| 策略分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | 第 20 章 | 使用考虑不确定性的指标进行端到端策略评估 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/cme_futures/cme_futures_tearsheet.html`；每次规范运行都会重建注册表的 `cohort_metrics` 和 `backtest_paired_metrics` 表，并清理先前选择留下的行 |

<a id="margin-model"></a>

## 保证金模型

每种产品的保证金根据 CME 公布的单边维持保证金率（费率发布于 `cmegroup.com`）和 2025-12-31 近月结算价计算一次，并通过 `ContractSpec.margin_pct = (initial, maintenance)` 以名义金额的比例表示；该规格位于 `data/futures/market/futures_specs.yaml`。引擎将该比例应用到每根历史 K 线的名义金额上，因此即使费率锚定在某个时点，美元保证金仍会随价格变化。CSV 未涵盖的 8 种产品（4 种股指 E-mini：ES/NQ/YM/RTY；以及 4 种能源：CL/NG/HO/RB）使用按类别划分的 SPAN 风格初始保证金近似值（初始保证金：equity_index 为 5%，energy 为 8%；表中报告维持保证金，按 CME SPAN 惯例由初始保证金除以 1.10 得出）。

这是稳定百分比近似。CME 按 scan-volume 阶梯公布维持保证金金额，并根据已实现波动率大致调整。历史 SPAN 快照（CME 的[历史保证金页面](https://www.cmegroup.com/solutions/risk-management/margin-services/historical-margins.html)可免费获取约 5 年，更早数据需通过[CME Datamine 目录 F001](https://datamine.new.cmegroup.com/catalog?category=F001)付费获取）可用于锚定各时期的比率；对 30 种流动性较好的 CME 产品而言，这对结论的边际影响虽小但并非为零。下表展示了跨越长期市场状态的若干产品，其窗口起止价格之间具有代表性的比例漂移：

| 产品 | 起始日期 | 起始价格 | 结束日期 | 结束价格 | 比率 | 锚定比例 | 按窗口起始价格推算的比例 | 漂移 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| ES | 2011-01-03 | 1,103 | 2025-12-31 | 6,942 | 6.30× | 4.54% | 28.61% | +530% |
| NQ | 2011-01-03 | 2,612 | 2025-12-31 | 25,657 | 9.82× | 4.54% | 44.64% | +882% |
| GC | 2011-01-03 | 1,978 | 2025-12-31 | 4,351 | 2.20× | 6.28% | 13.82% | +120% |
| ZN | 2011-01-03 | 100.9 | 2025-12-31 | 112.6 | 1.12× | 1.67% | 1.86% | +12% |
| CL | 2011-01-03 | 189.6 | 2025-12-31 | 57.9 | 0.31× | 7.27% | 2.22% | −69% |
| ZC | 2011-01-03 | 723.2 | 2025-12-30 | 440.5 | 0.61× | 4.43% | 2.70% | −39% |
| NG | 2011-01-03 | 221.3 | 2025-12-31 | 3.97 | 0.018× | 7.27% | 0.13% | −98% |

锚定比例在 2025-12-31 附近最接近真实值；回到 2011 年，稳定百分比近似会低估高动量股指的保证金（引擎接受了真实经纪商可能会拒绝的订单），并高估暴跌商品的保证金（引擎拒绝了真实经纪商可能会接受的订单）。其影响仅限于验证窗口 2011–2015 年部分的绝对水平，不影响跨模型家族、配置器和成本变体的相对比较。留出集（2024–2025）与比例计算使用相同时间窗口，因此该漂移不影响留出集。

账户规模：`initial_cash` 在 `config/setup.yaml` 中设为 **$10M**。这 30 种产品的合约名义金额从约 $35k（NG）到约 $22M（ZT，两年期 T-Note）不等；引擎按 `target_notional / contract_notional → integer contracts` 计算仓位。在每侧 k=5（共 10 个仓位）时，每个仓位的美元预算为现金的 5%；$10M 足以满足最紧约束（后期留出窗口 ES 的名义金额约 $347k），并允许全部 30 种产品参与。非常靠后的留出窗口（2025 年 12 月）中，NQ 峰值名义金额约 $513k，高于每仓位 $500k 的预算，这是剩余的一个整数份额脚注。

<a id="running"></a>

## 运行

```bash
# 在仓库根目录运行
uv run python case_studies/cme_futures/01_feasibility_analysis.py
uv run python case_studies/cme_futures/02_labels.py
uv run python case_studies/cme_futures/03_financial_features.py
uv run python case_studies/cme_futures/04_model_based_features.py
uv run python case_studies/cme_futures/05_evaluation.py
uv run python case_studies/cme_futures/06_linear.py
uv run python case_studies/cme_futures/07_gbm.py
uv run python case_studies/cme_futures/08_tabular_dl.py
uv run python case_studies/cme_futures/09_dl_lstm.py
uv run python case_studies/cme_futures/10a_pca.py
uv run python case_studies/cme_futures/10b_stochastic_discount_factor.py
uv run python case_studies/cme_futures/10_latent_factors.py   # 汇总 10a-10b
uv run python case_studies/cme_futures/11_causal_dml.py
uv run python case_studies/cme_futures/12_model_analysis.py
uv run python case_studies/cme_futures/13_backtest.py
uv run python case_studies/cme_futures/14_portfolio_management.py
uv run python case_studies/cme_futures/15_risk_management.py
uv run python case_studies/cme_futures/16_costs.py
uv run python case_studies/cme_futures/17_holdout_predictions.py
uv run python case_studies/cme_futures/18_holdout_backtest.py
uv run python case_studies/cme_futures/19_strategy_analysis.py
```

<a id="results"></a>

## 结果

本 README 介绍案例研究的构建方式，而非研究发现。这里不重复列出结果：每次重新生成案例研究时都会重建注册表，复制到正文中的数字只能在下一次重建之前保持正确。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会读取注册表，并报告所选配置及其区间证据。结果来自该笔记本及其读取的注册表。

若要在不训练任何模型的情况下查看结果，可下载已发布的数据包，其中包含注册表及其背后的制品：

```bash
uv run python scripts/download_artifacts.py --cs cme_futures
```

目前发布了两个数据包，它们属于不同代际，而非彼此的修订版。`v3.1.0-artifacts` 是当前版本，也是上述命令获取的版本。`v3.0.0-artifacts` 保存首次发布时的结果。3.1 版重建时重新生成了全部内容寻址哈希，因此某个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，各项都由生成它的规格哈希标识。制品与数据库并列，存放在 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 下。
