<a id="case-study-us-equities-panel"></a>

# 案例研究：美股面板

本案例研究是全书范围最广的横截面股票工作流。它使用来自 NASDAQ Data Link 的日频 OHLCV 数据，覆盖约3,200只美国股票，时间跨度为1990年至2018年第一季度，用于检验单只股票上较弱的信号扩展到数千只股票后能否转化为可交易策略。其分析框架是主动管理基本定律：单只股票的优势很小，预期由横截面的广度弥补。本案例研究旨在用测得的信号质量、配对自助法置信区间和明确的留出期窗口检验这一主张。

由于股票池格外大，整个流程也格外长。流程采用16个滚动前推折（训练10年、验证1年），是所有案例研究中折数最多的；同时使用多个期限的标签，以及混合动量、均值回归、波动率、流动性、价值代理变量和滚动前推时间模型的特征面板。策略是一个日频多空 top-K 横截面排序器，按美元中性方式构建组合，并采用随时期显著变化的成本（小数报价制度实施前每边15-30 bps，实施后每边5-15 bps）。策略分析笔记本要回答的问题是：经过如此多检验后仍存在的毛信号，能否经受校正了筛选效应的重采样和2016-2018留出期检验。

<a id="at-a-glance"></a>

## 概览

| 属性 | 值 |
|----------|-------|
| 资产类别 | 美股宽基股票（NYSE/NASDAQ/AMEX） |
| 频率 | 日频 |
| 股票池 | 约3,200只股票（价格 > $5，ADV > $1M，时点数据） |
| 历史区间 | 1990-2018Q1 |
| 主要标签 | fwd_ret_1d |
| CV折数 | 16（训练10年，验证1年） |
| 成本模型 | 成本显著（每边5-30 bps，随时期变化 + 借券成本） |

<a id="pipeline"></a>

## 流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | Ch6 | 各决策日的股票池广度、成本区间、涨跌幅与成本的比例尺度、滚动前推折 | 无——证据保留在笔记本中 |
| 标签 | [`02_labels`](02_labels.ipynb) | Ch7 | 1日、5日和21日前向收益 | `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet`、`labels/fwd_ret_21d.parquet`，每个文件旁都有`.digest.json`侧车文件 |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | Ch8 | 62个横截面因子：动量、波动率、流动性、价值 | `features/financial.parquet` |
| 时序 | [`04_model_based_features`](04_model_based_features.ipynb) | Ch9 | 滚动前推Wasserstein状态距离、FFD、GARCH特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | Ch7--9 | 整个面板上的特征—标签IC诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | Ch11 | 在完整特征矩阵上运行Ridge、LASSO和ElasticNet | `run_log/registry.db`中的训练运行和预测集；系数保存在`run_log/training/{hash}/`下，得分保存在`run_log/predictions/{hash}/`下 |
| GBM | [`07_gbm`](07_gbm.ipynb) | Ch12 | 针对不同叶节点配置和损失函数运行LightGBM网格 | 训练运行和预测集；提升器模型、`learning_curves.parquet`和`fold_metrics.parquet`保存在`run_log/training/{hash}/`下 |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | Ch12 | 在横截面上使用TabM进行注意力式集成 | 训练运行和预测集；检查点保存在`run_log/training/tabular_dl/`下 |
| NLinear | [`09_dl_nlinear`](09_dl_nlinear.ipynb) | Ch13 | 使用末值归一化的简约时序基线 | 训练运行和预测集；检查点保存在`run_log/training/deep_learning/`下 |
| LSTM | [`10_dl_lstm`](10_dl_lstm.ipynb) | Ch13 | 在日收益窗口间建立序列记忆 | 训练运行和预测集；检查点保存在`run_log/training/deep_learning/`下 |
| TSMixer | [`11_dl_tsmixer`](11_dl_tsmixer.ipynb) | Ch13 | 对60日回看窗口进行时间混合和特征混合 | 训练运行和预测集；检查点保存在`run_log/training/deep_learning/`下 |
| 周频深度学习 | [`12_dl_weekly`](12_dl_weekly.ipynb) | Ch13 | 比较周频LSTM和NLinear | 训练运行和预测集；检查点保存在`run_log/training/deep_learning/`下 |
| 潜在因子 | [`13_latent_factors`](13_latent_factors.ipynb) | Ch14 | 面向宽基股票面板的PCA与IPCA索引笔记本 | 无——读取注册表 |
| PCA | [`13a_pca`](13a_pca.ipynb) | Ch14 | 从收益协方差中静态提取因子 | 训练运行和预测集 |
| IPCA | [`13b_ipca`](13b_ipca.ipynb) | Ch14 | 使用特征条件化载荷的工具变量PCA | 训练运行和预测集 |
| 因果DML | [`14_causal_dml`](14_causal_dml.ipynb) | Ch15 | 研究12-1动量对日收益的因果效应 | 在注册表的`causal_runs`中写入一行 |
| 模型分析 | [`15_model_analysis`](15_model_analysis.ipynb) | -- | 跨模型IC比较和折稳定性诊断 | 无——读取注册表 |
| 回测 | [`16_backtest`](16_backtest.ipynb) | Ch16 | 模拟日频多空top-K策略 | 每个预测集和入场方案各运行一次回测；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet`和`spec.json`保存在`run_log/backtest/{hash}/`下 |
| 投资组合 | [`17_portfolio_management`](17_portfolio_management.ipynb) | Ch17 | 对IC最高的GBM信号进行资产配置扫描 | 每种配置方法各运行一次回测，产物布局相同 |
| 风险 | [`18_risk_management`](18_risk_management.ipynb) | Ch19 | 仓位级和组合级风险覆盖规则 | 每种覆盖方案各运行一次回测，产物布局相同 |
| 成本 | [`19_costs`](19_costs.ipynb) | Ch18 | 对前三个阶段产出的策略进行成本网格扫描 | 每个成本水平各运行一次回测，产物布局相同 |
| 留出期预测 | [`20_holdout_predictions`](20_holdout_predictions.ipynb) | Ch20 | 使用留出窗口开始前的历史数据重新拟合选定配置 | 以`split='holdout'`运行一次训练并生成一个预测集 |
| 留出期回测 | [`21_holdout_backtest`](21_holdout_backtest.ipynb) | Ch20 | 按选定的配置器、覆盖规则和成本水平交易留出期预测 | 登记一次`stage='holdout'`回测，产物布局相同 |
| 策略分析 | [`22_strategy_analysis`](22_strategy_analysis.ipynb) | Ch20 | 端到端评估策略：信号、链路、留出期、归因 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/us_equities_panel/us_equities_panel_tearsheet.html` |

<a id="running"></a>

## 运行

```bash
# 从仓库根目录运行
uv run python case_studies/us_equities_panel/01_feasibility_analysis.py
uv run python case_studies/us_equities_panel/02_labels.py
uv run python case_studies/us_equities_panel/03_financial_features.py
uv run python case_studies/us_equities_panel/04_model_based_features.py
uv run python case_studies/us_equities_panel/05_evaluation.py
uv run python case_studies/us_equities_panel/06_linear.py
uv run python case_studies/us_equities_panel/07_gbm.py
uv run python case_studies/us_equities_panel/08_tabular_dl.py
uv run python case_studies/us_equities_panel/09_dl_nlinear.py
uv run python case_studies/us_equities_panel/10_dl_lstm.py
uv run python case_studies/us_equities_panel/11_dl_tsmixer.py
uv run python case_studies/us_equities_panel/12_dl_weekly.py
uv run python case_studies/us_equities_panel/13_latent_factors.py
uv run python case_studies/us_equities_panel/13a_pca.py
uv run python case_studies/us_equities_panel/13b_ipca.py
uv run python case_studies/us_equities_panel/14_causal_dml.py
uv run python case_studies/us_equities_panel/15_model_analysis.py
uv run python case_studies/us_equities_panel/16_backtest.py
uv run python case_studies/us_equities_panel/17_portfolio_management.py
uv run python case_studies/us_equities_panel/18_risk_management.py
uv run python case_studies/us_equities_panel/19_costs.py
uv run python case_studies/us_equities_panel/20_holdout_predictions.py
uv run python case_studies/us_equities_panel/21_holdout_backtest.py
uv run python case_studies/us_equities_panel/22_strategy_analysis.py
```

策略分析笔记本`22_strategy_analysis.py`会将完整诊断报告（`template="full"`）写入该案例研究被Git忽略的输出目录；读者可在本地重新生成。

<a id="results"></a>

## 结果

本文档介绍案例研究的构建方式，不汇报其研究发现。这里不复述结果：每次重新生成案例研究时都会重建注册表，复制到正文中的数字只在下一次重建前有效。

[`22_strategy_analysis`](22_strategy_analysis.ipynb)会重新读取注册表，并报告选定配置及其区间证据。结果以该笔记本和它读取的注册表为准。

如需在不训练任何模型的情况下查看结果，请下载已发布的数据包；其中包含注册表及其对应的产物：

```bash
uv run python scripts/download_artifacts.py --cs us_equities_panel
```

目前发布了两个数据包，它们是两个独立版本，而不是同一版本的修订。`v3.1.0-artifacts`是当前版本，也是上方命令下载的版本。`v3.0.0-artifacts`保存最初发布的结果。3.1版重建时，所有内容寻址哈希都重新生成；一个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db`记录每次训练运行、预测集和回测，每项都由生成它的规格哈希标识。对应产物保存在同级的`run_log/training/`、`run_log/predictions/`和`run_log/backtest/`目录中。
