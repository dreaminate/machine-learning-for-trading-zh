<a id="case-study-nasdaq-100-microstructure"></a>

# 案例研究：NASDAQ-100 微观结构

本案例研究使用基于 AlgoSeek TAQ 构建的 15 分钟 bar，覆盖 115 只 NASDAQ-100 成分股，检验微观结构信号——订单流、报价陈旧度和相对价差——能否产生可交易的日内 alpha。这是本书频率最高的案例，重点考察主导性成本下限对全股票池原始信号的影响，以及两项审慎调整——成本可行股票池筛选和集成模型选择——能发挥什么作用。其迭代过程就是本案例的核心：诊断成本问题、筛选股票池，并将模型选择视为不确定性下的估计问题。

<a id="at-a-glance"></a>

## 概览

| 属性 | 数值 |
|----------|-------|
| 资产类别 | 美股（NASDAQ-100） |
| 频率 | 15 分钟 bar |
| 股票池 | 115 只股票 |
| 历史区间 | 2020—2021 |
| 主要标签 | fwd_ret_15m |
| 交叉验证折数 | 2（训练 6 个月，验证 6 个月） |
| 成本模型 | per_share_plus_spread（$0.0035/股 + 实测半价差；摩擦成本下限 5 个基点） |

<a id="pipeline"></a>

## 流水线

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性分析 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 测量逐标的往返交易成本、各期限的市场广度及价格变动对成本的覆盖能力、收益持续性，并提供前向滚动示例 | `liquidity_profile.parquet` |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 15 分钟、5 分钟和 60 分钟向前收益 | `labels/` 中每个标签各一份 parquet（`fwd_ret_15m`，以及 `fwd_ret_5m`、`fwd_ret_60m`、`fwd_dir_15m` 变体） |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 订单流、价差、波动率和微观结构特征 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 日内模式的前向滚动时序特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7—9 章 | 66 项金融及时间特征的特征—标签 IC 诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 使用本书最丰富特征空间的 Ridge 基线模型 | 训练运行和预测集存于 `run_log/registry.db`；系数位于 `run_log/training/{hash}/`，得分位于 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 在 15 分钟频率下使用 1300 万以上训练样本训练 LightGBM | 训练运行和预测集；boosters、`learning_curves.parquet` 和 `fold_metrics.parquet` 位于 `run_log/training/{hash}/` |
| NLinear | [`08_dl_nlinear`](08_dl_nlinear.ipynb) | 第 13 章 | 针对日内微观结构信号的简约时序基线 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 捕捉短暂订单流和价差动态的循环记忆 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| TCN | [`10_dl_tcn`](10_dl_tcn.ipynb) | 第 13 章 | 用扩张因果卷积建模日内时序模式 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| PatchTST | [`11_dl_patchtst`](11_dl_patchtst.ipynb) | 第 13 章 | 针对分钟 bar 序列的多尺度 patch 注意力 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 因果 DML | [`12_causal_dml`](12_causal_dml.ipynb) | 第 15 章 | 带符号成交量是否共同导致未来 15 分钟收益？ | 注册表 `causal_runs` 中的一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | -- | 跨模型 IC 比较和折间稳定性诊断 | 不写入——仅读取注册表 |
| 回测 | [`14_backtest`](14_backtest.ipynb) | 第 16 章 | 用于展示成本导致策略失效的策略模拟 | 每组预测和入场方案各运行一条回测；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` |
| 组合配置 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 第 17 章 | 美元中性日内约束下的资产配置方法 | 每种配置方法运行一条回测，产物布局相同 |
| 风险管理 | [`16_risk_management`](16_risk_management.ipynb) | 第 19 章 | 日内风险控制和头寸级退出规则 | 每种风险覆盖变体运行一条回测，产物布局相同 |
| 成本 | [`17_costs`](17_costs.ipynb) | 第 18 章 | 核心成本分析：对成本前任一阶段的领先回测分解价差、冲击和佣金 | 每个成本水平运行一条回测，产物布局相同 |
| 留出预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 第 20 章 | 使用截至 2021-07-01 前一个标签缓冲期结束的历史数据重新拟合所选配置，并生成覆盖留出窗口的预测 | 一次训练运行；一组 `split='holdout'` 的预测 |
| 留出回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 第 20 章 | 使用案例研究最终确定的头寸规模和风险覆盖，对这些预测执行一次交易 | 一条 `stage='holdout'` 回测 |
| 策略分析 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 第 20 章 | 端到端策略评估，包括 IC、Sharpe 和成本分析 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/nasdaq100_microstructure/nasdaq100_microstructure_tearsheet.html` |

<a id="running"></a>

## 运行

```bash
# 在仓库根目录执行
uv run python case_studies/nasdaq100_microstructure/01_feasibility_analysis.py
uv run python case_studies/nasdaq100_microstructure/02_labels.py
uv run python case_studies/nasdaq100_microstructure/03_financial_features.py
uv run python case_studies/nasdaq100_microstructure/04_model_based_features.py
uv run python case_studies/nasdaq100_microstructure/05_evaluation.py
uv run python case_studies/nasdaq100_microstructure/06_linear.py
uv run python case_studies/nasdaq100_microstructure/07_gbm.py
uv run python case_studies/nasdaq100_microstructure/08_dl_nlinear.py
uv run python case_studies/nasdaq100_microstructure/09_dl_lstm.py
uv run python case_studies/nasdaq100_microstructure/10_dl_tcn.py
uv run python case_studies/nasdaq100_microstructure/11_dl_patchtst.py
uv run python case_studies/nasdaq100_microstructure/12_causal_dml.py
uv run python case_studies/nasdaq100_microstructure/13_model_analysis.py
uv run python case_studies/nasdaq100_microstructure/14_backtest.py
uv run python case_studies/nasdaq100_microstructure/15_portfolio_management.py
uv run python case_studies/nasdaq100_microstructure/16_risk_management.py
uv run python case_studies/nasdaq100_microstructure/17_costs.py
uv run python case_studies/nasdaq100_microstructure/18_holdout_predictions.py
uv run python case_studies/nasdaq100_microstructure/19_holdout_backtest.py
uv run python case_studies/nasdaq100_microstructure/20_strategy_analysis.py
```

<a id="results"></a>

## 结果

本 README 介绍案例研究的构建方式，而非研究发现。此处不重复列出结果：每次重新派生案例研究时都会重建注册表，
写入正文的数值也只在下次重建前保持有效。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会重新读取注册表，并连同区间证据报告所选配置。结果以该笔记本及其读取的注册表为准。

若要查看结果但不训练任何模型，可下载包含注册表及相关产物的已发布数据包：

```bash
uv run python scripts/download_artifacts.py --cs nasdaq100_microstructure
```

已发布两个数据包，它们是不同的生成版本，而非彼此的修订版。当前版本是 `v3.1.0-artifacts`，上方命令会下载该版本。
`v3.0.0-artifacts` 保存首次发布时的结果。3.1 版重建时重新生成了所有内容寻址哈希，因此一个数据包中的哈希无法在另一个包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，并以生成它们的规格哈希作为索引。
相关产物保存在同级目录下的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 中。
