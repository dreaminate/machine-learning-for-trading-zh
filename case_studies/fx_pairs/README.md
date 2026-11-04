<a id="case-study-fx-spot-pairs"></a>

# 案例研究：外汇即期货币对

本案例研究使用 OANDA 提供的 20 个 G10 货币对日频 OHLCV 数据，检验动量和套息信号能否在全球流动性最高的市场产生可交易的超额收益。外汇市场在结构上给预测带来挑战：点差较小，交易成本较低，但横截面较小且相关性较高。日收益相关矩阵的参与率为 5.27 个有效独立投注。20 个货币对中，美元和日元各出现 7 次。

该流水线展示了如何修订研究假设：从短期动量到多周期套息，再到完整策略评估。它将信号质量、经选择校正的 Sharpe 和留出集表现与等权基准进行比较。这里要说明的是，当信号必须依据区间证据而非单点估计来评判时，严谨的评估应当如何进行。

<a id="at-a-glance"></a>

## 概览

| 属性 | 数值 |
|----------|-------|
| 资产类别 | 外汇即期货币对（G10 货币） |
| 频率 | 日频 |
| 投资范围 | 20 个主要货币对和交叉盘 |
| 历史区间 | 2005-2025 |
| 主要标签 | fwd_ret_1d |
| 交叉验证折 | 8 折（每折训练 5 年、验证 1 年） |
| 成本模型 | 实质性成本（价差 1--8 bps） |

<a id="pipeline"></a>

## 流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性分析 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | Ch6 | 日频决策时点的投资范围宽度、有效独立投注数、每个货币对的假设往返成本、各预测期的变动/成本比例、收益持续性以及已声明的滚动前推折 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | Ch7 | 1 日、5 日和 21 日前向收益 | `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet`、`labels/fwd_ret_21d.parquet` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | Ch8 | 动量、套息、波动率和均值回归特征 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | Ch9 | 滚动前推 ARIMA、HMM 和谱特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | Ch7--9 | 跨 20 个货币对进行特征/标签 IC 诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | Ch11 | 使用动量和套息信号拟合 Ridge、LASSO、ElasticNet | 训练运行和预测集记录在 `run_log/registry.db` 中；系数位于 `run_log/training/{hash}/`，评分位于 `run_log/predictions/{hash}/` |
| 梯度提升 | [`07_gbm`](07_gbm.ipynb) | Ch12 | 使用 LightGBM 检验美元因子与动量之间的非线性交互 | 训练运行和预测集；提升器、`learning_curves.parquet` 和 `fold_metrics.parquet` 位于 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | Ch12 | 在外汇特征矩阵上进行 TabM 注意力式集成 | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` |
| TCN | [`09_dl_tcn`](09_dl_tcn.ipynb) | Ch13 | 使用扩张因果卷积建模日频外汇动态 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| NLinear | [`10_dl_nlinear`](10_dl_nlinear.ipynb) | Ch13 | 检验外汇动态是否近似线性 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| LSTM | [`10a_dl_lstm`](10a_dl_lstm.ipynb) | Ch13 | `deep_learning` 菜单声明的三种架构中，LSTM 是循环架构；它向前传递的状态不同于 NLinear 的减法残差，且不是固定不变的 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 因果 DML | [`11_causal_dml`](11_causal_dml.ipynb) | Ch15 | 外汇动量会导致未来收益，还是反映了价格过度反应？ | 登记表 `causal_runs` 中的一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | -- | 跨模型 IC 比较和折稳定性诊断 | 无——读取登记表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | Ch16 | 模拟日频外汇多空策略 | 每个预测集和入场方案对应一次回测；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | Ch17 | 为较小的外汇横截面配置仓位 | 每种配置方法对应一次回测，产物布局相同 |
| 风险管理 | [`15_risk_management`](15_risk_management.ipynb) | Ch19 | 将仓位层面控制与未应用覆盖规则的基准配置进行比较 | 每种覆盖规则变体对应一次回测，产物布局相同 |
| 成本 | [`16_costs`](16_costs.ipynb) | Ch18 | 在包含控制规则的情况下，评估点差对所选基准配置的影响 | 每个成本水平对应一次回测，产物布局相同 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | Ch16-20 | 在留出区间上使用验证集选出的配置重新拟合 | 所选检查点对应一个留出预测集 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | Ch16-20 | 使用这些预测重放所选策略 | 一次留出集回测 |
| 策略分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | Ch20 | 回读验证集和留出集结果，并结合区间证据进行报告 | 登记表中的行而非文件：候选组指标位于 `cohort_metrics`，自助抽样配对比较结果位于 `backtest_paired_metrics` |

<a id="running"></a>

## 运行

使用项目环境从仓库根目录运行所有命令。将 `ML4T_DATA_PATH` 设置为数据根目录，其中 `fx/` 下应包含已合并的 OANDA 文件；详见 [`data/fx/README.md`](../../data/fx/README.md)。项目要求 Python 3.14，并通过 `uv sync` 安装。GBM notebook 在配置的 GPU 可用时使用 GPU，否则回退到 CPU。TabM、TCN 和 NLinear notebook 使用确定性的 CPU 默认配置。

执行下列命令会读取登记表及其缓存产物。Notebook 13-16 默认设置 `RUN_SWEEP=False`，因此此流程会报告已登记的结果，而不会重新运行搜索。

```bash
# 从仓库根目录运行
uv run python case_studies/fx_pairs/01_feasibility_analysis.py
uv run python case_studies/fx_pairs/02_labels.py
uv run python case_studies/fx_pairs/03_financial_features.py
uv run python case_studies/fx_pairs/04_model_based_features.py
uv run python case_studies/fx_pairs/05_evaluation.py
uv run python case_studies/fx_pairs/06_linear.py
uv run python case_studies/fx_pairs/07_gbm.py
uv run python case_studies/fx_pairs/08_tabular_dl.py
uv run python case_studies/fx_pairs/09_dl_tcn.py
uv run python case_studies/fx_pairs/10_dl_nlinear.py
uv run python case_studies/fx_pairs/10a_dl_lstm.py
uv run python case_studies/fx_pairs/11_causal_dml.py
uv run python case_studies/fx_pairs/12_model_analysis.py
uv run python case_studies/fx_pairs/13_backtest.py
uv run python case_studies/fx_pairs/14_portfolio_management.py
uv run python case_studies/fx_pairs/15_risk_management.py
uv run python case_studies/fx_pairs/16_costs.py
uv run python case_studies/fx_pairs/17_holdout_predictions.py
uv run python case_studies/fx_pairs/18_holdout_backtest.py
uv run python case_studies/fx_pairs/19_strategy_analysis.py
```

<a id="results"></a>

## 结果

本 README 说明案例研究如何构建，而不报告它得出了什么结果。这里不重复列出结果：每次重新推导案例研究时都会重建登记表，复制到文字中的数值只在下一次重建前有效。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会回读登记表，并结合区间证据报告选定配置。结果以该 notebook 及其读取的登记表为准。

若不进行训练就要查看结果，请下载已发布的 bundle，其中包含登记表及其背后的产物：

```bash
uv run python scripts/download_artifacts.py --cs fx_pairs
```

目前发布了两个 bundle，它们是彼此独立的代次，而非同一版本的修订版。当前版本是 `v3.1.0-artifacts`，上方命令会下载它。`v3.0.0-artifacts` 保存首次发布的结果。3.1 重建时重新生成了所有内容寻址哈希，因此一个 bundle 中的哈希无法在另一个 bundle 中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，每项都通过生成它的规格哈希寻址。对应产物与该文件并列，分别位于 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/`。
