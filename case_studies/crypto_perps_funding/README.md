<a id="crypto-perpetuals-funding"></a>

# 加密货币永续合约资金费率

本案例研究使用 Binance 永续期货，考察一种资产类别特有的收益来源：每次 8 小时资金费率结算时多空仓位之间的转移。19 种永续合约构成了本书中最小的横截面，也带来了最高的非日内决策频率。因此，该流水线重点关注已完成 bar 的时点、官方资金费率现金流、交易成本，以及仅有两个验证折带来的不确定性。

<a id="at-a-glance"></a>

## 概览

| 属性 | 数值 |
|---|---|
| 资产类别 | 加密货币永续期货 |
| 频率 | 每 8 小时一次，与资金费率结算时点对齐 |
| 投资范围 | 19 种永续合约 |
| 历史区间 | 2020-2025 |
| 主要标签 | `fwd_ret_8h` |
| 验证设计 | 2 个折，每折训练 2 年、验证 1 年 |
| 成本模型 | maker 2 bps，taker 4 bps |

<a id="pipeline"></a>

## 流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|---|---|---|---|---|
| 可行性分析 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | Ch6 | 检查资金费率时点的投资范围广度、价格变动相对费用的大小、溢价持续性以及滚动前推折。 | 无；合约列表固定在 `setup.yaml` 中 |
| 标签 | [`02_labels`](02_labels.ipynb) | Ch7 | 构建前向收益和分类标签，不纳入结束于留出窗口的观测；折依据 `setup.yaml` 和标签时间轴推导，不在此处写入。 | `labels/` 中每个标签对应一个 parquet 文件（`fwd_ret_8h` 以及 `fwd_ret_24h`、`fwd_dir_8h`、`fwd_dir_8h_3c` 变体），并各附一个 `.digest.json` 文件 |
| 金融特征 | [`03_financial_features`](03_financial_features.ipynb) | Ch8 | 生成 39 个溢价、资金费率、动量、波动率和流动性特征。 | `features/financial.parquet` |
| 基于模型的特征 | [`04_model_based_features`](04_model_based_features.ipynb) | Ch9 | 添加 5 个按折划分、使用历史数据拟合的波动率和市场状态特征。 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | Ch7-9 | 在规范标签时钟上评估准确的 44 特征训练数据框。 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | Ch11 | 拟合完整的 Ridge、Lasso 和 ElasticNet 验证曲面。 | 训练运行和预测集记录在 `run_log/registry.db` 中；系数位于 `run_log/training/{hash}/`，评分位于 `run_log/predictions/{hash}/` |
| 梯度提升 | [`07_gbm`](07_gbm.ipynb) | Ch12 | 训练 CUDA LightGBM 网格，并保留实际提升器和预测结果。 | 训练运行和预测集；提升器、`learning_curves.parquet` 及 `fold_metrics.parquet` 位于 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | Ch12 | 在相同指纹标识的数据框上训练 TabM 检查点。 | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | Ch13 | 在 CUDA 上评估因果 60-bar 循环序列。 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| TCN | [`10_dl_tcn`](10_dl_tcn.ipynb) | Ch13 | 在相同序列约定下评估扩张因果卷积。 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 因果 DML | [`11_causal_dml`](11_causal_dml.ipynb) | Ch15 | 检验基差溢价经调整后是否具有因果解释。 | 登记表 `causal_runs` 中的一行 |
| 模型分析 | [`12_model_analysis`](12_model_analysis.ipynb) | Ch12-15 | 在同一实际验证面板上比较当前排名领先的 4 个模型系列。 | 无——读取登记表 |
| 回测 | [`13_backtest`](13_backtest.ipynb) | Ch16 | 使用已完成 bar 的价格和官方资金费率，对每个预测集进行等权回测。 | 每个预测集和入场方案对应一次回测；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` |
| 投资组合 | [`14_portfolio_management`](14_portfolio_management.ipynb) | Ch17 | 对保留项采用 6 种方式配置仓位，在较小横截面上进行时点有效的分配。 | 每个变体对应一次回测，产物布局相同 |
| 风险管理 | [`15_risk_management`](15_risk_management.ipynb) | Ch19 | 14 种提前退出仓位的方法，规则固定并在验证前校准。 | 每个变体对应一次回测，产物布局相同 |
| 成本 | [`16_costs`](16_costs.ipynb) | Ch18 | 考察保留配置能够承受多少交易摩擦：比较仅计价格变化与同时计入资金费率的盈亏平衡点；配置由风险管理阶段选出。 | 每个变体对应一次回测，产物布局相同 |
| 留出集预测 | [`17_holdout_predictions`](17_holdout_predictions.ipynb) | Ch20 | 使用留出窗口开始前结束的历史数据重新拟合选定配置，因为依据验证集选择的结果不能同时作为选择合理的证据。 | `split='holdout'` 的 `training_runs` 行和 `prediction_sets` 行各一条 |
| 留出集回测 | [`18_holdout_backtest`](18_holdout_backtest.ipynb) | Ch20 | 使用已确定的仓位配置、风险覆盖规则和成本交易留出集预测。 | `stage='holdout'` 的 `backtest_runs` 行一条 |
| 综合分析 | [`19_strategy_analysis`](19_strategy_analysis.ipynb) | Ch20 | 作出本案例研究唯一需要作出的选择，并报告该配置是从多少候选项中胜出、区间有多宽，以及校正选择过程后还剩下什么。 | 无——读取登记表 |

<a id="running"></a>

## 运行

从仓库根目录运行 notebook。Notebook 07-10 需要 CUDA；其余使用 CPU。

```bash
uv run python case_studies/crypto_perps_funding/01_feasibility_analysis.py
uv run python case_studies/crypto_perps_funding/02_labels.py
uv run python case_studies/crypto_perps_funding/03_financial_features.py
uv run python case_studies/crypto_perps_funding/04_model_based_features.py
uv run python case_studies/crypto_perps_funding/05_evaluation.py
uv run python case_studies/crypto_perps_funding/06_linear.py
uv run python case_studies/crypto_perps_funding/07_gbm.py
uv run python case_studies/crypto_perps_funding/08_tabular_dl.py
uv run python case_studies/crypto_perps_funding/09_dl_lstm.py
uv run python case_studies/crypto_perps_funding/10_dl_tcn.py
uv run python case_studies/crypto_perps_funding/11_causal_dml.py
uv run python case_studies/crypto_perps_funding/12_model_analysis.py
uv run python case_studies/crypto_perps_funding/13_backtest.py
uv run python case_studies/crypto_perps_funding/14_portfolio_management.py
uv run python case_studies/crypto_perps_funding/15_risk_management.py
uv run python case_studies/crypto_perps_funding/16_costs.py
uv run python case_studies/crypto_perps_funding/17_holdout_predictions.py
uv run python case_studies/crypto_perps_funding/18_holdout_backtest.py
uv run python case_studies/crypto_perps_funding/19_strategy_analysis.py
```

从第 12 个 notebook 之后，执行顺序很重要：只有每个模型系列都已登记预测、且每个等权基准都已存在，筛选漏斗才有效；第 17、18 个 notebook 只针对第 19 个 notebook 报告的配置打开一次留出集。

<a id="results"></a>

## 结果

本 README 说明案例研究如何构建，而不报告它得出了什么结果。这里不重复列出结果：每次重新推导案例研究时都会重建登记表，复制到文字中的数值只在下一次重建前有效。

[`19_strategy_analysis`](19_strategy_analysis.ipynb) 会回读登记表，并结合区间证据报告选定配置。结果以该 notebook 及其读取的登记表为准。

若不进行训练就要查看结果，请下载已发布的 bundle，其中包含登记表及其背后的产物：

```bash
uv run python scripts/download_artifacts.py --cs crypto_perps_funding
```

目前发布了两个 bundle，它们是彼此独立的代次，而非同一版本的修订版。当前版本是 `v3.1.0-artifacts`，上方命令会下载它。`v3.0.0-artifacts` 保存首次发布的结果。3.1 重建时重新生成了所有内容寻址哈希，因此一个 bundle 中的哈希无法在另一个 bundle 中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，每项都通过生成它的规格哈希寻址。对应产物与该文件并列，分别位于 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/`。
