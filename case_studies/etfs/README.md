<a id="case-study-etf-cross-asset-exposures"></a>

# 案例研究：ETF 跨资产敞口

本案例研究将 ML4T 工作流应用于 100 只交易所交易基金，覆盖股票、固定收益、商品、货币和房地产。ETF 为跨资产轮动提供了理想的研究环境：定价标准化、流动性深厚，并能以统一的再平衡频率覆盖广泛资产类别。

本案例采用全书中成本最有利的配置——只做多、按排名排序并再平衡，每月月底依据 21 日前向收益标签作出决策，每条交易腿的成本模型为 5–15 bps。这样的频率使其自然成为全书比较最广泛模型家族的研究环境：线性模型、GBM、表格深度学习、序列深度学习、潜在因子和因果 DML 都使用同一特征面板训练。本案例要说明的是 IC 与 Sharpe 之间的差异：按秩相关排名最好的模型家族，未必按交易 Sharpe 排名最好；投资组合构建则决定哪个预测集能在跨阶段 Sharpe 比较中胜出。因此，ETF 案例承载了第 16–20 章贯穿始终的主题：“投资组合构建会中介预测质量”。

<a id="at-a-glance"></a>

## 概览

| 属性 | 值 |
|----------|-------|
| 资产类别 | 多资产 ETF |
| 频率 | 日度数据，月度决策 |
| 标的范围 | 100 只 ETF，分属 9 个类别 |
| 历史区间 | 2006–2025 |
| 主标签 | fwd_ret_21d |
| 交叉验证折数 | 8（训练 10 年，验证 1 年） |
| 成本模型 | 不可忽略（每条交易腿 5–15 bps） |

<a id="pipeline"></a>

## 流水线

| 阶段 | Notebook | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 标的范围广度、时点资格、相对于成本的价格变动幅度、标的持续性、滚动前推演示 | `eligibility.csv` |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | 21 日和 5 日前向收益；在标签终点封存。折由 `setup.yaml` 和标签时间线推导，不在此处写入 | `labels/fwd_ret_21d.parquet`、`labels/fwd_ret_5d.parquet`（各自带有 `.digest.json` 旁文件） |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | 动量、波动率和跨资产排序特征 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 通过滚动前推拟合生成 ARIMA、HMM 和谱特征 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7–9 章 | 对所有工程化特征进行特征—标签 IC 诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 用于跨资产动量的 Ridge、LASSO、ElasticNet 基线 | 训练运行和预测集保存在 `run_log/registry.db`；系数位于 `run_log/training/{hash}/`，评分位于 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 使用 Optuna 测试非线性交互的 LightGBM | 训练运行和预测集；booster、`learning_curves.parquet`、`fold_metrics.parquet` 位于 `run_log/training/{hash}/` |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | TabM rank-1 adapter MLP 集成 | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 第 13 章 | 对 ETF 顺序收益窗口进行时序门控 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| TSMixer | [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) | 第 13 章 | 通过时间—特征混合捕捉跨资产领先—滞后模式 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| NLinear | [`10a_dl_nlinear`](10a_dl_nlinear.ipynb) | 第 13 章 | 仍可称为序列模型的最小结构：没有门控、循环结构或混合层，因此它是上述两个模型需要超越的基线 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 潜在因子（索引） | [`11_latent_factors`](11_latent_factors.ipynb) | 第 14 章 | 索引下方五个潜在因子 Notebook，并打印其注册的最佳 IC | 无——只读取注册表 |
| PCA | [`11a_pca`](11a_pca.ipynb) | 第 14 章 | 将主成分用作本系列具有持久 ID 的基线 | 训练运行和预测集 |
| IPCA | [`11b_ipca`](11b_ipca.ipynb) | 第 14 章 | 使用特征载荷估计因子的特征增强 PCA | 训练运行和预测集 |
| 条件自编码器 | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 第 14 章 | 与因子联合估计非线性 beta 函数 | 训练运行和预测集 |
| SDF | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 第 14 章 | 随机贴现因子：估计用于为横截面定价的因子 | 训练运行和预测集 |
| 监督式自编码器 | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 第 14 章 | 根据收益标签而非重构目标训练的自编码器 | 训练运行和预测集 |
| 因果 DML | [`12_causal_dml`](12_causal_dml.ipynb) | 第 15 章 | 动量是否导致未来 ETF 收益，还是反映了混杂因素？ | 注册表 `causal_runs` 中的一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | 第 11–15 章 | 跨模型族 IC 比较、检查点敏感性、折稳定性 | 无——只读取注册表 |
| 回测 | [`14_backtest`](14_backtest.ipynb) | 第 16 章 | 与等权基准进行证伪比较的策略模拟 | 每个预测集和入场方案各一条回测运行；`daily_returns.parquet`、`weights.parquet`、`trades.parquet`、`fills.parquet`、`equity.parquet`、`portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` |
| 投资组合 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 第 17 章 | 分数加权、风险平价、波动率倒数、MVO、HRP 和共形加权配置 | 每种配置方法各一条回测运行，产物布局相同 |
| 风险 | [`16_risk_management`](16_risk_management.ipynb) | 第 19 章 | 根据样本内 MAE 分布校准的持仓级止损、移动止损和时间退出叠加 | 每种叠加变体各一条回测运行，产物布局相同 |
| 成本 | [`17_costs`](17_costs.ipynb) | 第 18 章 | 交易成本对动量优势的影响 | 每个成本水平各一条回测运行，产物布局相同 |
| 留出集预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 第 20 章 | 使用留出窗口之前的历史数据重新拟合选定配置 | 在 `split='holdout'` 下写入一行 `training_runs` 和一行 `prediction_sets` |
| 留出集回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 第 20 章 | 使用已确定的仓位规模、叠加方式和成本交易留出集预测 | 在 `stage='holdout'` 下写入一行 `backtest_runs` |
| 策略分析 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 第 20 章 | 结合 IC、Sharpe 和成本分析进行端到端策略评估 | `results/strategy_assessment.json`、`20_strategy_synthesis/output/etfs/etfs_tearsheet.html`；不写入注册表 |

<a id="running"></a>

## 运行

```bash
# 在仓库根目录运行
uv run python case_studies/etfs/01_feasibility_analysis.py
uv run python case_studies/etfs/02_labels.py
uv run python case_studies/etfs/03_financial_features.py
uv run python case_studies/etfs/04_model_based_features.py
uv run python case_studies/etfs/05_evaluation.py
uv run python case_studies/etfs/06_linear.py
uv run python case_studies/etfs/07_gbm.py
uv run python case_studies/etfs/08_tabular_dl.py
uv run python case_studies/etfs/09_dl_lstm.py
uv run python case_studies/etfs/10_dl_tsmixer.py
uv run python case_studies/etfs/10a_dl_nlinear.py
uv run python case_studies/etfs/11a_pca.py
uv run python case_studies/etfs/11b_ipca.py
uv run python case_studies/etfs/11c_conditional_autoencoder.py
uv run python case_studies/etfs/11d_stochastic_discount_factor.py
uv run python case_studies/etfs/11e_supervised_autoencoder.py
uv run python case_studies/etfs/11_latent_factors.py   # 汇总 11a-11e
uv run python case_studies/etfs/12_causal_dml.py
uv run python case_studies/etfs/13_model_analysis.py
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_risk_management.py
uv run python case_studies/etfs/17_costs.py
uv run python case_studies/etfs/18_holdout_predictions.py
uv run python case_studies/etfs/19_holdout_backtest.py
uv run python case_studies/etfs/20_strategy_analysis.py
```

<a id="results"></a>

## 结果

本 README 说明案例研究如何构建，而非研究发现了什么。这里不重复报告结果：案例研究每次重新推导时都会重建注册表，复制到正文中的数字只能在下一次重建前保持正确。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会重新读取注册表，并报告选定配置及其区间证据。结果应以该 Notebook 及其读取的注册表为准。

如需在不重新训练的情况下查看结果，可下载包含注册表及相关产物的已发布数据包：

```bash
uv run python scripts/download_artifacts.py --cs etfs
```

已发布两个数据包，它们属于不同代际，而非同一版本的修订版。当前版本为 `v3.1.0-artifacts`，上方命令下载的也是它。`v3.0.0-artifacts` 保存首次发布时的结果。3.1 重建时重新生成了所有内容寻址哈希，因此一个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，每项都由生成它的配置说明哈希寻址。相关产物分别保存在其旁边的 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录中。
