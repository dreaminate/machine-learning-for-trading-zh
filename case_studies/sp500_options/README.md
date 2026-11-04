<a id="case-study-sp-500-options-straddles"></a>

# 案例研究：标普 500 期权（跨式组合）

本案例直接交易期权，而不是将期权作为股票模型的辅助信息。其核心依据是 O'Donovan 和 Yu（2024 年，*A Transaction Cost Perspective on Option Anomalies*）的主要发现：24 个广受引用的单一标的期权收益预测指标中，17 个产生了显著的未扣成本多空收益，但在标准的一个月 delta 对冲框架下，没有一个能在现实交易成本下存续。期权价差足够大，以至于在报价买卖价上入场和退出的策略要支付两次价差；对于单一标的 ATM 跨式组合，往返成本通常占权利金本身的相当大一部分。

本流程采用**持有至到期（HTM）缓解方案**作为主要建模目标，遵循 O'Donovan 和 Yu 提出的三种成本缓解策略中的第一种。每个头寸是在标普 500 成分股上建立的短仓 ATM 跨式组合，于每个 ISO 周最后一个可用交易时段开仓并持有至到期。若周五是市场假日，则改在周四开仓。每日 delta 对冲可捕捉方差风险溢价，同时期权腿的价值在到期时累积至内在价值。由于没有退出侧的期权交易，往返期权价差就变成单边入场成本。`ret_to_expiry` 标签衡量策略的单头寸收益，也是注册表中唯一的策略标签。四个旧版前瞻收益变体因其含义与 HTM 引擎不匹配，仍不纳入策略流程。股票风格的“名义本金基点”核算会将期权价差成本低估一至两个数量级。

本案例的教学重点在于方法：股票风格的“名义本金基点”成本模型在结构上与期权权利金收益不匹配。本案例提供了一个完整示例，展示如何将成本计价方式改为以权利金为基准，并将这一变化本身作为成本缓解措施，同时量化最终保留下来的收益。

<a id="at-a-glance"></a>

## 概览

| 属性 | 数值 |
|----------|-------|
| 资产类别 | 标普 500 股票期权（ATM 跨式组合） |
| 频率 | 每周最后一个可用交易时段入场，持有期间每日 delta 对冲 |
| 股票池 | 有挂牌期权的标普 500 成分股 |
| 历史区间 | 2017-2021 |
| 主要标签 | `ret_to_expiry`（HTM 卖出跨式组合，约 30 天 DTE） |
| 交叉验证折数 | 2（单窗口、扩展窗口） |
| 成本模型 | HTM 每日按市值计价，完整核算每条腿的成本（入场侧期权价差 + 每日标的对冲价差；无退出腿期权交易） |

<a id="backtest-engines"></a>

## 回测引擎

所有 `ret_to_expiry` 回测都通过**HTM 批次引擎**（`_htm_backtest.py` 中的 `_run_htm_daily_mtm`）执行。每周在最后一个可用交易时段入场、距离到期约 30 天，因此每个标的在任一时点最多有 **5 个并行批次**。每个批次包含一个卖出跨式组合和一个每日再平衡的 delta 对冲。每个批次占用的资本为 1/N_ROLL，组合损益是各批次每日按市值计价损益的加权和。共享的 `ml4t-backtest` 引擎假设每个标的只有一个头寸并持续重新配置，不会模拟头寸重叠、配对的期权腿与对冲腿，或期权权利金的每日按市值计价。

成本缓解级联（O'Donovan 和 Yu，2024 年）编码在规格字段 `strategy.signal.universe_filter` 中：`None` 表示使用完整的标普 500 ATM 跨式组合横截面；按 O'Donovan 和 Yu 的划分，这属于第 2 层。`'liquid'` 表示每次再平衡时取半价差最低五分位的子集，属于第 3 层。扫描固定采用 `'liquid'`（`setup.yaml::backtest.sweep.universe_filter`）；在第 18 章 HTM 成本级联中，`'full'` 与 `'liquid'` 的差异作为比较保留，不作为选择候选项。

<a id="pipeline"></a>

## 流程

| 阶段 | Notebook | 章节 | 描述 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 准备 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 第 6 章 | 股票池广度、往返成本相对于权利金、权利金持续性、折结构 | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | 第 7 章 | HTM 卖出跨式收益 + delta 对冲与原始前瞻收益变体 | `labels/` 中的五个 parquet——`ret_to_expiry`，以及 5 和 10 个交易日的前瞻收益及其 delta 对冲版本——每个文件均带有 `.digest.json` sidecar。交叉验证折来自 `config/setup.yaml` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | 第 8 章 | VRP、IV 曲面、偏度、期限结构和 Greeks 特征 | `features/financial.parquet` |
| 时间序列 | [`04_model_based_features`](04_model_based_features.ipynb) | 第 9 章 | 走步 GJR-GARCH 波动率 + 粒子滤波随机波动率 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 第 7–9 章 | 工程化特征集上的 IC 诊断 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 第 11 章 | 每个标签分别使用 Ridge / Lasso / Elastic Net | `run_log/registry.db` 中的训练运行和预测集；系数位于 `run_log/training/{hash}/`，得分位于 `run_log/predictions/{hash}/` |
| GBM | [`07_gbm`](07_gbm.ipynb) | 第 12 章 | 每个标签分别使用 LightGBM 回归和分类 | 训练运行和预测集；boosters、`learning_curves.parquet` 和 `feature_importance.parquet` 位于 `run_log/training/{hash}/`（本案例有自己的制品写入器，不会生成 `fold_metrics.parquet`） |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 第 12 章 | 在期权特征矩阵上使用 TabM rank-1 适配器 MLP | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` |
| 深度学习 | [`09_deep_learning`](09_deep_learning.ipynb) | 第 13 章 | 序列模型索引 notebook | 无——读取注册表 |
| LSTM | [`09a_lstm`](09a_lstm.ipynb) | 第 13 章 | 对每日期权特征进行序列门控 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| PatchTST | [`09b_patchtst`](09b_patchtst.ipynb) | 第 13 章 | 对期权动态进行多尺度分块注意力建模 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` |
| 因果 DML | [`10_causal_dml`](10_causal_dml.ipynb) | 第 15 章 | VRP 对 delta 对冲收益的处理效应 | 注册表 `causal_runs` 中的一行 |
| 模型分析 | [`11_model_analysis`](11_model_analysis.ipynb) | — | 跨模型 IC 比较和折稳定性诊断 | 无——读取注册表 |
| 回测 | [`12_backtest`](12_backtest.ipynb) | 第 16 章 | HTM 执行与多批次每日按市值计价聚合 | 每个预测集和入场方案各运行一次回测；`daily_returns.parquet`、`weights.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/`（向量化路径不会生成交易或成交记录台账） |
| 投资组合 | [`13_portfolio_management`](13_portfolio_management.ipynb) | 第 17 章 | 含保证金约束的多空跨式组合分配 | 每种资产配置方法各运行一次回测，制品布局相同 |
| 风险管理 | [`14_risk_management`](14_risk_management.ipynb) | 第 19 章 | 证明风险控制叠加的边界：期权路径拒绝目标权重叠加 | 无——比较结果留在 notebook 中 |
| 成本 | [`15_costs`](15_costs.ipynb) | 第 18 章 | 跨家族和股票池的 HTM 成本敏感性网格，以权利金百分比计 | `evaluation/htm_cost_sensitivity.parquet`，以及每个成本网格点对应的一次已登记回测；`daily_returns.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/`（网格直接在单元格内汇总，而不通过 `run_backtest()`，因此没有权重） |
| 留出期预测 | [`16_holdout_predictions`](16_holdout_predictions.ipynb) | 第 20 章 | 在留出区间内重新拟合所选配置，并使用其自身的训练身份 | 一次训练运行和一个 `split='holdout'` 预测集 |
| 留出期回测 | [`17_holdout_backtest`](17_holdout_backtest.ipynb) | 第 20 章 | 根据这些预测卖出跨式组合，使用承载配置自身的信号和配置器 | 一次 `stage='holdout'` 回测、其决策制品，以及总体 `sp500_options-holdout-ret_to_expiry` |
| 策略分析 | [`18_strategy_analysis`](18_strategy_analysis.ipynb) | 第 20 章 | 端到端策略评估，并以配对自助法完成留出期检验 | `results/strategy_assessment.json`。概览表受 `trades.parquet` 门控；向量化 HTM 回测器不会生成该文件，因此跳过概览表 |
| 附录 | [`90_ic_diagnostic`](90_ic_diagnostic.ipynb) | — | 主流程之外的信号归因深入分析 | 无——读取注册表 |

<a id="running"></a>

## 运行

在仓库根目录使用项目环境运行。该流程需要已物化的 AlgoSeek 标普 500 期权跨式组合数据，以及位于 `ML4T_DATA_PATH` 下与之匹配的标的日线数据。若缺少受许可约束的数据，加载器会直接报错。

Notebook 09a 和 09b 需要显式使用 CUDA。在 RTX 3090 上，LSTM 完整运行曾耗时约 12 分钟，PatchTST 约 67 分钟。其他 notebook 在可用时使用已存储的注册表和制品。不要用 CPU 运行替代被跳过的长耗时模型；应保留已存储制品，或记录跳过原因。

```bash
# 在仓库根目录运行
uv run python case_studies/sp500_options/01_feasibility_analysis.py
uv run python case_studies/sp500_options/02_labels.py
uv run python case_studies/sp500_options/03_financial_features.py
uv run python case_studies/sp500_options/04_model_based_features.py
uv run python case_studies/sp500_options/05_evaluation.py
uv run python case_studies/sp500_options/06_linear.py
uv run python case_studies/sp500_options/07_gbm.py
uv run python case_studies/sp500_options/08_tabular_dl.py
uv run python case_studies/sp500_options/09_deep_learning.py
uv run python case_studies/sp500_options/09a_lstm.py
uv run python case_studies/sp500_options/09b_patchtst.py
uv run python case_studies/sp500_options/10_causal_dml.py
uv run python case_studies/sp500_options/11_model_analysis.py
uv run python case_studies/sp500_options/12_backtest.py
uv run python case_studies/sp500_options/13_portfolio_management.py
uv run python case_studies/sp500_options/14_risk_management.py
uv run python case_studies/sp500_options/15_costs.py
uv run python case_studies/sp500_options/16_holdout_predictions.py
uv run python case_studies/sp500_options/17_holdout_backtest.py
uv run python case_studies/sp500_options/18_strategy_analysis.py
uv run python case_studies/sp500_options/90_ic_diagnostic.py
```

<a id="results"></a>

## 结果

本 README 说明案例研究如何构建，而不报告其发现。此处不复述结果：每次重新生成案例研究时都会重建注册表，
写入正文的数字也只在下次重建前保持正确。

[`18_strategy_analysis`](18_strategy_analysis.ipynb) 会读取注册表，并连同区间证据报告所选配置。结果以该 notebook
及其读取的注册表为准。

如需在不训练任何模型的情况下查看结果，可下载已发布的数据包，其中包含注册表及其背后的制品：

```bash
uv run python scripts/download_artifacts.py --cs sp500_options
```

目前发布了两个数据包，它们属于不同代际，而非同一代际的不同修订版。`v3.1.0-artifacts` 是当前版本，也是上述命令获取的版本。
`v3.0.0-artifacts` 保存首次发布时的结果。3.1 版重建时重新生成了所有内容寻址哈希，因此某个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，每项都由生成它的规格哈希标识。对应制品与数据库并列，
存放在 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 下。
