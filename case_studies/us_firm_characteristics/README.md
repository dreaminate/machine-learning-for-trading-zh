<a id="case-study-us-firm-characteristics"></a>

# 案例研究：美国公司特征

本案例研究使用 NASDAQ Data Link 提供的匿名化月度公司特征，检验因子投资中的经典问题：将时点会计数据滞后、生存者偏差和随时代变化的交易成本作为硬性约束后，机器学习能否优于传统的多空十分位排序策略。该数据集覆盖约 2,500 只股票（1996–2016 年）和 57 项公司特征，涉及估值、盈利能力、动量和风险，是本书中特征最丰富的基本面数据集，也最适合用于潜在因子模型。

本案例研究按月运行，为符合时点要求强制设置 6 个月的会计数据滞后，构建美元中性的等权重多空十分位投资组合，并使用随时代变化的成本网格（十进制报价制实施前价差为 15–30 个基点；2001 年之后为 5–15 个基点）。10 个交叉验证折采用 10 年训练窗口和 1 年验证窗口，是本书中交叉验证最深入的案例；按日历年划分的 2016 年留出集提供 12 个月度样本外观测值。

本案例的教学主线围绕四个需要共同回答的问题展开：在特征相同的情况下，回归标签与分类标签的选择会使 IC 变化多大；哪些模型家族能产生可信的独立信号，哪些不能；12 期留出集可以或不可以揭示信号衰减的哪些方面；以及当多空两侧集中于小市值、价差较大、特质波动率较高的股票时，按全体股票均值设定的成本网格是否低估了多空组合面临的摩擦成本。

<a id="at-a-glance"></a>

## 概览

| 属性 | 值 |
|----------|-------|
| 资产类别 | 美国股票（基本面特征，多空） |
| 频率 | 月度 |
| 股票池 | 约 2,500 只股票（股价 > $5，ADV > $1M） |
| 历史区间 | 1996-2016 |
| 主标签 | fwd_ret_1m |
| 交叉验证折数 | 10（训练 10 年，验证 1 年） |
| 成本模型 | 成本显著（每条腿 5–20 个基点，随时代变化） |

<a id="pipeline"></a>

## 流程

| 阶段 | 笔记本 | 章节 | 说明 | 写入内容 |
|-------|----------|---------|-------------|--------|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | Ch6 | 横截面宽度、相对于假设往返交易的价格变动幅度、排名持续性及滚动前推折，并对照 `config/setup.yaml` | 无 |
| 标签 | [`02_labels`](02_labels.ipynb) | Ch7 | 1 个月前瞻收益，以及缩尾回归和中位数二分分类两种变体 | `labels/prices.parquet`、`labels/fwd_ret_1m.parquet`、`labels/fwd_ret_1m_win.parquet`、`labels/fwd_class_1m.parquet`、`config/cv_config.json` |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | Ch8 | 涵盖价值、质量、动量、风险和投资类别的 57 项公司特征 | `features/financial.parquet`、`features/feature_doc.json` |
| 评估 | [`04_evaluation`](04_evaluation.ipynb) | Ch7–9 | 对特征 IC 作 HAC 调整，并在特征面板上进行 FDR 控制 | `evaluation/triage_ledger.parquet`、`evaluation/ic_timeseries.parquet` |
| 线性模型 | [`05_linear`](05_linear.ipynb) | Ch11 | 在特征矩阵上使用 Ridge、LASSO、ElasticNet 和 Logistic 基准模型 | `run_log/registry.db` 中的训练运行和预测集；系数保存在 `run_log/training/{hash}/`，分数保存在 `run_log/predictions/{hash}/` |
| 梯度提升机 | [`06_gbm`](06_gbm.ipynb) | Ch12 | 用 LightGBM 检验价值、质量和动量之间的非线性交互 | 训练运行和预测集；提升器、`learning_curves.parquet` 和 `fold_metrics.parquet` 保存在 `run_log/training/{hash}/` |
| 表格深度学习 | [`07_tabular_dl`](07_tabular_dl.ipynb) | Ch12 | 在平面特征矩阵上使用 TabM rank-1 适配器 MLP 集成 | 训练运行和预测集；检查点保存在 `run_log/training/tabular_dl/` |
| 潜在因子（索引） | [`08_latent_factors`](08_latent_factors.ipynb) | Ch14 | 下方四个潜在因子笔记本的索引 | 无——读取运行注册表 |
| IPCA | [`08a_ipca`](08a_ipca.ipynb) | Ch14 | 使用特征条件化载荷的工具变量主成分分析 | 训练运行和预测集 |
| 条件自编码器 | [`08b_conditional_autoencoder`](08b_conditional_autoencoder.ipynb) | Ch14 | 在特征面板上建模非线性条件因子暴露 | 训练运行和预测集 |
| SDF | [`08c_stochastic_discount_factor`](08c_stochastic_discount_factor.ipynb) | Ch14 | 在同一面板上使用神经网络随机贴现因子 | 训练运行和预测集 |
| 监督自编码器 | [`08d_supervised_autoencoder`](08d_supervised_autoencoder.ipynb) | Ch14 | 由收益监督的潜在因子 | 训练运行和预测集 |
| 因果 DML | [`09_causal_dml`](09_causal_dml.ipynb) | Ch15 | 在 FF5 混杂因素控制下，12 个月动量是否会导致未来收益？ | 注册表 `causal_runs` 中的一行 |
| 模型分析 | [`10_model_analysis`](10_model_analysis.ipynb) | n/a | 跨家族 IC 比较、保形覆盖率和折间稳定性诊断 | 无——读取运行注册表 |
| 回测 | [`11_backtest`](11_backtest.ipynb) | Ch16 | 对预测信号扫描中的多空十分位策略进行模拟 | 每个预测集和入场方案各运行一次回测；`daily_returns.parquet`、`weights.parquet` 和 `spec.json` 保存在 `run_log/backtest/{hash}/`（向量化路径不会生成交易或成交记录） |
| 投资组合 | [`12_portfolio_management`](12_portfolio_management.ipynb) | Ch17 | 在宽广的横截面上扫描配置器和集中度 | 每种配置方法各运行一次回测，产物布局相同 |
| 风险 | [`13_risk_management`](13_risk_management.ipynb) | Ch19 | 在月度频率下叠加头寸级和组合级风险控制 | 无——向量化路径关闭头寸控制循环，且断言组合控制列表为空，因此不会注册任何风险叠加变体 |
| 成本 | [`14_costs`](14_costs.ipynb) | Ch18 | 覆盖十进制报价制实施前后的时代相关成本网格 | 每个成本水平各运行一次回测，产物布局相同 |
| 留出集预测 | [`15_holdout_predictions`](15_holdout_predictions.ipynb) | Ch20 | 在留出窗口之前的历史数据上重新拟合所选配置 | 一次训练运行和一个预测集，二者均以推导出的留出折为键 |
| 留出集回测 | [`16_holdout_backtest`](16_holdout_backtest.ipynb) | Ch20 | 使用案例确定的仓位规模和成本假设交易留出集预测 | 在 `stage='holdout'` 阶段运行一次回测 |
| 策略分析 | [`17_strategy_analysis`](17_strategy_analysis.ipynb) | Ch20 | 使用计入不确定性的指标进行端到端策略评估 | 无——绩效报告需要向量化回测器不会生成的 `trades.parquet`，因此此阶段走无交易分支 |

<a id="running"></a>

## 运行

```bash
# 从仓库根目录运行
uv run python case_studies/us_firm_characteristics/01_feasibility_analysis.py
uv run python case_studies/us_firm_characteristics/02_labels.py
uv run python case_studies/us_firm_characteristics/03_financial_features.py
uv run python case_studies/us_firm_characteristics/04_evaluation.py
uv run python case_studies/us_firm_characteristics/05_linear.py
uv run python case_studies/us_firm_characteristics/06_gbm.py
uv run python case_studies/us_firm_characteristics/07_tabular_dl.py
uv run python case_studies/us_firm_characteristics/08a_ipca.py
uv run python case_studies/us_firm_characteristics/08b_conditional_autoencoder.py
uv run python case_studies/us_firm_characteristics/08c_stochastic_discount_factor.py
uv run python case_studies/us_firm_characteristics/08d_supervised_autoencoder.py
uv run python case_studies/us_firm_characteristics/08_latent_factors.py   # 汇总 08a–08d
uv run python case_studies/us_firm_characteristics/09_causal_dml.py
uv run python case_studies/us_firm_characteristics/10_model_analysis.py
uv run python case_studies/us_firm_characteristics/11_backtest.py
uv run python case_studies/us_firm_characteristics/12_portfolio_management.py
uv run python case_studies/us_firm_characteristics/13_risk_management.py
uv run python case_studies/us_firm_characteristics/14_costs.py
uv run python case_studies/us_firm_characteristics/15_holdout_predictions.py
uv run python case_studies/us_firm_characteristics/16_holdout_backtest.py
uv run python case_studies/us_firm_characteristics/17_strategy_analysis.py
```

<a id="results"></a>

## 结果

本 README 介绍案例研究的构建方式，而不是研究发现。此处不重复列出结果：每次重新推导案例研究时都会重建注册表，写入正文的数字只在下一次重建前保持有效。

[`17_strategy_analysis`](17_strategy_analysis.ipynb) 会重新读取注册表，并报告所选配置及其区间证据。结果以该笔记本及其读取的注册表为准。

若要在不训练任何模型的情况下查看结果，可下载已发布的数据包；其中包含注册表及其背后的产物：

```bash
uv run python scripts/download_artifacts.py --cs us_firm_characteristics
```

目前发布了两个数据包，它们属于不同代际，而非彼此的修订版。`v3.1.0-artifacts` 是当前版本，上面的命令会下载它。`v3.0.0-artifacts` 保存首次发布时的结果。3.1 版本重建时重新生成了所有内容寻址哈希，因此一个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，并使用生成它们的规格哈希作为标识。产物与注册表并列保存在 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 目录中。
