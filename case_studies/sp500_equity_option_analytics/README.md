<a id="case-study-sp-500-equity--option-analytics"></a>

# 案例研究：标普 500 股票与期权分析

本案例研究利用上市期权信息交易标普 500 股票。它将 2017 至 2021 年 633 只股票的日线数据，与隐含波动率水平、偏度、期限结构和方差风险溢价特征结合。决策依据周五收盘信息；期权特征滞后一天；交易于随后周一开盘执行。核心问题并非期权是否包含信息，而是这些信息能否经受点时特征工程、每周组合构建、成本、风险控制和市场状态变化。

<a id="at-a-glance"></a>

## 概览

| 属性 | 内容 |
|---|---|
| 资产类别 | 标普 500 股票，预测变量由期权衍生 |
| 频率 | 日频输入；每周在周五收盘时决策 |
| 历史区间 | 2017-2021 |
| 股票池 | 633 只有上市期权覆盖的股票 |
| 输入数据 | AlgoSeek 标普 500 日线数据和已物化的每日期权曲面 |
| 主要标签 | `fwd_ret_5d` |
| 评估 | 两个 walk-forward 折；10 个交易时段的隔离期；2021 年留出集 |
| 执行 | 周五收盘至周一开盘；期权特征滞后一天 |
| 成本模型 | 按配置中点计算往返 13 bps；压力测试网格为 0–50 bps |
| 留出集 | 2021 年，曾在早期谱系上观察；见下方说明 |

在当前扫描构建之前，2021 年留出集已经在一条 IPCA 谱系中被观察过；该谱系后来在重建时被取代。因此，notebook 只报告验证集证据，并将样本外有效性留待确认，而不再次使用已查看过的窗口。

<a id="pipeline"></a>

## 流程

| 阶段 | Notebook | 章节 | 内容说明 | 写入内容 |
|---|---|---:|---|--------|
| 可行性分析 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | 6 | 检验期权覆盖度、每周交易节奏，以及股票交易成本是否留有开展研究的空间。 | 无；证据保留在 notebook 中 |
| 标签 | [`02_labels`](02_labels.ipynb) | 7 | 按 walk-forward 边界构建 5 日和 10 日收益、风险调整收益及方向标签。 | `labels/fwd_ret_5d.parquet`, `labels/fwd_ret_10d.parquet`, `labels/fwd_ret_risk_adj_5d.parquet`, `labels/fwd_dir_5d.parquet`, `labels/fwd_dir_10d.parquet` |
| 金融特征 | [`03_financial_features`](03_financial_features.ipynb) | 8 | 将滞后的 IV 曲面与已实现波动率、动量和流动性特征合并。 | `features/financial.parquet` |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | 9 | 生成仅前向计算的 GJR-GARCH 波动率特征，并记录固定的单一起点特征版本。 | `features/model_based.parquet` |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | 7-9 | 在模型选择前审查覆盖度、陈旧性、日频 IC 和 HAC 不确定性。 | `evaluation/triage_ledger.parquet`, `evaluation/ic_timeseries.parquet` |
| 线性模型 | [`06_linear`](06_linear.ipynb) | 11 | 在标签面板上建立正则化线性模型和分类基准。 | `run_log/registry.db` 中的训练运行和预测集；系数位于 `run_log/training/{hash}/` 下，评分位于 `run_log/predictions/{hash}/` 下 |
| 梯度提升 | [`07_gbm`](07_gbm.ipynb) | 12 | 训练 LightGBM 配置并记录各折完整的验证预测。 | 训练运行和预测集；boosters、`learning_curves.parquet` 和 `fold_metrics.parquet` 位于 `run_log/training/{hash}/` 下 |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | 12 | 在股票与期权合并特征面板上评估 TabM 集成模型。 | 训练运行和预测集；检查点位于 `run_log/training/tabular_dl/` 下 |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | 13 | 检验循环序列结构是否能改善点时特征的效果。 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` 下 |
| PatchTST | [`10_dl_patchtst`](10_dl_patchtst.ipynb) | 13 | 检验多尺度 patch 注意力和检查点稳定性。 | 训练运行和预测集；检查点位于 `run_log/training/deep_learning/` 下 |
| 潜在因子索引 | [`11_latent_factors`](11_latent_factors.ipynb) | 14 | 比较潜在因子系列，并引导读者查看各项实现。 | 无；仅读取注册表 |
| PCA | [`11a_pca`](11a_pca.ipynb) | 14 | 在每个训练折内对持续面板数据拟合 PCA。 | 训练运行和预测集 |
| IPCA | [`11b_ipca`](11b_ipca.ipynb) | 14 | 在非平衡面板上估计特征条件因子。 | 训练运行和预测集 |
| 条件自编码器 | [`11c_conditional_autoencoder`](11c_conditional_autoencoder.ipynb) | 14 | 在不跨越折边界的前提下学习非线性条件因子暴露。 | 训练运行和预测集 |
| 随机贴现因子 | [`11d_stochastic_discount_factor`](11d_stochastic_discount_factor.ipynb) | 14 | 估计神经 SDF，并比较检查点稳定性。 | 训练运行和预测集 |
| 监督式自编码器 | [`11e_supervised_autoencoder`](11e_supervised_autoencoder.ipynb) | 14 | 学习由收益监督的潜在因子，并按检查点报告不确定性。 | 训练运行和预测集 |
| 因果 DML | [`12_causal_dml`](12_causal_dml.ipynb) | 15 | 使用 walk-forward DML 估计 `ivrv_spread` 的效应，并进行面板稳健推断。 | 注册表 `causal_runs` 中的一行 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | 11-15 | 使用带 HAC 区间的日频 IC 和特征来源信息比较覆盖完整的模型系列。 | 无；仅读取注册表 |
| 等权基准 | [`14_backtest`](14_backtest.ipynb) | 16 | 运行等权 top-k 基准，并根据覆盖度进行选择。 | 每个预测集和进场方案各运行一次回测；`daily_returns.parquet`, `weights.parquet`, `trades.parquet`, `fills.parquet`, `equity.parquet`, `portfolio_state.parquet` 和 `spec.json` 位于 `run_log/backtest/{hash}/` 下 |
| 组合配置 | [`15_portfolio_management`](15_portfolio_management.ipynb) | 17 | 在十个进入下一阶段的模型配置上测试五种备选配置器。 | 每种配置方法各运行一次回测，制品布局相同 |
| 风险 | [`16_risk_management`](16_risk_management.ipynb) | 19 | 比较 14 种预先声明的固定控制项，并报告配对收益不确定性。 | 每种叠加变体各运行一次回测，制品布局相同 |
| 成本 | [`17_costs`](17_costs.ipynb) | 18 | 在精确的 17 点成本曲面上重放风险阶段的单一最佳配置。 | 每个成本水平各运行一次回测，制品布局相同 |
| 留出集预测 | [`18_holdout_predictions`](18_holdout_predictions.ipynb) | 20 | 使用 2021 年之前的全部历史数据重拟合所选配置，并预测留出集。 | 一次训练运行和一个预测集 |
| 留出集回测 | [`19_holdout_backtest`](19_holdout_backtest.ipynb) | 20 | 对留出集预测运行所选策略，保持策略不变。 | 在 `stage='holdout'` 下运行一次回测，制品布局相同 |
| 策略评估 | [`20_strategy_analysis`](20_strategy_analysis.ipynb) | 20 | 汇总本案例研究已确立的内容，并说明留出集支持哪些主张。 | 无；仅读取注册表 |

<a id="running"></a>

## 运行

在锁定的环境中，从仓库根目录运行此流程。将 `ML4T_DATA_PATH` 设为包含
`equities/market/sp500/daily_bars.parquet` 和
`equities/market/sp500/options_surface_daily.parquet` 的目录。本仓库随附股票日线数据，路径为
`data/equities/market/sp500/daily_bars.parquet`；这些数据经 AlgoSeek 许可再分发，因此无需申请账户、密钥或许可证；若发布任何基于这些数据的内容，请注明来源为
[algoseek.com](https://algoseek.com)。期权曲面加载器会在可用时提供已物化的研究文件。数据缺失时会抛出包含获取说明的错误。

```bash
uv sync --frozen

for notebook in \
  01_feasibility_analysis 02_labels 03_financial_features 04_model_based_features \
  05_evaluation 06_linear 07_gbm 08_tabular_dl 09_dl_lstm 10_dl_patchtst \
  11a_pca 11b_ipca 11c_conditional_autoencoder \
  11d_stochastic_discount_factor 11e_supervised_autoencoder 11_latent_factors \
  12_causal_dml \
  13_model_analysis 14_backtest 15_portfolio_management 16_risk_management \
  17_costs 18_holdout_predictions 19_holdout_backtest 20_strategy_analysis
do
  uv run python "case_studies/sp500_equity_option_analytics/${notebook}.py"
done
```

在具备 CUDA 的机器上，全新生产运行需要数小时，主要耗时在深度学习和潜在因子训练。支持 CPU 执行，但速度会显著更慢。若已提供随附的注册表和制品，则会复用已完成的哈希，notebook 会报告每次缓存命中。不要静默跳过某个模型系列，也不要从不完整的基准结果开始运行后续阶段：只有所有模型预测和所有等权基准都存在时，贪心筛选流程才有效。

结果以 `run_log/registry.db` 为准，内容寻址的制品位于 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 下。不使用旧版 `results/*.json` 文件。

<a id="results"></a>

## 结果

本 README 介绍案例研究如何构建，而不是它得出了什么结果。这里不重复列出结果：每次重新推导案例研究时都会重建注册表，而写入正文的数字只在下一次重建之前保持正确。

[`20_strategy_analysis`](20_strategy_analysis.ipynb) 会回读注册表，并连同区间证据报告所选配置。结果以该 notebook 及其读取的注册表为准。

如需在不训练任何模型的情况下查看结果，可下载已发布的数据包，其中包含注册表及其相关制品：

```bash
uv run python scripts/download_artifacts.py --cs sp500_equity_option_analytics
```

目前发布了两个数据包，它们属于不同代际，而非彼此的修订版。`v3.1.0-artifacts` 是当前版本，也是上方命令获取的版本。
`v3.0.0-artifacts` 保存首次发布时的结果。3.1 重建为每个内容寻址哈希重新设键，因此一个数据包中的哈希无法在另一个数据包中解析。

<a id="run-log"></a>

## 运行日志

`run_log/registry.db` 记录每次训练运行、预测集和回测，每项都由生成它的规格哈希寻址。相关制品与其并列存放在 `run_log/training/`、`run_log/predictions/` 和 `run_log/backtest/` 下。
