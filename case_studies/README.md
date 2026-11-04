<a id="case-studies"></a>

# 案例研究

九个案例研究贯穿第 6-20 章，将同一 ML4T 工作流程用于不同的资产类别、频率和交易约束。每个案例研究都定义标的池、构建标签与特征、训练从线性基准到深度学习的模型，并通过回测、投资组合构建、成本分析和风险管理来评估策略。

<a id="overview"></a>

## 总览

| # | 案例研究 | 资产类别 | 频率 | 标的池 | 主要标签 |
|---|------------|-------------|-----------|----------|---------------|
| 1 | [ETF](etfs/) | 多资产 ETF | 日频 | 100 只 ETF | fwd_ret_21d |
| 2 | [加密永续合约资金费率](crypto_perps_funding/) | 加密货币永续合约 | 8 小时频 | 19 个交易对 | fwd_ret_8h |
| 3 | [NASDAQ-100 微观结构](nasdaq100_microstructure/) | 美国股票（日内） | 15 分钟频 | 114 只股票 | fwd_ret_15m |
| 4 | [S&P 500 股票与期权](sp500_equity_option_analytics/) | S&P 500 股票 | 日频 | 634 只股票 | fwd_ret_5d |
| 5 | [美国公司特征](us_firm_characteristics/) | 美国股票（基本面） | 月频 | 约 2,500 只股票 | fwd_ret_1m |
| 6 | [外汇货币对](fx_pairs/) | G10 货币对 | 日频 | 20 个货币对 | fwd_ret_1d |
| 7 | [CME 期货](cme_futures/) | 跨行业期货 | 日频 | 30 个品种 | fwd_ret_5d |
| 8 | [S&P 500 期权](sp500_options/) | S&P 500 股票期权 | 日频 | S&P 500 跨式组合 | fwd_ret_dh_10d |
| 9 | [美国股票面板](us_equities_panel/) | 广泛的美国股票 | 日频 | 约 3,200 只股票 | fwd_ret_1d |

<a id="pipeline-stages"></a>

## 流水线阶段

每个案例研究都遵循相同的阶段顺序，各阶段对应本书的一个章节。不同案例的阶段*编号*不同，
因为每个市场使用的模型族阶段组合不同，但阶段顺序完全一致。阶段与章节的对应表见
**[运行 Notebook](../docs/running-notebooks.md#the-workflow)**。

并非每个案例研究都包含所有模型类型。具体的 Notebook 组合取决于数据集特征；
各案例的 README 按顺序列出其阶段及对应章节。

<a id="running-a-complete-pipeline"></a>

## 运行完整流程

从仓库根目录按顺序运行各阶段。操作方式见
**[从头到尾运行案例研究](../docs/running-notebooks.md#running-a-case-study-end-to-end)**，
具体阶段列表见各案例的 README。同一文档也介绍了缩减参数的测试运行和无界面执行。

<a id="directory-layout"></a>

## 目录结构

每个案例研究都采用以下结构：

```
case_studies/{id}/
+-- README.md                  # 数据集概况、流程表
+-- config/
|   +-- setup.yaml             # 唯一权威配置：标的池、成本、交叉验证、标签
+-- 01_feasibility_analysis.py / .ipynb       # 按编号排列的 Notebook
+-- 02_labels.py / .ipynb
+-- ...
+-- labels/                    # 生成的学习目标，由 Git 忽略
+-- features/                  # 生成的金融特征与时序特征
+-- evaluation/                # 生成的特征诊断结果
+-- benchmark/                 # 纳入版本控制的等权市场收益序列与元数据
+-- run_log/                   # 下载或生成的结果状态
|   +-- registry.db            # 结果与溯源信息的权威来源
|   +-- training/{hash}/       # 规格、系数、提升模型、检查点
|   +-- predictions/{hash}/    # 保存的预测数组
|   +-- backtest/{hash}/       # 收益、交易、权重与配置
```

策略分析 Notebook 将 `benchmark/` 作为随版本发布的输入读取。每个 parquet 包含一个标签对应的等权参考收益序列。
多数案例使用收盘到收盘收益的横截面均值；美国公司特征案例的基准使用标签的横截面均值。
配套 JSON 记录方法、覆盖范围、验证与留出窗口，以及年化汇总统计。文件按标签分别保存，
因为即使两个标签使用相同的底层参考序列，其覆盖范围也可能不同。

<a id="reproducibility"></a>

## 可复现性

- `config/setup.yaml` 定义交易设置、成本模型和评估协议
- `run_log/` 实现第 6.7 节的运行日志：每次模型运行都通过其配置哈希按内容寻址
- `run_log/registry.db` 是结果的唯一权威来源，不使用旧的结果 JSON 文件
- `scripts/download_artifacts.py` 安装已验收的运行日志与已保存产物，无需重新训练
- `scripts/create_experiment.py` 创建可写副本，用于新配置和回测

数据结构与查询 API 见 **[RUN_LOG.md](RUN_LOG.md)**。复现和实验步骤见
**[运行 Notebook](../docs/running-notebooks.md#case-study-notebooks)**。
