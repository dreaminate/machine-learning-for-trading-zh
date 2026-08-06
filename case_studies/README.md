# 案例研究

九个案例研究贯穿第 6-20 章，把同一套 ML4T 工作流应用到不同资产类别、频率和交易约束上。每个案例都会定义 universe，构建标签和特征，从线性基线到深度学习训练模型，并通过回测、组合构建、成本分析和风险管理评估策略。

> **本 release 包含什么。** 当前目录包含各章 notebook 依赖的共享 `utils/` 包，以及每个案例研究的规范 `config/setup.yaml`（universe、成本、walk-forward CV、标签）。各案例研究的 notebook 流水线、生成数据和跨案例结果会按图书顺序在后续几周发布。可以 watch 或 star 仓库跟进更新。跨案例结果将在第 20 章综合。

## 总览

| # | 案例研究 | 资产类别 | 频率 | Universe | 主标签 | 研究内容 |
|---|----------|----------|------|----------|--------|----------|
| 1 | ETFs | 多资产 ETF | 日频 | 100 ETFs | fwd_ret_21d | 跨资产动量与均值回复 |
| 2 | Crypto Perps Funding | 加密永续合约 | 8 小时 | 19 pairs | fwd_ret_8h | 永续合约资金费率套利 |
| 3 | NASDAQ-100 Microstructure | 美国股票（日内） | 15 分钟 | 114 stocks | fwd_ret_15m | 来自订单流和 LOB 的日内微观结构信号 |
| 4 | S&P 500 Equity + Options | S&P 500 股票 | 日频 | 634 stocks | fwd_ret_5d | 用隐含波动率特征增强选股 |
| 5 | US Firm Characteristics | 美国股票（基本面） | 月频 | ~2,500 stocks | fwd_ret_1m | 公司层面特征面板（规模、价值、动量、质量） |
| 6 | FX Pairs | G10 货币对 | 日频 | 20 pairs | fwd_ret_1d | 主要货币对的 carry 与动量 |
| 7 | CME Futures | 多板块期货 | 日频 | 30 products | fwd_ret_5d | 期限结构与展期收益信号 |
| 8 | S&P 500 Options | S&P 500 股票期权 | 日频 | S&P 500 straddles | fwd_ret_dh_10d | 纯期权策略（跨式、delta 对冲头寸） |
| 9 | US Equities Panel | 美国股票大面板 | 日频 | ~3,200 stocks | fwd_ret_1d | 经典因子暴露下的大横截面 |

## 流水线阶段

每个案例研究都遵循相同章节推进顺序。Notebook 按顺序编号，每个编号映射到一个章节：

| 阶段 | 章节 | 典型 Notebook | 产物 |
|-------|------|---------------|------|
| 可行性 | Ch6 | `01_feasibility_analysis` | 为规范 `config/setup.yaml` 提供标的池与成本可行性证据 |
| 标签 | Ch7 | `02_labels` | 前瞻收益、walk-forward CV 切分 |
| 特征 | Ch8 | `03_financial_features` | 动量、波动率、carry 与领域特定特征 |
| 时序特征 | Ch9 | `04_model_based_features` | 来自 walk-forward 拟合的 ARIMA、HMM、频谱特征 |
| 评估 | Ch7-Ch9 | `05_evaluation` | 特征-标签 IC 诊断 |
| 线性模型 | Ch11 | `06_linear` | Ridge、LASSO、ElasticNet 基线预测 |
| GBM | Ch12 | `07_gbm` | 带 Optuna 调参的 LightGBM 预测 |
| 表格深度学习 | Ch12 | `08_tabular_dl` | TabM 与神经网络表格模型的预测结果 |
| 深度学习 | Ch13 | `09-10_dl_*` | LSTM、TCN、TSMixer、PatchTST、N-BEATS 预测 |
| 潜在因子 | Ch14 | `*_latent_factors`, `*_pca`, `*_ipca`, `*_sdf` | PCA、IPCA、CAE、SAE、SDF 因子模型 |
| 因果推断 | Ch15 | `*_causal_dml` | Double ML 处理效应估计 |
| 回测 | Ch16 | `*_backtest` | 策略仿真结果 |
| 分析 | Ch16 | `*_backtest_analysis` | 表现归因与报告 |
| 投资组合 | Ch17 | `*_portfolio_management` | 配置方法与组合构建 |
| 成本 | Ch18 | `*_costs` | 交易成本影响分析 |
| 风险 | Ch19 | `*_risk_management` | 回撤控制、仓位限制、风险预算 |
| Synthesis | Ch20 | `*_synthesis` | 端到端策略评估 |

不是每个案例研究都有所有模型类型；确切 notebook 集合取决于数据集。每个案例研究自己的 README（随流水线发布）会记录完整表格。

## 目录结构

一个案例研究流水线发布后，会采用如下结构：

```
case_studies/{id}/
├── README.md                 # 数据集画像、流水线表格
├── config/
│   └── setup.yaml            # SSOT: universe、成本、CV、标签（当前已发布）
├── 01_feasibility_analysis.py / .ipynb       # 编号 notebook 序列
├── 02_labels.py / .ipynb
├── ...
├── data/                     # 标签和特征（gitignored，可复现）
│   ├── labels/
│   └── features/
└── run_log/                  # 模型 registry + runs（gitignored）
    └── registry.db           # 按内容寻址的单次运行产物
```

## 可复现性

- `config/setup.yaml` 定义每个案例研究的 trading setup、成本模型和评估协议，是 single source of truth。
- run log（第 6.7 节）把每次模型运行按 config hash 做内容寻址，并记录在 `run_log/registry.db` 中。
- 生成产物（`data/`、`run_log/`、`strategy/`）被 gitignore，但可通过从仓库根目录运行 notebook 序列复现。
