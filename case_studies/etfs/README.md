# 案例研究：ETF 跨资产暴露

本案例研究把 ML4T 工作流应用于 100 只交易所交易基金，覆盖股票、固定收益、商品、货币和房地产。ETF 为跨资产轮动提供了干净实验场：标准化定价、深度流动性，以及在同一再平衡节奏下覆盖广泛资产类别。

该配置是全书中成本条件最友好的设置：long-only rank-and-rebalance、月末决策、21 日 forward-return label，以及每条腿 5-15 bps 的成本模型。这一节奏天然适合全书最广的模型家族比较：linear、GBM、tabular DL、sequence DL、latent factors 和 causal DML 都在同一特征面板上训练。教学重点是 IC 与 Sharpe 之间的差距：rank correlation 最高的模型家族，不一定带来最高 portfolio Sharpe。这使 ETF 成为 Ch16-Ch20 中“组合构建调节预测质量”这一主线的规范场景。

## 一览

| 属性 | 值 |
|------|----|
| 资产类别 | 多资产 ETF |
| 频率 | 日频数据、月度决策 |
| 标的池 | 9 类资产中的 100 只 ETF |
| 样本期 | 2006-2025 |
| 主要标签 | fwd_ret_21d |
| CV 折数 | 8（训练 10 年，验证 1 年） |
| 成本模型 | 实质性成本（每条腿 5-15 bps） |

## 流水线

| 阶段 | Notebook | 章节 | 说明 |
|-------|----------|---------|-------------|
| 可行性 | [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) | Ch6 | 标的池宽度、PIT 可用性、期限-成本可行性、walk-forward 演示 |
| 标签 | [`02_labels`](02_labels.ipynb) | Ch7 | 21 日和 5 日前瞻收益，配合 walk-forward 切分 |
| 特征 | [`03_financial_features`](03_financial_features.ipynb) | Ch8 | 动量、波动率与跨资产排序特征 |
| 时序特征 | [`04_model_based_features`](04_model_based_features.ipynb) | Ch9 | 来自 walk-forward 拟合的 ARIMA、HMM 和频谱特征 |
| 评估 | [`05_evaluation`](05_evaluation.ipynb) | Ch7-Ch9 | 所有工程特征的特征-标签 IC 诊断 |
| 线性模型 | [`06_linear`](06_linear.ipynb) | Ch11 | 面向跨资产动量的 Ridge、LASSO、ElasticNet 基线 |
| GBM | [`07_gbm`](07_gbm.ipynb) | Ch12 | 用 LightGBM + Optuna 测试非线性交互 |
| 表格深度学习 | [`08_tabular_dl`](08_tabular_dl.ipynb) | Ch12 | TabM rank-1 adapter MLP 集成 |
| LSTM | [`09_dl_lstm`](09_dl_lstm.ipynb) | Ch13 | 对 ETF 序列收益窗口执行时间门控 |
| TSMixer | [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) | Ch13 | 通过时间-特征混合捕捉跨资产领先-滞后关系 |
| 潜在因子 | [`11_latent_factors`](11_latent_factors.ipynb) | Ch14 | 从 ETF 标的池中提取因子 |
| 因果 DML | [`12_causal_dml`](12_causal_dml.ipynb) | Ch15 | 检验动量是否影响未来 ETF 收益，还是仅反映混杂因素 |
| 模型分析 | [`13_model_analysis`](13_model_analysis.ipynb) | Ch11-Ch15 | 跨模型家族 IC 比较、检查点敏感性与 fold 稳定性 |
| 回测 | [`14_backtest`](14_backtest.ipynb) | Ch16 | 策略仿真，并以等权重基准作证伪检验 |
| Portfolio | [`15_portfolio_management`](15_portfolio_management.ipynb) | Ch17 | Score-weighted、risk-parity、inverse-vol、MVO、HRP 和 conformal-weighted allocation |
| Costs | [`16_costs`](16_costs.ipynb) | Ch18 | 交易成本对 momentum edge 的影响 |
| Risk | [`17_risk_management`](17_risk_management.ipynb) | Ch19 | 基于样本内 MAE 分布校准的 position-level stop-loss、trailing-stop 和 time-exit overlays |
| Strategy Analysis | [`18_strategy_analysis`](18_strategy_analysis.ipynb) | Ch20 | 结合 IC、Sharpe 和成本分析的端到端策略评估 |

## 关键结果

**信号质量**：最高 Sharpe 配置的 daily-pooled IC 为 +0.052 [+0.009, +0.095]（HAC $t=2.37$, $p=0.018$，正侧区间排除零）；pct-positive 为 56.4%，略高于随机硬币。rank-correlation prior 在验证窗口中统计上可分辨，幅度虽小但可信地非零。

**带置信区间的策略阶段表现**：跨阶段 rank-1 配置是 `deep_learning/lstm_h64`，标签为 `fwd_ret_21d`，在风险 overlay 阶段胜出（risk-parity top-20 + MAE 校准 trailing overlay `trailing_mae_p25_h20_4p3pct`）。验证 Sharpe 为 +1.21 [+0.61, +1.87]，PSR $p=0.00029$；Sharpe CI 和 PSR 都在正侧排除零。对 20-variant family cohort 做 selection-adjusted DSR（effective-rank）得到 +0.072（$p=4.1\mathrm{e}{-5}$），min_trl_periods 为 461（2016 天验证窗口约为 MinTRL 门槛的 4 倍），PBO 在 8 folds × 70 combinations 上为 0.157，显示组合洗牌 folds 上存在温和样本内过拟合，但仍处于“low”区间；跨阶段 label cohort（714 个 variants，覆盖每个 family × allocator × cost × overlay）在同一 leader 上得到 DSR_ER +0.067。

**Holdout 收口**：Validation -> holdout Sharpe 差异为 $-0.14$ [$-1.87$, $+1.53$]（$p=0.886$，置信区间极宽且跨过零；在 disjoint-window pairing 约定下，481 天 holdout 无法分辨 decay 幅度）。相对 equal-weight benchmark，holdout 期间 Sharpe 差异为 $-0.34$ [$-1.69$, $+0.81$]（$p=0.582$）；双侧检验不拒绝。Holdout EW Sharpe 为 +1.36，这一水平异常偏高，主要由 2024-2025 年广泛股票上涨驱动；跨资产轮动偏向债券和商品，因而落后于静态股票权重 universe。

**摩擦底线**：成本敏感性扫描覆盖每条腿 0 到 50 bps 的 11 个水平。最高 Sharpe 配置在整个网格中保持正值；所有配置的 median Sharpe 在现实 ETF 摩擦（≤5 bps）下仍保持为正。两个 kill gates 均通过：validation Sharpe 下界 ≥ 0，且 holdout strategy CI 未在负侧排除零。

## 运行

```bash
# 从仓库根目录执行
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
uv run python case_studies/etfs/11_latent_factors.py
uv run python case_studies/etfs/12_causal_dml.py
uv run python case_studies/etfs/13_model_analysis.py
uv run python case_studies/etfs/14_backtest.py
uv run python case_studies/etfs/15_portfolio_management.py
uv run python case_studies/etfs/16_costs.py
uv run python case_studies/etfs/17_risk_management.py
uv run python case_studies/etfs/18_strategy_analysis.py
```

## 运行日志

模型训练运行、预测和回测结果会记录在 `run_log/registry.db` 下的 content-addressed registry 中。
