# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 面板特征：成对关系与截面变换
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍面板层面的时序特征，包括成对关系（协整、Kalman 对冲比率、O-U
# 半衰期）和截面变换（排名、相对特征、标的池聚合）。
#
# 面板特征之所以重要，是因为单独计算的波动率、动量、状态概率等时序特征，放入截面
# 语境后往往更有信息量。例如，25% 的条件波动率对公用事业股与生物科技股含义不同。
#
# **学习目标**：
# - 对时序特征进行截面排名，用于相对配置
# - 计算相对于行业和市场的时序特征
# - 使用 Engle-Granger 与 Johansen 方法检验协整
# - 使用 Kalman Filter 估计动态对冲比率
# - 计算 Ornstein-Uhlenbeck 半衰期，衡量均值回归速度
#
# **教材对应章节**：第 9 章第 9.6 节（截面与面板特征）
#
# **前置内容**：`04_kalman_filter` 中的 Kalman Filter 机制，以及
# `11_hmm_regimes` 中用于标的池聚合的市场状态特征。

# %%
"""面板特征：对多资产时序特征进行成对关系与截面变换。"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

# 使用 Kalman Filter 估计动态对冲比率
from filterpy.kalman import KalmanFilter
from IPython.display import display
from ml4t.engineer.features.cross_asset import (
    beta_to_market,
    co_integration_score,
    correlation_regime_indicator,
    rolling_correlation,
)
from sklearn.linear_model import LinearRegression

# 协整检验
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from data import load_etfs
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
MAX_SYMBOLS = 0  # 0 表示使用全部标的
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %% [markdown]
# ## 加载数据
#
# 使用 ETF Universe 数据集中的 ETF 组合演示配对交易。经典协整组合包括：
# - **GLD/SLV**：黄金与白银，贵金属
# - **XLE/USO**：能源行业与原油
# - **QQQ/SMH**：Nasdaq 100 与半导体，科技敞口

# %%
# 加载 ETF 标的池数据
etf_data = load_etfs()
if MAX_SYMBOLS > 0:
    symbols = etf_data["symbol"].unique().sort().to_list()[:MAX_SYMBOLS]
    etf_data = etf_data.filter(pl.col("symbol").is_in(symbols))

# 按日期范围过滤
etf_data = etf_data.filter(
    pl.col("timestamp").is_between(pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date())
)

# 定义待检验协整关系的组合
# 主要组合：XLE/USO，即具有结构关系的能源行业与原油
# 回退组合：SPY/QQQ，在全部测试数据集中均可用
available_symbols = etf_data["symbol"].unique().to_list()
if "XLE" in available_symbols and "USO" in available_symbols:
    PAIR_Y = "XLE"  # 能源行业 ETF
    PAIR_X = "USO"  # 原油 ETF
else:
    # 回退到测试 fixture 中可用的标的
    print("Using fallback pair SPY/QQQ (XLE/USO not available)")
    PAIR_Y = "SPY"
    PAIR_X = "QQQ"

# 提取组合价格
# %%
pair_y = (
    etf_data.filter(pl.col("symbol") == PAIR_Y)
    .select(["timestamp", "close"])
    .rename({"close": "Y"})
    .sort("timestamp")
)

pair_x = (
    etf_data.filter(pl.col("symbol") == PAIR_X)
    .select(["timestamp", "close"])
    .rename({"close": "X"})
    .sort("timestamp")
)

# 按日期 inner join，以对齐交易日
df_pl = pair_y.join(pair_x, on="timestamp", how="inner")

# 转换为 pandas，供 statsmodels/sklearn 使用
df = df_pl.to_pandas().set_index("timestamp")
df.index = pd.DatetimeIndex(df.index)

print(f"Pair: {PAIR_Y}/{PAIR_X}")
print(f"Data: {len(df)} observations from {df.index.min()} to {df.index.max()}")
print(f"{PAIR_Y} range: ${df['Y'].min():.2f} - ${df['Y'].max():.2f}")
print(f"{PAIR_X} range: ${df['X'].min():.2f} - ${df['X'].max():.2f}")

# %% [markdown]
# ## 协整检验
#
# 两种标准方法：
# - **Engle-Granger**：两步检验，先用 X 回归 Y，再检验残差平稳性
# - **Johansen**：基于系统的方法，可检验多项协整关系
#
# 同时使用两种检验；若结论一致，协整证据更强。

# %%
# Engle-Granger 协整检验
eg_stat, eg_pval, _ = coint(df["Y"], df["X"], trend="c")[:3]

print("=== Engle-Granger Cointegration Test ===")
print(f"Test statistic: {eg_stat:.4f}")
print(f"P-value: {eg_pval:.4f}")
print(f"Conclusion: {'Cointegrated' if eg_pval < 0.05 else 'Not cointegrated'} at 5% level")

# %%
# Johansen 协整检验
joh_result = coint_johansen(df[["Y", "X"]], det_order=0, k_ar_diff=1)
trace_stats = joh_result.lr1
crit_values = joh_result.cvt[:, 1]  # 95% 临界值

print("\n=== Johansen Cointegration Test ===")
print(f"Trace statistic (r=0): {trace_stats[0]:.4f} (critical: {crit_values[0]:.4f})")
print(f"Trace statistic (r≤1): {trace_stats[1]:.4f} (critical: {crit_values[1]:.4f})")

# 迹统计量大于临界值时拒绝原假设
johansen_sig = trace_stats[0] > crit_values[0]
print(f"Conclusion: {'Cointegrated' if johansen_sig else 'Not cointegrated'} at 5% level")

# 标准化协整向量
coint_vector = joh_result.evec[:, 0]
hedge_ratio_joh = -coint_vector[1] / coint_vector[0]
print(f"\nImplied hedge ratio from Johansen: {hedge_ratio_joh:.4f}")

# %% [markdown]
# 两种检验均支持协整时，长期均衡关系的证据更强。如果两者结论不一致，应谨慎处理该组合，
# 因为关系可能较脆弱，或对样本区间敏感。Johansen 隐含的对冲比率经常与 OLS 不同，
# 原因是两种方法对观测的权重不同。

# %% [markdown]
# ## 构造价差
#
# ### 静态对冲比率（OLS）
#
# 最简单的方法是用 X 回归 Y，得到对冲比率 $\beta$。
# 价差 $= Y - \beta X$

# %%
# OLS 对冲比率
ols = LinearRegression()
ols.fit(df[["X"]], df["Y"])
hedge_ratio_ols = ols.coef_[0]
intercept_ols = ols.intercept_

print(f"OLS Hedge Ratio: {hedge_ratio_ols:.4f}")
print(f"OLS Intercept: {intercept_ols:.4f}")

# 计算价差
df["spread_ols"] = df["Y"] - hedge_ratio_ols * df["X"]

# 检验价差平稳性
adf_stat, adf_pval, _, _, _, _ = adfuller(df["spread_ols"], autolag="AIC")
print(f"\nSpread ADF test: stat={adf_stat:.4f}, p-value={adf_pval:.4f}")
print(f"Spread is {'stationary' if adf_pval < 0.05 else 'non-stationary'}")

# %% [markdown]
# ### 动态对冲比率（Kalman Filter）
#
# 对冲比率可能随时间变化。Kalman Filter 具有以下特点：
# - 新数据到达后自适应更新估计
# - 对冲比率平滑变化
# - 能够自然处理关系中的非平稳性


# %%
def kalman_hedge_ratio(y: np.ndarray, x: np.ndarray) -> tuple:
    """
    使用 Kalman Filter 估计时变对冲比率。

    返回：
        hedge_ratios：时变对冲比率数组
        intercepts：时变截距数组
    """
    n = len(y)

    # 状态：[截距, 对冲比率]
    kf = KalmanFilter(dim_x=2, dim_z=1)

    # 转移矩阵，状态服从随机游走
    kf.F = np.eye(2)

    # 测量函数：y_t = [1, x_t] @ [alpha, beta]
    # 每一步更新 H

    # 初始状态
    kf.x = np.array([[0.0], [1.0]])  # 对冲比率初值为 1

    # 协方差矩阵
    kf.P = np.eye(2) * 1.0  # 初始状态协方差
    kf.R = np.array([[1e-3]])  # 较小的测量噪声
    kf.Q = np.eye(2) * 1e-5  # 过程噪声，状态缓慢变化

    hedge_ratios = np.zeros(n)
    intercepts = np.zeros(n)

    for t in range(n):
        # 根据当前 x 更新测量矩阵
        kf.H = np.array([[1.0, x[t]]])

        # 预测
        kf.predict()

        # 使用测量值 y_t 更新
        kf.update(np.array([[y[t]]]))

        # 保存估计
        intercepts[t] = kf.x[0, 0]
        hedge_ratios[t] = kf.x[1, 0]

    return hedge_ratios, intercepts


# 应用 Kalman Filter
hedge_ratios_kf, intercepts_kf = kalman_hedge_ratio(df["Y"].values, df["X"].values)

df["hedge_ratio_kf"] = hedge_ratios_kf
df["spread_kf"] = df["Y"] - df["hedge_ratio_kf"] * df["X"]

print(f"Kalman hedge ratio range: [{hedge_ratios_kf.min():.4f}, {hedge_ratios_kf.max():.4f}]")
print(f"Final hedge ratio: {hedge_ratios_kf[-1]:.4f}")

# %% [markdown]
# ## 均值回归半衰期
#
# 半衰期衡量价差回归均值的速度。根据 AR(1) 模型估计：
# spread_t = α + ρ * spread_{t-1} + ε
# Half-life = -ln(2) / ln(ρ)


# %%
def estimate_half_life(spread: pd.Series) -> float:
    """根据价差序列估计均值回归半衰期。"""
    spread = spread.dropna()
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()

    # 对齐索引
    spread_lag = spread_lag.iloc[:-1] if len(spread_lag) > len(spread_diff) else spread_lag

    # 用 spread_lag 回归 spread_diff
    X = spread_lag.values.reshape(-1, 1)
    y = spread_diff.values[: len(X)]

    reg = LinearRegression()
    reg.fit(X, y)
    phi = reg.coef_[0]

    # 半衰期 = -ln(2) / ln(1 + phi)
    # 当 phi 较小时：half-life ≈ -ln(2) / phi
    if phi >= 0:
        return np.inf  # 不存在均值回归
    half_life = -np.log(2) / phi
    return max(1, half_life)


half_life_ols = estimate_half_life(df["spread_ols"])
half_life_kf = estimate_half_life(df["spread_kf"])

print(f"Half-life (OLS spread): {half_life_ols:.1f} days")
print(f"Half-life (Kalman spread): {half_life_kf:.1f} days")

# %% [markdown]
# 半衰期估计在价差上使用全样本 OLS；在滚动前推场景中，应只使用历史数据。Kalman 价差
# 通常具有更短半衰期，因为自适应对冲比率移除了价差中的低频漂移，留下回归速度更快的
# 残差。

# %% [markdown]
# ## 交易信号：Z-Score 与 Bollinger Bands
#
# 根据价差相对于均值的偏离设置开平仓规则：
# - **做多价差**（买入 Y、卖出 X）：Z-score < -2，价差过低
# - **做空价差**（卖出 Y、买入 X）：Z-score > +2，价差过高
# - **平仓**：Z-score 穿越零轴，均值回归完成

# %%
# 根据 Kalman 价差计算 Z-score 与 Bollinger Bands
spread = df["spread_kf"]

lookback = max(int(2 * half_life_kf), 20)  # 至少 20 日
rolling_mean = spread.rolling(window=lookback).mean()
rolling_std = spread.rolling(window=lookback).std()

df["z_score"] = (spread - rolling_mean) / rolling_std
df["spread_mean"] = rolling_mean
df["upper_band"] = rolling_mean + 2 * rolling_std
df["lower_band"] = rolling_mean - 2 * rolling_std

print(f"Lookback window: {lookback} days (2x half-life)")

# %% [markdown]
# Z-score 使用滚动均值与标准差对价差标准化。由于协整意味着价差围绕固定水平平稳波动，
# Z-score 是均值回归价差的自然信号。在 $\pm 2\sigma$ 开仓可以捕捉显著偏离，同时过滤
# 部分噪声。

# %%
# 交易信号：在 ±2σ 开仓，穿越均值时平仓
df["signal"] = 0
df.loc[df["z_score"] < -2, "signal"] = 1  # 做多价差
df.loc[df["z_score"] > 2, "signal"] = -1  # 做空价差

# 跟踪头寸，持有至均值回归
signals = df["signal"].values
z_scores = df["z_score"].values
positions = [0] * len(df)
in_trade = 0

for i in range(1, len(df)):
    if signals[i] != 0:
        in_trade = signals[i]
    elif in_trade != 0:
        if (in_trade > 0 and z_scores[i] > 0) or (in_trade < 0 and z_scores[i] < 0):
            in_trade = 0
    positions[i] = in_trade

df["position"] = positions

print(f"Number of trades: {(df['signal'] != 0).sum()}")
print(f"Days in position: {(df['position'] != 0).sum()}")

# %% [markdown]
# ## 交易系统可视化

# %%
fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True)

# 价格序列
ax = axes[0]
ax.plot(df.index, df["Y"], label=PAIR_Y, linewidth=0.8)
ax.plot(df.index, df["X"], label=PAIR_X, linewidth=0.8)
ax.set_ylabel("Price ($)")
ax.set_title(f"{PAIR_Y}/{PAIR_X} Price Series")
ax.legend()

# 对冲比率变化
ax = axes[1]
ax.axhline(hedge_ratio_ols, color="#d62728", linestyle="--", label=f"OLS: {hedge_ratio_ols:.3f}")
ax.plot(df.index, df["hedge_ratio_kf"], label="Kalman", linewidth=0.8)
ax.set_ylabel("Hedge Ratio")
ax.set_title("Dynamic vs Static Hedge Ratio")
ax.legend()

# 价差与 Bollinger Bands
ax = axes[2]
ax.plot(df.index, df["spread_kf"], label="Spread", linewidth=0.8)
ax.plot(df.index, df["spread_mean"], color="#d62728", linestyle="--", linewidth=0.8, label="Mean")
ax.fill_between(
    df.index, df["lower_band"], df["upper_band"], alpha=0.2, color="gray", label="±2σ bands"
)
ax.set_ylabel("Spread")
ax.set_title("Spread with Bollinger Bands")
ax.legend()

# Z-score 与开平仓区间
ax = axes[3]
ax.plot(df.index, df["z_score"], linewidth=0.8)
ax.axhline(2, color="#d62728", linestyle="--", alpha=0.5, label="Short entry")
ax.axhline(-2, color="#1f77b4", linestyle="--", alpha=0.5, label="Long entry")
ax.axhline(0, color="black", linestyle="-", alpha=0.3)
ax.fill_between(df.index, -0.5, 0.5, alpha=0.1, color="gray", label="Exit zone")
ax.set_ylabel("Z-Score")
ax.set_title("Z-Score with Entry/Exit Thresholds")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 回测示例
#
# 通过简化回测展示如何将协整特征转换为交易信号。这里忽略交易成本与滑点；使用现实
# 成本模型进行规范策略评估的方法见第 18-19 章。

# %%
# 价差收益率；position = 1 时做多 Y、做空 X
df["ret_y"] = df["Y"].pct_change()
df["ret_x"] = df["X"].pct_change()
df["spread_ret"] = df["position"].shift(1) * (df["ret_y"] - df["ret_x"])
df["spread_ret"] = df["spread_ret"].fillna(0)
df["cumulative_ret"] = (1 + df["spread_ret"]).cumprod() - 1

total_return = df["cumulative_ret"].iloc[-1]
ann_return = (1 + total_return) ** (252 / len(df)) - 1
volatility = df["spread_ret"].std() * np.sqrt(252)
sharpe = ann_return / volatility if volatility > 0 else 0
rolling_max = (1 + df["cumulative_ret"]).cummax()
max_dd = ((1 + df["cumulative_ret"]) / rolling_max - 1).min()

backtest_summary = pd.DataFrame(
    {
        "Total Return": [f"{total_return:.1%}"],
        "Ann. Return": [f"{ann_return:.1%}"],
        "Ann. Vol": [f"{volatility:.1%}"],
        "Sharpe": [f"{sharpe:.2f}"],
        "Max DD": [f"{max_dd:.1%}"],
    }
)
display(backtest_summary)

# %% [markdown]
# ## 主要组合分析汇总

# %%
summary_df = pd.DataFrame(
    {
        "Metric": [
            "Observations",
            "EG p-value",
            "Johansen sig.",
            "OLS hedge ratio",
            "Kalman hedge ratio (final)",
            "Half-life (days)",
        ],
        "Value": [
            f"{len(df):,}",
            f"{eg_pval:.4f}",
            str(johansen_sig),
            f"{hedge_ratio_ols:.4f}",
            f"{hedge_ratios_kf[-1]:.4f}",
            f"{half_life_kf:.1f}",
        ],
    }
)
display(summary_df)

# %% [markdown]
# ## 协整筛选：多个 ETF 组合
#
# 实际应用需要筛选多个组合，寻找协整关系。经济上看似相关的组合不一定真正协整。

# %%
# 筛选多个 ETF 组合的协整关系
CANDIDATE_PAIRS = [
    ("GLD", "SLV", "Gold vs Silver"),
    ("XLE", "USO", "Energy vs Crude Oil"),
    ("QQQ", "SMH", "Nasdaq 100 vs Semis"),
    ("SPY", "VTI", "S&P 500 vs Total Mkt"),
    ("TLT", "IEF", "Long vs Mid Treasuries"),
    ("EEM", "VWO", "EM (iShares vs Vanguard)"),
]

screening_results = []

# %%
for pair_y, pair_x, description in CANDIDATE_PAIRS:
    y_data = (
        etf_data.filter(pl.col("symbol") == pair_y).select(["timestamp", "close"]).sort("timestamp")
    )
    x_data = (
        etf_data.filter(pl.col("symbol") == pair_x).select(["timestamp", "close"]).sort("timestamp")
    )

    if len(y_data) < 252 or len(x_data) < 252:
        continue

    y_df = y_data.rename({"close": "Y"})
    x_df = x_data.rename({"close": "X"})
    pair_df = y_df.join(x_df, on="timestamp", how="inner").to_pandas().set_index("timestamp")

    if len(pair_df) < 252:
        continue

    # Engle-Granger 检验
    eg_stat, eg_pval_pair, _ = coint(pair_df["Y"], pair_df["X"], trend="c")[:3]

    # Johansen 检验
    joh = coint_johansen(pair_df[["Y", "X"]], det_order=0, k_ar_diff=1)
    joh_sig = joh.lr1[0] > joh.cvt[0, 1]

    # 对冲比率与半衰期
    ols_temp = LinearRegression()
    ols_temp.fit(pair_df[["X"]], pair_df["Y"])
    hedge = ols_temp.coef_[0]
    hl = estimate_half_life(pair_df["Y"] - hedge * pair_df["X"])

    screening_results.append(
        {
            "Pair": f"{pair_y}/{pair_x}",
            "Description": description,
            "Obs": len(pair_df),
            "EG p-value": eg_pval_pair,
            "Johansen": "Yes" if joh_sig else "No",
            "Cointegrated": eg_pval_pair < 0.05,
            "Hedge Ratio": hedge,
            "Half-life (d)": hl,
        }
    )

# %%
# 以格式化表格展示筛选结果
screening_df = pd.DataFrame(screening_results)
display_df = screening_df[
    ["Pair", "Description", "EG p-value", "Johansen", "Hedge Ratio", "Half-life (d)"]
].copy()
display_df["EG p-value"] = display_df["EG p-value"].map(lambda x: f"{x:.4f}")
display_df["Hedge Ratio"] = display_df["Hedge Ratio"].map(lambda x: f"{x:.3f}")
display_df["Half-life (d)"] = display_df["Half-life (d)"].map(
    lambda x: f"{x:.1f}" if x < 1000 else "N/A"
)
display(display_df)

# %% [markdown]
# 经济关联不保证协整：一些看似相关的组合未通过 Engle-Granger 检验，两种检验也可能
# 得出不同结论。半衰期从数日到数月不等，反映不同组合关系的均值回归速度。对于日频
# 交易，只有半衰期较短（数日至数周）的组合更具可操作性。

# %% [markdown]
# ## 保存配对交易特征供后续章节使用
#
# 价差信号与对冲比率将用于：
# - 第 18 章：策略模拟，配对交易回测
# - 第 19 章：投资组合构建，市场中性组合

# %%
# 将全部协整组合的配对交易数据保存到输出目录
MODEL_DIR = get_case_study_dir("etfs") / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ### 为协整组合生成信号
#
# 打包全部协整组合的价差信号与对冲比率，供第 18-19 章的下游策略评估使用。


# %%
def generate_pair_signals(pair_y: str, pair_x: str) -> pl.DataFrame | None:
    """为单个组合生成经 Kalman Filter 处理的价差信号。"""
    y_data = (
        etf_data.filter(pl.col("symbol") == pair_y).select(["timestamp", "close"]).sort("timestamp")
    )
    x_data = (
        etf_data.filter(pl.col("symbol") == pair_x).select(["timestamp", "close"]).sort("timestamp")
    )

    if len(y_data) < 252 or len(x_data) < 252:
        return None

    y_df = y_data.rename({"close": "Y"})
    x_df = x_data.rename({"close": "X"})
    pair_df = y_df.join(x_df, on="timestamp", how="inner").to_pandas().set_index("timestamp")
    pair_df.index = pd.DatetimeIndex(pair_df.index)

    if len(pair_df) < 252:
        return None

    # Kalman Filter 对冲比率与价差
    kf_hedges, _ = kalman_hedge_ratio(pair_df["Y"].values, pair_df["X"].values)
    pair_df["spread_kf"] = pair_df["Y"] - kf_hedges * pair_df["X"]

    # 根据半衰期确定回看窗口，并计算 Z-score
    hl = estimate_half_life(pair_df["spread_kf"])
    lb = max(int(2 * hl), 20)
    rm = pair_df["spread_kf"].rolling(window=lb).mean()
    rs = pair_df["spread_kf"].rolling(window=lb).std()
    pair_df["z_score"] = (pair_df["spread_kf"] - rm) / rs

    pair_df["signal"] = 0
    pair_df.loc[pair_df["z_score"] < -2, "signal"] = 1
    pair_df.loc[pair_df["z_score"] > 2, "signal"] = -1

    return pl.DataFrame(
        {
            "timestamp": pair_df.index.values,
            "pair": f"{pair_y}/{pair_x}",
            "asset_y": pair_y,
            "asset_x": pair_x,
            "hedge_ratio": kf_hedges,
            "spread": pair_df["spread_kf"].values,
            "z_score": pair_df["z_score"].values,
            "signal": pair_df["signal"].values,
        }
    ).drop_nulls()


# %%
# 应用于全部协整组合
all_signals = []
cointegrated_pairs = [r for r in screening_results if r["Cointegrated"]]

print(f"Processing {len(cointegrated_pairs)} cointegrated pairs...")

for r in cointegrated_pairs:
    pair_y, pair_x = r["Pair"].split("/")
    signals = generate_pair_signals(pair_y, pair_x)
    if signals is not None:
        all_signals.append(signals)

# 如果尚未包含主要组合，则将其加入
if f"{PAIR_Y}/{PAIR_X}" not in [r["Pair"] for r in cointegrated_pairs]:
    primary_signals = pl.DataFrame(
        {
            "timestamp": df.index.values,
            "pair": f"{PAIR_Y}/{PAIR_X}",
            "asset_y": PAIR_Y,
            "asset_x": PAIR_X,
            "hedge_ratio": df["hedge_ratio_kf"].values,
            "spread": df["spread_kf"].values,
            "z_score": df["z_score"].values,
            "signal": df["signal"].values,
        }
    ).drop_nulls()
    all_signals.append(primary_signals)
    print(f"  {PAIR_Y}/{PAIR_X}: {len(primary_signals)} obs (primary)")

# %%
# 合并并保存
if all_signals:
    combined_signals = pl.concat(all_signals)
    output_path = MODEL_DIR / "pairs_trading_signals.parquet"
    combined_signals.write_parquet(output_path)

    print(f"\n[OK] Saved pairs trading signals to {output_path}")
    print(f"  Shape: {combined_signals.shape}")
    print(f"  Pairs: {combined_signals['pair'].unique().to_list()}")
    print(
        f"  Date range: {combined_signals['timestamp'].min()} to {combined_signals['timestamp'].max()}"
    )

    # 各组合摘要
    print("\n  Per-pair summary:")
    summary = combined_signals.group_by("pair").agg(pl.len().alias("n_rows")).sort("pair")
    for row in summary.iter_rows(named=True):
        print(f"    {row['pair']}: {row['n_rows']:,} rows")
else:
    print("\nWARNING: No pairs trading signals generated")

# %% [markdown]
# ## ml4t-engineer：以 Polars 表达式构造跨资产特征
#
# 上述手工分析为每个组合使用 statsmodels 与 NumPy。`ml4t-engineer` 将滚动相关、
# Beta、离散度与协整评分等跨资产特征实现为 Polars 表达式，适合多组合流水线。

# %%
# 在一个组合上演示跨资产特征
gld = etf_data.filter(pl.col("symbol") == "GLD").select(["timestamp", "close"]).sort("timestamp")
slv = etf_data.filter(pl.col("symbol") == "SLV").select(["timestamp", "close"]).sort("timestamp")

pair_df = (
    gld.rename({"close": "gld_close"})
    .join(slv.rename({"close": "slv_close"}), on="timestamp", how="inner")
    .with_columns(
        gld_ret=pl.col("gld_close").pct_change(),
        slv_ret=pl.col("slv_close").pct_change(),
    )
    .drop_nulls()
)

# 在一条流水线中构造跨资产特征
pair_features = pair_df.with_columns(
    corr=rolling_correlation("gld_ret", "slv_ret", window=60),
    beta=beta_to_market("slv_ret", "gld_ret", window=60),
    coint_score=co_integration_score("gld_close", "slv_close", window=120),
)

# 相关性状态指标，返回字典
corr_regime = correlation_regime_indicator("corr")
pair_features = pair_features.with_columns(**corr_regime)

print("=== ml4t-engineer: Cross-Asset Features (GLD/SLV) ===")
for col in ["corr", "beta", "coint_score"]:
    vals = pair_features[col].drop_nulls()
    _m, _s = vals.mean(), vals.std()
    print(
        f"  {col:<14}: mean={_m:.4f}, std={_s:.4f}"
        if _m is not None
        else f"  {col:<14}: insufficient data"
    )

# %% [markdown]
# 这些库表达式可以直接在 `with_columns()` 中组合，因此一条 Polars 流水线即可为多个
# 组合计算跨资产特征。`correlation_regime_indicator()` 根据滚动相关水平加入二元状态
# 标记，适合构造条件特征。

# %% [markdown]
# ## 时序特征的截面排名
#
# 动量、条件波动率、状态概率等原始时序特征在不同资产上的尺度不同。截面排名将其转换为
# 相对于标的池的信号，是预测截面收益率的面板模型不可缺少的处理。

# %%
# 为多资产 ETF 标的池计算时序特征
RANK_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "XLE", "XLF", "XLV"]
rank_symbols = [s for s in RANK_SYMBOLS if s in available_symbols]

panel = (
    etf_data.filter(pl.col("symbol").is_in(rank_symbols))
    .select(["timestamp", "symbol", "close"])
    .sort(["symbol", "timestamp"])
)

# 时序特征：动量（60 日收益率）与波动率（收益率 60 日滚动标准差）
panel = (
    panel.with_columns(
        ret=pl.col("close").pct_change().over("symbol"),
    )
    .with_columns(
        momentum_60d=pl.col("ret").rolling_mean(60).over("symbol"),
        vol_60d=pl.col("ret").rolling_std(60).over("symbol"),
    )
    .drop_nulls()
)

print(f"Panel: {panel['symbol'].n_unique()} assets, {len(panel):,} obs")

# %%
# 在每个日期计算截面排名、百分位与 Z-score
panel = panel.with_columns(
    rank_momentum=pl.col("momentum_60d").rank().over("timestamp"),
    rank_vol=pl.col("vol_60d").rank().over("timestamp"),
    pct_momentum=(pl.col("momentum_60d").rank().over("timestamp") - 1)
    / (pl.col("momentum_60d").count().over("timestamp") - 1),
    zscore_momentum=(
        (pl.col("momentum_60d") - pl.col("momentum_60d").mean().over("timestamp"))
        / pl.col("momentum_60d").std().over("timestamp")
    ),
)

# 展示某一日期的截面快照
snapshot_date = panel["timestamp"].unique().sort().to_list()[-252]  # 约 1 年前
snapshot = (
    panel.filter(pl.col("timestamp") == snapshot_date)
    .select(["symbol", "momentum_60d", "rank_momentum", "pct_momentum", "zscore_momentum"])
    .sort("rank_momentum")
)
print(f"\nCross-sectional snapshot ({snapshot_date}):")
display(snapshot.to_pandas())

# %%
# 绘制选定资产的排名随时间变化
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

highlight = ["SPY", "GLD", "XLE"]
for sym in highlight:
    sym_data = panel.filter(pl.col("symbol") == sym).to_pandas()
    axes[0].plot(sym_data["timestamp"], sym_data["pct_momentum"], label=sym, linewidth=0.8)
    axes[1].plot(sym_data["timestamp"], sym_data["rank_vol"], label=sym, linewidth=0.8)

axes[0].set_ylabel("Momentum Percentile")
axes[0].set_title("Cross-Sectional Momentum Percentile Over Time")
axes[0].legend()
axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.3)

axes[1].set_ylabel("Volatility Rank")
axes[1].set_title("Cross-Sectional Volatility Rank Over Time")
axes[1].legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# 排名有界、平稳且对异常值稳健。动量排名较高（位于标的池前列）后出现排名衰减，可能
# 表示动量耗尽。绝对动量值无法表达这一信息，因为其尺度会随市场环境漂移。

# %% [markdown]
# ## 相对时序特征
#
# 许多时序特征相对于基准表示后信息量更高，因为可以从系统性敞口中分离特质动态。这里
# 演示相对于 SPY 的市场特征。行业相对特征采用相同方法，只需将行业 ETF 作为基准；
# 例如 XLE 动量减去 XLF 动量，可分离能源行业特定信号。

# %%
# 计算资产相对于市场的特征，以 SPY 作为市场代理
spy_features = (
    panel.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "momentum_60d", "vol_60d"])
    .rename({"momentum_60d": "mkt_momentum", "vol_60d": "mkt_vol"})
)

panel_rel = panel.join(spy_features, on="timestamp", how="inner")

panel_rel = panel_rel.with_columns(
    momentum_vs_market=pl.col("momentum_60d") - pl.col("mkt_momentum"),
    vol_vs_market=pl.col("vol_60d") / pl.col("mkt_vol"),
)

# 对单项资产比较绝对特征与相对特征
xle = panel_rel.filter(pl.col("symbol") == "XLE").to_pandas()

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(xle["timestamp"], xle["momentum_60d"], label="Absolute momentum", linewidth=0.8)
axes[0].plot(
    xle["timestamp"], xle["momentum_vs_market"], label="Momentum vs. market", linewidth=0.8
)
axes[0].axhline(0, color="gray", linestyle="--", alpha=0.3)
axes[0].set_ylabel("60-Day Momentum")
axes[0].set_title("XLE: Absolute vs. Relative Momentum")
axes[0].legend()

# 绝对波动率（日频约 0.005）与波动率比值（约 1-3.5）尺度不同，因此使用双纵轴保证
# 两者均清晰可见
ax_abs = axes[1]
ax_rel = ax_abs.twinx()
(l_abs,) = ax_abs.plot(
    xle["timestamp"], xle["vol_60d"], label="Absolute volatility", linewidth=0.8, color="#1f77b4"
)
(l_rel,) = ax_rel.plot(
    xle["timestamp"],
    xle["vol_vs_market"],
    label="Vol / Market vol",
    linewidth=0.8,
    color="#d62728",
)
ax_rel.axhline(1.0, color="gray", linestyle="--", alpha=0.3)
ax_abs.set_ylabel("Absolute Volatility (60-day)", color="#1f77b4")
ax_rel.set_ylabel("Vol / Market Vol", color="#d62728")
ax_abs.tick_params(axis="y", labelcolor="#1f77b4")
ax_rel.tick_params(axis="y", labelcolor="#d62728")
ax_abs.set_title("XLE: Absolute vs. Relative Volatility")
ax_abs.legend(handles=[l_abs, l_rel], loc="upper left")

plt.tight_layout()
plt.show()

# %% [markdown]
# 相对动量移除了市场分量，只有扣除广泛股票趋势后，XLE 的能源行业敞口才会显现。
# 相对波动率（资产波动率/市场波动率）可以区分资产自身波动较高与全市场处于压力状态。
# 数值高于 1.0 表示该资产承担的风险高于市场，低于 1.0 则表示相对平静。

# %% [markdown]
# ## 多资产市场状态聚合（演示）
#
# 将 `11_hmm_regimes` 中的单资产状态分类在整个标的池上聚合，可以提高信息量。这里根据
# 已实现波动率百分位近似各资产的状态概率，以演示聚合机制。这只是探索性处理：全历史
# 排名会引入前视偏差。生产环境应使用在滚动前推折内估计的 HMM 滤波状态概率。

# %%
# 根据滚动波动率近似状态概率，作为 HMM 危机概率的代理。
# 注意：这里在每项资产的完整历史上对波动率排名，会产生前视偏差，只用于演示聚合机制。
# 生产环境应使用在滚动前推折内估计的资产级 HMM 滤波概率，见 11_hmm_regimes
vol_panel = panel.select(["timestamp", "symbol", "vol_60d"]).with_columns(
    crisis_prob=(
        pl.col("vol_60d").rank().over(["symbol"]) / pl.col("vol_60d").count().over(["symbol"])
    ),
)

# 在每个时点进行标的池层面聚合
regime_agg = (
    vol_panel.group_by("timestamp")
    .agg(
        universe_crisis_prob=pl.col("crisis_prob").mean(),
        crisis_breadth=(pl.col("crisis_prob") > 0.7).mean(),  # 高于第 70 百分位的占比
        regime_dispersion=pl.col("crisis_prob").std(),
    )
    .sort("timestamp")
)

# 与 SPY 收益比较
spy_ret = (
    etf_data.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "close"])
    .sort("timestamp")
    .with_columns(spy_cumret=(pl.col("close") / pl.col("close").first() - 1) * 100)
)

agg_pd = regime_agg.join(
    spy_ret.select(["timestamp", "spy_cumret"]), on="timestamp", how="inner"
).to_pandas()

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

axes[0].plot(agg_pd["timestamp"], agg_pd["spy_cumret"], linewidth=0.8, color="gray")
axes[0].set_ylabel("SPY Cumulative Return (%)")
axes[0].set_title("Market Context")

axes[1].plot(agg_pd["timestamp"], agg_pd["crisis_breadth"], linewidth=0.8, color="#d62728")
axes[1].fill_between(agg_pd["timestamp"], 0, agg_pd["crisis_breadth"], alpha=0.2, color="#d62728")
axes[1].set_ylabel("Crisis Breadth")
axes[1].set_title("Fraction of Assets in High-Volatility Regime")

axes[2].plot(agg_pd["timestamp"], agg_pd["regime_dispersion"], linewidth=0.8, color="#1f77b4")
axes[2].set_ylabel("Regime Dispersion")
axes[2].set_title("Cross-Sectional Dispersion of Regime Probabilities")

plt.tight_layout()
plt.show()

# %% [markdown]
# 市场抛售期（可观察到 SPY 回撤）危机广度会显著上升，说明聚合单资产状态指标可以形成
# 有效的系统性压力信号。广泛危机中所有资产同步变化，状态离散度较低；行业轮动中资产
# 表现分化，状态离散度较高。因此，它是危机广度的补充，而不是替代。

# %% [markdown]
# ## 要点
#
# 1. **截面排名对时序特征进行标准化**：排名不受尺度影响、对异常值稳健且平稳，使异质
#    资产能够在面板模型中比较
# 2. **相对特征把 Alpha 与 Beta 分开**：资产动量减去行业动量，可以从系统性敞口中
#    分离特质信号
# 3. **使用两种协整检验提高稳健性**：Engle-Granger 与 Johansen 可能结论不一致，
#    遇到这种情况应谨慎处理组合
# 4. **Kalman Filter 具有自适应性**：动态对冲比率可以跟踪静态 OLS 估计遗漏的结构变化
# 5. **半衰期指导回看窗口**：滚动 Z-score 窗口可取半衰期的 2 倍；半衰期较短的组合
#    更适合交易
# 6. **筛选多个组合**：经济关联不保证协整；`ml4t-engineer` 使用原生 Polars 表达式
#    扩展该分析
#
# **前序内容**：`13_regime_as_feature` 介绍机器学习流水线中的市场状态特征。
# **教材**：第 9 章第 9.6 节深入讨论截面排名、相对特征与面板聚合。
