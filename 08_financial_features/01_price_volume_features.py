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
# # 价格与成交量特征家族
#
# **第 8 章：特征工程**
# **对应正文**：第 8.2 节 - 价格派生特征
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 演示从单一资产价格与成交量历史派生的**核心特征家族**。
# 这些是多数定量策略的基础特征，适用于每个可交易工具。
#
# ## 学习目标
#
# 1. 理解价格与成交量数据的核心特征家族
# 2. 在显式保证时间安全的前提下实现特征，包括排序与窗口对齐
# 3. 为横截面和时间序列用途选择合适的标准化方式
# 4. 比较 close-to-close、Parkinson、Garman-Klass 与 Yang-Zhang 波动率估计量
# 5. 构建 vol ratio、percentile、decile 等波动率状态特征
# 6. 避免特征构造中的常见泄漏模式
#
# ## 本 Notebook 涵盖的特征家族
#
# | 家族 | 代表性特征 | 主要用途 |
# |--------|------------------------|--------------|
# | **收益与期限** | Simple、log、skip-1、cumulative | 基础信号 |
# | **趋势与反转** | MA distance、regression slope、dist-to-MA | 动量/均值回归 |
# | **波动率** | CC、Parkinson、GK、YZ、vol-of-vol | 风险缩放 |
# | **波动率状态** | Vol ratio、percentile、decile | Regime 条件化 |
# | **成交量与流动性** | Dollar volume、relative volume、VWAP | 容量信号 |
# | **风险** | VaR、CVaR、tail ratio | 仓位规模 |
# | **横截面** | Rank、Z-score | Universe 标准化 |
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**，不使用合成数据。

# %%
"""价格与成交量特征家族：从单一资产历史派生的核心特征。"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"

# %% [markdown]
# ## 0. 使用 ml4t-engineer 查找特征
#
# 手工构建特征前，先查看 `ml4t-engineer` 已提供的功能。
# Registry 包含 120 多个预构建、已验证特征，供第 8-12 章案例 notebooks 使用。
#
# 数据 loader、特征计算与评估工具的完整库生态介绍，
# 见第 7 章 `10_ml4t_library_ecosystem`。

# %%
from ml4t.engineer import compute_features
from ml4t.engineer.core.registry import get_registry

registry = get_registry()
all_features = registry.list_all()

# 按类别查看特征
categories = {}
for name in all_features:
    metadata = registry.get(name)
    categories.setdefault(metadata.category, []).append(name)

print(f"Total features available: {len(all_features)}\n")
print("Features by category:")
for cat, feats in sorted(categories.items()):
    examples = ", ".join(feats[:4])
    suffix = ", ..." if len(feats) > 4 else ""
    print(f"  {cat:20s}: {len(feats):3d}  ({examples}{suffix})")

# %% [markdown]
# ### 特征元数据
#
# 每条 registry 记录都包含自描述元数据：公式、参数、输入类型和说明。
# 无需阅读源代码即可检索特征。

# %%
rsi_meta = registry.get("rsi")
print(f"Feature:     {rsi_meta.name}")
print(f"Category:    {rsi_meta.category}")
print(f"Formula:     {rsi_meta.formula}")
print(f"Parameters:  {rsi_meta.parameters}")
print(f"Input type:  {rsi_meta.input_type}")

# %% [markdown]
# ### 快速计算
#
# `compute_features()` 接受特征名称列表（使用默认参数）或字典（使用自定义参数）。
# 案例 notebooks 将持续使用该函数；下文为教学目的展示手工实现。

# %%
from data import load_etfs

spy_quick = load_etfs().filter(pl.col("symbol") == "SPY").sort("timestamp").tail(500)

result = compute_features(spy_quick, ["rsi", "atr", "sma"])
new_cols = [c for c in result.columns if c not in spy_quick.columns]
print(f"Computed {len(new_cols)} feature columns: {new_cols}")
result.select(["timestamp", "close"] + new_cols).tail(5)

# %% [markdown]
# 后续 notebooks 先手工构建特征，解释经济含义和实现细节，
# 再在生产流水线中使用 registry。

# %% [markdown]
# ## 1. 数据加载与排序
#
# **注意**：所有 rolling/window 操作都要求数据按时间排序。
# 排序应在加载数据时统一完成，而不是在每项操作中隐式执行。

# %%
# 加载数据，并依次按 symbol、timestamp 排序；`.over()` 操作要求按此顺序排列
etfs = load_etfs().sort(["symbol", "timestamp"])

# 筛选日期范围
etfs = etfs.filter(pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d"))

# 单资产示例使用 SPY
spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")

# 横截面示例使用流动性 ETF 子集
cs_symbols = ["SPY", "QQQ", "IWM", "TLT", "GLD", "XLF", "XLE", "XLK"]
cs_etfs = etfs.filter(pl.col("symbol").is_in(cs_symbols)).sort(["symbol", "timestamp"])

print(f"SPY: {len(spy):,} rows")
print(f"Cross-sectional universe: {len(cs_etfs):,} rows, {cs_etfs['symbol'].n_unique()} symbols")
print(f"Date range: {spy['timestamp'].min()} to {spy['timestamp'].max()}")

# %% [markdown]
# ## 2. 收益与期限
#
# 收益率是全部动量特征的基础，主要形式如下：
#
# | 形式 | 公式 | 用途 |
# |---------|---------|----------|
# | 简单收益率 | $(P_t - P_{t-h}) / P_{t-h}$ | 标准动量 |
# | 对数收益率 | $\ln(P_t / P_{t-h})$ | 可跨期相加 |
# | Skip-1 momentum | $r_{t-1:t-h}$ | 避免微观结构噪声 |
# | 累积收益率 | $\sum_{i=0}^{h} r_{t-i}$ | 多期信号 |

# %% [markdown]
# ### 2.1 手工实现（教学）
#
# 理解收益率计算机制。


# %%
def compute_returns_manual(df: pl.DataFrame, horizons: list[int]) -> pl.DataFrame:
    """
    使用纯 Polars 计算多个期限的收益率。

    注意：此实现仅供教学。生产环境请使用 ml4t-engineer。
    """
    return_exprs = []

    for h in horizons:
        # 简单收益率
        return_exprs.append(pl.col("close").pct_change(h).alias(f"ret_{h}d"))
        # 对数收益率
        return_exprs.append(
            (pl.col("close").log() - pl.col("close").log().shift(h)).alias(f"logret_{h}d")
        )

    return df.with_columns(return_exprs)


# 在一次 with_columns 中完成，提升效率
returns_df = compute_returns_manual(spy, horizons=[1, 5, 21])

print("Return features computed:")
returns_df.select(["timestamp", "close", "ret_1d", "ret_5d", "ret_21d"]).tail(10)

# %% [markdown]
# ### 2.2 跳过最近一期的动量（Skip-1 Momentum）
#
# 跳过最近一个交易日，避免 bid-ask bounce 等微观结构反转。
#
# $$\text{Skip-1 Momentum}_{21d} = \frac{P_{t-1}}{P_{t-21}} - 1$$

# %%
# Skip-1 momentum：计算期限收益前先执行 shift(1)
skip1_df = spy.with_columns(
    [
        # 标准 21 日动量
        pl.col("close").pct_change(21).alias("mom_21d"),
        # Skip-1：使用昨日收盘价作为分子
        ((pl.col("close").shift(1) / pl.col("close").shift(21)) - 1).alias("mom_21d_skip1"),
    ]
)

# 展示相关性；应当很高，但不会完全一致
correlation = skip1_df.drop_nulls().select(
    [pl.corr("mom_21d", "mom_21d_skip1").alias("correlation")]
)
print(f"Correlation between standard and skip-1 momentum: {correlation[0, 0]:.4f}")

# %% [markdown]
# **结果解读**：约 0.97 的相关系数说明两条序列在 21 日期限包含高度相似的信息。
# Skip-1 变体删除最近一个交易日的 bid-ask bounce 等微观结构噪声，
# 因而更适合日频再平衡策略；这类策略中最新收盘价的噪声最大。

# %% [markdown]
# ### 2.3 按交易时段拆分收益
#
# 将收益拆分为隔夜跳空与日内部分：
#
# - **隔夜收益**：$\frac{Open_t}{Close_{t-1}} - 1$
# - **日内收益**：$\frac{Close_t}{Open_t} - 1$

# %%
session_df = spy.with_columns(
    [
        # 隔夜跳空
        ((pl.col("open") / pl.col("close").shift(1)) - 1).alias("overnight_ret"),
        # 日内
        ((pl.col("close") / pl.col("open")) - 1).alias("intraday_ret"),
        # 总收益，供对照
        pl.col("close").pct_change().alias("total_ret"),
    ]
)

# 验证拆分：`(1 + overnight) * (1 + intraday) ≈ (1 + total)`
session_df = session_df.with_columns(
    ((1 + pl.col("overnight_ret")) * (1 + pl.col("intraday_ret")) - 1).alias("reconstructed")
)

print("Session return decomposition:")
session_df.select(
    ["timestamp", "overnight_ret", "intraday_ret", "total_ret", "reconstructed"]
).tail(10)

# %% [markdown]
# ## 3. 趋势与反转特征
#
# 这些特征刻画当前价格相对于历史形态的位置。
#
# | 特征 | 信号类型 | 解读 |
# |---------|-------------|----------------|
# | MA Distance | 趋势 | >0 偏多，<0 偏空 |
# | Regression Slope | 趋势强度 | 斜率越大，趋势越强 |
# | Short-term Reversal | 均值回归 | 超卖/超买 |

# %% [markdown]
# ### 3.1 MA Distance（波动率缩放）
#
# 原始 MA distance 会随价格水平变化。按波动率缩放后，
# 可得到跨资产、跨时间可比的标准化信号。
#
# $$\text{MA Distance} = \frac{P_t - SMA_{21}}{ATR_{21}}$$

# %%
from ml4t.engineer.features.volatility import atr

# 使用 ATR 缩放 MA distance
ma_df = spy.with_columns(
    [
        pl.col("close").rolling_mean(21).alias("sma_21"),
        atr("high", "low", "close", period=21).alias("atr_21"),
    ]
).with_columns(
    [
        # 原始距离，无法跨资产比较
        (pl.col("close") - pl.col("sma_21")).alias("ma_dist_raw"),
        # 波动率缩放后的标准化值
        ((pl.col("close") - pl.col("sma_21")) / pl.col("atr_21")).alias("ma_dist_scaled"),
    ]
)

# %%
# 展示 MA distance
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["SPY Close with SMA(21)", "Raw MA Distance", "Vol-Scaled MA Distance"],
    vertical_spacing=0.08,
)

n = 252  # 最近一年
fig.add_trace(
    go.Scatter(x=ma_df["timestamp"].to_list()[-n:], y=ma_df["close"].to_list()[-n:], name="Close"),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["sma_21"].to_list()[-n:],
        name="SMA(21)",
        line=dict(dash="dash"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["ma_dist_raw"].to_list()[-n:],
        name="Raw",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=ma_df["timestamp"].to_list()[-n:],
        y=ma_df["ma_dist_scaled"].to_list()[-n:],
        name="Vol-Scaled",
        fill="tozeroy",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)

fig.update_layout(height=600, title="MA Distance: Raw vs Vol-Scaled")
fig.show()


# %% [markdown]
# ### 3.2 滚动回归斜率
#
# 滚动窗口 OLS 斜率比端点收益更稳健地衡量趋势强度：
# 它使用全部中间价格，对起点和终点异常值不那么敏感。
#
# 对等间隔数据，令 $x = [0, 1, \ldots, n-1]$：
#
# $$\hat\beta = \frac{\text{Cov}(x, P)}{\text{Var}(x)}$$
#
# 使用平均价格标准化，得到跨资产可比的百分比斜率。


# %%
def rolling_regression_slope(
    df: pl.DataFrame,
    price_col: str = "close",
    period: int = 21,
) -> pl.DataFrame:
    """计算滚动 OLS 斜率，并按平均价格标准化。"""
    return df.with_columns(
        pl.col(price_col)
        .rolling_map(
            lambda s: np.polyfit(np.arange(len(s)), s.to_numpy(), 1)[0] / s.mean() * len(s),
            window_size=period,
            min_periods=period,
        )
        .alias(f"slope_{period}d")
    )


slope_df = rolling_regression_slope(spy, period=21)
print("Rolling regression slope (normalized %-change over 21d):")
slope_df.select(["timestamp", "close", "slope_21d"]).tail(10)

# %% [markdown]
# ### 3.3 短期反转
#
# 近期表现较差的资产往往在未来 1-5 日短期跑赢，
# 这是动量的互补效应。
#
# $$\text{Reversal} = -r_{1d}$$

# %%
reversal_df = spy.with_columns(
    [
        pl.col("close").pct_change(1).alias("ret_1d"),
        (-pl.col("close").pct_change(1)).alias("reversal_1d"),
        # 对 reversal 计算 Z-score，便于比较
        (
            (-pl.col("close").pct_change(1) - (-pl.col("close").pct_change(1)).rolling_mean(63))
            / (-pl.col("close").pct_change(1)).rolling_std(63)
        ).alias("reversal_zscore"),
    ]
)

print("Short-term reversal features:")
reversal_df.select(["timestamp", "close", "ret_1d", "reversal_1d"]).tail(10)

# %% [markdown]
# ### 3.4 方向持续性：以 ATR 为单位的 MA 距离
#
# 本节使用不同参数和解释，扩展第 3.1 节的波动率缩放 MA distance。
# 第 3.1 节使用 SMA(21)/ATR(21) 衡量*当前*偏离；这里使用 MA(50)/ATR(14)
# 刻画*方向持续性*，即价格沿趋势偏离较慢 anchor 的距离。
#
# $$\text{dist\_to\_ma\_atr} = \frac{P_t - MA_{50}}{ATR_{14}}$$
#
# ATR 在此用于以价格单位标准化，而不是作为波动率估计量；
# 二者区别见第 4 节。

# %%
dist_ma_df = spy.with_columns(
    [
        pl.col("close").rolling_mean(50).alias("ma_50"),
        atr("high", "low", "close", period=14).alias("atr_14"),
    ]
).with_columns(
    ((pl.col("close") - pl.col("ma_50")) / pl.col("atr_14").clip(1e-10, None)).alias(
        "dist_to_ma_atr"
    ),
)

print("Distance to MA in ATR units:")
dist_ma_df.select(["timestamp", "close", "ma_50", "atr_14", "dist_to_ma_atr"]).tail(10)

# %% [markdown]
# 超出 $\pm 3$ 的取值表示方向偏离达到极端水平。
# 该特征既可以作为信号，在极端位置采取逆向策略；
# 也可以作为状态变量，让更快信号以趋势背景为条件。

# %% [markdown]
# ## 4. 波动率特征
#
# 波动率主要用于：
# - **风险缩放**：按波动率调整信号
# - **仓位规模**：Kelly criterion、risk parity
# - **Regime 识别**：区分高波动与低波动环境
#
# ### 估计量效率比较
#
# | 估计量 | 相对效率 | 适用场景 |
# |-----------|------------|----------|
# | Close-to-Close | 1x | 基准 |
# | Parkinson（H-L） | ~5x | 只有最高价与最低价 |
# | Garman-Klass | ~7× | 完整 OHLC |
# | Yang-Zhang | ~8-14× | 综合表现最好 |

# %% [markdown]
# ### 4.1 已实现波动率（Close-to-Close）
#
# $$\sigma_{CC} = \sqrt{252} \times \text{std}(r_t)$$

# %%
from ml4t.engineer.features.volatility import realized_volatility, yang_zhang_volatility

vol_df = spy.with_columns(
    pl.col("close").pct_change().alias("ret"),
).with_columns(
    [
        # Close-to-close 年化值；注意 realized_volatility 接受收益率而不是价格
        realized_volatility("ret", period=21, annualize=True).alias("vol_cc_21"),
        # Yang-Zhang，效率最高
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol_yz_21"
        ),
    ]
)

print("Volatility comparison:")
vol_df.select(["timestamp", "close", "vol_cc_21", "vol_yz_21"]).tail(10)

# %% [markdown]
# ### 4.2 基于价格区间的估计量
#
# 基于价格区间的估计量使用 OHLC 数据，效率明显高于 close-to-close。
# 主要公式如下：
#
# **Parkinson（1980）**：只使用最高价-最低价区间：
#
# $$\hat{\sigma}^2_P = \frac{1}{4 \ln 2} (\ln H_t - \ln L_t)^2$$
#
# **Garman-Klass（1980）**：加入开盘价-收盘价信息：
#
# $$\hat{\sigma}^2_{GK} = 0.5 (\ln H_t - \ln L_t)^2 - (2\ln 2 - 1)(\ln C_t - \ln O_t)^2$$
#
# | 估计量 | 相对 CC 的效率 | 所需数据 |
# |-----------|-----------------|---------------|
# | Close-to-Close | 1x | Close |
# | Parkinson | ~5x | High、Low |
# | Garman-Klass | ~7× | Open、High、Low、Close |
# | Yang-Zhang | ~8-14× | Open、High、Low、Close |
#
# **注意**：ATR（Average True Range）衡量以价格单位表示的*区间*，
# 不是以收益率表示的*波动率*。ATR 适合设置止损和执行标准化，
# 但本身不是波动率估计量。


# %%
# 教学用手工实现
def parkinson_vol(period: int = 21) -> pl.Expr:
    """计算 Parkinson 区间波动率，并年化。"""
    log_hl_sq = ((pl.col("high").log() - pl.col("low").log()) ** 2) / (4 * np.log(2))
    return (log_hl_sq.rolling_mean(period) * 252).sqrt()


# %%
def garman_klass_vol(period: int = 21) -> pl.Expr:
    """计算 Garman-Klass OHLC 波动率，并年化。"""
    log_hl_sq = 0.5 * (pl.col("high").log() - pl.col("low").log()) ** 2
    log_co_sq = (2 * np.log(2) - 1) * (pl.col("close").log() - pl.col("open").log()) ** 2
    return ((log_hl_sq - log_co_sq).rolling_mean(period) * 252).sqrt()


# %%
# 比较四种估计量
vol_compare_df = spy.with_columns(
    pl.col("close").pct_change().alias("ret"),
).with_columns(
    [
        # Close-to-close；realized_volatility 接受收益率而不是价格
        realized_volatility("ret", period=21, annualize=True).alias("vol_cc"),
        # Parkinson；手工实现，直接使用 OHLC
        parkinson_vol(period=21).alias("vol_parkinson"),
        # Garman-Klass；手工实现，直接使用 OHLC
        garman_klass_vol(period=21).alias("vol_gk"),
        # Yang-Zhang；库实现，直接使用 OHLC，效率最高
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol_yz"
        ),
    ]
)

# %%
# 四面板比较
n = 504  # 取最近约 2 年用于可视化
fig = make_subplots(
    rows=2,
    cols=2,
    shared_xaxes=True,
    shared_yaxes=True,
    subplot_titles=["Close-to-Close", "Parkinson (H-L)", "Garman-Klass (OHLC)", "Yang-Zhang"],
    vertical_spacing=0.10,
    horizontal_spacing=0.06,
)

for idx, (col, name) in enumerate(
    [("vol_cc", "CC"), ("vol_parkinson", "Park"), ("vol_gk", "GK"), ("vol_yz", "YZ")]
):
    row, c = idx // 2 + 1, idx % 2 + 1
    fig.add_trace(
        go.Scatter(
            x=vol_compare_df["timestamp"].to_list()[-n:],
            y=vol_compare_df[col].to_list()[-n:],
            name=name,
        ),
        row=row,
        col=c,
    )

fig.update_layout(height=500, title="Volatility Estimator Comparison — SPY (21-day)")
fig.show()

# %% [markdown]
# **结果解读**：Parkinson、GK、YZ 等基于价格区间的估计量比 close-to-close
# 更平滑、响应更快。在 2020 年 3 月等高波动事件中，
# 它们可以捕捉 CC 遗漏的日内动态。多数应用优先选择 Yang-Zhang。

# %% [markdown]
# ### 书中图表：叠加四种 OHLC 估计量
#
# 用于印刷出版的静态 matplotlib 版本：在同一面板叠加四种估计量，
# 并使用不同线型保证灰度打印可读。

# %%
import matplotlib.pyplot as plt

# 准备数据：使用完整历史，选择包含波动率尖峰的窗口
vol_plot = vol_compare_df.drop_nulls(subset=["vol_cc", "vol_parkinson", "vol_gk", "vol_yz"])

fig_mpl, ax = plt.subplots(figsize=(12, 5))

# 在次坐标轴绘制 SPY 收盘价，为波动率尖峰提供背景
ax2 = ax.twinx()
dates = vol_plot["timestamp"].to_list()
ax2.fill_between(dates, vol_plot["close"].to_list(), alpha=0.08, color="black")
ax2.set_ylabel("SPY Close ($)", color="0.5")
ax2.tick_params(axis="y", labelcolor="0.5")

# 在主坐标轴绘制波动率估计量，并转换为百分数便于阅读
estimators = [
    ("vol_cc", "Close-to-Close (eff. 1.0\u00d7)", "-", "black"),
    ("vol_parkinson", "Parkinson (eff. 5.2\u00d7)", "--", "#555555"),
    ("vol_gk", "Garman-Klass (eff. 7.4\u00d7)", ":", "#333333"),
    ("vol_yz", "Yang-Zhang (eff. 8.4\u00d7)", "-.", "#666666"),
]

for col, label, ls, color in estimators:
    vals = [v * 100 for v in vol_plot[col].to_list()]
    ax.plot(dates, vals, ls=ls, color=color, label=label, linewidth=1.2)

ax.set_ylabel("Annualized Volatility (%)")
ax.set_title("Rolling Volatility Estimates: Four OHLC Estimators on SPY")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)

plt.show()

# 持久化源数据，使 `book/08_financial_features/figures/scripts/generate_figure_8_3_*.py`
# 无需重新执行本 notebook 即可按印刷分辨率渲染；对应 Hard Rule 15。
_FIG_8_3_ARTIFACT = (
    get_chapter_dir(8)
    / "output"
    / "book_figure_artifacts"
    / "figure_8_3_ohlc_volatility_estimators.parquet"
)
_FIG_8_3_ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
vol_plot.select(
    ["timestamp", "close", "vol_cc", "vol_parkinson", "vol_gk", "vol_yz"]
).write_parquet(_FIG_8_3_ARTIFACT)

# %% [markdown]
# ### 4.3 波动率的波动率（Vol-of-Vol）
#
# 波动率的二阶矩，用于识别不稳定 regime。

# %%
from ml4t.engineer.features.volatility import volatility_of_volatility

vov_df = spy.with_columns(
    [
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol"
        ),
        volatility_of_volatility("close", vol_period=21, vov_period=21).alias("vol_of_vol"),
    ]
)

print("Vol-of-vol (last 10 rows):")
vov_df.select(["timestamp", "vol", "vol_of_vol"]).tail(10)

# %% [markdown]
# ### 4.4 波动率状态特征
#
# 波动率状态特征将连续波动率转换为条件变量：
#
# - **Vol ratio**（短期/长期）：识别波动扩张与收缩
# - **Vol percentile**：当前波动率在过去 252 日中的位置
# - **Vol decile**：分箱版本，用于分组评估

# %%
SHORT_VOL_WINDOW = 10
LONG_VOL_WINDOW = 63
PERCENTILE_LOOKBACK = 252

vol_state_df = (
    spy.with_columns(
        pl.col("close").log().diff().alias("log_return"),
    )
    .with_columns(
        [
            (pl.col("log_return").rolling_std(SHORT_VOL_WINDOW) * np.sqrt(252)).alias("vol_short"),
            (pl.col("log_return").rolling_std(LONG_VOL_WINDOW) * np.sqrt(252)).alias("vol_long"),
        ]
    )
    .with_columns(
        # Vol ratio：短期/长期；>1 表示扩张，<1 表示收缩
        (pl.col("vol_short") / pl.col("vol_long").clip(1e-10, None)).alias("vol_ratio"),
    )
)

# Vol percentile：过去 252 日滚动排名
vol_state_df = vol_state_df.with_columns(
    pl.col("vol_short")
    .rolling_map(
        lambda s: 100 * (s.rank().last() - 1) / max(len(s) - 1, 1),
        window_size=PERCENTILE_LOOKBACK,
        min_periods=PERCENTILE_LOOKBACK // 2,
    )
    .alias("vol_percentile")
)

# Vol decile：截断为 0-9
vol_state_df = vol_state_df.with_columns(
    (pl.col("vol_percentile").fill_nan(None).fill_null(-10.0) / 10)
    .floor()
    .clip(0, 9)
    .cast(pl.Int32)
    .alias("vol_decile")
)

print("Volatility state features:")
vol_state_df.select(["timestamp", "vol_ratio", "vol_percentile", "vol_decile"]).tail(10)

# %% [markdown]
# ### 4.5 价格派生 Regime 指标
#
# `ml4t-engineer` 提供滚动统计检验，无需依赖参数模型即可识别市场 regime 变化；
# HMM 与 GARCH 将在第 9 章介绍：
#
# | 指标 | 检验/信号 | 解读 |
# |-----------|-------------|----------------|
# | **Variance Ratio** | Lo-MacKinlay RW test | >1 表示趋势，<1 表示均值回归 |
# | **Fractal Efficiency** | Mandelbrot efficiency | 1 表示趋势，0 表示噪声 |
# | **Trend Intensity** | 类 ADX 方向指标 | 取值高表示趋势强 |

# %%
from ml4t.engineer.features.regime import fractal_efficiency, trend_intensity_index, variance_ratio

vr_exprs = variance_ratio("close", periods=[5], window=21)
regime_ind_df = spy.with_columns(
    [
        vr_exprs["vr_5"].alias("variance_ratio_21d"),
        fractal_efficiency("close", period=21).alias("fractal_eff_21d"),
        trend_intensity_index("close", period=21).alias("trend_intensity_21d"),
    ]
)

print("Regime indicators:")
regime_ind_df.select(
    ["timestamp", "variance_ratio_21d", "fractal_eff_21d", "trend_intensity_21d"]
).tail(10)

# %% [markdown]
# **Variance Ratio**：大于 1 表示正自相关，即趋势；小于 1 表示均值回归。
# 这是 Lo-MacKinlay（1988）检验的滚动特征版本。
#
# **Fractal Efficiency**：衡量路径效率；1 表示价格沿直线移动，即趋势，
# 0 表示随机游走。
#
# **注意**：这些是完全由价格派生的*滚动窗口* regime 指标。
# HMM、Markov-switching GARCH 等参数 regime 模型见第 9 章。

# %% [markdown]
# ## 5. 成交量与流动性特征
#
# 成交量特征可作为以下变量的代理：
# - **关注度**：高成交量通常对应信息事件
# - **流动性**：市场可承载的交易规模
# - **信号可信度**：成交量用于确认价格变动

# %% [markdown]
# ### 5.1 成交额（Dollar Volume）
#
# 原始成交量无法跨资产比较，dollar volume 提供统一尺度。
#
# $$\text{Dollar Volume} = \text{Volume} \times \text{Close}$$

# %%
volume_df = spy.with_columns(
    [
        (pl.col("volume") * pl.col("close")).alias("dollar_volume"),
        # 对数变换，改善分布形态
        (pl.col("volume") * pl.col("close")).log().alias("log_dollar_volume"),
    ]
)

print("Dollar volume:")
volume_df.select(["timestamp", "close", "volume", "dollar_volume"]).tail(10)

# %% [markdown]
# ### 5.2 相对成交量（Relative Volume）
#
# 当前成交量相对于近期均值的比例；>1 表示交易活跃度高于均值。
#
# $$\text{Relative Volume} = \frac{V_t}{\text{SMA}_{21}(V)}$$

# %%
rel_vol_df = spy.with_columns(
    [
        (pl.col("volume") / pl.col("volume").rolling_mean(21)).alias("rel_volume"),
        # Volume shock：对数成交量的 Z-score
        (
            (pl.col("volume").log() - pl.col("volume").log().rolling_mean(21))
            / pl.col("volume").log().rolling_std(21)
        ).alias("volume_zscore"),
    ]
)

# %%
# 展示 relative volume 特征
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["SPY Close", "Relative Volume", "Volume Z-Score"],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:], y=rel_vol_df["close"].to_list()[-n:], name="Close"
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:],
        y=rel_vol_df["rel_volume"].to_list()[-n:],
        name="Rel Vol",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=1, line_dash="dash", line_color="gray", row=2, col=1)
fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:],
        y=rel_vol_df["volume_zscore"].to_list()[-n:],
        name="Vol Z-Score",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
fig.add_hline(y=2, line_dash="dash", line_color="red", row=3, col=1)
fig.add_hline(y=-2, line_dash="dash", line_color="red", row=3, col=1)

fig.update_layout(height=600, title="Volume Features")
fig.show()

# %% [markdown]
# ### 5.3 VWAP 距离
#
# 衡量价格偏离成交量加权平均价的程度，
# 适用于日内策略与执行分析。
#
# $$\text{VWAP Distance} = \frac{P_t - VWAP_t}{VWAP_t}$$

# %%
# 日频数据使用典型价格近似 VWAP
vwap_df = (
    spy.with_columns(
        [
            # 日频数据使用典型价格作为 VWAP 代理
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3).alias("typical_price"),
        ]
    )
    .with_columns(
        [
            # 滚动 VWAP，即成交量加权滚动均值
            (
                (pl.col("typical_price") * pl.col("volume")).rolling_sum(5)
                / pl.col("volume").rolling_sum(5)
            ).alias("vwap_5d"),
        ]
    )
    .with_columns(
        [
            ((pl.col("close") / pl.col("vwap_5d")) - 1).alias("vwap_distance"),
        ]
    )
)

print("VWAP distance:")
vwap_df.select(["timestamp", "close", "vwap_5d", "vwap_distance"]).tail(10)

# %% [markdown]
# **结果解读**：VWAP distance 为正，表示收盘价高于成交量加权均价，
# 即 lookback 期间买入压力超过卖出压力；负值则相反。
# 对日内策略，该指标是重要的均值回归 anchor；
# 对日频数据，它是成交量加权趋势的代理。

# %% [markdown]
# ## 6. 横截面标准化
#
# 对多资产策略，原始特征无法直接比较。标准化用于在 universe 内
# 构建尺度一致的信号。
#
# **注意**：如果忽略时序，横截面操作可能引入泄漏。
# 必须始终使用 point-in-time 数据。

# %% [markdown]
# ### 6.1 横截面排名
#
# 基于排名的特征对异常值较稳健。
#
# $$\text{Rank}_{t,i} = \frac{\text{rank}(f_{t,i})}{\text{N}_t}$$

# %%
# 在横截面数据中加入动量
cs_mom = cs_etfs.with_columns(
    [
        pl.col("close").pct_change(21).over("symbol").alias("mom_21d"),
    ]
)

# 每日横截面排名
cs_ranked = cs_mom.with_columns(
    [
        # 排名：0 表示动量最低，1 表示最高
        (
            pl.col("mom_21d").rank().over("timestamp") / pl.col("symbol").count().over("timestamp")
        ).alias("mom_rank"),
    ]
)

# 展示一个交易日
sample_date = cs_ranked["timestamp"].max()
print(f"Cross-sectional ranks for {sample_date}:")
(
    cs_ranked.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "mom_rank"])
    .sort("mom_rank", descending=True)
)

# %% [markdown]
# ### 6.2 波动率缩放的横截面动量
#
# 正文规格表中的公式为：累积收益除以已实现波动率，再计算横截面分位数排名。
# 波动率缩放会惩罚由高波动推动的动量：同样上涨 10%，
# 波动率 40% 的股票不如波动率 15% 的股票有吸引力。
#
# $$\text{Vol-Scaled Mom} = \frac{r_{21d}}{\sigma_{21d}}$$

# %%
# 波动率缩放动量：收益率 / 已实现波动率
cs_vol_scaled = cs_etfs.with_columns(
    [
        pl.col("close").pct_change(21).over("symbol").alias("mom_21d"),
        (
            pl.col("close").pct_change().over("symbol").rolling_std(21).over("symbol")
            * np.sqrt(252)
        ).alias("vol_21d"),
    ]
).with_columns(
    (pl.col("mom_21d") / pl.col("vol_21d").clip(1e-10, None)).alias("vol_scaled_mom"),
)

# 横截面分位数排名
cs_vol_ranked = cs_vol_scaled.with_columns(
    (
        pl.col("vol_scaled_mom").rank().over("timestamp")
        / pl.col("symbol").count().over("timestamp")
    ).alias("vol_scaled_rank"),
)

# 比较原始排名与波动率缩放后排名
print(f"Vol-scaled cross-sectional momentum ({sample_date}):")
(
    cs_vol_ranked.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "vol_21d", "vol_scaled_mom", "vol_scaled_rank"])
    .sort("vol_scaled_rank", descending=True)
)

# %% [markdown]
# **结果解读**：波动率缩放会重新排列资产。高动量但高波动的资产排名下降，
# 趋势稳定的资产排名上升。其直觉相当于在横截面上应用 Sharpe ratio。

# %% [markdown]
# ### 6.3 横截面 Z-Score
#
# Z-score 标准化假设分布近似正态。
#
# $$z_{t,i} = \frac{f_{t,i} - \mu_t}{\sigma_t}$$
#
# **稳健性**：使用中位数/MAD 代替均值/标准差，降低异常值影响。

# %%
# 每日横截面 Z-score
cs_zscored = cs_mom.with_columns(
    [
        # 标准 Z-score
        (
            (pl.col("mom_21d") - pl.col("mom_21d").mean().over("timestamp"))
            / pl.col("mom_21d").std().over("timestamp")
        ).alias("mom_zscore"),
        # 稳健 Z-score，使用中位数和 MAD
        # 对正态数据，MAD × 1.4826 ≈ σ，其中 1.4826 = 1/Φ⁻¹(3/4)
        (
            (pl.col("mom_21d") - pl.col("mom_21d").median().over("timestamp"))
            / (
                (pl.col("mom_21d") - pl.col("mom_21d").median().over("timestamp"))
                .abs()
                .median()
                .over("timestamp")
                * 1.4826
            )
        ).alias("mom_zscore_robust"),
    ]
)

# 展示一个交易日
print(f"Cross-sectional z-scores for {sample_date}:")
(
    cs_zscored.filter(pl.col("timestamp") == sample_date)
    .select(["symbol", "mom_21d", "mom_zscore", "mom_zscore_robust"])
    .sort("mom_zscore", descending=True)
)

# %% [markdown]
# ### 6.4 泄漏提示：Point-in-Time 纪律
#
# **常见泄漏模式**：
#
# 1. **使用未来数据**：计算 Z-score 时纳入未来取值
# 2. **幸存者偏差**：只包含当前成分股
# 3. **排名前视**：在数据可得前就执行排名
#
# **安全模式**：横截面操作始终使用 `.over("timestamp")`，
# 保证每个日期的统计量只使用同期数据：
#
# ```python
# # 错误：全样本 Z-score 包含未来数据
# pl.col("mom").zscore()
#
# # 正确：point-in-time 横截面 Z-score
# (pl.col("mom") - pl.col("mom").mean().over("timestamp"))
# / pl.col("mom").std().over("timestamp")
# ```

# %% [markdown]
# ## 7. 风险特征
#
# 风险特征用于刻画简单波动率之外的收益分布*形态*。
# VaR、CVaR 和 tail ratio 等尾部风险指标主要用于：
# - **仓位规模**：尾部风险上升时降低风险暴露
# - **特征条件化**：动量在厚尾与薄尾 regime 下表现不同
# - **风险调整信号**：Sharpe ratio 惩罚收益/波动比，CVaR 惩罚尾部事件

# %%
from ml4t.engineer.features.risk import (
    conditional_value_at_risk,
    downside_deviation,
    tail_ratio,
    value_at_risk,
)

risk_df = spy.with_columns(
    [
        pl.col("close").pct_change().alias("ret"),
    ]
).with_columns(
    [
        value_at_risk("ret", confidence_level=0.95, window=63).alias("var_5pct_63d"),
        conditional_value_at_risk("ret", confidence_level=0.95, window=63).alias("cvar_5pct_63d"),
        downside_deviation("ret", window=63).alias("downside_dev_63d"),
        tail_ratio("ret", confidence_level=0.95, window=63).alias("tail_ratio_63d"),
    ]
)

print("Risk features (last 10 rows):")
risk_df.select(
    ["timestamp", "var_5pct_63d", "cvar_5pct_63d", "downside_dev_63d", "tail_ratio_63d"]
).tail(10)

# %% [markdown]
# | 风险特征 | 含义 | 交易用途 |
# |-------------|----------------|-------------|
# | **VaR（5% 尾部）** | 最差 5% 日期中的最大预期损失 | 仓位规模阈值 |
# | **CVaR（5%）** | 超过 VaR 后的预期损失 | 尾部风险惩罚 |
# | **Downside Deviation** | 仅负收益的波动率 | Sortino ratio 分母 |
# | **Tail Ratio** | 右尾/左尾幅度 | 收益分布非对称性 |

# %% [markdown]
# ## 8. ML 专用变换
#
# ML 专用变换用于为树模型和线性模型准备特征：
# - **Fractional differencing**：在保留记忆性的同时使特征平稳
# - **波动率调整收益**：按近期波动率标准化

# %%
from ml4t.engineer.features.fdiff import ffdiff

# Fractional differencing 在实现平稳性的同时保留记忆性
# d=0.5 是常见起点；使用 find_optimal_d() 由数据选择参数
ffd_df = spy.with_columns(
    [
        ffdiff("close", d=0.5).alias("close_ffd_05"),
        ffdiff("close", d=1.0).alias("close_ffd_10"),  # 等价于一阶差分
    ]
)

print("Fractional differencing (d=0.5 vs d=1.0):")
ffd_df.select(["timestamp", "close", "close_ffd_05", "close_ffd_10"]).tail(10)

# %% [markdown]
# | 变换 | d 值 | 平稳性 | 记忆性 | 用途 |
# |-----------|---------|-------------|--------|----------|
# | 原序列 | 0.0 | 非平稳 | 完整 | 不直接用于 ML |
# | 分数阶差分 | 0.3-0.5 | 近似平稳 | 保留 | 树模型、回归 |
# | 一阶差分 | 1.0 | 平稳 | 丢失 | 基准比较 |
#
# 对金融时间序列，$d \approx 0.5$ 的 fractional differencing 是合理默认值。
# 它在满足多数 ML 模型平稳性要求的同时，保留纯差分序列会丢失的长期依赖。

# %% [markdown]
# **注意**：在有限截断下，`d=1.0` 只*近似*而不完全等于一阶差分。
# 截断权重序列会删除真实一阶差分隐含包含的小幅高阶 lag 系数。
# 实务中差异通常可以忽略，但比较 FFD 输出与 `pct_change()` 时需要注意。

# %% [markdown]
# **ml4t-engineer 生产 API**：使用配置驱动批处理和库版
# RSI/MACD/Bollinger 实现计算生产特征时，参见第 7 章
# `10_ml4t_library_ecosystem`。

# %% [markdown]
# ## 总结
#
# ### 特征家族选择指南
#
# | 家族 | 使用场景 | 主要考虑因素 |
# |--------|-------------|-------------------|
# | **收益** | 基础信号、动量 | 短期限使用 Skip-1 |
# | **趋势** | 趋势跟踪 | 按波动率缩放，保证可比性 |
# | **波动率** | 风险缩放、仓位规模 | Yang-Zhang 效率最高 |
# | **波动率状态** | Regime 条件化 | 需要更细粒度时使用 percentile 而非 decile |
# | **Regime 指标** | 趋势识别 | 滚动窗口、无模型 |
# | **成交量** | 流动性、信号可信度 | 使用相对值而非原始值 |
# | **风险** | 仓位规模、尾部风险 | VaR、CVaR、downside deviation |
# | **横截面** | 多资产 | 遵守 point-in-time 纪律 |
# | **ML 变换** | 平稳性 | Fractional differencing |
#
# ### 实现规则
#
# 1. **加载时统一排序**：`df.sort(["symbol", "timestamp"])`
# 2. **单次 with_columns**：一次调用完成全部变换，以便并行
# 3. **按波动率缩放以保证可比性**：原始特征会随价格水平变化
# 4. **生产环境使用库**：通过 ml4t-engineer 使用已验证实现
# 5. **横截面保持 point-in-time**：使用 `.over("timestamp")`
#
# ### 后续 Notebooks
#
# - `02_microstructure_features`：基于交易的特征（第 8.2 节）
# - `03_structural_cross_instrument_features`：Carry、跨资产与期权特征（第 8.3 节）
# - `04_fundamentals_macro_calendar`：基本面、宏观与日历特征（第 8.4 节）
