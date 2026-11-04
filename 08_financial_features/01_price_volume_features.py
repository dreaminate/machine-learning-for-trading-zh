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
# <a id="price-and-volume-feature-families"></a>
#
# # 价格与成交量特征家族
#
# **第 8 章：特征工程**
# **对应正文**：第 8.2 节 - 价格派生特征
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 展示从单个资产的价格与成交量历史中提取的**核心特征家族**。
# 这些特征是大多数量化策略中的常用工具，适用于所有可交易金融工具。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解价格与成交量数据的核心特征家族
# 2. 在显式保证时间安全的前提下实现特征，包括排序与窗口对齐
# 3. 为横截面和时间序列用途选择合适的标准化方式
# 4. 比较收盘到收盘、Parkinson、Garman-Klass 与 Yang-Zhang 波动率估计量
# 5. 构建波动率比率、百分位数、十分位数等波动率状态特征
# 6. 避免特征构造中的常见泄漏模式
#
# <a id="feature-families-covered"></a>
#
# ## 本 notebook 涵盖的特征家族
#
# | 家族 | 代表性特征 | 主要用途 |
# |--------|------------------------|--------------|
# | **收益率与期限** | 简单、对数、跳过一期、累积收益 | 基础信号 |
# | **趋势与反转** | MA 距离、回归斜率、距 MA 的距离 | 动量/均值回归 |
# | **波动率** | CC、Parkinson、GK、YZ、波动率的波动率 | 风险缩放 |
# | **波动率状态** | 波动率比率、百分位数、十分位数 | 按市场状态条件化 |
# | **成交量与流动性** | 美元成交额、相对成交量、VWAP | 交易容量信号 |
# | **风险** | VaR、CVaR、尾部比率 | 仓位规模 |
# | **横截面** | 排名、Z 分数 | 资产池标准化 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**，不使用合成数据。

# %%
"""价格与成交量特征家族：从单个资产的价格与成交量历史中提取的核心特征。"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.paths import get_chapter_dir
from utils.style import (  # 导入 utils.style 会将 ml4t Plotly 模板设为默认模板
    COLORS,
    show_plotly_with_alt,
    show_with_alt,
)

# %% tags=["parameters"]
SEED = 42
START_DATE = "2015-01-01"
# 成交量图中绘制的阈值，以及尖峰诊断使用的阈值，均以 Z-score 单位表示。
VOLUME_SPIKE_CUT = 2.0

# %% [markdown]
# <a id="feature-discovery-with-ml4t-engineer"></a>
#
# ## 使用 ml4t-engineer 发现特征
#
# 在手工构建特征前，先看看 `ml4t-engineer` 库提供了什么。其注册表包含 120 个预构建且经过验证的特征，
# 案例研究 notebook 会在第 8 至第 12 章中持续使用这些特征。
#
# 关于整个库生态（数据加载器、特征计算和评估工具）的完整介绍，
# 见第 7 章中的 `10_ml4t_library_ecosystem`。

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
# <a id="feature-metadata"></a>
#
# ### 特征元数据
#
# 注册表中的每条记录都包含自描述元数据：公式、参数、输入类型和说明。
# 无需阅读源代码即可查找这些特征。

# %%
rsi_meta = registry.get("rsi")
print(f"Feature:     {rsi_meta.name}")
print(f"Category:    {rsi_meta.category}")
print(f"Formula:     {rsi_meta.formula}")
print(f"Parameters:  {rsi_meta.parameters}")
print(f"Input type:  {rsi_meta.input_type}")

# %% [markdown]
# <a id="quick-computation"></a>
#
# ### 快速计算
#
# `compute_features()` 接受特征名称列表（使用默认参数）或字典（为每个特征设置自定义参数）。
# 后续案例研究 notebook 将持续使用该函数；下文则展示手动实现，供教学使用。

# %%
from data import load_etfs

spy_quick = load_etfs().filter(pl.col("symbol") == "SPY").sort("timestamp").tail(500)

result = compute_features(spy_quick, ["rsi", "atr", "sma"])
new_cols = [c for c in result.columns if c not in spy_quick.columns]
print(f"Computed {len(new_cols)} feature columns: {new_cols}")
result.select(["timestamp", "close"] + new_cols).tail(5)

# %% [markdown]
# 后续 notebook 会先手动构建这些特征，以解释其经济含义和实现细节，
# 然后在生产流水线中使用注册表。

# %% [markdown]
# <a id="data-loading-and-sorting"></a>
#
# ## 数据加载与排序
#
# **关键**：所有滚动/窗口操作都要求数据按时间先后排序。
# 我们在加载数据时统一完成排序，而不是在每项操作中隐式排序。

# %%
# 加载数据，并依次按 symbol、timestamp 排序；.over() 操作要求按此顺序排列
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
# <a id="returns-and-horizons"></a>
#
# ## 收益率与期限
#
# 收益率是全部动量特征的基础，主要形式如下：
#
# | 形式 | 公式 | 用途 |
# |---------|---------|----------|
# | 简单收益率 | $(P_t - P_{t-h}) / P_{t-h}$ | 标准动量 |
# | 对数收益率 | $\ln(P_t / P_{t-h})$ | 可跨期相加 |
# | 跳过一期的动量 | $r_{t-1:t-h}$ | 避免微观结构噪声 |
# | 累积收益率 | $\sum_{i=0}^{h} r_{t-i}$ | 多期信号 |

# %% [markdown]
# <a id="manual-implementation-teaching"></a>
#
# ### 手动实现（教学用途）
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
# <a id="skip-1-momentum"></a>
#
# ### 跳过一天的动量
#
# 跳过最近一个交易日，以避免微观结构反转（bid-ask bounce）。
#
# $$\text{Skip-1 Momentum}_{21d} = \frac{P_{t-1}}{P_{t-21}} - 1$$

# %%
# 跳过一期动量：计算期限收益前先执行 shift(1)
skip1_df = spy.with_columns(
    [
        # 标准 21 日动量
        pl.col("close").pct_change(21).alias("mom_21d"),
# 跳过一期：使用昨日收盘价作为分子
        ((pl.col("close").shift(1) / pl.col("close").shift(21)) - 1).alias("mom_21d_skip1"),
    ]
)

# 展示相关性；应当很高，但不会完全一致
correlation = skip1_df.drop_nulls().select(
    [pl.corr("mom_21d", "mom_21d_skip1").alias("correlation")]
)
print(f"Correlation between standard and skip-1 momentum: {correlation[0, 0]:.4f}")

# %% [markdown]
# **解读**：上方打印的相关系数足够接近 1，说明这两个序列在该期限上传递的信息非常相似。
# Skip-1 变体去掉了最近一日的微观结构噪声（bid-ask bounce），因此更适合每日调仓的策略，
# 因为这类策略中最近一次收盘价的噪声最大。

# %% [markdown]
# <a id="session-based-returns"></a>
#
# ### 基于交易时段的收益率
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

# 验证拆分：(1 + overnight) * (1 + intraday) ≈ (1 + total)
session_df = session_df.with_columns(
    ((1 + pl.col("overnight_ret")) * (1 + pl.col("intraday_ret")) - 1).alias("reconstructed")
)

print("Session return decomposition:")
session_df.select(
    ["timestamp", "overnight_ret", "intraday_ret", "total_ret", "reconstructed"]
).tail(10)

# %% [markdown]
# <a id="trend-and-reversal-features"></a>
#
# ## 趋势与反转特征
#
# 这些特征刻画当前价格相对于历史形态的位置。
#
# | 特征 | 信号类型 | 解读 |
# |---------|-------------|----------------|
# | MA 距离 | 趋势 | >0 看涨，<0 看跌 |
# | 回归斜率 | 趋势强度 | 斜率越大，趋势越强 |
# | 短期反转 | 均值回归 | 超卖/超买 |

# %% [markdown]
# <a id="ma-distance-volatility-scaled"></a>
#
# ### MA 距离（波动率缩放）
#
# 原始 MA 距离会随价格水平变化。按波动率缩放后，
# 可得到可跨资产、跨时间比较的标准化信号。
#
# $$\text{MA Distance} = \frac{P_t - SMA_{21}}{ATR_{21}}$$

# %%
from ml4t.engineer.features.volatility import atr

# 使用 ATR 缩放 MA 距离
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
# 展示 MA 距离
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
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)

fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Distance ($)", row=2, col=1)
fig.update_yaxes(title_text="Distance (ATR units)", row=3, col=1)
fig.update_xaxes(title_text="Date", row=3, col=1)
fig.update_layout(height=600, title="SPY close, raw MA distance, and MA distance in ATR units")
show_plotly_with_alt(
    fig,
    (
        "Three stacked panels sharing a date axis across 2025. The top panel plots the SPY "
        "close against a dashed simple moving average: a dip in March and April, then a "
        "climb to the end of the year. The middle panel fills the raw distance between the "
        "two in dollars around a dashed zero line, at its deepest below zero at the April "
        "low and at its highest in May. The bottom panel fills the same distance divided "
        "by ATR, in a teal that keeps the middle panel's sign and crosses zero on the same "
        "days but is scaled in ATR units rather than dollars, and whose peaks are at "
        "different relative heights: its deepest trough is the April low as in the middle "
        "panel, while its highest point is in September rather than May."
    ),
)

# %%
# 展示 ATR 作为除数后对曲线实际产生的影响，而不是假设中的影响。
_win = ma_df.tail(n)
_atr, _raw, _scaled = _win["atr_21"], _win["ma_dist_raw"], _win["ma_dist_scaled"]
print(
    f"ATR(21) over the window: {_atr.min():.2f} to {_atr.max():.2f}, a {_atr.max() / _atr.min():.1f}x spread"
)
print(f"days the two panels agree on sign: {(_raw.sign() == _scaled.sign()).mean():.3f}")
print(f"largest positive distance in dollars:   {_win['timestamp'][_raw.arg_max()]}")
print(f"largest positive distance in ATR units: {_win['timestamp'][_scaled.arg_max()]}")

# %% [markdown]
# 底部面板在窗口内的每一天都与中部面板保持相同符号，并在相同日期穿过零点，但它并不是把同一条曲线重新绘制了一遍。
# ATR 本身会在窗口内变化，上方显示了其变动幅度，因此每天都要除以不同的数值，相对高度也随之变化：
# 以美元计的最大正向距离和以 ATR 单位计的最大距离出现在不同月份，因为在平静时期较小的美元变动，
# 按该时期的典型价格区间衡量反而更大。
#
# 这正是缩放的目的。美元计价的距离无法在不同资产或市场状态之间比较：价格更高的工具会有更大的距离，
# 波动率更高时距离也会进一步变大。而以 ATR 为单位的距离表示价格相对其通常波动幅度移动了多远，
# 因此在任何工具上的含义都相同。


# %% [markdown]
# <a id="rolling-regression-slope"></a>
#
# ### 滚动回归斜率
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
            min_samples=period,
        )
        .alias(f"slope_{period}d")
    )


slope_df = rolling_regression_slope(spy, period=21)
print("Rolling regression slope (normalized %-change over 21d):")
slope_df.select(["timestamp", "close", "slope_21d"]).tail(10)

# %% [markdown]
# <a id="short-term-reversal"></a>
#
# ### 短期反转
#
# 在几天的期限内，最近跌幅最大的资产往往会上涨，反之亦然。这是与动量互补的现象。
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
# <a id="directional-persistence-distance-to-ma-in-atr-units"></a>
#
# ### 方向持续性：以 ATR 单位衡量的距 MA 距离
#
# 该特征扩展了上文的**MA 距离（波动率缩放）**，但使用不同参数，解读也不同。前者使用与 ATR 窗口相匹配的
# 快速移动平均线衡量*当前*偏离；这里则使用较慢的锚点和较短的 ATR 窗口，刻画*方向持续性*——价格沿趋势偏离
# 该锚点的距离。
#
# $$\text{dist-to-ma-atr} = \frac{P_t - MA_{50}}{ATR_{14}}$$
#
# 这里将 ATR 作为以价格单位表示的标准化尺度，而不是波动率估计量。
# 下文的**波动率特征**会说明这一区别。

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
# <a id="volatility-features"></a>
#
# ## 波动率特征
#
# 波动率主要用于：
# - **风险缩放**：按波动率调整信号
# - **仓位规模**：Kelly 准则、风险平价
# - **市场状态识别**：区分高波动与低波动环境
#
# <a id="estimator-efficiency-comparison"></a>
#
# ### 估计量效率比较
#
# | 估计量 | 相对效率 | 适用场景 |
# |-----------|------------|----------|
# | 收盘到收盘 | 1× | 基准 |
# | Parkinson（高低价） | ~5× | 仅使用最高价和最低价 |
# | Garman-Klass | ~7× | 完整 OHLC 数据 |
# | Yang-Zhang | ~8–14× | 综合表现最佳 |

# %% [markdown]
# <a id="realized-volatility-close-to-close"></a>
#
# ### 已实现波动率（收盘到收盘）
#
# $$\sigma_{CC} = \sqrt{252} \times \text{std}(r_t)$$

# %%
from ml4t.engineer.features.volatility import realized_volatility, yang_zhang_volatility

vol_df = spy.with_columns(
    pl.col("close").pct_change().alias("ret"),
).with_columns(
    [
        # 年化的收盘到收盘估计；realized_volatility 接收收益率而非价格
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
# <a id="range-based-estimators"></a>
#
# ### 基于价格区间的估计量
#
# 基于价格区间的估计量使用 OHLC 数据，效率明显高于收盘到收盘估计量。
# 主要公式如下：
#
# **Parkinson（1980）** 仅使用最高价与最低价区间：
#
# $$\hat{\sigma}^2_P = \frac{1}{4 \ln 2} (\ln H_t - \ln L_t)^2$$
#
# **Garman-Klass（1980）** 增加开盘价与收盘价信息：
#
# $$\hat{\sigma}^2_{GK} = \tfrac{1}{2} (\ln H_t - \ln L_t)^2 - (2\ln 2 - 1)(\ln C_t - \ln O_t)^2$$
#
# **注意**：ATR（平均真实波幅）衡量以价格单位表示的*区间*，
# 而不是以收益率表示的*波动率*。ATR 可用于设置止损和标准化，
# 但本身不是波动率估计量。

# %% [markdown]
# 这四种估计量各有其优势。效率列列出文献发表的渐近方差比，比较对象是收盘到收盘估计量；
# 各论文是在无漂移、无隔夜跳空的几何布朗运动假设下推导这些数值的。本 notebook 并未测量这些效率值；
# 它们说明了为何要使用区间型估计量，下面的图则展示这些假设在真实数据上会带来什么影响。
# 叠加图的图例也读取相同数值，因此表格与图表不会出现不一致。

# %%
# col、label、相对收盘到收盘估计量的已发表效率比、所需价格字段
ESTIMATORS = [
    ("vol_cc", "Close-to-Close", 1.0, "close"),
    ("vol_parkinson", "Parkinson", 5.2, "high, low"),
    ("vol_gk", "Garman-Klass", 7.4, "open, high, low, close"),
    ("vol_yz", "Yang-Zhang", 8.4, "open, high, low, close"),
]

print(f"{'Estimator':<16}{'Efficiency vs CC':>18}   Prices required")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"{_label:<16}{_eff:>17.1f}x   {_inputs}")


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
        # 收盘到收盘估计；realized_volatility 接收收益率而非价格
        realized_volatility("ret", period=21, annualize=True).alias("vol_cc"),
        # Parkinson（手动实现，直接使用 OHLC）
        parkinson_vol(period=21).alias("vol_parkinson"),
        # Garman-Klass（手动实现，直接使用 OHLC）
        garman_klass_vol(period=21).alias("vol_gk"),
        # Yang-Zhang（库实现，直接使用 OHLC，效率最高）
        yang_zhang_volatility("open", "high", "low", "close", period=21, annualize=True).alias(
            "vol_yz"
        ),
    ]
)

# %% [markdown]
# 下方四个面板共用同一纵轴范围。Plotly 的 `shared_yaxes` 只会关联同一行内的面板，不会跨行关联；
# 若不显式设置范围，顶部和底部两行会各自缩放，波动幅度最小的估计量看起来会和波动幅度最大的估计量一样高——
# 而这正是本图要比较的内容。

# %%
n = 504  # 用于可视化的最近约 2 年数据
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

fig.update_yaxes(title_text="Annualized volatility", col=1)
fig.update_xaxes(title_text="Date", row=2)
_vol_max = max(
    float(max(v for v in vol_compare_df[col].to_list()[-n:] if v is not None))
    for col in ("vol_cc", "vol_parkinson", "vol_gk", "vol_yz")
)
fig.update_yaxes(range=[0, _vol_max * 1.05])
fig.update_layout(
    height=500,
    title="Four volatility estimators on SPY, on one scale",
)
show_plotly_with_alt(
    fig,
    (
        "Four small-multiple panels of annualized SPY volatility over the same two years, "
        "one per estimator, drawn on a single shared vertical range from zero. Each panel "
        "shows the same two events, a bump in mid-2024 and a tall spike in the spring of "
        "2025, against a quiet level for the rest of the span; the mid-2024 bump is "
        "clearest in Yang-Zhang and faintest in Parkinson. The close-to-close panel "
        "reaches the highest peak of the four and is visibly the noisiest line. Parkinson "
        "and Garman-Klass peak lower and run smoother. Yang-Zhang peaks between them and "
        "the close-to-close panel, with far less day-to-day jitter than close-to-close."
    ),
)

# %% [markdown]
# **解读**：使用同一尺度后，排序清晰可见，但并非始终保持同一种排序。收盘到收盘估计量达到四者中的最高峰值，
# 曲线也最锯齿，但大多数时候它并不是最高的那条线：下方的计数逐日显示哪种估计量居于最高，
# Yang-Zhang 在该窗口的大多数日期都位居最高。Parkinson 和 Garman-Klass 从未居于最高位置，通常最低。
#
# 平滑程度与数值水平的成因不同，应把二者区分开。区间估计量更平滑，是因为当日最高价和最低价比开盘价与收盘价
# 这两个端点包含更多当日波动信息；这正是效率列所表达的结论。它们的估计值较低则另有原因，下一张图会展开说明。
#
# 本面板只展示最近两年。下方的叠加图覆盖完整历史，其中一个幅度大得多的波动事件使各估计量之间的差异
# 远大于本窗口所能显示的程度。

# %%
# 逐日确定哪种估计量位于最高和最低位置。
_cols = [c for c, _l, _e, _i in ESTIMATORS]
_w = vol_compare_df.drop_nulls(subset=_cols).tail(n)
_m = _w.select(_cols).to_numpy()
_top, _bot = _m.argmax(axis=1), _m.argmin(axis=1)
print(f"over the {len(_w)} days plotted above:")
for _j, (_col, _label, _eff, _inputs) in enumerate(ESTIMATORS):
    print(
        f"  {_label:<16} highest on {(_top == _j).mean():>6.1%} of days, "
        f"lowest on {(_bot == _j).mean():>6.1%}, peak {_m[:, _j].max():.3f}"
    )

# %% [markdown]
# <a id="four-ohlc-estimators-overlaid"></a>
#
# ### 叠加显示四种 OHLC 估计量
#
# 将四种估计量叠加到同一面板，可以直接比较它们的数值水平和时间变化差异。
# 除颜色外，线条样式也各不相同，因此在灰度打印时仍能辨认各条序列。

# %%
import matplotlib.pyplot as plt

# 准备完整历史数据，使时间窗口包含一次波动率尖峰
vol_plot = vol_compare_df.drop_nulls(subset=["vol_cc", "vol_parkinson", "vol_gk", "vol_yz"])

fig_mpl, ax = plt.subplots(figsize=(12, 5))

# 在次坐标轴绘制 SPY 收盘价，为波动率尖峰提供背景
ax2 = ax.twinx()
dates = vol_plot["timestamp"].to_list()
ax2.fill_between(dates, vol_plot["close"].to_list(), alpha=0.08, color=COLORS["neutral"])
ax2.set_ylabel("SPY Close ($)", color=COLORS["neutral"])
ax2.tick_params(axis="y", labelcolor=COLORS["neutral"])

# 主坐标轴绘制波动率估计量（转换为百分比，以便阅读）。
# 除颜色外，还使用不同线型区分四条序列，确保灰度打印时仍可辨认。
_STYLES = {
    "vol_cc": ("-", COLORS["blue"]),
    "vol_parkinson": ("--", COLORS["amber"]),
    "vol_gk": (":", COLORS["copper"]),
    "vol_yz": ("-.", COLORS["slate"]),
}

for col, label, eff, _inputs in ESTIMATORS:
    ls, color = _STYLES[col]
    vals = [v * 100 for v in vol_plot[col].to_list()]
    ax.plot(dates, vals, ls=ls, color=color, label=f"{label} (eff. {eff:.1f}\u00d7)", linewidth=1.2)

ax.set_ylabel("Annualized Volatility (%)")
ax.set_title("Rolling Volatility Estimates: Four OHLC Estimators on SPY")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_zorder(ax2.get_zorder() + 1)
ax.patch.set_visible(False)

show_with_alt(
    fig_mpl,
    (
        "A decade of annualized rolling volatility for SPY with four estimators overlaid "
        "in different line styles, the legend naming each with its efficiency relative to "
        "close-to-close. The four lines rise and fall on the same events and stay close "
        "together at quiet levels, but they separate at the peaks: the solid "
        "close-to-close line and the dash-dot Yang-Zhang line run together at the top, "
        "swapping which is higher, while the dashed Parkinson and dotted Garman-Klass "
        "lines reach only about two thirds as high. Close-to-close is the most jagged of "
        "the four. One spike in the spring of 2020 towers over the rest of the decade, "
        "reaching the top of the axis; smaller peaks stand out in 2015, 2018, 2022 and "
        "2025, and it is at these peaks that the range estimators fall furthest behind. "
        "Behind the lines the SPY close is shaded in pale grey against a second axis on "
        "the right, climbing steadily across the span."
    ),
)

# 持久化保存源数据，以便书中的图表脚本可在不重新执行本 notebook 的情况下，
# 按印刷分辨率重新渲染图表。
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
# 区间估计量的数值为何偏低。Parkinson 和 Garman-Klass 使用同一交易时段的最高价、最低价、开盘价和收盘价，
# 因此输入价格都来自交易时段内：前一日收盘到当日开盘的跳空不在输入中。由此，它们估计的是盘中收益率的
# 波动率，而收盘到收盘估计量衡量的是完整日收益率的波动率。下方的参考行直接计算盘中收益率波动率，
# 并使用与各估计量相同的分母，因此比较对象是测得的数量，而不是假设。

# %%
_ref = vol_compare_df.with_columns(
    ((pl.col("close").log() - pl.col("open").log()).rolling_std(21) * np.sqrt(252)).alias(
        "within_session"
    )
).drop_nulls([c for c, _l, _e, _i in ESTIMATORS] + ["within_session"])

print(f"median ratio to the close-to-close estimator, over {len(_ref)} days:")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"  {_label:<32} {(_ref[_col] / _ref['vol_cc']).median():.3f}")
print(
    f"  {'within-session return volatility':<32} "
    f"{(_ref['within_session'] / _ref['vol_cc']).median():.3f}"
)

print()
_peak = vol_plot.filter(pl.col("vol_cc") == pl.col("vol_cc").max())
print(f"the four estimators at the close-to-close peak, {_peak['timestamp'][0]}:")
for _col, _label, _eff, _inputs in ESTIMATORS:
    print(f"  {_label:<16} {_peak[_col][0] * 100:>5.1f}%")

# %% [markdown]
# Parkinson 和 Garman-Klass 的估计值落在盘中参考值上，并非低于收盘到收盘估计值某个噪声幅度。
# 数值水平的差异就在于：它们回答的是不同问题，而且都准确地回答了各自的问题。Yang-Zhang 则接近收盘到收盘估计量，
# 因为除区间项外，它还显式包含隔夜项；因此在峰值期间，它与收盘到收盘估计量保持接近，而另外两种则明显降低。
#
# 因此，二者的差异并非效率问题，这个区别值得记住：效率说明估计量需要多少数据才能达到给定精度，
# 但并不说明该估计量具体针对什么量达到精度。对错误的数量而言，更高效的估计量仍然是在估计错误的数量。
#
# 选哪一种取决于要建模的收益率。若关注交易时段本身，例如日内区间或日内执行风险，可使用 Parkinson 或
# Garman-Klass。若持仓跨夜，且要依据完整的日度收盘到收盘收益率进行缩放或确定仓位，那么按上表所示的差距，
# 它们的数值水平就不是合适的分母；此时可为简洁选用收盘到收盘估计量，或选用针对同一数量但噪声更低的 Yang-Zhang。

# %% [markdown]
# <a id="volatility-of-volatility-vol-of-vol"></a>
#
# ### 波动率的波动率（Vol-of-Vol）
#
# 这是波动率的二阶矩，可用于识别不稳定的市场状态。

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
# <a id="volatility-state-features"></a>
#
# ### 波动率状态特征
#
# 波动率状态特征将连续波动率转换为条件变量：
#
# - **波动率比率**（短期/长期）：识别波动扩张与收缩
# - **波动率百分位数**：当前波动率在过去 252 日中的位置
# - **波动率十分位数**：按十分位分箱，便于分组评估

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
        # 波动率比率：短期波动率除以长期波动率；大于 1 表示扩张，小于 1 表示收缩
        (pl.col("vol_short") / pl.col("vol_long").clip(1e-10, None)).alias("vol_ratio"),
    )
)

# 波动率百分位数：过去 252 日的滚动排名
vol_state_df = vol_state_df.with_columns(
    pl.col("vol_short")
    .rolling_map(
        lambda s: 100 * (s.rank().last() - 1) / max(len(s) - 1, 1),
        window_size=PERCENTILE_LOOKBACK,
        min_samples=PERCENTILE_LOOKBACK // 2,
    )
    .alias("vol_percentile")
)

# 波动率十分位数：截断至 0–9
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
# <a id="price-derived-regime-indicators"></a>
#
# ### 基于价格的市场状态指标
#
# `ml4t-engineer` 提供滚动统计检验，无需依赖参数模型即可识别市场状态变化；
# HMM 与 GARCH 将在第 9 章介绍：
#
# | 指标 | 检验/信号 | 解读 |
# |-----------|-------------|----------------|
# | **Variance Ratio** | Lo-MacKinlay 随机游走检验 | >1 表示趋势，<1 表示均值回归 |
# | **Fractal Efficiency** | Mandelbrot 效率 | 1 表示趋势，0 表示噪声 |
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
# **Fractal Efficiency**：衡量路径效率。取值为 1 表示价格沿直线移动（趋势），取值为 0 表示随机游走。
#
# **注意**：这些是完全由价格派生的*滚动窗口*市场状态指标。
# HMM、Markov-switching GARCH 等参数化市场状态模型见第 9 章。

# %% [markdown]
# <a id="volume-and-liquidity-features"></a>
#
# ## 成交量与流动性特征
#
# 成交量特征可作为以下因素的代理：
# - **关注度**：高成交量意味着发生信息事件
# - **流动性**：市场可承载的交易规模
# - **确认力度**：成交量可确认价格变动

# %% [markdown]
# <a id="dollar-volume"></a>
#
# ### 美元成交额
#
# 原始成交量无法跨资产比较；美元成交额将其转换为统一尺度。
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
# <a id="relative-volume"></a>
#
# ### 相对成交量
#
# 当前成交量相对于近期均值的比例；>1 表示交易活跃度高于均值。
#
# $$\text{Relative Volume} = \frac{V_t}{\text{SMA}_{21}(V)}$$

# %%
rel_vol_df = spy.with_columns(
    [
        (pl.col("volume") / pl.col("volume").rolling_mean(21)).alias("rel_volume"),
        # 成交量冲击：对数成交量的 Z-score
        (
            (pl.col("volume").log() - pl.col("volume").log().rolling_mean(21))
            / pl.col("volume").log().rolling_std(21)
        ).alias("volume_zscore"),
    ]
)

# %%
# 展示相对成交量特征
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
fig.add_hline(y=1, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.add_trace(
    go.Scatter(
        x=rel_vol_df["timestamp"].to_list()[-n:],
        y=rel_vol_df["volume_zscore"].to_list()[-n:],
        name="Vol Z-Score",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=3, col=1)
fig.add_hline(y=VOLUME_SPIKE_CUT, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)
fig.add_hline(y=-VOLUME_SPIKE_CUT, line_dash="dash", line_color=COLORS["negative"], row=3, col=1)

fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Rel. volume (×avg)", row=2, col=1)
fig.update_yaxes(title_text="Volume z-score", row=3, col=1)
fig.update_xaxes(title_text="Date", row=3, col=1)
fig.update_layout(height=600, title="SPY close, relative volume, and the volume z-score")
show_plotly_with_alt(
    fig,
    (
        "Three stacked panels sharing a date axis across 2024 and 2025. The top panel is "
        "the SPY close, rising over the span with a sharp dip in the spring of 2025. The "
        "middle panel fills relative volume as a multiple of its own average, oscillating "
        "around a dashed line at one with spikes reaching about three. The bottom panel "
        "plots the volume z-score with dashed red lines at plus and minus two: the series "
        "crosses the upper line perhaps a dozen times across the two years and touches the "
        "lower line rarely, so high-activity days stand out while quiet days do not."
    ),
)

# %% [markdown]
# 底部两个面板采用不同的变换，因此相同的数值阈值不会选出相同的日期。
# 应测量这种差异，而不是假设它不存在。

# %%
_v = rel_vol_df.tail(n).drop_nulls(["rel_volume", "volume_zscore"])
_z_hit = _v["volume_zscore"] > VOLUME_SPIKE_CUT
_r_hit = _v["rel_volume"] > VOLUME_SPIKE_CUT
print(f"z-score above the cut:        {_z_hit.sum()} days")
print(f"relative volume above the cut: {_r_hit.sum()} days")
print(f"flagged by both:               {(_z_hit & _r_hit).sum()} days")
_near = _v.filter((pl.col("volume_zscore") - VOLUME_SPIKE_CUT).abs() < 0.1)
if len(_near):
    print(
        f"relative volume on days whose z-score sits at the cut: "
        f"{_near['rel_volume'].min():.2f} to {_near['rel_volume'].max():.2f}"
    )
else:
    # 阈值设置得足够高时，附近可能没有交易日；空列的 min 和 max 会返回 None，而不是抛出异常，
    # 因此错误会在格式化字符串处发生。
    print(f"no day in this window has a z-score within 0.1 of {VOLUME_SPIKE_CUT}")

# %% [markdown]
# 底部两个面板表示的并非同一数量的两种单位。相对成交量用原始成交量除以其滚动均值；Z-score 则对成交量的
# **对数**进行标准化，从而压缩成交量固有的长右尾。上方的计数显示了这种差异的影响：对两种指标应用相同数值
# 阈值时，筛出的日期有重叠但并不相同；而与该 Z-score 阈值对应的相对成交量水平是一个区间，不是单个数值。
#
# 更适合将 Z-score 用作规则阈值。以对数成交量的标准差为单位设置阈值，即使不同工具的成交量离散程度不同，
# 其含义仍然相同；比例阈值则不是这样。

# %% [markdown]
# <a id="vwap-distance"></a>
#
# ### VWAP 距离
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
# **解读**：VWAP 距离为正，表示收盘价高于成交量加权平均价，因此回看期内买方压力超过卖方压力；为负则相反。
# 对日内策略而言，它是重要的均值回归锚点；对日频数据而言，它可作为成交量加权趋势的代理指标。

# %% [markdown]
# <a id="cross-sectional-normalization"></a>
#
# ## 横截面标准化
#
# 对多资产策略，原始特征无法直接比较。标准化用于在资产池内
# 构建尺度一致的信号。
#
# **注意**：如果不注意时点，横截面操作可能引入泄漏。
# 必须始终使用符合时点要求的数据。

# %% [markdown]
# <a id="cross-sectional-ranks"></a>
#
# ### 横截面排名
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
# <a id="vol-scaled-cross-sectional-momentum"></a>
#
# ### 波动率缩放的横截面动量
#
# 正文规格表中的公式是：累积收益除以已实现波动率，再计算横截面百分位排名。波动率缩放会降低高波动率驱动的动量：
# 如果两个资产涨幅相同，但其中一个的离散程度是另一个的数倍，它们的吸引力并不相同。
#
# 这里的 $\sigma_{21d}$ 是在 21 日窗口估计的年化波动率；下方 `vol_21d` 列即为该值。
# 本仓库中的 `vol_<h>d` 列都表示日收益率在 $h$ 日窗口内的标准差乘以 $\sqrt{252}$。
# 将年化因子写入公式是关键，否则该表达式与 `vol_scaled_mom` 列的值就不一致：
#
# $$\text{Vol-Scaled Mom} = \frac{r_{21d}}{\sigma_{21d}\sqrt{252}}$$
#
# 分子是 21 日累积收益，分母是年化波动率，因此该比值既不是标准化收益，也无法跨期限比较。
# 特征流水线会构造相同的数量，并将其命名为 `sharpe_<h>d`
# （`case_studies/us_equities_panel/03_financial_features.py`）；本单元沿用这一惯例。
# 分母乘以任一正数都不会改变下方的横截面百分位排名，因此 `vol_scaled_rank` 在两种情况下相同，
# 而 `vol_scaled_mom` 本身则不同。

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
# **解读**：波动率缩放会重排名次。波动率较高的高动量资产排名下降，而趋势稳定的资产排名上升。
# 这与将 Sharpe 比率的思路用于横截面的直觉相同。

# %% [markdown]
# <a id="cross-sectional-z-scores"></a>
#
# ### 横截面 Z-score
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
# <a id="leakage-warning-point-in-time-discipline"></a>
#
# ### 泄漏警告：遵守时点纪律
#
# **常见泄漏模式**：
#
# 1. **使用未来数据**：计算 Z-score 时纳入未来取值
# 2. **幸存者偏差**：只包含当前成分股
# 3. **排名前视**：在数据可得前就执行排名
#
# **安全写法**：横截面操作始终使用 `.over("timestamp")`，这样可保证每个日期的统计量只使用同期数据：
#
# ```python
# # 错误：全样本 Z-score 包含未来数据
# pl.col("mom").zscore()
#
# # 正确：符合时点要求的横截面 Z-score
# (pl.col("mom") - pl.col("mom").mean().over("timestamp"))
# / pl.col("mom").std().over("timestamp")
# ```

# %% [markdown]
# <a id="risk-features"></a>
#
# ## 风险特征
#
# 风险特征用于刻画简单波动率之外的收益分布*形态*。
# VaR、CVaR 和尾部比率等尾部风险指标主要用于：
# - **仓位规模**：尾部风险上升时降低风险暴露
# - **特征条件化**：动量在厚尾与薄尾市场状态下表现不同
# - **风险调整信号**：Sharpe 比率惩罚收益/波动比，CVaR 惩罚尾部事件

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
# | **VaR** | 在设定水平下，最差一部分交易日的亏损会超过该阈值 | 仓位规模阈值 |
# | **CVaR** | 超过 VaR 阈值后的预期亏损 | 尾部风险惩罚项 |
# | **Downside Deviation** | 仅针对负收益计算的波动率 | Sortino 比率的分母 |
# | **Tail Ratio** | 右尾与左尾的大小之比 | 收益分布的不对称性 |

# %% [markdown]
# <a id="ml-specific-transforms"></a>
#
# ## 机器学习专用变换
#
# 机器学习专用变换用于为树模型和线性模型准备特征：
# - **分数阶差分**：在保留记忆性的同时使特征平稳
# - **波动率调整收益**：按近期波动率标准化

# %%
from ml4t.engineer.features.fdiff import ffdiff

# 分数阶差分在实现平稳性的同时保留记忆性
# d=0.5 是常见起点；使用 find_optimal_d() 根据数据选择参数
ffd_df = spy.with_columns(
    [
        ffdiff("close", d=0.5).alias("close_ffd_05"),
        ffdiff("close", d=1.0).alias("close_ffd_10"),  # 等价于一阶差分
    ]
)

print("Fractional differencing (d=0.5 vs d=1.0):")
ffd_df.select(["timestamp", "close", "close_ffd_05", "close_ffd_10"]).tail(10)

# %% [markdown]
# | 变换 | 差分阶数 | 平稳性 | 记忆性 | 使用场景 |
# |-----------|--------------------|--------------|--------|----------|
# | 原始序列 | 无 | 非平稳 | 完整保留 | 不用于机器学习 |
# | 分数阶差分 | 介于不差分与完全差分之间 | 近似平稳 | 保留 | 树模型、回归模型 |
# | 一阶差分 | 完全差分 | 平稳 | 丢失 | 基准比较 |
#
# 对金融时间序列而言，将分数阶差分阶数设在该范围中间附近通常是不错的默认选择——上方计算的两个阶数界定了这一范围。
# 它既能实现大多数机器学习模型所需的平稳性，又能保留完全差分会丢失的长程依赖。

# %% [markdown]
# **注意**：有限截断下，完全差分阶数*近似*一阶差分，但并不完全等同。一阶差分隐含包含的较小高阶滞后系数
# 会被截断的权重序列舍弃。实际应用中，这一差异可以忽略不计；但将 FFD 输出与 `pct_change()` 比较时仍需留意。

# %% [markdown]
# **ml4t-engineer 生产环境 API**：使用配置驱动批处理和库版
# RSI/MACD/布林带实现计算生产特征时，参见第 7 章
# `10_ml4t_library_ecosystem`。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="feature-family-decision-guide"></a>
#
# ### 特征家族选择指南
#
# | 家族 | 使用场景 | 主要考虑因素 |
# |--------|-------------|-------------------|
# | **收益率** | 基础信号、动量 | 短期限使用跳过一期的动量 |
# | **趋势** | 趋势跟随 | 使用波动率缩放以便比较 |
# | **波动率** | 风险缩放、仓位控制 | Yang-Zhang 效率最高 |
# | **波动率状态** | 市场状态条件化 | 需要更细粒度时使用百分位数，而非十分位数 |
# | **市场状态指标** | 趋势检测 | 滚动窗口、无模型 |
# | **成交量** | 流动性、确认力度 | 使用相对成交量，而非原始成交量 |
# | **风险** | 仓位规模、尾部风险 | VaR、CVaR、下行偏差 |
# | **横截面** | 多资产策略 | 遵守时点纪律 |
# | **机器学习变换** | 平稳性 | 分数阶差分 |
#
# <a id="implementation-rules"></a>
#
# ### 实施规则
#
# 1. **加载时只排序一次**：`df.sort(["symbol", "timestamp"])`
# 2. **单次 with_columns 调用**：所有变换放在一次调用中，以支持并行执行
# 3. **使用波动率缩放以便比较**：原始特征会随价格水平变化
# 4. **生产环境使用库**：通过 ml4t-engineer 获得经过验证的实现
# 5. **横截面操作遵守时点原则**：使用 `.over("timestamp")`
#
# <a id="next-notebooks"></a>
#
# ### 后续 notebook
#
# - `02_microstructure_features`：基于成交的特征（§8.2）
# - `03_structural_cross_instrument_features`：carry、跨资产特征、期权（§8.3）
# - `04_fundamentals_macro_calendar`：基本面、宏观、日历（§8.4）
