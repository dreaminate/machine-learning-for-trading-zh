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
# <a id="maximum-favorableadverse-excursion-mfemae-analysis"></a>
#
# # 最大有利/不利变动（MFE/MAE）分析
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.2 节 - 标签工程
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 为三重障碍参数选择提供**经验依据**。
# 我们通过分析实际价格变动来确定合适阈值，而不是随意指定障碍宽度。
#
# <a id="key-questions-answered"></a>
#
# ## 要回答的问题
#
# 1. 价格反转前，通常会沿有利方向移动多远？
# 2. 价格恢复前，通常会沿不利方向移动多远？
# 3. 不同资产类别和波动状态下，这些分布有何差异？
# 4. 怎样的障碍宽度既能捕捉有意义的价格变动，又不会频繁止损？
#
# <a id="mfemae-definitions"></a>
#
# ## MFE/MAE 定义
#
# 最大有利变动（MFE）和最大不利变动（MAE）由 John Sweeney 在 *Campaign Trading*（1996）中提出，
# 用于分析交易管理。对于在时点 $t$ 入场、持有期为 $H$ 的**多头**交易：
#
# $$\text{MFE}(t) = \max_{u \in [t+1, t+H]} \left( \frac{\text{high}(u)}{\text{entry}(t)} - 1 \right)$$
#
# $$\text{MAE}(t) = \max_{u \in [t+1, t+H]} \left( 1 - \frac{\text{low}(u)}{\text{entry}(t)} \right)$$
#
# **注意**：按定义，MFE 和 MAE 均为非负值。对**空头**持仓，定义方向相反：
# MFE 使用最低价表示有利的下跌，MAE 使用最高价表示不利的上涨。
#
# 窗口从 $t+1$ 开始。入场在第 $t$ 根 K 线的收盘价成交，因此第 $t$ 根 K 线自身的最高价和最低价已经出现：
# 计入它们会把持仓未经历过的价格变动也算进去，并使 $H$ 根 K 线的持有期覆盖 $H+1$ 根 K 线。
# 这样算出的两种极值都会偏大，且偏差并不对称，因为收盘价在第 $t$ 根 K 线区间中的位置决定哪一侧偏大。
#
# <a id="data-coverage"></a>
#
# ## 数据覆盖范围
#
# - **ETF 资产池**（日频）：使用 SPY 代表股票市场风险暴露
# - **Crypto Premium**（小时频）：使用 BTC 进行高波动资产比较
# - **CME 期货**（日频）：使用 ES 代表机构交易场景
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `03_label_methods`：其中定义的三重障碍标签，其参数由本 notebook 通过实证分析加以论证。
# - 熟悉 OHLCV K 线数据和 ATR（采用 Wilder 平滑的真实波幅）。
# - 熟悉 Polars 的 `max_horizontal` / `min_horizontal` 操作以及向前移位得到的列。

# %%
"""最大有利与不利变动：用于障碍校准的 ATR 标准化交易路径分析。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.excursion import analyze_excursions
from ml4t.engineer.config.labeling import LabelingConfig
from ml4t.engineer.features.volatility import atr as library_atr
from ml4t.engineer.labeling import triple_barrier_labels
from plotly.subplots import make_subplots

from data import load_cme_futures, load_crypto_perps, load_etfs
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入时激活 ml4t 的 Plotly 模板和项目调色板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
ETF_START_DATE = "2015-01-01"
CRYPTO_START_DATE = "2021-01-01"
FUTURES_START_DATE = "2015-01-01"
ETF_HORIZON = 21  # 交易日
CRYPTO_HORIZON = 8  # 小时；对应一个资金费率周期
FUTURES_HORIZON = 21  # 交易日
HIST_CLIP_Q = 0.995  # 用于确定共享直方图范围的上分位数
SAVE_OUTPUT = True

# %%
# JSON 导出目录
CHAPTER_DIR = get_chapter_dir(7)
set_global_seeds(SEED)
OUTPUT_DIR = CHAPTER_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# %% [markdown]
# <a id="vectorized-mfemae-computation"></a>
#
# ## 向量化计算 MFE/MAE
#
# 我们使用 Polars 的 `max_horizontal` 和 `min_horizontal` 函数，无需 Python 循环即可计算
# 前瞻极值。该方法会构造 $H$ 个移位列，移位量从 $-1$ 到 $-H$，从而排除入场 K 线；计算和内存
# 复杂度为 $O(n \times H)$。虽然采用向量化操作（没有 Python 循环），内存占用仍会随持有期增长。
# 对于很长的持有期，可使用等价的反向滚动形式
# `high.shift(-1).reverse().rolling_max(H).reverse()`；注意必须保留 `shift(-1)`，否则窗口会重新
# 从第 $t$ 根 K 线开始，并再次纳入入场前的极值。


# %%
def compute_mfe_mae(
    prices: pl.DataFrame,
    timestamp_col: str,
    close_col: str,
    horizon_bars: int,
    high_col: str = "high",
    low_col: str = "low",
    side: Literal[1, -1] = 1,
    unit: Literal["pct", "decimal"] = "pct",
) -> pl.DataFrame:
    """
    计算最大有利变动（MFE）和最大不利变动（MAE）。

    以下定义适用于 side=1、在 close(t) 入场的多头持仓：
    - MFE(t) = max_{u in [t+1, t+h]} (high(u)/entry(t) - 1)
    - MAE(t) = max_{u in [t+1, t+h]} (1 - low(u)/entry(t))

    窗口从 ``t+1`` 而非 ``t`` 开始。入场在第 ``t`` 根 K 线的收盘价成交时，该 K 线自身的
    最高价和最低价已经成为过去；计入它们会把持仓不可能经历的价格变动计算在内，并放大两种变动幅度。
    这样还会使窗口长度变为 ``h+1`` 根 K 线，而调用方要求的长度是 ``h``。

    对空头持仓（side=-1），有利与不利方向互换。

    结果下限截为 0，以符合变动幅度非负的标准定义。

    参数
    ----------
    prices : pl.DataFrame
        包含 timestamp、high、low、close 字段的 OHLCV 数据
    timestamp_col : str
        时间戳字段名称
    close_col : str
        收盘价字段名称，用作入场价格
    horizon_bars : int
        前瞻窗口包含的 K 线根数
    high_col : str
        最高价字段名称，默认值："high"
    low_col : str
        最低价字段名称，默认值："low"
    side : {1, -1}
        交易方向：1 表示多头，-1 表示空头
    unit : {"pct", "decimal"}
        输出格式："pct" 表示百分数，"decimal" 表示原始小数

    返回
    -------
    pl.DataFrame
        字段包括 timestamp、mfe_pct（或 mfe）、mae_pct（或 mae）、
        final_return_pct（或 final_return）
    """
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive")
    if side not in (1, -1):
        raise ValueError("side must be 1 (long) or -1 (short)")

    df = prices.sort(timestamp_col)

    # 若没有 high/low 字段，则使用 close 字段
    effective_high_col = high_col if high_col in df.columns else close_col
    effective_low_col = low_col if low_col in df.columns else close_col

    # 使用横向运算计算前瞻窗口内的最高价和最低价。
    # 对于适中的持有期，这种向量化方法效率较高。
    #
    # k 从 1 开始，而非 0：入场价是第 t 根 K 线的收盘价，因此该 K 线自身的最高价
    # 和最低价都发生在入场前。详见文档字符串。
    forward_high = pl.max_horizontal(
        [pl.col(effective_high_col).shift(-k) for k in range(1, horizon_bars + 1)]
    )
    forward_low = pl.min_horizontal(
        [pl.col(effective_low_col).shift(-k) for k in range(1, horizon_bars + 1)]
    )

    entry = pl.col(close_col)
    exit_ = pl.col(close_col).shift(-horizon_bars)

    # 多头公式
    long_mfe = (forward_high / entry - 1.0).clip(lower_bound=0.0)
    long_mae = (1.0 - forward_low / entry).clip(lower_bound=0.0)
    long_final = exit_ / entry - 1.0

    # 空头公式，有利与不利方向互换
    short_mfe = (1.0 - forward_low / entry).clip(lower_bound=0.0)
    short_mae = (forward_high / entry - 1.0).clip(lower_bound=0.0)
    short_final = 1.0 - exit_ / entry

    # 根据 side 参数选择公式
    mfe = pl.when(pl.lit(side) == 1).then(long_mfe).otherwise(short_mfe)
    mae = pl.when(pl.lit(side) == 1).then(long_mae).otherwise(short_mae)
    final_ret = pl.when(pl.lit(side) == 1).then(long_final).otherwise(short_final)

    scale = 100.0 if unit == "pct" else 1.0

    # 根据 unit 参数确定输出字段名
    mfe_name = "mfe_pct" if unit == "pct" else "mfe"
    mae_name = "mae_pct" if unit == "pct" else "mae"
    final_name = "final_return_pct" if unit == "pct" else "final_return"

    out = df.select(
        [
            pl.col(timestamp_col).alias("timestamp"),
            (mfe * scale).alias(mfe_name),
            (mae * scale).alias(mae_name),
            (final_ret * scale).alias(final_name),
        ]
    ).drop_nulls()

    return out


# %% [markdown]
# <a id="atr-computation"></a>
#
# ## ATR 计算
#
# 使用 Wilder 平滑的**真实波幅**，并计入跳空：
#
# $$TR_t = \max\left( H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}| \right)$$
#
# $$ATR_t = \frac{n-1}{n} ATR_{t-1} + \frac{1}{n} TR_t$$
#
# Wilder 平滑等价于 $\alpha = 1/n$ 的 EMA。


# %%
def compute_atr(
    prices: pl.DataFrame,
    timestamp_col: str,
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
    period: int = 14,
    unit: Literal["price", "pct"] = "pct",
) -> pl.DataFrame:
    """
    使用真实波幅和 Wilder 平滑计算 ATR。

    参数
    ----------
    prices : pl.DataFrame
        OHLCV 数据
    timestamp_col : str
        时间戳字段名称
    high_col, low_col, close_col : str
        OHLC 数据字段名称
    period : int
        平滑期，默认 14，即 Wilder 原始设定
    unit : {"price", "pct"}
        输出格式："price" 表示绝对 ATR，"pct" 表示 ATR/close * 100

    返回
    -------
    pl.DataFrame
        字段包括 timestamp、atr，以及可选的 atr_pct
    """
    if period <= 0:
        raise ValueError("period must be positive")

    df = prices.sort(timestamp_col)

    # 真实波幅：取 H-L、|H-prev_close|、|L-prev_close| 三者的最大值
    prev_close = pl.col(close_col).shift(1)
    tr = pl.max_horizontal(
        [
            (pl.col(high_col) - pl.col(low_col)).abs(),
            (pl.col(high_col) - prev_close).abs(),
            (pl.col(low_col) - prev_close).abs(),
        ]
    ).alias("true_range")

    # Wilder 平滑：等价于 alpha = 1/period 的 EMA
    atr = tr.ewm_mean(alpha=1.0 / period, adjust=False).alias("atr")

    out = df.with_columns([tr, atr]).select(
        [pl.col(timestamp_col).alias("timestamp"), pl.col("atr"), pl.col(close_col)]
    )

    if unit == "pct":
        out = out.with_columns([(pl.col("atr") / pl.col(close_col) * 100.0).alias("atr_pct")])

    return out.drop_nulls().select(["timestamp", "atr"] + (["atr_pct"] if unit == "pct" else []))


# %%
def compute_percentiles(series: pl.Series, percentiles: list[float]) -> dict[float, float]:
    """计算序列分位数。"""
    return {p: float(series.quantile(p / 100)) for p in percentiles}


# %% [markdown]
# <a id="library-atr-ml4t-engineer"></a>
#
# ### 库中的 ATR：ml4t-engineer
#
# 上方的手工 `compute_atr()` 实现用于讲解 Wilder 平滑。`ml4t-engineer`
# 提供了相同的算法，并处理边界情况、支持面板数据，是 TA-Lib `ATR()` 函数的一种现代 Python 替代实现。

# %% [markdown]
# <a id="etf-analysis-daily"></a>
#
# ## ETF 分析（日频）
#
# 首先使用 SPY 代表低波动的日频资产。

# %%
try:
    etfs = load_etfs()

    # 重点分析 SPY
    spy = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")

    # 筛选日期范围
    spy = spy.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(ETF_START_DATE, "%Y-%m-%d")).cast(spy["timestamp"].dtype)
    )

    print(f"SPY daily data: {len(spy):,} bars")
    print(f"Date range: {spy['timestamp'].min()} to {spy['timestamp'].max()}")

except Exception as e:
    print(f"ETF data not found - skipping: {e}")
    spy = None

# %% [markdown]
# <a id="mfemae-computation-over-the-etf-horizon"></a>
#
# ### ETF 持有期内的 MFE/MAE 计算

# %%
spy_mfe_mae = None
spy_atr = None

if spy is not None:
    spy_mfe_mae = compute_mfe_mae(spy, "timestamp", "close", ETF_HORIZON, unit="pct", side=1)

    print(f"SPY MFE/MAE Statistics ({ETF_HORIZON}d horizon, n={len(spy_mfe_mae):,}):")
    print(
        f"  MFE mean: {spy_mfe_mae['mfe_pct'].mean():.2f}%  median: {spy_mfe_mae['mfe_pct'].median():.2f}%"
    )
    print(
        f"  MAE mean: {spy_mfe_mae['mae_pct'].mean():.2f}%  median: {spy_mfe_mae['mae_pct'].median():.2f}%"
    )

    # 用于选择障碍宽度的分位数
    mfe_pctls = compute_percentiles(spy_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    mae_pctls = compute_percentiles(spy_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    print(f"\nMFE Percentiles: {mfe_pctls}")
    print(f"MAE Percentiles: {mae_pctls}")

# %% [markdown]
# <a id="atr-comparison-manual-vs-library"></a>
#
# ### ATR 对比：手工实现与库实现
#
# 下方打印常见的 "TP=2xATR, SL=1xATR"，**仅供比较**，并非建议。请结合建议表根据实测变动幅度推导出的结果来看：
# 本图支持的止损宽度超过 3 倍 ATR，而不是 1 倍。

# %%
if spy is not None:
    spy_atr = compute_atr(spy, "timestamp", period=14, unit="pct")
    avg_atr = float(spy_atr["atr_pct"].mean())
    print(f"SPY 14-day ATR: {avg_atr:.2f}% (average)")
    print(
        f"Conventional rule of thumb, for comparison only: "
        f"TP=2xATR ({avg_atr * 2:.2f}%), SL=1xATR ({avg_atr:.2f}%)"
    )

    # 比较库实现的 ATR
    lib_atr_values = library_atr(
        spy["high"].to_numpy(),
        spy["low"].to_numpy(),
        spy["close"].to_numpy(),
        period=14,
    )
    lib_atr_avg = float(np.nanmean(lib_atr_values / spy["close"].to_numpy() * 100))
    print(f"  Library ATR (ml4t-engineer): {lib_atr_avg:.2f}%")
    print(f"  Difference: {abs(avg_atr - lib_atr_avg):.4f}pp")

# %% [markdown]
# <a id="etf-mfemae-distribution"></a>
#
# ### ETF 的 MFE/MAE 分布

# %% [markdown]
# 两个面板共用 x 轴和 y 轴范围。该图旨在比较两者，若各面板使用独立坐标轴，就无法进行有效比较：Plotly 默认会分别按每个直方图自身的范围缩放，
# 因此较窄的分布会被画得和较宽的分布一样宽。共享范围的上限取延伸更远的序列对应的 `HIST_CLIP_Q` 分位数，这样既能清楚显示主体分布，
# 也不会让少数危机时期的观测值决定坐标尺度。

# %%
if spy_mfe_mae is not None:
    SPY_HIST_MAX = max(
        float(spy_mfe_mae["mfe_pct"].quantile(HIST_CLIP_Q)),
        float(spy_mfe_mae["mae_pct"].quantile(HIST_CLIP_Q)),
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Favorable (MFE)", "Adverse (MAE)"],
        shared_yaxes=True,
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mfe_pct"].to_numpy(),
            xbins=dict(start=0, end=SPY_HIST_MAX, size=SPY_HIST_MAX / 50),
            name="MFE",
            marker_color=COLORS["positive"],
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mae_pct"].to_numpy(),
            xbins=dict(start=0, end=SPY_HIST_MAX, size=SPY_HIST_MAX / 50),
            name="MAE",
            marker_color=COLORS["negative"],
        ),
        row=1,
        col=2,
    )

    # 添加中位数标记，使读者能直接从图中看出本节所比较的内容。
    for col, median in ((1, mfe_pctls[50]), (2, mae_pctls[50])):
        fig.add_vline(
            x=median,
            line_dash="dash",
            line_color=COLORS["neutral"],
            row=1,
            col=col,
            annotation_text="median",
            annotation_font_size=10,
        )

    fig.update_layout(
        title=f"SPY {ETF_HORIZON}-day favorable and adverse excursions",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", range=[0, SPY_HIST_MAX], row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", range=[0, SPY_HIST_MAX], row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    show_plotly_with_alt(
        fig,
        alt=(
            "Two histograms side by side on a shared excursion axis running from zero to "
            "about twenty-five percent and a shared count axis, with a dashed median line "
            "in each. The left panel, favorable excursions in green, is a broad right-"
            "skewed hump whose mode sits near two and a half percent and whose median line "
            "falls just past three percent. The right panel, adverse excursions in red, is "
            "far more sharply peaked at zero - its first bar is more than twice the tallest "
            "bar on the left - and its median line sits near two percent. Both tail out to "
            "roughly fifteen percent, and the adverse tail is the heavier of the two."
        ),
    )

# %% [markdown]
# 两种分布的差异并非仅看中位数就能说明。典型的有利变动更大：上方打印的 SPY MFE 中位数高于 MAE 中位数。但不利变动在零附近更加集中，
# 同时尾部更厚，因此在分布更远端，顺序会反过来——不利变动的 p90 高于有利变动的 p90。因此，按 MFE 分布设定止盈、按 MAE 分布设定止损时，
# 两者的比率会随分位数变化；这就是建议表在多个分位数上分别报告两者，而不是只给出一个盈亏比的原因。

# %% [markdown]
# <a id="crypto-analysis-hourly"></a>
#
# ## 加密货币分析（小时频）
#
# 加密货币波动率更高，因此需要更宽的障碍。

# %%
try:
    crypto = load_crypto_perps()

    # 重点分析 BTC
    btc = crypto.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

    # 筛选近期数据，并转换字面量以匹配字段数据类型
    btc = btc.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(CRYPTO_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            btc["timestamp"].dtype
        )
    )

    print(f"BTC hourly data: {len(btc):,} bars")
    print(f"Date range: {btc['timestamp'].min()} to {btc['timestamp'].max()}")

    btc_mfe_mae = compute_mfe_mae(btc, "timestamp", "close", CRYPTO_HORIZON, unit="pct", side=1)

    # 汇总统计量
    print(f"\nBTC MFE/MAE Statistics ({CRYPTO_HORIZON}h horizon, n={len(btc_mfe_mae):,}):")
    print(f"  MFE mean: {btc_mfe_mae['mfe_pct'].mean():.2f}%")
    print(f"  MFE median: {btc_mfe_mae['mfe_pct'].median():.2f}%")
    print(f"  MAE mean: {btc_mfe_mae['mae_pct'].mean():.2f}%")
    print(f"  MAE median: {btc_mfe_mae['mae_pct'].median():.2f}%")

    # 用于选择障碍宽度的分位数
    btc_mfe_pctls = compute_percentiles(btc_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    btc_mae_pctls = compute_percentiles(btc_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    print(f"\nMFE Percentiles: {btc_mfe_pctls}")
    print(f"MAE Percentiles: {btc_mae_pctls}")

except Exception as e:
    print(f"Crypto data not found - skipping: {e}")
    btc_mfe_mae = None

# %% [markdown]
# <a id="crypto-mfemae-distribution"></a>
#
# ### 加密货币的 MFE/MAE 分布

# %%
if btc_mfe_mae is not None:
    # 与上方 SPY 面板使用相同范围，原因相同。
    BTC_HIST_MAX = max(
        float(btc_mfe_mae["mfe_pct"].quantile(HIST_CLIP_Q)),
        float(btc_mfe_mae["mae_pct"].quantile(HIST_CLIP_Q)),
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Favorable (MFE)", "Adverse (MAE)"],
        shared_yaxes=True,
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mfe_pct"].to_numpy(),
            xbins=dict(start=0, end=BTC_HIST_MAX, size=BTC_HIST_MAX / 50),
            name="MFE",
            marker_color=COLORS["positive"],
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mae_pct"].to_numpy(),
            xbins=dict(start=0, end=BTC_HIST_MAX, size=BTC_HIST_MAX / 50),
            name="MAE",
            marker_color=COLORS["negative"],
        ),
        row=1,
        col=2,
    )

# %% [markdown]
# 每个面板都标出各自的第 75 百分位参考线。此前，这条线固定在 2%，理由是“来自加密货币常见设置”——在这个主张应测量而非假定障碍宽度的
# notebook 里，2%只是一个被断言为典型值的整数百分数。
# 后续校准以实测的 p75 为准；分别绘制每个面板对应的数值，才能检验两者是否对称。

# %%
if btc_mfe_mae is not None:
    for col, pctl in ((1, btc_mfe_pctls[75]), (2, btc_mae_pctls[75])):
        fig.add_vline(
            x=pctl,
            line_dash="dash",
            line_color=COLORS["copper"],
            row=1,
            col=col,
            annotation_text="75th pctl",
            annotation_font_size=10,
        )

    fig.update_layout(
        title=f"BTC {CRYPTO_HORIZON}-hour favorable and adverse excursions",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", range=[0, BTC_HIST_MAX], row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", range=[0, BTC_HIST_MAX], row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    show_plotly_with_alt(
        fig,
        alt=(
            "Two histograms side by side on a shared excursion axis from zero to about "
            "nine percent and a shared count axis, with a dashed 75th-percentile line in "
            "each. The left panel holds favorable excursions in green and the right panel "
            "adverse excursions in red. Both decay steeply from a maximum in the first bin "
            "of roughly six thousand observations and both thin to nothing by seven "
            "percent. The two dashed lines stand at almost the same place, a little under "
            "two percent, and the two shapes are hard to tell apart by eye."
        ),
    )

# %% [markdown]
# 上方打印的两个 BTC 面板几乎可以互换：有利和不利变动的中位数精确到小数点后两位都一致，第 75 百分位也一样。在八小时窗口内，
# 永续合约向任一方向的变动幅度相近，这正是对称障碍组合所假定的情形；上方的日频股票面板则并非如此。请注意，这一结论针对的是当前期限，
# 而不是加密货币本身：SPY 和 ES 面板中的不对称是在二十一个交易日内形成的，漂移需要时间才能相对于离散程度累积起来。

# %% [markdown]
# <a id="futures-analysis-daily"></a>
#
# ## 期货分析（日频）
#
# 期货涉及机构资金流和换月因素。
#
# `load_cme_futures` 对每个交易时段和期限各返回一行；期限 0、1、2 会使每个交易时段有三行。`compute_mfe_mae` 会按照传入的行顺序，
# 使用 `shift(-k)` 遍历前瞻窗口。因此，若不先过滤，窗口会跨越三个不同合约，而不是沿时间向前遍历同一个合约，所有变动幅度统计都会偏大。
# 这些统计结果会导出到 `mfe_mae_summary.json`，作为章节中障碍宽度参考值的来源，所以必须先执行下方过滤，再排序。

# %%
try:
    es = load_cme_futures(products=["ES"])

    # 统一时间戳字段；日频数据使用 session_date
    if "session_date" in es.columns:
        es = es.rename({"session_date": "timestamp"})
    elif "ts_event" in es.columns:
        es = es.rename({"ts_event": "timestamp"})
    elif "date" in es.columns:
        es = es.rename({"date": "timestamp"})
    # 仅保留近月合约，并在排序前过滤——参见此单元上方的说明。
    if "tenor" in es.columns:
        n_before = len(es)
        es = es.filter(pl.col("tenor") == 0)
        print(f"Front contract only: {len(es):,} of {n_before:,} rows (tenors 1 and 2 dropped)")

    es = es.sort("timestamp")

    # 筛选日期范围，并转换字面量以匹配字段数据类型
    es = es.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(FUTURES_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            es["timestamp"].dtype
        )
    )

    print(f"ES futures data: {len(es):,} bars")
    print(f"Date range: {es['timestamp'].min()} to {es['timestamp'].max()}")

    # 使用经过换月调整的价格序列（adj_*）计算变动幅度，避免把换月跳空记为有利或不利变动。
    es_mfe_mae = compute_mfe_mae(
        es,
        "timestamp",
        "adj_close",
        FUTURES_HORIZON,
        high_col="adj_high",
        low_col="adj_low",
        unit="pct",
        side=1,
    )

    # 汇总统计量
    print(f"\nES MFE/MAE Statistics ({FUTURES_HORIZON}d horizon, n={len(es_mfe_mae):,}):")
    print(f"  MFE mean: {es_mfe_mae['mfe_pct'].mean():.2f}%")
    print(f"  MFE median: {es_mfe_mae['mfe_pct'].median():.2f}%")
    print(f"  MAE mean: {es_mfe_mae['mae_pct'].mean():.2f}%")
    print(f"  MAE median: {es_mfe_mae['mae_pct'].median():.2f}%")

    es_mfe_pctls = compute_percentiles(es_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    es_mae_pctls = compute_percentiles(es_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])
    print(f"\nMFE Percentiles: {es_mfe_pctls}")
    print(f"MAE Percentiles: {es_mae_pctls}")

    es_atr = compute_atr(
        es, "timestamp", high_col="adj_high", low_col="adj_low", close_col="adj_close", unit="pct"
    )
    es_avg_atr = float(es_atr["atr_pct"].mean())
    print(f"\nES 14-day ATR: {es_avg_atr:.2f}% (average)")

except Exception as e:
    print(f"Futures data not found - skipping: {e}")
    es_mfe_mae = None
    es_atr = None
    es_avg_atr = None

# %% [markdown]
# <a id="mfemae-scatter-plot"></a>
#
# ## MFE/MAE 散点图
#
# 散点图用于观察联合分布，并帮助识别候选障碍矩形区域。

# %%
if spy_mfe_mae is not None:
    # 为保证绘图性能进行抽样：散点超过 10k+ 时渲染较慢且会相互遮挡。
    sample_size = min(2000, len(spy_mfe_mae))
    sample = spy_mfe_mae.sample(sample_size, seed=SEED)

    # 固定坐标轴范围，保证结果可复现
    x_max = float(spy_mfe_mae["mae_pct"].quantile(0.99))
    y_max = float(spy_mfe_mae["mfe_pct"].quantile(0.99))

    fig = go.Figure()

    # 绘制散点图：增大标记并降低不透明度，使打印效果更清晰。
    fig.add_trace(
        go.Scatter(
            x=sample["mae_pct"].to_numpy(),
            y=sample["mfe_pct"].to_numpy(),
            mode="markers",
            marker=dict(size=5, opacity=0.3, color=COLORS["neutral"]),
            name="Observations",
        )
    )

# %%
if spy_mfe_mae is not None:
    # 为每个分位数层级使用不同线型；通过 yshift 错开三个竖直的 MAE 标签，
    # 避免它们在顶部坐标轴处重叠。
    pctl_styles = [
        (50, COLORS["blue"], "solid", "p50", 0),
        (75, COLORS["copper"], "dash", "p75", -16),
        (90, COLORS["neutral"], "dot", "p90", -32),
    ]

    for pctl, color, dash, label, yshift in pctl_styles:
        mae_val = float(spy_mfe_mae["mae_pct"].quantile(pctl / 100))
        mfe_val = float(spy_mfe_mae["mfe_pct"].quantile(pctl / 100))

        # MFE 阈值水平线，即止盈线
        fig.add_hline(
            y=mfe_val,
            line_dash=dash,
            line_color=color,
            line_width=1.5,
            annotation_text=f"MFE {label}: {mfe_val:.1f}%",
            annotation_font_size=10,
        )

        # MAE 阈值竖线，即止损线
        fig.add_vline(
            x=mae_val,
            line_dash=dash,
            line_color=color,
            line_width=1.5,
            annotation_text=f"MAE {label}: {mae_val:.1f}%",
            annotation_font_size=10,
            annotation_yshift=yshift,
        )

    fig.update_layout(
        title=f"SPY {ETF_HORIZON}-day excursions, with percentile cuts on each axis",
        xaxis_title="Maximum Adverse Excursion (%)",
        yaxis_title="Maximum Favorable Excursion (%)",
        xaxis_range=[0, x_max],
        yaxis_range=[0, y_max],
        height=500,
        width=600,
        font=dict(size=12),
    )
    show_plotly_with_alt(
        fig,
        alt=(
            "A scatter of 2,000 sampled SPY entries with the maximum adverse excursion on "
            "the horizontal axis, zero to about sixteen percent, and the maximum favorable "
            "excursion on the vertical, zero to about twelve percent. Six labelled "
            "reference lines cross the plot: three horizontal at the 50th, 75th and 90th "
            "percentiles of the favorable distribution and three vertical at the same "
            "percentiles of the adverse one. Points crowd into the lower-left corner "
            "against both median lines and thin out steadily outward, with no visible "
            "diagonal structure - a large favorable excursion does not predict a small "
            "adverse one. The adverse percentile lines are spaced much further apart than "
            "the favorable ones, so the adverse axis stretches faster into its tail."
        ),
    )

# %% [markdown]
# 散点云中没有对角线，这正是该图要说明的。样本并未被分成一路上涨而没有回撤的“好”交易，以及反过来的“坏”交易：大多数 K 线在一个方向上
# 走得较远时，也会在另一个方向上移动一段距离；联合分布中不存在一个障碍矩形，既保留有利变动又排除不利变动。障碍选择决定的是先截断两种
# 变动中的哪一侧，而不是把样本划分为只上涨和只下跌的交易。
#
# 参考线的间距体现了另一层信息。有利变动的分位数彼此接近，而不利变动的分位数更分散。因此，将止损从中位数提高到第 90 百分位，
# 比将止盈按相同的分位数跨度提高能留出更多空间。这正是下方建议表所依据的分布形态。

# %% [markdown]
# <a id="regime-conditional-analysis"></a>
#
# ## 按市场状态分组分析
#
# 障碍的有效性会随市场状态变化。高波动时期需要更宽的障碍，以避免过早止损。

# %%
if spy_mfe_mae is not None and spy_atr is not None:
    # 将 MFE/MAE 与 ATR 合并，用于按市场状态分组
    spy_regime = spy_mfe_mae.join(
        spy_atr.select(["timestamp", "atr_pct"]),
        on="timestamp",
        how="left",
    ).drop_nulls()

    # 根据 ATR 分位数定义市场状态分组
    low_vol_thresh = spy_regime["atr_pct"].quantile(0.33)
    high_vol_thresh = spy_regime["atr_pct"].quantile(0.67)

    spy_regime = spy_regime.with_columns(
        [
            pl.when(pl.col("atr_pct") <= low_vol_thresh)
            .then(pl.lit("Low Vol"))
            .when(pl.col("atr_pct") >= high_vol_thresh)
            .then(pl.lit("High Vol"))
            .otherwise(pl.lit("Normal"))
            .alias("regime")
        ]
    )

    print("\n=== Regime-Conditional Analysis (SPY) ===")
    for regime in ["Low Vol", "Normal", "High Vol"]:
        regime_data = spy_regime.filter(pl.col("regime") == regime)
        if len(regime_data) > 50:
            print(f"\n{regime} (n={len(regime_data):,}):")
            print(f"  MFE median: {regime_data['mfe_pct'].median():.2f}%")
            print(f"  MAE median: {regime_data['mae_pct'].median():.2f}%")
            print(f"  ATR avg: {regime_data['atr_pct'].mean():.2f}%")

# %% [markdown]
# <a id="barrier-validation-via-hit-type-analysis"></a>
#
# ## 通过触发类型分析验证障碍设置
#
# 仅凭 MFE/MAE 无法判断哪条障碍最先触发。
# 这里运行三重障碍标签，并检查触发类型分布进行验证。

# %% [markdown]
# 下方障碍宽度取自实测变动幅度的分位数，而不是整数值，这正是本 notebook 的目的：*不随意指定障碍宽度，而是分析实际价格变动幅度*。
# 止盈取自 MFE 分布，止损取自 MAE 分布，且使用相同分位数，因此每个标签都能指出其参数所依据的量。

# %%
if spy is not None:
    configs = [
        (f"{label} (p{p})", mfe_pctls[p] / 100, mae_pctls[p] / 100)
        for label, p in (("Tight", 50), ("Medium", 75), ("Wide", 90))
    ]

    print("Barrier widths derived from SPY's own excursion distribution:")
    for name, tp, sl in configs:
        print(f"  {name}: TP={tp:.2%} (MFE), SL={sl:.2%} (MAE)")

    print(f"\n=== Barrier Hit Validation (SPY {ETF_HORIZON}d) ===")

    # triple_barrier_labels 要求 Datetime 类型的时间戳，因此先转换为 numpy 格式
    spy_dt = spy.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))

    for name, tp, sl in configs:
        config = LabelingConfig.triple_barrier(
            upper_barrier=tp,
            lower_barrier=sl,
            max_holding_period=ETF_HORIZON,
            side=1,
        )

        labels = triple_barrier_labels(spy_dt, config=config, price_col="close")

        # 触发类型分布
        hit_dist = labels.group_by("barrier_hit").len().sort("barrier_hit")

        # 结算时间统计
        if "resolution_time" in labels.columns:
            avg_res_time = labels["resolution_time"].mean()
        else:
            avg_res_time = None

        print(f"\n{name} (TP={tp:.1%}, SL={sl:.1%}):")
        for row in hit_dist.iter_rows(named=True):
            pct = row["len"] / len(labels) * 100
            print(f"  {row['barrier_hit']}: {row['len']:,} ({pct:.1f}%)")

        if avg_res_time:
            print(f"  Avg resolution: {avg_res_time:.1f} bars")

# %% [markdown]
# <a id="recommendations-summary"></a>
#
# ## 建议汇总
#
# 每种工具的障碍宽度都取自其自身变动幅度分布的同一分位数，因此止盈值从 MFE 中读取，止损值从 MAE 中读取。下表由实测分位数生成，
# 而非手工填入；这正是本练习的意义：障碍宽度是对价格移动距离的判断，而本 notebook 实际测量了价格移动的距离。
#
# 对两种日频工具，下表还报告波动率缩放止损所用的 ATR 倍数。该倍数是逐笔比值 `MAE(t) / ATR(t)` 的第 75 百分位，**不是** p75 变动幅度除以平均
# ATR。两者数值不同，只有前者回答了 ATR 缩放止损所提出的问题。止损设为 `k x ATR(t)` 时，每天都会重新调整；因此，第 75 百分位上需要满足的是
# 这个*比值*。将一个汇总值除以另一个汇总值，得到的只是典型值之比，没有考虑 ATR 与其缩放的变动幅度会共同变化。这个倍数是实测分布的*结果*，
# 而不是输入参数；因此它会因工具而异，而不是预先选定一个整数倍数。


# %%
def atr_scaled_stop_multiple(
    mfe_mae: pl.DataFrame, atr: pl.DataFrame, quantile: float = 0.75
) -> float | None:
    """MAE(t) / ATR(t) 的 p75，即波动率缩放止损所需的倍数。"""
    joined = mfe_mae.join(atr.select(["timestamp", "atr_pct"]), on="timestamp", how="inner")
    ratio = (
        joined.filter(pl.col("atr_pct") > 0)
        .select((pl.col("mae_pct") / pl.col("atr_pct")).alias("r"))
        .drop_nulls()["r"]
    )
    return float(ratio.quantile(quantile)) if len(ratio) else None


barrier_rows = []

if spy_mfe_mae is not None:
    barrier_rows.append(
        (
            "ETF (SPY)",
            f"{ETF_HORIZON}d",
            mfe_pctls,
            mae_pctls,
            atr_scaled_stop_multiple(spy_mfe_mae, spy_atr),
        )
    )
if btc_mfe_mae is not None:
    btc_mfe_pctls = compute_percentiles(btc_mfe_mae["mfe_pct"], [50, 75])
    btc_mae_pctls = compute_percentiles(btc_mfe_mae["mae_pct"], [50, 75])
    barrier_rows.append(("Crypto (BTC)", f"{CRYPTO_HORIZON}h", btc_mfe_pctls, btc_mae_pctls, None))
if es_mfe_mae is not None:
    barrier_rows.append(
        (
            "Futures (ES)",
            f"{FUTURES_HORIZON}d",
            es_mfe_pctls,
            es_mae_pctls,
            atr_scaled_stop_multiple(es_mfe_mae, es_atr),
        )
    )

print("Barrier widths derived from each instrument's own excursion distribution\n")
header = f"{'Instrument':<14}{'Horizon':<9}{'TP p50':>8}{'SL p50':>8}{'TP p75':>8}{'SL p75':>8}"
print(header + f"{'stop, p75 of MAE/ATR':>23}")
print("-" * (len(header) + 23))
for name, horizon, mfe_p, mae_p, stop_mult in barrier_rows:
    line = (
        f"{name:<14}{horizon:<9}"
        f"{mfe_p[50]:>7.2f}%{mae_p[50]:>7.2f}%{mfe_p[75]:>7.2f}%{mae_p[75]:>7.2f}%"
    )
    line += f"{stop_mult:>22.2f}x" if stop_mult is not None else f"{'n/a':>23}"
    print(line)

if spy_mfe_mae is not None and es_mfe_mae is not None:
    if ETF_HORIZON == FUTURES_HORIZON:
        print(f"\nES vs SPY adverse excursions, same {FUTURES_HORIZON}-day horizon:")
    else:
        print(
            f"\nES vs SPY adverse excursions - NOT comparable, SPY is over "
            f"{ETF_HORIZON} days and ES over {FUTURES_HORIZON}:"
        )
    for label, q in (("median", 50), ("p75", 75)):
        print(
            f"  MAE {label:<7} SPY ({ETF_HORIZON}d) {mae_pctls[q]:.2f}%"
            f"   ES ({FUTURES_HORIZON}d) {es_mae_pctls[q]:.2f}%"
        )

# %% [markdown]
# **表格说明了什么。** BTC 在一个资金费率周期内的变动幅度，比日频工具在一个交易月内的幅度小一个数量级；差异来自持有期限，而非资产类别：
# 资金费率周期固定了持有期，因此在那里使用固定百分比障碍是可行的。对 SPY 和 ES，第 75 百分位的不利变动所对应的止损宽度比 1 倍 ATR **更宽**；
# 因此，若实现时直接采用整数值 `1xATR` 止损，普通价格波动就会触发止损。
#
# 请注意上方打印的 ES 与 SPY 比较：只有两种工具使用相同持有期时，这一比较才成立；持有期不同时，打印结果会予以说明。在当前设定的持有期下，
# ES 在两个分位数上的不利变动都比 SPY 更宽，因此“股指期货应比对应 ETF 设置*更紧*的止损”这一直觉与实测结果相矛盾。这与**通过触发类型分析
# 验证障碍设置**一节中止盈与止损的顺序问题属于同一类陷阱：看似合理的不对称是凭直觉断言出来的，而非测量得出，结果方向恰好相反。

# %% [markdown]
# **主要发现：**
#
# 1. 障碍宽度取决于具体工具和持有期，而非资产类别；打印出的表格就是校准结果，并会随数据重新计算。
# 2. 按市场状态分组比选择工具更重要：分组表显示，高波动率三分位组的变动幅度约为低波动率组的两倍，这一比率大于 SPY 与 ES 之间的任何差距。
# 3. ATR 缩放障碍能够适应这种市场状态变化；只有在持有期较短且由外部固定的情况下，固定百分比障碍才有充分依据。

# %% [markdown]
# <a id="export-statistics-for-documentation"></a>
#
# ## 导出统计量供正文引用
#
# 保存汇总统计，供章节正文引用。

# %%
# 汇编汇总统计
summary = {
    "generated_at": datetime.now(UTC).isoformat(),
    "horizons": {
        "etf_spy": ETF_HORIZON,
        "crypto_btc": CRYPTO_HORIZON,
        "futures_es": FUTURES_HORIZON,
    },
    "datasets": {},
}

if spy_mfe_mae is not None:
    summary["datasets"][f"etf_spy_{ETF_HORIZON}d"] = {
        "n_observations": len(spy_mfe_mae),
        "mfe_median": float(spy_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(spy_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(spy_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(spy_mfe_mae["mae_pct"].median()),
        "mae_75th": float(spy_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(spy_mfe_mae["mae_pct"].quantile(0.90)),
    }
    if spy_atr is not None:
        summary["datasets"][f"etf_spy_{ETF_HORIZON}d"]["atr_pct_avg"] = float(
            spy_atr["atr_pct"].mean()
        )

# %%
# BTC 与 ES 汇总统计
if btc_mfe_mae is not None:
    summary["datasets"][f"crypto_btc_{CRYPTO_HORIZON}h"] = {
        "n_observations": len(btc_mfe_mae),
        "mfe_median": float(btc_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(btc_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(btc_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(btc_mfe_mae["mae_pct"].median()),
        "mae_75th": float(btc_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(btc_mfe_mae["mae_pct"].quantile(0.90)),
    }

if es_mfe_mae is not None:
    summary["datasets"][f"futures_es_{FUTURES_HORIZON}d"] = {
        "n_observations": len(es_mfe_mae),
        "mfe_median": float(es_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(es_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(es_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(es_mfe_mae["mae_pct"].median()),
        "mae_75th": float(es_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(es_mfe_mae["mae_pct"].quantile(0.90)),
    }

# %%
# 输出摘要
print("\n=== Summary Statistics for Chapter Reference ===")
for dataset, stats in summary.get("datasets", {}).items():
    print(f"\n{dataset}:")
    for k, v in stats.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")

# 保存为 JSON，供章节正文引用
if SAVE_OUTPUT:
    output_path = OUTPUT_DIR / "mfe_mae_summary.json"
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to: {output_path}")

# %% [markdown]
# <a id="multi-horizon-excursion-analysis"></a>
#
# ## 多期限变动幅度分析
#
# 上方的手工实现一次只分析一个持有期。`ml4t-diagnostic` 提供 `analyze_excursions()`，可在一次调用中分析多个持有期，
# 便于比较不同持有期下的障碍宽度。

# %%
if spy is not None:
    spy_close = spy["close"]
    # 已声明的 ETF 持有期始终会出现在结果中，因此下方比较表一定有对应行可读。
    horizons = sorted({5, 10, ETF_HORIZON, 2 * ETF_HORIZON})
    result = analyze_excursions(
        spy_close,
        horizons=horizons,
        percentiles=[25, 50, 75, 90],
    )

    print(f"Multi-Horizon Excursion Analysis (SPY) - observations: {result.n_samples:,}")

    multi_horizon_rows = [
        {
            "horizon_days": h,
            "mfe_p50_pct": round(result.get_percentile(h, 50, "mfe") * 100, 2),
            "mfe_p75_pct": round(result.get_percentile(h, 75, "mfe") * 100, 2),
            "mae_p50_pct": round(result.get_percentile(h, 50, "mae") * 100, 2),
            "mae_p75_pct": round(result.get_percentile(h, 75, "mae") * 100, 2),
        }
        for h in horizons
    ]
    multi_horizon_df = pl.DataFrame(multi_horizon_rows)
    display(multi_horizon_df)

# %% [markdown]
# 上表采用了两种口径。**ETF 分析**中的手工 MFE/MAE 部分会将两种变动幅度都截为非负值，因此不利变动以正百分比表示。`analyze_excursions` 库则将不利
# 变动报告为*带符号*的偏差（价格低于入场价时为负），因此 `mae_p50_pct` 会显示负值。两种口径都有效；障碍校准只需要变动幅度的绝对值。两种结果
# 接近但并不完全相同：库使用收盘价测量变动幅度，而手工部分使用日内最高价/最低价，因此手工计算的幅度更宽（下方对比会量化差异）。

# %%
# 比较手工单期限实现与库的多期限实现
if spy_mfe_mae is not None:
    print(f"--- Manual vs Library ({ETF_HORIZON}d horizon) ---")
    manual_mfe_50 = spy_mfe_mae["mfe_pct"].quantile(0.5)
    library_mfe_50 = result.get_percentile(ETF_HORIZON, 50, "mfe") * 100
    manual_mae_50 = spy_mfe_mae["mae_pct"].quantile(0.5)
    library_mae_50_abs = abs(result.get_percentile(ETF_HORIZON, 50, "mae") * 100)
    print(f"Manual  MFE p50 (uses high):  {manual_mfe_50:.2f}%")
    print(f"Library MFE p50 (uses close): {library_mfe_50:.2f}%")
    print(f"Manual  |MAE| p50 (uses low):   {manual_mae_50:.2f}%")
    print(f"Library |MAE| p50 (uses close): {library_mae_50_abs:.2f}%")
    print(
        "\nManual uses high/low prices for intraday extremes; the library uses "
        "close prices only. High/low captures wider excursions and is the "
        "more appropriate reference for barrier-width selection."
    )

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# 本 notebook 为三重障碍参数提供了经验依据：
#
# 1. **向量化 MFE/MAE**：使用 Polars 横向运算高效计算
# 2. **ATR**：使用 Wilder 平滑的真实波幅
# 3. **非负变动幅度**：按定义将 MFE/MAE 下限截为 0
# 4. **按市场状态分析**：高波动时期需要更宽的障碍
# 5. **通过触发类型验证**：使用触发分布检验障碍宽度
#
# <a id="key-results"></a>
#
# ### 主要结果
#
# - **障碍宽度由测量得出，而非主观选定**：触发类型验证使用 MFE 和 MAE 分位数确定宽度，建议表按工具分别报告；重新运行会重新校准，而不是确认手工填入的数值。
# - **实际不对称方向与直觉相反**：在第 90 百分位处，SPY 的止损宽于止盈；ES 的不利变动也比 SPY 更宽，两者都与常见说法相反。
# - **波动率缩放**：日频策略需要采用；若持有期较短且由外部固定（例如加密货币的资金费率周期），其重要性较低。
#
# <a id="production-usage"></a>
#
# ### 生产环境用法
#
# 章节引用使用导出的 `mfe_mae_summary.json`。
# 自定义校准时，使用目标资产和期限重新运行本 notebook。
