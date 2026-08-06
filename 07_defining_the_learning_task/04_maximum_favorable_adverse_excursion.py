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
# # 最大有利/不利变动（MFE/MAE）分析
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.2 节 - 标签工程
#
# ## 目的
#
# 本 notebook 为 triple-barrier 参数选择提供**经验依据**。
# 不直接指定任意 barrier 宽度，而是分析实际价格变动来确定合理阈值。
#
# ## 需要回答的问题
#
# 1. 价格反转前，通常会沿有利方向运行多远？
# 2. 价格恢复前，通常会沿不利方向运行多远？
# 3. 不同资产类别和波动率 regime 下，这些分布有何差异？
# 4. 怎样的 barrier 宽度既能捕捉有意义的价格变动，又不会频繁止损？
#
# ## MFE/MAE 定义
#
# Maximum Favorable Excursion（MFE，最大有利变动）与 Maximum Adverse Excursion
# （MAE，最大不利变动）由 John Sweeney 在 *Campaign Trading*（1996）中提出，
# 用于分析交易管理。对时点 $t$ 入场、持有期为 $H$ 的**多头**交易：
#
# $$\text{MFE}(t) = \max_{u \in [t, t+H]} \left( \frac{\text{high}(u)}{\text{entry}(t)} - 1 \right)$$
#
# $$\text{MAE}(t) = \max_{u \in [t, t+H]} \left( 1 - \frac{\text{low}(u)}{\text{entry}(t)} \right)$$
#
# **注意**：按定义，MFE 和 MAE 均为非负值。对**空头**持仓，定义方向相反：
# MFE 使用最低价表示有利的下跌，MAE 使用最高价表示不利的上涨。
#
# ## 数据覆盖
#
# - **ETF Universe**（日频）：使用 SPY 代表股票风险暴露
# - **Crypto Premium**（小时频）：使用 BTC 进行高波动资产比较
# - **CME Futures**（日频）：使用 ES 代表机构交易场景
#
# ## 前置知识
#
# - `03_label_methods`：定义 triple-barrier 标签；本 notebook 为其参数提供经验依据
# - 熟悉 OHLCV bar 数据和 ATR，即使用 Wilder 平滑的 true range
# - 熟悉 Polars `max_horizontal`、`min_horizontal` 与前向 shift 字段

# %%
"""最大有利和不利变动：用于 barrier 校准的 ATR 标准化交易路径分析。"""

from __future__ import annotations

import json
import warnings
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

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
ETF_START_DATE = "2015-01-01"
CRYPTO_START_DATE = "2021-01-01"
FUTURES_START_DATE = "2015-01-01"
SAVE_OUTPUT = True

# %%
# JSON 导出目录
CHAPTER_DIR = get_chapter_dir(7)
set_global_seeds(SEED)
OUTPUT_DIR = CHAPTER_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


# %% [markdown]
# ## 1. 向量化 MFE/MAE 计算
#
# 这里使用 Polars 的 `max_horizontal` 和 `min_horizontal`，在不写 Python 循环的情况下
# 计算前瞻极值。该方法会构建 $H+1$ 个 shift 字段，计算量和内存复杂度均为
# $O(n \times H)$。虽然已经向量化，但内存占用仍随期限增加。期限很长时，
# 可考虑反向滚动方法：`high.reverse().rolling_max(H+1).reverse()`。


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

    当 side=1 时，按多头持仓定义：
    - MFE(t) = max_{u in [t, t+h]} (high(u)/entry(t) - 1)
    - MAE(t) = max_{u in [t, t+h]} (1 - low(u)/entry(t))

    对空头持仓（side=-1），有利与不利方向互换。

    结果下限截为 0，以符合 excursion 非负的标准定义。

    参数
    ----------
    prices : pl.DataFrame
        包含 timestamp、high、low、close 字段的 OHLCV 数据
    timestamp_col : str
        时间戳字段名称
    close_col : str
        收盘价字段名称，用作入场价格
    horizon_bars : int
        前瞻窗口包含的 bars 数量
    high_col : str
        最高价字段名称，默认为 `"high"`
    low_col : str
        最低价字段名称，默认为 `"low"`
    side : {1, -1}
        交易方向：1 表示多头，-1 表示空头
    unit : {"pct", "decimal"}
        输出格式：`"pct"` 表示百分数，`"decimal"` 表示原始小数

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

    # 缺少 high/low 时使用 close
    effective_high_col = high_col if high_col in df.columns else close_col
    effective_low_col = low_col if low_col in df.columns else close_col

    # 使用横向运算计算前瞻最高价和最低价
    # 对适中期限，该向量化方法效率较高
    forward_high = pl.max_horizontal(
        [pl.col(effective_high_col).shift(-k) for k in range(horizon_bars + 1)]
    )
    forward_low = pl.min_horizontal(
        [pl.col(effective_low_col).shift(-k) for k in range(horizon_bars + 1)]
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

    # 根据 side 选择公式
    mfe = pl.when(pl.lit(side) == 1).then(long_mfe).otherwise(short_mfe)
    mae = pl.when(pl.lit(side) == 1).then(long_mae).otherwise(short_mae)
    final_ret = pl.when(pl.lit(side) == 1).then(long_final).otherwise(short_final)

    scale = 100.0 if unit == "pct" else 1.0

    # 根据 unit 确定输出字段名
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
# ## 2. ATR 计算
#
# 使用 Wilder 平滑的 **True Range**，并计入跳空：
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
    使用 true range 和 Wilder 平滑计算 ATR。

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
        输出格式：`"price"` 表示绝对 ATR，`"pct"` 表示 ATR/close × 100

    返回
    -------
    pl.DataFrame
        字段包括 timestamp、atr，以及可选的 atr_pct
    """
    if period <= 0:
        raise ValueError("period must be positive")

    df = prices.sort(timestamp_col)

    # True Range：取 H-L、|H-prev_close|、|L-prev_close| 三者最大值
    prev_close = pl.col(close_col).shift(1)
    tr = pl.max_horizontal(
        [
            (pl.col(high_col) - pl.col(low_col)).abs(),
            (pl.col(high_col) - prev_close).abs(),
            (pl.col(low_col) - prev_close).abs(),
        ]
    ).alias("true_range")

    # Wilder 平滑：alpha = 1/period 的 EMA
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
# ### 2.1 库实现的 ATR：ml4t-engineer
#
# 上述手工 `compute_atr()` 用于讲解 Wilder 平滑。`ml4t-engineer` 提供相同算法，
# 并处理边界情况、支持面板数据，可作为 TA-Lib `ATR()` 的现代 Python 替代方案。

# %% [markdown]
# ## 3. ETF 分析（日频）
#
# 首先使用 SPY 代表低波动日频资产。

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
# ### MFE/MAE 计算（21 日期限）

# %%
spy_mfe_mae = None
spy_atr = None

if spy is not None:
    etf_horizon = 21  # 交易日
    spy_mfe_mae = compute_mfe_mae(spy, "timestamp", "close", etf_horizon, unit="pct", side=1)

    print(f"SPY MFE/MAE Statistics (21d horizon, n={len(spy_mfe_mae):,}):")
    print(
        f"  MFE mean: {spy_mfe_mae['mfe_pct'].mean():.2f}%  median: {spy_mfe_mae['mfe_pct'].median():.2f}%"
    )
    print(
        f"  MAE mean: {spy_mfe_mae['mae_pct'].mean():.2f}%  median: {spy_mfe_mae['mae_pct'].median():.2f}%"
    )

    # 用于选择 barrier 的分位数
    mfe_pctls = compute_percentiles(spy_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    mae_pctls = compute_percentiles(spy_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    print(f"\nMFE Percentiles: {mfe_pctls}")
    print(f"MAE Percentiles: {mae_pctls}")

# %% [markdown]
# ### ATR 比较：手工实现与库实现

# %%
if spy is not None:
    spy_atr = compute_atr(spy, "timestamp", period=14, unit="pct")
    avg_atr = float(spy_atr["atr_pct"].mean())
    print(f"SPY 14-day ATR: {avg_atr:.2f}% (average)")
    print(f"Suggested starting point: TP=2xATR ({avg_atr * 2:.2f}%), SL=1xATR ({avg_atr:.2f}%)")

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
# ### ETF MFE/MAE 分布

# %%
if spy_mfe_mae is not None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Maximum Favorable Excursion (MFE)", "Maximum Adverse Excursion (MAE)"],
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mfe_pct"].to_numpy(),
            nbinsx=50,
            name="MFE",
            marker_color="#3b82f6",
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=spy_mfe_mae["mae_pct"].to_numpy(),
            nbinsx=50,
            name="MAE",
            marker_color="#f97316",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=f"SPY MFE/MAE Distribution ({etf_horizon}d Horizon)",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    fig.show()

# %% [markdown]
# ## 4. Crypto 分析（小时频）
#
# Crypto 波动率更高，因此需要更宽的 barriers。

# %%
try:
    crypto = load_crypto_perps()

    # 重点分析 BTC
    btc = crypto.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

    # 筛选近期数据，并转换 literal 以匹配字段数据类型
    btc = btc.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(CRYPTO_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            btc["timestamp"].dtype
        )
    )

    print(f"BTC hourly data: {len(btc):,} bars")
    print(f"Date range: {btc['timestamp'].min()} to {btc['timestamp'].max()}")

    # 计算 8 小时期限的 MFE/MAE，与 funding rate 周期一致
    crypto_horizon = 8  # 小时
    btc_mfe_mae = compute_mfe_mae(btc, "timestamp", "close", crypto_horizon, unit="pct", side=1)

    # 汇总统计
    print(f"\nBTC MFE/MAE Statistics (8h horizon, n={len(btc_mfe_mae):,}):")
    print(f"  MFE mean: {btc_mfe_mae['mfe_pct'].mean():.2f}%")
    print(f"  MFE median: {btc_mfe_mae['mfe_pct'].median():.2f}%")
    print(f"  MAE mean: {btc_mfe_mae['mae_pct'].mean():.2f}%")
    print(f"  MAE median: {btc_mfe_mae['mae_pct'].median():.2f}%")

    # 用于选择 barrier 的分位数
    btc_mfe_pctls = compute_percentiles(btc_mfe_mae["mfe_pct"], [25, 50, 75, 90, 95])
    btc_mae_pctls = compute_percentiles(btc_mfe_mae["mae_pct"], [25, 50, 75, 90, 95])

    print(f"\nMFE Percentiles: {btc_mfe_pctls}")
    print(f"MAE Percentiles: {btc_mae_pctls}")

except Exception as e:
    print(f"Crypto data not found - skipping: {e}")
    btc_mfe_mae = None

# %% [markdown]
# ### Crypto MFE/MAE 分布

# %%
if btc_mfe_mae is not None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Maximum Favorable Excursion (MFE)", "Maximum Adverse Excursion (MAE)"],
    )

    # MFE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mfe_pct"].to_numpy(),
            nbinsx=50,
            name="MFE",
            marker_color="#3b82f6",
        ),
        row=1,
        col=1,
    )

    # MAE 直方图
    fig.add_trace(
        go.Histogram(
            x=btc_mfe_mae["mae_pct"].to_numpy(),
            nbinsx=50,
            name="MAE",
            marker_color="#f97316",
        ),
        row=1,
        col=2,
    )

# %%
if btc_mfe_mae is not None:
    # 添加 barrier 参考线，典型 crypto 设置为 2%
    fig.add_vline(
        x=2.0, line_dash="dash", line_color="blue", row=1, col=1, annotation_text="2% barrier"
    )
    fig.add_vline(
        x=2.0, line_dash="dash", line_color="blue", row=1, col=2, annotation_text="2% barrier"
    )

    fig.update_layout(
        title=f"BTC MFE/MAE Distribution ({crypto_horizon}h Horizon)",
        showlegend=False,
        height=400,
    )
    fig.update_xaxes(title_text="Excursion (%)", row=1, col=1)
    fig.update_xaxes(title_text="Excursion (%)", row=1, col=2)
    fig.update_yaxes(title_text="Count", row=1, col=1)

    fig.show()

# %% [markdown]
# ## 5. Futures 分析（日频）
#
# Futures 分析需要考虑机构资金流和换月问题。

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
    es = es.sort("timestamp")

    # 筛选日期范围，并转换 literal 以匹配字段数据类型
    es = es.filter(
        pl.col("timestamp")
        >= pl.lit(datetime.strptime(FUTURES_START_DATE, "%Y-%m-%d").replace(tzinfo=UTC)).cast(
            es["timestamp"].dtype
        )
    )

    print(f"ES futures data: {len(es):,} bars")
    print(f"Date range: {es['timestamp'].min()} to {es['timestamp'].max()}")

    # 计算 21 日期限的 MFE/MAE
    futures_horizon = 21
    es_mfe_mae = compute_mfe_mae(es, "timestamp", "close", futures_horizon, unit="pct", side=1)

    # 汇总统计
    print(f"\nES MFE/MAE Statistics (21d horizon, n={len(es_mfe_mae):,}):")
    print(f"  MFE mean: {es_mfe_mae['mfe_pct'].mean():.2f}%")
    print(f"  MFE median: {es_mfe_mae['mfe_pct'].median():.2f}%")
    print(f"  MAE mean: {es_mfe_mae['mae_pct'].mean():.2f}%")
    print(f"  MAE median: {es_mfe_mae['mae_pct'].median():.2f}%")

except Exception as e:
    print(f"Futures data not found - skipping: {e}")
    es_mfe_mae = None

# %% [markdown]
# ## 6. MFE/MAE 散点图
#
# 散点图用于观察联合分布，并帮助识别候选 barrier 矩形区域。

# %%
if spy_mfe_mae is not None:
    # 为保证绘图性能进行抽样；超过 1 万个点时散点图较慢
    sample_size = min(2000, len(spy_mfe_mae))
    sample = spy_mfe_mae.sample(sample_size, seed=SEED)

    # 固定坐标轴范围，保证结果可复现
    x_max = float(spy_mfe_mae["mae_pct"].quantile(0.99))
    y_max = float(spy_mfe_mae["mfe_pct"].quantile(0.99))

    fig = go.Figure()

    # 散点图使用较大标记和较低不透明度，保证打印清晰度
    fig.add_trace(
        go.Scatter(
            x=sample["mae_pct"].to_numpy(),
            y=sample["mfe_pct"].to_numpy(),
            mode="markers",
            marker=dict(size=5, opacity=0.3, color="#636363"),
            name="Observations",
        )
    )

# %%
if spy_mfe_mae is not None:
    # 使用色觉友好配色，并用不同线型区分分位数水平
    pctl_styles = [
        (50, "#2166ac", "solid", "p50"),
        (75, "#d6604d", "dash", "p75"),
        (90, "#1a1a1a", "dot", "p90"),
    ]

    for pctl, color, dash, label in pctl_styles:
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
        )

    fig.update_layout(
        title="MFE vs MAE with Percentile Barriers (SPY 21d)",
        xaxis_title="Maximum Adverse Excursion (%)",
        yaxis_title="Maximum Favorable Excursion (%)",
        xaxis_range=[0, x_max],
        yaxis_range=[0, y_max],
        height=500,
        width=600,
        font=dict(size=12),
    )
    fig.show()

# %% [markdown]
# ## 7. 按 Regime 分析
#
# Barrier 有效性会随市场 regime 变化。高波动时期需要更宽的 barriers，
# 以避免过早止损。

# %%
if spy_mfe_mae is not None and spy_atr is not None:
    # 将 MFE/MAE 与 ATR 合并，用于按 regime 分组
    spy_regime = spy_mfe_mae.join(
        spy_atr.select(["timestamp", "atr_pct"]),
        on="timestamp",
        how="left",
    ).drop_nulls()

    # 根据 ATR 分位数定义 regimes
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
# ## 8. 通过触发类型分析验证 Barrier
#
# 仅凭 MFE/MAE 无法判断哪条 barrier 最先触发。
# 这里运行 triple-barrier，并检查触发类型分布进行验证。

# %%
if spy is not None:
    # 根据分位数分析测试不同 barrier 宽度
    configs = [
        ("Tight (p50)", 0.02, 0.01),
        ("Medium (p75)", 0.04, 0.02),
        ("Wide (p90)", 0.06, 0.03),
    ]

    print("\n=== Barrier Hit Validation (SPY 21d) ===")

    # triple_barrier_labels 要求 Datetime 时间戳，因此先执行 numpy 转换
    spy_dt = spy.with_columns(pl.col("timestamp").cast(pl.Datetime("ms")))

    for name, tp, sl in configs:
        config = LabelingConfig.triple_barrier(
            upper_barrier=tp,
            lower_barrier=sl,
            max_holding_period=21,
            side=1,
        )

        labels = triple_barrier_labels(spy_dt, config=config, price_col="close")

        # 触发类型分布
        hit_dist = labels.group_by("barrier_hit").len().sort("barrier_hit")

        # Resolution time 统计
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
# ## 9. 参数建议汇总
#
# 根据 MFE/MAE 分析，以下 triple-barrier 参数有经验依据：
#
# | 数据集 | 期限 | Upper | Lower | 依据 |
# |--------------|---------|---------|---------|-----------------------------------|
# | ETF（SPY） | 21d | 2xATR | 1xATR | 适应波动率 regime |
# | Crypto（BTC） | 8h | ~1% | ~1% | 接近 MFE/MAE 中位数（约 0.9%） |
# | Futures（ES） | 21d | 1.5xATR | 1xATR | 针对机构资金流使用较窄宽度 |
#
# **主要结论：**
#
# 1. ETF 日频 ATR 平均约 1.3%，2xATR 止盈可以覆盖多数价格变动
# 2. Crypto 8 小时 MFE/MAE 中位数约 0.9%，较窄 barrier 与 funding rate 周期匹配
# 3. Regime 会产生显著影响：高波动期 excursion 宽度约为低波动期的两倍
# 4. 日频策略建议使用 ATR-scaled barriers；高频策略可以使用固定 barrier

# %% [markdown]
# ## 10. 导出文档用统计结果
#
# 保存汇总统计，供章节正文引用。

# %%
# 汇编汇总统计
summary = {
    "generated_at": datetime.now(UTC).isoformat(),
    "horizons": {
        "etf_spy": 21,
        "crypto_btc": 8,
        "futures_es": 21,
    },
    "datasets": {},
}

if spy_mfe_mae is not None:
    summary["datasets"]["etf_spy_21d"] = {
        "n_observations": len(spy_mfe_mae),
        "mfe_median": float(spy_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(spy_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(spy_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(spy_mfe_mae["mae_pct"].median()),
        "mae_75th": float(spy_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(spy_mfe_mae["mae_pct"].quantile(0.90)),
    }
    if spy_atr is not None:
        summary["datasets"]["etf_spy_21d"]["atr_pct_avg"] = float(spy_atr["atr_pct"].mean())

# %%
# BTC 与 ES 汇总统计
if btc_mfe_mae is not None:
    summary["datasets"]["crypto_btc_8h"] = {
        "n_observations": len(btc_mfe_mae),
        "mfe_median": float(btc_mfe_mae["mfe_pct"].median()),
        "mfe_75th": float(btc_mfe_mae["mfe_pct"].quantile(0.75)),
        "mfe_90th": float(btc_mfe_mae["mfe_pct"].quantile(0.90)),
        "mae_median": float(btc_mfe_mae["mae_pct"].median()),
        "mae_75th": float(btc_mfe_mae["mae_pct"].quantile(0.75)),
        "mae_90th": float(btc_mfe_mae["mae_pct"].quantile(0.90)),
    }

if es_mfe_mae is not None:
    summary["datasets"]["futures_es_21d"] = {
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
# ## 11. 多期限 Excursion 分析
#
# 上述手工实现每次只分析一个期限。`ml4t-diagnostic` 提供
# `analyze_excursions()`，可在一次调用中完成多期限分析，
# 便于比较不同持有期对应的 barrier 宽度。

# %%
if spy is not None:
    spy_close = spy["close"]
    horizons = [5, 10, 21, 42]
    result = analyze_excursions(
        spy_close,
        horizons=horizons,
        percentiles=[25, 50, 75, 90],
    )

    print(f"Multi-Horizon Excursion Analysis (SPY) — observations: {result.n_samples:,}")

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
# 上表使用了两种口径。第 3 节手工 MFE/MAE 会将两类 excursion 的下限截为零，
# 因而不利变动以正百分比报告。`analyze_excursions` 库则将不利变动报告为
# *带符号*偏差，价格跌破入场价时为负，因此 `mae_p50_pct` 显示负值。
# 两种口径均有效；barrier 校准只需要幅度，所以两者的绝对值一致。

# %%
# 比较手工单期限实现与库的多期限实现
if spy_mfe_mae is not None:
    print("--- Manual vs Library (21d horizon) ---")
    manual_mfe_50 = spy_mfe_mae["mfe_pct"].quantile(0.5)
    library_mfe_50 = result.get_percentile(21, 50, "mfe") * 100
    manual_mae_50 = spy_mfe_mae["mae_pct"].quantile(0.5)
    library_mae_50_abs = abs(result.get_percentile(21, 50, "mae") * 100)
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
# ## 总结
#
# 本 notebook 为 triple-barrier 参数提供了经验依据：
#
# 1. **向量化 MFE/MAE**：使用 Polars 横向运算高效计算
# 2. **ATR**：使用 Wilder 平滑的 true range
# 3. **非负 excursion**：按定义将 MFE/MAE 下限截为 0
# 4. **按 regime 分析**：高波动时期需要更宽的 barriers
# 5. **通过触发类型验证**：使用触发分布检验 barrier 宽度
#
# ### 主要结果
#
# - **ETF（SPY）**：21 日期限使用 2xATR 止盈、1xATR 止损，ATR 均值为 1.26%
# - **Crypto（BTC）**：8 小时 funding rate 周期使用约 1% 的固定 barriers，MFE/MAE 中位数约 0.9%
# - **波动率缩放**：日频策略必须采用；高频策略的重要性相对较低
#
# ### 生产环境用法
#
# 章节引用使用导出的 `mfe_mae_summary.json`。
# 自定义校准时，使用目标资产和期限重新运行本 notebook。
