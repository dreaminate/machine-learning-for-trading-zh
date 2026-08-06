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
# # Point-in-Time（PIT）数据验证
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 使用真实 ETF 与宏观经济数据，说明避免回测前视偏差所需的实务检查。分析贯穿三条主线：
# 特征时间与决策时间对齐；基于相关系数识别明显特征泄漏的启发式方法；以及通过 FRED
# provider 获取宏观数据双时态 vintage 视图。
#
# ## 学习目标
# - 区分*事件时间*，即事件发生时点，与*知识时间*，即研究者获知事件的时点，并理解宏观发布的
#   双时态轴。
# - 通过图形观察居中移动平均如何泄漏未来信息，并说明“特征水平与未来收益相关系数”为什么
#   是较弱的泄漏检测器，会漏掉明显问题。
# - 构造经过修正、尺度不变的“特征收益与未来收益”启发式指标，使其能识别
#   `close.pct_change(-1)` 一类特征。
# - 使用 `vintage_date` 查询 FRED，比较 GDP 初值与修订值。
#
# ## 对应章节
# 第 2 章 §2.3 数据质量框架中的 point-in-time 正确性与双时态数据。下图对应 §2.3 插图。
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 ETF Parquet 文件。
# - `ML4T_DATA_PATH` 下已有宏观数据 Parquet，即 FRED 快照，或可通过 `data.load_macro` 读取。
# - 第 5 节实时 vintage 查询需要环境变量 `FRED_API_KEY`；免费 key 申请地址为
#   <https://fred.stlouisfed.org/docs/api/api_key.html>。

# %%
"""Point-in-time 数据验证。"""

import os
from datetime import datetime

import plotly.graph_objects as go
import polars as pl
from ml4t.data.providers import FREDProvider

from data import load_etfs, load_macro

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ## 1. 读取真实市场数据
#
# 下方全部示例均以 2006-01-03 至 2025-12-31 的 SPY 日频 bar 为基础。

# %%
spy = load_etfs().filter(pl.col("symbol") == "SPY").sort("timestamp")
print(f"SPY data: {len(spy)} rows; {spy['timestamp'].min()} → {spy['timestamp'].max()}")
spy.head()

# %% [markdown]
# ## 2. 前视偏差：图形示例
#
# 在 $T$ 时点计算的*居中*移动平均使用 $[T-2, T+2]$ 的价格，五个输入中有三个在 $T$
# 时尚不可得。后向窗口只使用 $[T-4, T]$，这才是实盘系统能够计算的范围。

# %%
spy_ma = (
    spy.with_columns(
        pl.col("close").rolling_mean(window_size=20).alias("ma20_trailing"),
        pl.col("close").rolling_mean(window_size=20, center=True).alias("ma20_centered"),
    )
    .drop_nulls()
    .tail(120)
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["close"].to_list(),
        name="SPY close",
        line=dict(color="black", width=1),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma20_trailing"].to_list(),
        name="20d trailing MA (PIT-correct)",
        line=dict(color="#1f77b4", width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=spy_ma["timestamp"].to_list(),
        y=spy_ma["ma20_centered"].to_list(),
        name="20d centered MA (uses future)",
        line=dict(color="#d62728", width=2, dash="dash"),
    )
)
fig.update_layout(
    title="Trailing vs Centered Moving Average — Centered Knows the Future",
    xaxis_title="Date",
    yaxis_title="SPY price",
    height=420,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# 虚线表示的居中 MA 与 SPY 贴合得更紧，是因为它把未来价格纳入了当前平滑值。实盘系统无法
# 复现这条线，因此使用它的回测会高估策略能力。

# %% [markdown]
# ## 3. 朴素相关启发式为何失效
#
# 一种看似自然但错误的泄漏检查，是计算特征*水平*与下一期*收益率*的相关系数。两者属于不同
# 分布：价格近似随机游走，收益率近似零均值噪声。因此，即使特征直接使用明日收盘价，
# 它与次日收益率的相关系数仍可能接近 0。


# %%
def naive_leakage_corr(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    """计算水平型特征与下一期价格收益率的相关系数。

    复现一种教材中常见的警告式启发方法。它看似能够识别前视，但由于比较的尺度不一致，
    实际上很少奏效。
    """
    enriched = df.with_columns(
        (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret")
    ).drop_nulls([feature, "next_ret"])
    return float(enriched.select(pl.corr(feature, "next_ret")).item())


# %%
naive_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=5).alias("ma5_trailing"),
    pl.col("close").rolling_mean(window_size=5, center=True).alias("ma5_centered"),
    pl.col("close").shift(-1).alias("tomorrow_close"),
).drop_nulls()

naive_results = pl.DataFrame(
    [
        {"feature": f, "naive_corr_with_next_return": naive_leakage_corr(naive_features, f)}
        for f in ["ma5_trailing", "ma5_centered", "tomorrow_close"]
    ]
)
naive_results

# %% [markdown]
# 三个特征的结果都接近 0。该启发式既无法正确判断后向窗口这一干净特征，也无法识别居中 MA
# 与明日收盘价这两个前视特征。问题在于单位：约 500 美元的价格水平与 ±1% 日收益率没有
# 尺度对应关系。修正方法是使用**尺度不变**的检查。

# %% [markdown]
# ## 4. 正确的尺度不变泄漏检查
#
# 先把特征转换为自身的逐期收益，再与下一期价格收益率计算相关系数。由
# $\mathrm{close}_{T+k}$ 构造的特征会暴露前视：当 $k \geq 1$ 时，$T$ 时点的特征收益
# 本质上就是未来某期价格收益，因此相关系数会跃升至接近 1。


# %%
def leakage_corr_scale_invariant(df: pl.DataFrame, feature: str, price: str = "close") -> float:
    """计算特征自身收益与下一期价格收益率的相关系数。

    该方法最适合价格一类的水平型序列。对于收益率型特征，`pct_change` 在接近 0 时不稳定，
    调用方应直接传入原始收益率进行相关分析。
    """
    enriched = (
        df.with_columns(
            pl.col(feature).pct_change().alias("feat_ret"),
            (pl.col(price).shift(-1) / pl.col(price) - 1).alias("next_ret"),
        )
        .drop_nulls(["feat_ret", "next_ret"])
        .filter(pl.col("feat_ret").is_finite() & pl.col("next_ret").is_finite())
    )
    if enriched.is_empty():
        return float("nan")
    return float(enriched.select(pl.corr("feat_ret", "next_ret")).item())


# %%
fixed_results = pl.DataFrame(
    [
        {
            "feature": f,
            "scale_invariant_corr": leakage_corr_scale_invariant(naive_features, f),
        }
        for f in ["ma5_trailing", "ma5_centered", "tomorrow_close"]
    ]
)
fixed_results

# %% [markdown]
# 使用修正方法后，三个特征得到清晰排序：后向 MA 仍保持低相关；居中 MA 的五个输入中有三个
# 来自未来，因此相关系数明显上升；`tomorrow_close` 本身就是次日价格，相关系数接近 1。
# 这才是适合实际使用的泄漏检测器。

# %% [markdown]
# ## 5. 信号到交易的滞后：使用交易日而非日历日
#
# 日频策略在 $T$ 日收盘后生成信号，最早只能在 $T+1$ 日开盘交易。辅助函数
# `validate_signal_trade_lag` 按*行*，即交易日位移，因此会自动跳过周末和节假日。


# %%
def validate_signal_trade_lag(signals: pl.DataFrame, execution_lag: int = 1) -> pl.DataFrame:
    """为每个信号标记向后 `execution_lag` 行的最早可交易日期。"""
    return signals.sort("timestamp").with_columns(
        pl.col("timestamp").alias("signal_date"),
        pl.col("timestamp").shift(-execution_lag).alias("earliest_execution"),
    )


# %%
spy_with_signal = spy.with_columns(
    (pl.col("close") / pl.col("close").shift(5) - 1).alias("momentum_signal")
)
validate_signal_trade_lag(spy_with_signal, execution_lag=1).select(
    ["timestamp", "close", "momentum_signal", "signal_date", "earliest_execution"]
).head(8)

# %% [markdown]
# ## 6. 宏观数据新鲜度与前向填充
#
# 不同宏观序列的发布频率差异很大。只能前向填充，不能后向填充；并且时间戳必须表示*发布日期*，
# 而不是数据描述的统计期，填充才符合 PIT 要求。

# %%
macro = load_macro()
macro = macro.rename({col: col.lower() for col in macro.columns})

date_col = "timestamp" if "timestamp" in macro.columns else "date"
macro_summary = pl.DataFrame(
    [
        {
            "series": s,
            "non_null": macro.filter(pl.col(s).is_not_null()).height,
            "first": macro.filter(pl.col(s).is_not_null())[date_col].min(),
            "last": macro.filter(pl.col(s).is_not_null())[date_col].max(),
        }
        for s in ["dgs10", "unrate", "vixcls"]
        if s in macro.columns
    ]
)
macro_summary

# %%
unrate = (
    macro.select([date_col, "unrate"])
    .filter(pl.col(date_col).dt.year() >= 2023)
    .with_columns(pl.col("unrate").forward_fill().alias("unrate_filled"))
    .filter(
        (pl.col(date_col) >= datetime(2023, 1, 1)) & (pl.col(date_col) <= datetime(2023, 3, 31))
    )
)
unrate.head(10)

# %% [markdown]
# ## 7. 通过 FRED `vintage_date` 获取双时态 GDP
#
# 宏观数据会被修订。FRED API 的 `realtime_start` / `realtime_end` 参数可返回指定历史日期
# **当时已知**的数值；`FREDProvider.fetch_ohlcv` 将其暴露为 `vintage_date`。
#
# 下方单元需要免费申请的 `FRED_API_KEY`。若未设置 key，读取会明确失败，不会用合成数据
# 代替真实查询。

# %%
FRED_API_KEY = os.getenv("FRED_API_KEY")
if not FRED_API_KEY:
    raise RuntimeError(
        "FRED_API_KEY not set. Get a free key at "
        "https://fred.stlouisfed.org/docs/api/api_key.html and export it."
    )

provider = FREDProvider()

gdp_early = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2023-11-01",
)
gdp_late = provider.fetch_ohlcv(
    "GDP",
    "2023-01-01",
    "2023-09-30",
    frequency="quarterly",
    vintage_date="2024-06-01",
)
provider.close()

revisions = (
    gdp_early.select(["timestamp", pl.col("close").alias("vintage_2023_11_01")])
    .join(
        gdp_late.select(["timestamp", pl.col("close").alias("vintage_2024_06_01")]),
        on="timestamp",
    )
    .with_columns(
        (
            (pl.col("vintage_2024_06_01") - pl.col("vintage_2023_11_01"))
            / pl.col("vintage_2023_11_01")
            * 100
        )
        .round(3)
        .alias("revision_pct")
    )
)
revisions

# %% [markdown]
# 两个 vintage 中，2023 年一季度和二季度数值不变；2023 年三季度*初值*于 2023-10-26
# 发布，可在 2023-11-01 查询中看到，到 2024 年中期被下修约 0.05%。对 GDP 单项而言幅度
# 很小，但宏观驱动回测若同时使用许多修订序列，影响会累积。

# %% [markdown]
# ## 8. PIT 验证器示例
#
# 将上方尺度不变泄漏检查、日期单调性检查和缺口审计封装为一个类，从而一次性检查整个
# 特征矩阵。


# %%
class PITValidator:
    """日频价格与特征面板的 point-in-time 验证器。"""

    LEAK_THRESHOLD = 0.30  # |corr| 超过该值时标记

    def __init__(self, df: pl.DataFrame, date_col: str = "timestamp"):
        self.df = df
        self.date_col = date_col
        self.violations: list[dict] = []

    def check_future_leakage(self, feature_col: str, price_col: str = "close") -> dict:
        corr = leakage_corr_scale_invariant(self.df, feature_col, price_col)
        severity = "HIGH" if abs(corr) > self.LEAK_THRESHOLD else "LOW"
        result = {
            "feature": feature_col,
            "scale_invariant_corr": round(corr, 4),
            "severity": severity,
            "violation": severity == "HIGH",
        }
        if result["violation"]:
            self.violations.append(result)
        return result

    def check_date_gaps(self, max_gap_days: int = 5) -> dict:
        gaps = (
            self.df.sort(self.date_col)
            .with_columns(pl.col(self.date_col).diff().dt.total_days().alias("gap_days"))
            .filter(pl.col("gap_days") > max_gap_days)
        )
        return {
            "rows": len(self.df),
            "gaps_above_threshold": len(gaps),
            "max_gap_days": int(gaps["gap_days"].max()) if len(gaps) > 0 else 0,
        }

    def check_monotonic_dates(self) -> dict:
        diffs = self.df[self.date_col].diff().drop_nulls().dt.total_days()
        is_sorted = bool((diffs >= 0).all())
        return {"is_monotonic": is_sorted, "violation": not is_sorted}


# %%
spy_features = spy.with_columns(
    pl.col("close").rolling_mean(window_size=5).alias("ma5_trailing"),
    pl.col("close").rolling_mean(window_size=20).alias("ma20_trailing"),
    pl.col("close").rolling_mean(window_size=5, center=True).alias("ma5_centered_BAD"),
    pl.col("close").shift(-1).alias("tomorrow_close_BAD"),
).drop_nulls()

validator = PITValidator(spy_features)
validation_table = pl.DataFrame(
    [
        validator.check_future_leakage(f)
        for f in [
            "ma5_trailing",
            "ma20_trailing",
            "ma5_centered_BAD",
            "tomorrow_close_BAD",
        ]
    ]
)
validation_table

# %%
gap_check = validator.check_date_gaps(max_gap_days=5)
mono_check = validator.check_monotonic_dates()
print(
    f"Date gaps over 5 calendar days: {gap_check['gaps_above_threshold']} "
    f"(max {gap_check['max_gap_days']} d); monotonic={mono_check['is_monotonic']}"
)
print(f"Violations flagged: {len(validator.violations)}")

# %% [markdown]
# ## 要点
#
# 以下结果概括了 2006—2025 年 SPY 与 FRED GDP 序列的 PIT 检查。
#
# ### 定量结果
# - **朴素启发式（水平与收益率相关系数）**：后向 MA、居中 MA 与 `tomorrow_close` 的绝对值
#   分别为 0.0049、0.0100、0.0189，均接近 0。该方法无法在本面板中区分干净构造与泄漏，
#   不能单独作为有效检测器。
# - **尺度不变启发式（特征收益与下一期收益）**：后向 MA-5 与动量接近 0，居中 MA-5
#   明显上升，`tomorrow_close` 接近 1.0，排序与实际泄漏程度一致。
# - **PIT 验证器**：在 0.30 阈值下标记 `ma5_centered_BAD` 与 `tomorrow_close_BAD`，
#   后向 MA-5/20 通过。五日动量一类收益率型特征应直接计算相关系数，不能使用基于
#   `pct_change` 的辅助方法，因为后者在接近 0 时不稳定。
# - **GDP vintage**：2023-11-01 与 2024-06-01 两个 vintage 之间，2023 年三季度 GDP
#   水平下修 0.049%，从 27,623.5 十亿美元降至 27,610.1 十亿美元；一、二季度不变。
#   单项修订幅度不大，但回测中的每条宏观序列都有各自修订路径。
# - **宏观面板频率**：`unrate` 经过日历日前向填充后有 9,497 个日频行，覆盖 2000-01-01
#   至 2025-12-31，但原始发布频率是月频。只有当时间戳表示发布日期而非统计期时，
#   跨日历日前向填充才符合 PIT 要求。
#
# ### 实务含义
# - **正确构造比事后检测更重要**：图中可以直接看到居中 MA 泄漏，但朴素相关检查无法识别。
#   检测只能作为后备防线，不能替代代码审查。
# - 运行自动泄漏扫描时，**始终把特征转换为尺度不变形式**。
# - 对 GDP、就业、通胀等会修订的宏观指标，**必须使用 vintage 查询**。如果回测使用最终值
#   代替决策当时只能看到的初值，就会虚增策略表现。
#
# **下一步**：`15_survivorship_bias_detection` 将在时间正确性之外加入股票池成员资格维度。
