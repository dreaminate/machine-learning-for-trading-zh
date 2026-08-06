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
# # 宏观数据对齐：多频率整合
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节（跨资产类别的基本面数据）
#
# ## 本节目的
#
# 宏观经济数据给交易模型带来一些独特挑战：各序列的发布频率不同，例如月频 CPI、周频
# 失业救济申请和季频 GDP；数据存在修订历史；同时还必须满足 point-in-time 正确性要求。
# 本 Notebook 使用预下载的 FRED 数据，演示如何为日频交易模型对齐多频率宏观数据。
#
# ## 学习目标
#
# 完成本节后，你应当能够：
# - 加载并探索预下载的 FRED 宏观数据；
# - 理解发布滞后及其对 point-in-time 正确性的影响；
# - 将多频率数据对齐到统一的日频时间轴；
# - 构造平稳的宏观特征，例如 z-score、regime 和 momentum；
# - 使用 ALFRED vintage 数据进行真正的 point-in-time 回测。
#
# ## 前置条件
#
# - 先运行 `06_fred_macro_eda`，熟悉 FRED 数据结构；
# - 运行宏观数据下载脚本：`python data/macro/download.py`。
#
# ## 前后衔接
#
# - **上游内容**：`06_fred_macro_eda`（FRED 基础介绍）、`data/macro/download.py`；
# - **后续内容**：第 8 章的 `macro_regime_features.py`；
# - **相关内容**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb)
#   （加密资产基本面）。

# %%
"""宏观数据对齐：以 PIT 正确口径把多频率宏观数据对齐到日频交易模型。"""

import warnings
from datetime import date

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs, load_macro
from utils import ML4T_DATA_PATH
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

print(f"Data directory: {ML4T_DATA_PATH}")


# %% tags=["parameters"]
# 默认参数；CI 可由 Papermill 注入覆盖值
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 1. 多频率数据的挑战
#
# 不同宏观序列采用不同的发布频率：
#
# | 序列 | 频率 | 发布滞后 | 示例 |
# |--------|-----------|-------------|---------|
# | **S&P 500** | 日频 | 实时 | 市场收盘 |
# | **Initial Claims** | 周频 | 5 天 | 周四发布上周数据 |
# | **CPI** | 月频 | 约 15 天 | 月中发布上月数据 |
# | **GDP** | 季频 | 30 天以上 | 初值、修订值、最终值 |
# | **10Y Treasury** | 日频 | 实时 | 市场利率 |
#
# 核心问题是：**如何在日频交易模型中使用月频 CPI，而不产生 look-ahead bias？**

# %%
# 频率概览
frequencies = pl.DataFrame(
    {
        "series": ["S&P 500", "Initial Claims", "CPI", "GDP", "10Y Treasury"],
        "frequency": ["Daily", "Weekly", "Monthly", "Quarterly", "Daily"],
        "typical_lag_days": [0, 5, 15, 30, 0],
        "observations_per_year": [252, 52, 12, 4, 252],
    }
)

frequencies

# %% [markdown]
# ## 2. 加载预下载的 FRED 数据
#
# 下载脚本 `data/macro/download.py` 从 FRED 获取数据并保存两个文件：
#
# - **`fred_macro.parquet`**：按日对齐并 forward-fill，可直接用于模型
# - **`fred_macro_raw.parquet`**：保留原生频率，用于 point-in-time 分析
#
# 数据集中的代表性序列：
#
# | Series ID | 说明 | 用途 |
# |-----------|------|--------------|
# | `t10y2y` | 10Y-2Y 美国国债利差 | 收益率曲线斜率、衰退指标 |
# | `vixcls` | VIX 波动率指数 | 市场恐慌指标 |
# | `unrate` | 失业率 | 劳动力市场健康状况 |
# | `cpiaucsl` | Consumer Price Index | 通胀 |
# | `dff` | Federal Funds Rate | 货币政策 |
# | `icsa` | 首次申请失业救济人数 | 周频经济脉搏 |

# %%
# 加载预下载的宏观数据
macro_df = load_macro()

# 将列名统一为小写；测试 fixture 使用大写列名
macro_df = macro_df.rename({c: c.lower() for c in macro_df.columns})

print(f"Loaded macro data: {macro_df.shape[0]:,} rows × {macro_df.shape[1]} columns")
print(f"Date range: {macro_df['timestamp'].min()} to {macro_df['timestamp'].max()}")
print(f"Columns: {macro_df.columns}")

# %%
macro_df.tail(10)

# %%
print("Data availability (non-null observations):")
for col in macro_df.columns:
    if col != "timestamp":
        non_null = macro_df[col].drop_nulls().len()
        pct = 100 * non_null / len(macro_df)
        print(f"  {col:12s}: {non_null:>6,} ({pct:>5.1f}%)")

# %% [markdown]
# ## 3. Point-in-Time：理解发布滞后
#
# **关键认识**：宏观数据在 observation date 当天并不可得。
#
# 例如，1 月 CPI 衡量 1 月期间的价格，但大约在 2 月 12 日才发布。2 月 1 日运行的模型
# 不应使用 1 月 CPI，因为当时该数据尚未公开。
#
# 因此，需要区分 **release date**（数据何时为市场所知）与 **observation date**
# （数据描述的时期）。

# %%
# 发布滞后配置，采用常见近似值
RELEASE_LAGS = {
    "dff": 0,  # 日频实时序列
    "dgs10": 0,  # 日频实时序列
    "dgs2": 0,  # 日频实时序列
    "t10y2y": 0,  # 根据日频序列实时计算
    "vixcls": 0,  # 市场衍生实时序列
    "icsa": 5,  # 周度失业救济申请：约滞后 5 天
    "walcl": 7,  # 美联储资产负债表：约滞后 7 天
    "cpiaucsl": 15,  # CPI：月末后约 15 天
    "cpilfesl": 15,  # 核心 CPI：约滞后 15 天
    "pcepi": 25,  # PCE：约滞后 25 天
    "unrate": 5,  # 就业报告：月末后约 5 天
    "payems": 5,  # 非农就业：约滞后 5 天
    "civpart": 5,  # 劳动参与率：约滞后 5 天
    "indpro": 15,  # 工业生产：约滞后 15 天
    "m2sl": 20,  # 货币供应量：约滞后 20 天
    "gdp": 30,  # GDP：初值约滞后 30 天
    "gdpc1": 30,  # 实际 GDP：约滞后 30 天
}

print("Release Lags (days after observation period):")
for series, lag in sorted(RELEASE_LAGS.items(), key=lambda x: x[1]):
    print(f"  {series:12s}: {lag:>3} days")


# %%
def apply_release_lag(df: pl.DataFrame, lag_days: dict[str, int]) -> pl.DataFrame:
    """施加发布滞后，构造 point-in-time 对齐结果。

    forward-fill 后的数据表示各日期已知的最近观测值；这里再按发布滞后向后移动，
    以计入信息公布延迟。日频序列 ``lag=0`` 时不变；月频等 ``lag>0`` 的序列在发布日期
    之前不得出现。

    注意：本函数按行执行 shift，假设日频数据连续且无缺口。如果数据缺少周末或节假日，
    移动 15 行并不等于 15 个自然日。生产系统若要求精确到自然日，应改用日期算术：

        df.with_columns(
            pl.col("timestamp") + pl.duration(days=lag)
        )

    本教学 notebook 中，该近似可以接受：forward-fill 后的宏观数据覆盖每日且无缺口，
    同时这些滞后值本身也是近似值，实际发布日期每期会变化。
    """
    result = df.clone()

    for col, lag in lag_days.items():
        if col in df.columns and lag > 0:
            # 向后移动 lag 行，使数值在更晚日期才可见；假设日频数据连续且无缺口
            result = result.with_columns(pl.col(col).shift(lag).alias(col))

    return result


pit_df = apply_release_lag(macro_df, RELEASE_LAGS)
pit_df.tail(10)

# %% [markdown]
# ## 4. ALFRED：使用 Vintage 数据实现真正的 Point-in-Time
#
# **ALFRED（Archival FRED）**提供历史 vintage，即特定时点已知的数值。这一点十分关键，
# 因为宏观数据会在 **首次发布后修订**。
#
# ### 为什么修订很重要
#
# | 序列 | 首次发布 | 典型修订 | 示例 |
# |--------|-----------------|------------------|---------|
# | **GDP** | 约 30 天后的 advance estimate | ±1-2% | 2023 Q3：4.9% -> 5.2% |
# | **Nonfarm Payrolls** | 第一个星期五 | ±5 万个岗位 | 2024 年 3 月：30.3 万 -> 31.5 万 |
# | **CPI** | 约 15 天 | 少见，通常为季节调整 | 小幅调整 |
#
# 在回测中使用 **最终修订数据** 会造成 **look-ahead bias**，因为模型使用了交易决策时
# 尚不可得的信息。
#
# 在生产中，应使用 ALFRED 风格查询，或 `ml4t-data` 等 wrapper，下载某个给定 vintage date
# 当时存在的序列。本 Notebook 用一个小型修订示例说明这种 **概念差异**；具体 API 机制取决于
# 数据访问层，以及是否保存 `realtime_start`/`realtime_end` 一类 metadata。
#
# API 调用模式示例：
# ```python
# provider.fetch_ohlcv("GDP", start, end, vintage_date="2023-10-26")
# ```

# %%
# 演示修订影响。实际研究应使用 FREDProvider.fetch_ohlcv(..., vintage_date=...)
# 获取真实 vintage 数据。

revision_example = pl.DataFrame(
    {
        "quarter": ["Q3 2023", "Q3 2023", "Q3 2023", "Q3 2023"],
        "release_type": ["Advance", "Second", "Third", "Annual Revision"],
        "release_date": ["2023-10-26", "2023-11-29", "2023-12-21", "2024-03-28"],
        "gdp_growth_annualized": [4.9, 5.2, 4.9, 5.2],
    }
)

revision_example

# %% [markdown]
# 如果在 2023 年 10 月时点的回测中使用最终值 5.2%，就会产生 look-ahead bias，因为当时
# 只能知道初值 4.9%。
#
# ### 可视化修订造成的信号差异
#
# 下面构造一个具体示例，展示使用修订数据与原始发布数据如何产生不同交易信号，从而说明
# PIT 不正确的回测会隐藏怎样的“表现差距”。对于“高增长”规则 GDP > 5%，2023 Q3 的修订
# 最有代表性：初值 4.9% 不会触发信号，最终值 5.2% 会触发。因此，读取最终值的 PIT
# 不正确回测会执行一笔当时根本无法交易的交易。

# %%
# 根据已记录的 2023 年 GDP 修订构造历史。生产环境应使用：
# FREDProvider.fetch_ohlcv("GDP", vintage_date=...)
gdp_revisions = pl.DataFrame(
    {
        "quarter": ["Q1", "Q2", "Q3", "Q4"],
        "advance_estimate": [1.3, 2.1, 4.9, 3.3],  # 发布时交易者可知的数值
        "final_value": [2.0, 2.1, 5.2, 3.4],  # 回测中经常被错误使用的最终值
    }
)

# 简单分类条件：“高增长”定义为 GDP > 5.0%
gdp_signals = gdp_revisions.with_columns(
    (pl.col("advance_estimate") > 5.0).alias("signal_advance"),
    (pl.col("final_value") > 5.0).alias("signal_final"),
)

signal_match = (
    gdp_signals.select(pl.col("signal_advance") == pl.col("signal_final")).to_series().sum()
)
print(f"Signal agreement: {signal_match}/4 quarters")
gdp_signals

# %%
# 可视化两个 vintage 的差异
fig_revision = go.Figure()

fig_revision.add_trace(
    go.Bar(
        name="Advance Estimate (PIT-Correct)",
        x=gdp_revisions["quarter"].to_list(),
        y=gdp_revisions["advance_estimate"].to_list(),
        marker_color="#2E4057",  # ML4T 蓝色
        text=[f"{v:.1f}%" for v in gdp_revisions["advance_estimate"].to_list()],
        textposition="outside",
    )
)

fig_revision.add_trace(
    go.Bar(
        name="Final Value (Look-Ahead Bias)",
        x=gdp_revisions["quarter"].to_list(),
        y=gdp_revisions["final_value"].to_list(),
        marker_color="#048A81",  # 青绿色
        text=[f"{v:.1f}%" for v in gdp_revisions["final_value"].to_list()],
        textposition="outside",
    )
)

fig_revision.add_hline(
    y=5.0,
    line_dash="dash",
    line_color="#8B4513",
    annotation_text="Signal Threshold (5%)",
    annotation_position="right",
)

# %%
fig_revision.update_layout(
    title="GDP Growth - Advance vs Final Estimates (2023)",
    barmode="group",
    yaxis_title="GDP Growth (%)",
    xaxis_title="Quarter",
    template="plotly_white",
    height=450,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)

fig_revision.show()

# %% [markdown]
# ## 5. 构造宏观特征
#
# 原始宏观数值通常是非平稳的，即随时间呈现趋势。面向机器学习模型，需要构造具有以下
# 特征的数据：
#
# - **平稳性**：使用差分、增长率和 z-score；
# - **市场状态指示能力**：使用基于阈值的分类；
# - **动量特征**：比较近期变化与长期趋势。


# %%
def create_macro_features(df: pl.DataFrame) -> pl.DataFrame:
    """根据对齐后的宏观数据构造交易特征。"""
    result = df.clone()

    # 收益率曲线特征（T10Y2Y）
    if "t10y2y" in df.columns:
        result = result.with_columns(
            [
                # 水平值
                pl.col("t10y2y").alias("yield_curve_spread"),
                # 状态分类
                pl.when(pl.col("t10y2y") < 0)
                .then(pl.lit("inverted"))
                .when(pl.col("t10y2y") < 0.5)
                .then(pl.lit("flat"))
                .when(pl.col("t10y2y") < 1.5)
                .then(pl.lit("normal"))
                .otherwise(pl.lit("steep"))
                .alias("yield_curve_regime"),
                # 动量：20 日变化
                (pl.col("t10y2y") - pl.col("t10y2y").shift(20)).alias("yield_curve_momentum_20d"),
                # 252 日滚动 z-score
                (
                    (pl.col("t10y2y") - pl.col("t10y2y").rolling_mean(252))
                    / pl.col("t10y2y").rolling_std(252)
                ).alias("yield_curve_zscore_252d"),
            ]
        )

    # VIX 波动率特征
    if "vixcls" in df.columns:
        result = result.with_columns(
            [
                pl.col("vixcls").alias("vix"),
                # 状态分类
                pl.when(pl.col("vixcls") < 15)
                .then(pl.lit("low_vol"))
                .when(pl.col("vixcls") < 25)
                .then(pl.lit("normal_vol"))
                .when(pl.col("vixcls") < 35)
                .then(pl.lit("elevated_vol"))
                .otherwise(pl.lit("high_vol"))
                .alias("volatility_regime"),
                # 动量：5 日变化
                (pl.col("vixcls") - pl.col("vixcls").shift(5)).alias("vix_momentum_5d"),
                # 63 日（约 3 个月）滚动 z-score
                (
                    (pl.col("vixcls") - pl.col("vixcls").rolling_mean(63))
                    / pl.col("vixcls").rolling_std(63)
                ).alias("vix_zscore_63d"),
            ]
        )

    # 失业率特征
    if "unrate" in df.columns:
        result = result.with_columns(
            [
                pl.col("unrate").alias("unemployment_rate"),
                # 状态分类
                pl.when(pl.col("unrate") < 4.0)
                .then(pl.lit("tight"))
                .when(pl.col("unrate") < 6.0)
                .then(pl.lit("normal"))
                .otherwise(pl.lit("recession"))
                .alias("labor_market_regime"),
                # 约 1 个月变化（21 个交易日）
                (pl.col("unrate") - pl.col("unrate").shift(21)).alias("unemployment_change_1m"),
                # 12 个月变化
                (pl.col("unrate") - pl.col("unrate").shift(252)).alias("unemployment_change_1y"),
            ]
        )

    # CPI/通胀特征。CPI 是月频水平序列；forward-fill 到日频后，shift(252) 个交易日
    # 并不是真正的同比计算。日历日网格可用 365 天作简单近似。
    if "cpiaucsl" in df.columns:
        result = result.with_columns(
            [
                # 同比通胀：对 forward-fill 后的月频数据采用 365 个自然日
                (pl.col("cpiaucsl") / pl.col("cpiaucsl").shift(365) - 1).alias("inflation_yoy"),
                # 通胀状态分类
                pl.when((pl.col("cpiaucsl") / pl.col("cpiaucsl").shift(365) - 1) < 0.02)
                .then(pl.lit("low"))
                .when((pl.col("cpiaucsl") / pl.col("cpiaucsl").shift(365) - 1) < 0.04)
                .then(pl.lit("moderate"))
                .otherwise(pl.lit("high"))
                .alias("inflation_regime"),
            ]
        )

    # 首次申请失业救济人数特征。周频数据 forward-fill 到日频后，按日滚动窗口只是
    # 平滑代理，不等于基于周度观测计算的真实“4 周均值”。
    if "icsa" in df.columns:
        result = result.with_columns(
            [
                pl.col("icsa").alias("initial_claims"),
                # 日频网格上的平滑代理；真实 4 周均值应先在周频数据上计算
                pl.col("icsa").rolling_mean(20).alias("claims_smooth_20d"),
                # 状态分箱
                pl.when(pl.col("icsa") < 250000)
                .then(pl.lit("strong"))
                .when(pl.col("icsa") < 350000)
                .then(pl.lit("normal"))
                .otherwise(pl.lit("weak"))
                .alias("claims_regime"),
            ]
        )

    return result


# 构造特征
macro_features = create_macro_features(pit_df)

# 列出新增特征
original_cols = set(macro_df.columns)
feature_cols = [c for c in macro_features.columns if c not in original_cols and c != "timestamp"]

print(f"Created {len(feature_cols)} macro features:")
for col in sorted(feature_cols):
    print(f"  - {col}")

# %%
# 查看部分特征
display_cols = ["timestamp", "yield_curve_spread", "yield_curve_regime", "vix", "volatility_regime"]
if "unemployment_rate" in macro_features.columns:
    display_cols.extend(["unemployment_rate", "labor_market_regime"])

macro_features.select([c for c in display_cols if c in macro_features.columns]).tail(10)

# %% [markdown]
# ## 6. 宏观市场状态可视化

# %%
# 准备可视化数据；为便于阅读，只显示 2020 年以后
VIZ_START_DATE = date(2020, 1, 1)

viz_df = (
    macro_features.filter(pl.col("timestamp") >= VIZ_START_DATE)
    .filter(pl.col("yield_curve_spread").is_not_null())
    .to_pandas()
)

# 在同一单元中构造三面板宏观指标图，避免 inline backend 捕获只有收益率曲线的
# 中间渲染结果（feedback_split_cell_figure_bug）。
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=("Yield Curve Spread (10Y-2Y)", "Unemployment Rate", "VIX Volatility Index"),
    vertical_spacing=0.08,
)

# 收益率曲线
fig.add_trace(
    go.Scatter(
        x=viz_df["timestamp"],
        y=viz_df["yield_curve_spread"],
        mode="lines",
        name="10Y-2Y Spread",
        line={"color": "#1E3A5F"},
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)

# 失业率
if "unemployment_rate" in viz_df.columns:
    fig.add_trace(
        go.Scatter(
            x=viz_df["timestamp"],
            y=viz_df["unemployment_rate"],
            mode="lines",
            name="Unemployment",
            line={"color": "#2E5A3F"},
        ),
        row=2,
        col=1,
    )

# VIX
if "vix" in viz_df.columns:
    fig.add_trace(
        go.Scatter(
            x=viz_df["timestamp"],
            y=viz_df["vix"],
            mode="lines",
            name="VIX",
            line={"color": "#5A2E3F"},
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=20, line_dash="dash", line_color="gray", row=3, col=1)

fig.update_layout(
    height=700,
    title_text="Macro Regime Indicators (2020-Present)",
    showlegend=False,
)
fig.update_yaxes(title_text="Spread (%)", row=1, col=1)
fig.update_yaxes(title_text="Rate (%)", row=2, col=1)
fig.update_yaxes(title_text="Index", row=3, col=1)

fig.show()

# %% [markdown]
# ## 7. 市场状态分布分析

# %%
# 分析各状态分箱的样本分布
print("Regime Distributions (2020+):\n")

regime_cols = [c for c in macro_features.columns if c.endswith("_regime")]
analysis_df = macro_features.filter(pl.col("timestamp") >= VIZ_START_DATE)

for col in regime_cols:
    if col in analysis_df.columns:
        counts = (
            analysis_df.filter(pl.col(col).is_not_null())
            .group_by(col)
            .len()
            .sort("len", descending=True)
        )
        total = counts["len"].sum()
        print(f"{col}:")
        for row in counts.iter_rows():
            pct = 100 * row[1] / total
            print(f"  {row[0]:15s}: {row[1]:>5,} ({pct:>5.1f}%)")
        print()

# %% [markdown]
# ## 8. 与价格数据合并
#
# 最终目标是将宏观特征作为交易策略的输入。预先对齐的日频宏观数据可以直接与价格数据
# 连接。


# %%
def combine_with_prices(
    macro_df: pl.DataFrame, prices_df: pl.DataFrame, date_col: str = "timestamp"
) -> pl.DataFrame:
    """以价格交易日为左表，按日期连接宏观特征。"""
    return prices_df.join(macro_df, on=date_col, how="left")


# 加载 SPY 收盘价，并限制到宏观特征的时间窗口
price_data = (
    load_etfs(symbols=["SPY"], start_date=str(VIZ_START_DATE))
    .sort("timestamp")
    .with_columns(spy_return=pl.col("close").pct_change())
    .select(timestamp="timestamp", spy_close="close", spy_return="spy_return")
)

# 以 SPY 交易日为左表，连接日历日宏观特征
combined = combine_with_prices(macro_features, price_data)

cols = ["timestamp", "spy_close", "spy_return", "yield_curve_regime", "volatility_regime"]
if "labor_market_regime" in combined.columns:
    cols.append("labor_market_regime")
combined.select([c for c in cols if c in combined.columns]).tail(10)

# %% [markdown]
# ## 9. 本节小结
#
# | 概念 | 实现方法 |
# |------|----------------|
# | **Point-in-Time** | 施加发布滞后；使用 ALFRED vintage 查询保证历史准确性 |
# | **频率对齐** | 预下载过程负责 forward-fill；再施加发布滞后 |
# | **平稳性** | 将水平值转换为差分、增长率和 z-score |
# | **Regime** | 采用基于阈值的分类，得到可解释信号 |
#
# **常见错误**：
# - 使用 observation date 而不是 release date，导致 look-ahead bias；
# - 使用最终修订值而不是 vintage 数据，导致 look-ahead bias；
# - 使用原始水平值而不是平稳变换，导致虚假相关；
# - 忽略发布日历，在信息公开前使用数据。
