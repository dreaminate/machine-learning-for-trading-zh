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
# # 宏观数据加载：FRED 经济时间序列
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节（跨资产类别的基本面数据）
#
# ## 本节目的
#
# 本 notebook 初步介绍如何使用 Federal Reserve Economic Data（FRED，美联储经济数据）
# 数据库中的宏观经济时间序列。要构造时点正确的特征，必须理解混合频率数据的处理方法。
#
# ## 学习目标
#
# 完成本节后，你应当能够：
# - 使用 Polars 从 Parquet 文件读取 FRED 宏观序列；
# - 理解日频、周频和月频等混合频率数据；
# - 使用 forward-fill（前向填充）保证时点正确性；
# - 使用预先计算的派生序列，例如收益率曲线斜率。
#
# ## 前后衔接
#
# - **上游数据**：`DATA_DIR` 下的 `macro/fred_macro.parquet`；
# - **后续内容**：`07_macro_data_alignment`（多频率对齐）、第 8 章（regime 特征）；
# - **相关内容**：第 4.3 节讨论 FRED、ALFRED vintage 和发布时间。

# %%
"""宏观数据加载：读取并探索 FRED 宏观经济时间序列。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_macro, load_macro_metadata
from utils.style import COLORS

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数

# %% [markdown]
# ## 1. 加载并检查数据

# %%
macro = load_macro()
date_col = "timestamp" if "timestamp" in macro.columns else "date"

print(f"Shape: {macro.shape}")
print(f"Date range: {macro[date_col].min()} to {macro[date_col].max()}")

# %%
# 加载元数据
meta = load_macro_metadata()
category_col = "category" if "category" in meta.columns else "group"
series_col = "series_id" if "series_id" in meta.columns else "series"
print(f"Series count: {len(meta)}")
print(f"Metadata columns: {meta.columns}")

# %% [markdown]
# ## 2. 按类别检查覆盖范围

# %%
# 按类别分组
categories = meta.group_by(category_col).agg(
    [
        pl.len().alias("series_count"),
        pl.col(series_col).alias("series"),
    ]
)

for row in categories.iter_rows(named=True):
    print(f"\n{row[category_col].upper()} ({row['series_count']} series):")
    for s in row["series"]:
        print(f"  - {s}")

# %% [markdown]
# ## 3. 美国国债收益率可视化
#
# 美国国债收益率是重要的宏观指标。2 年期与 10 年期国债收益率最常用于收益率曲线分析。

# %%
# 国债收益率：选取可用列
yield_cols = ["dgs2", "dgs10"]
yields = macro.select([date_col] + yield_cols).drop_nulls()
yields = yields.sort(date_col)

# 注意：这里的“Latest”指离线数据集中的最新记录，不代表当前市场数据
latest_10y = yields.item(-1, "dgs10")
latest_date = yields.item(-1, date_col)

print(f"Observations: {len(yields):,}")
print(f"Latest in dataset ({latest_date}): 10Y = {latest_10y:.2f}%")

# %%
# 展示近 5 年美国国债收益率
yields_recent = yields.filter(pl.col(date_col) >= pl.lit("2020-01-01").str.to_date())
yields_pd = yields_recent.to_pandas()

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=yields_pd[date_col],
        y=yields_pd["dgs2"],
        mode="lines",
        name="2-Year Treasury",
        line=dict(color=COLORS["slate"], width=1.5),
    )
)

fig.add_trace(
    go.Scatter(
        x=yields_pd[date_col],
        y=yields_pd["dgs10"],
        mode="lines",
        name="10-Year Treasury",
        line=dict(color=COLORS["blue"], width=1.5),
    )
)

# %%
# 标注加息事件
events = [
    ("2022-03-16", "Fed Hike Cycle Begins", 0.5),
    ("2023-07-26", "Peak Rate 5.25-5.50%", 5.5),
]
for date, label, y_pos in events:
    fig.add_annotation(
        x=date,
        y=y_pos,
        text=label,
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        ax=30,
        ay=-30,
    )

fig.update_layout(
    title="Treasury Yields: 2-Year and 10-Year",
    xaxis_title="Date",
    yaxis_title="Yield (%)",
    template="plotly_white",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)

fig.show()

print("\nKey insight: When 2Y > 10Y, the yield curve is 'inverted', which has")
print("historically preceded recessions by 6-18 months.")

# %% [markdown]
# ## 4. VIX 波动率指数
#
# VIX 衡量 S&P 500 期权的隐含波动率。VIX 急升表示市场恐慌，可用于识别市场状态。

# %%
# VIX（波动率）：列名使用小写
vix = macro.select([date_col, "vixcls"]).drop_nulls().sort(date_col)
latest_vix = vix.item(-1, "vixcls")
latest_vix_date = vix.item(-1, date_col)

print(f"Observations: {len(vix):,}")
print(f"Latest in dataset ({latest_vix_date}): {latest_vix:.1f}")
print(f"Historical mean: {vix['vixcls'].mean():.1f}")
print(f"Historical max: {vix['vixcls'].max():.1f} (crisis peak)")

# %%
# 展示 VIX，并标注危机事件
vix_recent = vix.filter(pl.col(date_col) >= pl.lit("2020-01-01").str.to_date())
vix_pd = vix_recent.to_pandas()

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=vix_pd[date_col],
        y=vix_pd["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(139, 69, 19, 0.1)",
    )
)

# Regime 阈值
fig.add_hline(
    y=20,
    line_dash="dash",
    line_color="gray",
    annotation_text="Normal (<20)",
    annotation_position="right",
)
fig.add_hline(
    y=30,
    line_dash="dash",
    line_color=COLORS["slate"],
    annotation_text="Elevated (>30)",
    annotation_position="right",
)

# %%
# 危机事件
crisis_events = [
    ("2020-03-16", "COVID Crash", 82),
    ("2022-01-24", "Fed Taper Tantrum", 38),
    ("2023-03-13", "SVB Collapse", 29),
]
for date, label, y_pos in crisis_events:
    fig.add_annotation(
        x=date,
        y=y_pos,
        text=label,
        showarrow=True,
        arrowhead=2,
        ax=0,
        ay=-30,
    )

# %%
fig.update_layout(
    title="VIX Volatility Index Through Recent Crises",
    xaxis_title="Date",
    yaxis_title="VIX Index",
    template="plotly_white",
    height=400,
    showlegend=False,
)

fig.show()

print("\nRegime thresholds:")
print("  VIX < 15: Low volatility (risk-on)")
print("  VIX 15-20: Normal")
print("  VIX 20-30: Elevated")
print("  VIX > 30: High volatility (risk-off)")

# %% [markdown]
# ## 5. 收益率曲线利差与倒挂
#
# 10Y-2Y 利差是一项重要的衰退指标。自 1970 年以来，每次美国经济衰退前都曾出现
# 收益率曲线倒挂，即利差小于 0。

# %%
slope = macro.select([date_col, "t10y2y"]).drop_nulls()
inversions = slope.filter(pl.col("t10y2y") < 0).height
total_days = slope.height

print("t10y2y = DGS10 - DGS2 (10-Year minus 2-Year Treasury Constant Maturity)")
print(
    f"Yield curve inversions (spread < 0): {inversions:,} days ({100 * inversions / total_days:.1f}%)"
)

# %%
# 展示收益率曲线利差
slope_recent = slope.filter(pl.col(date_col) >= pl.lit("2020-01-01").str.to_date())
slope_pd = slope_recent.to_pandas()

# 根据利差正负生成颜色数组
colors = [COLORS["slate"] if v >= 0 else COLORS["amber"] for v in slope_pd["t10y2y"]]

# %%
fig = go.Figure()

# 利差主线
fig.add_trace(
    go.Scatter(
        x=slope_pd[date_col],
        y=slope_pd["t10y2y"],
        mode="lines",
        name="10Y-2Y Spread",
        line=dict(color=COLORS["blue"], width=1.5),
    )
)

# 为曲线倒挂区间添加阴影
inverted = slope_pd[slope_pd["t10y2y"] < 0]
if len(inverted) > 0:
    fig.add_trace(
        go.Scatter(
            x=inverted[date_col],
            y=inverted["t10y2y"],
            mode="none",
            fill="tozeroy",
            fillcolor="rgba(139, 69, 19, 0.3)",
            name="Inversion",
            showlegend=True,
        )
    )

# 零线（倒挂阈值）
fig.add_hline(
    y=0,
    line_dash="solid",
    line_color="red",
    line_width=2,
    annotation_text="Inversion Line",
    annotation_position="right",
)

# %%
fig.update_layout(
    title="Yield Curve Spread (10Y minus 2Y): Inversion Episodes Shaded",
    xaxis_title="Date",
    yaxis_title="Spread (percentage points)",
    template="plotly_white",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)

fig.show()

print("Inversion statistics (since 2020):")
print(f"  Days inverted: {len(inverted)} ({100 * len(inverted) / len(slope_pd):.1f}%)")
print(f"  Deepest inversion: {slope_pd['t10y2y'].min():.2f}%")
print(f"  Most recent value: {slope_pd['t10y2y'].iloc[-1]:.2f}%")

# %% [markdown]
# ## 6. 混合频率处理
#
# 宏观数据按不同频率发布：
# - **日频**：美国国债收益率、VIX；
# - **周频**：首次申请失业救济人数（ICSA）；
# - **月频**：失业率（UNRATE）、CPI。
#
# **Forward-fill** 是正确的 point-in-time 处理方法，不会泄露未来信息。

# %%
for series in ["dgs10", "unrate", "icsa"]:
    non_null = macro.filter(pl.col(series).is_not_null())
    freq_info = meta.filter(pl.col(series_col) == series)
    freq = freq_info["native_frequency"][0]
    print(f"  {series.upper():6}  {freq:8}  {len(non_null):,} observations")

# %%
macro_filled = macro.with_columns(
    pl.col("unrate").forward_fill().alias("unrate_filled"),
)
(
    macro_filled.select([date_col, "unrate", "unrate_filled"])
    .filter(pl.col(date_col).dt.year() == 2024)
    .head(10)
)

# %% [markdown]
# ## 7. 多序列面板
#
# 综合查看关键宏观指标有助于识别市场状态变化。

# %%
# 在同一个单元格中构建三联宏观面板，避免 inline 后端捕获渐进渲染的中间状态，
# 导致只有第一个子图含有数据（feedback_split_cell_figure_bug）。
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=(
        "Treasury Yields (2Y, 10Y)",
        "Yield Curve Spread (10Y-2Y)",
        "VIX Volatility Index",
    ),
    vertical_spacing=0.08,
)

# 筛选近期数据
start_date = "2020-01-01"
recent = macro.filter(pl.col(date_col) >= pl.lit(start_date).str.to_date()).to_pandas()

# 面板 1：国债收益率
fig.add_trace(
    go.Scatter(
        x=recent[date_col],
        y=recent["dgs2"],
        mode="lines",
        name="2Y",
        line=dict(color=COLORS["slate"]),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=recent[date_col],
        y=recent["dgs10"],
        mode="lines",
        name="10Y",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)

# 面板 2：期限利差
fig.add_trace(
    go.Scatter(
        x=recent[date_col],
        y=recent["t10y2y"],
        mode="lines",
        name="10Y-2Y",
        line=dict(color=COLORS["blue"]),
        fill="tozeroy",
        fillcolor="rgba(46, 64, 87, 0.1)",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="red", row=2, col=1)

# 面板 3：VIX
fig.add_trace(
    go.Scatter(
        x=recent[date_col],
        y=recent["vixcls"],
        mode="lines",
        name="VIX",
        line=dict(color=COLORS["amber"]),
        fill="tozeroy",
        fillcolor="rgba(139, 69, 19, 0.1)",
    ),
    row=3,
    col=1,
)
fig.add_hline(y=20, line_dash="dash", line_color="gray", row=3, col=1)

fig.update_layout(
    height=650,
    title_text="Macro Regime Dashboard: Yields, Curve Slope, and VIX",
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    template="plotly_white",
)

fig.update_yaxes(title_text="Yield (%)", row=1, col=1)
fig.update_yaxes(title_text="Spread (%)", row=2, col=1)
fig.update_yaxes(title_text="Index", row=3, col=1)

fig.show()

print("\nDashboard interpretation:")
print("  - Rising yields + inverted curve = Tightening cycle, recession risk")
print("  - VIX spikes often coincide with curve moves")
print("  - Use together for regime detection in Chapter 8")

# %% [markdown]
# ## 核心要点
#
# 1. **混合频率**：经济数据可能按日、周或月发布；
# 2. **通过 forward-fill 保证 PIT**：在特征构造中避免前视偏差；
# 3. **预先计算的利差**：收益率曲线斜率可直接用于 regime 检测；
# 4. **21 个序列**：覆盖国债、信用、波动率和劳动力市场指标。
#
# ### 下一步
#
# - **07_macro_data_alignment**：多频率整合与 PIT 查询；
# - **第 8 章**：构建宏观 regime 特征；
# - **第 12 章**：宏观因子模型与 regime 检测。

# %% [markdown]
# ## 可选：更新 FRED 数据
#
# 如需通过 FRED API 更新数据，`ml4t-data` 提供 `MacroDataManager`（国债曲线、信用利差、
# 增量更新）和用于自定义序列的 `FREDProvider`。二者都需要在
# [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html) 申请免费的
# FRED API key。本书其余内容使用上面的 Parquet 文件即可。
#
# ```python
# from ml4t.data.macro import MacroDataManager
# from ml4t.data.providers.fred import FREDProvider
#
# mgr = MacroDataManager()
# mgr.download_treasury_yields()       # 国债收益率曲线
# mgr.download_credit_spreads()        # IG/HY 信用利差
# mgr.update()                         # 增量刷新
#
# provider = FREDProvider()
# provider.fetch_ohlcv("UMCSENT", start="2020-01-01")  # 消费者信心指数
# ```
