# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# # 加密资产 Premium Index：资金费率套利数据
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 分析 Binance 永续合约 Premium Index，即决定每 8 小时资金费率的永续合约与现货价格偏离。
# 本 notebook 分析 2020 年 1 月至 2025 年 12 月的 19 个 USDT 保证金永续合约，并将原始
# Premium 序列转换为估算资金费率 APY，供资金费率套利案例使用。
#
# ## 学习目标
# - 读取 8 小时 Premium Index 面板并理解其 schema。
# - 刻画 BTC Premium 的分布与时间序列特征。
# - 比较主流币与 altcoin 的 Premium 波动率。
# - 将 Premium 转换为 Binance 带上下限的资金费率及其年化收益率。
#
# ## 对应章节
# 第 2 章 §2.2“各资产类别的市场数据版图”中的加密资产数据。基于该数据的资金费率套利
# 案例位于 `case_studies/crypto_perps_funding/`。
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有加密永续合约与 Premium Parquet 文件。
# - 可使用 loader `data.load_crypto_premium`。
#
# ---

# %%
"""加密资产 Premium Index：资金费率套利数据分析。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_crypto_premium

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值

# %% [markdown]
# ---
#
# ## 第 1 节：理解 Premium Index
#
# ### Premium Index 的定义
#
# **Premium Index** 衡量永续合约价格相对现货价格的偏离：
#
# $$\text{Premium Index} = \frac{\text{Perpetual Price} - \text{Spot Price}}{\text{Spot Price}}$$
#
# ### 主要性质
#
# 1. **Premium 为正**：永续合约 > 现货，多头向空头支付资金费率，通常反映偏多情绪；
# 2. **Premium 为负**：永续合约 < 现货，空头向多头支付资金费率，通常反映偏空情绪；
# 3. **资金费率**：根据 Premium Index 推导，Binance 每 8 小时结算一次。
#
# ### 套利机会
#
# Premium 显著为正时：
# - **做多现货** + **做空永续合约** = 收取资金费；
# - 使用市场中性头寸获取资金费率收益。
#
# Premium 显著为负时：
# - **做空现货** + **做多永续合约** = 收取资金费。

# %%
# 读取合并后的 Premium Index 数据
premium_df = load_crypto_premium(frequency="8h")

print(f"Total rows: {len(premium_df):,}")
print(f"Columns: {premium_df.columns}")
print("\nSchema:")
for col, dtype in premium_df.schema.items():
    print(f"  {col}: {dtype}")

# %%
# 按资产汇总概览
symbol_stats = (
    premium_df.group_by("symbol")
    .agg(
        [
            pl.col("timestamp").min().alias("start"),
            pl.col("timestamp").max().alias("end"),
            pl.len().alias("rows"),
            pl.col("premium_index_close").mean().alias("avg_premium"),
            pl.col("premium_index_close").std().alias("std_premium"),
        ]
    )
    .sort("rows", descending=True)
)

symbol_stats

# %%
# BTC Premium Index 样本
btc_premium = premium_df.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

print(f"BTC Premium Index: {len(btc_premium):,} 8h observations")
print(f"Date range: {btc_premium['timestamp'].min()} to {btc_premium['timestamp'].max()}")

btc_premium.head(10)

# %% [markdown]
# ---
#
# ## 第 2 节：Premium Index 分布
#
# 理解 Premium 分布是以下工作的基础：
# 1. 设定套利入场与退出阈值；
# 2. 管理尾部事件风险；
# 3. 比较不同资产的机会。

# %%
# BTC Premium 分布
btc_close = btc_premium["premium_index_close"].to_numpy()

# 转换为基点，便于阅读
btc_close_bps = btc_close * 10000

fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=btc_close_bps,
        nbinsx=100,
        name="BTC Premium",
        marker_color="#F7931A",
    )
)

# 添加均值和正负两个标准差的垂直线
mean_val = np.mean(btc_close_bps)
std_val = np.std(btc_close_bps)

fig.add_vline(
    x=mean_val, line_dash="dash", line_color="red", annotation_text=f"Mean: {mean_val:.1f} bps"
)
fig.add_vline(
    x=mean_val + 2 * std_val,
    line_dash="dot",
    line_color="green",
    annotation_text=f"+2σ: {mean_val + 2 * std_val:.1f} bps",
)
fig.add_vline(
    x=mean_val - 2 * std_val,
    line_dash="dot",
    line_color="green",
    annotation_text=f"-2σ: {mean_val - 2 * std_val:.1f} bps",
)

fig.update_layout(
    title="BTC Premium Index Distribution (Basis Points)",
    xaxis_title="Premium Index (bps)",
    yaxis_title="Frequency",
    height=400,
    template="plotly_white",
)
fig.show()

# %%
print("BTC Premium Statistics:")
print(f"  Mean: {mean_val:.2f} bps")
print(f"  Std:  {std_val:.2f} bps")
print(f"  Min:  {np.min(btc_close_bps):.2f} bps")
print(f"  Max:  {np.max(btc_close_bps):.2f} bps")
print(f"  Skew: {((btc_close_bps - mean_val) ** 3).mean() / std_val**3:.2f}")

# %%
# 比较主要资产的 Premium 分布
major_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

fig = make_subplots(rows=2, cols=2, subplot_titles=major_symbols)

colors = ["#F7931A", "#627EEA", "#00FFA3", "#F3BA2F"]

for idx, (symbol, color) in enumerate(zip(major_symbols, colors, strict=False)):
    row = idx // 2 + 1
    col = idx % 2 + 1

    data = premium_df.filter(pl.col("symbol") == symbol)["premium_index_close"].to_numpy() * 10000

    fig.add_trace(
        go.Histogram(x=data, nbinsx=50, marker_color=color, name=symbol), row=row, col=col
    )

fig.update_layout(
    title="Premium Index Distributions (bps) - Major Cryptos",
    height=500,
    showlegend=False,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# ---
#
# ## 第 3 节：时间序列分析
#
# Premium Index 会随市场情绪变化。重点分析：
# 1. 长期趋势；
# 2. 牛市与熊市之间的状态切换；
# 3. 与价格变动的相关性。

# %%
# BTC Premium 时间序列。数据间隔为 8 小时，每天 3 个观测，因此 30 天对应 90 个窗口。
PERIODS_PER_DAY = 3  # Binance 资金费率间隔为 8 小时
ROLLING_WINDOW_DAYS = 30

btc_bps = btc_premium.with_columns(
    (pl.col("premium_index_close") * 10000).alias("premium_bps"),
).with_columns(
    pl.col("premium_index_close")
    .rolling_mean(window_size=ROLLING_WINDOW_DAYS * PERIODS_PER_DAY)
    .alias("rolling_30d"),
)

# %%
# 绘制原始 8 小时 Premium 与 30 日滚动均值
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=[
        "BTC Premium Index (bps, 8h observations)",
        f"{ROLLING_WINDOW_DAYS}-Day Rolling Average",
    ],
)

fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=btc_bps["premium_bps"].to_list(),
        mode="lines",
        name="8h Premium",
        line=dict(color="#F7931A", width=1),
        opacity=0.6,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=(btc_bps["rolling_30d"] * 10000).to_list(),
        mode="lines",
        name="30-Day Rolling Avg",
        line=dict(color="red", width=2),
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
fig.update_layout(height=600, template="plotly_white", showlegend=False)
fig.update_yaxes(title_text="Premium (bps)", row=1, col=1)
fig.update_yaxes(title_text="Premium (bps)", row=2, col=1)
fig.show()

# %%
# 报告 BTC Premium 的观测范围，为纵轴尺度提供参考
btc_bps_series = btc_bps["premium_bps"]
print(f"BTC premium range: {btc_bps_series.min():.1f} to {btc_bps_series.max():.1f} bps")

# %%
# 识别 Premium 状态
btc_regimes = btc_premium.with_columns(
    [
        # 根据 Premium 水平定义状态
        pl.when(pl.col("premium_index_close") > 0.001)
        .then(pl.lit("High Premium (Bullish)"))
        .when(pl.col("premium_index_close") < -0.001)
        .then(pl.lit("Low Premium (Bearish)"))
        .otherwise(pl.lit("Neutral"))
        .alias("regime"),
        # 提取年份用于分组
        pl.col("timestamp").dt.year().alias("year"),
    ]
)

# 按年份统计状态分布；完整年度约有 1,095 个 8 小时时段
regime_dist = (
    btc_regimes.group_by(["year", "regime"])
    .agg(pl.len().alias("periods_8h"))
    .sort(["year", "regime"])
)

regime_dist.pivot(on="regime", index="year", values="periods_8h").fill_null(0)

# %% [markdown]
# ---
#
# ## 第 4 节：跨资产 Premium 比较
#
# 不同加密资产的 Premium 动态存在差异：
# - **BTC/ETH**：波动率较低，Premium 较窄；
# - **Altcoin**：波动率较高，Premium 摆动幅度较大。
#
# 这些差异会影响套利标的选择。

# %%
# 计算全部资产的 Premium 统计量
premium_stats = (
    premium_df.group_by("symbol")
    .agg(
        [
            pl.col("premium_index_close").mean().alias("mean_premium"),
            pl.col("premium_index_close").std().alias("std_premium"),
            pl.col("premium_index_close").min().alias("min_premium"),
            pl.col("premium_index_close").max().alias("max_premium"),
            # |Premium| > 10 bps 的时段占比，作为套利机会阈值
            (pl.col("premium_index_close").abs() > 0.001).mean().alias("pct_above_10bps"),
        ]
    )
    .sort("std_premium", descending=True)
)

# 转换为基点显示
premium_stats_bps = premium_stats.with_columns(
    [
        (pl.col("mean_premium") * 10000).round(2).alias("mean_bps"),
        (pl.col("std_premium") * 10000).round(2).alias("std_bps"),
        (pl.col("min_premium") * 10000).round(2).alias("min_bps"),
        (pl.col("max_premium") * 10000).round(2).alias("max_bps"),
        (pl.col("pct_above_10bps") * 100).round(1).alias("pct_above_10bps"),
    ]
).select(["symbol", "mean_bps", "std_bps", "min_bps", "max_bps", "pct_above_10bps"])

premium_stats_bps

# %%
# 散点图：Premium 波动率与平均 Premium
fig = px.scatter(
    premium_stats_bps.to_pandas(),
    x="std_bps",
    y="mean_bps",
    size="pct_above_10bps",
    color="symbol",
    hover_name="symbol",
    title="Premium Volatility vs Mean Premium",
    labels={
        "std_bps": "Premium Volatility (bps)",
        "mean_bps": "Mean Premium (bps)",
        "pct_above_10bps": "% Time > 10bps",
    },
)

fig.update_layout(
    height=600,
    template="plotly_white",
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.15,
        xanchor="center",
        x=0.5,
    ),
    margin=dict(b=120),
)
fig.show()

print("\nInterpretation:")
print("- Top-right quadrant: High volatility, positive bias (bullish altcoins)")
print("- Larger bubbles: More arbitrage opportunities (premium often > 10bps)")

# %%
# 月度 Premium 热力图。部分月份存在极端值，例如 FTX 崩溃期间 SOL 为 −72 bps。
# 为了更清楚地展示典型模式，将颜色范围截断在 ±20 bps。

monthly_premium = (
    premium_df.with_columns([pl.col("timestamp").dt.strftime("%Y-%m").alias("month")])
    .group_by(["symbol", "month"])
    .agg(pl.col("premium_index_close").mean().alias("avg_premium"))
)

# 构造热力图透视表
heatmap_data = monthly_premium.pivot(on="month", index="symbol", values="avg_premium").sort(
    "symbol"
)

# 按顺序取得月份列
month_cols = sorted([c for c in heatmap_data.columns if c != "symbol"])
assets = heatmap_data["symbol"].to_list()

# 提取热力图数值
z_values = heatmap_data.select(month_cols).to_numpy() * 10000  # 转换为 bps

# 将颜色范围截断在 ±20 bps，以改善典型区间的可读性
COLOR_CLIP_BPS = 20

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=z_values,
        x=month_cols,
        y=assets,
        colorscale="RdBu",
        zmid=0,
        zmin=-COLOR_CLIP_BPS,
        zmax=COLOR_CLIP_BPS,
        colorbar=dict(title="Premium (bps)"),
    )
)

fig.update_layout(
    title=f"Monthly Average Premium by Asset (bps, color clipped at ±{COLOR_CLIP_BPS})",
    xaxis_title="Month",
    yaxis_title="Symbol",
    height=600,
    template="plotly_white",
)
fig.show()

# 列出超出颜色范围的极端值；图中以饱和颜色显示
extremes = (
    monthly_premium.filter(pl.col("avg_premium").abs() * 10000 > COLOR_CLIP_BPS)
    .with_columns((pl.col("avg_premium") * 10000).round(1).alias("avg_bps"))
    .select(["symbol", "month", "avg_bps"])
    .sort("avg_bps")
)
extremes

# %% [markdown]
# ---
#
# ## 第 5 节：资金费率估算
#
# Binance 每 8 小时根据 Premium Index 计算一次资金费率：
#
# $$\text{Funding Rate} = \text{clamp}(\text{Premium Index}, -0.05\%, 0.05\%) + \text{Interest Rate}$$
#
# 其中 Interest Rate 约为 0.01%，即每日 0.03%。
#
# 收取资金费的**年化收益率**为：
# $$\text{APY} = \text{Funding Rate} \times 3 \times 365$$


# %%
# 使用 Polars 原生表达式估算资金费率。
# 公式：funding_rate = clamp(premium, -0.05%, 0.05%) + interest_rate。
# 每 8 小时利率约为 0.01%，即 0.0001。
INTEREST_RATE = 0.0001

btc_funding = btc_premium.with_columns(
    # 将 Premium 限制在 [-0.05%, 0.05%]，再加利率项
    (pl.col("premium_index_close").clip(-0.0005, 0.0005) + INTEREST_RATE).alias("est_funding_rate"),
).with_columns(
    # 年化收益：每天 3 个资金费时段 × 365 天 × 100 转换为百分比
    (pl.col("est_funding_rate") * 3 * 365 * 100).alias("annualized_pct"),
)

avg_funding_rate = float(btc_funding["est_funding_rate"].mean())
ann_min = float(btc_funding["annualized_pct"].min())
ann_max = float(btc_funding["annualized_pct"].max())
ann_mean = float(btc_funding["annualized_pct"].mean())
print("BTC Estimated Funding Rate Analysis:")
print(f"  Average funding rate (per 8h): {avg_funding_rate * 100:.4f}%")
print(f"  Annualized return (avg): {ann_mean:.1f}%")
print(f"  Annualized return (max): {ann_max:.1f}%")
print(f"  Annualized return (min): {ann_min:.1f}%")

# %%
# 可视化年化资金费收益。单期资金费率限制在 ±0.05%，因此年化范围约受限于 ±55%，
# 即每天 3 个时段 × 365 天 × 0.05%。

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=btc_funding["timestamp"].to_list(),
        y=btc_funding["annualized_pct"].to_list(),
        mode="lines",
        name="Annualized Funding Return",
        line=dict(color="#F7931A", width=1),
    )
)

# 添加水平参考线
fig.add_hline(y=0, line_dash="dash", line_color="gray")
fig.add_hline(y=20, line_dash="dot", line_color="green", annotation_text="20% APY")
fig.add_hline(y=-20, line_dash="dot", line_color="red", annotation_text="-20% APY")

y_padding = 10
fig.update_layout(
    title="BTC Estimated Annualized Funding Return (%)",
    xaxis_title="Date",
    yaxis_title="Annualized Return (%)",
    yaxis=dict(range=[ann_min - y_padding, ann_max + y_padding]),
    height=400,
    template="plotly_white",
)
fig.show()

print(f"Annualized funding return range: {ann_min:.1f}% to {ann_max:.1f}%")

# %%
# 筛选估算资金费 APY 绝对值超过 20% 的 8 小时时段。资金费率上下限使单期费率受限于
# ±0.0005，再加 0.0001 利率项，因此 APY 上限约为 3 × 365 × 0.0006 × 100 = 65.7%，
# 下限约为 −43.8%；排名最前的记录都会落在上限处。
high_conviction = btc_funding.filter(pl.col("annualized_pct").abs() > 20)

print(
    f"High-conviction periods (|APY| > 20%): {len(high_conviction):,} of {len(btc_funding):,} 8h periods"
)
print(f"Share of total: {len(high_conviction) / len(btc_funding) * 100:.1f}%")

(
    high_conviction.sort("annualized_pct", descending=True)
    .head(10)
    .select(["timestamp", "premium_index_close", "est_funding_rate", "annualized_pct"])
)

# %% [markdown]
# ---
#
# ## 第 6 节：使用 CryptoDataManager
#
# `ml4t-data` 提供 `CryptoDataManager`，用于便捷读取 Premium Index 数据。

# %%
# 使用 `CryptoDataManager`，需要安装 `ml4t-data`；以下代码展示加密数据的程序化 API
from ml4t.data.crypto import CryptoDataManager  # noqa: F401

# `CryptoDataManager` 提供统一的加密数据读取 API。本 notebook 为简化流程，仍直接读取 Parquet。
print("CryptoDataManager API available from ml4t-data library.")
print("For this analysis, we use direct parquet loading for simplicity.")

# %% [markdown]
# ---
#
# ## 要点
#
# 以下结果概括了资金费率套利案例使用的 Binance Premium Index 面板。
#
# ### 定量结果
# - **面板规模**：19 个 USDT 保证金永续合约共 107,839 条 8 小时观测，覆盖 2020-01-01
#   至 2025-12-31。BTC/ETH 各有 6,555 条观测；SUIUSDT 自 2023 年 5 月起有 2,920 条。
# - **轻微偏空**：19 个合约的平均 Premium 均为负，范围约 −0.03 至 −2.6 bps，MKR
#   基本持平。因此，永续合约平均低于现货；在加入利率基准前，原始资金流通常由空头支付给多头。
# - **波动率差异**：BTC Premium 最窄，标准差为 5.6 bps。ETH、ADA、DOT 约为 6 至 7 bps，
#   是 BTC 的约 1.2 倍。尾部较宽的 altcoin 包括 SOL，标准差 36.7 bps，FTX 崩溃期间
#   最低 −1,915 bps，以及 XRP、UNI、COMP，标准差 10 至 11 bps。这反映的是阶段性脱锚，
#   而不是稳态波动率。
# - **套利频率**：视合约而定，5% 至 14% 的 8 小时时段满足 |Premium| > 10 bps；
#   BTC 为 5.0%，COMP/ATOM 为 13% 至 14%。
# - **资金费 APY**：Binance 的费率限制为 ±0.05%，另加 0.01% 利率，使 BTC 年化收益
#   上下限分别为 +65.7% 和 −43.8%。2020—2025 年已实现均值为 −5.7%；82.9% 的 8 小时
#   时段达到限制边界。Premium 较小时，利率基准会把 |APY| 推至 20% 以上。
#
# ### 对资金费率套利案例的含义
# - **方向很重要**：平均 Premium 为负，意味着这些合约采用 delta-neutral 的做空现货、
#   做多永续合约组合，平均能够获取结构性资金流；反向组合只在短暂的偏多脱锚期间获利。
# - **标的选择**：SOL、XRP、COMP 等宽尾 altcoin 的单次资金费机会最大，但策略也会暴露于
#   极端 Premium 尾部；BTC/ETH 的资金费流更窄、更稳定。
# - **必须识别状态**：30 日滚动 Premium 在 2021 年牛市和 2022 年熊市之间明显摆动，
#   静态阈值容易误触发。下游使用的状态感知信号见 `case_studies/crypto_perps_funding/`。
#
# **下一步**：`12_fx_pairs_eda` 将分析第三类接近全天候交易的数据，即 4 小时频 G10 外汇
# 货币对，以完成全球市场数据概览。
