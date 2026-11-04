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
# <a id="crypto-premium-index-funding-rate-arbitrage-data"></a>
#
# # 加密资产 Premium Index：资金费率套利数据
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
# 分析 Binance 永续合约 Premium Index，即决定每 8 小时资金费率的永续合约与现货价格偏离。
# 本 notebook 分析 2020 年 1 月至 2025 年 12 月的 19 个 USDT 保证金永续合约，并将原始
# Premium 序列转换为估算资金费率 APY，供资金费率套利案例使用。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - 读取 8 小时 Premium Index 面板并理解其 schema。
# - 刻画 BTC Premium 的分布与时间序列特征。
# - 比较主流币与 altcoin 的 Premium 波动率。
# - 将 Premium 转换为 Binance 带上下限的资金费率及其年化收益率。
#
# <a id="book-reference"></a>
#
# ## 对应章节
# 第 2 章 §2.2“各资产类别的市场数据版图”中的加密资产数据。基于该数据的资金费率套利
# 案例位于 `case_studies/crypto_perps_funding/`。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已生成加密资产永续合约和溢价 Parquet 文件（运行 `data/crypto/market/download.py`）。
# - 已取得 Binance 发布的资金费率结算数据，第 5 节会用它检验资金费率公式。永续合约下载器不会获取该数据；由
#   `case_studies/crypto_perps_funding/funding_data.py` 负责下载。
# - 可用加载器 `data.load_crypto_premium` 和
#   `case_studies.crypto_perps_funding.funding_data.load_funding_rates`。
#
# ---

# %%
"""加密资产 Premium Index：资金费率套利数据分析。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.crypto_perps_funding.funding_data import load_funding_rates
from data import load_crypto_premium
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 资金费率常数由 Binance 定义，而非自行设定：利率和 clamp 半宽都是公开合约条款，结算频率也由这些条款确定。
# 将它们单独声明而不直接写进计算式，便于读者在一个地方查看完整合约参数，也便于 CI 覆盖。

# %% tags=["parameters"]
# Binance 公布的资金费率条款，适用于 USDT 保证金永续合约。
INTEREST_RATE = 0.0001  # 每次结算的利率
FUNDING_CLAMP = 0.0005  # 对 (interest - premium) 应用 clamp 时的半宽
FUNDING_INTERVAL_HOURS = 8
PERIODS_PER_DAY = 24 // FUNDING_INTERVAL_HOURS

# 分析参数。
DEMO_SYMBOL = "BTCUSDT"
ROLLING_WINDOW_DAYS = 30
NOTABLE_PREMIUM = 0.001  # 10 个基点：状态划分和频率统计使用的阈值
COLOR_CLIP_BPS = 20
TAIL_CLIP_PCT = 0.5  # 跨资产直方图分箱前，从两端各剔除的百分比

# %% [markdown]
# ---
#
# <a id="section-1-understanding-the-premium-index"></a>
#
# ## 第 1 节：理解 Premium Index
#
# <a id="what-is-the-premium-index"></a>
#
# ### Premium Index 的定义
#
# **Premium Index** 衡量永续合约价格偏离标的指数的程度。简化来说，它是永续合约价格与现货价格之间的相对差异，
# 这是一个合适的直觉起点，但并非交易所采用的精确定义：
#
# $$\text{Premium Index} = \frac{\max(0,\ \text{Impact Bid} - \text{Price Index}) - \max(0,\ \text{Price Index} - \text{Impact Ask})}{\text{Price Index}}$$
#
# Impact Bid 和 Impact Ask 分别表示固定名义金额在买卖两侧能够成交的价格，因此分子衡量的是永续合约的*可执行*
# 报价偏离价格指数的程度。当价格指数落在二者之间时，分子两项都为零；这意味着 Premium Index 存在一个宽度等于
# 影响价差的**死区**，在其中会精确返回零。
#
# 这不是无关紧要的技术细节。正因如此，该列中有很大比例的数值精确为零，流动性差的合约零值占比远高于 BTC；
# 也正因如此，将这些零值当作缺失数据是错误的——`10_crypto_perps_eda` 对这三点都进行了测量。
#
# <a id="key-properties"></a>
#
# ### 关键性质
#
# 1. **正溢价**：Impact Bid 高于指数，即永续合约可执行报价偏高。
# 2. **负溢价**：Impact Ask 低于指数，即可执行报价偏低。
# 3. **精确为零**：价格指数位于影响价差范围内。
# 4. **资金费率**：根据 Premium Index 推导，在 Binance 每 8 小时结算一次。
#
# <a id="who-pays-whom"></a>
#
# ### 资金在双方之间如何转移
#
# Premium 的正负号并不能回答这一问题，而且这并非罕见边界情况。资金费率公式为
# $F = P + \operatorname{clamp}(I - P)$，其中利率 $I$ 为正。因此，只有当溢价低于 $I - c$ 时，资金费率才会
# 转为负值；即使溢价为零，多头仍会按利率向空头支付资金费率。第 5 节会推导该公式，并测量各种情况出现的频率。
#
# 支付方向由资金费率的正负决定：
#
# - **资金费率为正**：多头支付给空头。**做多现货**并**做空永续合约**可以在市场中性状态下收取资金费率。
# - **资金费率为负**：空头支付给多头。**做空现货**并**做多永续合约**可以收取资金费率。

# %%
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
# 示例数据：BTC Premium Index
btc_premium = premium_df.filter(pl.col("symbol") == DEMO_SYMBOL).sort("timestamp")

print(f"BTC Premium Index: {len(btc_premium):,} 8h observations")
print(f"Date range: {btc_premium['timestamp'].min()} to {btc_premium['timestamp'].max()}")

btc_premium.head(10)

# %% [markdown]
# ---
#
# <a id="section-2-premium-index-distribution"></a>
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
        marker_color=COLORS["copper"],
    )
)

# 添加均值和正负两个标准差的垂直线
mean_val = np.mean(btc_close_bps)
std_val = np.std(btc_close_bps)

fig.add_vline(
    x=mean_val,
    line_dash="dash",
    line_color=COLORS["negative"],
    annotation_text=f"Mean: {mean_val:.1f} bps",
)
fig.add_vline(
    x=mean_val + 2 * std_val,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text=f"+2σ: {mean_val + 2 * std_val:.1f} bps",
)
fig.add_vline(
    x=mean_val - 2 * std_val,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text=f"-2σ: {mean_val - 2 * std_val:.1f} bps",
)

fig.update_layout(
    title=f"{DEMO_SYMBOL} premium index distribution, basis points",
    xaxis_title="Premium Index (bps)",
    yaxis_title="Frequency",
    height=400,
)
show_plotly_with_alt(
    fig,
    "A histogram of the eight-hourly premium index in basis points, with dashed vertical lines marking the mean and two standard deviations either side. The mass is a tall narrow peak close to zero with long thin tails reaching much further left than right.",
)

# %%
print("BTC Premium Statistics:")
print(f"  Mean: {mean_val:.2f} bps")
print(f"  Std:  {std_val:.2f} bps")
print(f"  Min:  {np.min(btc_close_bps):.2f} bps")
print(f"  Max:  {np.max(btc_close_bps):.2f} bps")
print(f"  Skew: {((btc_close_bps - mean_val) ** 3).mean() / std_val**3:.2f}")

# %% [markdown]
# 下方四个面板在分箱前会分别剔除每条尾部最外侧的 0.5% 观测。仅限制坐标轴范围还不够：分箱宽度由完整数据范围
# 决定，因此发生数千基点偏离的合约会将主体部分压缩到两个分箱中。空数组保护用于缩减后的 CI 面板，因为某个标的
# 可能缺失，对空数组计算百分位数会报错。

# %%
major_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]

fig = make_subplots(rows=2, cols=2, subplot_titles=major_symbols)

colors = ml4t_palette(len(major_symbols), categorical=True)

for idx, (symbol, color) in enumerate(zip(major_symbols, colors, strict=False)):
    row = idx // 2 + 1
    col = idx % 2 + 1

    data = premium_df.filter(pl.col("symbol") == symbol)["premium_index_close"].to_numpy() * 10000

    if data.size:
        lo, hi = np.percentile(data, [TAIL_CLIP_PCT, 100 - TAIL_CLIP_PCT])
        data = data[(data >= lo) & (data <= hi)]

    fig.add_trace(
        go.Histogram(x=data, nbinsx=50, marker_color=color, name=symbol), row=row, col=col
    )

fig.update_layout(
    title="Premium index distribution, four major contracts",
    height=500,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Four histogram panels, one per contract, each showing the premium index in basis points with its outermost half percent of observations removed before binning. All four are centred near zero; the panels widen from the most liquid contract to the least.",
)

# %% [markdown]
# ---
#
# <a id="section-3-time-series-analysis"></a>
#
# ## 第 3 节：时间序列分析
#
# Premium Index 会随市场情绪变化。重点分析：
# 1. 长期趋势；
# 2. 牛市与熊市之间的状态切换；
# 3. 与价格变动的相关性。

# %% [markdown]
# 滚动窗口以天为单位指定，并在此处换算成观测数量，因为序列每 8 小时一条记录；如果频率发生变化，以行数指定的
# 窗口就会对应不同的时间跨度。

# %%
ROLLING_WINDOW_OBS = ROLLING_WINDOW_DAYS * PERIODS_PER_DAY

btc_bps = btc_premium.with_columns(
    (pl.col("premium_index_close") * 10000).alias("premium_bps"),
).with_columns(
    pl.col("premium_index_close")
    .rolling_mean(window_size=ROLLING_WINDOW_OBS)
    .alias("rolling_premium"),
)

# %%
# 绘制原始 8 小时 Premium 与 30 日滚动均值
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=[
        "Premium index, 8h observations (bps)",
        f"{ROLLING_WINDOW_DAYS}-day rolling average (bps)",
    ],
)

fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=btc_bps["premium_bps"].to_list(),
        mode="lines",
        name="8h Premium",
        line=dict(color=COLORS["copper"], width=1),
        opacity=0.6,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=btc_bps["timestamp"].to_list(),
        y=(btc_bps["rolling_premium"] * 10000).to_list(),
        mode="lines",
        name="30-Day Rolling Avg",
        line=dict(color=COLORS["negative"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.update_layout(
    height=600,
    showlegend=False,
    title=f"{DEMO_SYMBOL} premium index, raw and rolling average",
)
fig.update_yaxes(title_text="Premium (bps)", row=1, col=1)
fig.update_yaxes(title_text="Premium (bps)", row=2, col=1)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis across six years, each with a dashed line at zero. "
    "The upper panel plots the raw eight-hourly premium in basis points, a dense band around "
    "zero with occasional large excursions. The lower panel plots its rolling average, a much "
    "smoother line that sits above zero for a long stretch early in the sample and below it "
    "for a long stretch afterwards.",
)

# %%
# 报告 BTC Premium 的观测范围，为纵轴尺度提供参考
btc_bps_series = btc_bps["premium_bps"]
print(f"BTC premium range: {btc_bps_series.min():.1f} to {btc_bps_series.max():.1f} bps")

# %%
# 识别 Premium 状态
btc_regimes = btc_premium.with_columns(
    [
        # 根据溢价水平定义市场状态
        pl.when(pl.col("premium_index_close") > NOTABLE_PREMIUM)
        .then(pl.lit("High Premium (Bullish)"))
        .when(pl.col("premium_index_close") < -NOTABLE_PREMIUM)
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
# <a id="section-4-cross-asset-premium-comparison"></a>
#
# ## 第 4 节：跨资产 Premium 比较
#
# 不同加密资产的 Premium 动态存在差异：
# - **BTC/ETH**：波动率较低，Premium 较窄；
# - **山寨币**：波动率较高，Premium 摆动幅度较大。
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
            # 溢价绝对值超过 10 个基点的时间比例（可盈利套利阈值）
            (pl.col("premium_index_close").abs() > NOTABLE_PREMIUM)
            .mean()
            .alias("pct_above_notable"),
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
        (pl.col("pct_above_notable") * 100).round(1).alias("pct_above_notable"),
    ]
).select(["symbol", "mean_bps", "std_bps", "min_bps", "max_bps", "pct_above_notable"])

premium_stats_bps

# %%
# 散点图：Premium 波动率与平均 Premium
fig = px.scatter(
    premium_stats_bps.to_pandas(),
    x="std_bps",
    y="mean_bps",
    size="pct_above_notable",
    color="symbol",
    hover_name="symbol",
    title="Mean premium against premium volatility, by contract",
    labels={
        "std_bps": "Premium Volatility (bps)",
        "mean_bps": "Mean Premium (bps)",
        "pct_above_notable": "% of periods beyond the notable level",
    },
)

fig.update_layout(
    height=600,
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.15,
        xanchor="center",
        x=0.5,
    ),
    margin=dict(b=120),
)
show_plotly_with_alt(
    fig,
    "A scatter of mean premium against premium volatility, both in basis points, one marked point per contract, sized by how often the premium exceeds the notable level. Every point sits at or below zero on the vertical axis, and they spread rightwards along the volatility axis with the least liquid contracts furthest out.",
)

print("\nInterpretation:")
print("- Top-right quadrant: High volatility, positive bias (bullish altcoins)")
print("- Larger bubbles: More arbitrage opportunities (premium often > 10bps)")

# %% [markdown]
# 下方热力图的颜色刻度经过截断。少数合约月份的取值极端；若不截断，它们会决定整幅图的范围，并使其他所有单元
# 都呈现相同颜色。截断的极端值会在图后列出，而不会隐藏。

# %%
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
    title="Monthly average premium by contract, colour clipped",
    xaxis_title="Month",
    yaxis_title="Symbol",
    height=600,
)
show_plotly_with_alt(
    fig,
    "A heatmap with months across the horizontal axis and contracts up the vertical, shaded from one colour for negative average premium through neutral at zero to another for positive, with the scale clipped. Most cells sit close to neutral; isolated rows and columns saturate at the negative end, and the top rows are blank where a contract had not listed yet.",
)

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
# <a id="section-5-funding-rate-estimation"></a>
#
# ## 第 5 节：资金费率估算
#
# Premium Index 的*用途*就是计算资金费率：市场一方每八小时向另一方支付一次，资金费率由该指数计算。Binance 使用
# 以下公式：
#
# $$F = P + \operatorname{clamp}\!\left(I - P,\ -c,\ +c\right)$$
#
# 其中，$P$ 为 Premium Index，$I$ 为利率，$c$ 为 clamp 半宽。这两个常数都是 Binance 公布的合约条款，并在参数
# 单元中分别声明为 `INTEREST_RATE` 和 `FUNDING_CLAMP`，以确保下方计算和读者看到的是同一组数值。
#
# **clamp 作用于差值，而非溢价本身**；这会从性质上改变结果，而不只是造成小幅差异。当 $|I - P|$ 位于 clamp
# 范围内时，clamp 不起作用，公式化简为 $F = P + (I - P) = I$，无论溢价数值是多少，资金费率都*恰好*等于
# 利率。只有超出该区间后，溢价才会影响资金费率。
#
# 因此，资金费率本身也有一个死区，与第 1 节中的 Premium Index 类似：输入在一定范围内变化时，公式输出固定不变。
# 将 clamp 错用在 $P$ 上，即 $\operatorname{clamp}(P) + I$，是一个自然但错误的解读；这种写法会完全消除死区，
# 使本应平坦的实际资金费率序列出现变化。
#
# **年化方法：** $\text{APY} = F \times 3 \times 365$，即每天结算三次。
#
# <a id="pairing-an-estimate-with-its-settlement"></a>
#
# ### 将估算值与结算值配对
#
# 在将公式与其他结果对照之前，必须先明确一件事：Premium bar 上的时间戳代表什么。Binance 用 bar *开盘*时间为
# K 线加时间戳（存档中的字段为 `open_time`；`data/crypto/market/download.py` 会将其原样写入 `timestamp` 列）。
# 因此，时间戳为 00:00 的 8 小时 bar 覆盖 00:00 至 08:00，其收盘值是该时间段结束时的溢价；交易所会在**08:00**
# 对这一时间段取平均并结算资金费率。
#
# 因此，时间戳为 `t` 的行估算的是 `t + 8h` 时的结算，而非 `t` 时的结算。bar 和结算都落在 00:00、08:00、
# 16:00 这一时间网格上，因此按原始时间戳连接会得到完整数据且不报错——但每个估算值都会与提前一个周期的结算值
# 比较。下方会将结算时间计算为一列，要求连接时明确使用该列。

# %%
premium_col = pl.col("premium_index_close")
btc_funding = btc_premium.with_columns(
    (premium_col + (INTEREST_RATE - premium_col).clip(-FUNDING_CLAMP, FUNDING_CLAMP)).alias(
        "est_funding_rate"
    ),
    (premium_col.clip(-FUNDING_CLAMP, FUNDING_CLAMP) + INTEREST_RATE).alias("clamp_on_premium"),
    (pl.col("timestamp") + pl.duration(hours=FUNDING_INTERVAL_HOURS)).alias("settles_at"),
).with_columns(
    (pl.col("est_funding_rate") * PERIODS_PER_DAY * 365 * 100).alias("annualized_pct"),
)

_pinned = btc_funding.filter((pl.col("est_funding_rate") - INTEREST_RATE).abs() < 1e-12).height
print(
    f"Periods where the clamp binds: "
    f"{btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height:,} of "
    f"{len(btc_funding):,} "
    f"({100 * btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height / len(btc_funding):.1f}%)"
)
print(
    f"Periods where funding is pinned at exactly the interest rate: {_pinned:,} "
    f"({100 * _pinned / len(btc_funding):.1f}%)"
)

# %% [markdown]
# <a id="checking-the-formula-against-what-was-actually-charged"></a>
#
# ### 将公式与实际收取的资金费率进行核对
#
# 无需盲目信任估算结果。Binance 会公布每个结算周期实际结算的资金费率，案例研究的下载流程也会保留该数据，因此
# 可以用交易所自身六年的数据检验公式。这样，“公式如下”就变成一项可能失败的主张；该检查也能区分对 clamp 的两种
# 解读。

# %%
realized_funding = load_funding_rates(symbols=[DEMO_SYMBOL]).select(
    "timestamp", "symbol", pl.col("funding_rate").cast(pl.Float64).alias("realized")
)

check = btc_funding.join(
    realized_funding,
    left_on=["settles_at", "symbol"],
    right_on=["timestamp", "symbol"],
    how="inner",
)
print(f"Settlements with both an estimate and a realized rate: {len(check):,}")
for label, col in [
    ("clamp on (interest - premium)", "est_funding_rate"),
    ("clamp on the premium", "clamp_on_premium"),
]:
    err = (pl.col(col) - pl.col("realized")).abs()
    stats = check.select(err.mean().alias("mae"), (err < 1e-9).mean().alias("exact"))
    print(f"  {label:32s} mean abs error {stats['mae'][0]:.6f}   exact {stats['exact'][0]:.1%}")

_realized_pinned = check.filter((pl.col("realized") - INTEREST_RATE).abs() < 1e-12).height
print(
    f"Realized funding exactly at the interest rate: {_realized_pinned:,} of {len(check):,} "
    f"({100 * _realized_pinned / len(check):.1f}%)"
)

# %% [markdown]
# <a id="the-alignment-is-a-claim-too-and-the-same-data-tests-it"></a>
#
# ### 时间对齐本身也是一项主张，同样可以用数据检验
#
# 上方的 8 小时偏移是根据下载流程读取的，并非实测得到。若偏移错误，也会像原始连接那样静默失败：任何结算周期
# 整数倍的偏移都会落在时间网格上，并返回几乎完整的数据行。不同偏移的区别在于估算值与配对费率的吻合程度；遍历
# 各种偏移量可以明确找出正确值，而不是依赖假设。

# %%
for offset in (-FUNDING_INTERVAL_HOURS, 0, FUNDING_INTERVAL_HOURS, 2 * FUNDING_INTERVAL_HOURS):
    paired = btc_funding.with_columns(
        (pl.col("timestamp") + pl.duration(hours=offset)).alias("paired_at")
    ).join(
        realized_funding,
        left_on=["paired_at", "symbol"],
        right_on=["timestamp", "symbol"],
        how="inner",
    )
    err = (pl.col("est_funding_rate") - pl.col("realized")).abs()
    stats = paired.select(
        err.mean().alias("mae"),
        (err < 1e-9).mean().alias("exact"),
        pl.corr("est_funding_rate", "realized").alias("corr"),
    )
    print(
        f"  bar stamped t paired with settlement t{offset:+3d}h:  rows {len(paired):,}   "
        f"mean abs error {stats['mae'][0]:.6f}   exact {stats['exact'][0]:.1%}   "
        f"correlation {stats['corr'][0]:.3f}"
    )

# %% [markdown]
# 每种偏移都能成功连接，平均绝对误差也相近，单靠它们无法作出判断。相关系数则可以：它在向前偏移一个周期时达到
# 峰值，并向两侧下降；此时估算值和实际资金费率都根据相同的八小时溢价计算。错误的配对仍会相关，因为资金费率在
# 相邻结算期间具有持续性。因此，单独观察某种错位结果也可能觉得合理，只有遍历偏移量才能找到正确对齐方式。
#
# 确定配对方式后，公式比较结果也就清楚了：正确的公开公式比错误解读更接近交易所费率数倍；并且只有正确公式能
# 产生数据中真实存在的点质量——超过三分之一的 BTC 实际结算值精确到最后一位小数都等于利率。若直接对溢价应用
# clamp，几乎不会得到这一数值。
#
# 两者接近但并不完全相同，值得说明原因，而不是将其归为噪声。Binance 根据结算区间内 Premium Index 的时间加权
# 平均值计算资金费率，采样频率远高于本 Notebook 使用的 8 小时 bar。使用 bar 收盘值只是对该平均值的代理。在本
# 文件可支持的几种代理指标中，它与交易所结果最接近——使用 bar 均值或最高价与最低价中点的结果都更差——但它终究
# 只是代理，残差就是使用代理所付出的误差。
#
# 因此，这一估算足以用于分析资金费率的形态，但在实际费率数据存在时不能替代实际序列。案例研究使用的就是实际
# 资金费率。

# %%
avg_funding_rate = float(btc_funding["est_funding_rate"].mean())
ann_min = float(btc_funding["annualized_pct"].min())
ann_max = float(btc_funding["annualized_pct"].max())
ann_mean = float(btc_funding["annualized_pct"].mean())
print("BTC Estimated Funding Rate Analysis:")
print(f"  Average funding rate (per 8h): {avg_funding_rate * 100:.4f}%")
print(f"  Annualized return (avg): {ann_mean:.1f}%")
print(f"  Annualized return (max): {ann_max:.1f}%")
print(f"  Annualized return (min): {ann_min:.1f}%")

# %% [markdown]
# <a id="the-clamp-does-not-bound-the-funding-rate"></a>
#
# ### clamp 不会限制资金费率的范围
#
# 很容易把 clamp 误读成上限：每次结算时资金费率只能在利率上下各偏离 5 个基点，因此 APY 上限约为百分之几十。
# 这只是从另一个方向误读了同一公式。在死区之外，clamp 达到边界，公式变为 $F = P \mp c$，其中 $c$ 是 clamp
# 半宽；资金费率会随溢价变化。clamp 限制的是资金费率与溢价之间的偏离幅度，**而不是**资金费率本身的大小。
#
# 在检验这种误读前，值得先写出它本身的上下限，因为二者并不关于零对称：$\operatorname{clamp}(P) + I$ 的范围
# 是 $I - c$ 到 $I + c$，整体由利率偏移。若只将 $|F|$ 与上限比较，就会漏掉所有低于下限的违例。
#
# 实际结算序列能够给出答案，而且差异并非细微。

# %%
realized_all = load_funding_rates().select(
    "symbol", pl.col("funding_rate").cast(pl.Float64).alias("realized")
)

_supposed_floor = INTEREST_RATE - FUNDING_CLAMP
_supposed_ceiling = INTEREST_RATE + FUNDING_CLAMP
_beyond = (pl.col("realized") < _supposed_floor) | (pl.col("realized") > _supposed_ceiling)
_btc_realized = realized_all.filter(pl.col("symbol") == DEMO_SYMBOL)["realized"]
_annualize = PERIODS_PER_DAY * 365 * 100

print(
    f"If the clamp bounded funding, it would run {_supposed_floor:.4f} to "
    f"{_supposed_ceiling:.4f} per settlement "
    f"({_supposed_floor * _annualize:.1f}% to {_supposed_ceiling * _annualize:.1f}% APY)"
)
print(
    f"Realized {DEMO_SYMBOL} funding actually ranges "
    f"{_btc_realized.min():.4f} to {_btc_realized.max():.4f} "
    f"({_btc_realized.min() * _annualize:.0f}% to {_btc_realized.max() * _annualize:.0f}% APY)"
)
print(
    f"  settlements outside those bounds: "
    f"{realized_all.filter(pl.col('symbol') == DEMO_SYMBOL).select(_beyond.mean()).item():.2%}"
)

realized_all.group_by("symbol").agg(
    pl.col("realized").mean().alias("mean_rate"),
    pl.col("realized").min().alias("min_observed"),
    pl.col("realized").max().alias("max_observed"),
    _beyond.mean().alias("share_outside_supposed_bounds"),
).sort("min_observed")

# %% [markdown]
# 资金费率确实存在硬上限，但它属于另一套机制，范围宽得多，而且按合约分别设置，并非全市场统一。上表并未展示
# 这个上限：表中各列是每份合约实际结算过的最大和最小费率，只能给强制上限提供界内边界，无法说明上限位置或样本
# 期间是否变化。但这些结果足以说明当前问题：观测到的极值已经远超 clamp 范围，而且各合约间相差一个数量级。若将
# clamp 误认为资金费率上限，就会将资金费率策略的尾部风险低估数倍；对于流动性差的合约，低估程度还会更高。

# %%
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=btc_funding["settles_at"].to_list(),
        y=btc_funding["annualized_pct"].to_list(),
        mode="lines",
        name="Annualized Funding Return",
        line=dict(color=COLORS["copper"], width=1),
    )
)

# 添加水平参考线
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_hline(y=20, line_dash="dot", line_color=COLORS["positive"], annotation_text="20% APY")
fig.add_hline(y=-20, line_dash="dot", line_color=COLORS["negative"], annotation_text="-20% APY")

y_padding = 10
fig.update_layout(
    title=f"{DEMO_SYMBOL} estimated annualized funding return",
    xaxis_title="Date",
    yaxis_title="Annualized Return (%)",
    yaxis=dict(range=[ann_min - y_padding, ann_max + y_padding]),
    height=400,
)
show_plotly_with_alt(
    fig,
    "A time series of the estimated annualized funding return in percent across six years, with a dashed line at zero and dotted reference lines at plus and minus twenty percent. The line oscillates around zero, spending long stretches within the reference lines and spiking well beyond them in both directions.",
)

print(f"Annualized funding return range: {ann_min:.1f}% to {ann_max:.1f}%")

# %% [markdown]
# 还需要计算另一个数值，并谨慎标注。估算 APY 超过指定阈值的结算比例，与 clamp 生效的结算比例是不同指标，而且
# 两者只存在单向关系：APY 超过阈值时，clamp 必然生效，因为 clamp 未生效时，资金费率会固定为利率，年化后远低于
# 任何有意义的阈值。反过来，clamp 生效并不意味着 APY 超过阈值：只要溢价与利率的距离超过 clamp 半宽，clamp 就会
# 生效，这种情况很常见，但对应 APY 通常离阈值还很远。

# %%
APY_THRESHOLD_PCT = 20
high_conviction = btc_funding.filter(pl.col("annualized_pct").abs() > APY_THRESHOLD_PCT)
_clamp_binds = btc_funding.filter((INTEREST_RATE - premium_col).abs() > FUNDING_CLAMP).height

print(
    f"Settlements with |APY| above {APY_THRESHOLD_PCT}%: {len(high_conviction):,} of "
    f"{len(btc_funding):,} ({100 * len(high_conviction) / len(btc_funding):.1f}%)"
)
print(
    f"Settlements where the clamp binds:       {_clamp_binds:,} of {len(btc_funding):,} "
    f"({100 * _clamp_binds / len(btc_funding):.1f}%)"
)
print(
    f"Without a binding clamp funding is exactly {INTEREST_RATE:.4f}, or "
    f"{INTEREST_RATE * _annualize:.2f}% APY, so every settlement above the threshold is one "
    f"where the clamp binds. The converse does not hold."
)

(
    high_conviction.sort("annualized_pct", descending=True)
    .head(10)
    .select(["settles_at", "premium_index_close", "est_funding_rate", "annualized_pct"])
)

# %% [markdown]
# ---
#
# <a id="section-6-loading-this-data-elsewhere"></a>
#
# ## 第 6 节：在其他位置加载这些数据
#
# 上述所有内容都通过 `load_crypto_premium` 加载数据，这也是本书其余部分使用的加载器。`ml4t-data` 程序包还提供
# `CryptoDataManager`，这是针对同一批文件的类式 API；案例研究在既需要下载也需要读取数据时会使用该接口。
#
# 上述各节已经展示了所有必要用法，因此本节仅说明应使用哪个入口，而不再导入某个接口来打印“它存在”。读取面板
# 使用 `load_crypto_premium`；还需要下载数据时使用 `CryptoDataManager`。

# %% [markdown]
# ---
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **Premium Index 不等于永续合约与现货之间的价格差，这一区别很重要。** Binance 根据 Impact Bid 和 Impact
#    Ask 相对于 Price Index 计算该指标；当指数位于二者之间时，分子为零。死区解释了为何该列有大量精确零值、为何
#    流动性越差零值占比越高，也说明这些零值是测量结果而非数据缺口。`10_crypto_perps_eda` 对这三点都进行了测量。
#
# 2. **资金费率 clamp 作用于差值，而非溢价本身。** Binance 按 $F = P + \operatorname{clamp}(I - P)$ 结算；
#    因此，只要溢价位于利率的 clamp 范围内，整个表达式就精确等于利率。资金费率由此产生自身的死区；在流动性最好
#    的合约中，实际结算值有超过三分之一恰好落在死区内。若直接对溢价进行 clamp，则会消除该点质量，且复现交易所
#    费率的准确度会降低数倍。上方已计算这两个版本，并与六年的公开结算数据进行了评分。
#
# 3. **clamp 不会限定资金费率上限。** 在死区之外，clamp 达到边界，资金费率会以固定偏移量跟随溢价变化，因此该
#    机制本身不会限制费率范围。实际结算值会达到 clamp 看似暗示的上限的数倍；真实上限则是每份合约单独设置的另一项
#    限制，在此资产池中各合约间相差一个数量级。将 clamp 误认为上限，会严重低估资金费率策略的尾部风险，尤其是
#    尾部风险最大的那些合约。
#
# 4. **同一标签下有两个不同计数。** 估算 APY 超过指定阈值的结算比例，与 clamp 生效的结算比例并非同一指标，且
#    两者只存在单向关系：超过阈值时 clamp 必然生效，但 clamp 经常会在溢价只使 APY 略微变化时生效。上方分别打印
#    了两项比例，两者相差数十个百分点。
#
# 5. **该估算是代理指标，应明确这一点。** Binance 根据结算区间内溢价的时间加权平均值计算资金费率；本 Notebook
#    只有八小时 bar，因此使用其收盘值。这是现有数据能够支持的最准确代理，但仍不完全精确。实际结算序列可用时应
#    使用实际值，案例研究就是如此处理的。
#
# 6. **整个资产池的 Premium 波动率相差超过一个数量级**，且差异是阶段性出现的，而非稳定存在：价差最大的合约
#    只需少数几次偏离就能贡献大部分标准差。资金费率策略选择合约，本质上是在选择要持有哪一侧的尾部风险；上方按
#    代码列出的表格可用于作出这一选择。
#
# <a id="implications-for-the-funding-arbitrage-case-study"></a>
#
# ### 对资金费率套利案例研究的启示
#
# - **方向**：该面板中所有合约的平均溢价均为负，但几乎所有合约的实际平均资金费率却为*正*。这一变换是单调的——
#   溢价越高，资金费率不会越低——但不会保留正负号：在覆盖利率的 clamp 范围内，资金费率会保持在利率水平，而
#   利率为正。该平台是否足以使均值跨过零，取决于分布中低于平台的部分占比及其距离；这要看当前样本，而非公式必然
#   推论。在本样本中，均值确实跨过了零。应根据上方逐代码表中的实际资金费率判断方向，而非根据溢价符号；两者都应
#   视为当前窗口的特征，而不是普遍规律。
# - **市场状态**：滚动溢价会在较长时段内改变符号，因此固定阈值可能只在一种状态下触发，而在另一种状态下从不触发。
#   `case_studies/crypto_perps_funding/` 中实现了考虑状态变化的版本。
# - **并列值**：在最稀薄的合约中，溢价零值点质量达到观测数的三分之一。因此，基于该列构建的任何百分位或 z-score
#   特征，都在对一个包含大量并列值的分布进行标准化。
#
# **下一步**：`12_fx_pairs_eda` 将概览第三类接近 24/7 交易的数据——以 4 小时频率记录的 G10 外汇货币对——
# 并完成全球市场数据概览。
