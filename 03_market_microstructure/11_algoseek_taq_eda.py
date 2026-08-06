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
# # AlgoSeek TAQ：市场暴跌日的微观结构
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 分析 2020 年 3 月 16 日的 AAPL 逐笔 TAQ 数据。当日 S&P 500 下跌约 12%，创 1987 年
# 以来最大单日跌幅。本节观察报价活动、价差、交易场所分散度、成交流和价格等微观结构
# 变量在极端压力下的表现。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 通过 `load_nasdaq100_taq` 加载具有纳秒精度的 AlgoSeek TAQ 事件流，并筛选常规交易时段；
# - 量化平静的危机前基线与 3 月 16 日恐慌交易时段之间，报价更新频率、NBBO 价差和
#   成交记录场所分布如何变化；
# - 在同一 TAQ 事件流中区分成交与 NBBO 更新，并说明 TAQ 为何不提供订单簿深度。
#
# ## 对应章节
#
# §3.2“现代市场数据 feed 的结构”中的 AlgoSeek TAQ 部分；§3.3 将本 Notebook 与
# `12_algoseek_taq_lob_reconstruction` 一起用于分析 2020 年 3 月暴跌期间的逐笔模式。
#
# ## 前置条件
#
# - AlgoSeek TAQ parquet 位于
#   `data/equities/market/microstructure/algoseek_taq/`，通过 AlgoSeek loader 下载；
#   重点日期为 2020-03-16，标的为 AAPL。

# %%
"""分析 2020 年 3 月 16 日 AAPL 的逐笔市场微观结构。"""

from datetime import time

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_taq

# ML4T Blue Period 配色。
COLORS = {
    "blue": "#1E3A5F",
    "accent": "#4A90A4",
    "warm": "#8B4513",
    "neutral": "#5D5D5D",
}


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %% [markdown]
# ## 1. 加载数据
#
# 加载 AAPL 在 2020 年 3 月 16 日的数据，并立即筛选常规交易时段。盘前和盘后流动性较低、
# 价差较大，会改变本节统计口径。

# %%
SYMBOL = "AAPL"
DATE = "20200316"
DATE_ISO = f"{DATE[:4]}-{DATE[4:6]}-{DATE[6:]}"

# 常规交易时段，美国东部时间。
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

# 加载并筛选常规交易时段。
taq_raw = load_nasdaq100_taq(symbols=[SYMBOL], start_date=DATE_ISO, end_date=DATE_ISO)

taq = taq_raw.filter(
    (pl.col("timestamp").dt.time() >= MARKET_OPEN) & (pl.col("timestamp").dt.time() <= MARKET_CLOSE)
)

print(f"=== {SYMBOL} on March 16, 2020 ===")
print(f"Raw events: {len(taq_raw):,}")
print(f"Regular hours: {len(taq):,} ({len(taq) / len(taq_raw) * 100:.1f}%)")

# %% [markdown]
# 大部分活动发生在常规交易时段。若保留盘前盘后事件，价差分析会混入不同流动性状态下的
# 极端值。

# %%
# 事件类型构成。
event_counts = (
    taq.group_by("event_type")
    .len()
    .with_columns((pl.col("len") / pl.sum("len") * 100).alias("pct"))
    .sort("len", descending=True)
)

print("\nEvent composition:")
for row in event_counts.iter_rows(named=True):
    print(f"  {row['event_type']:15} {row['len']:>10,} ({row['pct']:5.1f}%)")

# %% [markdown]
# **主要观察**：报价更新数量约为成交的 10 倍。这反映了做市商如何根据订单流和信息持续
# 调整报价，报价流才是价格发现真正发生的地方。成交只是冰山一角。

# %% [markdown]
# ## 2. 开盘冲击
#
# 3 月 16 日低开 7%，立即触发一级市场熔断。下面考察全天交易活动如何变化。

# %%
# 提取成交，并按本样本的数据质量规则剔除异常记录：
# - 条件码 80000002 对应价格错误的延迟报告成交，本样本中价格均为 277.97 美元；
# - 当日有效成交集中在 240–260 美元附近，因此使用 235–265 美元作为宽松边界。
trades = taq.filter(
    (pl.col("event_type") == "TRADE")
    & (pl.col("conditions") != "80000002")  # 排除价格错误的延迟报告成交。
    & (pl.col("price") >= 235)  # 排除明显偏低的异常价格。
    & (pl.col("price") <= 265)  # 排除 277.97 美元等异常高价记录。
)

# 按分钟聚合。
minute_activity = (
    trades.with_columns(pl.col("timestamp").dt.truncate("1m").alias("minute"))
    .group_by("minute")
    .agg(
        pl.len().alias("trade_count"),
        pl.col("quantity").sum().alias("volume"),
        pl.col("price").mean().alias("vwap"),
    )
    .sort("minute")
)

# %%
# 绘制日内成交活动。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.6, 0.4],
    shared_xaxes=True,
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=minute_activity["minute"].to_list(),
        y=minute_activity["trade_count"].to_list(),
        name="Trades/min",
        line=dict(color=COLORS["blue"], width=1),
        fill="tozeroy",
        fillcolor="rgba(30, 58, 95, 0.3)",
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Bar(
        x=minute_activity["minute"].to_list(),
        y=minute_activity["volume"].to_list(),
        name="Volume",
        marker_color=COLORS["warm"],
        opacity=0.7,
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=f"Intraday Trading Activity - {SYMBOL} (March 16, 2020)",
    height=500,
    showlegend=False,
)
fig.update_yaxes(title_text="Trades per Minute", row=1, col=1)
fig.update_yaxes(title_text="Volume (shares)", tickformat=",", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

fig.show()

# %%
# 量化该日内模式
open_hour = minute_activity.filter(pl.col("minute").dt.hour() == 9)
midday = minute_activity.filter(pl.col("minute").dt.hour().is_between(11, 14))
close_hour = minute_activity.filter(pl.col("minute").dt.hour() == 15)

print("=== Trading Intensity by Period ===")
print(f"Opening hour (9:30-10:30):  {open_hour['trade_count'].mean():,.0f} trades/min avg")
print(f"Midday (11:00-14:00):       {midday['trade_count'].mean():,.0f} trades/min avg")
print(f"Closing hour (15:00-16:00): {close_hour['trade_count'].mean():,.0f} trades/min avg")

# %% [markdown]
# **U 形模式被放大**：正常交易日中，开盘和收盘的活跃度通常是午间的 2-3 倍。
# 3 月 16 日的开盘尖峰尤为极端，隔夜积累的卖单同时涌入市场。熔断暂停（9:34-9:49）
# 表现为最初激增后的短暂低谷。

# %% [markdown]
# ## 3. 价差动态：压力时期的即时成交成本
#
# Bid-ask spread 是即时成交的价格。在平静市场中，AAPL 的价差为 1-2 美分，
# 约 1-2 bps。3 月 16 日发生了什么？

# %%
# 只提取 NBBO（National Best Bid and Offer，全国最优买卖报价）事件。
# `QUOTE BID NB` 和 `QUOTE ASK NB` 分别表示全市场汇总后的最优买价与最优卖价。
# 同时剔除部分交易场所产生的零价格空报价或陈旧报价。

nbbo_quotes = (
    taq.filter(
        pl.col("event_type").str.contains("NB")  # 仅保留 NBBO 报价。
        & (pl.col("price") > 0)  # 剔除零价格报价。
    )
    .select(["timestamp", "event_type", "price"])
    .sort("timestamp")
)

# 将买价和卖价展开为独立列，再以前值填充未更新的一侧报价。
nbbo_raw = (
    nbbo_quotes.with_columns(
        pl.when(pl.col("event_type") == "QUOTE BID NB").then(pl.col("price")).alias("bid"),
        pl.when(pl.col("event_type") == "QUOTE ASK NB").then(pl.col("price")).alias("ask"),
    )
    .select(["timestamp", "bid", "ask"])
    .with_columns(
        pl.col("bid").forward_fill(),
        pl.col("ask").forward_fill(),
    )
    .drop_nulls()  # 在买卖两侧报价尚未同时出现之前删除不完整记录。
)

# %%
# 按 1 秒采样以便绘图，每秒取最后一条报价状态。
nbbo = (
    nbbo_raw.group_by_dynamic("timestamp", every="1s")
    .agg(
        pl.col("bid").last(),
        pl.col("ask").last(),
    )
    .with_columns(
        (pl.col("ask") - pl.col("bid")).alias("spread"),
        ((pl.col("ask") - pl.col("bid")) / ((pl.col("ask") + pl.col("bid")) / 2) * 10000).alias(
            "spread_bps"
        ),
        ((pl.col("bid") + pl.col("ask")) / 2).alias("midpoint"),
    )
    .filter(pl.col("spread") > 0)  # 剔除 crossed 或 locked quote。
    .filter(pl.col("spread_bps") < 500)  # 按本分析规则剔除价差超过 5% 的极端记录。
)

# %%
# 汇总常规交易时段的价差统计量。
spread_stats = nbbo.select(
    pl.col("spread_bps").mean().alias("mean"),
    pl.col("spread_bps").median().alias("median"),
    pl.col("spread_bps").quantile(0.95).alias("p95"),
    pl.col("spread_bps").max().alias("max"),
)

print("=== Spread Statistics (Regular Hours) ===")
print(f"  Mean:   {spread_stats['mean'][0]:>6.1f} bps")
print(f"  Median: {spread_stats['median'][0]:>6.1f} bps")
print(f"  95th:   {spread_stats['p95'][0]:>6.1f} bps")
print(f"  Max:    {spread_stats['max'][0]:>6.1f} bps")

# 正常交易日对照
print("\n  (Normal day median for AAPL: ~1-2 bps)")

# %%
# 绘制价差与中间价的日内路径。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.6, 0.4],
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=("Bid-Ask Spread", "Midpoint Price"),
)

spread_cap = nbbo["spread_bps"].quantile(0.99)

fig.add_trace(
    go.Scatter(
        x=nbbo["timestamp"].to_list(),
        y=nbbo["spread_bps"].clip(upper_bound=spread_cap).to_list(),
        name="Spread",
        line=dict(color=COLORS["warm"], width=1),
        fill="tozeroy",
        fillcolor="rgba(139, 69, 19, 0.2)",
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=nbbo["timestamp"].to_list(),
        y=nbbo["midpoint"].to_list(),
        name="Midpoint",
        line=dict(color=COLORS["blue"], width=1),
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=f"Spread Dynamics During Market Stress - {SYMBOL} (March 16, 2020)",
    height=500,
    showlegend=False,
)
fig.update_yaxes(title_text=f"Spread (bps, capped at {spread_cap:.0f})", row=1, col=1)
fig.update_yaxes(title_text="Price ($)", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

fig.show()

# %% [markdown]
# **价差告诉我们什么**：
#
# - 开盘时价差飙升，因为做市商扩大报价以防范 adverse selection。他们无法判断下一笔
#   成交来自知情交易还是噪声
# - 午间随着波动回落、做市商恢复信心，价差收窄
# - 即使是中位价差（约 2.4 bps），也比正常交易日宽 2-3 倍
# - 价差与价格的关系十分清楚：价格急跌时，不确定性上升，价差随之扩大

# %% [markdown]
# ## 4. 交易场所分散度：流动性分布
#
# 现代股票市场分散在 16 个以上交易所和数十个 dark pool。压力期间，流动性会集中还是分散？

# %%
# 按交易场所汇总成交笔数、成交量及成交量占比。
exchange_dist = (
    trades.group_by("exchange")
    .agg(
        pl.len().alias("trades"),
        pl.col("quantity").sum().alias("volume"),
    )
    .with_columns((pl.col("volume") / pl.sum("volume") * 100).alias("share"))
    .sort("volume", descending=True)
)

# 输出成交量排名前十的交易场所。
print("=== Exchange Market Share (by volume) ===")
for row in exchange_dist.head(10).iter_rows(named=True):
    print(f"  {row['exchange']:4} {row['share']:5.1f}%  ({row['trades']:,} trades)")

# %%
# 绘制前十大交易场所的成交量占比。
top_exchanges = exchange_dist.head(10)

fig = px.bar(
    top_exchanges.to_pandas(),
    y="exchange",
    x="share",
    orientation="h",
    text="share",
    color_discrete_sequence=[COLORS["blue"]],
)

fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")

fig.update_layout(
    title=f"Exchange Market Share - {SYMBOL} (March 16, 2020)",
    xaxis_title="Volume Share (%)",
    yaxis_title="Exchange",
    yaxis=dict(categoryorder="total ascending"),
    height=400,
    showlegend=False,
)

fig.show()

# %% [markdown]
# **场所分布解读**（图中使用交易场所名称）：
# - **NASDAQ**（43.2%）：AAPL 的主要上市交易所；
# - **FINRA**（21.6%）：场外成交通过 Trade Reporting Facility（TRF）报告，其中
#   包括 dark pool 与券商内部撮合成交；当日占比位列第二；
# - **Cboe/BATS 系列**：BATS（9.9%）、EDGX（6.7%）、EDGA（1.0%）、BATS Y（0.8%）；
# - **CSE**（6.5%）、**NYSE Arca**（6.1%）、**NASDAQ BX**（1.9%）、**NYSE**（0.8%）。
#
# **结论**：即使处于极端压力时段，成交仍分散在多个场所，且没有单一场所占据过半
# 成交量。研究跨场所流动性或构建执行算法时，需要汇总各场所数据；仅观察上市交易所
# 会遗漏相当比例的成交流。

# %% [markdown]
# ## 5. 成交规模分布：散户与机构
#
# 成交规模可以反映市场参与者类型。小额 odd-lot 成交（不足 100 股）通常代表散户，
# 较大成交则表明机构活动。

# %%
# 按单笔成交股数划分规模组。
size_categories = (
    trades.with_columns(
        pl.when(pl.col("quantity") < 100)
        .then(pl.lit("Odd lot (<100)"))
        .when(pl.col("quantity") <= 500)
        .then(pl.lit("Small (100-500)"))
        .when(pl.col("quantity") <= 2000)
        .then(pl.lit("Medium (501-2000)"))
        .otherwise(pl.lit("Large (>2000)"))
        .alias("category")
    )
    .group_by("category")
    .agg(
        pl.len().alias("count"),
        pl.col("quantity").sum().alias("volume"),
    )
    .with_columns(
        (pl.col("count") / pl.sum("count") * 100).alias("count_pct"),
        (pl.col("volume") / pl.sum("volume") * 100).alias("volume_pct"),
    )
)

# 固定图表中的类别顺序。
order = ["Odd lot (<100)", "Small (100-500)", "Medium (501-2000)", "Large (>2000)"]
size_categories = size_categories.with_columns(pl.col("category").cast(pl.Enum(order))).sort(
    "category"
)

print("=== Trade Size Distribution ===")
print(f"{'Category':<20} {'Trades':>10} {'Volume':>10}")
print("-" * 42)
for row in size_categories.iter_rows(named=True):
    print(f"{row['category']:<20} {row['count_pct']:>9.1f}% {row['volume_pct']:>9.1f}%")

# %%
# 对比各规模组的成交笔数占比与成交量占比。
fig = go.Figure()

fig.add_trace(
    go.Bar(
        name="% of Trades",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["count_pct"][0] for c in order],
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Bar(
        name="% of Volume",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["volume_pct"][0] for c in order],
        marker_color=COLORS["warm"],
    )
)

fig.update_layout(
    title=f"Trade Size Distribution - {SYMBOL} (March 16, 2020)",
    xaxis_title="Trade Size Category",
    yaxis_title="Percentage",
    barmode="group",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

fig.show()

# %% [markdown]
# **Odd-lot 时代**：不足 100 股的成交按笔数约占 99.9%，按成交量约占 81%。AAPL 拆股前
# 股价约为 242 美元，即使中等金额也会对应少于 100 股。较高的 odd-lot 成交量占比同时反映
# 零售参与，以及机构算法把订单拆成小额批次以降低市场冲击。
#
# 少数超过 2,000 股的大额成交，虽然在成交笔数中几乎可以忽略，却贡献约 18% 的成交量。
# 这些是能够推动市场的机构大宗成交记录。

# %% [markdown]
# ## 6. 全天价格路径
#
# 最后使用清洗后的成交数据观察当日价格路径。
#
# > **价格口径**：AAPL 于 2020 年 8 月 31 日实施 1 拆 4。本逐笔数据使用拆股前价格
# >（约 240–260 美元）；与拆股调整后的历史价格比较时，应乘以 0.25，约为 60–65 美元。

# %%
# 使用清洗后的成交数据构建 5 分钟 OHLCV bar。
ohlcv = (
    trades.group_by_dynamic("timestamp", every="5m")
    .agg(
        pl.col("price").first().alias("open"),
        pl.col("price").max().alias("high"),
        pl.col("price").min().alias("low"),
        pl.col("price").last().alias("close"),
        pl.col("quantity").sum().alias("volume"),
        pl.len().alias("trade_count"),  # 用于检查 bar 是否包含成交。
    )
    .sort("timestamp")
    .filter(pl.col("trade_count") > 0)  # 删除无成交的空 bar。
)

# 汇总当日 OHLC、成交量、日内振幅与开收盘收益。
day_open = ohlcv["open"][0]
day_high = ohlcv["high"].max()
day_low = ohlcv["low"].min()
day_close = ohlcv["close"][-1]
day_volume = ohlcv["volume"].sum()

print(f"=== {SYMBOL} - March 16, 2020 Summary ===")
print(f"  Open:   ${day_open:.2f}")
print(f"  High:   ${day_high:.2f}")
print(f"  Low:    ${day_low:.2f}")
print(f"  Close:  ${day_close:.2f}")
print(f"  Volume: {day_volume:,.0f} shares")
print(
    f"\n  Intraday range: ${day_high - day_low:.2f} ({(day_high - day_low) / day_open * 100:.1f}%)"
)
print(f"  Daily return:   {(day_close / day_open - 1) * 100:+.1f}%")

# %%
# 绘制蜡烛图与成交量。二者必须在同一单元格内构建，避免 inline backend 提前输出
# 只有蜡烛、尚未包含标签和成交量的中间图形。
fig = make_subplots(
    rows=2,
    cols=1,
    row_heights=[0.7, 0.3],
    shared_xaxes=True,
    vertical_spacing=0.05,
)

fig.add_trace(
    go.Candlestick(
        x=ohlcv["timestamp"].to_list(),
        open=ohlcv["open"].to_list(),
        high=ohlcv["high"].to_list(),
        low=ohlcv["low"].to_list(),
        close=ohlcv["close"].to_list(),
        increasing_line_color=COLORS["accent"],
        decreasing_line_color=COLORS["warm"],
        name="OHLC",
    ),
    row=1,
    col=1,
)

colors = [
    COLORS["accent"] if c >= o else COLORS["warm"]
    for o, c in zip(ohlcv["open"].to_list(), ohlcv["close"].to_list(), strict=False)
]

fig.add_trace(
    go.Bar(
        x=ohlcv["timestamp"].to_list(),
        y=ohlcv["volume"].to_list(),
        marker_color=colors,
        opacity=0.7,
        name="Volume",
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=f"Intraday Price Action - {SYMBOL} (March 16, 2020)",
    xaxis_rangeslider_visible=False,
    height=550,
    showlegend=False,
)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Volume", tickformat=",", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

fig.show()

# %% [markdown]
# **图表解读**：
#
# - **9:30**：拆股前价格约 242 美元，较前一交易日约 278 美元的收盘价低约 13%；
# - **9:34–9:49**：S&P 500 跌幅触及 7%，全市场进入熔断暂停；
# - **9:49–11:00**：恢复交易后，价格继续大幅波动；
# - **11:00–14:00**：价格主要在 248–253 美元区间整理；
# - **14:00–16:00**：尾盘回落，收盘价接近开盘价。
#
# 约 24 美元的日内区间相当于价格的约 10%，极不寻常。AAPL 通常一天只波动 1-2%。
# 这种波动既为算法交易者创造机会，也带来风险：价差会扩大，正确方向判断的潜在利润也会增加。

# %% [markdown]
# ## 核心结论
#
# **1. 报价活动占主导**：报价更新是成交的 10 倍，价格发现发生在这里。只分析成交会遗漏
# 大部分信息。
#
# **2. 价差揭示压力**：2-3 bps 的中位价差，正常约为 1 bps，说明做市商要求获得不确定性
# 补偿。3 月 16 日的执行成本是正常水平的 2-3 倍。
#
# **3. 市场仍然分散**：即使在恐慌期间，也没有单一交易所获得大部分成交流。
# 算法交易者必须跨场所聚合流动性。
#
# **4. Odd lot 占主导**：AAPL 拆股前价格约为 242 美元，odd-lot 约占成交笔数的 99.9%、
# 成交量的 81%，反映算法拆单和 COVID 期间的零售交易热潮。
#
# **5. U 形模式被放大**：压力期间，参与者急于调整头寸，使正常的开收盘活动集中变得极端。
#
# ## 后续练习
#
# - **LOB 重建**：[`12_algoseek_taq_lob_reconstruction`](12_algoseek_taq_lob_reconstruction.ipynb)，
#   为每笔成交匹配 NBBO，并用于 Lee–Ready 分类；
# - **分钟 bar**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，
#   使用预聚合数据开展更长周期的分析。
