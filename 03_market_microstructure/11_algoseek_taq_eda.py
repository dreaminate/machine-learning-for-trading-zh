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
# <a id="algoseek-taq-anatomy-of-a-market-crash"></a>
#
# # AlgoSeek TAQ：市场暴跌日的微观结构
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 Notebook 分析 AAPL 在 2020 年 3 月 16 日的逐笔 TAQ 数据。当日 S&P 500 下跌约 12%，创 1987 年以来最差单日
# 表现；我们将观察市场压力下微观结构指标的变化：报价更新频率、价差宽度、各交易场所的成交量分布、成交规模和价格路径。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 通过 `load_nasdaq100_taq` 加载具有纳秒精度的 AlgoSeek TAQ 事件流，并筛选常规交易时段；
# - 量化平静的危机前基线与 3 月 16 日恐慌交易时段之间，报价更新频率、NBBO 价差和
#   成交记录场所分布如何变化；
# - 在同一 TAQ 事件流中区分成交与 NBBO 更新，并说明 TAQ 为何不提供订单簿深度。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.2“现代市场数据 feed 的结构”中的 AlgoSeek TAQ 部分；§3.3 将本 Notebook 与
# `12_algoseek_taq_lob_reconstruction` 一起用于分析 2020 年 3 月暴跌期间的逐笔模式。
#
# <a id="prerequisites"></a>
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
from utils.style import COLORS, show_plotly_with_alt


def rgba(color: str, alpha: float) -> str:
    """将 ML4T 调色板中的颜色（hex）转换为半透明的 rgba 字符串。"""
    h = COLORS[color].lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %% [markdown]
# <a id="1-loading-the-data"></a>
#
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

# %% [markdown]
# TAQ 数据流同时包含成交记录和 NBBO 买卖报价更新。统计各类事件数量，可以看出信息实际通过哪些事件流动。

# %%
# 事件类型构成。
event_counts = (
    taq.group_by("event_type")
    .len()
    .with_columns((pl.col("len") / pl.sum("len") * 100).alias("pct"))
    .sort("len", descending=True)
)

# %%
    # 突出显示数量最多的事件类型，其余类型保持中性色。
top_event = event_counts["event_type"][0]
bar_colors = [
    COLORS["blue"] if e == top_event else COLORS["neutral"]
    for e in event_counts["event_type"].to_list()
]

fig = go.Figure(
    go.Bar(
        x=event_counts["len"].to_list(),
        y=event_counts["event_type"].to_list(),
        orientation="h",
        marker_color=bar_colors,
        text=[f"{p:.1f}%" for p in event_counts["pct"].to_list()],
        textposition="outside",
        cliponaxis=False,
    )
)
fig.update_layout(
    title=dict(text="AAPL TAQ event composition, regular hours, March 16, 2020"),
    xaxis_title="Number of events (regular hours)",
    xaxis=dict(range=[0, event_counts["len"].max() * 1.12]),
    yaxis=dict(categoryorder="total ascending"),
    height=400,
    margin=dict(l=150, r=40),
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "A horizontal bar chart counting the day's TAQ events by type over regular trading hours, sorted so the most numerous type is the longest bar, each labelled with its percentage. The horizontal axis is a plain count of events.",
)

# %% [markdown]
# **主要观察**：报价更新数量约为成交的 10 倍。这反映了做市商如何根据订单流和信息持续
# 调整报价，报价流才是价格发现真正发生的地方。成交只是冰山一角。

# %% [markdown]
# <a id="2-the-opening-chaos"></a>
#
# ## 2. 开盘冲击
#
# 3 月 16 日开盘大幅跳空下跌，触发了全市场首个熔断机制。当 S&P 500 较前一收盘价下跌 7% 时，该机制会暂停所有美国
# 股票交易场所的交易。下文展示了这一事件前后的逐笔数据。

# %% [markdown]
# 原始逐笔数据需要经过两项筛选，才能用于绘图分析。
#
# 条件码 `80000002` 表示迟报成交。在这份数据中，此类记录全部携带前一交易日的收盘价，而非实际成交价。迟报记录是真实
# 成交，但价格不可用，因此会被丢弃，而不是修正。
#
# 价格区间是第一道筛选之后的第二道过滤网。区间根据该标的当日的实际交易价格设定，因此只适用于这个标的日，换用其他
# 标的或日期时必须重新计算；它用于捕获条件码筛选后仍残留的异常值。

# %%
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
        fillcolor=rgba("blue", 0.3),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Bar(
        x=minute_activity["minute"].to_list(),
        y=minute_activity["volume"].to_list(),
        name="Volume",
        marker_color=COLORS["copper"],
        opacity=0.7,
    ),
    row=2,
    col=1,
)

fig.update_layout(
    title=dict(text=f"{SYMBOL} trades and volume per minute, March 16, 2020"),
    height=500,
    showlegend=False,
)
fig.update_yaxes(title_text="Trades per Minute", row=1, col=1)
fig.update_yaxes(title_text="Volume (shares)", tickformat=",", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a clock-time axis over the session. The upper counts trades in each minute, the lower sums the shares traded in the same minute.",
)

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
# <a id="3-spread-dynamics-the-cost-of-panic"></a>
#
# ## 3. 价差动态：压力时期的即时成交成本
#
# 买卖价差是即时成交所需支付的成本。在平静市场中，AAPL 的价差为 1–2 美分，约为 1–2 个基点。3 月 16 日的情况如何？

# %% [markdown]
# 价差必须根据综合报价测量，而不能只看某一个交易场所。全国最优买卖报价（NBBO）是某一时刻所有美国股票交易场所中的
# 最高买价和最低卖价，也是可成交订单实际面对的报价。单一场所的价差可能很宽，而综合报价仍然较窄。
#
# 零价格报价会被丢弃：某个场所若在一侧没有挂单，会发布零值而不是缺失值；若将其当作真实价格，计算出的价差会达到数百
# 美元。

# %%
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
)

spread_cap = nbbo["spread_bps"].quantile(0.99)

fig.add_trace(
    go.Scatter(
        x=nbbo["timestamp"].to_list(),
        y=nbbo["spread_bps"].clip(upper_bound=spread_cap).to_list(),
        name="Spread",
        line=dict(color=COLORS["copper"], width=1),
        fill="tozeroy",
        fillcolor=rgba("copper", 0.2),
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
    title=dict(
        text=f"{SYMBOL} consolidated spread and midpoint, one-second samples, March 16, 2020"
    ),
    height=500,
    showlegend=False,
)
fig.update_yaxes(title_text=f"Spread (bps, capped at {spread_cap:.0f})", row=1, col=1)
fig.update_yaxes(title_text="Price ($)", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a clock-time axis. The upper plots the consolidated bid-ask spread in basis points, sampled once a second and clipped at a stated cap so a few extreme seconds do not flatten the rest. The lower plots the quote midpoint in dollars over the same seconds.",
)

# %% [markdown]
# **价差告诉我们什么**：
#
# - 开盘时，做市商扩大报价以防范逆向选择，因为他们无法判断下一笔成交来自知情交易还是噪声，价差因此飙升；
# - 午间波动率下降、做市商信心恢复后，价差会收窄；
# - 上方打印的中位价差是 AAPL 普通交易时段的数倍，反映出随着下一笔成交价值的不确定性上升，交易成本也在增加；
# - 对照两个面板：价格下跌最快的时段，价差也最宽；这是同一机制从另一侧的体现。

# %% [markdown]
# <a id="4-exchange-fragmentation-where-did-liquidity-go"></a>
#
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

fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)

fig.update_layout(
    title=dict(text=f"{SYMBOL} executed volume by venue, ten largest, March 16, 2020"),
    xaxis_title="Volume share (%)",
    xaxis=dict(range=[0, top_exchanges["share"].max() * 1.1]),
    yaxis_title="Exchange",
    yaxis=dict(categoryorder="total ascending"),
    height=400,
    margin=dict(l=90, r=40),
    showlegend=False,
)

show_plotly_with_alt(
    fig,
    "A horizontal bar chart of the ten venues with the largest share of executed volume, longest bar at the top, each labelled with its percentage. The horizontal axis is share of volume and the vertical axis names the venues.",
)

# %% [markdown]
# 该图可以按以下顺序解读：
#
# - **上市交易所占比最高，但并未主导市场。** AAPL 在 NASDAQ 上市；NASDAQ 是占比最大的单一场所，但远未过半。
# - **FINRA 不是交易所。** 它在图中代表成交报告设施，记录场外成交，包括暗池和经纪商内部撮合的交易。图中是一条线，
#   实际上却汇总了多个场所。
# - **Cboe 和 NYSE 旗下各有多个场所。** BATS、EDGX、EDGA 和 BATS Y 属于同一运营方；NYSE、NYSE Arca 和
#   NYSE National 属于另一运营方。将它们按运营方合并查看，成交会显得更集中；按图中各行分别查看则不会。
#
# 实际上，任何单一场所的报价都只呈现部分市场信息。只监控上市交易所的执行系统只能看到当日一部分流动性；市场承压时
# 这一点依然成立，并不会消失。

# %% [markdown]
# <a id="5-trade-size-distribution-retail-vs-institutional"></a>
#
# ## 5. 成交规模分布：散户与机构
#
# 成交规模可以反映市场参与者类型。小额零股成交（odd lot，不足 100 股）通常代表散户，较大成交则更多体现机构活动。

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

# %%
# 对比各规模组的成交笔数占比与成交量占比。
fig = go.Figure()

fig.add_trace(
    go.Bar(
        name="% of trades",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["count_pct"][0] for c in order],
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Bar(
        name="% of volume",
        x=order,
        y=[size_categories.filter(pl.col("category") == c)["volume_pct"][0] for c in order],
        marker_color=COLORS["copper"],
    )
)

fig.update_layout(
    title=dict(text=f"{SYMBOL} trade sizes: share of trades and share of volume, March 16, 2020"),
    xaxis_title="Trade-size category (shares)",
    yaxis_title="Share (%)",
    barmode="group",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

show_plotly_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per trade-size category. One bar in each pair is that category's share of the trade count and the other its share of volume, both as percentages, with the size categories in shares along the horizontal axis.",
)

# %% [markdown]
# 每种规模对应的两根柱及其差距，正是这张图想展示的内容，也是只统计成交笔数时会被掩盖的信息。零股指不足 100 股的
# 成交；在拆股前数百美元的股价下，普通金额的订单也可能买不到 100 股，因此零股在经济意义上并不一定是小额交易。它们
# 来自两类行为：按金额下单的散户，以及将大额订单拆成足够小的份额、以免推动价格的机构算法。
#
# 另一端的大宗成交在笔数中占比很小，在成交量中的占比却明显。按成交笔数和按股数统计，会给同一天排出不同名次；若
# 统计量不说明采用哪种口径，就无法解释。

# %% [markdown]
# <a id="6-the-days-journey-price-action"></a>
#
# ## 6. 全天价格路径
#
# 最后使用清洗后的成交数据观察当日价格路径。
#
# > **价格说明**：AAPL 在本交易日之后的 2020 年 8 月 31 日进行了 1 拆 4。逐笔数据保留了当时的报价，因此其价格是大多数
# > 历史数据库返回的拆股调整后价格的 4 倍。比较两者之前，需将逐笔数据中的价格除以 4。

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
# 在同一单元中绘制蜡烛图和成交量，确保两个面板一起渲染。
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
        increasing_line_color=COLORS["positive"],
        decreasing_line_color=COLORS["negative"],
        name="OHLC",
    ),
    row=1,
    col=1,
)

colors = [
    COLORS["positive"] if c >= o else COLORS["negative"]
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
    title=dict(text=f"{SYMBOL} five-minute bars and volume, March 16, 2020 (pre-split prices)"),
    xaxis_rangeslider_visible=False,
    height=550,
    showlegend=False,
)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Volume", tickformat=",", row=2, col=1)
fig.update_xaxes(title_text="Time (ET)", row=2, col=1)

show_plotly_with_alt(
    fig,
    "A candlestick chart of five-minute bars over the session in the upper panel and the shares traded in each bar in the lower panel, sharing a clock-time axis. Prices are as quoted at the time, before the later split.",
)

# %% [markdown]
# 图中按时间顺序可以看到四点：
#
# - **开盘跳空。** 第一根 bar 远低于周五收盘价；跌幅发生在隔夜，而非交易时段内。
# - **开盘后不久 bar 出现空档。** 这是全市场熔断：S&P 500 下跌 7%，所有美国股票交易场所暂停交易 15 分钟。由于当时
#   没有成交，因此没有对应的 bar。
# - **漫长的日间区间。** 上午晚些时候至下午早些时候，bar 在一个区间内波动，成交量也从开盘水平回落。
# - **收盘价相对于开盘价的位置。** 首尾两根 bar 的相对位置决定了买入并持有策略当天的盈亏；它并不等同于价格在到达
#   收盘位置前走过的总距离。
#
# 最后这一区别值得记住。AAPL 当天的日内振幅是普通交易日的数倍；日内交易策略承担的是价格区间波动，而非仅仅是收盘到
# 收盘的变化。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# **1. 逐笔数据流中大部分是报价，而非成交。** 本 Notebook 首先绘制事件构成图，正是因为只分析成交流会丢弃交易场所
# 发布的大部分信息，而价格发现恰恰发生在被丢弃的那部分数据中。
#
# **2. 价差就是价格，市场承压时它会上升。** 当做市商更难判断下一笔成交的价值时，会扩大价差，以补偿其在买卖双方
# 之间提供流动性的风险。作为执行成本来解读，这意味着交易当天变得更贵，而不仅仅是波动更大。
#
# **3. 市场承压时流动性仍然分散。** 市场下跌时，交易场所图并未显示流动性集中到单一场所，因此执行系统仍需同时关注
# 多个场所，并区分哪些是交易所、哪些是成交报告设施。
#
# **4. 按成交笔数和按成交股数统计，会得出不同的排名。** 零股几乎占据全部成交笔数，但成交量占比较低；大宗成交则
# 相反。任何成交规模统计都必须说明采用的是哪种口径。
#
# **5. 单个价格水平不等同于价格序列。** 这里使用的是拆股前价格，是数据库返回的同日调整后价格的 4 倍。若不先调整
# 就将两者连接起来，会产生看似真实事件的四倍跳变。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只分析一个特殊交易日的单只股票。这里的所有内容都描述 AAPL 在 2020 年 3 月 16 日的情况；选择这一天正是因为它
#   并不典型。
# - 根据条件码和价格区间排除了错误的迟报成交。价格区间依据 AAPL 当天的成交数据设定，因此更换标的或交易时段时需要
#   重新计算。
# - 交易场所占比按本数据流中的成交量计算；成交报告设施一栏则将多个场外成交去向合并为一个柱形。
#
# <a id="next-steps"></a>
#
# ## 后续练习
#
# - **LOB 重建**：[`12_algoseek_taq_lob_reconstruction`](12_algoseek_taq_lob_reconstruction.ipynb)，
#   为每笔成交匹配 NBBO，并用于 Lee–Ready 分类；
# - **分钟 bar**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，
#   使用预聚合数据开展更长周期的分析。
