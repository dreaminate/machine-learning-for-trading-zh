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
# <a id="taq-lob-reconstruction-measuring-trade-aggression"></a>
#
# # TAQ LOB 重建：衡量主动成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 从 AlgoSeek TAQ 事件构建前向填充的 NBBO 时间线，使用 Lee-Ready 算法对 2020 年 3 月
# 16 日的每笔 AAPL 成交分类，再利用由此得到的买卖成交序列计算订单不平衡和主动成交指标，
# 描述该暴跌交易日。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 在纳秒时间线上交错排列成交与报价事件，并使用 forward-fill 为每笔成交附上当时有效的 NBBO。
# - 应用 Lee-Ready 的 quote-test + tick-test 级联规则，读取全天的买卖比例。
# - 生成累计订单不平衡和有效价差图，量化“恐慌期间即时成交的成本”。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.2（`Notebook 15–16 分析了 2020 年 3 月暴跌期间的逐笔模式`）；
# §3.3 引用更广泛的典型事实模式。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 可通过 `load_nasdaq100_taq` 读取 AlgoSeek TAQ parquet（AAPL，2020-03-16）。
#
# <a id="the-lee-ready-algorithm"></a>
#
# ## Lee-Ready 算法
#
# Lee and Ready（1991）提出一条简单规则：
#
# 1. **Quote test**：成交价高于中间价 -> 主动买入；低于中间价 -> 主动卖出
# 2. **Tick test**：成交价等于中间价时，使用价格变化：uptick -> 买入，downtick -> 卖出
#
# `15_itch_lee_ready` 会比较该规则与 DataBento 自有主动方标签的一致程度；这些标签是交易场所对哪一方主动跨价的记录。
# 本 Notebook 应用该规则，另一个 Notebook 则评估其表现。

# %%
"""重建逐笔 NBBO 状态，并使用 Lee–Ready-style 规则估计主动成交方向。"""

from datetime import time

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_taq
from utils.style import COLORS, show_plotly_with_alt

# 在仓库调色板上增加四种颜色：两种用于同一坐标轴上的第二条和第三条序列；绿色和红色分别表示主动买入与主动卖出，
# 与本章其他 Notebook 的配色惯例一致。
COLORS = {
    **COLORS,
    "accent": "#4A90A4",
    "warm": "#8B4513",
    "buy": "#228B22",
    "sell": "#B22222",
}


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %% [markdown]
# <a id="1-load-and-filter-data"></a>
#
# ## 1. 加载并筛选数据
#
# 为避免盘前数据造成的伪影，这里筛选美国东部时间 9:30–16:00 的常规交易时段。盘前
# 流动性较低，会产生人为偏宽的价差，进而扭曲分析结果。

# %%
SYMBOL = "AAPL"
DATE = "20200316"
DATE_ISO = f"{DATE[:4]}-{DATE[4:6]}-{DATE[6:]}"

MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

taq_raw = load_nasdaq100_taq(symbols=[SYMBOL], start_date=DATE_ISO, end_date=DATE_ISO)

taq = taq_raw.filter(
    (pl.col("timestamp").dt.time() >= MARKET_OPEN) & (pl.col("timestamp").dt.time() <= MARKET_CLOSE)
)

print(f"=== {SYMBOL} on March 16, 2020 ===")
print(f"Raw events: {len(taq_raw):,}")
print(f"Regular hours: {len(taq):,}")

# %% [markdown]
# <a id="2-build-the-nbbo-timeline"></a>
#
# ## 2. 重建 NBBO 时间线
#
# 每笔成交都需要匹配当时有效的 NBBO。难点在于报价与成交在时间上交错出现。这里使用
# forward-fill，把最后已知的买价与卖价传递到每个成交时间戳。

# %%
# 提取报价与成交事件
bids = (
    taq.filter(pl.col("event_type") == "QUOTE BID")
    .select(["timestamp", pl.col("price").alias("bid"), pl.col("quantity").alias("bid_size")])
    .sort("timestamp")
)

asks = (
    taq.filter(pl.col("event_type") == "QUOTE ASK")
    .select(["timestamp", pl.col("price").alias("ask"), pl.col("quantity").alias("ask_size")])
    .sort("timestamp")
)

trades = (
    taq.filter(pl.col("event_type") == "TRADE")
    .select(
        ["timestamp", pl.col("price").alias("trade_price"), pl.col("quantity").alias("trade_size")]
    )
    .sort("timestamp")
)

print(f"Bid quotes:  {len(bids):,}")
print(f"Ask quotes:  {len(asks):,}")
print(f"Trades:      {len(trades):,}")

# %%
# 按时间顺序合并全部事件
bids_marked = bids.with_columns(pl.lit("bid").alias("event"))
asks_marked = asks.with_columns(pl.lit("ask").alias("event"))
trades_marked = trades.with_columns(pl.lit("trade").alias("event"))

all_events = pl.concat(
    [
        bids_marked.select(["timestamp", "event", "bid", "bid_size"]),
        asks_marked.select(["timestamp", "event", "ask", "ask_size"]),
        trades_marked.select(["timestamp", "event", "trade_price", "trade_size"]),
    ],
    how="diagonal",
).sort("timestamp")

# 前向填充买卖报价，得到各时点的 NBBO
nbbo_at_trades = (
    all_events.with_columns(
        pl.col("bid").forward_fill(),
        pl.col("bid_size").forward_fill(),
        pl.col("ask").forward_fill(),
        pl.col("ask_size").forward_fill(),
    )
    .filter(pl.col("event") == "trade")
    .drop_nulls(subset=["bid", "ask"])
    .with_columns(
        (pl.col("ask") - pl.col("bid")).alias("spread"),
        ((pl.col("ask") - pl.col("bid")) / ((pl.col("ask") + pl.col("bid")) / 2) * 10000).alias(
            "spread_bps"
        ),
        ((pl.col("bid") + pl.col("ask")) / 2).alias("midpoint"),
    )
    .filter(pl.col("spread") > 0)  # 剔除交叉盘和锁盘
)

print(f"\nTrades with valid NBBO: {len(nbbo_at_trades):,}")

# %% [markdown]
# <a id="3-spread-at-trade-time"></a>
#
# ## 3. 成交时点的报价价差
#
# 在对成交分类前，先了解成交发生时的价差环境。价差是从被动交易转为主动交易时需要支付
# 的“通行费”。

# %%
# 统计成交时点的价差分布。
spread_stats = nbbo_at_trades.select(
    pl.col("spread_bps").mean().alias("mean"),
    pl.col("spread_bps").median().alias("median"),
    pl.col("spread_bps").quantile(0.95).alias("p95"),
    pl.col("spread_bps").max().alias("max"),
)

print("=== Spread at Trade Time ===")
print(f"  Mean:   {spread_stats['mean'][0]:.1f} bps")
print(f"  Median: {spread_stats['median'][0]:.1f} bps")
print(f"  95th:   {spread_stats['p95'][0]:.1f} bps")
print(f"  Max:    {spread_stats['max'][0]:.1f} bps")
print("\n  (Normal day: ~1-2 bps median)")

# %%
# 绘制价差低于 50 bps 的主体分布，统计量仍基于上一步保留的全部样本。
fig = px.histogram(
    nbbo_at_trades.filter(pl.col("spread_bps") < 50).to_pandas(),  # 仅限制图形显示范围。
    x="spread_bps",
    nbins=100,
    color_discrete_sequence=[COLORS["blue"]],
)

fig.add_vline(
    x=spread_stats["median"][0],
    line_dash="dash",
    line_color=COLORS["warm"],
    annotation_text=f"Median: {spread_stats['median'][0]:.1f} bps",
)

fig.update_layout(
    title=f"{SYMBOL}: spread prevailing at each trade, March 16, 2020",
    xaxis_title="Spread (bps)",
    yaxis_title="Count",
    height=400,
)

show_plotly_with_alt(
    fig,
    "A histogram of the bid-ask spread in basis points at the moment each trade printed, with the horizontal axis capped so the bulk of the distribution is legible and a vertical annotation marking the median.",
)

# %% [markdown]
# 将上方统计中的均值与中位数对照来看。当天多数成交仍发生在价差较窄的报价上，但分布长尾很重，均值比中位数高出一个
# 数量级左右；熔断暂停交易前后，报价错位严重，价差达到数千个基点，约占价格本身的一大部分。
#
# 这正是平均价差无法准确概括交易成本的原因。下方直方图限制了横轴范围，使主体分布清晰可读，但长尾会延伸到右侧边界
# 之外；应通过打印出的百分位数读取长尾，而不是从图表估计。

# %% [markdown]
# <a id="4-lee-ready-classification"></a>
#
# ## 4. Lee–Ready 分类
#
# 报价检验可以判定大多数成交，因为它们发生在中间价之外；tick 检验用于其余成交，即价格恰好落在中间价、报价无法说明
# 哪一方主动跨价的情况。下方计数展示了当天两种方法各自处理了多少成交。

# %%
# 应用 Lee–Ready 规则
trades_classified = (
    nbbo_at_trades.with_columns(
        # 报价检验：与中间价比较
        pl.when(pl.col("trade_price") > pl.col("midpoint"))
        .then(pl.lit(1))
        .when(pl.col("trade_price") < pl.col("midpoint"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
        .alias("quote_rule"),
        # Tick 检验：使用价格变动方向
        pl.col("trade_price").diff().sign().fill_null(0).alias("tick_rule"),
    )
    .with_columns(
        # 最终分类
        pl.when(pl.col("quote_rule") != 0)
        .then(pl.col("quote_rule"))
        .otherwise(pl.col("tick_rule"))
        .alias("trade_sign")
    )
    .with_columns(
        pl.when(pl.col("trade_sign") == 1)
        .then(pl.lit("BUY"))
        .when(pl.col("trade_sign") == -1)
        .then(pl.lit("SELL"))
        .otherwise(pl.lit("UNKNOWN"))
        .alias("direction")
    )
)

# %%
# 按成交笔数和成交量汇总分类结果。
classification = (
    trades_classified.group_by("direction")
    .agg(
        pl.len().alias("count"),
        pl.col("trade_size").sum().alias("volume"),
    )
    .with_columns(
        (pl.col("count") / pl.sum("count") * 100).alias("count_pct"),
        (pl.col("volume") / pl.sum("volume") * 100).alias("volume_pct"),
    )
    .sort("volume", descending=True)
)

print("=== Lee-Ready Classification ===")
for row in classification.iter_rows(named=True):
    print(
        f"  {row['direction']:7} {row['count']:>10,} trades ({row['count_pct']:5.1f}%)  "
        f"{row['volume']:>15,} shares ({row['volume_pct']:5.1f}%)"
    )

# %%
# 绘制成交笔数与成交量的方向分布。
colors_map = {"BUY": COLORS["buy"], "SELL": COLORS["sell"], "UNKNOWN": COLORS["neutral"]}

fig = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "pie"}, {"type": "pie"}]],
    subplot_titles=("By Trade Count", "By Volume"),
)

fig.add_trace(
    go.Pie(
        labels=classification["direction"].to_list(),
        values=classification["count"].to_list(),
        marker=dict(colors=[colors_map[d] for d in classification["direction"].to_list()]),
        textinfo="label+percent",
        hole=0.4,
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Pie(
        labels=classification["direction"].to_list(),
        values=classification["volume"].to_list(),
        marker=dict(colors=[colors_map[d] for d in classification["direction"].to_list()]),
        textinfo="label+percent",
        hole=0.4,
    ),
    row=1,
    col=2,
)

fig.update_layout(
    title=f"{SYMBOL}: trades classified by the Lee-Ready rule, March 16, 2020",
    height=400,
    showlegend=False,
)

show_plotly_with_alt(
    fig,
    "Two doughnut charts side by side, both split into buyer-initiated in green, seller-initiated in red and unclassified. The first divides the day's trade count between the three and the second divides its volume.",
)

# %% [markdown]
# **观察结果**：在这个暴跌交易日，按笔数和成交量计算的主动卖出都略占优势。这与 3 月 16 日出现恐慌抛售的判断一致：
# 主动方主要是要求立即成交的卖方。

# %% [markdown]
# <a id="5-order-imbalance-over-time"></a>
#
# ## 5. 订单不平衡的时间变化
#
# Order Imbalance = (Buy Volume - Sell Volume) / Total Volume
#
# 该信号描述主动交易的净方向。较强的正不平衡表示买入压力，负不平衡表示卖出压力。

# %%
# 计算分钟级成交量不平衡、分钟收益与成交时点平均价差。
minute_stats = (
    trades_classified.with_columns(
        (pl.col("trade_size") * pl.col("trade_sign")).alias("signed_volume"),
    )
    .group_by_dynamic("timestamp", every="1m")
    .agg(
        pl.col("trade_price").first().alias("open"),
        pl.col("trade_price").last().alias("close"),
        pl.col("trade_size").sum().alias("volume"),
        pl.col("signed_volume").sum().alias("signed_volume"),
        pl.col("spread_bps").mean().alias("avg_spread"),
        pl.len().alias("trades"),
    )
    .with_columns(
        (pl.col("close") / pl.col("open") - 1).alias("return"),
        (pl.col("signed_volume") / pl.col("volume")).alias("imbalance"),
    )
    .drop_nulls()
)

print(f"Minute bars: {len(minute_stats)}")

# %%
# 计算同一分钟内成交量不平衡与开收盘收益的 Pearson 相关系数。
corr = minute_stats.select(pl.corr("imbalance", "return"))
print(f"\nImbalance ↔ Return correlation: {corr[0, 0]:.3f}")

# %% [markdown]
# 这里的相关性是同期相关：将某一分钟的不平衡与同一分钟的收益率配对。正值表示买入压力与价格上涨同时出现；这几乎是
# 定义本身，因为推动价格上涨的成交会被归为主动买入。
#
# 这不是可交易信号，因为若要据此行动，就必须在这一分钟结束前知道该分钟的不平衡值。真正可交易的问题是：已经观测到的
# 不平衡能否说明*下一*时间段的收益率？这需要对同两条序列采用不同配对方式：将不平衡滞后于收益率，而不是在同一个
# bar 内配对。`09_databento_mbo_analysis` 会执行这种分析。

# %% [markdown]
# 三条序列绘制在同一张图中并共用时间轴，因为需要比较它们的相对变化：单边订单流最强的分钟是否也是价格变动最大的
# 分钟，以及两者是否与最宽价差出现在同一时段。

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    row_heights=[0.4, 0.3, 0.3],
    shared_xaxes=True,
    vertical_spacing=0.06,
    subplot_titles=("Price", "Order Imbalance", "Spread"),
)

fig.add_trace(
    go.Scatter(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["close"].to_list(),
        name="Price",
        line=dict(color=COLORS["blue"], width=1),
    ),
    row=1,
    col=1,
)

imbalance_colors = [
    COLORS["buy"] if x > 0 else COLORS["sell"] for x in minute_stats["imbalance"].to_list()
]
fig.add_trace(
    go.Bar(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["imbalance"].to_list(),
        name="Imbalance",
        marker_color=imbalance_colors,
    ),
    row=2,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=minute_stats["timestamp"].to_list(),
        y=minute_stats["avg_spread"].to_list(),
        name="Spread",
        line=dict(color=COLORS["warm"], width=1),
        fill="tozeroy",
        fillcolor="rgba(139, 69, 19, 0.2)",
    ),
    row=3,
    col=1,
)

fig.update_layout(
    title=f"{SYMBOL}: price, order imbalance and spread through the session",
    height=600,
    showlegend=False,
)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Imbalance", row=2, col=1)
fig.update_yaxes(title_text="Spread (bps)", row=3, col=1)
fig.update_xaxes(title_text="Time (ET)", row=3, col=1)

show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a clock-time axis over one session: the traded price in dollars, the order imbalance per minute about a zero line, and the prevailing spread in basis points.",
)

# %% [markdown]
# **图表解读**：
#
# - **上图（价格）**：市场崩跌过程，包括开盘跳空低开、熔断暂停、持续抛售，随后企稳；
# - **中图（Imbalance）**：早盘以红色柱为主，表示卖压，随后买卖压力更为混合；
# - **下图（Spread）**：价格错位时价差急升，市场平静时价差收窄。
#
# 三条序列相互关联：imbalance 明显为负、卖压较强时，价格下跌；做市商后撤，价差扩大。

# %%
# 绘制成交量不平衡与同步分钟收益的散点图。
fig = px.scatter(
    minute_stats.to_pandas(),
    x="imbalance",
    y="return",
    color="avg_spread",
    color_continuous_scale="RdYlBu_r",
    opacity=0.6,
)

# 回归线
x = minute_stats["imbalance"].to_numpy()
y = minute_stats["return"].to_numpy()
mask = ~(np.isnan(x) | np.isnan(y))
if mask.sum() > 2:
    z = np.polyfit(x[mask], y[mask], 1)
    p = np.poly1d(z)
    x_line = np.linspace(x[mask].min(), x[mask].max(), 100)
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=p(x_line),
            mode="lines",
            name="Trend",
            line=dict(color=COLORS["warm"], width=2, dash="dash"),
        )
    )

fig.update_layout(
    title="Minute return against order imbalance, coloured by the prevailing spread",
    xaxis_title="Order Imbalance",
    yaxis_title="Minute Return",
    yaxis=dict(tickformat=".1%"),
    coloraxis_colorbar_title="Spread (bps)",
    height=450,
)

show_plotly_with_alt(
    fig,
    "A scatter of each minute's return against its order imbalance, one point per minute, with the points coloured by the spread prevailing in that minute so the widest-spread minutes can be located within the cloud.",
)

# %% [markdown]
# 该散点图可读出两点。倾斜方向表示上文计算的同期关系；点云围绕趋势线越分散，说明订单不平衡能够解释的分钟收益比例
# 越低——若点云很宽，倾斜只代表弱相关，而非被噪声掩盖的强关系。
#
# 颜色表示第三个变量：分钟价差宽度在点云中的位置。若最宽价差的点集中在两个坐标轴的极端，就说明价格变动最大、订单流
# 最单边的分钟恰好也是交易成本最高的时段；这正是将该关系视为交易机会时必须考虑的实际障碍。

# %% [markdown]
# <a id="6-intraday-imbalance-pattern"></a>
#
# ## 6. 日内不平衡模式
#
# 不平衡是否在日内呈现系统变化？下面按小时聚合。

# %%
hourly_imbalance = (
    minute_stats.with_columns(pl.col("timestamp").dt.hour().alias("hour"))
    .group_by("hour")
    .agg(
        pl.col("imbalance").mean().alias("avg_imbalance"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("avg_spread").mean().alias("avg_spread"),
    )
    .sort("hour")
)

print("=== Hourly Pattern ===")
print(hourly_imbalance)

# %%
fig = make_subplots(specs=[[{"secondary_y": True}]])

fig.add_trace(
    go.Bar(
        x=hourly_imbalance["hour"].to_list(),
        y=hourly_imbalance["avg_imbalance"].to_list(),
        name="Avg Imbalance",
        marker_color=[
            COLORS["buy"] if x > 0 else COLORS["sell"]
            for x in hourly_imbalance["avg_imbalance"].to_list()
        ],
    ),
    secondary_y=False,
)

fig.add_trace(
    go.Scatter(
        x=hourly_imbalance["hour"].to_list(),
        y=hourly_imbalance["avg_spread"].to_list(),
        name="Avg Spread",
        mode="lines+markers",
        line=dict(color=COLORS["warm"], width=2),
        marker=dict(size=8),
    ),
    secondary_y=True,
)

fig.update_layout(
    title=f"{SYMBOL}: average imbalance and spread by hour of the session",
    xaxis_title="Hour (ET)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

fig.update_yaxes(title_text="Avg Order Imbalance", secondary_y=False)
fig.update_yaxes(title_text="Avg Spread (bps)", secondary_y=True)

show_plotly_with_alt(
    fig,
    "A chart with one point per hour of the session, plotting the average order imbalance on the left vertical axis and the average spread in basis points on the right, so the hour at which each reaches its extreme can be compared.",
)

# %% [markdown]
# 图中的两条序列并未在同一小时达到峰值，这正是将它们放在一起绘制的原因。若市场压力在开盘时到来并于日内逐渐缓解，
# 两条序列都应在第一小时最差，之后逐步改善。应查看两条序列各自的极值出现时间，并判断价差最宽的时段是否也是订单流
# 最单边的时段。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# **1. 每笔成交都要匹配成交时有效的报价。** 将综合买卖报价向前填充到每笔成交的时间戳，才能进行下方所有分类；连接必须
# 采用 as-of 方式：每笔成交匹配其时间戳之前或同时发生的最近一条报价，这也是成交发起方当时唯一可能看到的报价。
#
# **2. Lee-Ready 由两条规则构成，第二条尤其值得关注。** 报价检验可以判定成交价偏离中间价的成交；其余成交由 tick
# 检验根据最近一次价格变动方向分类，这一依据较弱。在采信分类汇总前，应了解当天有多少成交需要依靠这条规则判定。
#
# **3. 同期相关性不是交易信号。** 将某分钟的不平衡与该分钟收益率配对，测量的是共同变化；若据此交易，就必须在分钟
# 结束前知道该分钟的不平衡。将不平衡滞后于收益率，才能回答可交易的问题；这是一种不同的测量，也可能得到不同答案。
#
# **4. 将压力指标放在一起绘制，并检查它们是否同时达到极值。** 价差和订单不平衡都可作为压力指标；若两者的极值出现在
# 不同小时，说明它们测量的并非同一现象，不能用单一的“压力”叙事将差异掩盖。
#
# **5. 市场错位日的平均价差说明不了太多。** 由于分布长尾很重，均值远高于中位数；两者都不能代表一笔典型交易实际
# 支付的价差。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只分析一个异常交易时段中的一个标的；选择该样本正是因为它并不典型。
# - Lee-Ready 是推断结果，而非直接观测值。`15_itch_lee_ready` 会将其与交易场所自身的主动方标签比较；本 Notebook
#   没有使用真实标签验证分类结果。
# - 所报告的关系都是同期关系。本 Notebook 不做预测，其相关系数不应被解读为预测能力。
#
# <a id="next-steps"></a>
#
# ## 后续步骤
#
# - **分钟 bar**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，使用预聚合数据开展更长周期的分析。
# - **特征工程（第 8 章）**：从带方向的成交数据构造供 ML 模型使用的微观结构特征。
# - **VPIN（第 8 章）**：成交量同步的知情交易概率（Volume-Synchronized Probability of Informed Trading）。
