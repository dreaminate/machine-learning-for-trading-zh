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
# # TAQ LOB 重建：衡量主动成交
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 从 AlgoSeek TAQ 事件构建前向填充的 NBBO 时间线，使用 Lee-Ready 算法对 2020 年 3 月
# 16 日的每笔 AAPL 成交分类，再利用由此得到的买卖成交序列计算订单不平衡和主动成交指标，
# 描述该暴跌交易日。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 在纳秒时间线上交错排列成交与报价事件，并使用 forward-fill 为每笔成交附上当时有效的 NBBO。
# - 应用 Lee-Ready 的 quote-test + tick-test 级联规则，读取全天的买卖比例。
# - 生成累计订单不平衡和有效价差图，量化“恐慌期间即时成交的成本”。
#
# ## 对应章节
#
# §3.2（`Notebooks 15-16 analyze tick-level patterns during the March 2020 crash`）；
# §3.3 引用更广泛的典型事实模式。
#
# ## 前置条件
#
# - 可通过 `load_nasdaq100_taq` 读取 AlgoSeek TAQ parquet（AAPL，2020-03-16）。
#
# ## Lee-Ready 算法
#
# Lee and Ready（1991）提出一条简单规则：
#
# 1. **Quote test**：成交价高于中间价 -> 主动买入；低于中间价 -> 主动卖出
# 2. **Tick test**：成交价等于中间价时，使用价格变化：uptick -> 买入，downtick -> 卖出
#
# [`15_itch_lee_ready`](15_itch_lee_ready.ipynb) 使用 DataBento 的真实 aggressor 标签验证，
# 在现代市场上的准确率约为 94-95%。

# %%
"""重建逐笔 NBBO 状态，并使用 Lee–Ready-style 规则估计主动成交方向。"""

from datetime import time

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_nasdaq100_taq

COLORS = {
    "blue": "#1E3A5F",
    "accent": "#4A90A4",
    "warm": "#8B4513",
    "buy": "#228B22",
    "sell": "#B22222",
    "neutral": "#5D5D5D",
}


# %% tags=["parameters"]
# 生产规模默认值；CI 通过 Papermill 注入覆盖参数。

# %% [markdown]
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
    title=f"Spread Distribution at Trade Time - {SYMBOL} (March 16, 2020)",
    xaxis_title="Spread (bps)",
    yaxis_title="Count",
    height=400,
)

fig.show()

# %% [markdown]
# **解释**：多数成交发生在 2-5 bps 的价差环境中，但长尾显示压力时刻的价差会扩大到
# 20+ bps。这类成交代价高昂，主动方为即时成交支付了显著溢价。

# %% [markdown]
# ## 4. Lee–Ready 分类
#
# 现在应用 Lee–Ready 对每笔成交进行分类。Quote test 可以处理约 90% 的成交；当成交价
# 恰好位于中间价时，再使用 tick test 补充分类。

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
    title=f"Trade Direction (Lee-Ready) - {SYMBOL} (March 16, 2020)",
    height=400,
    showlegend=False,
)

fig.show()

# %% [markdown]
# **观察结果**：在这个暴跌交易日，按笔数和成交量计算的主动卖出都略占优势。这验证了
# 3 月 16 日发生恐慌抛售的直觉：卖方是压倒性的主动方，并要求立即成交。

# %% [markdown]
# ## 5. 订单不平衡的时间变化
#
# 订单不平衡 =（买入成交量 - 卖出成交量）/ 总成交量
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
# 在这一单独 AAPL 交易日中，分钟级 imbalance 与分钟收益的 Pearson 相关系数约为 0.08。
# 这种关系是同步的；要把它转化为可交易信号，需要预测未来 imbalance，而不是读取已经实现的
# 同步值。

# %%
# 在同一单元格内构建价格、成交量不平衡和价差三联图，避免 Papermill 在图形尚未完整
# 组装时提前显示中间结果，导致第三个 panel 缺失。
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
    title=f"Price, Imbalance, and Spread - {SYMBOL} (March 16, 2020)",
    height=600,
    showlegend=False,
)
fig.update_yaxes(title_text="Price ($)", row=1, col=1)
fig.update_yaxes(title_text="Imbalance", row=2, col=1)
fig.update_yaxes(title_text="Spread (bps)", row=3, col=1)
fig.update_xaxes(title_text="Time (ET)", row=3, col=1)

fig.show()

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
    title=f"Imbalance-Return Relationship (r={corr[0, 0]:.2f})",
    xaxis_title="Order Imbalance",
    yaxis_title="Minute Return",
    yaxis=dict(tickformat=".1%"),
    coloraxis_colorbar_title="Spread (bps)",
    height=450,
)

fig.show()

# %% [markdown]
# **散点图呈现较弱的正向倾斜**：与约 0.08 的相关系数一致，点云较分散而不紧密；
# 买方主导的分钟（imbalance > 0）偏向正收益，卖方主导的分钟偏向负收益。颜色显示，
# 高价差时刻（黄色/红色）往往对应极端 imbalance/return 事件。

# %% [markdown]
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
    title=f"Hourly Imbalance and Spread - {SYMBOL} (March 16, 2020)",
    xaxis_title="Hour (ET)",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)

fig.update_yaxes(title_text="Avg Order Imbalance", secondary_y=False)
fig.update_yaxes(title_text="Avg Spread (bps)", secondary_y=True)

fig.show()

# %% [markdown]
# **卖出压力在下午加深**：开盘时段（Hour 9）已经出现负不平衡（-0.12）和较宽价差
# （约 132 bps），但不平衡在午间至下午最为负面，到 Hour 14 达到 -0.16；最宽价差出现在
# Hour 12（约 137 bps）。价差在上午中段和下午后段最窄（Hour 10 和 14 约 75 bps），
# 因此整体模式是午间不平衡恶化，而不是从开盘到收盘持续缓和。

# %% [markdown]
# ## 核心结论
#
# **1. NBBO 重建很直接**：把 bid/ask 前向填充到每个成交时间戳。这是所有成交分类的基础。
#
# **2. Lee-Ready 分类**：quote test 处理偏离中间价的成交，tick test 补足中间价成交。
# 3 月 16 日，卖方约占已分类成交量的 58%。
#
# **3. 订单不平衡与收益同步变化**：在这个单日 AAPL 样本中，分钟频率同步相关约为 0.08。
#
# **4. 压力会放大这些模式**：开盘由卖出不平衡和宽价差主导，随后两者逐步缓和。
#
# **5. 三项指标相互关联**：价格、imbalance 和 spread 会共同变化，理解其中一项需要同时
# 理解另外两项。
#
# ## 后续步骤
#
# - **分钟 Bar**：[`13_algoseek_minute_bars_eda`](13_algoseek_minute_bars_eda.ipynb)，
#   使用预聚合数据开展更长 horizon 的分析
# - **特征工程（第 8 章）**：从 signed trade 构建供 ML 模型使用的微观结构特征
# - **VPIN（第 8 章）**：Volume-Synchronized Probability of Informed Trading
