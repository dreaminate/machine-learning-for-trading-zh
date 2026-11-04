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
# <a id="polymarket-prediction-markets-crypto-settled-event-contracts"></a>
#
# # Polymarket 预测市场：以加密货币结算的事件合约
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.4 节（理解另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 上一个 Notebook 研究了受监管的预测市场，本 Notebook 则研究另一种类型。Polymarket 运行在 Polygon 区块链上，以美元稳定币而
# 非美元结算，不设持仓限额，并允许用户提出市场。据称其交易量远高于受监管平台，但第 5 部分会说明本数据源无法验证这一点；
# 美国人士也无法使用该平台。
#
# 值得将两个平台放在一起研究，因为它们之间的差异正是从交易场所而非数据供应商获取另类数据时必须关注的：允许谁在平台交易，
# 决定谁来定价；平台上列出哪些市场，则决定了数据能回答什么问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 说明受监管与未受监管预测市场在结构上的差异，并指出哪些差异会影响数据而非交易。
# - 在计算前确认快照实际包含多少市场、K 线和日期。
# - 识别任一平台上的阈值阶梯，并检查它必须满足的单调性。
# - 解释为什么不能比较两个平台的成交量字段，以及可以改为比较什么。
# - 在两个平台上构建相同的概率特征，并结合样本规模解读结果。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# ```bash
# python data/prediction_markets/download.py
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：`data/prediction_markets/download.py`
# - **相关内容**：[`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)（由 CFTC 监管的平台）

# %%
"""Polymarket 预测市场：比较基于加密货币结算的事件合约与 Kalshi，并构建机器学习特征。"""

import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi, load_polymarket
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CONFIDENT_PROBABILITY = 0.2  # 合约概率距离 0 或 1 不超过此值时视为已确定
LIVE = False  # 设为 True 时查询 Polymarket 当前市场列表；关闭以保证结果可复现

# %%
OUTPUT_DIR = get_output_dir(4, "polymarket")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-the-two-venues"></a>
#
# ## 1. 两个平台
#
# 两个平台都列出价格代表概率的二元合约。除此之外，它们各方面都有差异，这些差异可分为两类。
#
# | | Polymarket | Kalshi |
# |---|---|---|
# | 监管机构 | 无 | 美国商品期货交易委员会 |
# | 结算资产 | USDC，美元稳定币 | 美元 |
# | 持仓限额 | 无 | 每份合约 25,000 美元 |
# | 美国人士能否参与 | 否 | 是 |
# | 市场列表 | 用户提议，范围广 | 交易所定义，范围较窄 |
#
# 前四行涉及**谁能交易、交易多少**，它们决定了价格汇总了谁的观点。美国人士无法参与的平台，其美国利率决策价格会汇总
# 最接近该决策的人以外的所有人意见。这是样本选择效应，不是数据缺陷；在将任一价格视为市场观点前，都应记住这一点。
#
# 最后一行涉及**平台列出哪些市场**，这决定了数据究竟能回答什么问题。正如第 3 部分所示，这一差异也最容易被夸大。

# %% [markdown]
# <a id="2-what-the-snapshot-contains"></a>
#
# ## 2. 快照包含什么
#
# 下载器提供的是一份小型、可复现的样本，而非实时查询，因此首先要弄清楚样本有多小。本 Notebook 后续所有结论都受这三个
# 数字限制。

# %%
poly = load_polymarket().sort("symbol", "timestamp")
print(f"Rows: {len(poly)}")
print(f"Markets: {poly['symbol'].n_unique()}")
print(
    f"Dates: {poly['timestamp'].n_unique()}, {poly['timestamp'].min()} to {poly['timestamp'].max()}"
)
print(f"Categories: {', '.join(sorted(poly['category'].unique()))}")

# %%
latest = (
    poly.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("category").last(),
        pl.col("close").last().alias("probability"),
        pl.col("volume").sum().alias("price_points"),
        pl.len().alias("bars"),
    )
    .sort("probability", descending=True)
)
latest

# %%
print(f"Markets appearing on both dates: {(latest['bars'] == 2).sum()}")
print(f"Markets appearing on one date only: {(latest['bars'] == 1).sum()}")

# %% [markdown]
# 如果快照中大多数市场只出现一次、没有市场出现超过两次，那么它只是一次冒烟测试，而非历史序列。它足以查看价格横截面并比较
# 两个平台的结构，却不足以计算概率分布、波动率或任何其他需要时间序列的指标。下方各节都会遵守这一限制，并指出它会在哪些
# 地方影响分析。

# %%
fig = px.scatter(
    latest.with_columns(
        label=pl.col("symbol").str.replace(":YES", "").str.slice(0, 44)
    ).to_pandas(),
    x="probability",
    y="label",
    color="category",
    title="Almost every listed market is priced at one end of the range",
    labels={"probability": "Implied probability", "label": "", "category": "Category"},
)
fig.update_layout(height=460, xaxis_tickformat=".0%", xaxis_range=[-0.05, 1.05], margin=dict(l=300))
show_plotly_with_alt(
    fig,
    "Dot plot of every market in the snapshot against its implied probability, coloured by "
    "category. The points cluster hard against both ends of the axis with almost nothing in the "
    "middle.",
)

# %% [markdown]
# 这个概率轴中间的空档是预测市场的常态，在基于这类数据构建任何内容前都值得先理解。只有问题确实悬而未决时，合约才会接近
# 均等赔率；大多数挂牌问题要么已由事件决定，要么从未接近均等赔率。因此，基于“市场概率”构建的特征，只能在挂牌市场中一个
# 小而不断变化的子集上提供信息；其余时候，它报告的只是已经确定的结果。

# %% [markdown]
# <a id="3-both-venues-price-ladders"></a>
#
# ## 3. 两个平台都提供阈值阶梯
#
# 对两个平台差异的一种直观说法是：Kalshi 挂牌利率阈值阶梯，而 Polymarket 挂牌单个事件赌注。但这份快照并不支持这种说法：
# 其中多个市场都在询问同一天比特币价格是否高于一系列不同水平，这与 Kalshi 的利率阶梯采用相同结构，只是标的不同。

# %% [markdown]
# 一组合约要构成阶梯而非杂项集合，必须满足两个条件：它们须按**相同条款**结算——5 月 2 日的比特币价格水平与 5 月 31 日的
# 同一价格水平是不同问题；并且必须在**同一日期**定价，因为跨日期比较衡量的是市场变化，而非分布形状。代码中包含结算条款，
# 因此可以据此强制满足这两个条件，而不必靠假设。

# %%
LADDER_TICKER = r"(?i)^BITCOIN-ABOVE-(?<threshold_k>\d+)K-ON-(?<resolves>[A-Z]+-\d+)"

candidates = (
    poly.with_columns(parsed=pl.col("symbol").str.extract_groups(LADDER_TICKER))
    .unnest("parsed")
    .drop_nulls("threshold_k")
    .with_columns(pl.col("threshold_k").cast(pl.Int64))
)
if candidates.is_empty():
    ladder = candidates.select("symbol", "threshold_k", "resolves", "timestamp", "close")
    breaks = ladder
    print("No threshold ladder in this snapshot.")
else:
    # 选择合约数量最多的结算条款和日期进行绘图。
    # 合约数量相同时，先按日期由近到远、再按结算条款排序打破平局，
    # 确保相同输入每次运行都会选中同一组。
    best = (
        candidates.group_by("resolves", "timestamp")
        .len()
        .sort(["len", "timestamp", "resolves"], descending=[True, True, False])
        .row(0, named=True)
    )
    ladder = (
        candidates.filter(
            (pl.col("resolves") == best["resolves"]) & (pl.col("timestamp") == best["timestamp"])
        )
        .sort("threshold_k")
        .select("symbol", "threshold_k", "resolves", "timestamp", "close")
    )
    breaks = ladder.filter(pl.col("close").diff() > 0)
    print(f"Contracts resolving on {best['resolves']}, priced {best['timestamp']}: {len(ladder)}")
    print(f"Places where a higher threshold's bid exceeds a lower threshold's: {len(breaks)}")
ladder

# %%
fig = px.line(
    ladder.to_pandas(),
    x="threshold_k",
    y="close",
    markers=True,
    title="An unregulated venue prices the same ladder shape as a regulated one",
    labels={
        "threshold_k": "Bitcoin price threshold (thousands of USD)",
        "close": "Probability the price is above the threshold",
    },
    color_discrete_sequence=[COLORS["amber"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%", yaxis_range=[-0.02, 1.05])
show_plotly_with_alt(
    fig,
    "Line chart with markers of the probability Bitcoin exceeds each listed price threshold on a "
    "single date, falling from near certainty at the lowest threshold to almost nothing at the "
    "highest, with the steep fall between the second and third.",
)

# %% [markdown]
# 这条曲线与上一个 Notebook 中的美联储利率阶梯形状相同，也遵循同一约束：较高阈值的定价不能高于较低阈值。两个平台的不同
# 不在机制，而在标的。Kalshi 的阶梯针对监管机构批准的结果，实际主要是经济数据发布和政策决定；Polymarket 则允许用户提出
# 各种市场，这份快照中包括加密货币价格、火箭发射和央行人事任命。

# %% [markdown]
# <a id="4-the-same-event-on-both-venues"></a>
#
# ## 4. 两个平台上的同一事件
#
# 两个平台都挂牌美联储决策合约，这是唯一可以直接比较的领域。但比较仍非完全同类，这背后的原因值得注意。

# %%
kalshi = load_kalshi()
kalshi_latest = (
    kalshi.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").last().alias("probability"),
        pl.col("volume").sum().alias("volume_contracts"),
    )
    .with_columns(threshold=pl.col("symbol").str.split("-T").list.last().cast(pl.Float64))
    .sort("threshold")
)
poly_fed = latest.filter(
    pl.col("symbol").str.contains(r"(?i)fed|powell|interest-rate|shelton")
).sort("probability", descending=True)

print(f"Kalshi rate contracts: {len(kalshi_latest)}")
print(f"Polymarket policy contracts: {len(poly_fed)}")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Kalshi: one meeting's rate thresholds", "Polymarket: separate policy events"),
    horizontal_spacing=0.35,
)
fig.add_trace(
    go.Bar(
        x=kalshi_latest["probability"],
        y=[f"above {t}%" for t in kalshi_latest["threshold"]],
        orientation="h",
        marker_color=COLORS["blue"],
        text=[f"{p:.0%}" for p in kalshi_latest["probability"]],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=poly_fed["probability"],
        y=[s.replace(":YES", "").replace("-", " ").title()[:38] for s in poly_fed["symbol"]],
        orientation="h",
        marker_color=COLORS["amber"],
        text=[f"{p:.1%}" for p in poly_fed["probability"]],
        textposition="outside",
        cliponaxis=False,
    ),
    row=1,
    col=2,
)
fig.update_xaxes(range=[0, 1.15], tickformat=".0%", title_text="Implied probability", row=1, col=1)
# 若下载器配置了其他类别，政策类子集可能为空，此时没有最大值可用于缩放；
# 正确做法是使用默认范围，而不是崩溃。
poly_ceiling = 1.0 if poly_fed.is_empty() else float(poly_fed["probability"].max()) * 1.5
fig.update_xaxes(
    range=[0, poly_ceiling],
    tickformat=".1%",
    title_text="Implied probability, own scale",
    row=1,
    col=2,
)
fig.update_layout(height=440, showlegend=False, margin=dict(l=170, r=90))
show_plotly_with_alt(
    fig,
    "Two horizontal bar panels on separate probability scales. The left panel's bars span nearly "
    "the whole range; the right panel's all sit within a few percent of zero, which is why the "
    "scales are not shared.",
)

# %% [markdown]
# 两个面板有意使用不同刻度。Kalshi 的阶梯覆盖完整概率范围，这是阶梯合约的常态：有些阈值几乎确定，有些几乎不可能。此快照中
# Polymarket 的政策合约都是尾部事件；若共用一个坐标轴，它们会被压缩到几乎不可见，还会让人误以为两边可以同类比较，但实际
# 并非如此。这些是关于同一机构的不同问题，并非同一合约的两个价格。
#
# 若两个平台确实挂牌同一问题，价格差才是值得关注的指标；它衡量的是谁有资格交易，而不是谁的判断正确。比较双方价格的前提是
# 两个平台都挂牌条款完全相同的合约，而这份快照中没有这样的合约。

# %% [markdown]
# <a id="5-one-of-these-columns-is-not-a-volume"></a>
#
# ## 5. 其中一列并非成交量
#
# 两个数据源都有名为 `volume` 的列；要确认其含义，应阅读数据源说明，而不是只看列名。Kalshi 的该列记录合约成交量，确实是
# 成交量。Polymarket 加载器根据不含成交规模的价格历史生成 K 线，并将该列填为**每日价格观测次数**——数据提供方自己的注释也
# 称其为代理指标。它反映的是采样频率：价格被频繁报价时数值会上升，而非成交规模增加时上升。

# %%
pl.DataFrame(
    {
        "venue": ["Polymarket", "Kalshi"],
        "column_total": [float(poly["volume"].sum()), float(kalshi["volume"].sum())],
        "what_it_counts": ["price observations in the bar", "contracts traded"],
        "is_a_volume": [False, True],
        "bars": [len(poly), len(kalshi)],
    }
)

# %% [markdown]
# 这两个数据源之间无法比较交易活动；诚实的做法是说明这一点，而不是用一个总量除以另一个。Polymarket 确实会在市场元数据中
# 发布每个市场的成交量，第 7 部分的实时查询会获取它；只是它没有包含在 K 线数据中。列名也是一种声明，而这是最容易继承的
# 一类缺陷：下游流程仍会正常运行，但产出的每个数字都不再衡量原本想衡量的内容。

# %% [markdown]
# <a id="6-features"></a>
#
# ## 6. 特征
#
# 这里的特征与上一个 Notebook 构建的相同，这正是重点：无论由哪个平台报价，概率序列的性质都一样；同时接入两个平台的流程
# 需要一套统一的特征定义，而非两套。
#
# **Conviction** 表示价格偏离均等赔率有多远。**Extreme** 标记价格接近零或一的合约。两者都不表示事件已经确定：价格为 1% 的
# 合约上方仍有完整变动空间，而最能推动市场的事件往往是市场此前认为不会发生的事件。该标记用于区分两类合约：价格仍反映
# 未决问题信息的合约，以及价格一旦变化本身就会成为新闻的合约；策略应区别处理二者，而不是忽略任一类。

# %%
features = poly.select(
    "timestamp",
    "symbol",
    "category",
    "open",
    "high",
    "low",
    "close",
    "volume",
    conviction=(pl.col("close") - 0.5).abs(),
    extreme=(
        (pl.col("close") > 1 - CONFIDENT_PROBABILITY) | (pl.col("close") < CONFIDENT_PROBABILITY)
    ).cast(pl.Int8),
    intraday_range=pl.col("high") - pl.col("low"),
)
print(f"Rows: {len(features)}")
print(f"Rows flagged extreme: {int(features['extreme'].sum())}")
print(f"Rows with any intraday range: {int((features['intraday_range'] > 0).sum())}")
features.head(8)

# %% [markdown]
# 每一行都被标记为 Extreme，这只是把第 2 部分的点图改写成一列。在所有市场都满足这一条件的范围内，该标记无法区分任何对象，
# Conviction 特征也几乎为常数。这并非定义有缺陷，而是快照说明特征需要覆盖不同概率水平的市场；筛选市场是第一步，不能事后
# 才考虑。

# %% [markdown]
# <a id="7-querying-the-live-venue"></a>
#
# ## 7. 查询实时平台
#
# 上述内容都读取随附快照，因此 Notebook 可以复现。将 `LIVE` 设为 true，则会向交易所查询当前市场列表；这适合探索，但不适合
# 需要每次运行结果一致的 Notebook。

# %%
if LIVE:
    from ml4t.data.providers.polymarket import PolymarketProvider

    provider = PolymarketProvider()
    live_markets = provider.list_markets(active=True, closed=False, limit=200)
    provider.close()
    live = pl.DataFrame(
        {
            "slug": [m.get("slug", "") for m in live_markets],
            "question": [m.get("question", "")[:80] for m in live_markets],
            "volume": [float(m.get("volume", 0)) for m in live_markets],
            "liquidity": [float(m.get("liquidity", 0)) for m in live_markets],
        }
    ).sort("volume", descending=True)
    print(f"Active markets returned: {len(live)}")
else:
    live = None
    print("LIVE is false; reading the shipped snapshot only.")

live.head(10) if live is not None else None

# %% [markdown]
# <a id="8-saving-the-feature-panel"></a>
#
# ## 8. 保存特征面板

# %%
output_file = OUTPUT_DIR / "polymarket_features.parquet"
features.write_parquet(output_file)
print(f"Wrote {len(features)} rows to {output_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 两个平台的结构差异在于谁能交易、哪些市场会被挂牌。前者会影响价格的参与者构成：美国人士无法参与的平台，其美国政策决定
#    价格由最接近决策的人以外的参与者形成；后者则决定数据能回答哪些问题。
# 2. 不要夸大挂牌范围的差异。两个平台都提供阈值阶梯，而且概率都必须随阈值单调变化。它们的机制相同，标的不同。
# 3. 相信列名之前，先阅读数据源说明。Kalshi 的 `volume` 是合约成交量；Polymarket 对应列记录的是价格观测次数，因为 K 线
#    来自不含成交规模的价格历史。直接比较两个值不会报错，但比较结果两者都不是。
# 4. 大多数挂牌合约在绝大多数时间里都接近已经结算。使用这类数据的第一步是筛选问题仍未决的市场，而不是事后优化特征。
# 5. 计算前先确认快照规模。每个市场两天内各有两根 K 线，足以观察横截面和结构差异，却不足以说明任何指标如何随时间变化。
#
# **上一个 Notebook**：[`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb) 完整介绍了受监管平台及其利率阶梯。
