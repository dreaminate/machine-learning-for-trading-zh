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
# <a id="futures-positioning-cftc-commitment-of-traders-analysis"></a>
#
# # 期货持仓：CFTC Commitments of Traders 分析
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.3 节（跨资产类别的基本面数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 在期货市场，每个多头头寸都对应另一个人的空头，因此合计始终为零，无法提供信息。真正有信息量的是*谁*站在每一方。美国
# 商品期货交易委员会要求持仓超过报告门槛的交易者每周披露头寸，按机构类型划分交易者类别，并在免费的 Commitment of Traders
# 报告中公布各类持仓总量。
#
# 这些报告每周展示了各类参与者的持仓状况：对冲基金倾向哪一方，实物生产商的套保规模是否高于平常，以及做市商在哪一侧
# 承接对手盘。本 Notebook 加载这些报告，将原始合约数量转换为可比较的指标，以衡量当前持仓有多异常；随后为报告附上公开
# 日期，并按该日期而非报告所描述的日期将其连接到期货价格。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 说出两种报告格式中的交易者类别，并说明每类对应哪种机构。
# - 加载某种产品的报告历史，并从共享同一产品代码的多个 CFTC 合约市场中，识别实际承载该持仓的市场。
# - 将净合约数转换为滚动 z-score，并说明它对应的窗口。
# - 计算报告公开日期，并在该日期将报告连接到日价格序列，使每个交易时段只读取此前已发布的报告。
# - 根据极端持仓构建反向信号，根据周度变动构建变化信号；变化信号的阈值只用此前各周测量。
# - 比较不同资产类别的持仓极端，并判断它们是否同时出现。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 需要下载两项免费数据，均不需要密钥或订阅。第一项是 COT 档案；第二项是标普 500 ETF，第 4 部分会按其交易时段连接报告。
#
# ```bash
# python data/futures/positioning/cot_download.py --products ES,CL,GC   # 本 Notebook 使用的子集
# python data/etfs/market/download.py --symbol SPY                      # 用于连接的价格序列
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：`data/futures/positioning/cot_download.py`（CFTC COT 报告，按周发布，免费）
# - **下游**：`08_financial_features/03_structural_cross_instrument_features.py`（情绪特征）
# - **相关内容**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（对宏观序列进行同样的发布日期校正）

# %%
"""期货持仓：分析 CFTC 交易者持仓报告中的机构持仓，并构建反向信号。"""

import plotly.graph_objects as go
import polars as pl
from ml4t.data.cot import PRODUCT_MAPPINGS
from plotly.subplots import make_subplots

from data import load_etfs
from data.futures.loader import load_cot
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 四项设置决定 Notebook 测量什么。其中会改变结果的是 z-score 窗口：以 52 份周报为窗口，衡量当前持仓相对于过去一年有多
# 异常。这个窗口足够短，能适应状态变化；也足够长，不会让单个季度大幅改变均值。

# %% tags=["parameters"]
EQUITY_PRODUCT = "ES"  # E-mini 标普 500；后文贯穿使用的示例产品
COMPARISON_PRODUCTS = ["ES", "CL", "GC"]  # 股票指数、能源、贵金属
PRICE_PROXY = "SPY"  # 随书提供，交易日历与 E-mini 一致
START_DATE = "2020-01-01"
ZSCORE_WEEKS = 52  # 52 份周报，即一年
EXTREME_Z = 2.0  # 判定持仓极端所用的标准差倍数
CHANGE_WINDOW_WEEKS = 26  # 测量周度变动阈值所用的窗口
RELEASE_LAG_DAYS = 7  # 周二持仓，周五发布；下周二起可用

# %% [markdown]
# <a id="1-what-is-in-a-cot-report"></a>
#
# ## 1. COT 报告包含什么
#
# 持仓以**周二**收盘时为准，并于**周五下午**发布。报告按交易者类别列出多头和空头合约数。两者之差就是该类别的**净持仓**：
# 数值为正表示该类别整体为净多头。
#
# CFTC 发布两种格式，产品使用哪一种取决于它的类型。
#
# | 格式 | 产品 | 类别 |
# |--------|----------|------------|
# | Traders in Financial Futures | 股票指数、利率、货币 | Dealers, asset managers, leveraged money, other reportables, non-reportables |
# | Disaggregated | 实物商品 | Producers and merchants, swap dealers, managed money, other reportables |
#
# 类别名称不同，但各自承担的角色相近。**Dealers** 和 **swap dealers** 是中介机构：它们承接客户所需头寸的另一侧，并对剩余
# 风险进行套保。**Asset managers** 是只做多的机构，其持仓随资产配置决策变化，而不是随对未来几周的看法变化。**Leveraged
# money** 和 **managed money** 指对冲基金和商品交易顾问，这些参与者有意承担方向性风险，并会迅速平仓。**Producers and
# merchants** 对冲实物库存，因此通常认为商品的商业类别掌握该商品的相关信息。
#
# 由此可知，投机类持仓达到极端时值得关注：对冲基金若集中在同一侧，便没有其他交易者可供其买入，最终必须平仓。

# %%
covered = {
    "Equity index": ["ES", "NQ", "RTY", "YM"],
    "Currency": ["6E", "6J", "6B", "6C", "6A"],
    "Interest rate": ["ZN", "ZB", "ZF", "ZT"],
    "Energy": ["CL", "NG", "RB", "HO"],
    "Metals": ["GC", "SI", "HG", "PL"],
    "Agricultural": ["ZC", "ZW", "ZS", "ZM", "ZL"],
    "Crypto": ["BTC", "ETH"],
    "Volatility": ["VX"],
}
catalogue = pl.DataFrame(
    [
        {
            "asset_class": asset_class,
            "product": product,
            "description": PRODUCT_MAPPINGS[product].description
            if product in PRODUCT_MAPPINGS
            else None,
            "report_format": PRODUCT_MAPPINGS[product].report_type
            if product in PRODUCT_MAPPINGS
            else None,
        }
        for asset_class, products in covered.items()
        for product in products
    ]
)
print(f"Products the downloader maps: {len(PRODUCT_MAPPINGS)}")
print(f"Of the ones listed here, unmapped: {catalogue['description'].is_null().sum()}")
catalogue

# %% [markdown]
# <a id="2-loading-a-product-and-the-duplicate-rows"></a>
#
# ## 2. 加载产品数据及重复行
#
# CFTC 报告按**合约市场**列示，而不是按交易者习惯使用的股票代码列示。多个不同合约市场可能映射到同一个产品代码：E-mini
# 标普 500 与一个规模更小的相关合约共用代码，原油也有多个交割规格。下载器会写入所有这些市场，因此许多报告日期上同一
# 产品的历史记录不止一行。
#
# 若保留这些行，就会重复计算持仓，并使序列上的任何统计量失去意义。这里采用的规则是：每个日期只保留未平仓合约量最大的那一
# 行，因为该市场才真正承载了持仓。选择规则必须*稳定*，这样做才安全，而不只是方便：若最大市场每周都在变化，生成的序列就
# 会在不同合约之间跳转，其周环比变化也会变成虚构结果。
#
# 加载器没有提供合约市场标识符，因此无法直接判断市场选择是否稳定。可以测量的是两者的差距：保留市场的未平仓合约量是相邻
# 被舍弃市场的多少倍。如果这个倍数始终没有接近 1，排名发生变化的可能性就很低；这是证据，但不是证明。


# %%
def keep_deepest_market(reports: pl.DataFrame) -> pl.DataFrame:
    """每个报告日期保留一行：未平仓合约量最大的合约市场。"""
    return (
        reports.sort(["product", "report_date", "open_interest"], descending=[False, False, True])
        .unique(subset=["product", "report_date"], keep="first")
        .sort("report_date")
    )


# %%
raw_equity = load_cot(products=[EQUITY_PRODUCT], start_date=START_DATE)
equity = keep_deepest_market(raw_equity)

print(f"Rows as downloaded: {len(raw_equity):,}")
print(f"Report dates: {raw_equity['report_date'].n_unique():,}")
print(f"Rows after keeping the deepest market: {len(equity):,}")
print(f"Reports covering: {equity['report_date'].min()} to {equity['report_date'].max()}")

# %%
margins = (
    raw_equity.group_by("report_date")
    .agg(
        pl.len().alias("markets"),
        pl.col("open_interest").max().alias("deepest"),
        pl.col("open_interest").min().alias("shallowest"),
    )
    .filter(pl.col("markets") > 1)
    .with_columns(margin=pl.col("deepest") / pl.col("shallowest"))
)
print(f"Report dates carrying more than one market: {len(margins):,}")
print(f"Narrowest margin between the kept market and the next: {margins['margin'].min():.1f}x")
print(f"Median margin: {margins['margin'].median():.1f}x")
margins.sort("margin").head(3)

# %% [markdown]
# <a id="the-columns"></a>
#
# ### 各列含义
#
# 加载器为每个类别计算一个净持仓列，这是大多数分析唯一使用的列。
#
# | 列 | 含义 |
# |--------|---------------|
# | `open_interest` | 所有交易者持有的未平仓合约总量 |
# | `lev_money_long`, `lev_money_short` | 对冲基金多头和空头持仓，未扣减 |
# | `lev_money_net` | 对冲基金多头减去空头 |
# | `asset_mgr_net` | 资产管理机构多头减去空头 |
# | `dealer_net` | 做市商多头减去空头 |
#
# 商品报告用 `managed_money_net` 而不是 `lev_money_net` 表示投机类别的持仓。这只是命名不同，测量内容并无差别，因此第 6
# 部分会将列名统一。

# %%
equity.select("report_date", "open_interest", "dealer_net", "asset_mgr_net", "lev_money_net").tail(
    5
)

# %% [markdown]
# <a id="3-from-contracts-to-something-comparable"></a>
#
# ## 3. 将合约数转换为可比较的指标
#
# 净持仓为 20 万份合约本身并不能说明什么。只有与该类别通常持仓规模相比，才能判断它是大还是小；未平仓合约量会逐年增长，
# 因此同一个数值在相隔十年的两个时期含义也不同。常用的校正方法是滚动 z-score：衡量今天的净持仓偏离过去一年自身均值多少
# 个标准差。
#
# 两个细节决定了该数值的含义。窗口按**报告份数**计数，而报告每周发布一次，因此 52 份报告就是一年。窗口在当前报告处结束，
# 这份报告在计算得分时已经可用，所以纳入它不会造成前视偏差；这只意味着某个极端读数会稍微把自己的均值拉向自身。


# %%
def add_positioning_zscore(reports: pl.DataFrame, net_column: str, window: int) -> pl.DataFrame:
    """基于最近 `window` 份报告，为 `net_column` 添加滚动 z-score。"""
    mean = pl.col(net_column).rolling_mean(window)
    std = pl.col(net_column).rolling_std(window)
    return reports.with_columns(
        # 如果窗口内持仓从未变化，就没有可供比较的尺度，因此得分应为未定义，而不是零；
        # 零会被理解为“恰好等于平均值”。
        pl.when(std > 0)
        .then((pl.col(net_column) - mean) / std)
        .otherwise(None)
        .alias(f"{net_column}_zscore")
    )


# %%
equity = add_positioning_zscore(equity, "lev_money_net", ZSCORE_WEEKS)
scored = equity.drop_nulls("lev_money_net_zscore")

print(f"Reports with a z-score, once the window has filled: {len(scored):,} of {len(equity):,}")
print(f"Reports above +{EXTREME_Z}: {(scored['lev_money_net_zscore'] > EXTREME_Z).sum()}")
print(f"Reports below -{EXTREME_Z}: {(scored['lev_money_net_zscore'] < -EXTREME_Z).sum()}")
equity.select("report_date", "lev_money_net", "lev_money_net_zscore").tail(5)

# %%
equity_pd = equity.to_pandas()

fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=(
        "Leveraged money net position, in contracts",
        f"The same position as a z-score against the trailing {ZSCORE_WEEKS} reports",
    ),
    row_heights=[0.6, 0.4],
    vertical_spacing=0.12,
    shared_xaxes=True,
)
fig.add_trace(
    go.Scatter(
        x=equity_pd["report_date"],
        y=equity_pd["lev_money_net"],
        mode="lines",
        line=dict(color=COLORS["blue"], width=1.5),
        fill="tozeroy",
        fillcolor="rgba(10, 22, 40, 0.15)",  # 半透明的 COLORS["blue"]
    ),
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)
fig.add_trace(
    go.Scatter(
        x=equity_pd["report_date"],
        y=equity_pd["lev_money_net_zscore"],
        mode="lines",
        line=dict(color=COLORS["slate"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_hrect(y0=EXTREME_Z, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=2, col=1)
fig.add_hrect(y0=-4, y1=-EXTREME_Z, fillcolor=COLORS["positive"], opacity=0.1, row=2, col=1)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)
fig.update_yaxes(title_text="Net contracts", row=1, col=1)
fig.update_yaxes(title_text="Standard deviations", row=2, col=1)
fig.update_layout(
    height=600,
    title="Leveraged money is net short the E-mini in almost every week",
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a time axis: leveraged money's net position in contracts, filled to a zero line and below it throughout, and the same position as a z-score against the trailing year with shaded bands beyond plus and minus two.",
)

# %% [markdown]
# 两个面板展示的是同一组数据，却回答不同问题。上图说明持仓是否为空头以及空头规模大致多大；下图说明空头程度是否异常。
# 如果每周都持有空头，这本身不是信号；z-score 才能把持仓水平转化为信号。

# %% [markdown]
# <a id="4-when-the-report-becomes-usable"></a>
#
# ## 4. 报告何时可用
#
# 报告描述周二的持仓，并在周五下午发布，此时大多数按美国交易时段运行的市场已经收盘。若按周二日期读取报告，就会提前三天
# 读取当时尚不存在的数值；按这种方式回测的策略，交易的是尚未披露的持仓。
#
# 修正方法与上一个 Notebook 中的宏观数据相同：为每份报告标出其可用日期，并按该日期连接。这里使用 7 天滞后，即从周二到下
# 一个周二。其中两天是额外缓冲，并非日程本身所需的时间：一天用于覆盖周五收盘后才发布的情况，否则按同日交易的规则会让
# 策略交易一份它还无法读取的报告；另一天用于覆盖 CFTC 的假日政策——报告周内若遇联邦假日，发布日期会推迟到下一个工作日，
# 因此有些报告会从周五延至周一。
#
# **这是发布日程的边界，而非记录下来的实际发布日期。**下载的报告没有发布时间戳，因此这里假设报告何时出现，并刻意取较晚
# 的时间。若数据源提供发布时间戳，就应按时间戳连接；若没有，取晚一两天的边界只会损失少量信号，而取值过早则会使整个回测
# 失去效力。

# %%
equity = equity.with_columns(
    available_from=pl.col("report_date").dt.offset_by(f"{RELEASE_LAG_DAYS}d")
)
equity.select("report_date", "available_from", "lev_money_net", "lev_money_net_zscore").tail(5)

# %% [markdown]
# 将报告连接到价格时，发布日期才真正发挥作用。这里使用标普 500 ETF，而不是 E-mini 期货本身：两者跟踪同一指数；E-mini
# 策略使用的美国股票交易日历与 ETF 的交易时段一致；而 ETF 数据可免费下载，CME 期货面板则需要付费市场数据订阅。按
# `available_from` 做向后 as-of 连接，会为每个交易时段匹配当时已经发布的最新报告，因此在一周后半段，新报告尚未度过其
# 滞后期时，连接结果仍会使用上一周的报告。

# %%
prices = (
    load_etfs(symbols=[PRICE_PROXY], start_date=START_DATE)
    .select(session_date="timestamp", close="close")
    .sort("session_date")
)
sessions = prices.join_asof(
    equity.select("available_from", "report_date", "lev_money_net", "lev_money_net_zscore").sort(
        "available_from"
    ),
    left_on="session_date",
    right_on="available_from",
    strategy="backward",
)

print(f"Trading sessions: {len(sessions):,}")
print(f"Sessions with no report yet published: {sessions['report_date'].is_null().sum()}")
print(
    "Median age of the attached report, in days: "
    f"{int((sessions['session_date'] - sessions['report_date']).dt.total_days().median())}"
)
sessions.tail(8)

# %% [markdown]
# 连接的代价体现在所附报告的中位数年龄上：任一交易时段可用的最新持仓信息大约已有一周时间。这是数据本身的属性，流程无法
# 消除。

# %% [markdown]
# <a id="5-two-signals-and-one-threshold-that-has-to-be-measured-carefully"></a>
#
# ## 5. 两种信号，以及必须谨慎测量的阈值
#
# **反向**信号与极端持仓反向：投机类别过度做多时发出做空信号，过度做空时发出做多信号。**变化**信号关注周度变动幅度，
# 而非持仓水平，因为无论起点如何，大幅调整持仓都值得关注。
#
# 变化信号需要一个判定“大幅变动”的阈值，最自然的选择是近期周度变化的标准差。该标准差必须根据待检验周*之前*的数据
# 测量。若滚动窗口在当前周结束，就会包含正在判断的这次变化；这会把阈值拉向被比较的数值，变动越大，反而越难将它标记为
# 真正的大幅变动。


# %%
def add_signals(reports: pl.DataFrame, net_column: str) -> pl.DataFrame:
    """根据 z-score 添加反向信号，并根据周度变动添加变化信号。"""
    weekly_change = pl.col(net_column).diff()
    # 向前移动一份报告，因此阈值仅根据当前周之前的数据构建。
    prior_change_std = weekly_change.rolling_std(CHANGE_WINDOW_WEEKS).shift(1)
    return reports.with_columns(
        weekly_change=weekly_change,
        change_threshold=prior_change_std,
        contrarian_signal=pl.when(pl.col(f"{net_column}_zscore") > EXTREME_Z)
        .then(pl.lit(-1))
        .when(pl.col(f"{net_column}_zscore") < -EXTREME_Z)
        .then(pl.lit(1))
        .otherwise(pl.lit(0)),
    ).with_columns(
        change_signal=pl.when(pl.col("weekly_change") > pl.col("change_threshold"))
        .then(pl.lit(1))
        .when(pl.col("weekly_change") < -pl.col("change_threshold"))
        .then(pl.lit(-1))
        .otherwise(pl.lit(0))
    )


# %%
signalled = add_signals(equity, "lev_money_net")
signalled.group_by("contrarian_signal").len().sort("contrarian_signal")

# %%
signalled.select(
    "report_date",
    "available_from",
    "lev_money_net",
    "lev_money_net_zscore",
    "weekly_change",
    "change_threshold",
    "contrarian_signal",
    "change_signal",
).tail(8)

# %% [markdown]
# <a id="6-do-positioning-extremes-arrive-together"></a>
#
# ## 6. 持仓极端是否同时出现？
#
# 在多个产品上应用反向规则，只有当各产品在不同时间达到极端时，才真正实现了分散。如果股票、能源和金属的投机持仓在同一
# 周都过度拥挤，那么这个规则只是在三个地方押注同一件事。

# %%
SPECULATIVE_COLUMN = {"ES": "lev_money_net", "CL": "managed_money_net", "GC": "managed_money_net"}

scored_products = {}
for product in COMPARISON_PRODUCTS:
    reports = keep_deepest_market(load_cot(products=[product], start_date=START_DATE))
    column = SPECULATIVE_COLUMN[product]
    scored_products[product] = add_positioning_zscore(
        reports.with_columns(speculative_net=pl.col(column)), "speculative_net", ZSCORE_WEEKS
    )
    print(f"{product}: {len(reports):,} reports, speculative category read from {column!r}")

# %%
fig = make_subplots(
    rows=len(COMPARISON_PRODUCTS),
    cols=1,
    subplot_titles=[
        f"{p} - {PRODUCT_MAPPINGS[p].description}" if p in PRODUCT_MAPPINGS else p
        for p in COMPARISON_PRODUCTS
    ],
    vertical_spacing=0.08,
    shared_xaxes=True,
)
for row, (product, color) in enumerate(
    zip(COMPARISON_PRODUCTS, [COLORS["blue"], COLORS["amber"], COLORS["slate"]], strict=True), 1
):
    frame = scored_products[product].to_pandas()
    fig.add_trace(
        go.Scatter(
            x=frame["report_date"],
            y=frame["speculative_net_zscore"],
            mode="lines",
            line=dict(color=color, width=1.5),
        ),
        row=row,
        col=1,
    )
    fig.add_hrect(y0=EXTREME_Z, y1=4, fillcolor=COLORS["negative"], opacity=0.1, row=row, col=1)
    fig.add_hrect(y0=-4, y1=-EXTREME_Z, fillcolor=COLORS["positive"], opacity=0.1, row=row, col=1)
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], opacity=0.5, row=row, col=1)
fig.update_yaxes(title_text="Standard deviations", range=[-4, 4])
fig.update_layout(
    height=700,
    title="Positioning extremes rarely line up across asset classes",
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a time axis, one per product, each showing the speculative category's positioning z-score with shaded bands beyond plus and minus two. The shaded excursions in the three panels fall in different weeks.",
)

# %% [markdown]
# 判断三张图中的极端是否同时出现，应依靠数字而不是目测。在共同的报告日期上计算三个 z-score 序列之间的相关性，就能衡量
# 同时应用于三种产品的规则在多大程度上其实只是同一笔押注。

# %%
aligned = None
for product in COMPARISON_PRODUCTS:
    column = scored_products[product].select(
        "report_date", pl.col("speculative_net_zscore").alias(product)
    )
    aligned = column if aligned is None else aligned.join(column, on="report_date", how="inner")
aligned = aligned.drop_nulls()

print(f"Report dates all three products share: {len(aligned):,}")
# `corr` 返回的方阵没有行标签，因此需要补回产品名称。
aligned.select(COMPARISON_PRODUCTS).corr().insert_column(
    0, pl.Series("product", COMPARISON_PRODUCTS)
)

# %% [markdown]
# <a id="7-who-takes-the-other-side"></a>
#
# ## 7. 谁在另一侧持仓
#
# 一名交易者做多的每份合约，必然由另一名交易者做空，因此报告中所有类别的净持仓之和为零。金融期货报告有五类：下方绘出的
# 三类，以及 other reportables 和 non-reportables；这两类的规模足以让其余三类的净持仓之和不为零。值得实际测量这一关系，
# 而不只是断言它成立。

# %%
five_category_imbalance = equity.select(
    (
        pl.col("dealer_net")
        + pl.col("asset_mgr_net")
        + pl.col("lev_money_net")
        + (pl.col("other_rept_long") - pl.col("other_rept_short"))
        + pl.col("nonrept_net")
    )
    .abs()
    .alias("imbalance")
)
three_category_residual = equity.select(
    (pl.col("dealer_net") + pl.col("asset_mgr_net") + pl.col("lev_money_net"))
    .abs()
    .alias("residual")
)
print(
    f"Largest imbalance across all five categories: {five_category_imbalance['imbalance'].max():,}"
)
print(
    "Median size of what the three plotted categories leave over: "
    f"{three_category_residual['residual'].median():,.0f}"
)

# %%
categories_pd = equity.to_pandas()

fig = go.Figure()
for column, label, color in [
    ("lev_money_net", "Leveraged money (hedge funds)", COLORS["blue"]),
    ("asset_mgr_net", "Asset managers (institutions)", COLORS["copper"]),
    ("dealer_net", "Dealers (intermediaries)", COLORS["amber"]),
]:
    fig.add_trace(
        go.Scatter(
            x=categories_pd["report_date"],
            y=categories_pd[column],
            mode="lines",
            name=label,
            line=dict(color=color, width=2),
        )
    )
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    height=450,
    title="Asset managers are long every week; the other two are usually short",
    xaxis_title="Report date",
    yaxis_title="Net contracts",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Line chart of the net position of three trader categories over time. The asset manager line stays above zero throughout, while the leveraged money and dealer lines spend nearly all of it below zero.",
)

# %%
category_profile = pl.DataFrame(
    [
        {
            "category": label,
            "share_of_weeks_net_long": (equity[column] > 0).mean(),
            "median_net_position": int(equity[column].median()),
            "weekly_change_std": int(equity[column].diff().std()),
        }
        for column, label in [
            ("lev_money_net", "Leveraged money"),
            ("asset_mgr_net", "Asset managers"),
            ("dealer_net", "Dealers"),
        ]
    ]
).sort("weekly_change_std", descending=True)
category_profile

# %% [markdown]
# 表格澄清了图表无法明确显示的两点。资产管理机构在样本的每一周都持有多头，因此多空方向本身不含信息，只有持仓规模有。
# 此外，周度变动最大的不是投机类别，而是处于其他参与者之间、承接其交易的做市商。因此，以“投机者变动了多少”为基础的
# 特征，实际衡量的市场变动比其名称暗示的更少；图中未显示的另外两类则承载了其余变动。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. COT 报告每周免费发布，是唯一公开说明谁持有期货市场未平仓合约的记录。它的价值在于各类别的持仓划分，因为所有类别净
#    持仓之和按定义为零。
# 2. 一个产品代码可能对应多个 CFTC 合约市场，因此下载的历史数据会有重复报告日期。应按明确规则去重，并检查该规则是否始终
#    稳定；若序列在不同合约市场之间切换，周环比变化就没有意义。
# 3. 原始净持仓无法跨时间或跨产品比较。按明确报告份数计算的滚动 z-score 可以比较；窗口应按报告数而非天数命名，因为报告
#    本身才是数据网格。
# 4. 持仓截至周二，报告在周五发布。应附上报告可用日期并按该日期连接，否则回测交易的就是尚未披露的持仓。
# 5. 若测量阈值的窗口包含正在判断的观测，阈值就会自我参照：变动越大，它把自己的门槛抬得越高。应将窗口向前移动。
# 6. 中介类别的变动最大。做市商处于其他参与者之间并承接其交易，因此只依据投机持仓构建的特征，衡量的市场变动比其名称暗示
#    的更少。五个类别的净持仓之和为零；任取其中三个都不会。
