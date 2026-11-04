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
# <a id="institutional-holdings-from-sec-13f-bulk-data"></a>
#
# # SEC 13F 批量数据中的机构持仓
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.1 节（时点数据流程）
#
# <a id="purpose"></a>
#
# ## 目的
#
# Notebook 02 通过一个库读取了单家机构的 Form 13F。本 Notebook 则读取全部申报。SEC 每季度将所有申报发布为一个档案：
# 单个免费文件中包含约 7,000 家管理机构的数百万个持仓记录，覆盖美国股票市场的全部机构横截面。
#
# 处理如此大规模的数据，会改变这项工作的重点。单份申报可以人工阅读并检查是否合理，7,000 份则不行；其中有些申报者会
# 调换列、使用错误单位，或以其他申报者都未采用的方式拼写公司名称。本 Notebook 的大部分内容都是在汇总文件前必须完成的
# 筛查：这些错误都会原样进入排名，而且不会自行暴露。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 加载一个季度的 SEC 13F 批量档案，并识别使持仓行具有唯一性的列。
# - 当档案同时包含原始申报、更正申报和两个报告期的数据时，为每位管理人每季度选取一份申报。
# - 使用申报文件自身可校验的指标，检测报告数值单位错误的申报，并说明筛除它们会移除什么。
# - 根据标识符而非名称汇总不同管理人的持仓。
# - 衡量一只股票被多少家机构持有，并将其作为拥挤度代理指标，同时说明其局限。
# - 构建持仓关系图所需的两类边，并说明下游 Notebook 实际应读取哪个产物。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 需要一个季度的批量档案，约 80 MB：
#
# ```bash
# python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **上游**：`data/equities/positioning/13f_download.py --mode bulk`（SEC 季度数据集）
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（通过库读取单家机构的 13F）
# - **下游**：`22_rag_financial_research/07_institutional_holdings_graph.py` 通过 `load_13f_edges` 读取规范边集产物，而不是
#   重新构建。
#
# **数据源**：https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets

# %%
"""SEC 13F 批量数据中的机构持仓：分析大型管理机构及持仓网络。"""

import plotly.express as px
import polars as pl

from data import load_13f_bulk_holdings
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 下方两个筛查边界决定哪些申报值得采信。它们框定了 13F 可报告证券的每股价格范围：股价低于 1 美元的股票不会以重要规模
# 出现在 13F 组合中；每股价格超过 10,000 美元的股票只有少数几只，不足以改变总量。若一份申报中的持仓隐含价格超出该范围，
# 说明它报告数值时使用的单位与其他申报不同。

# %% tags=["parameters"]
QUARTER = "2024Q3"  # SEC 申报窗口标签；Q3 窗口覆盖 9 月 1 日至 11 月 30 日
TOP_N = 500  # 按申报价值排序后纳入持仓分析的管理机构数
MIN_IMPLIED_PRICE = 1.0  # 隐含每股价格低于此值的申报会被筛除
MAX_IMPLIED_PRICE = 10_000.0  # 隐含每股价格高于此值的申报也会被筛除
MIN_SHARED_MANAGERS = 5  # 两只股票至少被相同数量的管理机构持有，才建立共同持仓边
CO_OWNERSHIP_UNIVERSE = 500  # 进入两两共同持仓计算的股票数
THRESHOLD_GRID = [5, 50, 100, 150, 200, 250, 300, 350]  # 用于测量边密度的阈值

# %% [markdown]
# <a id="1-the-archive"></a>
#
# ## 1. 档案内容
#
# 下载器只解析一次 SEC 季度 ZIP 文件，并按季度分别写出一个 Parquet 文件。每行表示一份申报中的一个持仓。
#
# | 列 | 含义 |
# | --- | --- |
# | `cik` | 管理人的中央索引键，用于永久识别申报者 |
# | `accession_no` | 申报文件自身的标识符；一个管理人在同一窗口中可能有多份申报 |
# | `cusip` | 证券标识符，也是识别持仓唯一可靠的键 |
# | `issuer` | 公司名称，**完全按该申报者填写的内容保留** |
# | `value_thousands` | 申报的持仓美元价值 |
# | `shares` | 申报的股份数量 |
# | `filing_date` | 申报文件到达 EDGAR 的日期 |
# | `company_name` | 封面页上显示的管理人名称 |

# %%
holdings = load_13f_bulk_holdings(QUARTER)

print(f"Positions: {len(holdings):,}")
print(f"Filings: {holdings['accession_no'].n_unique():,}")
print(f"Managers by CIK: {holdings['cik'].n_unique():,}")
print(f"Securities by CUSIP: {holdings['cusip'].n_unique():,}")
print(f"Filing window: {holdings['filing_date'].min()} to {holdings['filing_date'].max()}")

# %% [markdown]
# <a id="a-name-is-not-a-key"></a>
#
# ### 名称不是键
#
# `issuer` 是每位申报者自行填写的自由文本，因此同一证券会出现多种拼写。任何按它分组的分析都会把一家公司的持仓拆成多个
# 名称；持有该股票的机构越多，这种影响越严重，而这恰恰是所有权分析最关注的股票。

# %%
spellings = (
    holdings.group_by("cusip")
    .agg(pl.col("issuer").n_unique().alias("distinct_spellings"))
    .sort("distinct_spellings", descending=True)
)
print(f"Securities with more than one spelling: {(spellings['distinct_spellings'] > 1).sum():,}")
print(f"Most spellings of a single security: {spellings['distinct_spellings'].max()}")
holdings.filter(pl.col("cusip") == spellings["cusip"][0]).select("issuer").unique().head(6)

# %% [markdown]
# <a id="2-screening-the-filings"></a>
#
# ## 2. 筛查申报
#
# <a id="one-filing-per-manager"></a>
#
# ### 每位管理人保留一份申报
#
# 一个申报窗口可能同时包含原始申报、更正申报，有时还会包含两个报告期，因此同一管理人可能出现多次。应保留最新的一份，
# 而*最新*指申报日期最晚。申报编号看起来可排序，实际上不能：编号的第一段是提交文件的申报代理机构标识符，因此按编号排序
# 排出的是代理机构顺序，而不是日期顺序。

# %%
filings = (
    holdings.group_by("accession_no", "cik", "company_name", "filing_date")
    .agg(
        pl.col("value_thousands").sum().alias("reported_value"),
        pl.col("cusip").n_unique().alias("positions"),
    )
    .sort(["cik", "filing_date", "accession_no"], descending=[False, True, True])
)
latest_filings = filings.group_by("cik", maintain_order=True).first()

print(f"Filings in the window: {len(filings):,}")
print(f"After keeping the latest per manager: {len(latest_filings):,}")
repeat_filers = filings.group_by("cik").len().filter(pl.col("len") > 1)
print(f"Managers with more than one filing: {len(repeat_filers):,}")
print(f"Filings those managers account for: {int(repeat_filers['len'].sum()):,}")

# %% [markdown]
# <a id="filings-whose-numbers-do-not-go-together"></a>
#
# ### 数值彼此不一致的申报
#
# SEC 将价值字段的单位从千美元改为美元，但此档案中的列名仍沿用旧约定。申报者并未同时切换单位，而且股份数量也可能报告错误，
# 因此一份申报的两个数值列都可能出错。
#
# 无需从文件判断究竟哪一列出错。两个数值列可以相互校验：价值除以股份数就是每股价格，而无论两列原本采用什么单位，每股价格
# 都有合理范围。若申报持仓隐含的价格超出该范围，就说明文件内部不一致，足以将其筛除。对一份申报中的多项持仓取中位数，
# 可以避免其中一行错误破坏其余正确数据的筛查结果。

# %%
implied_prices = (
    holdings.filter(pl.col("shares") > 0)
    .with_columns(implied_price=pl.col("value_thousands") / pl.col("shares"))
    .group_by("accession_no")
    .agg(pl.col("implied_price").median().alias("median_implied_price"))
)
screened = latest_filings.join(implied_prices, on="accession_no", how="left").with_columns(
    believable=pl.col("median_implied_price").is_between(MIN_IMPLIED_PRICE, MAX_IMPLIED_PRICE)
)

total_value = screened["reported_value"].sum()
kept = screened.filter(pl.col("believable"))
too_high = screened.filter(pl.col("median_implied_price") > MAX_IMPLIED_PRICE)
too_low = screened.filter(pl.col("median_implied_price") < MIN_IMPLIED_PRICE)
no_price = screened.filter(pl.col("median_implied_price").is_null())

print(f"Filings kept: {len(kept):,} of {len(screened):,}")
print(
    f"  implying more than ${MAX_IMPLIED_PRICE:,.0f} a share: {len(too_high):,}, carrying ${too_high['reported_value'].sum() / 1e12:.2f}T"
)
print(
    f"  implying less than ${MIN_IMPLIED_PRICE:,.0f} a share: {len(too_low):,}, carrying ${too_low['reported_value'].sum() / 1e12:.2f}T"
)
print(
    f"  reporting no shares at all: {len(no_price):,}, carrying ${no_price['reported_value'].sum() / 1e12:.2f}T"
)
print(f"Total reported value before screening: ${total_value / 1e12:.2f}T")
screened.filter(~pl.col("believable")).sort("reported_value", descending=True).head(5).select(
    "company_name",
    "positions",
    (pl.col("reported_value") / 1e9).round(1).alias("reported_bn"),
    pl.col("median_implied_price").round(2),
)

# %% [markdown]
# 两类错误的规模和影响并不相同。少数申报隐含的每股价格高达数万美元，合计报告价值达数万亿美元，足以让一家小型信托公司在
# 未筛查的规模排名中超过 Vanguard。另有数百份申报隐含每股价格低于 1 美元；它们数量多但持仓总量几乎为零，因此影响的是
# 管理人数量，而非总价值。分别报告这两类情况，读者才能判断筛查规则是否合适；查看其中少数样例则有助于推测错误来源——文件
# 本身并不会说明错误是什么。

# %%
top_managers = kept.sort("reported_value", descending=True).head(TOP_N)
print(
    f"Reported 13F equity value across the top {TOP_N} managers: ${top_managers['reported_value'].sum() / 1e12:.1f}T"
)
top_managers.head(15).select(
    "company_name",
    (pl.col("reported_value") / 1e9).round(1).alias("reported_bn"),
    "positions",
)

# %% [markdown]
# 13F 报告的是美国上市股票及其期权的多头持仓，并非资产管理规模：管理人的债券、现金、非上市资产和非美国上市证券都不在
# 其中，空头组合也不包括在内。称这些数值为“13F 披露价值”更准确；对于本表排名靠前、非股票业务规模较大的管理人而言，这
# 一区别尤其重要。

# %% [markdown]
# <a id="3-what-the-top-managers-hold"></a>
#
# ## 3. 大型管理机构持有什么
#
# 将持仓行限制为通过筛查的申报，构成下方所有汇总所使用的面板。按 CUSIP 分组，同时保留一种公司名称拼写以便阅读。

# %%
top_holdings = holdings.join(top_managers.select("accession_no"), on="accession_no", how="semi")
print(f"Positions held by the top {TOP_N} managers: {len(top_holdings):,}")

by_security = (
    top_holdings.group_by("cusip")
    .agg(
        pl.col("issuer").mode().first().alias("issuer"),
        pl.col("cik").n_unique().alias("managers_holding"),
        pl.col("value_thousands").sum().alias("aggregate_value"),
        pl.col("shares").sum().alias("aggregate_shares"),
    )
    .sort("managers_holding", descending=True)
)
by_security.head(15).select(
    "issuer",
    "managers_holding",
    (pl.col("aggregate_value") / 1e9).round(1).alias("aggregate_bn"),
)

# %% [markdown]
# <a id="breadth-and-size-are-different-questions"></a>
#
# ### 持有机构数量和持仓规模回答不同问题
#
# 持有某证券的管理机构数量反映其持有范围；汇总价值反映投入其中的金额，二者的关联并不紧密。下方最广泛持有的证券中，
# 持有机构数量相差很少的证券，其背后持仓价值却可能相差数倍。当所有人同时想退出时，拥挤程度由持有范围反映；而需要通过
# 出口的金额则由持仓规模决定。

# %%
breadth_leaders = by_security.head(15).with_columns(
    pl.col("managers_holding").cast(pl.Int64)  # uint 会被识别为类别数据，失去数值尺度
)
fig = px.bar(
    breadth_leaders.to_pandas(),
    x="issuer",
    y="aggregate_value",
    color="managers_holding",
    title="Names held by as many managers differ several-fold in size",
    labels={
        "aggregate_value": "Aggregate reported value (USD)",
        "issuer": "",
        "managers_holding": "Managers holding",
    },
    color_continuous_scale=[COLORS["silver_muted"], COLORS["blue"]],
)
fig.update_layout(xaxis_tickangle=45, margin=dict(b=150, r=120), height=520)
show_plotly_with_alt(
    fig,
    "Bar chart of the fifteen most widely held securities, ordered by the number of managers "
    "holding them and with bar height showing aggregate reported value. The bar heights vary "
    "several-fold across names that are held by similar numbers of managers.",
)

# %% [markdown]
# **持有范围无法衡量什么。**持有 100 美元股票的管理机构，与持有 10 亿美元的管理机构，在数量统计中权重相同；指数基金几乎
# 持有所有股票，因此持有范围排名靠前的部分证券其实只是指数成分股。常见的两种修正方法是按持仓价值加权，或只保留组合较为
# 集中的管理机构；读者应主动选择，而不是默认沿用某种方法。

# %% [markdown]
# <a id="4-ownership-as-a-graph"></a>
#
# ## 4. 将持仓关系表示为图
#
# 持仓面板可以生成两类边，第 23 章的图模型会使用二者。**管理机构到证券**的边构成二部图，每个持仓对应一条边，权重为持仓
# 价值。**证券到证券**的边则连接被足够多相同管理机构同时持有的两只股票，使一个名称上的信号可以传播到共同持有的其他股票。

# %%
manager_edges = top_holdings.group_by("cik", "company_name", "cusip").agg(
    pl.col("issuer").mode().first().alias("issuer"),
    pl.col("value_thousands").sum().alias("position_value"),
)
print(f"Manager-to-security edges: {len(manager_edges):,}")
manager_edges.head(5)


# %%
def co_ownership_edges(positions: pl.DataFrame, min_shared: int, universe_cap: int) -> pl.DataFrame:
    """逐对检查证券，保留至少被 `min_shared` 家相同管理机构持有的股票组合。

    该步骤的计算量随证券数量呈平方增长，因此只对持有范围最广的 `universe_cap` 只股票计算，而不是处理整个横截面。
    """
    holders = (
        positions.group_by("cusip")
        .agg(
            pl.col("issuer").mode().first().alias("issuer"),
            pl.col("cik").unique().alias("managers"),
        )
        .with_columns(n_managers=pl.col("managers").list.len())
        .sort("n_managers", descending=True)
        .head(universe_cap)
    )
    cusips = holders["cusip"].to_list()
    issuers = holders["issuer"].to_list()
    manager_sets = [set(m) for m in holders["managers"].to_list()]

    edges = []
    for i in range(len(cusips)):
        for j in range(i + 1, len(cusips)):
            shared = len(manager_sets[i] & manager_sets[j])
            if shared >= min_shared:
                edges.append(
                    {
                        "cusip_a": cusips[i],
                        "issuer_a": issuers[i],
                        "cusip_b": cusips[j],
                        "issuer_b": issuers[j],
                        "shared_managers": shared,
                    }
                )
    return pl.DataFrame(
        edges,
        schema={
            "cusip_a": pl.Utf8,
            "issuer_a": pl.Utf8,
            "cusip_b": pl.Utf8,
            "issuer_b": pl.Utf8,
            "shared_managers": pl.Int64,
        },
    )


# %%
co_owned = co_ownership_edges(top_holdings, MIN_SHARED_MANAGERS, CO_OWNERSHIP_UNIVERSE)
# 使用的范围上限与实际可用证券数取较小者；
# 若上限大于可用证券数，就会用未纳入计算的股票组合来作分母。
universe = min(CO_OWNERSHIP_UNIVERSE, top_holdings["cusip"].n_unique())
possible_pairs = universe * (universe - 1) // 2

print(f"Securities in the pairwise pass: {universe:,}")
print(f"Pairs considered: {possible_pairs:,}")
print(f"Edges at {MIN_SHARED_MANAGERS} or more shared managers: {len(co_owned):,}")
print(f"Density of the resulting graph: {len(co_owned) / possible_pairs:.1%}")

# %% [markdown]
# <a id="the-density-is-the-first-thing-to-look-at"></a>
#
# ### 首先要检查图的密度
#
# 如果图中每一对节点都相连，无论边如何命名，它都不包含信息。上方阈值选的是一个整齐的数字，而非根据数据确定；共同管理机构
# 数量的分布则揭示了这种整齐数字会遗漏什么。

# %%
shared_counts = co_ownership_edges(top_holdings, 0, universe)["shared_managers"]
print(
    f"Managers two of these securities share, at the tenth percentile: {shared_counts.quantile(0.1):.0f}"
)
print(f"Median: {shared_counts.median():.0f}")
print(f"Smallest overlap between any two: {shared_counts.min():,}")

density = pl.DataFrame(
    {
        "threshold": THRESHOLD_GRID,
        "density": [(shared_counts >= t).mean() for t in THRESHOLD_GRID],
    }
)
density

# %%
fig = px.line(
    density.to_pandas(),
    x="threshold",
    y="density",
    markers=True,
    title="Every threshold below the typical overlap connects the whole graph",
    labels={
        "threshold": "Shared managers required for an edge",
        "density": "Share of pairs connected",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380, yaxis_tickformat=".0%")
show_plotly_with_alt(
    fig,
    "Line chart of the share of security pairs that are connected against the number of shared "
    "managers required. The line sits at one hundred percent across most of the range and falls "
    "steeply only above two hundred shared managers.",
)

# %% [markdown]
# <a id="normalizing-does-not-rescue-it"></a>
#
# ### 归一化也无法挽救这张图
#
# 一个直接的修正方法是用共同持有数量除以两只股票中持有人较少者的持有人数量，这就是重叠系数：数值为 1 表示所有持有较少
# 那只股票的管理机构也持有另一只。它校正了持有范围，但在这里同样会饱和。

# %%
breadth = dict(zip(by_security["cusip"], by_security["managers_holding"], strict=True))
overlap = co_ownership_edges(top_holdings, 0, universe).with_columns(
    overlap_coefficient=pl.struct("cusip_a", "cusip_b", "shared_managers").map_elements(
        lambda row: row["shared_managers"] / min(breadth[row["cusip_a"]], breadth[row["cusip_b"]]),
        return_dtype=pl.Float64,
    )
)
print(f"Median overlap coefficient: {overlap['overlap_coefficient'].median():.2f}")
print(f"Share of pairs above 0.9: {(overlap['overlap_coefficient'] > 0.9).mean():.1%}")
overlap.sort("overlap_coefficient", descending=True).head(5).select(
    "issuer_a", "issuer_b", "shared_managers", pl.col("overlap_coefficient").round(3)
)

# %% [markdown]
# 列表顶端的股票组合在经济上并无关联。它们只是普通的指数成分股；这些边说明相同的大型管理机构同时持有它们，因为这些机构
# 持有该指数。
#
# 原因在于所选范围，而它在前两个单元中已经确定：由 500 家最大管理机构持有的 500 只最广泛持有证券，在这种选择下几乎
# 必然会普遍共持。要构建有区分度的图，需要选择不以持有范围筛出的证券，或选择投资组合集中而非跟踪指数的管理机构。构建边
# 很容易；要让边具有含义，则取决于从文件中选取哪一部分数据。
#
# 这里的边仅用于示例。`22_rag_financial_research/07_institutional_holdings_graph.py` 通过 `load_13f_edges` 读取规范产物；
# 下载器会基于精选的多季度面板构建该产物，而不是只用一个季度的批量文件。

# %% [markdown]
# <a id="5-bulk-archive-against-live-filings"></a>
#
# ## 5. 批量档案与实时申报
#
# 两种数据接入路径回答不同问题，区别在于时间。
#
# | 模式 | 来源 | 范围 | 回答的问题 |
# | --- | --- | --- | --- |
# | `--mode bulk` | 季度 ZIP 文件 | 一个季度的所有申报者 | 整个机构横截面持有什么？ |
# | `--mode per-cik` | submissions API 和每份申报的 XML 文件 | 多个季度中的指定管理人列表 | 该管理人的持仓组合如何变化？ |
#
# 一个季度的持仓以季末为准，并须在 45 天后提交，因此申报公开时，其中最新的持仓至少已有 6 周历史。批量档案会在申报窗口
# 关闭后才汇编，因此还会再晚几周。若策略需要对披露作出反应，就应在申报到达 EDGAR 时读取单份文件，因为提交时信息即已
# 公开；批量文件用于分析机构横截面，而不是用于即时反应。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 按标识符分组，绝不按名称分组。申报者自行填写发行人名称，档案中数千只证券都有多种拼写，而持有最广泛的证券拼写也最多。
#    按名称生成的排名，恰好会在最受关注的地方错得最严重。
# 2. 官方批量监管文件并不因此就没有错误。少数申报内部不一致，会出现在任何按规模排序的排名顶部。无需知道具体哪一列出错，
#    申报本身就能交叉校验：价值除以股份数得到价格，而价格有合理范围。
# 3. 说明筛查移除了什么。报告申报数量以及被剔除的总价值占比，才能让筛查区别于悄无声息地删除数据。
# 4. 申报编号不是时间戳。它的开头部分标识提交申报的代理机构，因此按它排序是在给代理机构排序。应使用申报日期。
# 5. 持有范围和持仓规模衡量机构兴趣的不同方面，排名也不同。持有范围是拥挤度代理指标；它对 100 美元和 10 亿美元的持仓
#    赋予相同权重，因此在据此行动前需要考虑这一局限。
# 6. 采信图的边之前，先报告其密度。对于被大型管理机构广泛持有的证券，任意两只之间都有数百家共同持有人，因此任何整齐的
#    阈值都会连上所有节点，按持有范围归一化后也会饱和。此时边集描述的是指数成分关系。要修正它，应考虑构图所用的数据子集，
#    而不是调整阈值。
