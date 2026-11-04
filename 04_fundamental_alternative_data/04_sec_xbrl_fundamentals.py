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
# <a id="sec-xbrl-fundamentals"></a>
#
# # SEC XBRL 基本面数据
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
#
# **对应章节**：第 4.1 节（时点数据管线）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 每项基本面数值都对应两个日期：它所描述的报告期，以及载有该数值的申报文件到达 SEC 的日期。在这两个日期之间，市场
# 无法获知该数值。因此，若回测按报告期末关联基本面数据，就会使用当时尚不可得的信息；这种错误在结果中并不明显，只会
# 让策略看起来比实际表现更好。
#
# 本 Notebook 读取 `data/equities/fundamentals/xbrl_download.py` 根据 SEC 的 XBRL Frames API 整理出的季度面板，衡量这两个
# 日期之间的实际间隔，并构建能够遵守这一时差的查询。第 8 章会将该面板转化为特征。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 读取同时包含数值所描述期间及该行每项数值公开日期的季度基本面面板；
# - 衡量面板中各报告概念覆盖了多少公司和季度，并说明概念缺失的原因；
# - 衡量财政季度末到对应行公开日期之间的延迟，并说明仅使用 Frames 数据源的面板为何不具备时点正确性；
# - 编写 as-of 查询，按申报日期筛选、按报告期排序，只返回指定日期前已公开的信息；
# - 展示同一查询改按报告期筛选时的结果，并统计两种结果不同的公司数量。
#
# <a id="why-direct-api-vs-edgartools"></a>
#
# ## 为什么直接使用 API，而不是 edgartools？
#
# `02_sec_filing_explorer.py` 演示如何使用 edgartools 进行 **单公司分析**：检查申报、
# 抽取财务报表并解析 13F 持仓。edgartools 很适合深入研究特定公司。
#
# 本 Notebook 采用另一种方法：使用 SEC XBRL Frames API **批量获取数据**。该 API 可在
# 单次请求中提供全部申报人的聚合数据，更适合构建横截面基本面数据集。
#
# | 用途 | 最佳工具 |
# |----------|-----------|
# | 分析单家公司申报 | `02_sec_filing_explorer.py` |
# | 为 20 只以上股票构建因子数据集 | 本 Notebook（XBRL Frames API） |
# | 解析复杂申报文档 | `02_sec_filing_explorer.py` |
# | 获取全市场季度聚合数据 | 本 Notebook（XBRL Frames API） |
#
# <a id="point-in-time-pit-correctness"></a>
#
# ## 时点正确性（PIT）
#
# **关键要求**：用于回测的基本面数据必须只反映每个历史日期当时可用的信息。使用财政季度末作为可用日期会造成前视偏差，
# 因为申报要到 30–60 天后才发布。
#
# 下载器将 SEC Submissions API 中的申报日期连接到 XBRL frame，使每行同时包含
# `fiscal_quarter_end`（有效时间）和 `announcement_date`（知识时间）：
#
# | 日期类型 | 用途 |
# |-----------|-------|
# | `fiscal_quarter_end` | 数据描述的期间，例如 2024-03-31 |
# | `announcement_date` | SEC 申报提交日期，例如 2024-05-02 |
#
# 回测时，应把 `announcement_date` 作为数据开始可用的时间。
#
# 一行数据由多次 Frames 调用填充，其中的事实可能来自不同申报文件，因此 `announcement_date` 是该行所含**最后一项**
# 事实的申报日期，也就是行内全部信息都已公开的日期。若将该行日期设得更早，就会让回测使用当时尚不存在的数值。
#
# <a id="data-sources"></a>
#
# ## 数据来源
#
# 下载器使用两个免费的公开 SEC EDGAR API，无需供应商订阅：
#
# 1. **XBRL Frames API**：跨全部申报人的聚合财务数据：
#    `https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json`
#
#    **CY 与 FY Frame**：API 使用 **CY**（日历年）季度，而不是财年。
#    这是有意设计：CY frame 提供横截面快照，使所有公司报告同一日历期间，便于同口径比较。
#    非日历年结算的公司，例如 6 月 30 日年结的 MSFT，其数据会映射到适当的 CY 季度。
#
# 2. **Submissions API**：按公司获取申报元数据。首次获取后按 CIK 缓存，重复运行不会再次
#    请求该接口：
#    `https://data.sec.gov/submissions/CIK{cik}.json`
#
# <a id="downloader"></a>
#
# ## 下载器
#
# ```bash
# # 20 只美国大盘股 × 2022-2024 × 11 个标准概念，约 2-3 分钟
# uv run python data/equities/fundamentals/xbrl_download.py
#
# # 自定义年份范围或 CIK 列表
# uv run python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024
# uv run python data/equities/fundamentals/xbrl_download.py --ciks 320193
# ```
#
# 如果 Parquet 文件缺失，加载器会抛出 `DataNotFoundError` 并给出准确命令；Notebook 内没有
# 隐藏 HTTP 请求。
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **相关内容**：[`02_sec_filing_explorer`](02_sec_filing_explorer.ipynb)（单家公司 SEC 申报）
# - **下游内容**：`08_financial_features/04_fundamentals_macro_calendar.py`（因子工程）

# %%
"""检查 XBRL downloader 输出的季度基本面面板和双时间字段。"""

import plotly.graph_objects as go
import polars as pl

from data import load_sec_xbrl_fundamentals

# 导入 utils.style 会注册并启用 ML4T Plotly 模板。
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 第 4 部分的 as-of 演示需要指定一个模拟日期，面板日期范围内的任一天都可以。选择季度末后不久的日期，可以最明显地看出
# 遵守和不遵守申报日期的查询之间的差异，因为此时最近一个季度已经结束，但申报尚未提交。

# %% tags=["parameters"]
AS_OF_DATE = "2023-06-30"  # 第 4 部分查询所用的模拟日期。

# %% [markdown]
# <a id="1-load-the-fundamentals-panel"></a>
#
# ## 1. 加载基本面面板
#
# 下载器默认提供 20 只美国大盘股和 11 个标准 us-gaap 概念。每行对应一家公司在一个财政季度的记录，包含期间末、申报日期、
# 来源申报的 accession number，以及该公司在该期间报告的概念。

# %%
fundamentals = load_sec_xbrl_fundamentals()

print(f"Rows:                 {len(fundamentals):,}")
print(f"Companies:            {fundamentals['cik'].n_unique()}")
print(f"Distinct period ends: {fundamentals['fiscal_quarter_end'].n_unique()}")
print(f"Earliest period end:  {fundamentals['fiscal_quarter_end'].min()}")
print(f"Latest period end:    {fundamentals['fiscal_quarter_end'].max()}")
print(f"Columns:              {fundamentals.columns}")

# %% [markdown]
# <a id="what-the-panel-holds"></a>
#
# ### 面板包含哪些内容
#
# 查看同一批行的两个视图即可了解面板结构：一个展示资产负债表概念，另一个展示利润表和现金流量概念。两者都同时列出
# `announcement_date` 和 `fiscal_quarter_end`，因为本 Notebook 后续关注的都是这两个日期之间的间隔。

# %%
balance_cols = [
    c
    for c in [
        "symbol",
        "entity_name",
        "fiscal_quarter_end",
        "announcement_date",
        "assets",
        "liabilities",
        "stockholdersequity",
    ]
    if c in fundamentals.columns
]
fundamentals.select(balance_cols).head(8)

# %% [markdown]
# `revenues` 较为稀疏，原因是分类体系发生变化，而非数据缺失。自 2018 年起，大多数申报人开始遵循会计准则编纂专题 606；
# 该准则用标明收入来源的概念取代了通用收入概念，大型申报人现在会将主营收入标记为
# `RevenueFromContractWithCustomerExcludingAssessedTax`。下载器将该概念保存在独立列中，不与 `revenues` 合并，因此此处
# 的 null 表示“按另一概念报告”，而不是“没有报告”。

# %%
flow_cols = [
    c
    for c in [
        "symbol",
        "fiscal_quarter_end",
        "announcement_date",
        "revenues",
        "netincomeloss",
        "netcashprovidedbyusedinoperatingactivities",
    ]
    if c in fundamentals.columns
]
fundamentals.select(flow_cols).head(8)

# %% [markdown]
# <a id="2-coverage"></a>
#
# ## 2. 覆盖情况
#
# 对面板进行计算前，应先了解其中哪些单元格实际有值。某个概念在一家公司某季度缺失，会产生特征需要处理的 null；若整个
# 行业都缺少该概念，则说明该行业采用了不同的标记方式，再多插补也无法补回。下方网格统计每家公司每个日历季度中包含
# `assets` 的行数。

# %%
coverage_df = (
    fundamentals.with_columns(
        (
            pl.col("fiscal_quarter_end").dt.year().cast(pl.Utf8)
            + "Q"
            + ((pl.col("fiscal_quarter_end").dt.month() - 1) // 3 + 1).cast(pl.Utf8)
        ).alias("quarter")
    )
    .group_by(["symbol", "quarter"])
    .agg(
        pl.col("assets").is_not_null().sum().alias("assets_available"),
    )
)

coverage_pivot = coverage_df.pivot(
    on="quarter", index="symbol", values="assets_available"
).fill_null(0)

quarters = sorted(c for c in coverage_pivot.columns if c != "symbol")
coverage_pivot = coverage_pivot.sort("symbol")
symbols = coverage_pivot["symbol"].to_list()
matrix = coverage_pivot.select(quarters).to_numpy().astype(int)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=matrix,
        x=quarters,
        y=symbols,
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        showscale=False,
        text=[[str(v) if v > 0 else "" for v in row] for row in matrix.tolist()],
        texttemplate="%{text}",
        textfont={"size": 10},
    )
)
fig.update_layout(
    title="Total assets are reported in nearly every company-quarter",
    xaxis_title="Calendar quarter",
    yaxis_title="Symbol",
    height=600,
    width=800,
)
show_plotly_with_alt(
    fig,
    "Heatmap of company against calendar quarter, shaded where total assets were reported and annotated with the number of filings in each cell. Almost every cell is filled, with a scattering of blanks and a few cells holding two filings.",
)

# 该网格按日历季度为键；采用 52/53 周财年的申报人可能在同一日历季度内结束两个财政期间（AAPL 和 AMD 在 2023Q3 都出现
# 这种情况），因此对应单元格的“2”表示两个不同期间，而非同一期间的两个版本。这意味着该单元格覆盖更密集，并非重复报告。
total_cells = matrix.size
filled_cells = int((matrix > 0).sum())
print(f"Company-quarter cells: {total_cells}")
print(f"Cells reporting total assets: {filled_cells} ({filled_cells / total_cells:.1%})")

# %% [markdown]
# <a id="3-how-stale-a-frames-panel-is"></a>
#
# ## 3. Frames 面板的数据有多滞后
#
# 期间末到对应行公开日期之间的间隔，决定回测使用基本面数据前必须滞后的时间。若面板直接由原始申报文件构建，该间隔应
# 符合法定申报窗口——大型申报人的 10-Q 为 40 天。此面板并非由原始申报文件构建，下方测量结果展示了这样做的代价。

# %%
filing_lag = (
    fundamentals.filter(pl.col("announcement_date").is_not_null())
    .with_columns(
        (pl.col("announcement_date") - pl.col("fiscal_quarter_end"))
        .dt.total_days()
        .alias("lag_days")
    )
    .select(["symbol", "fiscal_quarter_end", "lag_days"])
)

filing_lag.select("lag_days").describe()

# %% [markdown]
# 没有一行处于法定申报窗口内。这里的最小滞后超过一年；大型申报人的 10-Q 本应在季度末后 40 天内提交。
#
# 这不是申报延迟，而是 Frames API 的返回方式。Frames 对每个期间返回其*最新*申报中的事实；此处每个季度至少有一个概念
#（通常是利润表）后来在一年后的比较报表中重新申报。该行采用的是重述后的数值，因此只有在比较报表提交后，这行数据才
# 公开。用最后一份相关申报的日期标记该行才是正确做法；若用最早日期，就会把重述后的数值错误地放到原始日期下，这正是
# 本章图 4.1 展示的前视偏差。
#
# 这具体展示了本章对 Frames 的判断：它适合制作横截面快照和原型，本身并不具备时点正确性。若要回答“某日当时已知什么”，
# 就必须从申报级记录重建面板，让每项事实保留其数值和首次报告该事实的申报日期。直方图展示了这种代价的分布形态：数据
# 集中在一段很晚的时间，而不是围绕法定窗口形成带尾部的分布。

# %%
lags = filing_lag["lag_days"].to_list()
median_lag = filing_lag["lag_days"].median()

fig = go.Figure(
    data=go.Histogram(
        x=lags,
        xbins={"start": 0, "end": 1200, "size": 25},
        marker_color=COLORS["blue"],
    )
)
fig.add_vline(
    x=median_lag,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"median {median_lag:.0f}d",
    annotation_position="top",
    annotation_font_color=COLORS["amber"],
)
fig.update_layout(
    title="Days from fiscal quarter end to the date the row became public",
    xaxis_title="Filing lag (days between fiscal-quarter end and announcement)",
    yaxis_title="Company-quarters",
    height=420,
    width=800,
)
show_plotly_with_alt(
    fig,
    "Histogram of the number of days between a fiscal quarter end and the date every value in its row was public, with a dashed rule at the median. Nothing falls inside the first year; the mass sits in a cluster a little past one year, with a thinner spread running out beyond three.",
)

# %% [markdown]
# <a id="4-querying-two-time-dimensions-at-once"></a>
#
# ## 4. 同时查询两个时间维度
#
# 同时包含两个日期的面板具有**双时态**属性：每行有一个*有效时间*，表示事实所描述的期间；还有一个*知识时间*，表示事实
# 公开的日期。这里两者分别是 `fiscal_quarter_end` 和 `announcement_date`。
#
# 两个时间维度决定不同事项；as-of 查询正确与否，关键在于将它们分开处理。知识时间决定**可用性**：只有模拟日期当时市场
# 已经知道的信息才能使用。有效时间决定**新近性**：在符合条件的行中，应使用描述最近期间的那一行。
#
# 混用两者会在两个方向上出错。按有效时间筛选，会纳入已经结束但尚未提交的季度，这是典型的前视偏差。按知识时间排序，
# 会返回最近*公布*的行，而不是最近的*季度*；因此，若一个季度的日期由较晚提交的比较报表确定，查询结果就会沿财务时间
# 倒退。第 3 部分表明，这在本面板中是每一行都会遇到的问题，而非个别例外。应按 `announcement_date` 筛选，再按
# `fiscal_quarter_end` 排序。


# %%
def query_fundamentals_as_of(df: pl.DataFrame, as_of_date: str) -> pl.DataFrame:
    """返回截至指定日期已知的最新基本面数据（符合时点要求）。

    可用性由 `announcement_date` 决定（市场当时已知什么）；新近性由
    `fiscal_quarter_end` 决定（该事实描述哪个期间）。
    """
    query_date = pl.lit(as_of_date).str.to_date()
    return (
        df.filter(pl.col("announcement_date") <= query_date)
        # 面板每家公司每季度只有一行，因此这次排序可以确定地选择一行，而不会在多个版本之间打破平局。Frames 面板只保留每个
        # 期间最新申报的数值，无法还原重述前的版本；如需重建早期版本，必须使用 companyfacts API，它会返回每项事实的全部
        # 申报记录。
        .sort(["symbol", "fiscal_quarter_end", "announcement_date"])
        .group_by("symbol", maintain_order=True)
        .last()
    )


# %% [markdown]
# 没有 `announcement_date` 的行没有知识时间，因此无法证明其在模拟日期前已公开，筛选时会将其排除。这一处理是正确的，
# 但排除是静默发生的；依赖面板前应先说明它造成的覆盖损失。

# %%
n_null = fundamentals["announcement_date"].is_null().sum()
print(f"Rows with no announcement_date: {n_null} of {fundamentals.height}")
print(f"Share of the panel never admissible to an as-of query: {n_null / fundamentals.height:.1%}")


# %% [markdown]
# <a id="demonstration-correct-vs-incorrect-queries"></a>
#
# ### 示例：正确与错误的查询
#
# 下方两个查询都只处理包含知识时间的行。将比较限定在同一股票范围内，才能单独观察前视偏差：若正确查询排除
# `announcement_date` 为空的行，而前视查询保留它们，不匹配数量就会把覆盖缺口也混入结果。

# %%
pit_panel = fundamentals.filter(pl.col("announcement_date").is_not_null())
print(f"As of {AS_OF_DATE}, the latest quarter known to the market for each symbol:")

# %% [markdown]
# **正确做法**：筛选 `announcement_date <= as_of`。

# %%
known_correct = query_fundamentals_as_of(pit_panel, AS_OF_DATE)
cols = [
    c
    for c in ["symbol", "fiscal_quarter_end", "announcement_date", "netincomeloss"]
    if c in known_correct.columns
]
known_correct.select(cols).head(5)

# %% [markdown]
# 明显存在前视偏差的写法：只筛选 `fiscal_quarter_end <= as_of`。它可能纳入当时尚未提交的
# 季度数据。

# %%
query_date = pl.lit(AS_OF_DATE).str.to_date()
known_wrong = (
    pit_panel.filter(pl.col("fiscal_quarter_end") <= query_date)
    .sort(["symbol", "fiscal_quarter_end", "announcement_date"])
    .group_by("symbol", maintain_order=True)
    .last()
)
known_wrong.select(cols).head(5)

# %% [markdown]
# 对比两种查询后可以看出：对这里的每个标的，带前视偏差的方法都会使用比当时实际可得数据更新的季度。
#
# 合并必须从带偏差的查询结果开始，而不是从正确结果开始。某个标的在该日期可能没有任何符合条件的数据；若从正确结果执行
# 内连接，就会恰好丢掉这些标的——它们的偏差最大，因为错误查询为其选取了市场当时完全看不到的季度数据。将“没有符合条件
# 的季度”也计为不匹配，才能把这些标的保留在总数中。

# %%
correct_dates = known_correct.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "correct_qtr"}
)
wrong_dates = known_wrong.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "wrong_qtr"}
)
mismatches = wrong_dates.join(correct_dates, on="symbol", how="left").filter(
    pl.col("correct_qtr").is_null() | (pl.col("correct_qtr") != pl.col("wrong_qtr"))
)
n_nothing_known = mismatches.filter(pl.col("correct_qtr").is_null()).height
print(
    f"{len(mismatches)} of {wrong_dates.height} symbols where lookahead bias would change "
    f"the chosen quarter"
)
print(f"  of those, {n_nothing_known} had nothing admissible on this date at all")
mismatches

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 小结
#
# 1. SEC 的 XBRL Frames API 足以构建横截面基本面面板，无需供应商订阅。代价是面板遵循 SEC 的口径，而非供应商口径：
#    按日历季度组织，使用 us-gaap 概念名称，并且每条事实记录占一行。
# 2. 概念缺失通常源于标记方式不同，而非没有披露。部分申报人使用 ASC 606 生效后的收入概念标记主营收入，因此
#    `revenues` 会为空。将 null 视为缺口前，应先衡量各概念的覆盖率，并检查 null 的分布后再决定是否插补。
# 3. Frames 数据源构建的面板不具备时点正确性；测量结果也证实了这一点：这里没有一行位于法定申报窗口内，因为 Frames
#    返回每项事实的最新申报值，而且每个季度至少有一个概念在一年后被重新申报。Frames 适用于横截面快照和原型开发。若要
#    回答某个日期当时已知什么，就必须从申报级记录重建面板，使每项事实都保留其数值及首次报告该事实的申报日期。
# 4. as-of 查询按知识时间筛选，再按有效时间排序。按有效时间筛选会纳入尚未提交的季度，造成前视偏差。按知识时间排序则
#    会返回最近公布的行，而非最新季度；每当发生重述，结果都会沿财务时间倒退。上方比较统计了在一个日期上两种查询结果
#    不同的公司数量。
# 5. 知识时间可能缺失。没有申报日期的行无法证明当时已公开，因此 as-of 查询会将其丢弃；若面板未报告丢弃行数，这一过程
#    就是静默的。应明确报告缺口，避免之后把覆盖率下降误认为其他问题。
# 6. 下载器和加载器是生产接口。本 Notebook 用于检查面板是否可靠，并提供查询模板；特征工程在
#    `08_financial_features/04_fundamentals_macro_calendar.py` 中进行。
