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
# # SEC XBRL 基本面数据
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
#
# 本 Notebook 分析标准下载器 `data/equities/fundamentals/xbrl_download.py` 从 SEC EDGAR
# XBRL Frames API 获取的季度基本面数据，供下游第 6 章的因子工程使用。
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
# ## Point-in-Time（PIT）正确性
#
# **关键要求**：用于回测的基本面数据必须只反映每个历史日期当时可用的信息。使用 fiscal
# quarter end 会造成 look-ahead bias，因为申报要到 30-60 天后才发布。
#
# 下载器把 SEC Submissions API 中的 **filing date** 连接到 XBRL frame，使每行同时包含
# `fiscal_quarter_end`（valid time）和 `announcement_date`（knowledge time）：
#
# | 日期类型 | 用途 |
# |-----------|-------|
# | `fiscal_quarter_end` | 数据描述的期间，例如 2024-03-31 |
# | `announcement_date` | SEC 申报提交日期，例如 2024-05-02 |
#
# 回测时，应把 `announcement_date` 作为数据开始可用的时间。
#
# ## 数据源
#
# 下载器使用两个免费的公开 SEC EDGAR API，无需供应商订阅：
#
# 1. **XBRL Frames API**：跨全部申报人的聚合财务数据：
#    `https://data.sec.gov/api/xbrl/frames/{taxonomy}/{concept}/{unit}/{period}.json`
#
#    **CY 与 FY Frame**：API 使用 **CY**（calendar year）季度，而不是 fiscal year。
#    这是有意设计：CY frame 提供横截面快照，使所有公司报告同一日历期间，便于同口径比较。
#    非自然财年公司，例如 6 月 30 日年结的 MSFT，其数据会映射到适当的 CY 季度。
#
# 2. **Submissions API**：按公司获取申报 metadata。首次获取后按 CIK 缓存，重复运行不会再次
#    请求该 endpoint：
#    `https://data.sec.gov/submissions/CIK{cik}.json`
#
# ## 下载器
#
# ```bash
# # 20 只美国大盘股 × 2022-2024 × 11 个标准 concept，约 2-3 分钟
# uv run python data/equities/fundamentals/xbrl_download.py
#
# # 自定义年份范围或 CIK 列表
# uv run python data/equities/fundamentals/xbrl_download.py --years 2020,2021,2022,2023,2024
# uv run python data/equities/fundamentals/xbrl_download.py --ciks 320193
# ```
#
# 如果 parquet 缺失，loader 会抛出 `DataNotFoundError` 并给出准确命令，Notebook 内没有
# 隐藏 HTTP 请求。
#
# ## 交叉参考
#
# - **相关内容**：`02_sec_filing_explorer.py`，单公司 SEC 申报
# - **下游**：第 8 章 `04_fundamentals_macro_calendar.py`，因子工程

# %%
"""检查 XBRL downloader 输出的季度基本面面板和双时间字段。"""

import plotly.graph_objects as go
import polars as pl

from data import load_sec_xbrl_fundamentals
from utils.style import COLORS

# %% tags=["parameters"]
# 默认参数；CI 可由 Papermill 覆盖。
MAX_SYMBOLS = 0  # 0 表示全部标的

# %% [markdown]
# ## 1. 加载基本面面板
#
# 标准下载器默认提供 20 只美国大盘股在 2022-2024 年间的 11 个标准 us-gaap concept。
# 这里加载完整面板并检查 schema。

# %%
fundamentals = load_sec_xbrl_fundamentals()

print(f"Rows:     {len(fundamentals):,}")
print(f"CIKs:     {fundamentals.select('cik').n_unique()}")
print(f"Symbols:  {fundamentals.select('symbol').n_unique()}")
print(f"Quarters: {fundamentals.select('fiscal_quarter_end').n_unique()}")
print(f"Columns:  {fundamentals.columns}")

# %% [markdown]
# 资产负债表字段示例。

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
# 利润表与现金流字段示例，共 8 行。这里的 `revenues` 较稀疏，因为 Apple 和其他几家
# 大型申报人使用 ASC-606 之后的 concept：
# `RevenueFromContractWithCustomerExcludingAssessedTax`。标准下载器将其读入独立列，
# 而不是填充到 `revenues` 中。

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
# ## 2. 数据覆盖率
#
# 并非每家公司每季度都报告每个 concept。银行和一些采用 ASC-606 之后标准的申报人，
# 例如 AAPL、MSFT，会使用 `RevenueFromContractWithCustomerExcludingAssessedTax` 等其他
# concept 报告收入，而不是 `Revenues`。下游使用这些数据前，应先将覆盖率可视化，了解
# 数据缺口。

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

symbols = coverage_pivot["symbol"].to_list()
quarters = sorted([c for c in coverage_pivot.columns if c != "symbol"])

matrix = []
for symbol in symbols:
    row = coverage_pivot.filter(pl.col("symbol") == symbol)
    values = [int(row[q].item()) if q in row.columns else 0 for q in quarters]
    matrix.append(values)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=matrix,
        x=quarters,
        y=symbols,
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        showscale=False,
        text=[[str(v) if v > 0 else "" for v in row] for row in matrix],
        texttemplate="%{text}",
        textfont={"size": 10},
    )
)
fig.update_layout(
    title="Assets Reported by Company and Quarter",
    xaxis_title="Quarter",
    yaxis_title="Symbol",
    height=600,
    width=800,
    template="plotly_white",
)
fig.show()

total_cells = len(symbols) * len(quarters)
filled_cells = sum(sum(row) for row in matrix)
print(f"`assets` coverage: {filled_cells}/{total_cells} ({100 * filled_cells / total_cells:.1f}%)")

# %% [markdown]
# ## 3. 申报时滞（Filing Lag）
#
# `fiscal_quarter_end` 与 `announcement_date` 之间的时间差，是公司基本面数据尚未被市场
# 知晓的窗口，对任何 PIT 回测都十分关键。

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
# 申报时滞中位数约为 30 天，符合典型 10-Q 的时点。较高均值和长尾来自修订或重述申报：
# XBRL Frames API 可能返回重述申报而不是原始申报的 accession number。对 PIT 回测而言，
# 这是一种保守处理，因为数据会比实际更晚出现。

# %% [markdown]
# ## 4. 双时间查询模式
#
# 面板含两个时间维度：
# - `fiscal_quarter_end`：数据描述的期间，即 valid time；
# - `announcement_date`：SEC 申报提交时间，即 knowledge time。
#
# 回测时使用 `announcement_date` 避免 lookahead bias。**as-of query** 只返回给定日期当时
# 已经公开的数据。


# %%
def query_fundamentals_as_of(df: pl.DataFrame, as_of_date: str) -> pl.DataFrame:
    """按代表 announcement_date 返回指定日期前最新的一行。"""
    query_date = pl.lit(as_of_date).str.to_date()
    return (
        df.filter(pl.col("announcement_date") <= query_date)
        .sort(["symbol", "announcement_date"])
        .group_by("symbol")
        .last()
    )


# %% [markdown]
# ### 对比：按 announcement date 与 quarter end 查询

# %%
as_of_date = "2023-06-30"
print(f"As of {as_of_date}, the latest quarter known to the market for each symbol:")

# %% [markdown]
# **正确做法**：筛选 `announcement_date <= as_of`。

# %%
known_correct = query_fundamentals_as_of(fundamentals, as_of_date)
cols = [
    c
    for c in ["symbol", "fiscal_quarter_end", "announcement_date", "netincomeloss"]
    if c in known_correct.columns
]
known_correct.select(cols).head(5)

# %% [markdown]
# 明显带 lookahead 的写法：只筛选 `fiscal_quarter_end <= as_of`。它可能纳入当时尚未提交的
# 季度数据。

# %%
query_date = pl.lit(as_of_date).str.to_date()
known_wrong = (
    fundamentals.filter(pl.col("fiscal_quarter_end") <= query_date)
    .sort(["symbol", "fiscal_quarter_end"])
    .group_by("symbol")
    .last()
)
known_wrong.select(cols).head(5)

# %% [markdown]
# 比较两种查询选中的 quarter。差异行表示只按 quarter end 会选到更近的会计期间；
# 是否“实际可得”仍取决于 fact-level filing history。

# %%
correct_dates = known_correct.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "correct_qtr"}
)
wrong_dates = known_wrong.select(["symbol", "fiscal_quarter_end"]).rename(
    {"fiscal_quarter_end": "wrong_qtr"}
)
mismatches = correct_dates.join(wrong_dates, on="symbol").filter(
    pl.col("correct_qtr") != pl.col("wrong_qtr")
)
print(f"{len(mismatches)} symbols where lookahead bias would change the chosen quarter:")
mismatches

# %% [markdown]
# ## 小结
#
# 1. SEC XBRL Frames API 足以在没有供应商订阅的情况下构建横截面基本面面板。默认下载器
#    输出覆盖 20 只美国大盘股 × 49 个季度 × 11 个 us-gaap concept；本快照含 240 行。
# 2. 覆盖率取决于 concept。在该股票池的 company × quarter 单元中，`assets` 的报告覆盖率为
#    92.3%；AAPL、MSFT 和银行的 `revenues` 较稀疏，因为它们使用 ASC-606 之后的 concept。
# 3. Filing-lag 统计显示两种状态：申报日期中位数约在 fiscal quarter end 后 33 天，符合典型
#    10-Q 时点；但上四分位数从 395 天开始，最大值达到 781 天。这一长尾主要由 XBRL Frames
#    API 返回的修订或重述申报造成。
# 4. 回测必须始终按 `announcement_date` 筛选。在这个 20-symbol 面板中，如果截至
#    2023-06-30 按 `fiscal_quarter_end` 查询，会对 20 个 symbol 中的 11 个产生 lookahead bias，
#    因为使用了直到 2023 年 8 月才实际提交的 2023 年第二季度基本面数据。
# 5. 下载器与 loader 是生产接口；本 Notebook 是 sanity-check + bitemporal-query 模板，供
#    下游第 8 章特征工程 Notebook 使用。
