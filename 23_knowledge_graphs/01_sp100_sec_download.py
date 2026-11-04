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
# <a id="sp-100-sec-filings-data-overview"></a>
#
# # S&P 100 SEC 申报文件：数据概览
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker image**: `ml4t`
#
# 本 Notebook 加载预先下载的 S&P 100 公司 10-K 和 8-K 申报文件，并预览知识图谱
# 构建流程使用的数据。
#
# **学习目标**：
# - 了解用于知识图谱构建的 SEC 申报文件数据规模和结构。
# - 检查文本摘录质量（供应商提及、事件描述）。
# - 核验数据在不同公司和年份中的覆盖情况。
#
# **书中对应内容**：第 23 章第 23.2 节（构建金融知识图谱）
#
# **数据下载**：申报文件数据通过统一的 SEC 下载脚本获取：
# ```bash
# uv run python data/equities/fundamentals/filings_download.py --form 10-K --universe sp100 --years 2020-2025
# uv run python data/equities/fundamentals/filings_download.py --form 8-K --universe sp100 --years 2020-2025
# ```
# SEC EDGAR 数据获取的详情见第 4 章。
#
# **前置条件**：运行上方 SEC 申报文件下载脚本，或使用数据包中准备好的 Parquet
# 数据文件（本 Notebook 通过 `load_sec_filings` 加载）。

# %%
"""预览知识图谱流程使用的 S&P 100 SEC 申报文件。"""

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import ListedColormap

from data import load_sec_filings
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
MAX_DISPLAY = 10

# %% [markdown]
# <a id="input-contract"></a>
#
# ### 输入约定
#
# 准备好的 Parquet 文件必须保留所需申报文件模式、唯一的 symbol-accession 键、一致的
# 表格类型标签，以及准确的文本长度元数据。


# %%
def validate_filings(filings: pl.DataFrame, expected_form: str) -> None:
    """准备好的申报文件表若违反读取端约定，则报错。"""
    required = {
        "symbol",
        "cik",
        "form",
        "filing_date",
        "accession_no",
        "company_name",
        "year",
        "text",
        "text_length",
    }
    assert required <= set(filings.columns), f"Missing columns: {required - set(filings.columns)}"
    assert filings.filter(pl.any_horizontal(pl.col(list(required)).is_null())).is_empty()
    assert filings.select(pl.struct(["symbol", "accession_no"]).is_duplicated().sum()).item() == 0
    assert filings["form"].unique().to_list() == [expected_form]
    assert filings.filter(pl.col("year") != pl.col("filing_date").dt.year()).is_empty()
    assert filings.filter(pl.col("text").str.len_chars() != pl.col("text_length")).is_empty()


# %% [markdown]
# <a id="10-k-annual-reports"></a>
#
# ## 10-K 年度报告
#
# 年度报告包含供应商关系、风险因素和业务描述，可用于构建供应链知识图谱。

# %%
filings_10k = load_sec_filings("10-K", universe="sp100")
validate_filings(filings_10k, "10-K")

print(f"10-K filings: {len(filings_10k):,}")
print(f"Companies: {filings_10k['symbol'].n_unique()}")
if "year" in filings_10k.columns:
    print(f"Year range: {filings_10k['year'].min()}-{filings_10k['year'].max()}")
print(f"Total text: {filings_10k['text_length'].sum():,} chars")
print(f"Avg text per filing: {filings_10k['text_length'].mean():,.0f} chars")

# %%
filings_10k.select(pl.exclude("text")).head(MAX_DISPLAY)

# %% [markdown]
# <a id="8-k-event-filings"></a>
#
# ## 8-K 事件申报文件
#
# 当前报告包含离散的公司事件（并购、领导层变动、重要协议），可用于构建时序知识图谱。

# %%
filings_8k = load_sec_filings("8-K", universe="sp100")
validate_filings(filings_8k, "8-K")

print(f"8-K filings: {len(filings_8k):,}")
print(f"Companies: {filings_8k['symbol'].n_unique()}")
print(f"Avg text: {filings_8k['text_length'].mean():,.0f} chars")

filings_8k.select(pl.exclude("text")).head(MAX_DISPLAY)

# %% [markdown]
# <a id="coverage-matrix"></a>
#
# ## 覆盖矩阵
#
# 哪些公司在哪些年份提交了 10-K？

# %%
if "year" in filings_10k.columns:
    coverage = (
        filings_10k.group_by("year")
        .agg(pl.col("symbol").n_unique().alias("companies"), pl.len().alias("filings"))
        .sort("year")
    )

# %% [markdown]
# <a id="filing-coverage"></a>
#
# ### 申报文件覆盖情况
#
# 每个公司—年份组合对应一个单元格。以下两项决定图表是否可读，而本 Notebook 在
# 本次修正前两项都处理错误。
#
# **各列必须按年份排序。** `pivot(on="year")` 按年份在数据框中出现的顺序生成列；
# 而经过 `unique()` 后，这一顺序可能是任意的。本例中实际顺序为 2022、2024、2025、
# 2020、2023、2021，但坐标轴标签使用了排序后的年份列表。结果热力图的每一列都标错
# 年份，而有缺漏的一家公司也看起来缺失了错误年份。
#
# **各行须排序，以便看出数据缺漏。** 面板几乎完整，因此按字母顺序排列的 600 多个
# 单元中少量空值会散落在图上，很难发现。按覆盖率排序可以将数据不完整的公司置于
# 图表顶部，方便阅读。

# %%
if "year" in filings_10k.columns:
    years = sorted(filings_10k["year"].unique().to_list())
    presence_df = (
        filings_10k.select("symbol", "year")
        .unique()
        .with_columns(pl.lit(1).alias("present"))
        .pivot(index="symbol", on="year", values="present")
        .fill_null(0)
        # 列顺序来自数据透视操作，而非原始数据，因此需明确指定年份列名。
        .select("symbol", *[str(year) for year in years])
        .with_columns(pl.sum_horizontal([str(year) for year in years]).alias("years_present"))
        .sort(["years_present", "symbol"])
    )
    symbols = presence_df["symbol"].to_list()
    presence = presence_df.select([str(year) for year in years]).to_numpy()
    missing_company_years = int(presence.size - presence.sum())
    incomplete = presence_df.filter(pl.col("years_present") < len(years))
    print(f"Panel: {len(symbols)} companies x {len(years)} years = {presence.size} cells")
    print(f"Missing company-years: {missing_company_years}")
    print(f"Companies with a gap: {dict(incomplete.select('symbol', 'years_present').iter_rows())}")

    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"], constrained_layout=True)
    coverage_cmap = ListedColormap([COLORS["silver_muted"], COLORS["blue"]])
    ax.imshow(presence, aspect="auto", cmap=coverage_cmap, interpolation="nearest")
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years)
    y_positions = list(range(0, len(symbols), 10))
    ax.set_yticks(y_positions)
    ax.set_yticklabels([symbols[i] for i in y_positions], fontsize=7)
    ax.set_xlabel("Filing year")
    ax.set_ylabel("S&P 100 company, fewest filing years first")
    add_message_title(
        ax,
        "10-K coverage by company and year",
        subtitle="Dark cells are present; companies sorted by how many years they cover",
    )
    show_with_alt(
        fig,
        "A tall two-colour grid, one row per S&P 100 company and one column per filing year "
        "from 2020 to 2025, with dark cells marking a filing present. Almost the entire "
        "panel is dark. The rows are ordered by how many years each company covers, so the "
        "only visible light cells are in the first row at the top, where a single company "
        "is missing every year but the last.",
    )

# %% [markdown]
# 空单元格表示覆盖缺失，但不能据此判断原因。公司可能因较晚加入指数、申报主体标识
# 发生变化或下载遗漏而缺失，面板无法区分这些情况。下游分析应保留缺口，而非臆造一份
# 申报文件填补。

# %% [markdown]
# <a id="text-length-distribution"></a>
#
# ## 文本长度分布
#
# 比较 10-K 和 8-K 申报文件摘录长度。10-K 包含较长的叙述章节（供应商提及、风险因素），
# 而 8-K 是较短的事件披露文件。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
bins = np.linspace(
    0, max(filings_10k["text_length"].max(), filings_8k["text_length"].max()) + 500, 40
)
ax.hist(
    filings_10k["text_length"].to_numpy(),
    bins=bins,
    alpha=0.7,
    label=f"10-K ({len(filings_10k):,} filings)",
    color=COLORS["blue"],
)
ax.hist(
    filings_8k["text_length"].to_numpy(),
    bins=bins,
    alpha=0.7,
    label=f"8-K ({len(filings_8k):,} filings)",
    color=COLORS["amber"],
)
ax.set_xlabel("Text Length (characters)")
ax.set_ylabel("Number of Filings")
modal_10k_length = int(filings_10k["text_length"].mode()[0])
add_message_title(
    ax,
    "Excerpt length by filing form",
    subtitle="Counts of filings per length bin; both forms on one axis",
)
ax.legend()
show_with_alt(
    fig,
    "Two overlaid histograms of extracted text length in characters. The 10-K series is "
    "concentrated in one tall spike well to the right, with a smaller spike beyond it and "
    "almost nothing elsewhere. The 8-K series sits entirely to the left of the 10-K spike, "
    "spread across a range of shorter lengths rather than concentrated at one value.",
)

# %% [markdown]
# 10-K 长度峰值来自下载脚本使用的固定摘录窗口，而非年度报告本身的属性；第 22 章的
# `01_sec_filing_pipeline` 会对此进行分析。8-K 长度分布较宽，是因为事件披露长度
# 各不相同，且 8-K 的截取规则保留开篇，而非固定长度窗口。
#
# 因此，长度用于诊断抽取过程，而非衡量申报文件的信息量；两种表格类型的文本长度
# 也不可直接比较。

# %% [markdown]
# <a id="text-quality-check"></a>
#
# ## 文本质量检查
#
# 预览文本摘录，以确认供应商提及内容的抽取有效。

# %%
sample = filings_10k.filter(pl.col("text_length") > 5000).head(3)
for row in sample.iter_rows(named=True):
    print(f"\n{'=' * 60}")
    print(f"{row['symbol']} ({row.get('year', 'N/A')}): {row['text_length']:,} chars")
    print(row["text"][:500] + "...")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. 10-K 申报文件提供结构化年度叙述；供应商提及和风险因素是构建供应链知识图谱的
#    主要输入。
# 2. 8-K 申报文件记录离散事件；并购、领导层变动和重要协议为时序边提供内容。
# 3. 数据覆盖范围几乎完整，但仍有缺口；应明确保留这些缺口，而非臆造数据填补。
# 4. 固定摘录窗口使文本长度成为流程诊断指标，而非衡量申报文件信息量的直接指标。
# 5. 数据透视产生的列顺序由输入数据决定。若使用另一个排序列表为列添加标签，则会
#    将每一列标错，而且热力图不会显示这个错误；应在选取数据列时同时指定名称。
#
# **下一步**：[`02_supply_chain_kg_construction`](02_supply_chain_kg_construction.ipynb) 使用
# 本地 LLM 从这些申报文件中抽取供应链关系。

# %%
completion_record = {
    "filings_10k": filings_10k.height,
    "filings_8k": filings_8k.height,
    "companies_10k": filings_10k["symbol"].n_unique(),
    "companies_8k": filings_8k["symbol"].n_unique(),
    "year_min": filings_10k["year"].min(),
    "year_max": filings_10k["year"].max(),
    "missing_company_years": missing_company_years,
    "modal_10k_text_length": modal_10k_length,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
