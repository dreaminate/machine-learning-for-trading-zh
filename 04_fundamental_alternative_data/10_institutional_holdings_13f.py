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
# # SEC 13F 批量数据中的机构持仓
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.1 节的 SEC filing 概念
#
# ## 本节目的
#
# 本 notebook 从整体上处理 SEC 的季度 13F-HR 批量数据集：每季度约 80 MB，包含约
# 7,000 家机构管理人的约 300 万条持仓。Form 13F 要求持有超过 1 亿美元合资格证券的
# 投资管理人披露其股票持仓，因此，这一批量数据集是公开可得的最完整“smart money”
# 持仓横截面。
#
# 本 notebook 使用 `data/equities/positioning/13f_download.py --mode bulk` 生成的标准化
# 批量数据。下载器只解析一次 SEC zip 文件并写入规范化 Parquet；本节读取该文件，
# 完成聚合、排序和图结构构造。
#
# **重要说明**：13F 只报告股票持仓，不是总 AUM。提及这些数值时，应使用
# “reported 13F value”，而不是“AUM”。
#
# ## 学习目标
#
# 完成本节后，你将能够：
# - 加载某一季度全市场范围的 13F 持仓数据；
# - 按 reported 13F equity value 对管理人排序并提取其持仓；
# - 根据管理人持仓广度识别“拥挤”股票；
# - 为下游图分析（第 22/23 章）构造 manager → stock 二部图边和 stock-stock
#   共同持有边；
# - 理解季度批量数据集与按 CIK 实时监控之间的取舍。
#
# ## 前后衔接
#
# - **上游**：`data/equities/positioning/13f_download.py --mode bulk`
#   （SEC 季度数据集）；
# - **并行路径**：`data/equities/positioning/13f_download.py` 的默认 per-cik 模式，
#   用于指定机构名单的多季度历史，并供第 22/23 章使用；
# - **下游**：第 8 章 `institutional_flow_features.py`、第 22 章 Notebook 07、
#   第 23 章知识图谱 notebook。
#
# **数据源**：https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets

# %%
"""SEC 13F 批量数据中的机构持仓：分析头部管理人与持仓网络。"""

import plotly.express as px
import polars as pl

from data import load_13f_bulk_holdings
from utils.paths import get_output_dir

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数
QUARTER = "2024Q3"  # SEC filing window 标签；本例为 2024-09-01 至 2024-11-30
TOP_N = 500  # 按 reported 13F value 选取的头部管理人数
MIN_SHARED_MANAGERS = 5  # 共同持有边阈值
CO_OWNERSHIP_UNIVERSE = 500  # O(n²) 共同持有计算使用的股票数量上限

# %%
OUTPUT_DIR = get_output_dir(4, "sec_13f")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1. 加载 SEC 13F 批量持仓
#
# 下载器在 `$ML4T_DATA_PATH/equities/positioning/13f/bulk/<YYYYQN>/` 下为每个季度生成
# 一个 Parquet 文件。如果数据不存在，loader 会抛出 `DataNotFoundError`，并给出需要运行的
# 准确命令：
#
# ```bash
# python data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3
# ```
#
# canonical schema 与第 22/23 章使用的 per-cik 模式一致，因此两类来源可以复用相同的
# 下游代码：
#
# | 字段 | 含义 |
# |------|------|
# | `cik` | 补零后的申报人 CIK |
# | `accession_no` | SEC accession number，唯一标识该 filing |
# | `issuer` / `cusip` | 证券标识 |
# | `value_thousands` | 申报的美元价值，来自原始 13F XML 字段 |
# | `shares` | 申报的持股数量 |
# | `filing_date` | filing 提交到 EDGAR 的日期 |
# | `company_name` | 封面页披露的管理人名称 |

# %%
holdings = load_13f_bulk_holdings(QUARTER)
print(f"Loaded {len(holdings):,} holdings from {QUARTER}")
print(f"Managers (distinct CIK): {holdings['cik'].n_unique():,}")
print(f"Issuers (distinct CUSIP): {holdings['cusip'].n_unique():,}")
print(f"Filing window: {holdings['filing_date'].min()} → {holdings['filing_date'].max()}")

# %% [markdown]
# ## 2. 按 reported 13F value 识别头部管理人
#
# 同一 filing window 内，一个管理人可能出现多次。批量 zip 文件同时包含原始申报和
# 修订文件，有时还会跨越两个报告期，例如 9 月提交的 Q2 持仓与 11 月提交的 Q3 持仓。
# 本节对每位管理人、每个季度保留最新的 accession，确保每位申报人只统计一次。
#
# **注意**：这里使用的是 reported 13F equity value，不是总 AUM。管理人可能持有大量
# 不属于 13F 的资产，例如债券、私募股权等。

# %%
# 保留每位管理人在该窗口内的最新 filing；修订文件具有更晚的 accession。
latest_accessions = (
    holdings.select(["cik", "company_name", "accession_no", "filing_date"])
    .unique(subset=["cik", "accession_no"])
    .sort("accession_no", descending=True)
    .group_by("cik")
    .first()
)

# 按 filing 汇总 reported value
filings_aggregated = holdings.group_by("accession_no").agg(
    [
        pl.col("value_thousands").sum().alias("reported_13f_value"),
        pl.col("issuer").n_unique().alias("num_positions"),
    ]
)

manager_values = filings_aggregated.join(latest_accessions, on="accession_no", how="inner").sort(
    "reported_13f_value", descending=True
)

top_managers = manager_values.head(TOP_N)
total_13f_value = top_managers["reported_13f_value"].sum()

print(f"Combined reported 13F value across top {TOP_N} managers: ${total_13f_value / 1e12:.1f}T")
top_managers.head(20).select(
    pl.col("company_name"),
    (pl.col("reported_13f_value") / 1e9).round(1).alias("value_b_usd"),
    pl.col("num_positions"),
)

# %% [markdown]
# ## 3. 提取头部管理人的持仓
#
# 将持仓面板筛选为头部管理人的最新 filing，并附带 reported 13F value，以便下游聚合
# 在需要时按管理人规模加权。

# %%
top_accessions = set(top_managers["accession_no"].to_list())

top_holdings = holdings.filter(pl.col("accession_no").is_in(top_accessions)).join(
    top_managers.select(["accession_no", "company_name", "reported_13f_value"]),
    on="accession_no",
    how="left",
    suffix="_mgr",
)

print(f"Holdings for top {TOP_N} managers: {len(top_holdings):,} rows")
top_holdings.head(5)

# %% [markdown]
# ## 4. 持有最广泛的股票
#
# 哪些发行人出现在最多头部管理人的组合中？持仓广度是 crowding 的粗略代理变量；
# 在 risk-off 阶段，被许多机构管理人共同持有的股票可能面临同步抛售压力。

# %%
widely_held = (
    top_holdings.group_by(["issuer", "cusip"])
    .agg(
        [
            pl.col("company_name").n_unique().alias("num_managers"),
            pl.col("value_thousands").sum().alias("total_value"),
            pl.col("shares").sum().alias("total_shares"),
        ]
    )
    .sort("num_managers", descending=True)
)

widely_held.head(20)

# %% [markdown]
# 最大的汇总持仓，即对头部管理人的 reported value 求和：

# %%
widely_held.sort("total_value", descending=True).head(20).select(
    pl.col("issuer"),
    (pl.col("total_value") / 1e9).round(1).alias("value_b_usd"),
    pl.col("num_managers"),
)

# %%
fig = px.bar(
    widely_held.head(15).to_pandas(),
    x="issuer",
    y="total_value",
    color="num_managers",
    title=f"Top 15 Holdings Across {TOP_N} Largest Institutional Managers",
    labels={
        "total_value": "Total Value ($)",
        "issuer": "Company",
        "num_managers": "# Managers",
    },
    color_continuous_scale="Blues",
)
fig.update_layout(xaxis_tickangle=45, template="plotly_white")
fig.show()

# %% [markdown]
# ## 5. 为知识图谱构造持仓边
#
# 两类边将用于第 23 章的图模型：
#
# - **Manager → Stock（二部图）**：权重为持仓价值；
# - **Stock ↔ Stock（共同持有）**：权重为共同管理人交集，可用于在同类股票之间传播信号。

# %%
manager_stock_edges = (
    top_holdings.select(["company_name", "issuer", "cusip", "value_thousands"])
    .group_by(["company_name", "issuer", "cusip"])
    .agg(pl.col("value_thousands").sum().alias("position_value"))
)
print(f"Manager-Stock edges: {len(manager_stock_edges):,}")
manager_stock_edges.head(10)


# %%
def build_co_ownership_edges(
    holdings_panel: pl.DataFrame,
    min_shared: int = 3,
    universe_cap: int = 500,
) -> pl.DataFrame:
    """根据共同机构持有人构造 stock-stock 边。

    按独立管理人数量将股票池限制为 ``universe_cap`` 只，避免在完整横截面上产生
    O(n²) 规模膨胀。
    """
    stock_managers = (
        holdings_panel.group_by(["issuer", "cusip"])
        .agg(pl.col("company_name").alias("managers"))
        .with_columns(pl.col("managers").list.len().alias("n_managers"))
        .sort("n_managers", descending=True)
        .head(universe_cap)
    )

    stocks = stock_managers["issuer"].to_list()
    cusips = stock_managers["cusip"].to_list()
    manager_sets = [set(m) for m in stock_managers["managers"].to_list()]

    edges = []
    for i in range(len(stocks)):
        for j in range(i + 1, len(stocks)):
            shared = manager_sets[i] & manager_sets[j]
            if len(shared) >= min_shared:
                edges.append(
                    {
                        "stock_a": stocks[i],
                        "cusip_a": cusips[i],
                        "stock_b": stocks[j],
                        "cusip_b": cusips[j],
                        "shared_managers": len(shared),
                    }
                )
    return pl.DataFrame(
        edges,
        schema={
            "stock_a": pl.Utf8,
            "cusip_a": pl.Utf8,
            "stock_b": pl.Utf8,
            "cusip_b": pl.Utf8,
            "shared_managers": pl.Int64,
        },
    )


co_ownership = build_co_ownership_edges(
    top_holdings, min_shared=MIN_SHARED_MANAGERS, universe_cap=CO_OWNERSHIP_UNIVERSE
)
print(f"Co-ownership edges (≥{MIN_SHARED_MANAGERS} shared managers): {len(co_ownership):,}")
co_ownership.sort("shared_managers", descending=True).head(10)

# %% [markdown]
# ## 6. 批量数据与实时 filing 监控
#
# 批量数据集在每个 filing window 关闭后回溯汇总。Q3 文件覆盖 9 月 1 日至 11 月 30 日
# 提交的 filing，并在 12 月初发布。如果交易应用重视时效性，则应在单份 filing 提交到
# EDGAR 时逐份监控。
#
# ### 13F 时间线
#
# - **季度末**：9 月 30 日（Q3 报告）；
# - **申报截止日**：45 天后，即 11 月 14 日；
# - **单份 filing**：提交后立即在 EDGAR 公开；
# - **批量窗口**：9 月 1 日至 11 月 30 日，包含迟交和修订文件；
# - **批量文件发布**：窗口关闭后，约在 12 月初。
#
# ### 时效为何重要
#
# 如果交易决策依赖“头部管理人正在增持什么”，那么批量文件发布时已经过时。专业系统会
# 轮询 EDGAR，并在数分钟内解析 filing。这是标准做法，而不是 front-running，因为信息在
# 提交后即公开。
#
# ### 两条数据接入路径，一套 canonical schema
#
# `data/equities/positioning/13f_download.py` 支持两种模式：
#
# | 模式 | 来源 | 范围 | 适用场景 |
# |------|------|------|----------|
# | `--mode per-cik`（默认） | SEC JSON submissions API + 单份 filing XML | 指定机构名单 × 最近 N 个季度 | 第 22/23 章：指定管理人的历史 |
# | `--mode bulk` | SEC 季度 zip | 约 7,000 名申报人 × 一个季度 | 本 notebook：完整横截面 |
#
# 两种模式写入相同的 canonical schema，因此下游代码无需了解数据由哪种接入路径生成。

# %% [markdown]
# ## 7. 核心要点
#
# 1. **SEC 批量数据是历史 13F 分析的 canonical source**：一个约 80 MB 的季度文件即可
#    提供约 7,000 名管理人的全市场持仓，不受 API rate limit 约束，也无需支付供应商费用。
#
# 2. **实时交易应直接监控 EDGAR**：批量文件在 filing window 关闭后才发布。canonical
#    下载器的 per-cik 模式是实时接入的起点。
#
# 3. **机构持仓高度集中**：前 500 名管理人合计报告数十万亿美元的 13F equity value。
#    需要注意，这是 reported 13F value，不是 AUM。
#
# 4. **可以识别拥挤交易**：被数百名管理人持有的股票，在压力时期可能面临同步抛售。
#
# 5. **Canonical schema 简化了管线**：相同的下游代码可以读取 per-cik 和 bulk 数据。
#    新的接入路径只需把 canonical 字段写入正确位置。
