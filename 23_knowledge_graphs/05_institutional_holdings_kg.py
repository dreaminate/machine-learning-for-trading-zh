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
# <a id="institutional-holdings-knowledge-graph-from-sec-13f-filings"></a>
#
# # 基于 SEC 13F 申报文件构建机构持仓知识图谱
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本 Notebook 会查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行本 Notebook：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/05_institutional_holdings_kg.py
# > ```
#
#
# 本 Notebook 演示如何根据结构化 SEC 13F 申报文件构建知识图谱。若使用平面表格进行分析，
# 多跳持仓查询会繁琐得多（需要反复自连接）。13F 申报文件披露管理资产超过 1 亿美元的机构
# 管理人每季度持有的股票，因此自然形成连接机构与股票的二部图。
#
# **学习目标**：
# - 为机构持仓数据设计属性图模式。
# - 构建内存图，并将持仓问题转换为 Cypher 查询。
# - 计算共同持仓相似度（Jaccard），识别拥挤持仓。
# - 将持仓图加载到 Neo4j，以便持久化查询。
#
# **书中对应内容**：第 23 章第 23.4 节（从图到机器学习特征）
#
# **前置条件**：了解图数据模型（第 23.2 节）。加载图数据时需要可用的 Neo4j 实例。

# %%
"""根据结构化 SEC 13F 数据构建机构持仓图。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_institutional_holdings_13f
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
# 生产环境默认值。测试时由 Papermill 覆盖。
# 股票数量上限决定图的规模：从该群体披露的数千只股票中选取 50 只。机构数量上限只是形式上
# 保留——数据文件总共只有 10 位管理人，且每位管理人在每个报告期都有申报——运行时会打印两个
# 上限及其所应用的总体规模。
N_INSTITUTIONS = 10

# %% [markdown]
# <a id="infrastructure-detection"></a>
#
# ## 基础设施检测
#
# 检测 Neo4j 是否可用，以便加载图数据。

# %%
# Neo4j 连接设置（从环境变量读取，或使用默认值）
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

from neo4j import GraphDatabase

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

# 13F 数据通过 `load_institutional_holdings_13f()` 加载；如果缺少由
# `data/equities/positioning/13f_download.py` 生成的 Parquet 文件，加载器会抛出
# `DataNotFoundError`，并给出下载脚本和 README 的提示。

# %% [markdown]
# <a id="1-schema-design"></a>
#
# ## 1. 模式设计
#
# 13F 知识图谱采用属性图模型，包含三种节点类型和三种关系类型。HOLDS 边以
# `(institution, stock, report_date)` 为键，并携带两个日期，因为 13F 持仓有两个日期，
# 分别回答不同问题。`report_date` 是持仓所对应季度的期末日期，适用于环比比较。
# `available_from` 是该持仓公开的申报日期，通常晚约六周，适用于时点查询：
# `03_graph_rag_qa` 会限制 `h.available_from <= $cutoff_date`。用其中一个日期回答另一个
# 问题，会分别导致向前看或季度错位。

# %%
# 模式定义
SCHEMA = {
    "nodes": {
        "Institution": ["cik", "name", "equity_13f_value"],
        "Stock": ["cusip", "issuer", "label", "sector"],
        "Sector": ["name"],
    },
    "relationships": {
        "HOLDS": {
            "from": "Institution",
            "to": "Stock",
            "properties": ["shares", "value", "report_date", "available_from"],
        },
        "IN_SECTOR": {"from": "Stock", "to": "Sector", "properties": []},
    },
}

print("Knowledge Graph Schema:")
print(f"  Node Types: {list(SCHEMA['nodes'].keys())}")
print(f"  Relationship Types: {list(SCHEMA['relationships'].keys())}")

# %% [markdown]
# 两个模式字段直接说明其含义，而不是描述它们看起来像什么。
# `Institution.equity_13f_value` 是管理人在形成期持有的美国股票多头总市值；旧字段名
# `aum` 并不准确——13F 覆盖的是美国上市股票，不包含基金的现金、债务、海外或私募资产。
# `Stock.label` 是用于显示的发行人简称；旧字段名 `ticker` 也不准确，因为 13F 数据文件以
# CUSIP 标识证券，完全不包含股票代码。这里没有 `strategy` 属性：旧字段曾在每个节点上都
# 存放常量字符串 "Unknown"。

# %% [markdown]
# <a id="2-real-13f-data"></a>
#
# ## 2. 真实 13F 数据
#
# 加载第 4 章的 13F 数据文件，并将其缩减到适合打印和手工分析的范围。
#
# 数据文件中的每条持仓都包含图所需的两个日期。`report_date` 是 SEC 报告期，即持仓所对应
# 季度的期末日期，并据此精确划分记录——每个报告期都有各自约六周后的申报窗口。
# `filing_date` 是管理人提交文件的日期；同一报告期内最晚的申报日期，就是该期信息全部公开的
# 时间。下方的日历会同时打印这两个日期，直接展示时间差，而不是把它当作理所当然。
#
# 输入字段沿用了旧名称 `value_thousands`，但 2023 年之后的这些申报文件以美元报告持仓市值。
# 图中保留这些美元数值，不进行缩放；显示时只除以 10 亿美元一次。


# %%
def report_period_calendar(holdings_df: pl.DataFrame) -> pl.DataFrame:
    """每个 SEC 报告期一行：其申报窗口及信息公开时间。

    `available_from` 是该报告期申报窗口内最晚的申报日期。某个季度末对应的持仓并不会在
    该季度末当天公开，因此时点查询必须与此列比较，而不是与 `report_date` 比较。
    """
    return (
        holdings_df.group_by("report_date")
        .agg(
            pl.len().alias("rows"),
            pl.min("filing_date").alias("first_filed"),
            pl.max("filing_date").alias("available_from"),
        )
        .sort("report_date")
        .with_columns(
            (pl.col("available_from") - pl.col("report_date")).dt.total_days().alias("lag_days")
        )
    )


# %% [markdown]
# <a id="ownership-rows-and-derivative-rows"></a>
#
# ### 持仓记录与衍生品记录
#
# 13F 会报告三类记录，其中只有一类代表实际持仓。


# %%
def split_derivatives(holdings_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """将股票多头持仓与申报的期权持仓分开。

    股票持仓的 `put_call` 为空，期权则为 "CALL" 或 "PUT"。若将三类记录合并成一个数值，
    看跌期权就会与持仓混为一谈；这不是舍入误差，而是方向性错误：发行人下跌时，持有看跌期权的
    管理人会获利。只有股票多头记录会进入图中；函数同时返回期权记录，以便 Notebook 报告被排除
    的内容，而不是悄悄将其丢弃。
    """
    long_rows = holdings_df.filter(pl.col("put_call").is_null())
    option_rows = holdings_df.filter(pl.col("put_call").is_not_null())
    return long_rows, option_rows


# %% [markdown]
# <a id="formation-cohort-selector"></a>
#
# ### 形成期队列选择器
#
# 只在最早的报告期对队列排名一次，避免后续申报改变此前的成员资格。


# %%
def select_real_13f_universe(
    holdings_df: pl.DataFrame,
    max_institutions: int,
    max_stocks: int,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """筛选股票多头 13F 持仓，形成由机构和股票组成的队列。

    在最早的报告期确定机构和股票队列，再将这些实体延续到之后的所有报告期。对于股票，这可以
    避免未来成员身份泄漏到更早的时点查询中：若基于所有报告期排名，某只股票可能会在队列中的
    任何管理人披露它之前就进入图中。

    两个数量上限都会与其所作用的总体规模一同报告；如果上限没有实际约束选择，就不应将结果
    描述为经过了筛选。
    """
    formation_period = holdings_df["report_date"].min()
    formation_slice = holdings_df.filter(pl.col("report_date") == formation_period)
    institution_population = formation_slice["cik"].n_unique()
    top_institutions = (
        formation_slice.group_by("cik", "company_name")
        .agg(pl.sum("value_thousands").alias("total_value"))
        .sort(["total_value", "cik"], descending=[True, False])
        .head(max_institutions)
    )
    filtered = holdings_df.filter(pl.col("cik").is_in(top_institutions["cik"].implode()))
    formation_cohort_slice = filtered.filter(pl.col("report_date") == formation_period)
    stock_population = formation_cohort_slice["cusip"].n_unique()
    # 仅按 CUSIP 分组。管理人可能用不同写法表示同一发行人——"MASTERCARD INC" 和
    # "MASTERCARD INCORPORATED" 在同一个 CUSIP 下属于同一证券——按 (cusip, issuer) 分组
    # 会把两种写法当作队列中的不同股票。Neo4j 会按 cusip 合并它们，因此队列声称的规模会大于
    # 图的实际规模。`canonical_issuer` 是披露市值最高的那种写法。
    per_security = formation_cohort_slice.group_by("cusip", "issuer").agg(
        pl.sum("value_thousands").alias("issuer_value")
    )
    top_stocks = (
        per_security.group_by("cusip")
        .agg(
            pl.col("issuer").sort_by(["issuer_value", "issuer"], descending=[True, False]).first(),
            pl.sum("issuer_value").alias("total_value"),
            pl.len().alias("issuer_spellings"),
        )
        .sort(["total_value", "cusip"], descending=[True, False])
        .head(max_stocks)
    )
    split_names = top_stocks.filter(pl.col("issuer_spellings") > 1)
    filtered = filtered.filter(pl.col("cusip").is_in(top_stocks["cusip"].implode()))
    print(f"Formation report period: {formation_period}")
    print(
        f"  Institutions: cap {max_institutions} applied to a population of "
        f"{institution_population}, kept {len(top_institutions)}"
        f"{' (the cap does not bind)' if max_institutions >= institution_population else ''}"
    )
    print(
        f"  Stocks: cap {max_stocks} applied to a population of {stock_population} CUSIPs, "
        f"kept {len(top_stocks)}"
    )
    if len(split_names):
        print(
            f"  {len(split_names)} of the kept CUSIPs were disclosed under more than one "
            "issuer spelling and were merged: "
            + ", ".join(
                f"{row['issuer']} ({row['issuer_spellings']})"
                for row in split_names.iter_rows(named=True)
            )
        )
    return top_institutions, top_stocks, filtered


# %% [markdown]
# <a id="load-real-13f-data"></a>
#
# ### 加载真实 13F 数据
#
# 将生产数据集缩减到可处理的范围，同时保留规模最大的机构和持仓最拥挤的股票。


# %% [markdown]
# <a id="real-data-record-builders"></a>
#
# ### 真实数据记录构造器
#
# 将筛选后的 Polars 表转换为机构、股票和持仓数据载荷，供内存图和 Neo4j 加载器使用。


# %%
SECTOR_TERMS = {
    "Technology": "APPLE|MICROSOFT|NVIDIA|ALPHABET|GOOGLE|META|ORACLE|ADOBE|SALESFORCE|INTEL|AMD|BROADCOM|QUALCOMM|CISCO|IBM|SAMSUNG|TAIWAN SEMICONDUCTOR|ASML",
    "Financials": "BANK|JPMORGAN|GOLDMAN|MORGAN STANLEY|WELLS FARGO|CITIGROUP|BERKSHIRE|BLACKROCK|VISA|MASTERCARD|AMERICAN EXPRESS|SCHWAB|PAYPAL",
    "Healthcare": "UNITEDHEALTH|JOHNSON|PFIZER|LILLY|ABBVIE|MERCK|AMGEN|MEDTRONIC|ABBOTT|THERMO FISHER|DANAHER|BRISTOL-MYERS|REGENERON|INTUITIVE SURGICAL",
    "Consumer": "AMAZON|PROCTER|COCA COLA|PEPSICO|COSTCO|WALMART|HOME DEPOT|NIKE|MCDONALD|STARBUCKS|DISNEY|TESLA",
    "Energy": "EXXON|CHEVRON|CONOCOPHILLIPS|SCHLUMBERGER",
    "Industrials": "CATERPILLAR|HONEYWELL|UNION PACIFIC|DEERE|3M|GENERAL ELECTRIC|LOCKHEED|BOEING|RAYTHEON|GE",
    "Telecom": "AT&T|VERIZON|T-MOBILE|COMCAST",
}


def normalize_label(value: str) -> str:
    """合并图标签中的连续空白字符。"""
    return " ".join(value.split())


# %% [markdown]
# <a id="sector-classifier"></a>
#
# ### 行业分类器
#
# 这是名称筛查规则，而非正式分类。13F 数据文件不含行业字段，因此此映射只是为了让行业面板
# 有可分组的类别，而且只能识别已明确列出的名称。其余名称都归为 "Other"；绘制面板前会先打印
# 队列中 "Other" 所占比例，让读者了解该筛查规则实际覆盖了多少内容。


# %%
def classify_sector(issuer: str) -> str:
    """根据明确列出的发行人名称词项分配大类行业。

    按完整词项匹配。子串匹配会把 "RANGE RESOURCES"、"STORAGE" 和 "BRIDGE" 误分到
    工业行业，因为词项表用 "GE " 表示通用电气，而这些名称都包含它。若筛查规则只能得到
    偶然命中的结果，且无法据此解释分类理由，那还不如不做筛查。
    """
    upper = issuer.upper()
    for sector, terms in SECTOR_TERMS.items():
        for term in terms.split("|"):
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", upper):
                return sector
    return "Other"


# %% [markdown]
# <a id="entity-payload-builder"></a>
#
# ### 实体载荷构造器
#
# 将固定的形成期队列转换为参数化的 Neo4j 节点记录。


# %%
def build_entity_payloads(
    top_institutions: pl.DataFrame, top_stocks: pl.DataFrame
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """将队列表转换为机构和股票节点载荷。"""
    institutions = [
        {
            "cik": row["cik"],
            "name": normalize_label(row["company_name"]),
            "equity_13f_value": row["total_value"],
        }
        for row in top_institutions.iter_rows(named=True)
    ]
    stocks = [
        {
            "cusip": row["cusip"],
            "label": normalize_label(row["issuer"])[:20],
            "issuer": normalize_label(row["issuer"]),
            "sector": classify_sector(row["issuer"]),
        }
        for row in top_stocks.iter_rows(named=True)
    ]
    return institutions, stocks


# %% [markdown]
# <a id="holding-payload-builder"></a>
#
# ### 持仓载荷构造器
#
# 加载图之前，按报告期汇总每个机构—股票持仓，并同时保留其对应报告期和信息公开日期。


# %%
def build_holding_payloads(
    filtered: pl.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按队列成员、股票和报告期汇总持仓。

    管理人在一个报告期内可能为同一证券提交多条记录（例如不同子投资组合，或共享投资决策权的
    多位管理人），因此会按 `(cik, cusip, report_date)` 汇总这些记录。`available_from` 是
    被汇总记录中的最晚申报日期。
    """
    period_holdings = (
        filtered.group_by("cik", "cusip", "report_date")
        .agg(
            pl.sum("value_thousands").alias("value"),
            pl.sum("shares").alias("shares"),
            pl.max("filing_date").alias("available_from"),
        )
        .sort(["report_date", "value"], descending=[False, True])
        .with_columns(
            pl.col("report_date").cast(pl.String), pl.col("available_from").cast(pl.String)
        )
    )
    all_periods = period_holdings.to_dicts()
    latest_period = period_holdings["report_date"].max()
    latest_payload = (
        period_holdings.filter(pl.col("report_date") == latest_period)
        .sort("value", descending=True)
        .to_dicts()
    )
    return latest_payload, all_periods


# %% [markdown]
# <a id="payload-orchestrator"></a>
#
# ### 数据载荷编排器
#
# 保留最新报告期供教学查询，并保留所有报告期供时点检索。

# %%
def build_real_13f_payloads(
    top_institutions: pl.DataFrame, top_stocks: pl.DataFrame, filtered: pl.DataFrame
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, str]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """将筛选后的 13F 表转换为 Notebook 图记录。

    返回四个数据载荷：机构、股票、供第 4–6 节内存图示例使用的最新期持仓列表，以及加载到
    Neo4j 的全多期持仓列表，供 `03_graph_rag_qa` 演示使用
    `h.available_from <= $cutoff_date` 进行时点查询。
    """

    institutions, stocks = build_entity_payloads(top_institutions, top_stocks)
    holdings_latest, holdings_all_periods = build_holding_payloads(filtered)
    return institutions, stocks, holdings_latest, holdings_all_periods


# %% [markdown]
# <a id="load-real-13f-data-1"></a>
#
# ### 加载真实 13F 数据
#
# 读取第 4 章数据文件，将其缩减到适当范围，并返回可用于构图的机构、股票和持仓记录。


# %%
def load_real_13f_data(
    max_institutions: int = 20, max_stocks: int = 100
) -> tuple[list, list, list, list, pl.DataFrame]:
    """从第 4 章下载的数据文件中加载真实 13F 数据。"""
    holdings_df = load_institutional_holdings_13f()
    required_columns = {
        "cik",
        "company_name",
        "cusip",
        "issuer",
        "report_date",
        "filing_date",
        "shares",
        "value_thousands",
    }
    assert required_columns <= set(holdings_df.columns)
    assert holdings_df.filter(
        pl.any_horizontal(pl.col(list(required_columns)).is_null())
    ).is_empty()
    holdings_df = holdings_df.with_columns(
        pl.col(["company_name", "issuer"]).str.replace_all(r"\s+", " ").str.strip_chars()
    )
    print(f"Loaded 13F holdings: {len(holdings_df):,} rows")

    calendar = report_period_calendar(holdings_df)
    print("\nReport periods and when each became public:")
    print(calendar)

    long_rows, option_rows = split_derivatives(holdings_df)
    long_value = long_rows["value_thousands"].sum()
    option_value = option_rows["value_thousands"].sum()
    print(
        f"\nOwnership rows: {len(long_rows):,} worth ${long_value / 1e9:,.0f}B. "
        f"Excluded option rows: {len(option_rows):,} worth ${option_value / 1e9:,.0f}B "
        f"({option_value / (long_value + option_value):.0%} of the reported total), "
        f"{option_rows.filter(pl.col('put_call') == 'PUT').height:,} of them puts."
    )

    top_institutions, top_stocks, filtered = select_real_13f_universe(
        long_rows, max_institutions=max_institutions, max_stocks=max_stocks
    )
    institutions, stocks, holdings_latest, holdings_all_periods = build_real_13f_payloads(
        top_institutions, top_stocks, filtered
    )
    periods = sorted({row["report_date"] for row in holdings_all_periods})
    print(
        f"  Institutions: {len(institutions)} | Stocks: {len(stocks)} | "
        f"Latest-period holdings: {len(holdings_latest)} | "
        f"All-period holdings: {len(holdings_all_periods)} across {len(periods)} report periods"
    )
    return institutions, stocks, holdings_latest, holdings_all_periods, calendar


# %%
max_inst = N_INSTITUTIONS if N_INSTITUTIONS > 0 else 20
SOURCE_PATH = (
    Path(os.environ["ML4T_DATA_PATH"])
    / "equities"
    / "positioning"
    / "13f"
    / "institutional_holdings.parquet"
)
SOURCE_SHA256 = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()
SOURCE_ROWS = pl.scan_parquet(SOURCE_PATH).select(pl.len()).collect().item()
(
    data_institutions,
    data_stocks,
    data_holdings,
    data_holdings_all_periods,
    period_calendar,
) = load_real_13f_data(max_institutions=max_inst, max_stocks=50)
data_source = "EDGAR 13F"

print(f"\nData source: {data_source}")
print(
    f"Working with: {len(data_institutions)} institutions, {len(data_stocks)} stocks, "
    f"{len(data_holdings)} latest-period holdings "
    f"({len(data_holdings_all_periods)} edges across all report periods for Neo4j)"
)

sector_counts_all = {}
for stock in data_stocks:
    sector_counts_all[stock["sector"]] = sector_counts_all.get(stock["sector"], 0) + 1
other_count = sector_counts_all.get("Other", 0)
print(
    f"Sector name screen: {len(data_stocks) - other_count} of {len(data_stocks)} cohort "
    f"stocks matched a term, {other_count} fell through to Other"
)

# %% [markdown]
# <a id="3-build-graph-data-structures"></a>
#
# ## 3. 构建图数据结构
#
# 创建内存图表示，用于分析。


# %% [markdown]
# <a id="node-and-edge-data-classes"></a>
#
# ### 节点和边的数据类
#
# 轻量数据类用于表示图节点（Institution、Stock、Sector）和边（HOLDS、IN_SECTOR）。每种
# 节点类型使用不同的主键：机构使用 CIK，股票使用 CUSIP，行业使用名称。


# %%
@dataclass
class Node:
    """带有标签和属性的图节点。"""

    label: str
    properties: dict[str, Any]

    @property
    def id(self) -> str:
        """根据标签返回主标识符。"""
        if self.label == "Institution":
            return self.properties["cik"]
        elif self.label == "Stock":
            return self.properties["cusip"]
        else:
            return self.properties["name"]


# %% [markdown]
# <a id="edge-dataclass"></a>
#
# ### 边数据类
#
# 存储有向持仓关系和行业关系，以及报告期、股数和市值等边属性。


# %%
@dataclass
class Edge:
    """带有类型和属性的图边。"""

    edge_type: str
    source_id: str
    target_id: str
    properties: dict[str, Any]


# %% [markdown]
# <a id="in-memory-graph"></a>
#
# ### 内存图
#
# 一个轻量图实现，无需 Neo4j 即可运行持仓查询。支持插入节点和边，并可按边类型查询邻接关系。


# %%
class InMemoryGraph:
    """用于演示的简单内存图。"""

    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []

    def add_node(self, node: Node):
        self.nodes[node.id] = node

    def add_edge(self, edge: Edge):
        self.edges.append(edge)

    def get_node(self, node_id: str) -> Node | None:
        return self.nodes.get(node_id)

    def get_outgoing_edges(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        edges = [e for e in self.edges if e.source_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges

    def get_incoming_edges(self, node_id: str, edge_type: str | None = None) -> list[Edge]:
        edges = [e for e in self.edges if e.target_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges


# %% [markdown]
# <a id="populate-the-graph"></a>
#
# ### 填充图
#
# 实例化图，并根据加载的数据添加所有节点（机构、股票、行业）和边（HOLDS、IN_SECTOR）。内存图
# 只保留最新报告期，使第 4–6 节的持仓示例使用干净的时点快照；Neo4j 则会另外接收所有报告期的
# 数据，以供 `03_graph_rag_qa` 进行时点查询。

# %%
# 构建图
graph = InMemoryGraph()

# 添加机构节点
for inst in data_institutions:
    graph.add_node(Node("Institution", inst))

# 添加股票节点
for stock in data_stocks:
    graph.add_node(Node("Stock", stock))

# 添加行业节点
sectors = set(s["sector"] for s in data_stocks)
for sector in sectors:
    graph.add_node(Node("Sector", {"name": sector}))

# 添加 HOLDS 边
for row in data_holdings:
    graph.add_edge(
        Edge(
            "HOLDS",
            row["cik"],
            row["cusip"],
            {
                "shares": row["shares"],
                "value": row["value"],
                "report_date": row["report_date"],
                "available_from": row["available_from"],
            },
        )
    )

# 添加 IN_SECTOR 边
for stock in data_stocks:
    graph.add_edge(Edge("IN_SECTOR", stock["cusip"], stock["sector"], {}))

print(f"Graph built: {len(graph.nodes)} nodes, {len(graph.edges)} edges")

# %% [markdown]
# <a id="4-ownership-queries"></a>
#
# ## 4. 持仓查询
#
# 使用内存图演示第 23.3 节中的 Cypher 查询。

# %%
# 找出持仓数量最多的两家机构进行比较
inst_holding_counts = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        inst_holding_counts[edge.source_id] = inst_holding_counts.get(edge.source_id, 0) + 1

sorted_insts = sorted(inst_holding_counts.items(), key=lambda x: (-x[1], x[0]))
if len(sorted_insts) >= 2:
    inst1_cik, inst1_count = sorted_insts[0]
    inst2_cik, inst2_count = sorted_insts[1]
    inst1_name = graph.get_node(inst1_cik).properties.get("name", inst1_cik)
    inst2_name = graph.get_node(inst2_cik).properties.get("name", inst2_cik)
else:
    inst1_cik, inst2_cik = "0001067983", "0001037389"  # Fallback
    inst1_name, inst2_name = "Institution 1", "Institution 2"

print(f"QUERY 1: Shared Holdings ({inst1_name} and {inst2_name})")
print()
print("Cypher equivalent:")
print(f"""
MATCH (a:Institution {{name: "{inst1_name}"}})-[:HOLDS]->(s:Stock)
      <-[:HOLDS]-(b:Institution {{name: "{inst2_name}"}})
RETURN s.label, s.issuer
""")

# %%
# 在内存图上执行查询
inst1_stocks = {e.target_id for e in graph.get_outgoing_edges(inst1_cik, "HOLDS")}
inst2_stocks = {e.target_id for e in graph.get_outgoing_edges(inst2_cik, "HOLDS")}

shared_stocks = inst1_stocks & inst2_stocks
print(f"Result ({len(shared_stocks)} shared holdings):")
for cusip in sorted(shared_stocks)[:10]:  # 显示时最多列出 10 项
    node = graph.get_node(cusip)
    if node:
        print(f"  {cusip}  {node.properties.get('issuer', cusip)}")
if len(shared_stocks) > 10:
    print(f"  ... and {len(shared_stocks) - 10} more")

# %% [markdown]
# **发现**：共同持仓揭示了采用不同策略的机构之间潜在的联系。在表格数据库中，回答“这两只基金
# 共同持有哪些股票？”需要对持仓表进行自连接；而在图中只需一次两跳遍历。

# %%
print("QUERY 2: Crowding Analysis (Most Widely Held Stocks)")
print()
print("Cypher equivalent:")
print("""
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WITH s, COUNT(i) AS holder_count, SUM(h.value) AS total_value
WHERE holder_count > 2
RETURN s.label, holder_count, total_value
ORDER BY holder_count DESC
""")

# 在内存图上执行查询
stock_holders: dict[str, list[tuple[str, int]]] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        if edge.target_id not in stock_holders:
            stock_holders[edge.target_id] = []
        stock_holders[edge.target_id].append((edge.source_id, edge.properties["value"]))

HOLDER_FLOOR = 2
crowding_data = []
for cusip, holders in stock_holders.items():
    holder_count = len(holders)
    total_value = sum(v for _, v in holders)
    if holder_count > HOLDER_FLOOR:
        stock = graph.get_node(cusip)
        crowding_data.append(
            {
                "stock": stock.properties["label"],
                "holder_count": holder_count,
                "total_value_bn": total_value / 1_000_000_000,
            }
        )

print(
    f"\nResult: {len(crowding_data)} of the {len(data_stocks)} cohort stocks pass "
    f"holder_count > {HOLDER_FLOOR}. Cohort stocks with no position in the latest "
    f"report period, having been chosen at the formation period: "
    f"{len(data_stocks) - len(stock_holders)}. Lowest holder count among the rest: "
    f"{min(len(h) for h in stock_holders.values())}."
)
crowding_df = pl.DataFrame(crowding_data).sort(["holder_count", "stock"], descending=[True, False])
crowding_df

# %% [markdown]
# **解读**：对于完整的 13F 股票范围（队列中的管理人通常不会持有其中大多数股票），
# `WHERE holder_count > 2` 是拥挤度查询的一种写法。对于当前队列，这个条件几乎会选中所有股票；
# 上方打印的计数展示了具体程度：这 50 只股票是因为属于十位管理人的最大持仓而被选中的，因此
# 持仓广泛是筛选标准，而非分析发现。多位持有人同时平仓时，这种拥挤是否会放大价格冲击，是
# 第 23.4 节相关特征背后的假设；本节并未对其进行检验。

# %%
# 找出持有人较多的两只股票，用于查询网络路径
stock_holder_counts = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        stock_holder_counts[edge.target_id] = stock_holder_counts.get(edge.target_id, 0) + 1

sorted_stocks = sorted(stock_holder_counts.items(), key=lambda x: (-x[1], x[0]))
if len(sorted_stocks) >= 2:
    stock1_cusip = sorted_stocks[0][0]
    stock2_cusip = sorted_stocks[1][0]
    stock1_node = graph.get_node(stock1_cusip)
    stock2_node = graph.get_node(stock2_cusip)
    stock1_name = stock1_node.properties.get("label") or stock1_node.properties.get(
        "issuer", stock1_cusip
    )
    stock2_name = stock2_node.properties.get("label") or stock2_node.properties.get(
        "issuer", stock2_cusip
    )
else:
    stock1_cusip, stock2_cusip = "037833100", "88160R101"
    stock1_name, stock2_name = "Stock1", "Stock2"

print(f"QUERY 3: Network Path (Institutions Connecting {stock1_name} and {stock2_name})")
print()
print("Cypher equivalent:")
print(f"""
MATCH path = (s1:Stock)<-[:HOLDS]-(i:Institution)-[:HOLDS]->(s2:Stock)
WHERE s1.cusip = '{stock1_cusip}' AND s2.cusip = '{stock2_cusip}'
RETURN i.name, SIZE([r IN relationships(path) | r]) AS path_length
""")

# %%
# 找出同时持有这两只股票的机构
stock1_holders = {e.source_id for e in graph.get_incoming_edges(stock1_cusip, "HOLDS")}
stock2_holders = {e.source_id for e in graph.get_incoming_edges(stock2_cusip, "HOLDS")}

connecting_institutions = stock1_holders & stock2_holders
print(f"\nResult ({len(connecting_institutions)} institutions hold both):")
for cik in sorted(connecting_institutions)[:10]:
    node = graph.get_node(cik)
    if node:
        print(f"  {node.properties.get('name', cik)} (path_length: 2)")
if len(connecting_institutions) > 10:
    print(f"  ... and {len(connecting_institutions) - 10} more")

# %% [markdown]
# **发现**：通过共同机构持有人连接起来的网络路径，揭示了股票之间的间接风险敞口渠道。本
# Notebook 并未衡量由许多共同机构连接的两只股票是否确实具有更高的收益相关性，或在清算事件中
# 是否出现相关回撤。

# %% [markdown]
# <a id="5-co-ownership-similarity"></a>
#
# ## 5. 共同持仓相似度
#
# 使用机构持有人集合的 Jaccard 相似度，将二部图投影为股票间相似度图：
# $$J(s_i, s_j) = \frac{|\,\text{Holders}(s_i) \cap \text{Holders}(s_j)\,|}{|\,\text{Holders}(s_i) \cup \text{Holders}(s_j)\,|}$$

# %%
print("CO-OWNERSHIP SIMILARITY (Jaccard)")

# %% [markdown]
# <a id="jaccard-similarity-function"></a>
#
# ### Jaccard 相似度函数
#
# Jaccard 指数衡量持有人集合的重叠程度：1.0 表示集合完全相同，
# 机构持有人完全相同，0.0 表示没有重叠。该指标将机构—股票二部图投影为股票间相似度图。


# %%
def jaccard_similarity(set_a: set, set_b: set) -> float:
    """计算两个集合之间的 Jaccard 相似度。"""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


# %%
# 获取每只股票的持有人
stock_holder_sets: dict[str, set] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        if edge.target_id not in stock_holder_sets:
            stock_holder_sets[edge.target_id] = set()
        stock_holder_sets[edge.target_id].add(edge.source_id)

# 计算股票两两之间的 Jaccard 相似度
stock_ids = sorted(stock_holder_sets)
similarities = []

for i, stock_a in enumerate(stock_ids):
    for stock_b in stock_ids[i + 1 :]:
        sim = jaccard_similarity(stock_holder_sets[stock_a], stock_holder_sets[stock_b])
        if sim > 0:
            label_a = graph.get_node(stock_a).properties["label"]
            label_b = graph.get_node(stock_b).properties["label"]
            similarities.append(
                {
                    "stock_a": label_a,
                    "stock_b": label_b,
                    "jaccard_similarity": round(sim, 3),
                    "shared_holders": len(stock_holder_sets[stock_a] & stock_holder_sets[stock_b]),
                }
            )

sim_df = pl.DataFrame(similarities).sort(
    ["jaccard_similarity", "stock_a", "stock_b"],
    descending=[True, False, False],
)

# %% [markdown]
# <a id="how-many-values-this-similarity-can-take"></a>
#
# ### 该相似度可能取多少种值
#
# 这里的每个持有人集合都是机构队列的子集，因此 Jaccard 得分只可能是少数几种小整数之比。对
# 股票对排序并打印前几项，会让读者误以为存在实际上大多不存在的排名：顶部记录得分并列，出现
# 哪些记录由字母顺序打破平局。应该报告并列情况本身。


# %%
value_counts = (
    sim_df["jaccard_similarity"].value_counts().sort("jaccard_similarity", descending=True)
)
top_value = value_counts["jaccard_similarity"][0]
top_group = sim_df.filter(pl.col("jaccard_similarity") == top_value)
print(
    f"{len(sim_df):,} stock pairs share at least one holder, taking "
    f"{len(value_counts)} distinct similarity values across "
    f"{len(data_institutions)} possible holders."
)
print(
    f"The highest value is {top_value:.3f} and {len(top_group)} pairs sit on it. "
    f"The rows below are the first ten of those {len(top_group)} in alphabetical order, "
    "not the ten most similar pairs."
)
top_group.head(10)

# %% [markdown]
# **解读**：Jaccard 相似度衡量两只股票的机构持有人重叠程度；可选持有人如此有限，使该指标
# 较为粗糙——一位持有人进出就会让得分明显跳变，而非轻微变化。持有人重叠是否会推动价格共同
# 变动，是第 23.5 节拥挤度特征旨在检验的下游假设。本 Notebook 没有衡量价格共同变动关系；
# 在当前队列规模下，也无法识别这种关系。

# %% [markdown]
# <a id="institutional-crowding-visualization"></a>
#
# ### 机构持仓拥挤度可视化
#
# 持有人数量以其完整取值范围作图，即从 0 到队列规模。若条形图按自身数据范围缩放，就会把
# 从队列中大多数机构到全部机构持有的窄幅区间画成明显分散的分布；而值得观察的恰恰是该区间
# 有多窄：在每人申报数千项持仓的十位管理人中，规模最大的 50 只股票几乎都由所有人持有。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)

# 面板 (a)：持有人最多的股票，并以队列规模为参照
stock_holders = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS":
        stock_holders[edge.target_id] = stock_holders.get(edge.target_id, 0) + 1

sorted_stocks = sorted(stock_holders.items(), key=lambda x: (-x[1], x[0]))[:15]
names = []
for cusip, _ in sorted_stocks:
    match = [s for s in data_stocks if s["cusip"] == cusip]
    names.append(match[0]["label"] if match else cusip[:10])
counts = [c for _, c in sorted_stocks]
panel_span = (min(counts), max(counts))
axes[0].barh(range(len(names)), counts, color=COLORS["blue"])
axes[0].set_yticks(range(len(names)))
axes[0].set_yticklabels(names, fontsize=8)
axes[0].set_xlabel(f"Holders, of {len(data_institutions)} institutions in the cohort")
axes[0].set_xlim(0, len(data_institutions))
axes[0].set_xticks(range(0, len(data_institutions) + 1, 2))
axes[0].invert_yaxis()

# 面板 (b)：行业名称筛查规则的匹配结果
sector_counts = {}
for stock in data_stocks:
    sector_counts[stock["sector"]] = sector_counts.get(stock["sector"], 0) + 1
sector_rows = sorted(sector_counts.items(), key=lambda item: (-item[1], item[0]))
sector_names = [row[0] for row in sector_rows]
scounts = [row[1] for row in sector_rows]
axes[1].barh(sector_names[::-1], scounts[::-1], color=COLORS["blue"])
axes[1].set_xlabel("Cohort stocks")
axes[1].set_title("What the issuer-name screen matched, Other included", loc="left")

add_message_title(
    axes[0],
    "Holder counts and screened sectors for the formation cohort",
    subtitle=(
        "Cohort stocks and the institutions holding them, "
        f"formed at report period {period_calendar['report_date'][0]}"
    ),
)
show_with_alt(
    fig,
    f"Two stacked panels. The upper one has horizontal bars for the {len(names)} most "
    "widely held "
    "stocks, labelled by shortened issuer name, on an axis running from zero to "
    f"{len(data_institutions)} possible holders. The bars run from {panel_span[0]} to "
    f"{panel_span[1]} holders, so they all end in a narrow band near the right edge and "
    "the ordering between them is a difference of one or two holders. The lower one has "
    "horizontal bars counting cohort stocks per screened sector, longest first, led by "
    f"{sector_names[0]} at {scounts[0]} of {len(data_stocks)}.",
)

# %% [markdown]
# 上方面板描述固定的十家机构队列中的持有人重叠情况，并不衡量平仓的价格冲击。下方面板描述
# 名称筛查规则，而非市场本身：发行人名称若未列入 `SECTOR_TERMS`，就会归为 "Other"，因此
# 该类别的规模取决于词项列表。

# %% [markdown]
# <a id="6-top-holdings-by-sector"></a>
#
# ## 6. 按行业查看最大持仓
#
# 将持仓与行业信息结合起来查询（若无行业信息，则查询整体持仓）。

# %%
# 获取不重复的行业
unique_sectors = set(s.get("sector", "Unknown") for s in data_stocks)
sector_to_analyze = "Technology" if "Technology" in unique_sectors else sorted(unique_sectors)[0]

print(f"QUERY 4: Top Holdings in {sector_to_analyze} Sector")
print()
print("Cypher equivalent:")
print(f"""
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)-[:IN_SECTOR]->(sec:Sector {{name: '{sector_to_analyze}'}})
WITH s, SUM(h.value) AS total_ownership
RETURN s.label, s.issuer, total_ownership
ORDER BY total_ownership DESC
LIMIT 10
""")

# %%
# 找出该行业的股票，并汇总机构持仓
sector_cusips = {s["cusip"] for s in data_stocks if s.get("sector") == sector_to_analyze}
print(f"\nStocks in {sector_to_analyze}: {len(sector_cusips)}")

sector_ownership: dict[str, int] = {}
for edge in graph.edges:
    if edge.edge_type == "HOLDS" and edge.target_id in sector_cusips:
        if edge.target_id not in sector_ownership:
            sector_ownership[edge.target_id] = 0
        sector_ownership[edge.target_id] += edge.properties["value"]

# %%
# 格式化并显示结果
print(f"Top Holdings in {sector_to_analyze}:")
sector_data = []
for cusip, value in sector_ownership.items():
    stock = graph.get_node(cusip)
    if stock:
        sector_data.append(
            {
                "stock": stock.properties.get("label", ""),
                "issuer": stock.properties.get("issuer", cusip),
                "total_ownership_bn": value / 1_000_000_000,
            }
        )

sector_df = pl.DataFrame(sector_data).sort(
    ["total_ownership_bn", "stock"], descending=[True, False]
)
sector_df.head(10)

# %% [markdown]
# <a id="7-neo4j-loading"></a>
#
# ## 7. 加载到 Neo4j
#
# 加载到 Neo4j。


# %% [markdown]
# <a id="neo4j-loading-function"></a>
#
# ### Neo4j 加载函数
#
# 使用幂等的 `MERGE` 语句将机构、股票和持仓加载到 Neo4j。


# %%
INSTITUTION_QUERY = """
UNWIND $rows AS row
MERGE (i:Institution {cik: row.cik})
SET i.name = row.name, i.equity_13f_value = row.equity_13f_value
"""

STOCK_QUERY = """
UNWIND $rows AS row
MERGE (s:Stock {cusip: row.cusip})
SET s.label = row.label, s.issuer = row.issuer, s.sector = row.sector
MERGE (sector:Sector {name: row.sector})
MERGE (s)-[:IN_SECTOR]->(sector)
"""

HOLDING_QUERY = """
UNWIND $rows AS row
MATCH (i:Institution {cik: row.cik})
MATCH (s:Stock {cusip: row.cusip})
MERGE (i)-[h:HOLDS {report_date: row.report_date}]->(s)
SET h.shares = row.shares, h.value = row.value, h.available_from = row.available_from
"""


# %% [markdown]
# <a id="neo4j-loading-function-1"></a>
#
# ### Neo4j 加载函数
#
# 使用幂等的 `MERGE` 语句将机构、股票和持仓加载到 Neo4j。


# %% [markdown]
# <a id="neo4j-constraints"></a>
#
# ### Neo4j 约束
#
# 在加载记录前创建唯一性约束，确保重复运行仍具幂等性，并由图保证每个机构或股票键只对应一个节点。


# %%
def ensure_neo4j_constraints(session) -> None:
    """创建持仓图所需的约束。"""
    constraints = [
        "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Institution) REQUIRE i.cik IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Stock) REQUIRE s.cusip IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Sector) REQUIRE s.name IS UNIQUE",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (s:GraphSnapshot) REQUIRE s.name IS UNIQUE",
    ]
    for constraint in constraints:
        session.run(constraint).consume()


# %% [markdown]
# <a id="holdings-subgraph-reset"></a>
#
# ### 重置持仓子图
#
# 只替换此数据生成器负责的标签，保留本章其他无关图数据。


# %%
def clear_holdings_subgraph(session) -> None:
    """只清除 13F 数据生成器负责的节点标签。"""
    session.run("MATCH (n) WHERE n:Institution OR n:Stock OR n:Sector DETACH DELETE n").consume()


# %%
def build_graph_snapshot(holding_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """记录源文件字节、队列策略、报告期和图计数。

    下游使用者从该节点读取自己的截止日期，无需重复写入。`03_graph_rag_qa` 曾固定使用字面值
    "2026-02-17"，数据文件一旦更新到下一季度就会失效；`latest_available_from` 由生产者
    只写入一次，记录的就是这一事实。
    """
    periods = sorted({row["report_date"] for row in holding_rows})
    return {
        "name": "ch23_13f",
        "source_sha256": SOURCE_SHA256,
        "source_rows": SOURCE_ROWS,
        "formation_report_date": periods[0],
        "latest_report_date": periods[-1],
        "latest_available_from": max(row["available_from"] for row in holding_rows),
        "report_period_count": len(periods),
        "institution_count": len(data_institutions),
        "stock_count": len(data_stocks),
        "holding_count": len(holding_rows),
        "cohort_policy": "earliest-report-period formation, fixed forward",
        "position_basis": "long equity only; reported put and call rows excluded",
    }


# %%
def read_graph_counts(session) -> dict[str, int]:
    """加载后读取持仓子图的准确计数。"""
    return (
        session.run(
            """
        MATCH (i:Institution) WITH count(i) AS institutions
        MATCH (s:Stock) WITH institutions, count(s) AS stocks
        MATCH (:Institution)-[h:HOLDS]->(:Stock)
        WITH institutions, stocks, count(h) AS holdings
        MATCH (:Stock)-[r:IN_SECTOR]->(:Sector)
        RETURN institutions, stocks, holdings, count(r) AS sector_edges
        """
        )
        .single()
        .data()
    )


# %% [markdown]
# <a id="neo4j-loading-function-2"></a>
#
# ### Neo4j 加载函数
#
# 使用幂等的 `MERGE` 语句将机构、股票和持仓加载到 Neo4j。


# %%
def load_13f_to_neo4j() -> dict:
    """将 13F 数据加载到 Neo4j 数据库。

    返回包含已加载实体和关系数量的统计字典。
    """
    holding_rows = data_holdings_all_periods
    snapshot = build_graph_snapshot(holding_rows)
    print("Loading to Neo4j...")
    with NEO4J_DRIVER.session() as session:
        ensure_neo4j_constraints(session)
        clear_holdings_subgraph(session)
        session.run(INSTITUTION_QUERY, rows=data_institutions).consume()
        session.run(STOCK_QUERY, rows=data_stocks).consume()
        session.run(HOLDING_QUERY, rows=holding_rows).consume()
        session.run(
            "MERGE (s:GraphSnapshot {name: $snapshot.name}) SET s = $snapshot",
            snapshot=snapshot,
        ).consume()
        stats = read_graph_counts(session)
    expected = {
        "institutions": len(data_institutions),
        "stocks": len(data_stocks),
        "holdings": len(holding_rows),
        "sector_edges": len(data_stocks),
    }
    assert stats == expected, f"Neo4j load mismatch: {stats=} {expected=}"
    print(f"Loaded and verified: {stats}")
    print(f"Graph snapshot: {snapshot}")
    return {**stats, **snapshot}


# %%
# 加载到 Neo4j
neo4j_stats = load_13f_to_neo4j()

# %% [markdown]
# <a id="8-summary-statistics"></a>
#
# ## 8. 汇总统计
#
# 这里构建了两个规模不同的图。内存图只保留最新报告期，对应第 4–6 节的查询；Neo4j 包含
# 所有报告期，以便 `03_graph_rag_qa` 回答时点问题。下方每一行都会说明统计的是哪一个图。

# %%
# 计算统计量
n_institutions = len(data_institutions)
n_stocks = len(data_stocks)
n_holdings = len(data_holdings)
n_sectors = len(sectors)

avg_holdings_per_inst = n_holdings / n_institutions if n_institutions > 0 else 0
avg_holders_per_stock = n_holdings / n_stocks if n_stocks > 0 else 0

max_crowding = max(len(h) for h in stock_holder_sets.values()) if stock_holder_sets else 0
most_crowded = []
for c, h in stock_holder_sets.items():
    if len(h) == max_crowding:
        node = graph.get_node(c)
        if node:
            name = node.properties.get("label") or node.properties.get("issuer", c)
            most_crowded.append(name)

max_sim = sim_df.row(0) if len(sim_df) > 0 else None

n_period_holdings = len(data_holdings_all_periods)
n_periods = len({row["report_date"] for row in data_holdings_all_periods})

# %%
summary_rows = [
    ("Data source", data_source),
    ("Institutions", n_institutions),
    ("Stocks", n_stocks),
    ("Sectors", n_sectors),
    ("HOLDS edges in the in-memory graph (latest period)", n_holdings),
    (
        "HOLDS edges in Neo4j",
        f"{n_period_holdings} across {n_periods} report periods",
    ),
    ("Avg holdings per institution (latest period)", f"{avg_holdings_per_inst:.1f}"),
    ("Avg holders per stock (latest period)", f"{avg_holders_per_stock:.1f}"),
    ("Max holders on one stock", f"{max_crowding} of {n_institutions}"),
    ("Stock pairs sharing a holder", len(sim_df)),
    ("Neo4j loaded", "Yes" if NEO4J_DRIVER else "No"),
]
if most_crowded:
    most_crowded.sort()
    summary_rows.insert(8, ("Most crowded stocks", ", ".join(most_crowded[:5])))
if max_sim:
    summary_rows.insert(
        -1,
        (
            "Pairs tied at the highest similarity",
            f"{len(top_group)} at {top_value:.3f}",
        ),
    )
summary_df = pl.DataFrame(
    {"Metric": [r[0] for r in summary_rows], "Value": [str(r[1]) for r in summary_rows]}
)
summary_df

# %% [markdown]
# 上述所有计数均来自实际运行的图，而且都可以通过对平面 13F 表执行 groupby 得到。图的优势
# 在于多跳查询：要查询“通过其他任意持有人与这位管理人的持仓相连的股票”，在图中只需一次遍历，
# 在表格中则需要一连串自连接。表中的内容都不是市场测量——队列由按规模选出的十位管理人和
# 五十只股票组成。

# %% [markdown]
# <a id="9-verification"></a>
#
# ## 9. 验证

# %%
print(f"Data source: {data_source}")
print(f"Neo4j: {'Connected' if NEO4J_DRIVER else 'Not connected'}")
print(f"Graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
print("Queries demonstrated: 4")
print(f"Co-ownership pairs computed: {len(similarities)}")
print()
if most_crowded:
    crowded_str = ", ".join(most_crowded[:3])
    print(f"Highest observed holder count: {crowded_str} ({max_crowding} holders)")
    print("This is descriptive ownership overlap; return effects are not evaluated.")

completion_record = {
    "source_sha256": SOURCE_SHA256,
    "source_rows": SOURCE_ROWS,
    "formation_report_date": neo4j_stats["formation_report_date"],
    "latest_report_date": neo4j_stats["latest_report_date"],
    "latest_available_from": neo4j_stats["latest_available_from"],
    "report_period_count": n_periods,
    "institutions": n_institutions,
    "stocks": n_stocks,
    "holdings_latest": n_holdings,
    "holdings_all_periods": n_period_holdings,
    "sector_edges": neo4j_stats["sector_edges"],
    "graph_nodes": len(graph.nodes),
    "graph_edges": len(graph.edges),
    "shared_holding_pairs": len(similarities),
    "max_holder_count": max_crowding,
    "highest_jaccard": float(max_sim[2]) if max_sim else None,
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
NEO4J_DRIVER.close()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **13F 申报文件构成二部图**：机构通过 HOLDS 边与股票相连，边上携带市值、股数、持仓
#    所属报告期以及信息公开的申报日期。这里保留两个日期，因为环比比较和时点查询所需日期不同；
#    若用其中一个日期回答另一个问题，就会分别导致向前看或季度错位。
#
# 2. **13F 不是完整投资组合，其中的期权记录也不代表持仓。** 申报的发行人看跌期权会在发行人
#    下跌时获利；若把期权与股票合并到同一个 `value` 中，就会使看空观点与看多持仓无法区分。
#    运行结果会打印据此排除的金额；它在申报总额中占比不小，重新纳入后还会改变管理人的规模
#    排名。`22_rag_financial_research/07` 出于同样原因也会排除这些记录。
#
# 3. **图查询可以直接表达持仓关系**：共同持仓、网络路径和多跳行业汇总都可通过单个 Cypher
#    遍历完成；等价的 SQL 则需要对持仓表进行自连接。本 Notebook 不比较 Cypher 与 SQL 的执行时间。
#
# 4. **在最多十位持有人范围内计算的相似度较为粗糙。** 这里的 Jaccard 得分是小整数之比，因此
#    股票对集中在少数几个取值上，排序列表顶部会出现按字母顺序打破的并列。运行结果会报告取得
#    最高值的股票对数量，而不是将其中十对打印成排名。本节没有衡量共同持仓结构是否与收益相关性
#    有关；当前队列规模也不足以识别这种关系。
#
# 5. **证券由 CUSIP 标识，而不是名称。** 管理人在同一季度可能用不同写法表示同一发行人；按
#    `(cusip, issuer)` 对持仓分组会把两种写法作为不同股票纳入队列。Neo4j 会按 CUSIP 执行
#    `MERGE` 并将其合并，因此队列声称的规模会大于图的实际规模；加载数量断言会捕捉这个问题。
#    运行结果会打印发生合并的 CUSIP。
#
# 6. **“图”的两种计数对应两个不同的图。** 内存图保存最新报告期的数据，供第 4–6 节查询；
#    Neo4j 保存所有报告期的数据，供 `03_graph_rag_qa` 使用。汇总表会注明每行统计的是哪个图；
#    `GraphSnapshot` 也会记录相同信息，供下游读取截止日期，而无需重复写入。
#
# **下一步**：参阅 `07_dynamic_kg_temporal`，了解该持仓图如何随时间演变，以及如何据此检测
# 机构持仓变化趋势。
#
# **书中对应内容**：第 23.4 节讨论持仓图特征（拥挤度、聪明钱集中度、持仓 HHI、共同持仓
# Jaccard）；第 23.7 节讨论知识图谱模式的生产工程设计决策，以及从 EDGAR 增量更新季度数据。
