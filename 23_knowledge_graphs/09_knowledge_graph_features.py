# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,title,-all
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
# <a id="knowledge-graph-features-for-machine-learning"></a>
#
# # 用于机器学习的知识图谱特征
#
# **第 23 章：金融 AI 知识图谱** | 第 23.4 节
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本 Notebook 会查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行本 Notebook：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/09_knowledge_graph_features.py
# > ```
#
#
# 本 Notebook 将本章的真实知识图谱数据转换为机器学习可用的特征。它结合由
# `02_supply_chain_kg_construction.py` 加载到 Neo4j 的供应链图，以及第 4 章机构持仓
# Parquet 文件，生成供下游建模使用的特征矩阵。
#
# **学习目标**：
# - 从真实供应链图中计算网络拓扑特征。
# - 推导供应商集中度和竞争风险敞口指标。
# - 根据真实 13F 持仓构建机构拥挤度信号。
# - 构建结合运营风险与持仓风险的跨图特征。
# - 以宽表和长表形式输出特征矩阵，供下游机器学习使用。
#
# **书中对应内容**：第 23 章第 23.4 节（从图到机器学习特征）
#
# **前置条件**：先运行 `02_supply_chain_kg_construction.py`，向 Neo4j 写入数据；确保
# `data/equities/positioning/13f` 下存在 13F Parquet 文件（由
# `data/equities/positioning/13f_download.py` 生成）。

# %%
"""用于机器学习的知识图谱特征：将知识图谱数据转换为机器学习可用的特征。"""

from __future__ import annotations

import json
import os
from datetime import date
from hashlib import sha256
from logging import getLogger

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap

from data import load_institutional_holdings_13f
from utils.paths import get_chapter_dir, get_output_dir
from utils.style import add_message_title, ml4t_diverging, show_with_alt

getLogger("matplotlib.font_manager").setLevel("ERROR")

# %% tags=["parameters"]
# 生产环境默认值；测试时由 Papermill 覆盖
N_COMPANIES = 0  # 0 = all available
# 持仓特征的时点截止日期。留空时，使用下方数据文件中最新完整 13F 报告期的信息公开日期。允许
# 覆盖为更早的日期；更晚的日期没有对应数据。
CUTOFF_DATE = ""
# 02_supply_chain_kg_construction 会以此名称记录其写入的图。
SUPPLY_SNAPSHOT_NAME = "ch23_supply_chain"

# %%
OUTPUT_DIR = get_output_dir(23, "knowledge_graph_features")
print(f"Output target: {OUTPUT_DIR.name}")

# %%
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")


# %% [markdown]
# <a id="name-normalization"></a>
#
# ### 名称规范化
#
# 跨数据集连接（供应链公司名称与 13F 发行人名称）需要统一格式。此函数会统一大小写和标点，
# 并将常见公司后缀（CORPORATION→CORP、INCORPORATED→INC）归并为可比较的单一词项。


# %%
def normalize_name(value: str) -> str:
    """规范化名称，以便进行跨数据集连接。"""
    aliases = {
        "LABORATORIES": "LABS",
        "LABORATORY": "LAB",
        "CORPORATION": "CORP",
        "COMPANY": "CO",
        "INCORPORATED": "INC",
    }
    tokens = []
    for token in "".join(ch if ch.isalnum() else " " for ch in value.upper()).split():
        tokens.append(aliases.get(token, token))
    return "".join(tokens)


# %% [markdown]
# <a id="1-load-the-real-supply-chain-graph"></a>
#
# ## 1. 加载真实供应链图
#
# 直接从 Neo4j 读取供应链图。本 Notebook 需要使用上一案例 Notebook 构建的真实图，而不是在
# 此处构建合成网络。


# %%
COMPANY_QUERY = """
MATCH (c:Company)
WHERE EXISTS { MATCH (c)-[:HAS_SUPPLIER|COMPETES_WITH|HAS_CUSTOMER]->() }
RETURN DISTINCT c.name AS company
ORDER BY company
"""
RELATIONSHIP_QUERY = """
    CALL () {
        MATCH (c:Company)-[:HAS_SUPPLIER]->(s:Supplier)
        RETURN c.name AS company, 'HAS_SUPPLIER' AS predicate, s.name AS related
        UNION ALL
        MATCH (c:Company)-[:COMPETES_WITH]->(peer:Company)
        RETURN c.name AS company, 'COMPETES_WITH' AS predicate, peer.name AS related
        UNION ALL
        MATCH (c:Company)-[:HAS_CUSTOMER]->(cust:Customer)
        RETURN c.name AS company, 'HAS_CUSTOMER' AS predicate, cust.name AS related
    }
    RETURN company, predicate, related
    ORDER BY company, predicate, related
"""

# %% [markdown]
# <a id="the-snapshot-guard"></a>
#
# ### 快照校验
#
# 本 Notebook 读取的图必须是 `02_supply_chain_kg_construction` 写入的图，而不是部分运行或
# 其他修订版本遗留下来的图。02 会在读回图数据时记录其身份：排序后的关系行 SHA-256、各类边
# 的数量、公司数，以及所加载抽取缓存的内容哈希。本 Notebook 会独立查询图并进行比较。
#
# 两次读取都来自同一个数据库，因此仅仅结果一致只能说明图在 02 运行后没有变化。缓存哈希则将
# 图与外部内容关联起来：即本仓库提交的伴随元数据。若图使用了另一份抽取结果构建，即使图内部
# 自洽，也会在此校验中失败。
#
# 此校验的旧版本在本文件中直接写入预期计数和哈希字面值；这意味着每次修改 02 后，都必须手动
# 将更改复制到这里，否则本章就无法按文档规定的顺序运行。

# %%
SUPPLY_CACHE_META_PATH = (
    get_chapter_dir(23) / "output" / "supply_chain_cache" / "extracted_triples.meta.json"
)


def read_supply_snapshot(session) -> dict[str, object]:
    """读取 02 为其写入的图记录的身份信息。"""
    record = session.run(
        "MATCH (s:SupplyGraphSnapshot {name: $name}) RETURN properties(s) AS props",
        name=SUPPLY_SNAPSHOT_NAME,
    ).single()
    if record is None:
        raise RuntimeError(
            f"Neo4j holds no SupplyGraphSnapshot named {SUPPLY_SNAPSHOT_NAME}. "
            "Run 02_supply_chain_kg_construction.py first."
        )
    return dict(record["props"])


def validate_supply_snapshot(
    companies: list[str], relationships: list[dict[str, str]], snapshot: dict[str, object]
) -> str:
    """将此处读取的图与 02 记录的身份信息核对，并返回其哈希。"""
    relationship_lines = [
        f"{row['company']}\t{row['predicate']}\t{row['related']}" for row in relationships
    ]
    graph_sha256 = sha256("\n".join(relationship_lines).encode()).hexdigest()
    actual_counts = (
        pl.DataFrame(relationships)
        .group_by("predicate")
        .len()
        .sort("predicate")
        .to_dict(as_series=False)
    )
    actual_count_map = dict(zip(actual_counts["predicate"], actual_counts["len"], strict=True))
    expected_counts = {
        "HAS_SUPPLIER": snapshot["supplier_edges"],
        "COMPETES_WITH": snapshot["competitor_edges"],
        "HAS_CUSTOMER": snapshot["customer_edges"],
    }
    cache_meta = json.loads(SUPPLY_CACHE_META_PATH.read_text())

    problems = []
    if graph_sha256 != snapshot["graph_sha256"]:
        problems.append(
            f"content sha256 {graph_sha256[:12]} against {snapshot['graph_sha256'][:12]}"
        )
    if len(companies) != snapshot["company_count"]:
        problems.append(f"{len(companies)} companies against {snapshot['company_count']}")
    if actual_count_map != expected_counts:
        problems.append(f"edge classes {actual_count_map} against {expected_counts}")
    if cache_meta["content_hash"] != snapshot["cache_content_hash"]:
        problems.append(
            f"extraction cache {cache_meta['content_hash'][:12]} against the "
            f"{str(snapshot['cache_content_hash'])[:12]} the graph was built from"
        )
    if problems:
        raise RuntimeError(
            "The Neo4j supply graph does not match the snapshot 02 recorded: "
            + "; ".join(problems)
            + ". Re-run 02_supply_chain_kg_construction.py."
        )
    return graph_sha256


# %% [markdown]
# 面向读者的加载器只读。它会在执行快照校验前规范空白字符，避免连接细节影响图的身份。


# %%
def fetch_supply_relationships() -> tuple[list[str], pl.DataFrame, dict[str, object], str]:
    """加载并绑定经过签名校验的供应链关系快照。"""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("Install project dependencies to enable Neo4j support.") from exc
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
    except Exception as exc:
        raise RuntimeError(f"Neo4j is unavailable at {NEO4J_URI}.") from exc
    with driver.session() as session:
        snapshot = read_supply_snapshot(session)
        companies = [
            " ".join(record["company"].split())
            for record in session.run(COMPANY_QUERY)
            if record["company"]
        ]
        relationships = [
            {
                "company": " ".join(record["company"].split()),
                "predicate": record["predicate"],
                "related": " ".join(record["related"].split()),
            }
            for record in session.run(RELATIONSHIP_QUERY)
            if record["company"] and record["related"]
        ]
    driver.close()
    if not companies or not relationships:
        raise RuntimeError(
            "No supply-chain relationships found in Neo4j. Run 02_supply_chain_kg_construction.py first."
        )
    graph_sha256 = validate_supply_snapshot(companies, relationships, snapshot)
    return companies, pl.DataFrame(relationships), snapshot, graph_sha256


# %%
source_companies, supply_rel_df, SUPPLY_SNAPSHOT, SUPPLY_GRAPH_SHA256 = fetch_supply_relationships()
if N_COMPANIES > 0:
    source_companies = source_companies[:N_COMPANIES]
    supply_rel_df = supply_rel_df.filter(pl.col("company").is_in(source_companies))

print(f"Supply graph source companies: {len(source_companies)}")
print(f"Supply graph relationships: {len(supply_rel_df)}")
print(
    f"Snapshot {SUPPLY_SNAPSHOT_NAME} verified: sha256 {SUPPLY_GRAPH_SHA256[:12]}, "
    f"extractor {SUPPLY_SNAPSHOT['extractor']}, "
    f"cache {str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}"
)
supply_rel_df.head(10)


# %% [markdown]
# <a id="2-build-an-in-memory-graph"></a>
#
# ## 2. 构建内存图
#
# 将 Neo4j 关系转换为 NetworkX 图，以便在 Python 中计算中心性和依赖度指标。


# %%
def build_supply_graph(
    relationships: pl.DataFrame, focal_companies: list[str]
) -> tuple[nx.MultiDiGraph, set[str]]:
    """根据加载的供应链关系构建有向图。"""
    graph = nx.MultiDiGraph()
    focal_set = set(focal_companies)

    for company in focal_companies:
        graph.add_node(company, node_type="company", focal_company=True)

    for row in relationships.iter_rows(named=True):
        company = row["company"]
        related = row["related"]
        predicate = row["predicate"]
        if predicate == "HAS_SUPPLIER":
            node_type = "supplier"
        elif predicate == "HAS_CUSTOMER":
            node_type = "customer"
        else:
            node_type = "company"
        graph.add_node(
            related,
            node_type=graph.nodes[related]["node_type"] if related in graph else node_type,
            focal_company=related in focal_set,
        )
        if related in focal_set:
            graph.nodes[related]["focal_company"] = True
        graph.add_edge(company, related, edge_type=predicate)

    return graph, focal_set


# %%
supply_graph, focal_companies = build_supply_graph(supply_rel_df, source_companies)
print(
    f"Graph built: {supply_graph.number_of_nodes()} nodes, {supply_graph.number_of_edges()} edges"
)


# %% [markdown]
# <a id="3-load-the-real-holdings-artifacts"></a>
#
# ## 3. 加载真实持仓数据文件
#
# 使用第 4 章的原始 13F 持仓面板构建持仓特征并匹配公司。每个衍生字段都会按声明的截止日期重新计算。


# %%
def load_holdings_artifact() -> pl.DataFrame:
    """通过 ml4t-data 加载器读取第 4 章的真实持仓面板。"""
    return load_institutional_holdings_13f()


# %%
holdings_raw_df = load_holdings_artifact()
holdings_df = holdings_raw_df.filter(pl.col("put_call").is_null())
print(f"13F holdings rows: {len(holdings_raw_df)} raw, {len(holdings_df)} long-equity")


# %% [markdown]
# <a id="report-periods-and-the-as-of-date"></a>
#
# ### 报告期和时点日期
#
# 13F 记录包含两个日期：`report_date` 是持仓所属季度的期末，`filing_date` 是报告提交至 EDGAR
# 的日期。本 Notebook 中所有时点问题都需要这两个日期。报告期用于将管理人的持仓归并为可比快照；
# 该期内最晚的申报日期则代表快照信息变得可知的时间，也是截止日期必须遵守的时间。
#
# 根据 `report_date` 推导报告期也消除了启发式处理。旧版本会将相距不超过 14 天的申报日期合并，
# 而这种合并会连锁延伸：一串相邻间隔均为 14 天的日期会被无限合并；生成的标签还会用申报日期
# 替代数据文件已经记录的季度末日期。
#
# 某个报告期存在，不等于该报告期已经完整。13F 会在一段时间内陆续提交，下载器会保留部分申报
# 的季度而不是将其丢弃，因此在申报季生成的数据文件可能包含一个只覆盖部分机构面板的最新报告期。
# 若直接纳入该报告期，尚未申报的机构就会被误读为退出持仓：持有人数量和持仓价值下降，换手上升，
# 但这些变化都只是数据文件边界造成的。此处只有在面板中的所有机构都已提交申报时，才会纳入该期。
#
# 覆盖度根据所有申报文件统计，包括期权记录，因为一个季度内只报告看跌期权和看涨期权的机构也
# 确实提交了申报。特征仍只根据股票多头记录计算。


# %%
def report_period_calendar(holdings: pl.DataFrame) -> pl.DataFrame:
    """每个 SEC 报告期一行：记录最后一份申报何时提交以及有哪些机构提交。"""
    return (
        holdings.group_by("report_date")
        .agg(
            pl.col("filing_date").min().alias("first_filed"),
            pl.col("filing_date").max().alias("available_from"),
            pl.col("cik").n_unique().alias("institutions"),
        )
        .sort("report_date")
    )


def complete_report_periods(periods: pl.DataFrame, panel_size: int) -> pl.DataFrame:
    """机构面板中的所有机构都已提交申报的报告期。"""
    return periods.filter(pl.col("institutions") == panel_size)


def public_report_periods(periods: pl.DataFrame, cutoff_date: str) -> list[date]:
    """在这些报告期中，所有申报都已于截止日期前提交的报告期。"""
    cutoff = date.fromisoformat(cutoff_date)
    return [
        row["report_date"]
        for row in periods.iter_rows(named=True)
        if row["available_from"] <= cutoff
    ]


# %%
PANEL_SIZE = holdings_raw_df.get_column("cik").n_unique()
REPORT_PERIODS = report_period_calendar(holdings_raw_df)
COMPLETE_PERIODS = complete_report_periods(REPORT_PERIODS, PANEL_SIZE)
_partial = REPORT_PERIODS.filter(pl.col("institutions") < PANEL_SIZE)
assert not COMPLETE_PERIODS.is_empty(), (
    f"no report period carries all {PANEL_SIZE} institutions in the panel"
)
LATEST_AVAILABLE = COMPLETE_PERIODS.get_column("available_from").max().isoformat()
if not CUTOFF_DATE:
    CUTOFF_DATE = LATEST_AVAILABLE
    print(f"CUTOFF_DATE resolved from the artifact: {CUTOFF_DATE}")
else:
    assert CUTOFF_DATE <= LATEST_AVAILABLE, (
        f"CUTOFF_DATE {CUTOFF_DATE} is after {LATEST_AVAILABLE}, the date the newest "
        "complete report period became public. Nothing exists to answer as of then."
    )
    print(f"CUTOFF_DATE overridden to {CUTOFF_DATE} (artifact reaches {LATEST_AVAILABLE})")

PUBLIC_PERIODS = public_report_periods(COMPLETE_PERIODS, CUTOFF_DATE)
assert len(PUBLIC_PERIODS) >= 2, (
    f"only {len(PUBLIC_PERIODS)} complete report period(s) are public at {CUTOFF_DATE}; "
    "the change and churn features need a prior period to compare against"
)
# 每家机构每期只提交一份申报，才能让每个报告期成为快照而不是累加值；若申报文件是原始文件的修订，
# 下方所有计数都会失效。
_per_period = holdings_raw_df.group_by(["cik", "report_date"]).agg(
    pl.col("filing_date").n_unique().alias("filing_dates")
)
assert _per_period.filter(pl.col("filing_dates") > 1).is_empty(), (
    "an institution filed more than once for the same report period"
)
print(f"Institution panel: {PANEL_SIZE}")
print(REPORT_PERIODS)
print(f"Periods dropped for incomplete coverage: {_partial.height}")
print(f"Report periods public at {CUTOFF_DATE}: {[p.isoformat() for p in PUBLIC_PERIODS]}")


# %% [markdown]
# <a id="the-coverage-gate-exercised"></a>
#
# ### 覆盖门槛的实际检验
#
# 磁盘上的数据文件在每个报告期都完整，因此上述规则对当前数据不起作用；如果规则有误，也不会
# 显现。暂时扣留一家机构的最新申报，可以模拟申报季期间下载的数据状态；日历此时必须排除该报告期。

# %%
_held_back = holdings_raw_df.get_column("cik").unique().sort().first()
# 从门槛当前纳入的最新报告期扣留申报，而不是从数据文件中的最新报告期扣留。如果数据文件本身
# 已处于申报季中期，两者并不相同；若从门槛已排除的报告期扣留申报，则无法证明任何事情。
_target_period = COMPLETE_PERIODS.get_column("report_date").max()
_mid_season = holdings_raw_df.filter(
    ~((pl.col("cik") == _held_back) & (pl.col("report_date") == _target_period))
)
_mid_season_periods = (
    complete_report_periods(report_period_calendar(_mid_season), PANEL_SIZE)
    .get_column("report_date")
    .to_list()
)
assert _target_period not in _mid_season_periods, (
    f"a period missing {_held_back} was still admitted as complete"
)
assert len(_mid_season_periods) == len(COMPLETE_PERIODS) - 1, (
    "withholding one filing changed more than the period it was withheld from"
)
print(
    f"With institution {_held_back} withheld from {_target_period.isoformat()}, that "
    f"period is excluded and {len(_mid_season_periods)} complete periods remain"
)


# %% [markdown]
# <a id="4-match-the-two-graphs"></a>
#
# ## 4. 匹配两张图
#
# 使用规范化后的发行人名称，将供应链公司与持仓股票范围连接起来。这样，跨图特征只会涉及两个
# 真实数据集中都存在的名称。


# %% [markdown]
# 优先使用规范化后的名称进行精确匹配。只有所有前缀匹配候选项都对应同一个 CUSIP 时才接受该
# 匹配；若候选项存在歧义，则保持缺失。


# %%
def resolve_company_match(
    entity: str,
    stock_records: list[dict[str, str]],
    by_norm: dict[str, list[dict[str, str]]],
) -> tuple[dict[str, str] | None, str, int]:
    """以审慎方式解析一家公司的匹配关系，并报告判定结果。"""
    norm = normalize_name(entity)
    exact = by_norm.get(norm, [])
    candidates = exact or [
        record
        for record in stock_records
        if record["norm"] and (record["norm"].startswith(norm) or norm.startswith(record["norm"]))
    ]
    candidate_cusips = sorted({record["cusip"] for record in candidates})
    match = candidates[0] if len(candidate_cusips) == 1 else None
    if match and exact:
        method = "exact"
    elif match:
        method = "unique_prefix"
    elif candidates:
        method = "ambiguous"
    else:
        method = "unmatched"
    return match, method, len(candidate_cusips)


# %% [markdown]
# 查询范围本身符合截止日期约束：首次出现在声明日期之后的发行人不能成为映射候选项。


# %%
def build_company_mapping(
    companies: list[str], holdings: pl.DataFrame, cutoff_date: str
) -> pl.DataFrame:
    """将供应链公司映射到符合截止日期约束的持仓发行人。"""
    cutoff = pl.lit(cutoff_date).str.to_date()
    issuer_lookup = (
        holdings.filter(pl.col("filing_date") <= cutoff)
        .select(["cusip", "issuer"])
        .unique()
        .rename({"issuer": "issuer_name"})
        .with_columns(
            pl.col("issuer_name").map_elements(normalize_name, return_dtype=pl.String).alias("norm")
        )
        .sort(["norm", "cusip", "issuer_name"])
    )
    stock_records = issuer_lookup.to_dicts()
    by_norm: dict[str, list[dict[str, str]]] = {}
    for record in stock_records:
        if record["norm"]:
            by_norm.setdefault(record["norm"], []).append(record)

    records = []
    for entity in companies:
        match, method, candidate_count = resolve_company_match(entity, stock_records, by_norm)
        records.append(
            {
                "entity": entity,
                "cusip": match["cusip"] if match else None,
                "issuer_name": match["issuer_name"] if match else None,
                "match_method": method,
                "candidate_count": candidate_count,
            }
        )
    return pl.DataFrame(records).sort("entity")


# %%
company_mapping = build_company_mapping(source_companies, holdings_df, CUTOFF_DATE)
matched_companies = company_mapping.filter(pl.col("cusip").is_not_null())
print(f"Cross-graph matches: {len(matched_companies)} of {len(company_mapping)} supply companies")
print(company_mapping.group_by("match_method").len().sort("match_method"))
company_mapping


# %% [markdown]
# <a id="5-supply-graph-features"></a>
#
# ## 5. 供应链图特征
#
# 直接从真实供应链图中计算结构特征。


# %%
def compute_topology_features(graph: nx.MultiDiGraph, companies: list[str]) -> pl.DataFrame:
    """计算目标公司的中心性和度数特征。"""
    if not companies:
        return pl.DataFrame({"entity": []})

    simple_graph = nx.DiGraph(graph)
    undirected = simple_graph.to_undirected()
    pagerank = nx.pagerank(simple_graph.reverse(copy=True), alpha=0.85)
    betweenness = nx.betweenness_centrality(undirected)
    clustering = nx.clustering(undirected)
    in_degree = dict(simple_graph.in_degree())
    out_degree = dict(simple_graph.out_degree())

    return pl.DataFrame(
        {
            "entity": companies,
            "pagerank": [pagerank.get(company, 0.0) for company in companies],
            "betweenness": [betweenness.get(company, 0.0) for company in companies],
            "clustering": [float(clustering.get(company, 0.0)) for company in companies],
            "in_degree": [in_degree.get(company, 0) for company in companies],
            "out_degree": [out_degree.get(company, 0) for company in companies],
        }
    )


# %% [markdown]
# <a id="edge-type-neighbors"></a>
#
# ### 按边类型查找邻居
#
# 返回公司在一种关系类型（供应商、竞争者或客户）下的出向邻居，供依赖度计数特征使用。


# %%
def _outgoing_targets(graph: nx.MultiDiGraph, company: str, edge_type: str) -> list[str]:
    """返回由指定边类型连接的邻居节点。"""
    return [
        target
        for _, target, attrs in graph.out_edges(company, data=True)
        if attrs.get("edge_type") == edge_type
    ]


# %% [markdown]
# <a id="supply-chain-dependency-features"></a>
#
# ### 供应链依赖特征
#
# 计算每家公司的供应商、竞争者和客户数量，以及集中度指标：与其他公司共用的供应商数量、单一
# 来源供应商数量，以及反映多元化不足的依赖度分数。


# %%
def compute_supply_chain_features(graph: nx.MultiDiGraph, companies: list[str]) -> pl.DataFrame:
    """计算依赖度和关系数量特征。"""
    records = []
    for company in companies:
        suppliers = _outgoing_targets(graph, company, "HAS_SUPPLIER")
        competitors = _outgoing_targets(graph, company, "COMPETES_WITH")
        customers = _outgoing_targets(graph, company, "HAS_CUSTOMER")

        supplier_customer_counts = [
            sum(
                attrs.get("edge_type") == "HAS_SUPPLIER"
                for _, _, attrs in graph.in_edges(supplier, data=True)
            )
            for supplier in suppliers
        ]
        shared_suppliers = sum(count > 1 for count in supplier_customer_counts)
        single_source_suppliers = sum(count <= 1 for count in supplier_customer_counts)
        supplier_dependency_score = float(
            np.mean([1 / count for count in supplier_customer_counts]) if suppliers else 0.0
        )
        supplier_overlap_ratio = shared_suppliers / len(suppliers) if suppliers else 0.0

        records.append(
            {
                "entity": company,
                "n_suppliers": len(suppliers),
                "n_competitors": len(competitors),
                "n_customers": len(customers),
                "shared_supplier_count": shared_suppliers,
                "single_source_count": single_source_suppliers,
                "supplier_overlap_ratio": supplier_overlap_ratio,
                "supplier_dependency_score": supplier_dependency_score,
            }
        )

    return pl.DataFrame(records)


# %%
topology_df = compute_topology_features(supply_graph, source_companies)
supply_features_df = compute_supply_chain_features(supply_graph, source_companies)
print("Topology features:")
print(topology_df)
print("\nSupply-chain features:")
print(supply_features_df)


# %% [markdown]
# <a id="6-holdings-features"></a>
#
# ## 6. 持仓特征
#
# 将真实 13F 持仓汇总为拥挤度和集中度特征，适用于与供应链图重叠的名称。拥挤度和共同持仓均
# 根据 `CUTOFF_DATE` 时最新的、已全部公开的报告期计算——这是一个时点可交易快照，而不是跨季度
# 求和结果。（由于只物化了单个图快照，第 8 节中的供应链时序特征保持为零基线。）


# %%
def build_holdings_snapshots(
    holdings: pl.DataFrame, public_periods: list[date]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """返回最新两个已公开报告期中每家机构的持仓。"""
    latest_period, prior_period = public_periods[-1], public_periods[-2]
    aggregation = [
        pl.max("filing_date").alias("filing_date"),
        pl.sum("value_thousands").alias("value_thousands"),
        pl.sum("shares").alias("shares"),
    ]
    latest = (
        holdings.filter(pl.col("report_date") == latest_period)
        .group_by(["cik", "cusip", "issuer"])
        .agg(aggregation)
    )
    prior = (
        holdings.filter(pl.col("report_date") == prior_period)
        .group_by(["cik", "cusip", "issuer"])
        .agg(aggregation)
    )
    return latest, prior


# %% [markdown]
# 分别汇总最新期和前一期快照，从而得到符合截止日期约束的持有人广度、集中度和价值变化字段。
#
# `inst_coverage_pct` 除以面板中的机构数量，因此它的可能值是从 0 到面板机构数的整数比例，
# 本质上只是换了尺度的持有人数量。`crowding_score` 将同一持有人数量除以所有证券持有人数的
# 中位数，因此本质上仍是同一个计数。打印时会同时给出各自的分母，而不会让它们看起来像连续指标。
#
# 分母是机构面板，按所有申报统计。如果只根据股票多头记录计数，某位管理人在某一期只报告看跌
# 期权和看涨期权时，分母就会缩小；于是面板中其他机构持有的股票会被误读为已实现全覆盖。


# %%
def compute_stock_ownership_stats(
    latest_positions: pl.DataFrame, prior_positions: pl.DataFrame, panel_size: int
) -> pl.DataFrame:
    """汇总时点股票持仓统计量。"""
    long_equity_filers = latest_positions.get_column("cik").n_unique()
    print(
        f"Institution panel: {panel_size}; reporting long equity in the latest "
        f"public period: {long_equity_filers}"
    )
    latest_stats = latest_positions.group_by("cusip").agg(
        pl.col("cik").n_unique().alias("n_holders"),
        pl.col("value_thousands").sum().alias("total_value_thousands"),
        pl.col("value_thousands").max().alias("max_holder_value_thousands"),
        ((pl.col("value_thousands") / pl.col("value_thousands").sum()).pow(2).sum()).alias(
            "ownership_hhi"
        ),
    )
    prior_values = prior_positions.group_by("cusip").agg(
        pl.col("value_thousands").sum().alias("prior_value_thousands")
    )
    return latest_stats.join(prior_values, on="cusip", how="left").with_columns(
        (pl.col("n_holders") / panel_size).alias("inst_coverage_pct"),
        (pl.col("total_value_thousands") - pl.col("prior_value_thousands")).alias(
            "inst_value_change"
        ),
        pl.when(pl.col("prior_value_thousands") > 0)
        .then(
            100
            * (pl.col("total_value_thousands") - pl.col("prior_value_thousands"))
            / pl.col("prior_value_thousands")
        )
        .otherwise(None)
        .alias("inst_pct_change"),
    )


# %% [markdown]
# 将这些股票层面的字段映射回图中的公司。未匹配公司不会出现在这里，因此在最终左连接中仍为 null。


# %%
def compute_crowding_features(
    holdings: pl.DataFrame,
    mapping: pl.DataFrame,
    public_periods: list[date],
    panel_size: int,
) -> pl.DataFrame:
    """计算时点持仓集中度和候选拥挤度代理指标。"""
    matched = mapping.filter(pl.col("cusip").is_not_null())
    if matched.is_empty():
        return pl.DataFrame({"entity": []})

    latest_positions, prior_positions = build_holdings_snapshots(holdings, public_periods)
    stock_stats = compute_stock_ownership_stats(latest_positions, prior_positions, panel_size)
    median_holders = stock_stats.get_column("n_holders").median() or 1.0
    print(f"Median holders across held securities: {median_holders}")

    crowding = (
        matched.join(stock_stats, on="cusip", how="left")
        .with_columns(
            (pl.col("n_holders") / median_holders).alias("crowding_score"),
            (pl.col("max_holder_value_thousands") / pl.col("total_value_thousands")).alias(
                "top_holder_pct"
            ),
        )
        .select(
            [
                "entity",
                "cusip",
                "issuer_name",
                "n_holders",
                "crowding_score",
                "top_holder_pct",
                "ownership_hhi",
                "inst_coverage_pct",
                "inst_value_change",
                "inst_pct_change",
            ]
        )
    )
    return crowding


# %%
crowding_df = compute_crowding_features(holdings_df, company_mapping, PUBLIC_PERIODS, PANEL_SIZE)
print("Crowding features:")
crowding_df


# %% [markdown]
# <a id="the-coverage-denominator-exercised"></a>
#
# ### 实际检验覆盖率分母
#
# 此数据文件中的每位管理人在每个报告期都有股票多头申报，因此就当前数据而言，机构面板与股票
# 多头申报机构之间的区别并不可见。扣留一位管理人的多头记录，可以模拟其在某个报告期只申报衍生品
# 的情况；检查需要验证两点：覆盖率仍以面板为分母，而使用申报机构数则会得到不同结果。

# %%
_probe_latest, _probe_prior = build_holdings_snapshots(holdings_df, PUBLIC_PERIODS)
_derivatives_only = _probe_latest.get_column("cik").unique().sort().first()
_thin_latest = _probe_latest.filter(pl.col("cik") != _derivatives_only)
_thin_filers = _thin_latest.get_column("cik").n_unique()
_thin_stats = compute_stock_ownership_stats(_thin_latest, _probe_prior, PANEL_SIZE)
_row = _thin_stats.sort(["n_holders", "cusip"], descending=[True, False]).row(0, named=True)
if _row["inst_coverage_pct"] != _row["n_holders"] / PANEL_SIZE:
    raise RuntimeError("inst_coverage_pct is not dividing by the institution panel")
if _row["n_holders"] / _thin_filers == _row["inst_coverage_pct"]:
    raise RuntimeError(
        "withholding one manager did not change the long-equity filer count, so this "
        "check cannot tell the two denominators apart"
    )
print(
    f"With {_derivatives_only} reporting no long equity, {_thin_filers} of {PANEL_SIZE} "
    f"managers appear in the slice; the most widely held security reads "
    f"{_row['inst_coverage_pct']:.1%} against the panel and "
    f"{_row['n_holders'] / _thin_filers:.1%} against the filers"
)


# %% [markdown]
# <a id="7-co-ownership-similarity"></a>
#
# ## 7. 共同持仓相似度
#
# 衡量同时存在于两个数据集中的名称之间的机构持有人重叠程度。


# %%
def build_holder_sets(
    latest_positions: pl.DataFrame, matched_cusips: list[str]
) -> dict[str, set[str]]:
    """返回匹配证券的持有人 CIK 集合。"""
    holders_by_cusip: dict[str, set[str]] = {}
    matched_positions = latest_positions.filter(pl.col("cusip").is_in(matched_cusips))
    rows = matched_positions.group_by("cusip").agg(pl.col("cik")).sort("cusip")
    for row in rows.iter_rows(named=True):
        holders_by_cusip[row["cusip"]] = set(row["cik"])
    return holders_by_cusip


# %% [markdown]
# 在不重复的匹配 CUSIP 范围内计算 Jaccard 重叠度。因此，同一证券的多个图别名不会被重复计为比较对象。


# %%
def summarize_coownership(
    cusip: str, holders_by_cusip: dict[str, set[str]], matched_cusips: list[str]
) -> tuple[float, int]:
    """汇总一只证券与匹配比较对象之间的重叠情况。"""
    holders = holders_by_cusip.get(cusip, set())
    jaccards = []
    for peer_cusip in matched_cusips:
        if peer_cusip == cusip:
            continue
        peer_holders = holders_by_cusip.get(peer_cusip, set())
        union = len(holders | peer_holders)
        jaccards.append(len(holders & peer_holders) / union if union else 0.0)
    average = float(np.mean(jaccards)) if jaccards else 0.0
    return average, sum(value > 0.5 for value in jaccards)


# %% [markdown]
# 对每个匹配的图实体使用相同的比较对象范围，并且只将实体别名保留为独立图行，绝不将其重复计为比较对象。


# %%
def compute_coownership_similarity(
    holdings: pl.DataFrame, mapping: pl.DataFrame, public_periods: list[date]
) -> pl.DataFrame:
    """在匹配范围内按时点计算 Jaccard 共同持仓相似度。

    持有人集合来自截止日期时最新的已公开报告期（与拥挤度特征保持一致），而不是没有日期的边表，
    因此相似度反映的是单个可交易持仓快照。
    """
    matched = mapping.filter(pl.col("cusip").is_not_null()).select(["entity", "cusip"])
    if matched.height <= 1:
        return pl.DataFrame(
            [
                {
                    "entity": row["entity"],
                    "avg_coownership_jaccard": 0.0,
                    "n_similar_stocks": 0,
                }
                for row in matched.iter_rows(named=True)
            ]
        )

    matched_cusips = matched.get_column("cusip").unique().sort().to_list()
    latest_positions, _ = build_holdings_snapshots(holdings, public_periods)
    holders_by_cusip = build_holder_sets(latest_positions, matched_cusips)

    records = []
    for row in matched.iter_rows(named=True):
        average, similar_count = summarize_coownership(
            row["cusip"], holders_by_cusip, matched_cusips
        )
        records.append(
            {
                "entity": row["entity"],
                "avg_coownership_jaccard": average,
                "n_similar_stocks": similar_count,
            }
        )

    return pl.DataFrame(records)


# %%
similarity_df = compute_coownership_similarity(holdings_df, company_mapping, PUBLIC_PERIODS)
print("Co-ownership similarity:")
similarity_df


# %% [markdown]
# <a id="8-temporal-features"></a>
#
# ## 8. 时序特征
#
# 预备的供应链图仍然只是单个抽取快照，因此供应网络字段（`relationship_churn`、
# `centrality_momentum`、`supplier_change`）保持明确的零基线。相比之下，机构持仓图跨越
# 多个季度报告期：这使我们能够根据 `PUBLIC_PERIODS` 已记录的 `CUTOFF_DATE` 时已公开报告期，
# 计算各实体的持仓变化特征。

# %% [markdown]
# <a id="ownership-temporal-features"></a>
#
# ### 持仓时序特征
#
# 对每个匹配实体，跨已公开报告期计算以下三个指标：
#
# - `ownership_churn`：连续报告期持有人集合 Jaccard 相似度均值的 1 − 该值（数值越高，机构
#   持有人基础变化越频繁）。
# - `position_value_cv`：各报告期申报持仓总价值的变异系数（数值越高，美元金额波动越大）。
# - `new_holders_recent`：最新报告期中此前一期没有的 CIK 数量（机构新增持仓的原始计数）。


# %%
def build_vintage_snapshots(
    holdings: pl.DataFrame, periods: list[date], cusips: list[str]
) -> tuple[dict[date, dict[str, set[str]]], dict[date, dict[str, float]]]:
    """按报告期返回各 CUSIP 的持有人集合和申报持仓总价值。"""
    holders_per_period: dict[date, dict[str, set[str]]] = {}
    value_per_period: dict[date, dict[str, float]] = {}
    for period in periods:
        snapshot = holdings.filter(pl.col("report_date") == period).filter(
            pl.col("cusip").is_in(cusips)
        )
        holders: dict[str, set[str]] = {}
        values: dict[str, float] = {}
        for row in (
            snapshot.group_by("cusip")
            .agg([pl.col("cik"), pl.col("value_thousands").sum().alias("total_value")])
            .iter_rows(named=True)
        ):
            holders[row["cusip"]] = set(row["cik"])
            values[row["cusip"]] = float(row["total_value"] or 0.0)
        holders_per_period[period] = holders
        value_per_period[period] = values
    return holders_per_period, value_per_period


# %% [markdown]
# 按证券汇总，可使连续期比较、价值变动和最新持有人计算清晰且可独立检验。


# %%
def summarize_ownership_history(
    cusip: str,
    vintage_dates: list[date],
    holders_per_vintage: dict[date, dict[str, set[str]]],
    value_per_vintage: dict[date, dict[str, float]],
) -> dict[str, float | int]:
    """汇总一只证券的持仓历史。"""
    jaccards = []
    for earlier, later in zip(vintage_dates, vintage_dates[1:], strict=False):
        earlier_holders = holders_per_vintage[earlier].get(cusip, set())
        later_holders = holders_per_vintage[later].get(cusip, set())
        union = len(earlier_holders | later_holders)
        jaccards.append(len(earlier_holders & later_holders) / union if union else 0.0)
    values = [value_per_vintage[vintage].get(cusip, 0.0) for vintage in vintage_dates]
    mean_value = float(np.mean(values))
    latest_holders = holders_per_vintage[vintage_dates[-1]].get(cusip, set())
    prior_holders = holders_per_vintage[vintage_dates[-2]].get(cusip, set())
    return {
        "ownership_churn": float(1.0 - np.mean(jaccards)) if jaccards else 0.0,
        "position_value_cv": float(np.std(values)) / mean_value if mean_value > 0 else 0.0,
        "new_holders_recent": len(latest_holders - prior_holders),
    }


# %% [markdown]
# 对每个匹配的图实体应用相同的历史汇总。未匹配实体会有意略过，并在最终左连接后保持为 null。


# %%
def compute_ownership_temporal_features(
    holdings: pl.DataFrame, mapping: pl.DataFrame, vintage_dates: list[date]
) -> pl.DataFrame:
    """跨报告期计算各实体的持仓变化指标。"""
    matched = mapping.filter(pl.col("cusip").is_not_null()).select(["entity", "cusip"])
    if len(vintage_dates) < 2:
        return pl.DataFrame(
            [
                {
                    "entity": row["entity"],
                    "ownership_churn": 0.0,
                    "position_value_cv": 0.0,
                    "new_holders_recent": 0,
                }
                for row in matched.iter_rows(named=True)
            ]
        )

    matched_cusips = matched.get_column("cusip").to_list()
    holders_per_vintage, value_per_vintage = build_vintage_snapshots(
        holdings, vintage_dates, matched_cusips
    )

    sorted_vintages = sorted(vintage_dates)
    records = []
    for row in matched.iter_rows(named=True):
        records.append(
            {
                "entity": row["entity"],
                **summarize_ownership_history(
                    row["cusip"],
                    sorted_vintages,
                    holders_per_vintage,
                    value_per_vintage,
                ),
            }
        )
    return pl.DataFrame(records)


# %% [markdown]
# 将持仓历史与单一版本供应链图的显式零基线连接，同时保留无持仓匹配公司的 null 值。


# %%
def compute_temporal_features(
    companies: list[str],
    holdings: pl.DataFrame | None = None,
    mapping: pl.DataFrame | None = None,
    public_periods: list[date] | None = None,
) -> pl.DataFrame:
    """将供应链零基线字段与报告期持仓变化指标合并。

    由于供应链图只有一个快照，供应链时序字段保持为零；持仓字段则根据声明截止日期时已公开的
    报告期填充。
    """
    base = pl.DataFrame(
        [
            {
                "entity": company,
                "relationship_churn": 0.0,
                "centrality_momentum": 0.0,
                "supplier_change": 0,
            }
            for company in companies
        ]
    )
    if holdings is None or mapping is None or public_periods is None:
        return base.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("ownership_churn"),
            pl.lit(None, dtype=pl.Float64).alias("position_value_cv"),
            pl.lit(None, dtype=pl.Int64).alias("new_holders_recent"),
        )

    ownership = compute_ownership_temporal_features(holdings, mapping, public_periods)
    return base.join(ownership, on="entity", how="left")


# %%
temporal_df = compute_temporal_features(
    source_companies, holdings=holdings_df, mapping=company_mapping, public_periods=PUBLIC_PERIODS
)
print("Temporal features:")
temporal_df


# %% [markdown]
# <a id="9-cross-graph-features"></a>
#
# ## 9. 跨图特征
#
# 将供应链结构与机构持仓指标结合起来。这些透明的交互项是供下游检验的候选代理变量，并非经过
# 测量的因果风险或预测风险估计值。


# %%
def compute_cross_graph_features(
    topology: pl.DataFrame, supply_features: pl.DataFrame, crowding: pl.DataFrame
) -> pl.DataFrame:
    """创建贯穿两个真实数据集的交互项。"""
    combined = topology.join(supply_features, on="entity", how="left").join(
        crowding, on="entity", how="left"
    )
    return combined.select(
        [
            "entity",
            (pl.col("supplier_overlap_ratio") * pl.col("crowding_score")).alias(
                "supply_chain_crowding"
            ),
            (pl.col("supplier_dependency_score") * pl.col("ownership_hhi")).alias(
                "concentrated_dependency_risk"
            ),
            (pl.col("betweenness") * pl.col("n_holders")).alias("systemic_exposure"),
            (pl.col("n_customers") * pl.col("top_holder_pct")).alias("customer_concentration_risk"),
        ]
    )


# %%
cross_graph_df = compute_cross_graph_features(topology_df, supply_features_df, crowding_df)
print("Cross-graph features:")
cross_graph_df


# %% [markdown]
# <a id="10-build-the-complete-feature-matrix"></a>
#
# ## 10. 构建完整特征矩阵


# %%
def build_complete_feature_matrix(
    companies: list[str],
    topology: pl.DataFrame,
    supply_features: pl.DataFrame,
    crowding: pl.DataFrame,
    similarity: pl.DataFrame,
    temporal: pl.DataFrame,
    cross_graph: pl.DataFrame,
) -> pl.DataFrame:
    """将所有特征合并为单一公司层面的矩阵。"""
    features = pl.DataFrame({"entity": companies})
    for frame in [topology, supply_features, crowding, similarity, temporal, cross_graph]:
        features = features.join(frame, on="entity", how="left")
    for column in ["cusip", "issuer_name"]:
        if column not in features.columns:
            features = features.with_columns(pl.lit(None).alias(column))
    ordered = ["entity", "cusip", "issuer_name"]
    ordered.extend(column for column in features.columns if column not in ordered)
    return features.select(ordered).sort("entity")


# %%
all_features = build_complete_feature_matrix(
    source_companies,
    topology_df,
    supply_features_df,
    crowding_df,
    similarity_df,
    temporal_df,
    cross_graph_df,
)

print(f"Complete feature matrix shape: {all_features.shape}")
all_features.head(10)


# %% [markdown]
# <a id="11-feature-diagnostics"></a>
#
# ## 11. 特征诊断


# %% [markdown]
# 特征族会明确列出各自包含的字段。该单元过去按位置切分字段列表；矩阵变化时，这种做法不会
# 报错：无论在上文何处添加、删除或重排字段，每个特征族都会被悄悄错误标记。下方断言确保字段
# 命名确有意义，因为按位置切片会掩盖某个特征族不再覆盖矩阵的情况。

# %%
numeric_cols = [
    column for column in all_features.columns if column not in {"entity", "cusip", "issuer_name"}
]
feature_families = {
    "topology": ["pagerank", "betweenness", "clustering", "in_degree", "out_degree"],
    "supply": [
        "n_suppliers",
        "n_competitors",
        "n_customers",
        "shared_supplier_count",
        "single_source_count",
        "supplier_overlap_ratio",
        "supplier_dependency_score",
    ],
    "holdings": [
        "n_holders",
        "crowding_score",
        "top_holder_pct",
        "ownership_hhi",
        "inst_coverage_pct",
        "inst_value_change",
        "inst_pct_change",
        "avg_coownership_jaccard",
        "n_similar_stocks",
    ],
    "temporal": [
        "relationship_churn",
        "centrality_momentum",
        "supplier_change",
        "ownership_churn",
        "position_value_cv",
        "new_holders_recent",
    ],
    "cross_graph": [
        "supply_chain_crowding",
        "concentrated_dependency_risk",
        "systemic_exposure",
        "customer_concentration_risk",
    ],
}
_assigned = [column for columns in feature_families.values() for column in columns]
assert len(_assigned) == len(set(_assigned)), "a column is claimed by two families"
assert set(_assigned) == set(numeric_cols), (
    "the feature families no longer cover the matrix: "
    f"unassigned {sorted(set(numeric_cols) - set(_assigned))}, "
    f"missing from the matrix {sorted(set(_assigned) - set(numeric_cols))}"
)
coverage_summary = pl.DataFrame(
    [
        {
            "feature_family": family,
            "feature_count": len(columns),
            "complete_companies": all_features.select(columns).drop_nulls().height,
        }
        for family, columns in feature_families.items()
    ]
)
coverage_summary

# %% [markdown]
# 两两相关性可以在下游模型拟合前揭示可能冗余的特征。每个相关系数仅使用该特征对都有观测值的公司。

# %%
correlation_records = []
for i, left in enumerate(numeric_cols):
    for right in numeric_cols[i + 1 :]:
        pair = all_features.select([left, right]).drop_nulls()
        if pair.height < 2:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            correlation = np.corrcoef(pair.get_column(left), pair.get_column(right))[0, 1]
        if np.isfinite(correlation):
            correlation_records.append(
                {
                    "left_feature": left,
                    "right_feature": right,
                    "correlation": float(correlation),
                    "observations": pair.height,
                }
            )

top_correlations = (
    pl.DataFrame(correlation_records)
    .with_columns(pl.col("correlation").abs().alias("absolute_correlation"))
    .sort(
        ["absolute_correlation", "left_feature", "right_feature"], descending=[True, False, False]
    )
    .head(10)
)
top_correlations

# %% [markdown]
# <a id="feature-heatmap"></a>
#
# ### 特征热力图
#
# 选取一组紧凑且易于解释的字段，展示在任一字段上标准化偏差最大的完整证券档案。仅在此诊断中，
# 共享同一 CUSIP 的图别名会被取平均；筛选后的数据行会保留其行标签。
#
# 这些行依据图中随后展示的指标选取，因此极端单元格是按构造就存在的，其幅度不能用于衡量任何
# 结果。该图用于查看极端值出现在哪些字段，以及是否有某家公司在多个字段上同时极端。

# %%
diagnostic_cols = [
    "pagerank",
    "betweenness",
    "n_suppliers",
    "n_competitors",
    "supplier_overlap_ratio",
    "supplier_dependency_score",
    "n_holders",
    "ownership_hhi",
    "avg_coownership_jaccard",
    "ownership_churn",
    "supply_chain_crowding",
    "systemic_exposure",
]
heatmap_frame = (
    all_features.filter(pl.col("cusip").is_not_null())
    .with_columns(pl.col("issuer_name").str.replace_all(r"\s+", " ").str.strip_chars())
    .group_by(["cusip", "issuer_name"])
    .agg([pl.col(column).mean().alias(column) for column in diagnostic_cols])
    .rename({"issuer_name": "entity"})
    .select(["entity", *diagnostic_cols])
    .drop_nulls()
    .sort("entity")
)
heatmap_data = heatmap_frame.select(diagnostic_cols).to_numpy()
feature_std = heatmap_data.std(axis=0)
feature_std[feature_std == 0] = 1.0
heatmap_z = (heatmap_data - heatmap_data.mean(axis=0)) / feature_std
row_score = np.abs(heatmap_z).max(axis=1)
HEATMAP_ROWS = 20
row_order = np.argsort(row_score, kind="stable")[-HEATMAP_ROWS:][::-1]
plot_data = heatmap_z[row_order]
plot_entities = np.asarray(heatmap_frame.get_column("entity"))[row_order]
extreme_row, extreme_col = np.unravel_index(np.abs(plot_data).argmax(), plot_data.shape)

# %% [markdown]
# 使用对称的 ML4T 发散色标呈现筛选后的矩阵。标题会报告图中可见的最大标准化偏差。

# %%
fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
diverging_cmap = LinearSegmentedColormap.from_list("ml4t_diverging", ml4t_diverging())
image = ax.imshow(
    plot_data,
    aspect="auto",
    cmap=diverging_cmap,
    interpolation="nearest",
    vmin=-np.abs(plot_data).max(),
    vmax=np.abs(plot_data).max(),
)
ax.set_yticks(range(len(plot_entities)))
ax.set_yticklabels(plot_entities, fontsize=8)
ax.set_xticks(range(len(diagnostic_cols)))
ax.set_xticklabels(diagnostic_cols, fontsize=8, rotation=45, ha="right")
ax.set_xlabel("Graph and ownership feature")
ax.set_ylabel(f"Company ({len(plot_entities)} of {heatmap_frame.height} complete profiles)")
add_message_title(
    ax,
    "Standardized graph and ownership features, most deviant profiles",
    subtitle="rows ranked by their largest deviation on any one column",
)
fig.colorbar(image, ax=ax, shrink=0.8, label="Standardized value (z-score)")
show_with_alt(
    fig,
    f"A heatmap of {len(diagnostic_cols)} standardized features across "
    f"{len(plot_entities)} companies, on a diverging scale centred at zero. Rows are "
    f"ordered by their largest absolute deviation, so {plot_entities[extreme_row]} at "
    f"the top carries the strongest cell, {diagnostic_cols[extreme_col]} at "
    f"{plot_data[extreme_row, extreme_col]:+.1f}z. "
    f"{int((np.abs(plot_data) >= 2).sum())} of the {plot_data.size} cells reach two "
    "standard deviations or more; the rest are pale, in both directions.",
)

# %% [markdown]
# 将图中衍生的字段（PageRank、介数）与 13F 持仓字段（n_holders、ownership_hhi）结合，
# 可以在同一行中呈现任何单一来源都无法独立表达的运营结构与持仓信息。本处没有衡量这些交互项
# 是否具有预测价值；而且展示的行是按极端程度筛选出来的，因此这张图也无法回答该问题。

# %% [markdown]
# <a id="12-persist-outputs"></a>
#
# ## 12. 保存输出


# %% # compliance: skip cell_size
FEATURE_METADATA = {
    "pagerank": {
        "category": "topology",
        "interpretation": "Graph centrality in the supply network",
    },
    "betweenness": {"category": "topology", "interpretation": "Bridge or bottleneck position"},
    "clustering": {"category": "topology", "interpretation": "Local neighborhood density"},
    "in_degree": {"category": "topology", "interpretation": "Incoming graph connections"},
    "out_degree": {"category": "topology", "interpretation": "Outgoing graph connections"},
    "n_suppliers": {"category": "supply", "interpretation": "Number of extracted suppliers"},
    "n_competitors": {"category": "supply", "interpretation": "Number of extracted competitors"},
    "n_customers": {"category": "supply", "interpretation": "Number of extracted customers"},
    "shared_supplier_count": {
        "category": "supply",
        "interpretation": "Suppliers shared with other covered companies",
    },
    "single_source_count": {
        "category": "supply",
        "interpretation": "Suppliers serving only one covered company",
    },
    "supplier_overlap_ratio": {
        "category": "supply",
        "interpretation": "Fraction of suppliers shared across firms",
    },
    "supplier_dependency_score": {
        "category": "supply",
        "interpretation": "Average inverse supplier diversification",
    },
}

# %% [markdown]
# 持仓元数据区分了经过测量的时点数量与后续使用的透明候选代理指标。

# %%
FEATURE_METADATA.update(
    {
        "n_holders": {
            "category": "holdings",
            "interpretation": "Covered institutions holding the stock",
        },
        "crowding_score": {
            "category": "holdings",
            "interpretation": "Holder count over its median across held securities",
        },
        "top_holder_pct": {
            "category": "holdings",
            "interpretation": "Largest holder share of value",
        },
        "ownership_hhi": {"category": "holdings", "interpretation": "Ownership concentration"},
        "inst_coverage_pct": {
            "category": "holdings",
            "interpretation": "Holder count over the institutions in the 13F panel",
        },
        "inst_value_change": {
            "category": "holdings",
            "interpretation": "Change in institutional value",
        },
        "inst_pct_change": {
            "category": "holdings",
            "interpretation": "Percent change in institutional value",
        },
        "avg_coownership_jaccard": {
            "category": "holdings",
            "interpretation": "Average holder overlap with matched peers",
        },
        "n_similar_stocks": {
            "category": "holdings",
            "interpretation": "Count of matched peers with high holder overlap",
        },
    }
)

# %% [markdown]
# 时序字段区分了采用零基线的供应链快照与按版本记录的持仓历史。

# %%
FEATURE_METADATA.update(
    {
        "relationship_churn": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "centrality_momentum": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "supplier_change": {
            "category": "temporal",
            "interpretation": "Zero baseline until multiple vintages exist",
        },
        "ownership_churn": {
            "category": "temporal",
            "interpretation": "1 − mean Jaccard of holder sets across consecutive report periods",
        },
        "position_value_cv": {
            "category": "temporal",
            "interpretation": "Coefficient of variation of position value across report periods",
        },
        "new_holders_recent": {
            "category": "temporal",
            "interpretation": "CIKs holding the stock in the latest report period but not the prior one",
        },
    }
)

# %% [markdown]
# 跨图元数据以代数关系描述每个交互项，但不暗示已经测量其因果关系或预测价值。

# %%
FEATURE_METADATA.update(
    {
        "supply_chain_crowding": {
            "category": "cross_graph",
            "interpretation": "Supplier-overlap ratio × normalized holder count",
        },
        "concentrated_dependency_risk": {
            "category": "cross_graph",
            "interpretation": "Supplier-dependency score × ownership HHI",
        },
        "systemic_exposure": {
            "category": "cross_graph",
            "interpretation": "Betweenness centrality × holder count",
        },
        "customer_concentration_risk": {
            "category": "cross_graph",
            "interpretation": "Customer count × top-holder value share",
        },
    }
)

# %%
all_features.write_parquet(OUTPUT_DIR / "features.parquet")
features_long = all_features.unpivot(
    index=["entity", "cusip", "issuer_name"],
    variable_name="feature_name",
    value_name="feature_value",
)
features_long.write_parquet(OUTPUT_DIR / "features_long.parquet")
pl.DataFrame(
    [{"feature_name": key, **value} for key, value in FEATURE_METADATA.items()]
).write_parquet(OUTPUT_DIR / "feature_metadata.parquet")
company_mapping.write_parquet(OUTPUT_DIR / "company_mapping.parquet")

print("Saved: features.parquet")
print("Saved: features_long.parquet")
print("Saved: feature_metadata.parquet")
print("Saved: company_mapping.parquet")


# %% [markdown]
# <a id="13-verification-and-summary"></a>
#
# ## 13. 验证与汇总


# %%
print("\n" + "=" * 70)
print("NOTEBOOK EXECUTION COMPLETE")
print("=" * 70)
print(f"Supply snapshot {SUPPLY_SNAPSHOT_NAME}: sha256 {SUPPLY_GRAPH_SHA256[:12]}")
print(f"Extraction cache behind it: {str(SUPPLY_SNAPSHOT['cache_content_hash'])[:12]}")
print(f"Supply-chain companies processed: {len(source_companies)}")
print(f"Cross-graph matches: {len(matched_companies)}")
print(
    "Ambiguous issuer mappings: "
    f"{company_mapping.filter(pl.col('match_method') == 'ambiguous').height}"
)
print(f"Supply relationships: {len(supply_rel_df)}")
print(
    f"13F report periods public at {CUTOFF_DATE}: {len(PUBLIC_PERIODS)} "
    f"({PUBLIC_PERIODS[0].isoformat()} to {PUBLIC_PERIODS[-1].isoformat()})"
)
print(f"Feature columns: {len(all_features.columns) - 3}")
print(f"Output target: {OUTPUT_DIR.name}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 网络拓扑特征（PageRank、介数、聚类系数）捕捉独立实体属性无法体现的结构重要性和瓶颈风险。
# 2. 时点股票多头 13F 特征汇总持有人广度、持仓集中度和共同持仓情况；它们是候选拥挤度代理变量，
#    并非测得的价格冲击。持有人广度受机构面板规模限制，因此 `n_holders`、`crowding_score` 和
#    `inst_coverage_pct` 只是同一个小整数的三种尺度，而非三项独立测量。面板按所有申报计算，
#    而非按特征使用的股票多头记录计算，因此某管理人在某期只报告衍生品时，分母不会缩小。
# 3. 结合供应链信号和持仓信号的跨图特征，为下游检验构建透明的交互项。
# 4. 特征矩阵同时以宽表形式（可用于梯度提升）和长表形式（方便进行 IC 分析）输出；存在歧义的
#    发行人映射会保留在单独的审计文件中。
# 5. 下游使用者应验证输入，而不是重复声明输入。此处会将供应链图与 02 写入图时记录的身份信息
#    核对，再将该记录与本仓库提交的抽取缓存核对，因此 02 更改时无需在此重新复制任何常量。
# 6. 数据文件已包含报告期，因此此处无需推断。旧版本曾将相距 14 天内的申报日期聚类以近似一个
#    季度；`report_date` 直接指出每行对应的季度，而该期最晚的申报日期则指出信息何时变得可知。
#
# **下一步**：参阅 `10_network_portfolio_construction.py`，了解基于网络的投资组合构建；完整的
# 特征讨论见第 23.4 节。
