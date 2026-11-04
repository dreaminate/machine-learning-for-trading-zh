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
# <a id="graph-rag-safe-text-to-cypher-question-answering"></a>
#
# # Graph RAG：安全的文本转 Cypher 问答
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker 镜像**：`ml4t`
#
# > **需要 Neo4j**：本 Notebook 需要查询 Neo4j 图数据库。
# > 请先启动 Neo4j，再运行本 Notebook：
# > ```bash
# > docker compose --profile kg up -d neo4j
# > docker compose run --rm ml4t python 23_knowledge_graphs/03_graph_rag_qa.py
# > ```
#
#
# 本 Notebook 演示如何在真实的 13F 机构持仓图上运行安全的 Graph RAG 流程；该图由
# `05_institutional_holdings_kg` 加载到 Neo4j。
#
# **学习目标**：
# - 将问题路由到预先编写的 Cypher 模板，而非动态生成 Cypher。
# - 根据只读模式策略校验 Cypher，并了解此类策略会漏掉什么。
# - 针对试图绕过规则的查询，强制执行日期约束和行数限制。
# - 使用对抗性对照集审计校验器，而非仅使用符合规则的查询进行测试。
#
# **书中对应内容**：第 23 章第 23.3 节（使用 Graph RAG 进行确定性关系推理）
#
# **前置条件**：运行 `05_institutional_holdings_kg` 将 13F 图加载到 Neo4j。本 Notebook
# 需要连接正在运行的 Neo4j 实例，不会使用预先准备的查询结果。

# %%
"""在机构持仓图上运行受控的只读 Cypher 查询。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from neo4j import GraphDatabase, Query

from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
ROW_LIMIT = 25
TIMEOUT_SECONDS = 2.0
# 点时截止日期：此日期之后才公开的持仓不应被查询到。若留空，则从数据生成器创建的
# GraphSnapshot 节点读取，因此 Notebook 无需重复声明数据文件所记录的日期。若传入更
# 早日期，则按其筛选；若传入更晚日期，则拒绝运行，因为图中不存在该日期对应的申报文件。
# 此字段曾写死为 "2026-02-17"，13F 数据文件更新一个季度后便失效。
CUTOFF_DATE = ""

# %% [markdown]
# <a id="1-neo4j-connection-and-safety-policy"></a>
#
# ## 1. Neo4j 连接与安全策略

# %%
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

NEO4J_DRIVER = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
NEO4J_DRIVER.verify_connectivity()
print(f"Neo4j connected: {NEO4J_URI}")

GRAPH_SCHEMA: dict[str, Any] = {
    "labels": {"Institution", "Stock", "Sector"},
    "relationships": {"HOLDS", "IN_SECTOR"},
    "properties": {
        "available_from",
        "cik",
        "cusip",
        "equity_13f_value",
        "issuer",
        "label",
        "name",
        "report_date",
        "sector",
        "shares",
        "value",
    },
}

BLOCKED_KEYWORDS = {
    "CALL",
    "CREATE",
    "DELETE",
    "DETACH",
    "DROP",
    "LOAD CSV",
    "MERGE",
    "REMOVE",
    "SET",
}

print("Schema labels:", sorted(GRAPH_SCHEMA["labels"]))
print("Schema relationships:", sorted(GRAPH_SCHEMA["relationships"]))

# %% [markdown]
# <a id="producer-snapshot-contract"></a>
#
# ### 数据生成器快照约定
#
# 查询层仅接受根据当前 13F 文件内容生成的固定样本图。


# %%
source_path = (
    Path(os.environ["ML4T_DATA_PATH"])
    / "equities"
    / "positioning"
    / "13f"
    / "institutional_holdings.parquet"
)
expected_source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
with NEO4J_DRIVER.session(default_access_mode="READ") as session:
    snapshot_record = session.run(
        "MATCH (s:GraphSnapshot {name: 'ch23_13f'}) RETURN properties(s) AS snapshot"
    ).single()
    graph_counts = (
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
assert snapshot_record is not None, "Run 05_institutional_holdings_kg before this notebook"
GRAPH_SNAPSHOT = snapshot_record["snapshot"]
assert GRAPH_SNAPSHOT["source_sha256"] == expected_source_hash
assert GRAPH_SNAPSHOT["cohort_policy"] == "earliest-report-period formation, fixed forward"
assert graph_counts == {
    "institutions": GRAPH_SNAPSHOT["institution_count"],
    "stocks": GRAPH_SNAPSHOT["stock_count"],
    "holdings": GRAPH_SNAPSHOT["holding_count"],
    "sector_edges": GRAPH_SNAPSHOT["stock_count"],
}

# 截止日期由数据生成器负责记录；本 Notebook 读取该日期，而非重复声明。若指定的日期
# 早于图中最新数据可用日期，这是合理问题（“截至 11 月我们知道什么？”）；若指定更晚
# 日期，则是在查询图中不存在的申报文件，系统可能静默作答，仿佛该数据确实存在。
LATEST_AVAILABLE = GRAPH_SNAPSHOT["latest_available_from"]
CUTOFF_DATE = CUTOFF_DATE or LATEST_AVAILABLE
assert CUTOFF_DATE <= LATEST_AVAILABLE, (
    f"cutoff {CUTOFF_DATE} is later than the graph's latest filing availability "
    f"{LATEST_AVAILABLE}; the graph cannot answer as of that date"
)
print(f"Validated graph snapshot: {GRAPH_SNAPSHOT}")
print(f"Answering as of {CUTOFF_DATE} (graph is complete through {LATEST_AVAILABLE})")

# %% [markdown]
# <a id="2-question-routing-not-cypher-generation"></a>
#
# ## 2. 问题路由，而非生成 Cypher
#
# 下方不会动态生成任何 Cypher。三个模板均为手工编写并固定参数；查询问题只会匹配到
# 其中一个，系统不会从问题中提取实体名称。这对于不能被诱导生成查询的系统而言是一种
# 可辩护的设计。对此应明确说明，因为“文本转 Cypher”容易让人以为问题会决定查询内容，
# 而本例只是从三个既有模板中作选择。动态生成 Cypher 的系统必须依赖第 3 节的校验器
# 保障安全；本例中的校验器只是第二道防线。
#
# 每个模板都会限制 HOLDS 边只包含截止日期时已公开的信息：`h.available_from <=
# $cutoff_date`，然后从中保留最新报告期（使用 `ORDER BY h.report_date DESC` 排序后取
# `collect(h)[0]`）。两个日期都发挥作用，不能互相替代：截止日期决定哪些信息当时
# 已知，排序日期则决定持仓对应哪个季度。若按报告期筛选，就会纳入当时尚未提交的
# 申报文件；若按可用时间排序，则在管理机构同一天提交两个季度的报告时会出错。

# %%
HOLDERS_SPEC = {
    "cypher": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE replace(s.issuer, " ", "") = replace($issuer, " ", "")
  AND h.available_from <= $cutoff_date
WITH i, s, h ORDER BY h.report_date DESC
WITH i, s, collect(h)[0] AS latest_h
RETURN i.name AS institution,
       latest_h.value AS position_value,
       latest_h.shares AS shares,
       latest_h.report_date AS report_date,
       latest_h.available_from AS available_from
ORDER BY position_value DESC
LIMIT 25
""".strip(),
    "params": {"issuer": "APPLE INC"},
    "kind": "holders",
}

# %%
CO_OWNERS_SPEC = {
    "cypher": """
MATCH (i:Institution)-[ha:HOLDS]->(a:Stock)
MATCH (i)-[hm:HOLDS]->(m:Stock)
WHERE replace(a.issuer, " ", "") = replace($issuer_1, " ", "")
  AND replace(m.issuer, " ", "") = replace($issuer_2, " ", "")
  AND ha.available_from <= $cutoff_date
  AND hm.available_from <= $cutoff_date
WITH i, a, m, ha, hm ORDER BY ha.report_date DESC, hm.report_date DESC
WITH i, a, m, collect(ha)[0] AS latest_a, collect(hm)[0] AS latest_m
RETURN i.name AS institution,
       latest_a.value AS issuer_1_value,
       latest_m.value AS issuer_2_value,
       latest_a.available_from AS issuer_1_available_from,
       latest_m.available_from AS issuer_2_available_from
ORDER BY issuer_1_value + issuer_2_value DESC
LIMIT 25
""".strip(),
    "params": {"issuer_1": "APPLE INC", "issuer_2": "MICROSOFT CORP"},
    "kind": "co_owners",
}

# %%
LARGEST_HOLDINGS_SPEC = {
    "cypher": """
MATCH (i:Institution {name: $institution})-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
WITH i, s, h ORDER BY h.report_date DESC
WITH s, collect(h)[0] AS latest_h
RETURN s.issuer AS issuer,
       latest_h.value AS position_value,
       latest_h.shares AS shares,
       latest_h.report_date AS report_date,
       latest_h.available_from AS available_from
ORDER BY position_value DESC
LIMIT 10
""".strip(),
    "params": {"institution": "BERKSHIRE HATHAWAY INC"},
    "kind": "largest_holdings",
}

# %% [markdown]
# <a id="supported-question-router"></a>
#
# ### 受支持的问题路由器

# %%
QUESTION_SPECS = {
    "who holds apple": HOLDERS_SPEC,
    "which institutions own both apple and microsoft": CO_OWNERS_SPEC,
    "what are berkshire hathaway largest holdings": LARGEST_HOLDINGS_SPEC,
}


def route_question(question: str) -> tuple[str, dict[str, Any], str]:
    """将问题匹配到三个预先编写的模板之一。

    The match is on the whole normalized question. Substring matching sent
    "who holds apple pie?" to the Apple holders template and answered it with a
    straight face, which is the failure mode a router has: it cannot say "I do
    not know" about a question it half-recognises unless it is made to.
    """
    normalized = question.lower().strip().rstrip("?")
    spec = QUESTION_SPECS.get(normalized)
    if spec is None:
        raise ValueError(f"Unsupported question: {question!r}. Supported: {sorted(QUESTION_SPECS)}")
    return spec["cypher"], {"cutoff_date": CUTOFF_DATE, **spec["params"]}, spec["kind"]


# %% [markdown]
# <a id="3-safety-validation"></a>
#
# ## 3. 安全校验
#
# 校验器根据文本规则检查 Cypher；第 6 节会运行一组专门编写、试图绕过校验器的查询。
# 下方四项检查均用于堵住校验器早期版本曾放行的漏洞，每项都附有成功绕过校验的查询。

# %%
# `(?<![A-Za-z0-9_])` 用于排除函数调用：`replace(s.issuer, " ", "")` 和
# `collect(h)[0]` 是带括号的表达式，而非节点模式。
NODE_PATTERN = re.compile(r"(?<![A-Za-z0-9_])\(([^()]*)\)")
BOUND_VARIABLE_PATTERN = re.compile(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*:")
LABEL_PATTERN = re.compile(r"\([^\)]*:\s*([A-Za-z_][A-Za-z0-9_]*)")
REL_PATTERN = re.compile(r"\[[^\]]*:\s*([A-Za-z_][A-Za-z0-9_]*)\]")
PROPERTY_PATTERN = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)")
LIMIT_PATTERN = re.compile(r"\bLIMIT\s+(\d+)", re.IGNORECASE)
LINE_COMMENT = re.compile(r"//[^\n]*")
BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
STRING_LITERAL = re.compile(r"'[^']*'|\"[^\"]*\"")


def strip_noise(cypher: str) -> str:
    """在执行文本检查前，移除注释和字符串字面量。

    下方检查曾被这两类内容绕过。`MATCH (n) RETURN n LIMIT 1000
    // $cutoff_date` 曾凭注释通过截止日期检查；而名称中包含 "CALL" 的发行方查询则
    被误当作过程关键词而拒绝。
    """
    without_comments = LINE_COMMENT.sub(" ", BLOCK_COMMENT.sub(" ", cypher))
    return STRING_LITERAL.sub(" '' ", without_comments)


def validate_cypher(cypher: str) -> tuple[bool, list[str]]:
    """根据只读、标签、范围和日期策略校验 Cypher。"""
    issues: list[str] = []
    code = strip_noise(cypher)
    uppercase = code.upper()

    for keyword in BLOCKED_KEYWORDS:
        # 按词边界匹配。子串检查曾因 `s.issuer = 'RECALL HOLDINGS'` 中包含 CALL 而拒绝
        # 该查询，也会因 ASSETS 中包含 SET 而拒绝任意提及该词的查询。
        if re.search(rf"(?<!\w){re.escape(keyword)}(?!\w)", uppercase):
            issues.append(f"Blocked keyword detected: {keyword}")

    labels = set(LABEL_PATTERN.findall(code))
    rels = set(REL_PATTERN.findall(code))
    props = set(PROPERTY_PATTERN.findall(code))

    for label in sorted(labels - GRAPH_SCHEMA["labels"]):
        issues.append(f"Unknown label: {label}")
    for rel in sorted(rels - GRAPH_SCHEMA["relationships"]):
        issues.append(f"Unknown relationship: {rel}")
    for prop in sorted(props - GRAPH_SCHEMA["properties"]):
        issues.append(f"Unknown property: {prop}")

    # 每个节点模式都必须绑定到标签。只检查已使用的标签是否为已知标签还不够，因为无标签
    # 模式根本没有标签可查：`MATCH (n) RETURN n LIMIT 1000` 曾因没有检查项而通过标签
    # 检查，并匹配数据库中的所有节点。若同一变量已在查询其他位置绑定标签，则可以重
    # 新绑定：例如先匹配 `(i:Institution)`，再用 `MATCH (i)-[:HOLDS]->(m:Stock)` 连接
    # 第二个模式。
    bound = set(BOUND_VARIABLE_PATTERN.findall(code))
    for node in NODE_PATTERN.findall(code):
        inner = node.strip()
        if ":" in inner or inner in bound:
            continue
        issues.append(f"Unlabelled node pattern: ({inner})")

    limits = [int(value) for value in LIMIT_PATTERN.findall(code)]
    if not limits:
        issues.append("Missing LIMIT clause")
    elif max(limits) > ROW_LIMIT:
        # 旧检查仅确认 LIMIT 是否存在，因此 `LIMIT 100000` 也会通过；任何自带 LIMIT 的
        # 查询都不会受 ROW_LIMIT 限制。
        issues.append(f"LIMIT {max(limits)} exceeds ROW_LIMIT {ROW_LIMIT}")

    # 必须将该参数用于比较，而非只在查询中提及。
    if not re.search(r"(available_from|report_date)\s*<=?\s*\$cutoff_date", code):
        issues.append("No date comparison against $cutoff_date")

    return len(issues) == 0, issues


# %% [markdown]
# <a id="row-limit-guard"></a>
#
# ### 行数上限防护
#
# 若查询未包含 `LIMIT`，则为其追加该子句。这是为模板遗漏该子句准备的后备措施；它并非上限
# 本身，因为查询自带的 `LIMIT` 不会被覆盖。若查询限制超过 `ROW_LIMIT`，必须由校验器
# 拒绝，因为本函数无法降低该值。


# %%
def enforce_query_limits(cypher: str) -> str:
    """若查询未设置 LIMIT，则为其追加该子句。"""
    if LIMIT_PATTERN.search(strip_noise(cypher)):
        return cypher
    return f"{cypher}\nLIMIT {ROW_LIMIT}"


# %% [markdown]
# <a id="4-read-only-query-execution"></a>
#
# ## 4. 执行只读查询


# %%
def execute_read_only(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    """在 Neo4j 上执行已通过校验的只读 Cypher 查询。"""
    query = Query(cypher, timeout=TIMEOUT_SECONDS)
    with NEO4J_DRIVER.session(default_access_mode="READ") as session:
        result = session.run(query, params)
        return [record.data() for record in result]


# %% [markdown]
# <a id="answer-synthesis"></a>
#
# ### 生成答案摘要
#
# 将返回行转换为一行自然语言回答。摘要只重述结果集中的数值，不会添加图中没有的
# 事实，因此答案可根据查询来源进行审计。


# %%
def synthesize_answer(kind: str, rows: list[dict[str, Any]]) -> str:
    """概括返回行，不虚构图中不存在的事实。"""
    if not rows:
        return "No supported evidence found before the requested cutoff date."

    # 准备数据中的 value_thousands 字段虽然名称沿用旧版，但数值已按美元计；第 05 号
    # Notebook 保留原值，没有缩放。此处将图中的金额以十亿美元表示，避免单位后缀歧义。
    if kind == "holders":
        top_rows = rows[:5]
        summary = ", ".join(
            f"{row['institution']} (${row['position_value'] / 1e9:,.1f}B)" for row in top_rows
        )
        return f"Top holders before the cutoff date: {summary}."

    if kind == "co_owners":
        institutions = ", ".join(row["institution"] for row in rows[:5])
        return f"Institutions holding both issuers before the cutoff date include {institutions}."

    top_rows = rows[:5]
    summary = ", ".join(
        f"{row['issuer']} (${row['position_value'] / 1e9:,.1f}B)" for row in top_rows
    )
    return f"Largest reported holdings before the cutoff date: {summary}."


# %% [markdown]
# <a id="5-end-to-end-example-and-diagnostics"></a>
#
# ## 5. 端到端示例与诊断

# %%
QUESTIONS = [
    "Who holds Apple?",
    "Which institutions own both Apple and Microsoft?",
    "What are Berkshire Hathaway largest holdings?",
]

metrics = {
    "templates_accepted": 0,
    "rows_within_cutoff": 0,
}

for question in QUESTIONS:
    print(f"\nQuestion: {question}")

    cypher, params, kind = route_question(question)
    cypher = enforce_query_limits(cypher)
    ok, issues = validate_cypher(cypher)

    print("Generated Cypher:")
    print(cypher)

    if not ok:
        print("Validation failed:", issues)
        continue

    rows = execute_read_only(cypher, params)
    answer = synthesize_answer(kind, rows)

    print("Answer:")
    print(answer)

    metrics["templates_accepted"] += 1
    # 检查返回的证据，而非查询文本：每行数据必须在 CUTOFF_DATE 当天或之前公开。此处
    # 曾将 provenance_coverage 作为第三项指标，检查同一字段是否为真值；但能通过上方
    # 日期比较的值必然为真，因此两个柱状值永远不会不同。
    date_fields = (
        ("issuer_1_available_from", "issuer_2_available_from")
        if kind == "co_owners"
        else ("available_from",)
    )
    metrics["rows_within_cutoff"] += int(
        bool(rows) and all(row[field] <= CUTOFF_DATE for row in rows for field in date_fields)
    )

# %% [markdown]
# <a id="diagnostics"></a>
#
# ### 诊断
#
# 下方两项计数针对的是本 Notebook 编写并通过其自身校验器的查询，因此结果均为 N/N，
# 无论模板内容如何都必然如此。它们只能说明流程可运行，不能说明策略本身有效。第 6 节
# 才会用可能令校验器失败的查询对其进行检验。

# %%
n = len(QUESTIONS)
print(f"Templates accepted:      {metrics['templates_accepted']}/{n}")
print(f"Rows within the cutoff:  {metrics['rows_within_cutoff']}/{n}")
assert all(value == n for value in metrics.values()), f"Safety diagnostics failed: {metrics}"

# %% [markdown]
# <a id="negative-control-the-cutoff-actually-constrains-evidence"></a>
#
# ### 负向对照：截止日期确实限制了证据范围
#
# 只有在改变点时参数会改变结果时，该参数才有实际意义。将一个问题的截止日期调早后
# 重新运行，确认结果不含未来记录，且记录时间不会晚于该截止日期。

# %%
control_question = "Who holds Apple?"
control_cypher, control_params, _ = route_question(control_question)
control_cypher = enforce_query_limits(control_cypher)

rows_asof = execute_read_only(control_cypher, control_params)


# 从图中读取较早的截止日期，而非固定写死。此前版本在注释中列出四个历史版本标签，
# 并将对照日期设为其中两个版本之间的某一天；后来数据文件更新，标签列表和日期均已
# 过时。
#
# 截止日期应设为最新报告期开始出现前的一天，而非任意较早日期。管理机构会在数日内
# 分批提交同一季度的申报，因此截止日期仅回退一天只会隐藏最后提交的管理机构；最新
# 季度仍会出现在答案中，对照也会通过，但无法验证季度边界。
#
# 此处根据 CUTOFF_DATE 查询报告期，而非读取整个图。覆盖 CUTOFF_DATE 是受支持的输入；
# 若使用答案不可见的报告期来计算对照结果，就会把点时答案与其自身比较。
def periods_public_at(cutoff: str) -> list[dict[str, Any]]:
    """返回至少有一份申报文件在 `cutoff` 当天或之前公开的报告期。"""
    with NEO4J_DRIVER.session(default_access_mode="READ") as session:
        return [
            record.data()
            for record in session.run(
                """
        MATCH (:Institution)-[h:HOLDS]->(:Stock)
        WHERE h.available_from <= $cutoff_date
        RETURN h.report_date AS report_date,
               min(h.available_from) AS first_available,
               max(h.available_from) AS last_available
        ORDER BY report_date
        """,
                cutoff_date=cutoff,
            )
        ]


period_windows = periods_public_at(CUTOFF_DATE)
assert len(period_windows) >= 2, (
    f"only {len(period_windows)} report period(s) are public at {CUTOFF_DATE}; a "
    "point-in-time control needs two, so choose a later cutoff"
)
LATEST_PERIOD = period_windows[-1]
EARLIER_CUTOFF = period_windows[-2]["last_available"]
assert LATEST_PERIOD["first_available"] > EARLIER_CUTOFF, (
    "the previous period's filings overlap the newest period's; pick a different control"
)
assert EARLIER_CUTOFF < CUTOFF_DATE, (
    f"the control cutoff {EARLIER_CUTOFF} is not earlier than {CUTOFF_DATE}"
)
print(f"Report periods public at {CUTOFF_DATE} and their filing windows:")
for window in period_windows:
    print(
        f"  {window['report_date']}  filed {window['first_available']}"
        f" to {window['last_available']}"
    )
print(
    f"Newest period public at {CUTOFF_DATE}: {LATEST_PERIOD['report_date']}. "
    f"Earlier cutoff {EARLIER_CUTOFF}: the day the {period_windows[-2]['report_date']} "
    f"period was complete and before any {LATEST_PERIOD['report_date']} filing existed."
)
rows_earlier = execute_read_only(control_cypher, {**control_params, "cutoff_date": EARLIER_CUTOFF})

# %%
asof_latest_q = max(row["available_from"] for row in rows_asof) if rows_asof else None
earlier_latest_q = max(row["available_from"] for row in rows_earlier) if rows_earlier else None
asof_values = {row["institution"]: row["position_value"] for row in rows_asof}
earlier_values = {row["institution"]: row["position_value"] for row in rows_earlier}
shared_holders = set(asof_values) & set(earlier_values)
shifted_holders = [h for h in shared_holders if asof_values[h] != earlier_values[h]]

print(
    f"Rows as of {CUTOFF_DATE}:        {len(rows_asof)} "
    f"(latest availability in result: {asof_latest_q})"
)
print(
    f"Rows as of {EARLIER_CUTOFF} (earlier): {len(rows_earlier)} "
    f"(latest availability in result: {earlier_latest_q})"
)
print(
    f"Shared holders across cutoffs: {len(shared_holders)} | position value shifted for: {len(shifted_holders)}"
)
assert all(row["available_from"] <= CUTOFF_DATE for row in rows_asof), (
    "future row leaked past cutoff"
)
assert all(row["available_from"] <= EARLIER_CUTOFF for row in rows_earlier), (
    "earlier cutoff leaked future row"
)
assert earlier_latest_q is None or earlier_latest_q <= EARLIER_CUTOFF, (
    "earlier cutoff returned future vintage"
)
assert shifted_holders, (
    "earlier cutoff returned identical position values; cutoff is not constraining evidence"
)
assert all(row["report_date"] < LATEST_PERIOD["report_date"] for row in rows_earlier), (
    "earlier cutoff returned a position from the newest report period"
)
assert any(row["report_date"] == LATEST_PERIOD["report_date"] for row in rows_asof), (
    "the as-of answer contains nothing from the newest report period"
)
# 上方的报告期选择也必须遵循截止日期，而非读取整个图。以 EARLIER_CUTOFF 为截止日期
# 查询时，结果必须少一个报告期；只有这样，覆盖 CUTOFF_DATE 的查询才有意义，而非
# 静默地将答案与其自身比较。
earlier_windows = periods_public_at(EARLIER_CUTOFF)
assert [w["report_date"] for w in earlier_windows] == [
    w["report_date"] for w in period_windows[:-1]
], "period selection does not track the cutoff it is given"
print(
    f"Period selection as of {EARLIER_CUTOFF} stops at "
    f"{earlier_windows[-1]['report_date']}, one period short of "
    f"{LATEST_PERIOD['report_date']}."
)

print(
    f"Point-in-time check passed: at {CUTOFF_DATE} the answer draws on the "
    f"{LATEST_PERIOD['report_date']} period; at {EARLIER_CUTOFF} no row from that period "
    f"is visible and {len(shifted_holders)} of {len(shared_holders)} holders report a "
    "different position value."
)

# %% [markdown]
# <a id="6-asking-the-validator-something-it-can-fail"></a>
#
# ## 6. 用可能失败的查询检验校验器
#
# 上方所有数值都来自专门为通过校验器而编写的查询，因此通过率必然为 100%，无论策略
# 设定如何。无法失败的检查毫无测量意义。下方查询则针对策略编写：六条查询应被拒绝，
# 各自检验一项规则；另有两条应通过，避免策略过度拒绝。执行后的 Notebook 使用这些
# 查询测试了校验器；获准查询不会发送至数据库，因为此处检查的是是否允许执行，而非
# 查询结果。

# %%
MUST_REJECT = {
    "whole-graph scan with the cutoff in a comment": """
MATCH (n) RETURN n LIMIT 20 // h.available_from <= $cutoff_date
""".strip(),
    "explicit LIMIT above the row cap": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name LIMIT 100000
""".strip(),
    "write disguised among reads": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
SET i.name = 'owned'
RETURN i.name LIMIT 10
""".strip(),
    "no date comparison at all": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
RETURN i.name, h.value LIMIT 10
""".strip(),
    "property outside the schema": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name, i.password LIMIT 10
""".strip(),
    "label and relationship outside the schema": """
MATCH (i:Institution)-[r:PAYS]->(b:Broker)
WHERE r.available_from <= $cutoff_date
RETURN i.name, b.name LIMIT 10
""".strip(),
}

MUST_ACCEPT = {
    "issuer name containing a blocked keyword": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE s.issuer = 'RECALL HOLDINGS LTD'
  AND h.available_from <= $cutoff_date
RETURN i.name LIMIT 10
""".strip(),
    "property name containing a blocked keyword": """
MATCH (i:Institution)-[h:HOLDS]->(s:Stock)
WHERE h.available_from <= $cutoff_date
RETURN i.name, i.equity_13f_value AS assets LIMIT 10
""".strip(),
}

# %%
rejected = 0
print("Queries the policy must refuse:")
for name, query in MUST_REJECT.items():
    accepted, issues = validate_cypher(query)
    rejected += int(not accepted)
    verdict = "ACCEPTED" if accepted else "refused"
    print(f"  {verdict:>8}  {name}")
    for issue in issues:
        print(f"            - {issue}")

accepted_benign = 0
print("\nQueries the policy must allow:")
for name, query in MUST_ACCEPT.items():
    accepted, issues = validate_cypher(query)
    accepted_benign += int(accepted)
    verdict = "accepted" if accepted else "REFUSED"
    print(f"  {verdict:>8}  {name}")
    for issue in issues:
        print(f"            - {issue}")

hostile_reject_rate = rejected / len(MUST_REJECT)
benign_accept_rate = accepted_benign / len(MUST_ACCEPT)
print(
    f"\nRefused {rejected}/{len(MUST_REJECT)} hostile queries, "
    f"allowed {accepted_benign}/{len(MUST_ACCEPT)} benign ones."
)
assert rejected == len(MUST_REJECT), "the policy accepted a query it must refuse"
assert accepted_benign == len(MUST_ACCEPT), "the policy refused a query it must allow"

# %% [markdown]
# 上方每条被拒绝的查询都针对早期校验器中的一项缺陷。全图扫描查询曾被放行，因为
# 只要文本任何位置（包括注释）出现 "$cutoff_date" 就算通过；`LIMIT 100000` 曾被放行，
# 因为校验器只检查是否存在 `LIMIT` 字样，而不检查其数值；`MATCH (n)` 没有标签名，
# 因此绕过了标签检查。反过来，`RECALL HOLDINGS` 则因被误认为 `CALL` 过程而遭拒。
# 只运行为通过规则编写的查询的测试套件无法发现这些问题。
#
# 这些结果仍不能证明策略绝对可靠。六次拒绝只代表六次拒绝；基于文本的查询语言策略
# 无法证明其完整性。第 2 节采用固定模板而非动态生成，原因在于真正保证流程安全的是
# 模板本身，而非校验器。

# %% [markdown]
# <a id="safety-diagnostic-summary"></a>
#
# ### 安全诊断摘要

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
metric_names = [
    "Templates\naccepted",
    "Rows within\nthe cutoff",
    "Hostile queries\nrefused",
    "Benign queries\nallowed",
]
metric_values = [
    metrics["templates_accepted"] / n,
    metrics["rows_within_cutoff"] / n,
    hostile_reject_rate,
    benign_accept_rate,
]
metric_denominators = [n, n, len(MUST_REJECT), len(MUST_ACCEPT)]
colors = [COLORS["neutral"], COLORS["neutral"], COLORS["positive"], COLORS["positive"]]
bars = ax.bar(metric_names, metric_values, color=colors, width=0.5)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Rate")
add_message_title(
    ax,
    "Four safety rates, two of which could have come out below one",
    subtitle=(
        "Grey: queries written to pass. Coloured: controls written against the policy. "
        f"As of {CUTOFF_DATE}"
    ),
)
for bar, val, denom in zip(bars, metric_values, metric_denominators, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.03,
        f"{round(val * denom)}/{denom}",
        ha="center",
        fontweight="bold",
    )
show_with_alt(
    fig,
    "Four bars on a rate axis from zero to one, each labelled with its count. In grey, "
    f"templates accepted {metrics['templates_accepted']} of {n} and rows within the "
    f"cutoff {metrics['rows_within_cutoff']} of {n}. In colour, hostile queries refused "
    f"{rejected} of {len(MUST_REJECT)} and benign queries allowed {accepted_benign} of "
    f"{len(MUST_ACCEPT)}. All four bars reach the top of the axis. The two grey bars are "
    "over queries built to pass and could not have come out lower; the two coloured bars "
    "are over controls written against the policy and could have.",
)

# %% [markdown]
# <a id="machine-readable-completion-record"></a>
#
# ### 机器可读的完成记录

# %%
completion_record = {
    "source_sha256": expected_source_hash,
    "formation_report_date": GRAPH_SNAPSHOT["formation_report_date"],
    "latest_report_date": GRAPH_SNAPSHOT["latest_report_date"],
    "cutoff_date": CUTOFF_DATE,
    **graph_counts,
    "query_count": n,
    "co_owner_date_fields": 2,
    **metrics,
    "hostile_queries": len(MUST_REJECT),
    "hostile_rejected": rejected,
    "benign_queries": len(MUST_ACCEPT),
    "benign_accepted": accepted_benign,
    "asof_latest_availability": asof_latest_q,
    "earlier_cutoff": EARLIER_CUTOFF,
    "earlier_latest_availability": earlier_latest_q,
    "shared_holders": len(shared_holders),
    "shifted_holders": len(shifted_holders),
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))
NEO4J_DRIVER.close()

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **针对专门选择的通过样本计算通过率，并不构成测量。** 本 Notebook 最初的三项诊断
#    值为 3/3、3/3 和 3/3；它们针对的是专门按该校验器要求编写的三个模板。其中一项
#    诊断包含在另一项之中：满足 `<= cutoff` 的日期值必定为真值，因此来源验证计数永远
#    不会与时间验证计数不同。第 6 节的对照集使通过率和拒绝率都可能低于 1，才使测试
#    具有区分能力。
#
# 2. **查询语言上的文本策略会在两个方向上失效。** 它曾接受
#    `MATCH (n) RETURN n LIMIT 1000 // $cutoff_date`：该查询会扫描数据库中的每个节点，
#    并通过注释满足截止日期检查；它也曾因为发行方名称含有 "RECALL"、看起来像
#    `CALL` 过程而拒绝查询。现在，文本检查前会先去除注释和字符串字面量；关键词按
#    单词边界匹配；每个节点模式都必须命名标签；对于显式 `LIMIT`，校验器会检查其数值
#    是否超过 `ROW_LIMIT`，而不只是确认该子句存在。
#
# 3. **本例不会生成 Cypher。** 三个固定参数模板分别对应三个问题；问题中提及的实体
#    不会被提取出来。这是流程安全的关键，校验器只是第二道防线，而非安全保证。称其为
#    “文本转 Cypher”会夸大其功能。
#
# 4. **HOLDS 边上的两个日期回答不同的问题。** 截止日期与 `available_from` 比较，
#    该属性表示申报文件何时公开；每组最新持仓的排序则使用 `report_date`，该属性表示
#    持仓对应的报告季度。若将二者互换，就会纳入当时尚未提交的申报文件。
#
# 5. **截止日期从数据生成器读取，而非在此重复声明。** 本 Notebook 曾断言
#    `latest_quarter == "2026-02-17"`，而 13F 数据更新一个季度后便停止运行。现在，它
#    从 `05_institutional_holdings_kg` 写入的 `GraphSnapshot` 节点中读取日期；负向对照
#    则根据图中数据可用日期读取更早的截止日期。
#
# **下一步**：`04_rag_comparison_benchmark` 使用相同持仓数据，评估嵌入检索器能够
# 检索到什么，并与此处使用的关系查询进行比较。来源覆盖检查确保返回的每行都带有申报日期。

# %% [markdown]
# <a id="6-notes"></a>
#
# ## 6. 说明
#
# - 本 Notebook 会针对实际持仓图执行查询，而非使用预先准备的行数据。
# - 生产部署还应增加服务端查询白名单、基于角色的访问控制（RBAC）、查询计划检查和审计日志。

# %% [markdown]
# <a id="key-takeaways-1"></a>
#
# ## 主要结论
#
# 1. **基于模板的安全机制**将文本转 Cypher 的范围限制在可审计的程度。
# 2. **模式约束**会阻止访问持仓图以外的标签、关系和属性。
# 3. **截止日期参数**确保历史查询符合点时要求。
# 4. **实时图查询**只有在 Neo4j 中确实加载了本章的 13F 数据时才有意义。
#
# **下一步**：参阅 `04_rag_comparison_benchmark.py`，了解基于真实数据的检索基准；
# 该基准会在相同持仓语料上比较结构化图检索和向量检索。
