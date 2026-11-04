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
# <a id="vector-rag-vs-graph-rag-real-holdings-benchmark"></a>
#
# # 向量 RAG 与图 RAG：真实持仓基准
#
# **第 23 章：金融 AI 知识图谱**
#
# **Docker 镜像**：`ml4t-gpu`
#
# 本 Notebook 使用第 23 章共用的真实 13F 持仓语料，对图检索和基于嵌入的检索进行基准比较。
#
# **学习目标**：
# - 使用真实机构持仓而非合成提示构建基准。
# - 在直接查找和多实体问题上比较图检索与向量检索。
# - 在同一语料上衡量证据召回率和检索 token 预算。
#
# **书中对应内容**：第 23 章第 23.3 节（使用 Graph RAG 进行确定性关系推理）
#
# **前置条件**：使用 `data/equities/positioning/13f_download.py` 生成的 13F 数据文件
# （若文件缺失，请先运行该脚本）。本 Notebook 的向量基准需要
# `sentence-transformers`，不模拟任何结果。

# %%
"""在真实 13F 持仓上比较结构化检索和嵌入检索。"""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from math import ceil

warnings.filterwarnings(
    "ignore",
    category=SyntaxWarning,
    message=r"'return' in a 'finally' block",
)

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

from data import load_institutional_holdings_13f
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

# %% tags=["parameters"]
MAX_STOCKS = 250
TOP_K_VECTOR = 10
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BENCHMARK_CUTOFF = "2026-02-17"

# %% [markdown]
# <a id="1-load-real-holdings-data"></a>
#
# ## 1. 加载真实持仓数据

# %%
holdings_df = load_institutional_holdings_13f()
required_columns = {
    "cik",
    "company_name",
    "issuer",
    "cusip",
    "filing_date",
    "value_thousands",
    "shares",
}
assert required_columns <= set(holdings_df.columns)
assert holdings_df.filter(pl.any_horizontal(pl.col(list(required_columns)).is_null())).is_empty()
print(f"Loaded {len(holdings_df)} raw holdings rows from the 13F loader")
holdings_df = holdings_df.with_columns(
    pl.col(["company_name", "issuer"]).str.replace_all(r"\s+", " ").str.strip_chars()
)

# %% [markdown]
# <a id="point-in-time-position-snapshot"></a>
#
# ### 点时持仓快照
#
# 在固定基准截止日期下，将所有符合条件的申报文件按机构—证券组合合并为最新披露记录。
#
# 源数据保留了旧字段名 `value_thousands`，但 2022 年之后的 SEC 申报以美元报告持仓
# 价值。因此文档中的数值按 1 倍保留，并以美元为单位标注。

# %%
documents_df = (
    holdings_df.filter(pl.col("filing_date") <= pl.lit(BENCHMARK_CUTOFF).str.to_date())
    .group_by("cik", "company_name", "issuer", "cusip", "filing_date")
    .agg(
        pl.sum("value_thousands").alias("value_thousands"),
        pl.sum("shares").alias("shares"),
    )
    .sort("filing_date", descending=True)
    .unique(subset=["cik", "cusip"], keep="first", maintain_order=True)
    .with_columns(
        pl.concat_str(["cik", "cusip", "filing_date"], separator="|").alias("doc_id"),
        pl.format(
            "Institution {} reported holding {} shares of {} (CUSIP {}) "
            "with a reported value of ${} on {}.",
            pl.col("company_name"),
            pl.col("shares"),
            pl.col("issuer"),
            pl.col("cusip"),
            pl.col("value_thousands"),
            pl.col("filing_date"),
        ).alias("document_text"),
    )
)
assert documents_df.select(pl.struct(["cik", "cusip"]).is_duplicated().sum()).item() == 0
assert documents_df["filing_date"].max().isoformat() <= BENCHMARK_CUTOFF
snapshot_row_count = len(documents_df)

# %% [markdown]
# <a id="benchmark-universe"></a>
#
# ### 基准范围
#
# 先将语料按每个机构—股票组合合并为一项持仓，再对股票排序。


# %%
top_stocks = (
    documents_df.group_by("issuer")
    .agg(pl.sum("value_thousands").alias("total_value"))
    .sort("total_value", descending=True)
    .head(MAX_STOCKS)
)
documents_df = documents_df.filter(pl.col("issuer").is_in(top_stocks["issuer"].implode()))

top_institutions = (
    documents_df.group_by("company_name")
    .agg(pl.sum("value_thousands").alias("total_value"))
    .sort("total_value", descending=True)
)

print(f"Benchmark cutoff: {BENCHMARK_CUTOFF}")
print(f"Benchmark corpus rows: {len(documents_df)} latest institution-stock positions")
print(f"Institutions: {documents_df['company_name'].n_unique()}")
print(f"Stocks: {documents_df['issuer'].n_unique()}")

# %% [markdown]
# <a id="2-benchmark-question-set"></a>
#
# ## 2. 基准问题集


# %%
class QueryKind(Enum):
    """RAG 比较基准问题的类型。"""

    HOLDERS = "holders"
    CO_OWNERS = "co_owners"
    HOLDINGS = "holdings"


# %% [markdown]
# <a id="benchmark-question-contract"></a>
#
# ### 基准问题约定


# %%
@dataclass
class BenchmarkQuestion:
    """单个基准问题及其预期证据文档。"""

    text: str
    kind: QueryKind
    issuer: str | None = None
    issuer_2: str | None = None
    institution: str | None = None
    support_doc_ids: tuple[str, ...] = ()


# %% [markdown]
# <a id="question-generators"></a>
#
# ### 问题生成器
#
# 基于真实持仓数据构建基准问题，并记录预期证据文档 ID，以便衡量召回率。


# %%
def make_holders_question(issuer: str) -> BenchmarkQuestion:
    """构建“谁持有这只股票？”问题，并记录其预期证据行。"""
    support = (
        documents_df.filter(pl.col("issuer") == issuer)
        .sort("value_thousands", descending=True)
        .head(5)["doc_id"]
        .to_list()
    )
    return BenchmarkQuestion(
        text=f"Which institutions held {issuer}?",
        kind=QueryKind.HOLDERS,
        issuer=issuer,
        support_doc_ids=tuple(support),
    )


# %% [markdown]
# <a id="institution-holdings-questions"></a>
#
# #### 机构持仓问题


# %%
def make_holdings_question(institution: str) -> BenchmarkQuestion:
    """构建“这家机构持有什么？”问题，并记录其预期证据行。"""
    support = (
        documents_df.filter(pl.col("company_name") == institution)
        .sort("value_thousands", descending=True)
        .head(5)["doc_id"]
        .to_list()
    )
    return BenchmarkQuestion(
        text=f"What were {institution}'s largest holdings?",
        kind=QueryKind.HOLDINGS,
        institution=institution,
        support_doc_ids=tuple(support),
    )


# %% [markdown]
# <a id="co-ownership-questions"></a>
#
# #### 共同持仓问题


# %%
def make_coowners_question(issuer_1: str, issuer_2: str) -> BenchmarkQuestion:
    """构建“谁同时持有这两只股票？”问题，并记录其预期证据行。"""
    holders_1 = set(
        documents_df.filter(pl.col("issuer") == issuer_1)["company_name"].unique().to_list()
    )
    holders_2 = set(
        documents_df.filter(pl.col("issuer") == issuer_2)["company_name"].unique().to_list()
    )
    shared_institutions = sorted(holders_1 & holders_2)

    support_rows = documents_df.filter(
        pl.col("company_name").is_in(shared_institutions)
        & pl.col("issuer").is_in([issuer_1, issuer_2])
    ).sort(["company_name", "value_thousands"], descending=[False, True])
    support = support_rows["doc_id"].head(6).to_list()

    return BenchmarkQuestion(
        text=f"Which institutions held both {issuer_1} and {issuer_2}?",
        kind=QueryKind.CO_OWNERS,
        issuer=issuer_1,
        issuer_2=issuer_2,
        support_doc_ids=tuple(support),
    )


# %%
top_issuers = top_stocks["issuer"].head(4).to_list()
benchmark_questions = [
    make_holders_question(top_issuers[0]),
    make_holders_question(top_issuers[1]),
    make_coowners_question(top_issuers[0], top_issuers[1]),
    make_coowners_question(top_issuers[0], top_issuers[2]),
]
benchmark_questions.extend(
    make_holdings_question(institution)
    for institution in top_institutions["company_name"].head(3).to_list()
)

print(f"Benchmark questions: {len(benchmark_questions)}")
for question in benchmark_questions:
    print("-", question.text)

# %% [markdown]
# <a id="3-graph-retrieval"></a>
#
# ## 3. 图检索
#
# 此处的图检索是一种确定性的、类似预言机的结构化查找：它使用定义标准证据集的同一组
# 关系谓词解析每个问题，因此按构造会返回精确行。它是结构化数据库基准，而非与向量
# 检索比拼语义歧义处理能力的模型。这项比较旨在隔离显式关系表示相较于嵌入相似度的
# 优势，而非判断哪个模型更“聪明”。


# %%
def graph_retrieve(question: BenchmarkQuestion) -> list[str]:
    """使用结构化持仓筛选返回精确的证据行。"""
    if question.kind == QueryKind.HOLDERS:
        rows = (
            documents_df.filter(pl.col("issuer") == question.issuer)
            .sort("value_thousands", descending=True)
            .head(5)
        )
        return rows["doc_id"].to_list()

    if question.kind == QueryKind.HOLDINGS:
        rows = (
            documents_df.filter(pl.col("company_name") == question.institution)
            .sort("value_thousands", descending=True)
            .head(5)
        )
        return rows["doc_id"].to_list()

    holders_1 = set(
        documents_df.filter(pl.col("issuer") == question.issuer)["company_name"].unique().to_list()
    )
    holders_2 = set(
        documents_df.filter(pl.col("issuer") == question.issuer_2)["company_name"]
        .unique()
        .to_list()
    )
    shared = sorted(holders_1 & holders_2)
    rows = documents_df.filter(
        pl.col("company_name").is_in(shared)
        & pl.col("issuer").is_in([question.issuer, question.issuer_2])
    ).sort(["company_name", "value_thousands"], descending=[False, True])
    return rows["doc_id"].head(6).to_list()


# %% [markdown]
# <a id="graph-token-budget"></a>
#
# ### 图检索 token 预算
#
# 估算结构化行响应的 token 成本：用分隔符拼接选出的四个字段，并使用与向量检索端相同
# 的词数到 token 粗略换算系数。统一计算方法只能确保两种预算使用相同口径：两类负载
# 仍然包含不同数量的行，且每行呈现的字段也不同；第 6 节会进一步拆解格式因素。两项
# 估算都不是实际分词器计数。


# %%
def graph_token_budget(doc_ids: list[str]) -> int:
    """估算结构化图数据行的 token 预算。"""
    if not doc_ids:
        return 0
    rows = documents_df.filter(pl.col("doc_id").is_in(doc_ids)).select(
        pl.concat_str(
            ["company_name", "issuer", "value_thousands", "filing_date"],
            separator=" | ",
        ).alias("row_text")
    )
    return sum(ceil(len(text.split()) * 1.3) for text in rows["row_text"].to_list())


# %% [markdown]
# <a id="4-vector-retrieval"></a>
#
# ## 4. 向量检索

# %%
assert torch.cuda.is_available(), "Production embedding inference requires CUDA"
encoder = SentenceTransformer(EMBEDDING_MODEL, device="cuda")
assert encoder.device.type == "cuda"
print(f"Embedding device: {encoder.device} ({torch.cuda.get_device_name(0)})")
document_texts = documents_df["document_text"].to_list()
document_ids = documents_df["doc_id"].to_list()
document_embeddings = encoder.encode(
    document_texts,
    normalize_embeddings=True,
    show_progress_bar=False,
)


# %% [markdown]
# <a id="embedding-similarity-retrieval"></a>
#
# ### 基于嵌入相似度的检索


# %%
def vector_retrieve(question: BenchmarkQuestion, top_k: int = TOP_K_VECTOR) -> list[str]:
    """根据嵌入相似度检索最相近的持仓行。"""
    query_embedding = encoder.encode([question.text], normalize_embeddings=True)[0]
    scores = document_embeddings @ query_embedding
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [document_ids[idx] for idx in top_indices]


# %% [markdown]
# <a id="vector-token-budget"></a>
#
# ### 向量检索 token 预算
#
# 向量检索负载使用检索到的叙述文本，图检索负载则使用精简的结构化字段。两者均采用
# 相同的词数到 token 粗略换算系数。因此，估算差异还包含表示格式的影响，并非通过
# 分词器测得的推理成本比较。


# %%
def vector_token_budget(doc_ids: list[str]) -> int:
    """根据检索到的自由文本持仓行估算 token 预算。"""
    if not doc_ids:
        return 0
    texts = documents_df.filter(pl.col("doc_id").is_in(doc_ids))["document_text"].to_list()
    return sum(ceil(len(text.split()) * 1.3) for text in texts)


# %% [markdown]
# <a id="5-run-benchmark"></a>
#
# ## 5. 运行基准测试

# %%
rows: list[dict[str, object]] = []
for question in benchmark_questions:
    gold = set(question.support_doc_ids)
    assert gold, f"Question has no support rows: {question.text}"

    graph_doc_ids = graph_retrieve(question)
    vector_doc_ids = vector_retrieve(question)

    graph_recall = len(gold & set(graph_doc_ids)) / len(gold) if gold else 0.0
    vector_recall = len(gold & set(vector_doc_ids)) / len(gold) if gold else 0.0

    rows.append(
        {
            "question": question.text,
            "kind": question.kind.value,
            "system": "graph",
            "support_recall": graph_recall,
            "retrieved_docs": len(graph_doc_ids),
            "retrieval_tokens": graph_token_budget(graph_doc_ids),
        }
    )
    rows.append(
        {
            "question": question.text,
            "kind": question.kind.value,
            "system": "vector",
            "support_recall": vector_recall,
            "retrieved_docs": len(vector_doc_ids),
            "retrieval_tokens": vector_token_budget(vector_doc_ids),
        }
    )

results = pl.DataFrame(rows)
assert results.filter(pl.col("system") == "graph")["support_recall"].min() == 1.0

# %%
summary = (
    results.group_by("system")
    .agg(
        pl.mean("support_recall").alias("avg_support_recall"),
        pl.mean("retrieval_tokens").alias("avg_retrieval_tokens"),
        pl.mean("retrieved_docs").alias("avg_retrieved_docs"),
    )
    .sort("system")
)

by_kind = (
    results.group_by(["system", "kind"])
    .agg(
        pl.mean("support_recall").alias("avg_support_recall"),
        pl.mean("retrieval_tokens").alias("avg_retrieval_tokens"),
    )
    .sort(["kind", "system"])
)

print("Per-question retrieval audit:")
results.select(
    "question",
    "kind",
    "system",
    "support_recall",
    "retrieved_docs",
    "retrieval_tokens",
)

# %% [markdown]
# 证据召回率衡量各方法是否检索到基准截止日期下用于定义答案的行。结构化查找是使用
# 定义证据的同一组谓词构建的预言机基准，因此其完美召回率是构造方法的属性，并非
# 估计得到的模型优势。

# %% [markdown]
# <a id="6-headline-metrics-and-how-to-read-them"></a>
#
# ## 6. 主要指标及其解读
#
# 两个数值中，一个是测量结果，另一个是预设断言。预言机基准的召回率必然为 1，因为
# 它使用的谓词正是构建标准证据集时采用的谓词。因此，系统间的“差值”只是向量检索
# 召回率的补数，却冠以了比较指标的名称。此处唯一经过估计的是向量检索结果。
#
# token 数值表示各检索器实际返回的上下文预算，其差异来自三方面。关系检索返回谓词
# 匹配的 5 或 6 行，而向量检索始终返回 `TOP_K_VECTOR`=10，因此仅行数这一项便会
# 使预算约减半。关系数据每行包含四个字段，文本行则包含六个字段，多出 `shares` 和
# `cusip`。排除这两项后剩余的差别才来自格式。下方每行成本估算消除了行数差异，但仍
# 包含字段数量不同的影响。

# %%
graph_summary = summary.filter(pl.col("system") == "graph").row(0, named=True)
vector_summary = summary.filter(pl.col("system") == "vector").row(0, named=True)

recall_delta = graph_summary["avg_support_recall"] - vector_summary["avg_support_recall"]
token_reduction = 1.0 - (
    graph_summary["avg_retrieval_tokens"] / vector_summary["avg_retrieval_tokens"]
)
graph_per_row = graph_summary["avg_retrieval_tokens"] / graph_summary["avg_retrieved_docs"]
vector_per_row = vector_summary["avg_retrieval_tokens"] / vector_summary["avg_retrieved_docs"]
per_row_reduction = 1.0 - (graph_per_row / vector_per_row)

print("\nReal-data comparison")
print(
    f"Relational oracle support recall: {graph_summary['avg_support_recall']:.2%} (by construction)"
)
print(f"Vector support recall:            {vector_summary['avg_support_recall']:.2%}")
print(f"  the difference, {recall_delta:.2%}, is one minus the vector figure and nothing more")
print(
    f"Context budget: {graph_summary['avg_retrieval_tokens']:.0f} tokens over "
    f"{graph_summary['avg_retrieved_docs']:.1f} structured rows against "
    f"{vector_summary['avg_retrieval_tokens']:.0f} over "
    f"{vector_summary['avg_retrieved_docs']:.1f} prose rows ({token_reduction:.0%} fewer)"
)
print(
    f"  per retrieved row: {graph_per_row:.0f} against {vector_per_row:.0f} tokens "
    f"({per_row_reduction:.0%} fewer), which is the four structured fields against the "
    "six-field sentence"
)

# %% [markdown]
# <a id="retrieval-comparison-by-query-type"></a>
#
# ### 按查询类型比较检索结果
#
# 按问题类型比较证据召回率和估算上下文。结构化检索是预言机基准，因为其谓词定义了
# 标准证据行。

# %%
query_kinds = ["holders", "co_owners", "holdings"]
kind_labels = ["Holder", "Co-owner", "Holdings"]
x = np.arange(len(query_kinds))
width = 0.36
graph_recalls = [
    by_kind.filter((pl.col("system") == "graph") & (pl.col("kind") == kind))[
        "avg_support_recall"
    ].item()
    for kind in query_kinds
]
vector_recalls = [
    by_kind.filter((pl.col("system") == "vector") & (pl.col("kind") == kind))[
        "avg_support_recall"
    ].item()
    for kind in query_kinds
]
graph_tokens = [
    by_kind.filter((pl.col("system") == "graph") & (pl.col("kind") == kind))[
        "avg_retrieval_tokens"
    ].item()
    for kind in query_kinds
]
vector_tokens = [
    by_kind.filter((pl.col("system") == "vector") & (pl.col("kind") == kind))[
        "avg_retrieval_tokens"
    ].item()
    for kind in query_kinds
]

# %% [markdown]
# <a id="render-support-and-context-panels"></a>
#
# #### 绘制证据与上下文面板

# %% [markdown]
# 预言机召回率以参考线绘出，而非柱形数据系列。它在所有问题类型中都恒为 1，不可能
# 有其他值；若绘制成柱状图，便会将一项断言与测量结果并列，诱导读者比较其高度。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], constrained_layout=True)
axes[0].bar(x, vector_recalls, width * 1.4, label="Vector retrieval", color=COLORS["amber"])
axes[0].axhline(
    graph_summary["avg_support_recall"],
    color=COLORS["blue"],
    linestyle="--",
    linewidth=2,
    label="Relational oracle (1 by construction)",
)
axes[0].set_xticks(x, kind_labels)
axes[0].set_ylabel("Average support recall")
axes[0].set_ylim(0, 1.15)
axes[0].legend(frameon=False, ncol=2, loc="upper center")

axes[1].bar(
    x - width / 2,
    graph_tokens,
    width,
    color=COLORS["blue"],
    label="Structured rows (5-6 matched)",
)
axes[1].bar(
    x + width / 2,
    vector_tokens,
    width,
    color=COLORS["amber"],
    label=f"Prose rows (top {TOP_K_VECTOR})",
)
axes[1].set_xticks(x, kind_labels)
axes[1].set_ylabel("Average retrieval tokens")
axes[1].set_title("Context budget per question, over each retriever's own payload", loc="left")
axes[1].set_ylim(0, max(vector_tokens) * 1.35)
axes[1].legend(frameon=False, ncol=2, loc="upper center")

add_message_title(
    axes[0],
    "Support recall by question kind, against the oracle ceiling",
    subtitle="Benchmark questions over the latest disclosed positions at the cutoff",
)
show_with_alt(
    fig,
    "Two stacked panels sharing three question-kind categories on the horizontal axis. Top: "
    "bars for vector retrieval's average support recall, well below a dashed horizontal "
    "reference line at one marking the relational oracle; the bars differ across the three "
    "kinds and none reaches the line. Bottom: paired bars of average retrieval tokens per "
    "question, the structured-row bar roughly a quarter the height of the prose-row bar in "
    "every category. The two bars cover different payloads: 5 or 6 matched rows of four "
    "fields against the top ten rows of a six-field sentence.",
)

# %% [markdown]
# <a id="machine-readable-completion-record"></a>
#
# ### 机器可读的完成记录

# %%
completion_record = {
    "embedding_device": str(encoder.device),
    "embedding_model": EMBEDDING_MODEL,
    "embedding_shape": list(document_embeddings.shape),
    "embedding_sha256": hashlib.sha256(document_embeddings.tobytes()).hexdigest(),
    "raw_rows": len(holdings_df),
    "snapshot_rows": snapshot_row_count,
    "corpus_rows": len(documents_df),
    "institutions": documents_df["company_name"].n_unique(),
    "stocks": documents_df["issuer"].n_unique(),
    "questions": len(benchmark_questions),
    "graph_support_recall": round(graph_summary["avg_support_recall"], 6),
    "vector_support_recall": round(vector_summary["avg_support_recall"], 6),
    "support_recall_delta": round(recall_delta, 6),
    "token_reduction": round(token_reduction, 6),
}
print("COMPLETION_RECORD=" + json.dumps(completion_record, sort_keys=True))

# %% [markdown]
# 结构化查找之所以达到完美召回，是因为基准证据由它自身的谓词定义。上方断言会强制
# 保持二者一致，因此若定义发生偏离，Notebook 会直接停止，而非静默地产生比较结果。
# 值得参考的是向量检索基准；但十家机构对应七个生成问题，不足以证明生产环境的准确率
# 或成本。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **此基准只测量其中一侧。** 关系检索端使用定义标准证据集的谓词，因此每个问题的
#    召回率都为 1，结果仅取决于这些谓词返回什么。本次运行估计的是：嵌入检索器从相同
#    数据行的叙述文本中恢复了多少证据。应查看向量检索列；两列之差没有增加额外信息。
#
# 2. **仍然应绘制预言机基准。** 它展示显式关系表示自然提供的能力。此处的价值在于
#    确定上限，而不是让它在排名中领先。两侧都经过估计的基准将是另一种成本更高的
#    Notebook。
#
# 3. **token 差异由三项因素构成。** 关系检索端返回谓词匹配的行，数量为 5 或 6；向量
#    检索端始终返回 10 行，因为相似度排序本身没有停止条件。每个关系数据行包含
#    `institution | issuer | value | date`，而文本行还会写出 `shares` 和 `cusip`。
#    仅数量差异便会让预算约减半；上方的每行成本还包含额外字段和句子结构的影响，本
#    Notebook 未对此作进一步拆分。这三项都不是检索器效率的测量结果，所报告的两项
#    数值也都不是实际分词器计数。
#
# 4. **向量检索在哪些问题类型上表现较差，值得逐类分析**，可查看上方逐问题审计：
#    一个持有人查询被完全召回，另一个则完全未命中。这更能说明语料中的发行方名称
#    使用方式，而非问题本身的难度。
#
# 5. **十家机构、七个问题。** 足以展示失败的表现形式，但不足以估算其规模。
#
# **下一步**：[`03_graph_rag_qa`](03_graph_rag_qa.ipynb) 在这些查询之上增加只读的
# 文本转 Cypher 层。
