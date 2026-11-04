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
# <a id="esg-screening-and-rag-implemented-classifier-vs-interface-contract"></a>
#
# # ESG 筛选与 RAG：已实现的分类器与接口约定
#
# **Docker image**: `ml4t-gpu`
#
# **书中对应内容**：第 22 章第 22.8 节（应用与策略选择）
#
# ESG 分析的两种方法，本例只实现其中一种。
#
# 1. **关键词筛选加预训练情感模型。** 本例已构建并运行：使用 ESG 关键词列表筛选
#    新闻标题，再用另一组关键词将其标为 E、S 或 G，并通过 FinBERT 评分。每个标题
#    输出一行结果，可供因子模型使用。
# 2. **RAG 助手。** 本例未构建。这里只记录此类助手需要满足的约定——叙述性回答、
#    引文片段和拒答——以便比较输出类型，而非与虚构基准比较。
#
# 筛选流程本身便展示了其主要局限。第 2 节对此进行了测量：在 Bloomberg 新闻档案中，
# 用于筛选“ESG 相关”标题的关键词几乎只选出了环境类标题。这在很大程度上由筛选器
# 自身的两项属性造成：筛选词语，以及分类器测试这些词语的顺序。
#
# **学习目标**
#
# 完成本 Notebook 后，你将能够：
#
# - 根据测量结果而非断言，说明固定分类体系所付出的代价。
# - 测量关键词筛选实际选出了什么，并指出哪些筛选器属性造成了当前类别组成。
# - 区分模型推理成本和一次性的模型加载成本。
# - 说明 RAG 系统必须满足什么证据约定，其输出才可与分类器输出比较。
#
# **前置条件**：Bloomberg 金融新闻档案
# （`data/alternative/news/bloomberg/`）。本例不会生成 RAG 答案。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""ESG 分析：RAG 与微调——比较分类和检索方法。"""

import hashlib
import json
import time

import plotly.graph_objects as go

# 核心导入
import polars as pl
import torch
from plotly.subplots import make_subplots
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
from transformers.utils import logging as transformers_logging

# ML4T 配置
from data import load_bloomberg_news
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

transformers_logging.set_verbosity_error()

# %% tags=["parameters"]
MAX_HEADLINES = 0  # 待分类标题总数；0 表示 PER_CATEGORY * 3
MAX_QUESTIONS = 0
PER_CATEGORY = 7  # MAX_HEADLINES 为 0 时，各类别的默认数量
SEED = 42
REQUIRE_GPU = True
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "4556d13015211d73dccd3fdd39d39232506f3e43"

# %%
set_global_seeds(SEED)
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("FinBERT inference requires the ml4t-gpu service with CUDA.")
INFERENCE_DEVICE = 0 if torch.cuda.is_available() else -1
print(f"FinBERT device: {'cuda:0' if INFERENCE_DEVICE == 0 else 'cpu'}")

# %% [markdown]
# <a id="2-what-the-keyword-screen-actually-selects"></a>
#
# ## 2. 关键词筛选实际选出了什么
#
# 筛选器由两组关键词列表构成。第一组决定哪些标题属于 ESG 相关内容；第二组将这些
# 标题归入环境、社会或治理类别。下方会展示这两组词，并先将第二组应用到整个筛选结果
# 池，再进行抽样，因为样本能够展示什么，取决于该结果池包含什么内容。

# %%
news_df = load_bloomberg_news()
required_columns = {"timestamp", "headline"}
missing_columns = required_columns - set(news_df.columns)
if missing_columns:
    raise ValueError(f"Bloomberg news loader violates canonical schema: missing {missing_columns}.")

ESG_SELECTION_PATTERN = (
    r"(?i)(climate|carbon|emission|sustain|ESG|renewable|diversity|governance|environmental"
    r"|green.bond|pollution|social.responsibility|net.zero|solar|wind.energy|deforestation"
    r"|water.scarcity|labor.rights|board.independence|executive.compensation)"
)
esg_news = (
    news_df.filter(pl.col("headline").str.contains(ESG_SELECTION_PATTERN))
    .filter(pl.col("headline").str.len_chars() > 30)
    .sort(["timestamp", "headline"], descending=[True, False])
)
print(
    f"Archive spans {news_df['timestamp'].min():%Y-%m-%d} to {news_df['timestamp'].max():%Y-%m-%d}"
)
print(f"Headlines in archive: {news_df.height:,}")
print(f"Headlines the ESG screen selects: {esg_news.height:,}")


# %% [markdown]
# <a id="the-e-s-and-g-taxonomy"></a>
#
# ### E、S、G 分类体系
#
# 第二组关键词列表将已筛选的标题归入一个类别。这些词是分析师最先想到的词，且其
# 顺序会影响结果：先测试环境类，再测试社会类，最后测试治理类。因此，关于董事会
# 气候政策的标题会被归为环境类。


# %%
ESG_CATEGORY_TERMS = {
    "Environmental": [
        "carbon",
        "emission",
        "environmental",
        "environment",
        "solar",
        "sustainab",
        "net-zero",
        "net zero",
        "climate",
        "renewable",
        "wind",
        "pollution",
        "deforestation",
        "water scarcity",
        "green bond",
        "clean energy",
    ],
    "Social": [
        "worker",
        "safety",
        "labor",
        "labour",
        "diversity",
        "data breach",
        "customer",
        "human rights",
        "community",
        "social responsibility",
    ],
    "Governance": [
        "board",
        "ceo",
        "chief executive",
        "compensation",
        "shareholder",
        "governance",
        "audit",
        "disclosure",
    ],
}


def categorize_esg(text: str) -> str:
    """根据关键词分配 ESG 类别；若无匹配词项，则归为其他。"""
    lowered = text.lower()
    for category, terms in ESG_CATEGORY_TERMS.items():
        if any(term in lowered for term in terms):
            return category
    return "Other"


# %% [markdown]
# <a id="what-the-pool-contains"></a>
#
# ### 池中包含哪些内容
#
# 抽样前先将分类体系应用到所有已筛选标题。


# %%
esg_news = esg_news.with_columns(
    pl.col("headline").map_elements(categorize_esg, return_dtype=pl.String).alias("category")
)
pool_counts = esg_news.group_by("category").len().sort("len", descending=True)
pool_counts

# %% [markdown]
# 该筛选器名为 ESG 筛选器，但其返回结果却是环境类新闻。数量差异极大：与环境类
# 新闻相比，社会类和治理类标题的总数几乎可以忽略。
#
# 筛选器自身的两个属性在很大程度上造成了这一结果，而且它们都能直接从上方代码看出，
# 而非通过推断得出。
#
# **筛选词列表不均衡。** 环境类词项是常见的单词——*climate*、*carbon*、*solar*、
# *renewable*、*emission*——标题只需包含其中一个即可。社会类和治理类词项则大多是
# 必须完整出现在标题中的复合短语：*social responsibility*、*labor rights*、
# *board independence*、*executive compensation*。这些主题实际使用的普通词语——
# *board*、*pay*、*workers*、*safety*——只出现在分类器列表中，并未进入筛选模式；
# 因此，涉及劳资纠纷的标题一开始就不会入选，后续也无从分类。
#
# **分类器打破平局时偏向环境类。** 它首先测试环境类词项，因此关于董事会气候政策
# 的标题会归为环境类，而非治理类。
#
# 这些结果*不能*证明关键词筛选本质上偏向环境类。要得出这一结论，需要替代筛选词表
# 和由本 Notebook 之外的人标注的标题集，而本例两者都没有。它能够证明且值得保留的
# 结论是：关键词筛选的结果组成取决于词表；失衡程度可能大到导致标签错误；而检查
# 这些失衡只需一次 group-by。
#
# `MAX_HEADLINES` 是整个样本的数量预算，平均分配到三个类别中。因此，快速测试设置
# 的上限会决定快速测试实际运行的样本量。
#
# 它还决定抽样方式。按当前比例随机抽取 20 个标题，样本将几乎全是环境类，且很可能
# 一个社会类或治理类标题都没有。因此下方采用分层抽样，从每类抽取相同数量，确保三类
# 都在样本中；这本身也承认筛选器无法按原比例提供这三类内容。

# %%
esg_categories = ("Environmental", "Social", "Governance")
if MAX_HEADLINES > 0:
    # 使用商和余数分配数量，因此上限小于类别数时，样本数量按上限确定，而非每类各取一条。
    quota, extra = divmod(MAX_HEADLINES, len(esg_categories))
    quotas = [quota + (1 if index < extra else 0) for index in range(len(esg_categories))]
else:
    quotas = [PER_CATEGORY] * len(esg_categories)

selected_headlines = pl.concat(
    [
        group.sample(min(quota, group.height), seed=SEED)
        for category, quota in zip(esg_categories, quotas, strict=True)
        if quota and (group := esg_news.filter(pl.col("category") == category)).height
    ]
).sort(["timestamp", "headline"], descending=[True, False])
ESG_HEADLINES = selected_headlines["headline"].to_list()
selection_sha256 = hashlib.sha256(
    "\n".join(
        f"{row['timestamp'].isoformat()}|{row['headline']}"
        for row in selected_headlines.iter_rows(named=True)
    ).encode()
).hexdigest()
print(f"Stratified sample: {len(ESG_HEADLINES)} headlines")
print(dict(selected_headlines.group_by("category").len().sort("category").iter_rows()))
print(f"Selected-row SHA-256: {selection_sha256}")


# %% [markdown]
# <a id="sentiment-based-headline-classification"></a>
#
# ### 基于情感的标题分类
#
# 将 FinBERT 用作情感代理模型。在生产环境中，应以专门的 ESG 分类器（例如 FinBERT-ESG）
# 替代此方法，生成细粒度分类体系的输出。


# %% [markdown]
# <a id="load-the-sentiment-classifier"></a>
#
# ### 加载情感分类器
#
# 生产运行要求使用固定版本的 FinBERT 快照。若缺少依赖，程序会停止，而非静默更换
# 生成报告结果所用的模型。
#


# %%
def load_finbert_pipeline():
    """返回固定版本的 FinBERT 情感分析流程。"""
    tokenizer = AutoTokenizer.from_pretrained(
        FINBERT_MODEL,
        revision=FINBERT_REVISION,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        FINBERT_MODEL,
        revision=FINBERT_REVISION,
        local_files_only=True,
    )
    classifier = pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        device=INFERENCE_DEVICE,
    )
    return classifier, FINBERT_MODEL


# %% [markdown]
# <a id="classify-the-sample"></a>
#
# ### 对样本分类
#
# 使用 FinBERT 分类并添加 E/S/G 标签，分别计量模型加载和推理耗时。若吞吐量计算包含
# 一次性的权重加载成本，它反映的只是当时测量的批量大小，而非模型性能：处理 20 个
# 标题时，加载成本占主导；若据此估算夜间任务，吞吐量可能会相差一个数量级。


# %%
def classify_esg_headlines(headlines: list) -> pl.DataFrame:
    """使用 FinBERT 对标题分类，并分别计量加载和推理耗时。"""
    load_start = time.time()
    classifier, model_used = load_finbert_pipeline()
    load_seconds = time.time() - load_start

    parameter_device = next(classifier.model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"FinBERT parameters are on {parameter_device}, not CUDA.")
    print(f"Sentiment model in use: {model_used} on {parameter_device}")

    inference_start = time.time()
    results = []
    for headline in headlines:
        result = classifier(headline[:512])[0]  # 截断到模型允许的最大长度
        results.append(
            {
                "headline": headline,
                "model": model_used,
                "category": categorize_esg(headline),
                "sentiment": result["label"],
                "confidence": result["score"],
            }
        )
    inference_seconds = time.time() - inference_start

    per_headline_ms = 1_000 * inference_seconds / max(len(headlines), 1)
    print(f"Model load:  {load_seconds:.2f}s, paid once per process")
    print(f"Inference:   {inference_seconds:.2f}s for {len(headlines)} headlines")
    print(
        f"             {per_headline_ms:.1f} ms each, {len(headlines) / inference_seconds:.0f} per second"
    )
    print(
        f"Load is {load_seconds / (load_seconds + inference_seconds):.0%} of the wall clock at "
        f"this batch size, and a smaller share of it at every larger one."
    )

    return pl.DataFrame(results).with_columns(
        pl.lit(per_headline_ms).alias("inference_ms_per_headline"),
        pl.lit(load_seconds).alias("model_load_seconds"),
    )


# %% [markdown]
# 每个标题对应一行，包含类别、标签和置信度。因子流程可以直接使用这种结构化输出；
# 这正是分类相对于叙述式答案的结构优势，无论叙述式答案质量如何。
# %%
# 运行分类
print("=== Approach A: Pretrained FinBERT Inference ===\n")

classification_results = classify_esg_headlines(ESG_HEADLINES)
print("\nClassification Results:")
classification_results

# %% [markdown]
# `confidence` 列是 FinBERT 对三个情感类别输出的 softmax 分数。它不是标签正确的
# 概率，也完全不代表旁边 ESG 类别的置信度；该类别来自关键词匹配，未带任何不确定性
# 度量。

# %% [markdown]
# <a id="approach-b-rag-interface-contract"></a>
#
# ## 方案 B：RAG 接口约定
#
# RAG 实现必须使用检索到的证据、引文和明确拒答来回答开放式问题。本 Notebook 记录
# 这项约定，不会虚构答案、引文、置信度或延迟。

# %%
# RAG 示例 ESG 问题
ESG_QUESTIONS = [
    "Summarize the company's strategy for reducing Scope 2 emissions and list any stated targets.",
    "What key performance indicators does the company use to track progress on sustainability?",
    "Identify governance concerns related to executive compensation or board independence.",
]

if MAX_QUESTIONS > 0:
    ESG_QUESTIONS = ESG_QUESTIONS[:MAX_QUESTIONS]


# %% [markdown]
# <a id="declare-the-evidence-contract"></a>
#
# ### 声明证据约定
#
# 每个问题都定义了实时助手在其输出可纳入比较前必须返回的证据。


# %%
def build_rag_contract(questions: list[str]) -> pl.DataFrame:
    """返回未来实时 RAG 运行所需的验证字段。"""
    return pl.DataFrame(
        {
            "question": questions,
            "required_output": ["grounded narrative"] * len(questions),
            "required_evidence": ["source id + quoted span"] * len(questions),
            "required_checks": ["citation support + abstention"] * len(questions),
            "measured_here": [False] * len(questions),
        }
    )


# %% [markdown]
# 这是规格说明，而非运行结果。`05_10k_rag_assistant` 实现了检索部分；在与上方分类器
# 比较之前，仍需对实时生成结果的引文支持和拒答行为进行评分。
# %%
# 运行 RAG 分析
print("\n=== Approach B: RAG Interface Contract ===\n")

rag_contract = build_rag_contract(ESG_QUESTIONS)
print("\nRequired RAG evidence:")
rag_contract

# %% [markdown]
# 每行的 `measured_here` 均为 false；设置该列是为了明确此表不能被误读为运行结果。

# %% [markdown]
# <a id="comparison-classification-vs-rag"></a>
#
# ## 对比：分类与 RAG
#
# 此表将已实现的筛选器与未来 RAG 系统必须满足的要求区分开来。

# %%
# 构建比较表
comparison = pl.DataFrame(
    {
        "Dimension": [
            "Primary Output",
            "Scalability",
            "Flexibility",
            "Verifiability",
            "Knowledge Updates",
            "Latency",
            "Best Use Case",
        ],
        "Implemented Screening": [
            "Keyword category + sentiment label",
            "High (batch processing)",
            "Low (fixed taxonomy)",
            "Indirect (confidence)",
            "Update rules or replace model",
            "Measured here, load and inference apart",
            "Systematic factor construction",
        ],
        "RAG Contract": [
            "Requires narrative + citations",
            "Not measured here",
            "Open-ended by design",
            "Requires cited source spans",
            "Requires corpus provenance",
            "Not measured here",
            "Due-diligence interface specification",
        ],
    }
)

print("\n=== Approach Comparison ===\n")
comparison

# %% [markdown]
# 本次运行能够为“灵活性”一行提供数值依据。根据第 2 节的测量结果，固定分类体系的
# 灵活性较低：筛选器无法按比例提供社会类或治理类标题，调整关键词列表顺序也无法解决。

# %% [markdown]
# <a id="decision-framework"></a>
#
# ## 决策框架
#
# 使用以下框架选择适当的方法：
#
# | 问题 | 选择分类 | 选择 RAG |
# |----------|----------------------|------------|
# | 需要处理数千份文档？ | **是** | 否 |
# | 需要数值时间序列？ | **是** | 否 |
# | 需要解释推理过程？ | 否 | **是** |
# | 需要提出后续问题？ | 否 | **是** |
# | 需要实时处理？ | **是** | 视情况而定 |
# | 知识频繁变化？ | 否 | **是** |

# %%
# 性能比较
print("\n=== Performance Statistics ===\n")

# 分类统计
if classification_results.height > 0:
    print("Classification Approach:")
    print(f"  Headlines processed: {classification_results.height}")
    print(f"  Unique categories: {classification_results['category'].n_unique()}")
    avg_confidence = classification_results["confidence"].mean()
    if avg_confidence is not None:
        print(f"  Average confidence: {avg_confidence:.2%}")

# RAG 约定状态
print("\nRAG Contract:")
print(f"  Questions specified: {rag_contract.height}")
print("  Answers generated: 0")
print("  Latency measured: No")

# %% [markdown]
# 样本中出现三种 ESG 类别中的两种，仅仅是因为抽样时采用了分层方法，以确保纳入这些类别。

# %% [markdown]
# <a id="4-the-screen-in-two-pictures"></a>
#
# ## 4. 用两幅图展示筛选结果
#
# 根据构造方式，样本中的各类别数量相等，因此绘制样本计数只会展示分层抽样，而非数据
# 本身。左侧面板展示这些类别所抽取自的完整池，计数跨越三个数量级，因此使用对数坐标。
# 右侧面板展示分层样本的 FinBERT 情感分类结果。

# %%
category_counts = classification_results.group_by("category").len().sort("len", descending=True)
sentiment_counts = classification_results.group_by("sentiment").len().sort("len", descending=True)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Selected pool by category", "Sentiment in the stratified sample"),
    horizontal_spacing=0.16,
)
fig.add_trace(
    go.Bar(
        x=pool_counts["category"],
        y=pool_counts["len"],
        marker_color=COLORS["blue"],
        text=pool_counts["len"],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=sentiment_counts["sentiment"],
        y=sentiment_counts["len"],
        marker_color=COLORS["amber"],
        text=sentiment_counts["len"],
        textposition="outside",
    ),
    row=1,
    col=2,
)
fig.update_layout(
    title="What the ESG keyword screen selects, and how FinBERT scores a sample",
    height=430,
    showlegend=False,
    margin=dict(t=90),
)
fig.update_yaxes(title_text="Headlines (count, log scale)", type="log", row=1, col=1)
fig.update_yaxes(title_text="Headlines (count)", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two bar panels. Left, the selected pool by ESG category on a logarithmic count axis: "
    "the environmental bar runs off the top of the others by more than an order of "
    "magnitude, with uncategorised, governance and social following far below it in that "
    "order. Right, sentiment over the stratified sample on a linear axis: neutral is the "
    "tallest bar, positive next, negative slightly below it.",
)

# %%
print("\n=== ESG Analysis Comparison Summary ===")
print(f"Classification: {classification_results.height} headlines -> numeric scores")
print(f"RAG: {rag_contract.height} question contracts -> no generated answers")
print("\nBoundary: execute and evaluate a cited RAG producer before comparing performance")

# %%
completion_record = {
    "selected_rows_sha256": selection_sha256,
    "headlines": classification_results.height,
    "rag_questions": rag_contract.height,
    "models": classification_results["model"].unique().sort().to_list(),
    "model_revision": FINBERT_REVISION,
    "device": "cuda" if INFERENCE_DEVICE == 0 else "cpu",
    "category_counts": category_counts.to_dicts(),
    "sentiment_counts": sentiment_counts.to_dicts(),
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **命名关键词筛选器前，先检查它实际选出了什么。** 第 2 节将分类器应用于整个筛选
#    结果池；该筛选器返回的环境类新闻占比极高，因此称其为“ESG 筛选器”会造成误导。
#    筛选器本身有两个可见原因：环境类词项是常见单词，而社会类和治理类词项是必须完整
#    出现在标题中的复合短语；分类器打破平局时也偏向环境类。此结果是否适用于其他关键
#    词筛选器，本 Notebook 无法回答；需要其他词表和独立标注。只需一次 group-by 就能
#    发现该问题。
#
# 2. **样本无法展示样本池中不存在的内容。** 从该样本池中随机抽取 20 个标题，结果会
#    以环境类为主，而且很可能完全没有社会类或治理类标题。正是分层抽样将三种类别都
#    放进了分类器；这种抽样干预必须明确说明，因为抽样后的类别数量反映的是抽样方法，
#    而非新闻内容。
#
# 3. **单独计量模型加载和推理时间。** 在此批量规模下，一次性加载权重的成本占总用时
#    很大一部分，因此将两者合并计算的吞吐量反映的是批量规模，而非模型本身。
#
# 4. **分类可直接生成投资组合建模所需的输出**，这是保留分类方法的理由：每份文档一行、
#    每行带有标签和分数，可直接输入因子模型。叙述式答案即使引文充分，也不能直接做到这一点。
#
# 5. **本 Notebook 的 RAG 部分是约定，不是结果。** 本例没有生成答案，因此没有报告其延迟、
#    质量或比较结果。`05_10k_rag_assistant` 实现了检索部分；引文和拒答检查见
#    `04_ragas_evaluation`。
#
# **下一步**：[`07_institutional_holdings_graph`](07_institutional_holdings_graph.ipynb)
# 根据 13F 申报文件构建图结构特征。
#
# **书中对应内容**：第 22.8 节，讨论如何在 RAG 和微调之间选择。
