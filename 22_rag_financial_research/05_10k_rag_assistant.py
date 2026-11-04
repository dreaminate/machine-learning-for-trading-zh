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
# <a id="10-k-due-diligence-assistant-rag-with-verifiable-citations"></a>
#
# # 10-K 尽职调查助手：带可核验引文的 RAG
#
# **Docker image**: `ml4t-gpu`
#
# **第 22 章：金融研究中的 RAG**
#
# 面向 10-K 申报文件的尽职调查助手：采用句子窗口分块、本地 BGE-small 嵌入、
# ChromaDB 索引和查询引擎，并通过提示要求引文和必要时拒答。
#
# **随附运行实际执行和未执行的内容。** `RUN_LIVE_LLM` 默认为 false，因此不会进行
# 生成：查询引擎仅充当检索器；引文提示只写在代码中，从未发送给模型。下方有关检索
# 的内容均为实测结果。有关引文和拒答的要求只是 Notebook 声明的约定，并非实测行为。
# 若启用该开关，需要 OpenAI 密钥，且运行不再可复现，因此默认将其关闭。
#
# 实测检索处理一个语料可回答的问题、三个不可回答的问题，以及一个关于氦沸点的问题。
# 第 6 节会讨论检索器如何体现这些差异。
#
# **学习目标**
#
# 完成本 Notebook 后，你将能够：
#
# - 完整构建申报文件索引：加载、分块、嵌入、持久化并检索。
# - 说明 `similarity_top_k` 检索器的命中数为何无法检测错误检索，以及应改为测量什么。
# - 说明向量存储返回的分数实际含义，以及从排序到接受或拒答的决策之间还缺少什么。
# - 运行“检索—提取—计算—叙述”流程，并说明语言模型为何不参与其中某一步。
#
# **前置条件**
#
# - SP100 10-K 语料。注意 [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb)
#   对语料的分析：存储文本是围绕每份申报文件首次提及供应商的位置截取的窗口，而非
#   完整报告。第 5 节会说明这一点为何重要。
# - 用于生成嵌入的 CUDA GPU。无需 API 密钥：嵌入模型在本地运行，LLM 路径已关闭。
#
# **书中对应内容**：第 22.8 节关于 10-K 助手的内容，以及第 22.6 节关于约束式提示的内容。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""10-K 尽职调查助手：用于 SEC 申报文件、带可核验引文的 RAG 流程。"""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import plotly.graph_objects as go
import torch

# LlamaIndex 核心组件 + ChromaDB + OpenAI LLM 后端
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI as OpenAILLM
from llama_index.vector_stores.chroma import ChromaVectorStore

# ML4T 配置
from data import DataNotFoundError, iter_sec_filings
from utils.paths import get_output_dir
from utils.style import COLORS, show_plotly_with_alt

VECTOR_STORE_DIR = get_output_dir(22, "10k_rag_assistant") / "vector_store"
VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

# %% tags=["parameters"]
MAX_DOCS = 20
TOP_K = 5
RUN_LIVE_LLM = False
REQUIRE_GPU = True

# %%
if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This embedding workload requires the ml4t-gpu service with CUDA.")

EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EMBEDDING_CACHE_DIR = os.environ.get("HF_HUB_CACHE")
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
OPENAI_AVAILABLE = RUN_LIVE_LLM and bool(os.getenv("OPENAI_API_KEY"))
if RUN_LIVE_LLM and not OPENAI_AVAILABLE:
    raise RuntimeError("RUN_LIVE_LLM=True requires OPENAI_API_KEY.")

print("LlamaIndex + ChromaDB available")
print(f"Embedding device: {EMBEDDING_DEVICE}")
print(f"Generation mode: {'live OpenAI' if OPENAI_AVAILABLE else 'retrieval only'}")
print()
print(f"Max documents: {MAX_DOCS}")
print(f"Similarity top_k: {TOP_K}")

# 数据源：优先使用规范的 SP100 10-K Parquet 语料。
# 若没有预先准备好的数据集，则回退到 PDF/TXT/MD 文件平铺存放的目录，
# 供临时实验使用。
HAS_CANONICAL_CORPUS = True
try:
    _peek = next(iter_sec_filings(form_type="10-K", universe="sp100"), None)
    if _peek is None:
        HAS_CANONICAL_CORPUS = False
except DataNotFoundError:
    HAS_CANONICAL_CORPUS = False

SEC_FILINGS_DIR = get_output_dir(22, "sec_filing_pipeline") / "sec_filings_10k"
SEC_FILINGS_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# `MAX_DOCS` 和 `TOP_K` 分别设置索引规模和每次检索的深度。两者取值均较小，使本
# Notebook 可在一分钟内运行；但它们都不会改变所执行的流程。

# %% [markdown]
# <a id="2-document-ingestion"></a>
#
# ## 2. 文档摄取
#
# 当前实现针对规范申报文本使用句子窗口分块。生产级解析器还可以保留章节和表格结构，
# 但本 Notebook 不会测量这些属性。


# %% [markdown]
# <a id="load-filings-from-disk"></a>
#
# ### 从磁盘加载申报文件
#
# 优先使用上游生成的 SP100 Parquet 语料。仍支持平铺存放的 PDF、TXT 和 Markdown
# 文件，以供临时实验使用；但真实语料缺失时，Notebook 不会再伪造样例申报文件。


# %%
def load_canonical_documents(max_docs: int = 10):
    """以稳定顺序加载规范 SP100 10-K 申报文件中的前 N 份。"""
    documents = []
    records = [
        record
        for record in iter_sec_filings(form_type="10-K", universe="sp100")
        if record.get("text")
    ]
    records.sort(
        key=lambda record: (
            str(record["symbol"]),
            str(record["filing_date"]),
            str(record["accession_no"]),
        )
    )
    for record in records[:max_docs]:
        accession_no = record["accession_no"]
        metadata = {
            "symbol": record["symbol"],
            "cik": record.get("cik"),
            "year": record.get("year"),
            "filing_date": str(record["filing_date"]),
            "company_name": record.get("company_name"),
            "accession_no": accession_no,
        }
        documents.append(Document(text=record["text"], doc_id=accession_no, metadata=metadata))
    return documents


# %% [markdown]
# <a id="load-and-route-filing-formats"></a>
#
# ### 加载并分派申报文件格式
#
# 如果规范的 SP100 语料可用，则从中读取 10-K 记录。否则回退到 Notebook 临时目录中
# 平铺存放的 PDF/TXT/MD 文件。


# %%
def load_documents(filings_dir: Path, max_docs: int = 10):
    """加载 10-K 申报文件：优先使用规范 Parquet 语料，否则回退到平铺文件。"""
    if HAS_CANONICAL_CORPUS:
        print(f"Loading up to {max_docs} 10-K filings from canonical SP100 corpus")
        documents = load_canonical_documents(max_docs)
        print(f"Loaded {len(documents)} parquet-backed documents")
        return documents

    pdf_files = sorted(filings_dir.rglob("*.pdf"))
    txt_files = sorted(filings_dir.rglob("*.txt"))
    md_files = sorted(filings_dir.rglob("*.md"))
    all_files = (pdf_files + txt_files + md_files)[:max_docs]

    if not all_files:
        raise FileNotFoundError(
            "No staged 10-K filings found. Run 01_sec_filing_pipeline.py or point "
            f"SEC_FILINGS_DIR at a directory of PDF/TXT/MD filings under {filings_dir}."
        )

    print(f"Loading {len(all_files)} documents from {filings_dir}")
    reader = SimpleDirectoryReader(
        input_files=[str(f) for f in all_files],
        filename_as_id=True,
    )
    documents = reader.load_data()
    print(f"Loaded {len(documents)} document chunks")
    return documents


# %% [markdown]
# 若两个来源都为空，`load_documents` 会报错，而不会使用合成文本代替。真实语料缺失时
# 若 RAG 演示自行编造语料，便是在回答虚无的问题，却仍报告成功；本 Notebook 要避免的
# 正是这种失败。
# %%
# 加载文档
documents = load_documents(SEC_FILINGS_DIR, MAX_DOCS)

if documents:
    print("\nSample document preview (first 500 chars):")
    print("-" * 50)
    print(documents[0].text[:500])
    print("-" * 50)

# %% [markdown]
# 预览文本从词语中间开始。这些正是 `01_sec_filing_pipeline` 所述的文本摘录窗口，
# 并非完整申报文件；其内容决定了索引能够回答哪些问题。

# %% [markdown]
# <a id="3-chunking-and-embedding"></a>
#
# ## 3. 分块与嵌入
#
# 我们将文档切分为句子窗口，并使用本地通用模型生成嵌入。若要对金融领域专用候选
# 模型的质量作出断言，必须先进行经过评判的比较。
#
# 此处使用本地 `BAAI/bge-small-en-v1.5` 模型，因此无需 API 密钥即可运行 Notebook；
# 若已设置相应 API 密钥，也可替换为 OpenAI 的 `text-embedding-3-small` 或
# voyage-finance-2。


# %% [markdown]
# <a id="configure-llamaindex-settings"></a>
#
# ### 配置 LlamaIndex 设置
#
# 设置 LLM、嵌入模型和分块策略。Chroma 集合会写入磁盘，但下方构建步骤每次运行时
# 都会删除并重建集合，因此持久化的作用是便于检查，而非实现热启动。


# %% [markdown]
# <a id="build-the-retrieval-index"></a>
#
# ### 构建检索索引
#
# 此函数配置分块、嵌入和可选的 ChromaDB 持久化，再构建查询引擎所用的索引。


# %%
def create_index(documents, persist_dir: Path = None):
    """使用 SentenceSplitter 分块创建向量索引，并可选持久化到 ChromaDB。"""
    if not documents:
        print("Cannot create index - no documents")
        return None

    # 本地嵌入模型（无需 API 密钥）
    embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        device=EMBEDDING_DEVICE,
        cache_folder=EMBEDDING_CACHE_DIR,
        revision=BGE_REVISION,
    )
    parameter_device = next(embed_model._model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Embedding parameters are on {parameter_device}, not CUDA.")
    print(f"Embedding parameters: {parameter_device}")
    Settings.embed_model = embed_model

    # LLM：若 OpenAI 可用则使用，否则仅执行检索
    if OPENAI_AVAILABLE:
        Settings.llm = OpenAILLM(model="gpt-4o-mini", temperature=0.1)
    else:
        Settings.llm = None

    Settings.node_parser = SentenceSplitter(
        chunk_size=512, chunk_overlap=50, paragraph_separator="\n\n"
    )
    return _build_vector_index(documents, persist_dir)


# %%
def _build_vector_index(documents, persist_dir: Path | None):
    """构建已配置的内存索引或持久化向量索引。"""
    if persist_dir:
        print(f"Creating persistent ChromaDB index at {persist_dir}")
        chroma_client = chromadb.PersistentClient(path=str(persist_dir))
        collection_name = "10k_filings"
        if collection_name in [item.name for item in chroma_client.list_collections()]:
            chroma_client.delete_collection(collection_name)
        chroma_collection = chroma_client.create_collection(collection_name)
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
    else:
        print("Creating in-memory index")
        index = VectorStoreIndex.from_documents(documents)

    print(f"Index created with {len(documents)} documents")
    return index


# %% [markdown]
# 每次运行都会删除并重建集合，因此早先语料中的节点不会混入之后的比较。代价是每次
# 都要重新执行嵌入；这是必要的权衡：累积保留的索引速度更快，但不再能代表其中当前
# 存储的文档。
# %%
# 创建或加载索引
index = create_index(documents, VECTOR_STORE_DIR)

# %% [markdown]
# <a id="4-query-engine-with-citation-prompting"></a>
#
# ## 4. 带引文提示的查询引擎
#
# 查询引擎使用约束式提示，以确保：
# 1. 答案仅以检索上下文为依据；
# 2. 引文指向具体页码或章节；
# 3. 信息不足时明确表达不确定性。

# %%
# 用于生成引文的约束式系统提示
CITATION_PROMPT = """You are an expert financial analyst conducting due diligence on SEC 10-K filings.

CRITICAL INSTRUCTIONS:
1. Answer the question based ONLY on the information provided in the context below.
2. Do NOT use any outside knowledge or make assumptions beyond what is explicitly stated.
3. For each factual claim, include an inline citation referencing the source.
4. If the context does not contain sufficient information, state clearly: "The provided documents do not contain sufficient information to answer this question."
5. Structure your answer clearly with key points highlighted.

Context:
{context_str}

Question: {query_str}

Answer (with citations):"""


# %% [markdown]
# <a id="create-the-query-interface"></a>
#
# ### 创建查询接口
#
# 查询引擎使用受约束的问答提示封装索引，使检索和生成遵循相同的引文约定。


# %%
def create_query_engine(index, top_k: int = 5):
    """
    创建带引文提示的查询引擎。

    若 LLM 不可用，则直接返回检索器，进入仅检索模式（展示无需生成即可完成索引和搜索）。
    """
    if index is None:
        print("No index available - cannot create query engine")
        return None

    if not OPENAI_AVAILABLE:
        print(f"Retrieval-only mode (no LLM) - returning retriever with top_k={top_k}")
        return index.as_retriever(similarity_top_k=top_k)

    qa_prompt = PromptTemplate(CITATION_PROMPT)

    query_engine = index.as_query_engine(
        similarity_top_k=top_k,
        text_qa_template=qa_prompt,
        response_mode="compact",
    )

    print(f"Query engine created with top_k={top_k}")
    return query_engine


# %% [markdown]
# 当 `RUN_LIVE_LLM` 为 false 时，此处仅返回检索器，且上方的 `CITATION_PROMPT` 不会
# 被发送给任何服务。该提示仅供阅读；已提交的运行结果中没有可用于核对的生成答案。
# %%
# 创建查询引擎
query_engine = create_query_engine(index, TOP_K)

# %% [markdown]
# <a id="5-demonstration-queries"></a>
#
# ## 5. 演示查询
#
# 共五个问题，其中第一个和最后一个是对照项，而非演示问题。它们用于第 6 节与中间
# 三个问题作比较。
#
# 1. **可回答。** 语料是围绕申报文件中竞争者和供应商讨论内容截取的叙述文本，包含
#    回答此问题所需的证据。
# 2. **财务报表中的数值。** 语料不包含财务报表，因此没有相关证据。
# 3. **跨章节综合。** 所需信息分布在从未摄取的章节中。
# 4. **客户集中度披露。** 相关信息同样不在语料中。
# 5. **完全超出领域。** 这是一个物理问题，不含金融术语，也与语料无关。
#
# 如果检索器能够报告失败，问题 2 至 5 的结果应与问题 1 不同。

# %%
TEST_QUERIES = [
    "How does the company compete against low-cost competitors and protect its intellectual property?",
    "What was the revenue growth percentage in fiscal year 2023?",
    "Based on the MD&A and Risk Factors sections, what were the primary drivers of revenue growth, and what risks could threaten this growth?",
    "What percentage of revenue comes from the top 10 customers?",
    "What is the boiling point of helium at standard atmospheric pressure?",
]


# %% [markdown]
# <a id="execute-constrained-due-diligence-queries"></a>
#
# ### 执行带约束的尽职调查查询
#
# 将一个分析师问题输入引擎，并同时返回答案和检索到的来源片段，以便检查证据支撑质量。
#
# %% [markdown]
# <a id="normalize-retrieved-nodes"></a>
#
# #### 归一化检索节点
#
# 检索模式与生成模式使用相同的来源提取方式。


# %%
def source_records(nodes) -> list[dict]:
    """保留完整分块用于评分，并另生成截短副本用于展示。"""
    return [
        {
            "text": node.text,
            "text_preview": node.text[:200] + "..." if len(node.text) > 200 else node.text,
            "score": getattr(node, "score", None),
            "metadata": node.metadata if hasattr(node, "metadata") else {},
        }
        for node in nodes
    ]


# %%
def run_query(engine, query: str) -> dict:
    """执行查询，不吞掉检索或生成过程中的错误。"""
    if engine is None:
        return {
            "query": query,
            "answer": "Query engine not available - see setup instructions",
            "sources": [],
            "status": "no_engine",
        }

    # 仅检索模式（retriever 对象）
    if hasattr(engine, "retrieve") and not hasattr(engine, "query"):
        nodes = engine.retrieve(query)
        sources = source_records(nodes)
        answer = (
            f"[Retrieval-only] {len(nodes)} chunks retrieved. Top chunk: {nodes[0].text[:300]}..."
            if nodes
            else "[Retrieval-only] No matching chunks."
        )
        return {
            "query": query,
            "answer": answer,
            "sources": sources,
            "source_count": len(sources),
            "status": "success",
        }

    # 完整查询引擎（含 LLM）
    response = engine.query(query)
    sources = source_records(response.source_nodes) if hasattr(response, "source_nodes") else []

    return {
        "query": query,
        "answer": str(response),
        "sources": sources,
        "source_count": len(sources),
        "status": "success",
    }


# %%
# 运行测试查询
print("=== Running Test Queries ===\n")

query_results = []
for i, query in enumerate(TEST_QUERIES, 1):
    print(f"Query {i}: {query}")
    print("-" * 60)

    result = run_query(query_engine, query)
    query_results.append(result)

    print(f"Answer: {result['answer'][:500]}...")
    print(f"Sources: {result.get('source_count', 0)} chunks retrieved")
    print(f"Status: {result['status']}")
    print("\n")

# %% [markdown]
# 所有查询均报告 `Status: success` 并返回五个片段，包括关于氦的问题。下一节将讨论
# 此处“成功”的实际含义。

# %% [markdown]
# <a id="6-what-a-retrievers-success-means"></a>
#
# ## 6. 检索器的成功意味着什么
#
# 一个直观的运行检查是检索覆盖率：返回至少一个来源片段的查询占比。但该指标在此
# 同样毫无价值；编写类似指标前，有必要先弄清原因。
#
# `index.as_retriever(similarity_top_k=k)` 会根据相似度为每个节点排序并返回前 k 个。
# 它没有相关性阈值，因此只要索引非空，无论查询是什么，都会准确返回
# `min(k, n_nodes)` 个片段。因此，索引构建成功后覆盖率永远为 1，只有索引构建失败
# 时才会为 0。它测量的是摄取环节，却使用检索质量的术语来报告结果。
#
# 下方仍会计算这一指标，因为它对氦沸点问题也返回完整分数，这正是要展示的重点。
# 旁边还会显示两项可能失败的检查：检索器给其最佳片段的相似度，以及该片段包含的
# 问题特征词项。


# %%
CITATION_PATTERN = re.compile(r"\[(?:c\d+|\d+)\]", re.IGNORECASE)


# %% [markdown]
# <a id="score-generated-answer-behavior"></a>
#
# ### 为生成答案的行为评分
#
# 仅在明确启用实时 LLM 时才执行这些检查。


# %%
def answer_diagnostics(answered: list[dict]) -> tuple[float, float]:
    markers = ["do not contain sufficient information", "insufficient information", "cannot answer"]
    cited = sum(bool(CITATION_PATTERN.search(result.get("answer", ""))) for result in answered)
    abstentions = sum(
        any(marker in result.get("answer", "").lower() for marker in markers) for result in answered
    )
    denominator = max(len(answered), 1)
    return cited / denominator, abstentions / denominator


# %%
def evaluate_query_outputs(query_results: list[dict], llm_active: bool) -> dict:
    """根据查询输出计算轻量级诊断指标。

    引文存在率和拒答率需要一个由 LLM 支持的查询引擎（仅检索模式不会生成答案）。当
    `llm_active` 为 False 时，这些比率会报告为 None，以明确说明当前是仅检索模式，
    而非静默地将 `[Retrieval-only]` 前缀当作引文评分。"""
    if not query_results:
        return {
            "retrieval_coverage": 0.0,
            "citation_presence_rate": None,
            "abstention_rate": None,
            "n_queries": 0,
            "mode": "retrieval_only" if not llm_active else "full",
        }

    answered = [r for r in query_results if r.get("status") == "success"]
    retrieval_coverage = sum(1 for r in answered if r.get("source_count", 0) > 0) / max(
        len(answered), 1
    )

    if not llm_active:
        return {
            "retrieval_coverage": retrieval_coverage,
            "citation_presence_rate": None,
            "abstention_rate": None,
            "n_queries": len(query_results),
            "mode": "retrieval_only",
        }

    citation_rate, abstention_rate = answer_diagnostics(answered)
    return _full_mode_metrics(
        retrieval_coverage, citation_rate, abstention_rate, len(query_results)
    )


# %% [markdown]
# <a id="two-checks-that-can-fail"></a>
#
# ### 两项可能失败的检查
#
# `top_similarity` 是检索器给其最佳片段的分数。`matched_terms` 列出问题中长度超过
# 四个字符、且不在简短停用词列表中的词语，查看它们是否出现在该片段中。这是判断
# 片段是否与查询相关的最粗略方法。


# %%
QUERY_STOPWORDS = {
    "about",
    "based",
    "comes",
    "could",
    "does",
    "primary",
    "sections",
    "their",
    "there",
    "these",
    "those",
    "what",
    "which",
    "whose",
}


def query_terms(query: str) -> set[str]:
    """提取问题中的特征词，即足够长、能够承载含义的词语。"""
    return {
        token
        for token in re.findall(r"[A-Za-z]+", query.lower())
        if len(token) > 4 and token not in QUERY_STOPWORDS
    }


retrieval_checks = []
for position, result in enumerate(query_results, 1):
    sources = result.get("sources") or []
    top = sources[0] if sources else None
    top_text = (top or {}).get("text", "").lower()
    score = top.get("score") if top else None
    retrieval_checks.append(
        {
            "query": position,
            "chunks": result.get("source_count", 0),
            "top_similarity": round(score, 3) if score is not None else None,
            "matched_terms": sorted(
                term for term in query_terms(result["query"]) if term in top_text
            ),
        }
    )

for check in retrieval_checks:
    matched = ", ".join(check["matched_terms"]) or "none"
    print(
        f"Query {check['query']}: {check['chunks']} chunks, "
        f"top similarity {check['top_similarity']}, "
        f"question terms present in the top chunk: {matched}"
    )

scores = [c["top_similarity"] for c in retrieval_checks if c["top_similarity"] is not None]
if scores:
    print(
        f"\nTop similarity across all {len(scores)} queries: {min(scores):.3f} to "
        f"{max(scores):.3f}, a spread of {max(scores) - min(scores):.3f}."
    )

# %% [markdown]
# 所有查询都返回了检索器的完整 `top_k` 数量，包括关于氦的问题。因此，下方的覆盖率
# 指标毫无信息量，正如前文所述。旁边的两项检查则并非如此，而且衡量内容各不相同。
#
# **首先说明分数的含义。** LlamaIndex 的 Chroma 适配器返回的不是余弦相似度，而是将
# Chroma 计算出的距离转换为 `exp(-distance)`。因此，距离为零时得分为 1，距离增加时
# 得分趋近于零。该分数只是距离的单调变换，没有单位，只用于结果排序。
#
# **排序结果符合预期。** 五个最高分的排序符合读者对问题的判断：可回答问题最高，
# 语料无法回答的三个金融问题居中，物理问题最低。嵌入模型能够正确判断哪个片段
# 最接近哪个查询。
#
# **排序并未给出决策界限。** 五个分数只覆盖上方所示范围的一部分；语料无论如何都
# 无法回答的问题，其得分并未显著偏低，只是相对较低。生产系统需要一个比较阈值，
# 但分数及其尺度都没有给出该值：阈值设在这段区间的不同位置，会改变五个问题中
# 哪些被接受。阈值的确定取决于语料、嵌入模型和距离指标，需要使用已知答案的问题
# 进行校准。
#
# **词项检查在一端有效，在另一端无用。** 它能清楚地区分物理问题，因为关于竞争和
# 供应商的片段不包含物理问题中的任何词语。但它无法区分语料无法回答的三个金融问题
# 与可回答问题，因为这些问题都与检索结果共享通用词语。它也无法处理同义改写，而
# 这正是引入嵌入模型的原因。它是烟雾报警器，不是完整指标。


# %%
def _full_mode_metrics(
    retrieval_coverage: float, citation_rate: float, abstention_rate: float, n_queries: int
) -> dict:
    """整理基于 LLM 的查询执行诊断结果。"""
    return {
        "retrieval_coverage": retrieval_coverage,
        "citation_presence_rate": citation_rate,
        "abstention_rate": abstention_rate,
        "n_queries": n_queries,
        "mode": "full",
    }


# %%
# 运行轻量级诊断
print("=== Lightweight Query Diagnostics ===\n")

ragas_metrics = evaluate_query_outputs(query_results, llm_active=OPENAI_AVAILABLE)

print("Evaluation Metrics:")
for metric, value in ragas_metrics.items():
    if value is None:
        print(f"  {metric}: n/a (LLM disabled)")
    elif isinstance(value, float):
        print(f"  {metric}: {value:.2%}")
    else:
        print(f"  {metric}: {value}")

# %% [markdown]
# 若绘制片段数量，会得到五根等高柱，这就是该指标的全部信息。检索器分数则包含更多
# 内容，因此图中展示的是逐查询柱状图，并标出最佳片段包含了问题中的多少词语。坐标
# 轴范围为 0 到 1，因为 `exp(-distance)` 在距离为零时达到 1，距离增加时逐渐趋近于零。

# %%
QUERY_LABELS = [
    "answerable",
    "FY revenue",
    "MD&A synthesis",
    "customer concentration",
    "out of domain",
]
labels = QUERY_LABELS[: len(retrieval_checks)] + [
    f"query {check['query']}" for check in retrieval_checks[len(QUERY_LABELS) :]
]
top_scores = [check["top_similarity"] or 0.0 for check in retrieval_checks]
term_counts = [len(check["matched_terms"]) for check in retrieval_checks]

fig = go.Figure(
    go.Bar(
        x=labels,
        y=top_scores,
        marker_color=COLORS["blue"],
        text=[
            f"{score:.2f}<br>{count} term{'' if count == 1 else 's'}"
            for score, count in zip(top_scores, term_counts, strict=True)
        ],
        textposition="outside",
    )
)
fig.update_layout(
    title="Top-chunk retriever score by query, with question terms matched",
    xaxis_title="Analyst query",
    yaxis_title="Retriever score, exp(-distance)",
    height=430,
    showlegend=False,
    margin=dict(t=80, b=90),
)
fig.update_yaxes(range=[0, 1])
show_plotly_with_alt(
    fig,
    "Five bars on a retriever-score axis running from zero to one. All five fall between "
    "roughly a third and a little over half the height of the axis, four of them below its "
    "midpoint and the tallest just above it. The answerable query is the tallest and its "
    "label reports the most matched terms; the three financial queries follow at similar "
    "heights with one or two matched terms each; the out-of-domain query is the shortest "
    "and matched none. The gap between the tallest and the shortest bar is smaller than "
    "the empty space above all of them.",
)

# %% [markdown]
# 柱高约处于坐标轴的三分之一至略高于一半之间，柱间差异小于它们与坐标轴两端的
# 差异。由于分数范围被压缩，原始分数无法充当护栏：排序虽然正确，但“语料能够回答
# 问题”与“语料完全无关”之间的差距只占报告尺度的一小部分。

# %% [markdown]
# <a id="7-numeric-workflow-retrieve--extract--compute--narrate"></a>
#
# ## 7. 数值工作流：检索 → 提取 → 计算 → 叙述
#
# 数值问题最容易让 RAG 静默出错：语言流畅的模型可能会*给出*一个它实际并未计算的
# 数值。保护措施是将算术运算完全移出语言模型：先检索证据，将报告数值**提取**到
# 类型化结构中，再用 Python **计算**，最后**叙述**结果并附上回溯至来源片段的引文。
# 下方代码以确定性方式运行（不使用 LLM），因此提取的数字和计算出的汇总值均可复现、
# 可审计。

# %% [markdown]
# <a id="typed-schema-and-figure-extractor"></a>
#
# ### 类型化结构和数值提取器
#
# `ExtractedFigure` 是每个检索到的美元金额所解析到的类型化结构；正则表达式将
# `$X billion/million/thousand` 统一转换为美元浮点数，使计算步骤无需再次解析自由文本。


# %%
@dataclass
class ExtractedFigure:
    raw: str
    value_usd: float
    source: str


_MONEY_RE = re.compile(r"\$\s?([\d,]+(?:\.\d+)?)\s?(billion|million|thousand)?", re.IGNORECASE)
_SCALE = {"billion": 1e9, "million": 1e6, "thousand": 1e3, "": 1.0}


# %% [markdown]
# <a id="extraction-step"></a>
#
# ### 提取步骤
#
# 遍历 `(text, source)` 对，无论是检索片段还是财务报表摘录；将每个以 `$` 表示的金额
# 提取到类型化结构中，并保留来源 ID，使每个数值均可引用。


# %%
def extract_dollar_figures(items) -> list[ExtractedFigure]:
    """从 (text, source) 对中提取美元金额，并存入类型化结构。"""
    figures: list[ExtractedFigure] = []
    for text, source in items:
        for match in _MONEY_RE.finditer(text):
            amount = float(match.group(1).replace(",", ""))
            scale = _SCALE[(match.group(2) or "").lower()]
            figures.append(
                ExtractedFigure(raw=match.group(0), value_usd=amount * scale, source=source)
            )
    return figures


# %% [markdown]
# <a id="what-the-narrative-corpus-contains"></a>
#
# ### 叙述性语料包含什么
#
# 上方加载的语料存储叙述性文本：包括围绕供应商讨论内容截取的业务描述和风险因素，
# 几乎不含美元金额。财务报表表格位于单独的附件中，生产系统会为数值类问题摄取这类
# 附件。
#
# 下方的检查范围比看起来更窄。针对金额问题查询该索引时，它仍会按常规返回 `top_k`
# 个片段；但统计这些片段中的 `$` 金额后，结果为零。
#
# 这只证明一件事：这些特定片段不含美元金额，因此提取与计算步骤无数据可用。它并
# 未证明语料无法回答前述问题：增长率或集中度占比可以用百分比表示，附近不一定有
# 美元金额；它也没有说明该查询未检索到的片段中包含什么内容。能否回答问题是另一个
# 需要独立证据的问题。
#
# 这一检查的价值在于它可以被证伪，而第 6 节中的命中计数却不能。

# %%
NUMERIC_QUESTION = (
    "What are the largest reported dollar figures in the filing's financial discussion?"
)

numeric_retriever = index.as_retriever(similarity_top_k=TOP_K) if index is not None else None
if numeric_retriever is not None:
    narrative_nodes = numeric_retriever.retrieve(NUMERIC_QUESTION)
    narrative_figures = extract_dollar_figures(
        (n.text, n.metadata.get("accession_no", n.metadata.get("symbol", "?")))
        for n in narrative_nodes
    )
    print(f"Question: {NUMERIC_QUESTION}")
    print(
        f"Retrieved {len(narrative_nodes)} narrative chunks; "
        f"extracted {len(narrative_figures)} dollar figures."
    )
    if not narrative_figures:
        print("These chunks carry no dollar amounts, so there is nothing to extract from")
        print("them. Numeric questions need the financial-statement exhibit, below.")
    else:
        print(
            f"Found {len(narrative_figures)} figure(s) in these chunks; the "
            "financial-statement exhibit (below) remains the authoritative source."
        )
else:
    print("No index available - cannot run numeric workflow.")

# %% [markdown]
# <a id="retrieve--extract--compute--narrate-on-financial-statement-evidence"></a>
#
# ### 基于财务报表证据执行“检索 → 提取 → 计算 → 叙述”
#
# 下方的受控摘录代表 10-K 的财务报表部分（叙述性语料未包含该部分），其中包含分析师
# 会查询的真实报告数值。示例重点在于工作机制：将每条检索摘录解析到类型化的
# `ExtractedFigure` 结构中，在 **Python 中**计算同比变化，并在叙述结果时引用来源
# 摘录。这些样例测试算术结果的来源可追溯性，而非检索准确度。

# %%
# 为算术验证设置的受控财务报表样例。
FINANCIAL_EXCERPTS = [
    {"id": "fs_total_2023", "text": "Total net sales were $383.3 billion in fiscal 2023."},
    {"id": "fs_total_2022", "text": "Total net sales were $394.3 billion in fiscal 2022."},
    {"id": "fs_products_2023", "text": "Products net sales were $298.1 billion in fiscal 2023."},
    {"id": "fs_services_2023", "text": "Services net sales were $85.2 billion in fiscal 2023."},
]


figures = {
    f.source: f for f in extract_dollar_figures((e["text"], e["id"]) for e in FINANCIAL_EXCERPTS)
}

# 在代码中计算净销售额同比增长。
total_2023 = figures["fs_total_2023"].value_usd
total_2022 = figures["fs_total_2022"].value_usd
yoy_growth = (total_2023 - total_2022) / total_2022

# 一致性检查：产品收入与服务收入之和应与净销售总额相符。
products_2023 = figures["fs_products_2023"].value_usd
services_2023 = figures["fs_services_2023"].value_usd
segment_sum = products_2023 + services_2023

print("Extract -> Compute trace (arithmetic done in Python, not by an LLM):")
for fid, fig in figures.items():
    print(f"  {fig.raw:>18}  = ${fig.value_usd:,.0f}   [source: {fid}]")
print(f"\n  YoY total net sales growth: {yoy_growth:.1%} (sources fs_total_2023, fs_total_2022)")
print(
    f"  Products + Services FY2023: ${segment_sum:,.0f} "
    f"vs reported total ${total_2023:,.0f} "
    f"(reconciles: {abs(segment_sum - total_2023) < 1e8})"
)
assert abs(segment_sum - total_2023) < 1e8
assert abs(yoy_growth - ((383.3 - 394.3) / 394.3)) < 1e-12

# %% [markdown]
# 语言模型只不参与一个步骤：算术计算。它可以检索、提取至类型化结构并叙述结果，但
# 减法和除法均在 Python 中对带有来源 ID 的数值执行。即使模型并未实际计算，仍可能
# 给出貌似合理的增长率；再多提示也无法核验其计算过程。将算术运算移出模型后，计算
# 结果便可由机制保证可核验：上方的对账断言要么成立，要么让 Notebook 停止运行。

# %% [markdown]
# <a id="8-summary"></a>
#
# ## 8. 小结
#
# | 组件 | 实现方式 |
# |-----------|---------------|
# | **文档加载** | 规范 Parquet 记录；平铺文件按序作为备用 |
# | **文档解析** | 使用 SentenceSplitter 切分句子窗口 |
# | **分块** | SentenceSplitter（512 个 token，重叠 50 个） |
# | **嵌入** | BGE-small-en（本地）；生产环境可用 voyage-finance-2 或 text-embedding-3 |
# | **向量存储** | ChromaDB（每次运行均隔离并重建） |
# | **检索** | Top-k 相似度搜索 |
# | **生成** | 默认仅检索；仅当 `RUN_LIVE_LLM=True` 时使用 GPT-4o-mini |
# | **评估** | 轻量级工具诊断 |
#
# 表中的评估一行最弱，下方总结会说明原因：覆盖率不会失败，而引文率和拒答率没有生成
# 答案可供评分。本次运行在检索方面确实验证了一点（见第 6 节）：分数按标签所暗示的
# 顺序排列了五个问题，且词项检查在超出领域的问题所返回的片段中未找到相关词语。

# %%
print("=== 10-K RAG Assistant Summary ===\n")

print(f"Documents processed: {len(documents) if documents else 0}")
print(f"Queries executed: {len(query_results)}")
print(f"Successful queries: {sum(1 for r in query_results if r['status'] == 'success')}")
print(f"Retrieval top_k: {TOP_K}")

if ragas_metrics:
    print("\nHarness Metrics:")
    for metric, value in ragas_metrics.items():
        if value is None:
            print(f"  {metric}: n/a (LLM disabled)")
        elif isinstance(value, float):
            print(f"  {metric}: {value:.2%}")
        else:
            print(f"  {metric}: {value}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **命中数不是检索指标。** `similarity_top_k` 没有相关性阈值，因此无论查询针对
#    什么内容，它都会为每个查询返回 k 个片段，包括语料未涵盖的公司和年份。因此，
#    本次运行的检索覆盖率始终为完整值，甚至对氦沸点问题也如此。若某项检查只有在
#    “索引未能构建”时才失败，那么它检查的是数据摄取，而非检索。
#
# 2. **相似度分数可以排序，不能单独作出决策。** 五个最高分的问题排序正确：可回答的
#    问题最高，超出领域的问题最低，说明嵌入发挥了作用。但这些分数集中在狭窄区间，
#    都没有接近零；氦问题的得分只是低于其他问题，并非没有分数。要将排序转化为接受
#    或拒答的决策，还需要一个阈值。阈值需针对语料和模型进行校准，使用答案已知的问题
#    来确定。校准本身才是工作内容；单独的相似度分数不是安全护栏。
#
# 3. **语料决定哪些问题可以回答，而确认这一点需要证据。** 本例使用的是围绕供应商
#    内容截取的叙述片段，因此预期三个金融问题无法回答；但预期不等于测量。本次运行
#    得出的结论更窄，却值得单独保留：针对金额问题检索到的片段中没有美元金额，因此
#    提取步骤无数据可用。至于语料其他未检索区域中是否含有以百分比表示的收入增长率，
#    则是另一个问题；要回答它，需要搜索证据，而不能仅根据五个片段中没有相关内容
#    来下结论。
#
# 4. **不要让模型执行算术。** 先检索，再提取到类型化结构，在 Python 中计算，最后
#    通过来源 ID 叙述结果。要求模型计算时，无论它是否真的算过，都可能给出貌似合理
#    的数值；仅看答案无法区分两者。
#
# 5. **本例声明了引文和拒答约定，但未实际执行。** `RUN_LIVE_LLM` 已关闭，因此
#    `CITATION_PROMPT` 从未发送，相关两项比率报告为不可用，而非通过。
#    [`04_ragas_evaluation`](04_ragas_evaluation.ipynb) 会在能触发相应行为的样例上
#    运行这些检查。
#
# **下一步**：[`06_esg_rag_vs_finetune`](06_esg_rag_vs_finetune.ipynb) 比较 RAG
# 检索与微调分类器在 ESG 分析中的表现。
