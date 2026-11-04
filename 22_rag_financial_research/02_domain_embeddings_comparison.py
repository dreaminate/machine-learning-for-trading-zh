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
# <a id="domain-specific-embeddings-for-financial-rag"></a>
#
# # 金融 RAG 的领域专用嵌入
#
# **Docker image**: `ml4t-gpu`
#
# **第 22 章：金融研究中的 RAG**（第 22.4 节）
#
# 两种开放权重嵌入模型对同一组 10-K 片段建立索引，并处理相同的 15 个查询；本
# Notebook 比较哪种检索效果更好。有意思的并非结论，而是无需人工标注的评估方法
# 太弱，无法支持明确结论。本 Notebook 会衡量这种局限，而非基于它给模型排名。
#
# 模型为 BGE-large 和 MiniLM，二者均锁定到特定修订版并在本地运行。OpenAI 和
# Voyage AI 候选模型已接入，但只有在关闭 `USE_LOCAL_MODELS_ONLY` 并设置相应密钥后
# 才会启用，因此随附运行无需费用，也不会联系外部服务。
#
# **学习目标**
#
# 完成本 Notebook 后，你将能够：
#
# - 基于未标注语料构建检索评估，并区分其中哪些是测量结果、哪些是人为假设。
# - 将 Precision@k 或 MRR 的差异还原为对应的文档数量，并判断该数量是否足以支持
#   模型排序。
# - 根据标签所取自的候选池规模，说明词汇重合相关性代理指标能够和不能检测什么。
# - 在 GPU 上运行两个固定版本的开放权重嵌入模型，处理相同语料和查询集，且不依赖
#   托管 API。
#
# **前置条件**
#
# - 通过 `data.load_sec_filings` 读取的 SP100 10-K 语料。注意
#   [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 对语料的说明：其中大部分
#   存储文本是围绕申报文件首次提及供应商的位置截取的窗口，而非完整年度报告。以下
#   片段都继承了这一特点，因此本 Notebook 中的所有分数也受其影响。
# - `sentence-transformers` 和 CUDA GPU。若无 GPU，`REQUIRE_GPU` 会拒绝运行，而非
#   等待一小时后产生无人可比较的数值。
# - 可选：`OPENAI_API_KEY`、`VOYAGE_API_KEY`。
#
# **书中对应内容**：第 22.4 节，讨论领域嵌入、FinMTEB 基准和 Matryoshka 嵌入压缩。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 此处固定查询数量和文档数量预算，使后续排名变化来自嵌入模型，而非工作负载改变。

# %%
"""领域专用嵌入：比较用于金融检索的嵌入模型。"""

import hashlib
import json
import os
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch

# 可视化
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# ML4T 配置
from data import load_sec_filings
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
MAX_QUERIES = 0  # 0 表示使用下方 FINANCIAL_QUERIES 中的所有查询
MAX_DOCUMENTS = 0  # 0 表示使用 DEFAULT_DOCUMENT_CAP
DEFAULT_DOCUMENT_CAP = 200  # 保留的片段数；语料规模较小，因此该上限不会生效
USE_LOCAL_MODELS_ONLY = True
REQUIRE_GPU = True
SEED = 42
MODEL_REVISIONS = {
    "BAAI/bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}
MODEL_QUERY_PREFIXES = {
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "sentence-transformers/all-MiniLM-L6-v2": "",
}
EXPECTED_INPUT_SHA256 = "d0d8021167f79c49e0a5a4420294c9ff2f3534e4c9eb10f580c3e3901fb4945b"

# %%
set_global_seeds(SEED)

if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This production benchmark requires a CUDA-capable GPU.")
EMBEDDING_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Embedding device: {EMBEDDING_DEVICE}")

# %% [markdown]
# `MAX_QUERIES` 和 `MAX_DOCUMENTS` 是上限，并非实际数量：设为零表示使用语料和查询
# 列表生成的全部内容，但仍受 `DEFAULT_DOCUMENT_CAP` 约束。实际数量会在各自构建时
# 打印，因为未起作用的上限无法说明实际运行了多少。

# %%
DOCUMENT_CAP = MAX_DOCUMENTS if MAX_DOCUMENTS > 0 else DEFAULT_DOCUMENT_CAP
print(f"Query cap:    {MAX_QUERIES if MAX_QUERIES > 0 else 'none'}")
print(f"Document cap: {DOCUMENT_CAP}")

# %% [markdown]
# <a id="1-the-passages-being-retrieved-over"></a>
#
# ## 1. 参与检索的文本片段
#
# 选择八个股票代码及各自最近的 10-K，并按每两句话切分为一个片段。这些文本来自真实
# 申报文件，而非合成片段，因此值得对其中的词汇进行嵌入。根据
# [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb)，其中大部分文本是各申报
# 文件中讨论供应商的部分。因此，关于供应链的查询比关于收入确认等主题的查询能在此
# 语料中找到更多匹配内容，以下分数也反映了这一点。
#
# 开始嵌入前，会使用固定哈希核对语料身份。若语料已重新生成，运行会停止，而不会
# 静默改变所有结果数值。


# %%
def sha256_file(path: Path) -> str:
    """返回本地文件的 SHA-256 摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# %%
input_path = (
    Path(os.getenv("ML4T_DATA_PATH", "data"))
    / "equities/fundamentals/10k/sp100/reference/all_10k_filings.parquet"
)
INPUT_SHA256 = sha256_file(input_path)
if INPUT_SHA256 != EXPECTED_INPUT_SHA256:
    raise RuntimeError(f"Unexpected 10-K corpus identity: {INPUT_SHA256}")
print(f"Input SHA-256: {INPUT_SHA256}")

# %%
SAMPLE_SYMBOLS = ["AAPL", "MSFT", "AMZN", "JPM", "JNJ", "XOM", "BA", "ADBE"]
filings_df = (
    load_sec_filings(form_type="10-K", universe="sp100", symbols=SAMPLE_SYMBOLS)
    .sort(["filing_date", "symbol"], descending=[True, False])
    .unique(subset=["symbol"], keep="first")
    .sort("symbol")
)

chunks = []
for row in filings_df.iter_rows(named=True):
    symbol = row["symbol"]
    text = row["text"]
    if not text or len(text) < 200:
        continue
    # 每段两句话，按 “*. *” 边界切分，并跳过不完整片段。
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if len(s.strip()) > 40]
    for j in range(0, len(sentences) - 1, 2):
        chunk = ". ".join(sentences[j : j + 2]) + "."
        if 80 < len(chunk) < 600:
            chunks.append(f"[{symbol}] {chunk}")

# 只有当分块数量超过上限时才进行抽样。若数量未超限仍然抽样，只会打乱语料顺序而
# 不产生其他变化；这一步看起来像是一个决策，实际却不是。
if len(chunks) > DOCUMENT_CAP:
    rng = np.random.default_rng(SEED)
    keep = sorted(rng.choice(len(chunks), size=DOCUMENT_CAP, replace=False))
    FINANCIAL_DOCUMENTS = [chunks[i] for i in keep]
else:
    FINANCIAL_DOCUMENTS = list(chunks)

FINANCIAL_DOCUMENT_IDS = [
    hashlib.sha256(document.encode()).hexdigest() for document in FINANCIAL_DOCUMENTS
]
CORPUS_SHA256 = hashlib.sha256("\n".join(FINANCIAL_DOCUMENT_IDS).encode()).hexdigest()

print(f"Chunked {len(chunks)} passages from {len(SAMPLE_SYMBOLS)} symbols")
print(f"Kept {len(FINANCIAL_DOCUMENTS)} against a cap of {DOCUMENT_CAP}")
print(f"Passages per symbol: {dict(sorted(Counter(d[1 : d.index(']')] for d in chunks).items()))}")
print(f"Selected corpus SHA-256: {CORPUS_SHA256}")
assert FINANCIAL_DOCUMENTS, "The filing slice did not produce any retrieval documents."
assert len(set(FINANCIAL_DOCUMENT_IDS)) == len(FINANCIAL_DOCUMENT_IDS)

# %% [markdown]
# 下方所有模型接收的都是完全相同且顺序一致的文本列表，因此分数差异来自嵌入模型。

# %%
FINANCIAL_QUERIES = [
    # 产品、知识产权和合规相关术语。
    ("What competitive threats does the company face from low-cost competitors?", "technical"),
    ("How does the company protect its intellectual property?", "technical"),
    ("What are the company's key product development strategies?", "technical"),
    ("Describe the company's approach to hardware and software integration", "technical"),
    ("What regulatory compliance requirements affect operations?", "technical"),
    # 风险因素相关文本。第一条查询涉及语料所依据的切分主题，解读风险类结果时应牢记这一点。
    ("What are the main risks to the company's supply chain?", "risk"),
    ("How does the company manage concentration risk in its customer base?", "risk"),
    ("What cybersecurity risks does the company disclose?", "risk"),
    ("How do currency fluctuations affect international operations?", "risk"),
    ("What legal proceedings or litigation risks exist?", "risk"),
    # 广泛的商业类文本，没有可用于关键词匹配的专业术语。
    ("How large is the company's workforce?", "general"),
    ("What markets does the company operate in?", "general"),
    ("How does the company distribute its products?", "general"),
    ("What is the company's competitive position?", "general"),
    ("What recent acquisitions or divestitures has the company made?", "general"),
]

if MAX_QUERIES > 0:
    FINANCIAL_QUERIES = FINANCIAL_QUERIES[:MAX_QUERIES]

N_QUERIES = len(FINANCIAL_QUERIES)

queries_df = pl.DataFrame(
    {"query": [q[0] for q in FINANCIAL_QUERIES], "query_type": [q[1] for q in FINANCIAL_QUERIES]}
)
QUERY_SHA256 = hashlib.sha256(json.dumps(FINANCIAL_QUERIES, sort_keys=True).encode()).hexdigest()

print(f"\nQuery set: {N_QUERIES} queries")
print(f"Query-set SHA-256: {QUERY_SHA256}")
queries_df.group_by("query_type").len()

# %% [markdown]
# 三种表达风格各包含五个查询。每组只有五个查询，因此稍后按类别列出的数值应被视作
# 五条查询的结果，而非该风格的固有属性；第 5 节会结合计数再次讨论这一点。

# %% [markdown]
# <a id="2-embedding-model-implementations"></a>
#
# ## 2. 嵌入模型实现
#
# 比较多种嵌入方法：
#
# | 模型类型 | 候选示例 | 说明 |
# |--------------|-------------------|-------|
# | 通用 API | text-embedding-* | 强基线，托管服务 |
# | 金融 API | 金融适配型 API 模型 | 领域专用，托管服务 |
# | 开放权重 | BGE / MiniLM / E5-style | 本地可控且成本灵活 |

# %% [markdown]
# <a id="openai-embeddings"></a>
#
# ### OpenAI 嵌入
#
# 托管 API 服务，提供高质量通用嵌入。需要设置 `OPENAI_API_KEY` 环境变量，可作为
# 通用基线，用于判断金融领域专门化是否带来价值。


# %%
def get_openai_embeddings(texts: list, model: str = "text-embedding-3-small") -> np.ndarray | None:
    """
    从 OpenAI API 获取嵌入。

    若 API 不可用，则返回 None。
    """
    import os

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print(f"  OpenAI API key not set - skipping {model}")
        return None

    try:
        from openai import OpenAI

        client = OpenAI()

        response = client.embeddings.create(input=texts, model=model)

        embeddings = np.array([item.embedding for item in response.data])
        print(f"  {model}: {embeddings.shape}")
        return embeddings

    except Exception as e:
        print(f"  {model} error: {e}")
        return None


# %% [markdown]
# <a id="voyage-finance-embeddings"></a>
#
# ### Voyage Finance 嵌入
#
# 面向包含 WACC、EBITDA、基点等金融术语的专业查询的领域专用嵌入候选模型。
#
# 随附运行中不启用该模型。若设置了密钥，它是此处唯一在金融文本上训练、而非仅
# 经过领域适配的候选模型。


# %%
def get_voyage_embeddings(texts: list, model: str = "voyage-finance-2") -> np.ndarray | None:
    """
    从 Voyage AI API 获取嵌入。

    voyage-finance-2 专门针对金融文本训练。
    """
    import os

    api_key = os.getenv("VOYAGE_API_KEY")
    if not api_key:
        print(f"  Voyage API key not set - skipping {model}")
        return None

    try:
        import voyageai

        client = voyageai.Client()
        result = client.embed(texts, model=model)

        embeddings = np.array(result.embeddings)
        print(f"  {model}: {embeddings.shape}")
        return embeddings

    except Exception as e:
        print(f"  {model} error: {e}")
        return None


# %% [markdown]
# <a id="local-open-weight-embeddings"></a>
#
# ### 本地开放权重嵌入
#
# BGE-large 和 MiniLM 是公开发布、并已固定版本的开放权重对照模型。FinE5 不属于
# 本地候选模型，因为其官方仓库只发布了模型卡，没有运行所需的文件。它通过单独的
# 托管服务提供，因此读者不应预期 `from_pretrained()` 会从 Hugging Face 下载该模型。


# %%
def get_sentence_transformer_embeddings(
    texts: list[str], model_name: str, input_type: str
) -> np.ndarray:
    """
    从 sentence-transformers 获取嵌入（本地运行，免费）。

    本地候选模型为必需项，因此模型加载或编码失败时会抛出错误。
    """
    warnings.filterwarnings(
        "ignore",
        message="'return' in a 'finally' block",
        category=SyntaxWarning,
    )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        model_name,
        revision=MODEL_REVISIONS[model_name],
        device=EMBEDDING_DEVICE,
        local_files_only=True,
    )
    model_device = next(model.parameters()).device
    if REQUIRE_GPU and model_device.type != "cuda":
        raise RuntimeError(f"{model_name} parameters are on {model_device}, not CUDA.")

    prefix = MODEL_QUERY_PREFIXES[model_name] if input_type == "query" else ""
    model_inputs = [f"{prefix}{text}" for text in texts]
    embeddings = model.encode(model_inputs, show_progress_bar=False, normalize_embeddings=True)

    print(f"  {model_name} ({input_type}): {embeddings.shape}; parameters={model_device}")
    return embeddings


# %% [markdown]
# <a id="3-generate-embeddings-for-comparison"></a>
#
# ## 3. 为比较生成嵌入
#
# 文档和查询依次输入各模型。BGE-large 使用查询前缀，而 MiniLM 不使用。这是各模型
# 训练方式的属性，本 Notebook 会按此应用，而非留给读者自行处理。

# %%
print("=== Generating Document Embeddings ===\n")

document_embeddings = {}
query_embeddings = {}

# 默认使用两种可在本地运行的开源模型，确保比较始终包含真实检索任务。只有设置相应
# API 密钥时才加入托管 API 候选模型。
MODELS: list = [
    (
        "bge-large",
        lambda texts, input_type: get_sentence_transformer_embeddings(
            texts, "BAAI/bge-large-en-v1.5", input_type
        ),
    ),
    (
        "minilm",
        lambda texts, input_type: get_sentence_transformer_embeddings(
            texts, "sentence-transformers/all-MiniLM-L6-v2", input_type
        ),
    ),
]

# %%
if not USE_LOCAL_MODELS_ONLY:
    if os.getenv("OPENAI_API_KEY"):
        MODELS.append(
            (
                "openai-small",
                lambda texts, _input_type: get_openai_embeddings(texts, "text-embedding-3-small"),
            )
        )
        MODELS.append(
            (
                "openai-large",
                lambda texts, _input_type: get_openai_embeddings(texts, "text-embedding-3-large"),
            )
        )
    if os.getenv("VOYAGE_API_KEY"):
        MODELS.append(
            (
                "voyage-finance",
                lambda texts, _input_type: get_voyage_embeddings(texts, "voyage-finance-2"),
            )
        )

# %%
print("Models in run:", [m[0] for m in MODELS])

# %% [markdown]
# <a id="embed-the-corpus-and-query-set"></a>
#
# ### 对语料和查询集生成嵌入
#
# 所有候选模型都接收相同的文档和查询，因此分数差异来自嵌入模型。上方打印出通过
# 环境检查的候选模型名称，下方分数即为这些模型的结果。

# %%
for model_name, embed_fn in MODELS:
    print(f"Embedding with {model_name}...")

    # 对文档生成嵌入
    doc_emb = embed_fn(FINANCIAL_DOCUMENTS, "document")
    if doc_emb is not None:
        document_embeddings[model_name] = doc_emb

    # 对查询生成嵌入
    query_texts = [q[0] for q in FINANCIAL_QUERIES]
    query_emb = embed_fn(query_texts, "query")
    if query_emb is not None:
        query_embeddings[model_name] = query_emb

print(f"\nModels with embeddings: {list(document_embeddings.keys())}")
required_local_models = {"bge-large", "minilm"}
missing_local_models = required_local_models - document_embeddings.keys()
if missing_local_models:
    raise RuntimeError(f"Missing required local embedding results: {missing_local_models}")

# %% [markdown]
# 缺少密钥只会缩小候选集，不会改变其他设置。两种本地模型为必需项；如果它们缺失，
# 程序会报错，而不会在不作说明的情况下把比较缩减为单个模型。

# %% [markdown]
# <a id="4-scoring-the-retrieval-and-what-the-score-is-against"></a>
#
# ## 4. 为检索评分，以及评分所依据的标准
#
# 检索质量的评估依赖于一组由人工判定为正确答案的文档。由于没有人为此语料添加标注，
# 本 Notebook 根据词汇重合构造该文档集，再衡量检索结果与其一致的程度：
#
# - **余弦相似度**：根据文档与查询的相似度排序。
# - **Precision@k**：统计排名前 k 的文档中有多少属于代理相关文档集。
# - **平均倒数排名**：记录第一个代理相关文档出现得有多靠前。
#
# 代理标注是薄弱环节；构造代理标注的小节会在对任何模型评分前先衡量其局限。此后
# 所有数值都应视为与词汇重合规则的一致程度，而非检索质量。

# %% [markdown]
# <a id="cosine-similarity"></a>
#
# ### 余弦相似度
#
# 每个模型对应一份查询—文档相似度矩阵。两种模型返回的向量已是单位向量，因此
# 下方的归一化是保护措施，而非数据变换。


# %%
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """计算查询嵌入与文档嵌入之间的余弦相似度矩阵。"""
    # 归一化
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)

    # 计算相似度
    return np.dot(a_norm, b_norm.T)


# %% [markdown]
# <a id="the-proxy-labels-and-the-pool-they-are-drawn-from"></a>
#
# ### 代理标签及其候选池
#
# 从查询中去除停用词，统计剩余词语在各文档中的出现数量，并将得分最高的三份文档
# 标记为相关。
#
# 该规则有两项特点决定了下方结果的解读方式。第一，它偏好字面词项覆盖，因此会奖励
# 词法匹配，却不能奖励对同义改写的理解，而这正是嵌入模型应当带来的能力。
#
# 第二，“得分最高的三份”只有在分数不同时才构成明确排名。词项重合数是较小的整数，
# 因而第三名文档通常与许多其他文档得分相同；此时根据文档文本哈希打破平局，决定
# 哪些文档被标记。下方单元会直接衡量这一现象：记录每个查询的第三个标签所对应的
# 重合分数，以及语料中有多少文档具有相同分数。


# %%
STOPWORDS = {
    "what",
    "is",
    "the",
    "how",
    "are",
    "does",
    "explain",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "for",
    "has",
    "have",
    "been",
}


def get_relevance_labels(query: str, documents: list[str], document_ids: list[str]) -> list[bool]:
    """将查询词项重合数最高的三份文档标记为相关。

    Ties break on the document id, so the label set does not depend on corpus
    order. Documents with no overlap are never labelled, so a query matching
    fewer than three documents gets fewer than three positives.
    """
    query_terms = [w.lower().strip("?.,") for w in query.split() if w.lower() not in STOPWORDS]

    if len(documents) != len(document_ids):
        raise ValueError("documents and document_ids must have the same length")
    overlap = [sum(1 for term in query_terms if term in doc.lower()) for doc in documents]
    positive = [index for index, score in enumerate(overlap) if score > 0]
    ranked = sorted(positive, key=lambda index: (-overlap[index], document_ids[index]))[:3]
    return [index in ranked for index in range(len(documents))]


# %%
for query, _query_type in FINANCIAL_QUERIES:
    if not any(get_relevance_labels(query, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)):
        raise ValueError(f"No lexical-proxy positive document for query: {query}")


# %%
def overlap_scores(query: str, documents: list[str]) -> list[int]:
    """返回每份文档与查询的词项重合数，即用于排序标签的数值。"""
    terms = [w.lower().strip("?.,") for w in query.split() if w.lower() not in STOPWORDS]
    return [sum(1 for term in terms if term in doc.lower()) for doc in documents]


def cutoff_and_ties(
    query: str, documents: list[str], document_ids: list[str]
) -> tuple[int, int, int]:
    """返回最后一个标签的重合分数、共享该分数的文档数及其中被标记的数量。"""
    scores = overlap_scores(query, documents)
    labelled = [
        i for i, keep in enumerate(get_relevance_labels(query, documents, document_ids)) if keep
    ]
    cutoff = min(scores[i] for i in labelled)
    tied = sum(1 for score in scores if score == cutoff)
    labelled_at_cutoff = sum(1 for i in labelled if scores[i] == cutoff)
    return cutoff, tied, labelled_at_cutoff


cutoffs = [
    cutoff_and_ties(q, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS) for q, _ in FINANCIAL_QUERIES
]
proxy_ties = (
    pl.DataFrame(
        {
            "query_type": [t for _, t in FINANCIAL_QUERIES],
            "query": [q for q, _ in FINANCIAL_QUERIES],
            "cutoff_overlap": [c for c, _, _ in cutoffs],
            "tied_at_cutoff": [t for _, t, _ in cutoffs],
            "labels_from_tie": [n for _, _, n in cutoffs],
        }
    )
    .with_columns(
        (pl.col("tied_at_cutoff") - pl.col("labels_from_tie")).alias("tied_but_unlabelled")
    )
    .sort("tied_but_unlabelled", descending=True)
)
proxy_ties.with_columns(pl.col("query").str.slice(0, 44))

# %% [markdown]
# `cutoff_overlap` 是得分最低的已标注文档所对应的词项重合数。`tied_at_cutoff` 统计
# 语料中所有具有该分数的文档；`labels_from_tie` 表示三个标签中有多少来自这些文档；
# `tied_but_unlabelled` 则是余下的文档：它们得分与已被标记的文档完全相同，却因按
# 文本哈希打破平局而未获标签。
#
# 检索器返回这些文档时不会获得任何评分。当最后一列达到数十份文档时，标签集对边界
# 文档就不再是真正的相关性判断，而变成检索器必须碰巧匹配的随机结果。
#
# 注意，此处并未跟踪查询词语的常见程度。在本语料中，与最多文档重合的查询反而是
# 最不随意的查询之一，因为其标签对应的重合分数只有少数文档能够达到。


# %% [markdown]
# ### Precision@k
#
# 排名前 k 的检索文档中带有代理标签的比例。其上限并非对所有 k 都等于 1：每个查询
# 最多只有三份已标注文档，因此即使检索完全正确，Precision@5 也不可能高于 3/5。
# 所以 P@3 与 P@5 的尺度不同，两者数值下降是计算方式所致，并不表示检索表现变差。


# %%
def stable_rank_indices(similarities: np.ndarray, document_ids: list[str]) -> list[int]:
    """按分数降序排序，并以不可变的文档标识打破平局。"""
    return sorted(
        range(len(similarities)),
        key=lambda index: (-float(similarities[index]), document_ids[index]),
    )


# %% [markdown]
# 对 Precision@k 应用稳定排序规则。


# %%
def compute_precision_at_k(
    similarities: np.ndarray, relevance: list, document_ids: list[str], k: int = 3
) -> float:
    """计算单个查询的 Precision@k。"""
    top_k_indices = stable_rank_indices(similarities, document_ids)[:k]
    top_k_relevant = sum(relevance[i] for i in top_k_indices)
    return top_k_relevant / k


# %% [markdown]
# <a id="mean-reciprocal-rank"></a>
#
# ### 平均倒数排名
#
# 对每个查询，取首个带标签文档排名的倒数，再对查询求平均。若每个查询都将带标签
# 文档排在首位，该值为 1；它不像 Precision@k 那样具有随 k 变化的上限。


# %%
def compute_mrr(similarities: np.ndarray, relevance: list, document_ids: list[str]) -> float:
    """计算单个查询的平均倒数排名。"""
    ranked_indices = stable_rank_indices(similarities, document_ids)
    for rank, idx in enumerate(ranked_indices, 1):
        if relevance[idx]:
            return 1.0 / rank
    return 0.0


# %%
print("=== Computing Retrieval Metrics ===\n")

results = []

for model_name in document_embeddings:
    if model_name not in query_embeddings:
        continue

    doc_emb = document_embeddings[model_name]
    q_emb = query_embeddings[model_name]

    # 计算相似度矩阵
    sim_matrix = cosine_similarity(q_emb, doc_emb)

    # 逐条评估查询
    for i, (query, query_type) in enumerate(FINANCIAL_QUERIES):
        relevance = get_relevance_labels(query, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)

        p_at_1 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=1)
        p_at_3 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=3)
        p_at_5 = compute_precision_at_k(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS, k=5)
        mrr = compute_mrr(sim_matrix[i], relevance, FINANCIAL_DOCUMENT_IDS)

        results.append(
            {
                "model": model_name,
                "query": query[:50] + "..." if len(query) > 50 else query,
                "query_type": query_type,
                "precision_at_1": p_at_1,
                "precision_at_3": p_at_3,
                "precision_at_5": p_at_5,
                "mrr": mrr,
                "n_relevant": sum(relevance),
            }
        )

results_df = pl.DataFrame(results)
print(f"Evaluated {len(results)} query-model combinations")

# %% [markdown]
# 共 30 行：两个模型分别评估 15 个查询，且都使用相同标签评分。

# %% [markdown]
# <a id="5-results"></a>
#
# ## 5. 结果
#
# 先展示两个汇总指标，再给出其背后的计数。正是这些计数决定汇总指标能否支持结论。

# %%
if len(results) == 0:
    raise RuntimeError(
        "No embedding model produced results. Install sentence-transformers "
        "or enable a configured managed embedding service and re-run."
    )

# %%
# 按模型汇总
model_summary = (
    results_df.group_by("model")
    .agg(
        pl.col("precision_at_1").mean().alias("avg_p@1"),
        pl.col("precision_at_3").mean().alias("avg_p@3"),
        pl.col("precision_at_5").mean().alias("avg_p@5"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["avg_mrr", "model"], descending=[True, False])
)

print("=== Model Comparison (Overall) ===\n")
model_summary

# %% [markdown]
# 解读 `avg_p@5` 时，上限应按 3/5 计算，而非 1。

# %%
# 按模型和查询类型汇总
type_summary = (
    results_df.group_by(["model", "query_type"])
    .agg(
        pl.col("precision_at_3").mean().alias("avg_p@3"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["query_type", "avg_mrr", "model"], descending=[False, True, False])
)

print("\n=== Model Comparison by Query Type ===\n")
type_summary

# %% [markdown]
# <a id="the-same-difference-counted-in-documents"></a>
#
# ### 将相同差异还原为文档数量
#
# 在 15 个查询上的模型百分比差异，可能只是少数几份文档造成的，却会呈现为很大的
# 数值。将其换算回文档数量后，再判断是否足以排序。

# %%
top3_hits = (
    results_df.with_columns((pl.col("precision_at_3") * 3).round().cast(pl.Int64).alias("hits"))
    .group_by("model")
    .agg(pl.col("hits").sum().alias("top3_hits"))
    .sort("top3_hits", descending=True)
)
available = int(
    sum(
        min(
            sum(get_relevance_labels(q, FINANCIAL_DOCUMENTS, FINANCIAL_DOCUMENT_IDS)),
            3,
        )
        for q, _ in FINANCIAL_QUERIES
    )
)
lead, trail = top3_hits.row(0, named=True), top3_hits.row(-1, named=True)
hit_gap = lead["top3_hits"] - trail["top3_hits"]
p3 = dict(zip(model_summary["model"], model_summary["avg_p@3"], strict=True))
relative_gap = (p3[lead["model"]] - p3[trail["model"]]) / max(p3[trail["model"]], 1e-9)

display(
    Markdown(f"""
Across all {N_QUERIES} queries there are **{available}** proxy-labelled documents that a
top-3 could contain. `{lead["model"]}` retrieves **{lead["top3_hits"]}** of them and
`{trail["model"]}` retrieves **{trail["top3_hits"]}**, a gap of
**{hit_gap}** document{"" if hit_gap == 1 else "s"}.

The same gap as a ratio of the two Precision@3 averages
({p3[lead["model"]]:.1%} against {p3[trail["model"]]:.1%}) is
**{relative_gap:+.1%}**, which is the form it takes in a benchmark table. Both numbers
describe {hit_gap} document{"" if hit_gap == 1 else "s"} out of {available}, over
{len(FINANCIAL_DOCUMENTS)} passages, and a run on a different set of symbols could order the
models the other way.
"""),
)

# %% [markdown]
# <a id="6-the-comparison-as-a-chart"></a>
#
# ## 6. 图表形式的比较
#
# 左侧为整体 Precision@3，右侧为按查询表达风格拆分的 MRR。两图的纵轴均延伸至 1，
# 因此应根据指标可能达到的尺度解读柱高，而非相互比较。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Precision@3, all queries", "MRR by query register"),
    horizontal_spacing=0.15,
)
fig.add_trace(
    go.Bar(
        x=model_summary["model"].to_list(),
        y=model_summary["avg_p@3"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"{v:.1%}" for v in model_summary["avg_p@3"].to_list()],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)

query_types = sorted(type_summary["query_type"].unique().to_list())
query_colors = dict(zip(query_types, ml4t_palette(len(query_types), categorical=True), strict=True))
for qtype in query_types:
    subset = type_summary.filter(pl.col("query_type") == qtype).sort("model")
    fig.add_trace(
        go.Bar(
            name=qtype,
            x=subset["model"].to_list(),
            y=subset["avg_mrr"].to_list(),
            text=[f"{v:.2f}" for v in subset["avg_mrr"].to_list()],
            textposition="outside",
            marker_color=query_colors[qtype],
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    title="Lexical-proxy agreement by model, overall and by query register",
    height=440,
    showlegend=True,
    legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
    margin=dict(t=110, b=85),
)
fig.update_yaxes(title_text="Precision@3", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="MRR", range=[0, 1], row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two bar panels, both on a scale running from zero to one. Left: Precision@3 for the two "
    "models, with bars around a fifth of the way up the axis and near enough the same height "
    "as each other. Right: mean reciprocal rank split into three query registers for each "
    "model. Within bge-large the risk register stands highest, technical next and general "
    "lowest by a wide margin; minilm repeats that order at lower values, except on the "
    "general register, where minilm stands slightly above bge-large.",
)

# %% [markdown]
# 右侧每根柱平均五个查询，因此每种表达风格内的排序仅基于少数文档。分组展示旨在
# 说明单一汇总指标可能掩盖排序反转，并非为了在每种风格内给模型排名。

# %% [markdown]
# <a id="7-what-this-evaluation-can-and-cannot-decide"></a>
#
# ## 7. 这项评估能够和不能确定什么
#
# <a id="what-it-decides"></a>
#
# ### 能确定的内容
#
# 它能够确认流程可运行：从已固定版本加载的两种不同维度模型，可以在同一设备上为
# 相同语料生成嵌入，并产生可供指标计算的排序。在选择模型前确认这一点很有价值，
# 因为读者需要为自己的语料重建这部分流程。
#
# <a id="what-it-does-not-decide"></a>
#
# ### 不能确定的内容
#
# 它无法确定应部署哪种模型。上方的文档计数和代理标签部分的并列计数已说明这一点：
# 两种模型只差一份文档；而对若干查询而言，用于评分的标签是通过打破平局决定的，
# 并非由查询词项所决定。
#
# <a id="what-would-decide-it"></a>
#
# ### 需要哪些证据才能判断
#
# 需要对来自分析师实际问题的查询集进行人工相关性标注，样本规模也应足以使两种模型
# 之间的差异不止一份文档。还需在相同工作负载上测量延迟和成本，因为检索效果略好、
# 但成本高十倍的嵌入模型并不更优。最后，还要使用与生产环境相同方式切分的语料：
# 本例采用的是供应商主题窗口，第 1 节已说明这为何重要。

# %%
best_model = model_summary.row(0, named=True)
baseline_model = model_summary.row(-1, named=True)

print("=== Lexical-proxy agreement, this run ===\n")
for row in model_summary.iter_rows(named=True):
    print(
        f"{row['model']:<12} P@1 {row['avg_p@1']:.3f}  P@3 {row['avg_p@3']:.3f}  "
        f"P@5 {row['avg_p@5']:.3f} (ceiling 0.600)  MRR {row['avg_mrr']:.3f}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 下方的所有数值均由本次运行直接生成，并非预先写入文本。

# %%
slice_leaders = (
    type_summary.sort(["query_type", "avg_mrr", "model"], descending=[False, True, False])
    .group_by("query_type", maintain_order=True)
    .first()
)
leader_text = ", ".join(
    f"{row['query_type']}: {row['model']} at {row['avg_mrr']:.2f}"
    for row in slice_leaders.iter_rows(named=True)
)
worst_tie = proxy_ties.row(0, named=True)
tie_threshold = 8
arbitrary = proxy_ties.filter(pl.col("tied_but_unlabelled") >= tie_threshold).height
per_register = queries_df.group_by("query_type").len().sort("len")["len"].unique().sort().to_list()
register_count = (
    f"{per_register[0]}" if len(per_register) == 1 else f"{per_register[0]} to {per_register[-1]}"
)

display(
    Markdown(
        f"""
1. **The two models are separated by {hit_gap} document{"" if hit_gap == 1 else "s"}.**
   `{lead["model"]}` puts {lead["top3_hits"]} proxy-labelled documents into a top-3 and
   `{trail["model"]}` puts {trail["top3_hits"]}, out of {available} available. The
   Precision@3 averages for the same two models, {p3[lead["model"]]:.1%} against
   {p3[trail["model"]]:.1%}, are that fact in a form that looks larger than it is.
2. **Some of the labels are decided by a hash, not by the query.** In {arbitrary} of the
   {N_QUERIES} queries there are {tie_threshold} or more documents that score exactly as
   well as a label the rule awarded and did not get one. The worst,
   "{worst_tie["query"]}", cuts off at an overlap of {worst_tie["cutoff_overlap"]}:
   {worst_tie["tied_at_cutoff"]} documents reach it, {worst_tie["labels_from_tie"]} of the
   three labels come out of that tie, and the other {worst_tie["tied_but_unlabelled"]} score
   nothing for a retriever that returns them.
3. **Precision@5 has a lower ceiling than Precision@3.** With three labels per query it
   cannot exceed three in five, so a P@5 below a P@3 is arithmetic rather than a decline in
   retrieval.
4. **The registers do not agree on an ordering.** Highest MRR by register:
   {leader_text}. Each of those averages {register_count} queries, which is enough to show
   that one aggregate can hide a reversal and not enough to say which model owns a
   register.
5. **The run is reproducible and costs nothing.** Pinned BGE-large and MiniLM revisions, a
   hashed corpus and query set, one GPU, no managed API. That is what makes it worth
   rebuilding against labels that mean something.
"""
    )
)

# %%
completion_record = {
    "input_sha256": INPUT_SHA256,
    "selected_corpus_sha256": CORPUS_SHA256,
    "query_sha256": QUERY_SHA256,
    "documents": len(FINANCIAL_DOCUMENTS),
    "queries": len(FINANCIAL_QUERIES),
    "models": sorted(document_embeddings),
    "model_revisions": MODEL_REVISIONS,
    "device": EMBEDDING_DEVICE,
    "results": model_summary.to_dicts(),
}
print(f"COMPLETION_RECORD={json.dumps(completion_record, sort_keys=True)}")

# %% [markdown]
# **下一步**：[`03_hybrid_retrieval`](03_hybrid_retrieval.ipynb) 将这些嵌入与 BM25
# 关键词搜索结合，并通过倒数排名融合得到综合排序，再使用同类代理标注评分。
