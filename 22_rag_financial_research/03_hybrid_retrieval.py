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
# <a id="hybrid-retrieval-with-reciprocal-rank-fusion"></a>
#
# # 使用倒数排名融合进行混合检索
#
# **Docker image**: `ml4t-gpu`
#
# **第 22 章：金融研究中的 RAG**（第 22.5 节）
#
# 在同一 10-K 片段语料上使用四种检索栈：BM25、稠密嵌入、通过倒数排名融合合并
# 二者的结果，以及再经交叉编码器重排序的融合结果。
#
# 由于语料无人标注，检索排序依据来自词项重合规则。该规则读取的信号与 BM25 相同；
# 本 Notebook 会在报告任何排序前先衡量这种重合的程度。结论不是某个检索器胜出，
# 而是词法标签规则无法用于比较词法检索器和语义检索器。本 Notebook 展示了这一
# 现象的具体表现。
#
# **学习目标**
#
# 完成本 Notebook 后，你将能够：
#
# - 不借助检索库，直接根据公式实现 BM25、基于固定编码器的稠密检索，以及二者之间的
#   倒数排名融合。
# - 说明倒数排名融合能做到加权分数混合无法做到的什么，以及当两个检索器的评分尺度
#   不同时，这一区别为何重要。
# - 衡量代理标签规则与接受该规则评分的检索器之间的依赖关系，并识别基准评估中的
#   循环性。
# - 根据 Precision@k 的上限而非 1 来解读其结果。
# - 说明交叉编码器重排序器为何可能降低基准分数，却改善排序。
#
# **前置条件**
#
# - 通过 `data.load_sec_filings` 读取的 SP100 10-K 语料。
#   [`01_sec_filing_pipeline`](01_sec_filing_pipeline.ipynb) 说明了语料中存储的文本；
#   此处片段沿用相同内容。
# - `sentence-transformers` 和 CUDA GPU。`REQUIRE_GPU` 会拒绝使用 CPU 运行。
# - [`02_domain_embeddings_comparison`](02_domain_embeddings_comparison.ipynb) 构造了
#   同类代理指标，并衡量其另一项局限。
#
# **书中对应内容**：第 22.5 节，讨论混合检索架构、RRF 推导和向量数据库选择标准。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 这些参数控制查询数量和检索深度，使词法、稠密、融合和重排序流程之间的比较可复现。

# %%
"""混合检索：使用倒数排名融合合并 BM25 和语义搜索结果。"""

import re
from collections import defaultdict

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
MAX_QUERIES = 0
MAX_DOCUMENTS = 0
TOP_K = 10
BM25_K1 = 1.5  # 决定重复词项何时不再继续增加分数
BM25_B = 0.75  # 决定对长文档篇幅的惩罚程度
RRF_K = 60  # 融合时的排名偏移量；数值越大，各列表顶部的影响越平缓
RERANK_CANDIDATES = 50
FINAL_TOP_K = 5
REQUIRE_GPU = True
SEED = 42
# 固定模型版本，避免重新运行时模型编码器在未告知的情况下改变评分。
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_REVISION = "c5ee24cb16019beea0893ab7796b1df96625c6b8"

# %% [markdown]
# 随机种子设置紧接参数单元：Papermill 对 `SEED` 的覆盖必须在任何代码消耗随机数前
# 生效。

# %%
set_global_seeds(SEED)

if REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("This production retrieval benchmark requires a CUDA-capable GPU.")
RETRIEVAL_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Dense retrieval device: {RETRIEVAL_DEVICE}")

# %%
print(f"Query cap: {MAX_QUERIES if MAX_QUERIES > 0 else 'all configured queries'}")
print(f"Top-K retrieval: {TOP_K}")

# %% [markdown]
# `RERANK_CANDIDATES` 是交叉编码器评分的候选池，`FINAL_TOP_K` 是生产流程按本章
# “检索—重排序—生成”模式交给生成模型的结果数量。单阶段检索器仍在 `TOP_K` 深度
# 进行评估，因此无论生产环境选择怎样的截断深度，四种方法都以相同深度评分。

# %% [markdown]
# <a id="1-the-corpus-and-the-labels"></a>
#
# ## 1. 语料和标签
#
# 从 SP100 语料加载真实 10-K 申报文本，并将其切分为可供检索的片段。片段自然包含
# 精确词项（股票代码、接收编号）、概念内容（风险因素、竞争）和混合表达，符合分析师
# 实际检索申报文件的方式。
#
# `TOP_K` 决定每种检索器可返回多少个带标签文档，也因此决定下方各项指标有多宽松。

# %%
# 通过规范加载器从 SP100 语料加载真实 10-K 申报文件片段
SAMPLE_SYMBOLS = ["AAPL", "MSFT", "AMZN", "JNJ", "BA", "ADBE", "ABT", "AMGN"]
filings_df = (
    load_sec_filings(form_type="10-K", universe="sp100", symbols=SAMPLE_SYMBOLS)
    .sort(["filing_date", "symbol"], descending=[True, False])
    .unique(subset=["symbol"], keep="first")
    .sort("symbol")
)

raw_chunks = []
for row in filings_df.iter_rows(named=True):
    symbol = row["symbol"]
    text = row["text"]
    if not text or len(text) < 200:
        continue
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if len(s.strip()) > 40]
    for j in range(0, len(sentences) - 1, 2):
        chunk = ". ".join(sentences[j : j + 2]) + "."
        if 80 < len(chunk) < 600:
            raw_chunks.append({"symbol": symbol, "text": f"[{symbol}] {chunk}"})

print(f"Chunked {len(raw_chunks)} passages from filing corpus")


# %% [markdown]
# <a id="select-a-reproducible-document-sample"></a>
#
# ### 选择可复现的文档样本
#
# 此辅助函数将带随机种子的抽样和稳定文档 ID 分配，与后续的语料构建步骤分开。


# %%
def sample_document_corpus(
    chunks: list[dict], max_documents: int, seed: int
) -> list[dict[str, str]]:
    """对语料进行带随机种子的抽样，并按源数据顺序分配稳定 ID。"""
    rng = np.random.default_rng(seed)
    n_docs = min(max_documents if max_documents > 0 else 200, len(chunks))
    sample_idx = rng.choice(len(chunks), size=n_docs, replace=False)
    return [
        {"id": f"doc_{i + 1:03d}", "text": chunks[idx]["text"], "source": "10k_filing"}
        for i, idx in enumerate(sorted(sample_idx))
    ]


# %% [markdown]
# <a id="materialize-the-retrieval-corpus"></a>
#
# ### 构建检索语料
#
# 使用带随机种子的选择器抽样一次，再向每种检索方法提供对齐的文本和文档 ID 数组。
# 200 个片段足以让两种检索器出现错误，同时又足够少，使交叉编码器的处理时间低于
# 一分钟。


# %%
DOCUMENT_CORPUS = sample_document_corpus(raw_chunks, MAX_DOCUMENTS, SEED)

documents = [d["text"] for d in DOCUMENT_CORPUS]
doc_ids = [d["id"] for d in DOCUMENT_CORPUS]

print(f"Document corpus: {len(documents)} documents")


# %% [markdown]
# <a id="the-labels-and-what-they-are-made-of"></a>
#
# ### 标签及其构成
#
# 该语料没有人工标注，因此相关性由规则决定：统计查询中长度超过三个字符且出现在
# 文档中的词项数量，并将得分最高的三份文档标记为相关；若得分相同，则按文档 ID
# 打破平局。
#
# 对照下方两节实现的 BM25 来看这条规则。BM25 同样统计查询词项在文档中的出现情况，
# 但会使用逆文档频率加权，并按文档长度归一化；二者仅有这些差别。标签规则相当于
# 未加权的 BM25。
#
# 因此，即将比较的四种检索器之一，是为它们评分的规则的简化版本。评估后的小节会
# 衡量这种设计的影响程度，结果表明其影响很大。


# %%
def lexical_token_set(text: str) -> set[str]:
    """返回代理标签规则使用的归一化词法词项。"""
    return {token for token in re.findall(r"\b\w+\b", text.lower()) if len(token) > 3}


# %% [markdown]
# <a id="rank-documents-by-exact-token-overlap"></a>
#
# ### 根据精确词项重合度排序文档
#
# 选择器采用共用词项约定，并以不可变的文档 ID 打破平局，为每个查询最多生成三份
# 代理相关文档。


# %%
def find_proxy_docs(query: str, corpus: list[dict]) -> list[str]:
    """返回词法重合度最高且为正的最多三份文档。"""
    query_terms = lexical_token_set(query)
    scored = []
    for doc in corpus:
        overlap = len(query_terms & lexical_token_set(doc["text"]))
        if overlap > 0:
            scored.append((overlap, doc["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _overlap, doc_id in scored[:3]]


# %% [markdown]
# <a id="build-the-labelled-query-set"></a>
#
# ### 构建带标签的查询集
#
# 将三类查询（精确、概念、混合）与各自的伪相关性标签配对，使每种检索器均可根据
# 同一代理基准答案评分。

# %%
# 基于真实 10-K 申报文件内容的测试查询
TEST_QUERIES = []
query_specs = [
    # 提及公司或具体文件的查询。
    ("How does Apple compete against low-cost competitors?", "exact"),
    ("What intellectual property protections does the company have?", "exact"),
    ("What are the company's product development capabilities?", "exact"),
    ("pharmaceutical products and regulatory requirements", "exact"),
    ("aircraft defense manufacturing operations", "exact"),
    # 关于相同主题但不含可用于关键词匹配名称的查询。
    ("What competitive threats does the company face?", "conceptual"),
    ("How does the company protect against imitation?", "conceptual"),
    ("What risks affect the company's technology strategy?", "conceptual"),
    ("How does the company develop innovative products?", "conceptual"),
    ("What operational challenges exist in manufacturing?", "conceptual"),
    # 关键词式短语，而非问句。
    ("company hardware software integration strategy", "mixed"),
    ("customer acquisition costs and retention", "mixed"),
    ("supply chain risk management approach", "mixed"),
    ("regulatory compliance investment requirements", "mixed"),
    ("market share competition pricing pressure", "mixed"),
]

for query, qtype in query_specs:
    relevant = find_proxy_docs(query, DOCUMENT_CORPUS)
    if not relevant:
        raise ValueError(f"No positive lexical overlap for query: {query}")
    TEST_QUERIES.append((query, qtype, relevant))

if MAX_QUERIES > 0:
    TEST_QUERIES = TEST_QUERIES[:MAX_QUERIES]

N_QUERIES = len(TEST_QUERIES)
print(f"Test queries: {N_QUERIES}")

# %% [markdown]
# 三种表达风格是基于措辞作出的设计选择，并非本 Notebook 验证的查询属性。之所以
# 如此分组，是因为通常认为字面表达适合 BM25，同义改写适合稠密编码器。第 7 节会
# 检验数值是否支持这一预期，结果并不支持。

# %% [markdown]
# <a id="2-bm25-implementation"></a>
#
# ## 2. BM25 实现
#
# BM25（最佳匹配 25）是一种词袋检索函数，根据词频和逆文档频率为文档排序。
#
# 它有两个常数，均在参数单元中定义：
#
# - `BM25_K1` 决定重复词项停止增加分数的速度。数值较低时，词项第二次出现带来的
#   增益远低于第一次。
# - `BM25_B` 决定长文档因篇幅而受到的惩罚程度：为零时不惩罚，为一时则完全按长度
#   成比例惩罚。


# %%
def bm25_tokenize(text: str) -> list[str]:
    """按词边界切分并转为小写，即 BM25 的计分词项约定。"""
    return re.findall(r"\b\w+\b", text.lower())


# %% [markdown]
# <a id="corpus-statistics-for-bm25"></a>
#
# ### BM25 的语料统计量
#
# 预先计算词项数量和文档频率，使评分过程保持简洁。
#


# %%
def build_bm25_index(
    documents: list[str],
) -> tuple[list[list[str]], set[str], dict[str, int], list[int], float]:
    """对语料分词并计算文档频率统计量。"""
    doc_tokens = [bm25_tokenize(doc) for doc in documents]
    vocab: set[str] = set()
    doc_freqs: dict[str, int] = defaultdict(int)
    doc_lens: list[int] = []

    for tokens in doc_tokens:
        doc_lens.append(len(tokens))
        unique_tokens = set(tokens)
        vocab.update(unique_tokens)
        for token in unique_tokens:
            doc_freqs[token] += 1

    avgdl = float(np.mean(doc_lens))
    return doc_tokens, vocab, doc_freqs, doc_lens, avgdl


# %% [markdown]
# <a id="bm25-scoring"></a>
#
# ### BM25 评分
#
# 使用标准 BM25 公式为单个查询匹配整个语料，并明确保留评分过程以供后续调试。
#


# %%
def compute_bm25_scores(
    query: str,
    doc_tokens: list[list[str]],
    doc_freqs: dict[str, int],
    doc_lens: list[int],
    avgdl: float,
    k1: float,
    b: float,
) -> np.ndarray:
    """使用 BM25 公式为单个查询匹配整个语料并评分。"""
    query_tokens = bm25_tokenize(query)
    n_docs = len(doc_tokens)
    scores = np.zeros(n_docs)

    for i, tokens in enumerate(doc_tokens):
        doc_len = doc_lens[i]
        term_freqs = defaultdict(int)
        for token in tokens:
            term_freqs[token] += 1

        for q_term in query_tokens:
            df = doc_freqs.get(q_term)
            if df is None:
                continue
            tf = term_freqs[q_term]
            idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avgdl)
            scores[i] += idf * numerator / denominator

    return scores


# %% [markdown]
# <a id="build-compact-display-previews"></a>
#
# ### 构建紧凑的显示预览
#
# 此辅助函数只截短面向读者的预览。完整片段仍保留，用于检索评估和后续的交叉编码器评分。
#


# %%
def passage_preview(text: str, limit: int = 100) -> str:
    """返回紧凑的显示预览，同时保留原始评分文本。"""
    suffix = "..." if len(text) > limit else ""
    return text[:limit] + suffix


# %% [markdown]
# <a id="preserve-full-retrieval-records"></a>
#
# ### 保留完整检索记录
#
# 检索结果保留完整评分文本，并单独提供紧凑预览，以防显示格式改变后续模型输入。


# %%
def make_retrieval_result(rank: int, doc_id: str, score: float, text: str) -> dict:
    """保留完整片段供下游评分，并添加显示预览。"""
    return {
        "rank": rank,
        "doc_id": doc_id,
        "score": score,
        "text": text,
        "preview": passage_preview(text),
    }


# %% [markdown]
# <a id="wrap-the-bm25-scoring-primitives"></a>
#
# ### 封装 BM25 评分基础函数
#
# 检索器存储语料统计量，使用确定性的文档 ID 打破平局，并输出共用的全文结果结构。


# %%
class BM25Retriever:
    """用于精确词法匹配的 BM25 检索实现。"""

    def __init__(self, documents: list, k1: float = BM25_K1, b: float = BM25_B):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_tokens, self.vocab, self.doc_freqs, self.doc_lens, self.avgdl = build_bm25_index(
            documents
        )

    def score(self, query: str) -> np.ndarray:
        return compute_bm25_scores(
            query, self.doc_tokens, self.doc_freqs, self.doc_lens, self.avgdl, self.k1, self.b
        )

    def retrieve(self, query: str, top_k: int = 5) -> list:
        scores = self.score(query)
        top_indices = sorted(
            range(len(scores)), key=lambda index: (-float(scores[index]), doc_ids[index])
        )[:top_k]
        return [
            make_retrieval_result(rank + 1, doc_ids[idx], scores[idx], self.documents[idx])
            for rank, idx in enumerate(top_indices)
        ]


# %%
# 初始化 BM25 检索器
bm25 = BM25Retriever(documents)
print(f"BM25 index built: {len(bm25.vocab)} unique terms")

# 测试查询
test_result = bm25.retrieve("AAPL revenue Q4 2023", top_k=3)
print("\nBM25 test query: 'AAPL revenue Q4 2023'")
for r in test_result:
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.3f})")

# %% [markdown]
# 若语料中某个词项较少出现，它就会获得较高的逆文档频率；包含该词项的查询会将
# 含有它的片段排到前面。这使得 BM25 在申报文件检索中难以取代，因为区分正确片段
# 的关键信息往往就是表格编号或股票代码。

# %% [markdown]
# <a id="3-semantic-retrieval-with-embeddings"></a>
#
# ## 3. 使用嵌入进行语义检索
#
# 语义搜索通过稠密嵌入捕捉精确关键词匹配之外的含义。适用于：
# - 同义改写查询
# - 概念相似性
# - 跨语言检索


# %%
def build_semantic_index(documents: list[str], model_name: str) -> tuple[object, np.ndarray]:
    """通过 sentence-transformers 生成稠密文档嵌入。"""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, revision=DENSE_REVISION, device=RETRIEVAL_DEVICE)
    parameter_device = next(model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Dense encoder parameters are on {parameter_device}, not CUDA.")
    embeddings = model.encode(documents, show_progress_bar=False)
    print(f"Semantic index built: {embeddings.shape}; parameters={parameter_device}")
    return model, embeddings


# %% [markdown]
# 设备信息行用于检查，而非装饰：模型若静默回退到 CPU，仍会生成数值；
# `REQUIRE_GPU` 会直接拒绝这种情况，以免运行耗费一小时却无人察觉。
# %% [markdown]
# <a id="semantic-similarity-scoring"></a>
#
# ### 语义相似度评分
#
# 将单个查询嵌入与预先计算的语料嵌入比较，明确展示稠密检索器如何计算相似度分数。
#


# %%
def semantic_similarity_scores(query: str, model, embeddings: np.ndarray) -> np.ndarray:
    """计算单个查询与嵌入语料之间的余弦相似度。"""
    query_embedding = model.encode([query], show_progress_bar=False)[0]
    doc_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_embedding)
    return np.dot(embeddings, query_embedding) / (doc_norms * query_norm + 1e-8)


# %% [markdown]
# <a id="semantic-retriever-wrapper"></a>
#
# ### 语义检索器封装
#
# 该封装使 Notebook 中的 API 与 BM25 保持一致，同时通过嵌入和评分辅助函数明确展示
# 稠密检索步骤。
#


# %%
class SemanticRetriever:
    """使用稠密嵌入和余弦相似度进行语义检索。"""

    def __init__(self, documents: list, model_name: str = DENSE_MODEL):
        self.documents = documents
        self.model_name = model_name
        self.model, self.embeddings = build_semantic_index(documents, model_name)

    def score(self, query: str) -> np.ndarray:
        return semantic_similarity_scores(query, self.model, self.embeddings)

    def retrieve(self, query: str, top_k: int = 5) -> list:
        scores = self.score(query)
        top_indices = sorted(
            range(len(scores)), key=lambda index: (-float(scores[index]), doc_ids[index])
        )[:top_k]
        return [
            make_retrieval_result(rank + 1, doc_ids[idx], scores[idx], self.documents[idx])
            for rank, idx in enumerate(top_indices)
        ]


# %%
# 初始化语义检索器
semantic = SemanticRetriever(documents)

# 测试查询
test_result = semantic.retrieve("What are the main risks facing the company?", top_k=3)
print("\nSemantic test query: 'What are the main risks facing the company?'")
for r in test_result:
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.3f})")

# %% [markdown]
# 稠密检索器返回了与查询没有任何显著词项重合的片段。评估要回答的正是这样是否更好；
# 可以确定的是，两种结果不同，只有当两个检索器存在分歧时，构建融合才有意义。

# %% [markdown]
# <a id="4-reciprocal-rank-fusion-rrf"></a>
#
# ## 4. 倒数排名融合（RRF）
#
# RRF 将多个检索器的排序列表合并为一个统一排名。核心公式如下：
#
# $$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$
#
# 其中：
# - $R$ 为检索方法集合
# - $k$ 为常数（通常取 60），用于减弱高排名结果的影响
# - $\text{rank}_r(d)$ 表示检索器 $r$ 中文档 $d$ 的排名
#
# **RRF 的优点：**
# - 不需要学习融合权重；本 Notebook 固定取 k=60
# - 不受评分尺度差异影响
# - 可妥善处理彼此不重叠的检索结果

# %% [markdown]
# <a id="rrf-scoring-function"></a>
#
# ### RRF 评分函数
#
# 核心融合算法：对每份文档，将其在所有检索列表中的排名倒数相加。常数 $k=60$ 用于
# 减弱高排名结果的影响，使融合结果更稳健。


# %%
def reciprocal_rank_fusion(ranked_lists: list[list], k: int = RRF_K) -> list:
    """
    使用倒数排名融合合并多个排序列表。

    参数：
        ranked_lists：由文档 ID 排序列表构成的列表 [[doc1, doc2, ...], ...]
        k：平滑常数（默认值为 60）

    返回值：
        融合后的排序，格式为 (doc_id, rrf_score) 元组列表。
    """
    rrf_scores = defaultdict(float)

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, 1):
            rrf_scores[doc_id] += 1.0 / (k + rank)

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: (-item[1], item[0]))
    return sorted_docs


# %% [markdown]
# <a id="hybrid-retriever"></a>
#
# ### 混合检索器
#
# 同时运行 BM25 和语义检索，再通过 RRF 融合各自的排名列表。每个检索器会获取
# `2 * top_k` 个候选结果，确保有足够的重叠项进行有效融合。


# %%
def format_fused_results(fused: list[tuple[str, float]], top_k: int) -> list:
    """为融合后的文档标识附上完整评分文本和独立的预览文本。"""
    results = []
    for doc_id, rrf_score in fused[:top_k]:
        doc_idx = doc_ids.index(doc_id)
        results.append(
            make_retrieval_result(
                len(results) + 1,
                doc_id,
                rrf_score,
                documents[doc_idx],
            )
        )
    return results


# %% [markdown]
# <a id="combine-lexical-and-semantic-rankings"></a>
#
# ### 合并词法和语义排名
#
# 混合检索器在同一语料上运行两种第一阶段检索方法，并对已排序的文档标识应用固定 k
# 值的倒数排名融合。


# %%
class HybridRetriever:
    """
    将 BM25 与语义搜索结合，并使用 RRF 进行融合的混合检索器。
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        semantic_retriever: SemanticRetriever,
        rrf_k: int = RRF_K,
    ):
        self.bm25 = bm25_retriever
        self.semantic = semantic_retriever
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> list:
        """
        使用 RRF 融合进行混合检索。
        """
        # 获取两个检索器的排名
        bm25_results = self.bm25.retrieve(query, top_k=top_k * 2)
        semantic_results = self.semantic.retrieve(query, top_k=top_k * 2)

        # 提取已排序的文档 ID
        bm25_ranking = [r["doc_id"] for r in bm25_results]
        semantic_ranking = [r["doc_id"] for r in semantic_results]

        # 应用 RRF
        fused = reciprocal_rank_fusion([bm25_ranking, semantic_ranking], k=self.rrf_k)
        return format_fused_results(fused, top_k)


# %%
# 初始化混合检索器
hybrid = HybridRetriever(bm25, semantic)

# 测试查询，预期能同时受益于两种方法
test_result = hybrid.retrieve("Apple supply chain concentration Asia", top_k=3)
print("\nHybrid test query: 'Apple supply chain concentration Asia'")
for r in test_result:
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.4f})")

# %% [markdown]
# 融合分数较小且彼此接近，这正是该方法的特点：RRF 不读取任一检索器的分数，只看
# 排名。因此，BM25 的个位数分数和小于 1 的余弦相似度在排名相同时贡献相同。无需
# 对分数进行校准，任何检索器也无法仅凭数值尺度较大而主导融合结果。

# %% [markdown]
# <a id="5-re-ranking-the-candidate-set"></a>
#
# ## 5. 对候选集重排序
#
# RRF 是效果较强的第一阶段融合方法，但 top-k 列表中仍可能混有相关和边缘相关片段。
# 第二阶段重排序器会同时接收查询和每个候选片段，并对其细粒度相关性评分。生产系统
# 通常会使用交叉编码器；本例在可用时使用交叉编码器，否则回退到确定性的词法—语义
# 代理评分。
#
# <a id="cross-encoder-style-re-ranker"></a>
#
# ### 交叉编码器式重排序器
#
# 重排序器接收混合检索的候选列表，并通过以下方法之一重新排序：
# - sentence-transformers 交叉编码器；
# - 或备用评分规则，奖励查询词项覆盖、精确数值匹配，以及第一阶段排名靠前的候选片段。


# %%
def reranker_tokenize(text: str) -> list[str]:
    """启发式备用分数所使用的词项约定。"""
    return re.findall(r"\b\w+\b", text.lower())


# %% [markdown]
# <a id="optional-cross-encoder-backend"></a>
#
# ### 可选的交叉编码器后端
#
# 若交叉编码器可用，则优先使用；否则回退到确定性启发式方法，以确保 Notebook 仍可运行。
#


# %%
def load_cross_encoder(model_name: str):
    """加载交叉编码器重排序器。仅当缺少 sentence-transformers 时才回退到确定性
    启发式方法；模型加载失败时会抛出错误，以便用户察觉，而非静默降级。"""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("Re-ranker backend: heuristic fallback (sentence-transformers missing)")
        return None, "heuristic"

    model = CrossEncoder(model_name, revision=CROSS_ENCODER_REVISION, device=RETRIEVAL_DEVICE)
    parameter_device = next(model.model.parameters()).device
    if REQUIRE_GPU and parameter_device.type != "cuda":
        raise RuntimeError(f"Cross-encoder parameters are on {parameter_device}, not CUDA.")
    print(f"Re-ranker backend: cross_encoder ({model_name}); parameters={parameter_device}")
    return model, "cross_encoder"


# 保留启发式路径，是为了在没有模型时仍可阅读 Notebook；但构建重排序器的单元会在
# 实际采用该路径时抛错，因此本 Notebook 中的数值不可能来自该路径。
# %% [markdown]
# <a id="heuristic-fallback-score"></a>
#
# ### 启发式备用分数
#
# 奖励查询词项重合、精确数值匹配和较好的第一阶段排名，使备用方法仍能近似重排序器
# 试图学习的内容。
#


# %%
def heuristic_rerank_score(query: str, candidate: dict) -> float:
    query_tokens = reranker_tokenize(query)
    doc_tokens = reranker_tokenize(candidate["text"])
    if not query_tokens:
        return 0.0

    overlap = len(set(query_tokens) & set(doc_tokens)) / len(set(query_tokens))
    numeric_bonus = sum(
        0.1 for token in query_tokens if any(ch.isdigit() for ch in token) and token in doc_tokens
    )
    rank_bonus = 1.0 / (candidate["rank"] + 1)
    return overlap + numeric_bonus + 0.15 * rank_bonus


# %% [markdown]
# <a id="re-ranking-wrapper"></a>
#
# ### 重排序封装
#
# 该类在真实交叉编码器和确定性启发式方法之间进行选择，然后将候选格式标准化，供
# 下游评估使用。
#


# %%
class CrossEncoderReranker:
    """若交叉编码器可用，则用其对检索候选重新排序。"""

    def __init__(self, model_name: str = CROSS_ENCODER_MODEL):
        self.model_name = model_name
        self.model, self.backend = load_cross_encoder(model_name)

    def rerank(self, query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
        if not candidates:
            return []

        if self.model is not None:
            pairs = [(query, c["text"]) for c in candidates]
            scores = self.model.predict(pairs)
        else:
            scores = [heuristic_rerank_score(query, c) for c in candidates]

        reranked = [
            {
                "doc_id": candidate["doc_id"],
                "score": float(score),
                "text": candidate["text"],
                "preview": candidate["preview"],
                "first_stage_rank": candidate["rank"],
            }
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        reranked.sort(key=lambda item: (-item["score"], item["doc_id"]))
        return [
            {
                "rank": idx + 1,
                "doc_id": candidate["doc_id"],
                "score": candidate["score"],
                "text": candidate["text"],
                "preview": candidate["preview"],
            }
            for idx, candidate in enumerate(reranked[:top_k])
        ]


# %% [markdown]
# <a id="two-stage-retriever"></a>
#
# ### 两阶段检索器
#
# 该封装遵循第 22.5 节的模式：混合检索先收集包含 `n_candidates` 个候选项的宽列表
# （默认 `RERANK_CANDIDATES=50`），重排序器对每个查询—候选项对评分，最后仅返回
# top-k。生产环境会向 LLM 提供 `FINAL_TOP_K=5` 个片段；下方比较评估则对相同的
# 50 个候选项重排序，并报告 top-`TOP_K` 结果，确保四种方法以相同深度评分。


# %%
class TwoStageRetriever:
    """先进行混合检索，再以交叉编码器式方法重排序。"""

    def __init__(
        self,
        base_retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        n_candidates: int = 50,
    ):
        self.base_retriever = base_retriever
        self.reranker = reranker
        self.n_candidates = n_candidates

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        candidates = self.base_retriever.retrieve(query, top_k=self.n_candidates)
        return self.reranker.rerank(query, candidates, top_k=top_k)


# %%
reranker = CrossEncoderReranker()
if reranker.backend != "cross_encoder":
    raise RuntimeError("Production completeness requires the cross-encoder reranker.")
two_stage = TwoStageRetriever(hybrid, reranker, n_candidates=RERANK_CANDIDATES)

# 生产环境的截断：对 50 个候选项重排序，再保留 FINAL_TOP_K 个片段。
test_result = two_stage.retrieve("Apple supply chain concentration Asia", top_k=FINAL_TOP_K)
print("\nTwo-stage test query: 'Apple supply chain concentration Asia'")
print(f"(rerank pool={RERANK_CANDIDATES}, final cut={FINAL_TOP_K})")
for r in test_result:
    print(f"  {r['rank']}. {r['doc_id']} (score: {r['score']:.4f})")

# %% [markdown]
# 交叉编码器会同时读取查询和片段，而双编码器无法做到这一点：双编码器在看不到查询
# 的情况下为每份文档计算一次嵌入。其代价是无法预计算，因此只对 50 个候选项运行，
# 而非遍历整个语料。

# %% [markdown]
# <a id="6-comparative-evaluation"></a>
#
# ## 6. 比较评估
#
# 使用上方定义的词法代理标签，评估三种第一阶段检索方法和一种加入重排序的两阶段
# 检索器。由于标签由词项重合规则选出，而非人工判断，这项比较只是机制诊断，不是
# 生产证据。部署前，应使用人工标注重新评估所有候选方案。

# %% [markdown]
# <a id="the-three-metrics-and-the-ceiling-on-one-of-them"></a>
#
# ### 三项指标及其中一项指标的上限
#
# Precision@k 表示检索结果前 k 个文档中带有标签的比例。每个查询最多三个标签，而
# `TOP_K` 为 10，因此即使检索表现完美，精确率也不可能超过 3/10。召回率和 MRR
# 均可达到 1。解读精确率时应对照结果部分打印出的上限，并优先参考另两项指标。


# %%
def evaluate_retriever(retriever, queries: list, top_k: int = 5) -> pl.DataFrame:
    """根据代理标签为检索器评分，逐查询计算 Precision@k、召回率和 MRR。"""
    results = []

    for query, query_type, relevant_docs in queries:
        retrieved = retriever.retrieve(query, top_k=top_k)
        retrieved_ids = [r["doc_id"] for r in retrieved]

        # 计算指标
        hits_at_k = len(set(retrieved_ids) & set(relevant_docs))
        precision = hits_at_k / top_k
        recall = hits_at_k / len(relevant_docs) if relevant_docs else 0

        # MRR——首个相关结果排名的倒数
        mrr = 0.0
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_docs:
                mrr = 1.0 / rank
                break

        results.append(
            {
                "query": query[:40] + "..." if len(query) > 40 else query,
                "query_type": query_type,
                "precision": precision,
                "recall": recall,
                "mrr": mrr,
                "hits": hits_at_k,
            }
        )

    return pl.DataFrame(results)


# %%
print("=== Evaluating Retrieval Methods ===\n")

# 评估每种方法
bm25_results = evaluate_retriever(bm25, TEST_QUERIES, top_k=TOP_K)
bm25_results = bm25_results.with_columns(pl.lit("BM25").alias("method"))

semantic_results = evaluate_retriever(semantic, TEST_QUERIES, top_k=TOP_K)
semantic_results = semantic_results.with_columns(pl.lit("Semantic").alias("method"))

hybrid_results = evaluate_retriever(hybrid, TEST_QUERIES, top_k=TOP_K)
hybrid_results = hybrid_results.with_columns(pl.lit("Hybrid (RRF)").alias("method"))

two_stage_results = evaluate_retriever(two_stage, TEST_QUERIES, top_k=TOP_K)
two_stage_results = two_stage_results.with_columns(pl.lit("Hybrid + Rerank").alias("method"))

# 合并结果
all_results = pl.concat([bm25_results, semantic_results, hybrid_results, two_stage_results])

# %% [markdown]
# <a id="7-results-and-what-the-label-rule-did-to-them"></a>
#
# ## 7. 结果，以及标签规则对结果的影响

# %%
# 整体比较
overall = (
    all_results.group_by("method")
    .agg(
        pl.col("precision").mean().alias("avg_precision"),
        pl.col("recall").mean().alias("avg_recall"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["avg_mrr", "method"], descending=[True, False])
)

print("=== Overall Performance ===\n")
overall

# %%
best_proxy_row = overall.row(0, named=True)
proxy_mrr = dict(zip(overall["method"], overall["avg_mrr"], strict=True))
proxy_precision = dict(zip(overall["method"], overall["avg_precision"], strict=True))
# 标签数量少于 TOP_K 的查询无法填满截断结果；标签数量多于 TOP_K 的查询则无法超过
# 1。应对各查询的实际上限求平均，而非假设每个查询都有三个标签、截断值为十。
precision_ceiling = float(
    np.mean([min(len(relevant), TOP_K) / TOP_K for _, _, relevant in TEST_QUERIES])
)
display(
    Markdown(f"""
The highest agreement with the label rule is **{best_proxy_row["method"]}** at an MRR of
{best_proxy_row["avg_mrr"]:.3f}. Adding the cross-encoder to that pipeline takes it to
{proxy_mrr["Hybrid + Rerank"]:.3f}, a fall of
{(proxy_mrr["Hybrid (RRF)"] - proxy_mrr["Hybrid + Rerank"]) / proxy_mrr["Hybrid (RRF)"]:.0%}.
The dense retriever on its own reaches {proxy_mrr["Semantic"]:.3f}.

Every precision figure in the table above is against a ceiling of
{precision_ceiling:.2f} rather than 1, because a query carries at most
{max(len(relevant) for _, _, relevant in TEST_QUERIES)} labels against a cut of {TOP_K}:
{best_proxy_row["method"]} at {proxy_precision[best_proxy_row["method"]]:.2f} is
{proxy_precision[best_proxy_row["method"]] / precision_ceiling:.0%} of what is reachable.
The next section is about why the ordering here should not be read as a ranking of
retrievers.
""")
)

# %%
# 按查询类型细分
by_type = (
    all_results.group_by(["method", "query_type"])
    .agg(
        pl.col("precision").mean().alias("avg_precision"),
        pl.col("mrr").mean().alias("avg_mrr"),
    )
    .sort(["query_type", "avg_mrr", "method"], descending=[False, True, False])
)

print("\n=== Performance by Query Type ===\n")
by_type

# %% [markdown]
# <a id="the-label-rule-reads-bm25s-signal"></a>
#
# ### 标签规则读取了 BM25 的信号
#
# 本评估对四种检索器排序。其中 BM25 按查询词项重合数加权为文档评分，而标签规则
# 则根据相同词项的未加权计数评分。如果两者高度一致，那么表中 BM25 的位置反映的是
# 它与标签规则有多相似，而非检索质量。
#
# 下方单元会直接衡量一致性：对每个查询，分别按标签规则的重合数和 BM25 分数对整个
# 语料排序，再计算两种排序间的 Spearman 相关系数。稠密检索器与标签规则的同类相关
# 系数则作为对照。


# %%
def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """计算排序相关性，并对并列排名取平均——两组分数都大量集中于零。"""
    ranked = [pl.Series(values).rank(method="average").to_numpy() for values in (a, b)]
    centred = [values - values.mean() for values in ranked]
    denominator = np.sqrt((centred[0] ** 2).sum() * (centred[1] ** 2).sum())
    return float((centred[0] * centred[1]).sum() / denominator) if denominator else 0.0


label_overlap = {
    query: np.array(
        [len(lexical_token_set(query) & lexical_token_set(doc["text"])) for doc in DOCUMENT_CORPUS]
    )
    for query, _, _ in TEST_QUERIES
}
agreement = pl.DataFrame(
    {
        "query_type": [t for _, t, _ in TEST_QUERIES],
        "bm25_vs_labels": [spearman(label_overlap[q], bm25.score(q)) for q, _, _ in TEST_QUERIES],
        "dense_vs_labels": [
            spearman(label_overlap[q], semantic.score(q)) for q, _, _ in TEST_QUERIES
        ],
    }
)
agreement_summary = agreement.group_by("query_type").agg(
    pl.col("bm25_vs_labels").mean().round(3),
    pl.col("dense_vs_labels").mean().round(3),
)
agreement_summary

# %%
bm25_agreement = float(agreement["bm25_vs_labels"].mean())
dense_agreement = float(agreement["dense_vs_labels"].mean())
total_labels = int(sum(len(relevant) for _, _, relevant in TEST_QUERIES))
hits_by_method = dict(
    all_results.group_by("method").agg(pl.col("hits").sum()).iter_rows()  # noqa: B905
)
rerank_hits = hits_by_method["Hybrid + Rerank"]
fusion_hits = hits_by_method["Hybrid (RRF)"]
if rerank_hits > fusion_hits:
    rerank_vs_fusion = "it finds more of them, and the MRR above says it ranks them lower"
elif rerank_hits < fusion_hits:
    rerank_vs_fusion = "it finds fewer of them, and ranks those it finds lower"
else:
    rerank_vs_fusion = (
        "it finds the same number, and the MRR above differs anyway - which can come from "
        "the ordering, from a different spread of hits across the queries, or from both"
    )
conceptual_bm25 = float(
    by_type.filter((pl.col("method") == "BM25") & (pl.col("query_type") == "conceptual"))[
        "avg_mrr"
    ][0]
)
exact_bm25 = float(
    by_type.filter((pl.col("method") == "BM25") & (pl.col("query_type") == "exact"))["avg_mrr"][0]
)

display(
    Markdown(f"""
Averaged over the {N_QUERIES} queries, BM25's document ordering correlates with the label
rule's at **{bm25_agreement:.2f}**. The dense retriever's correlates at
**{dense_agreement:.2f}**.

That is the benchmark, not a property of the retrievers. BM25 is being scored against a
coarser version of itself, and the dense encoder is being scored against a rule that ignores
everything it was trained to represent.

Two consequences are visible in the table above, and both run against what the query
registers were set up to show. BM25 reaches an MRR of **{conceptual_bm25:.2f}** on the
register named for paraphrase and **{exact_bm25:.2f}** on the one named for literal
matching - the opposite ordering to the one the names imply. And the cross-encoder, the only
component here trained on human relevance judgments, is the component the benchmark
penalises most heavily. Neither is a finding about retrieval. Both are the label rule
showing through.

What the reranker does is visible in the recall column rather than in MRR. It retrieves
**{rerank_hits}** of the {total_labels} labelled documents inside the top {TOP_K} against the
fusion's **{fusion_hits}**: {rerank_vs_fusion}. Reordering by one notion of relevance and
scoring by another separates the two columns like this whenever the two notions differ.
""")
)

# %% [markdown]
# <a id="8-the-four-methods-as-a-chart"></a>
#
# ## 8. 用图表比较四种方法
#
# 展示整体 MRR，以及按查询表达风格细分的 MRR。两个面板的上限都设为 1，因为这是
# MRR 的取值范围；两图使用相同的方法配色，以便追踪同一种方法。

# %%
method_order = ["BM25", "Semantic", "Hybrid (RRF)", "Hybrid + Rerank"]
colors = dict(zip(method_order, ml4t_palette(len(method_order), categorical=True), strict=True))

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("All queries", "By query register"),
    horizontal_spacing=0.12,
)
fig.add_trace(
    go.Bar(
        x=overall["method"].to_list(),
        y=overall["avg_mrr"].to_list(),
        marker_color=[colors[m] for m in overall["method"]],
        text=[f"{v:.2f}" for v in overall["avg_mrr"]],
        textposition="outside",
        showlegend=False,
    ),
    row=1,
    col=1,
)
for method in method_order:
    subset = by_type.filter(pl.col("method") == method).sort("query_type")
    fig.add_trace(
        go.Bar(
            name=method,
            x=subset["query_type"].to_list(),
            y=subset["avg_mrr"].to_list(),
            marker_color=colors[method],
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    title="Mean reciprocal rank against the lexical proxy, by method and register",
    height=500,
    showlegend=True,
    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    barmode="group",
    margin=dict(t=90, b=100),
)
fig.update_yaxes(title_text="MRR against the proxy labels", range=[0, 1], row=1, col=1)
fig.update_yaxes(title_text="MRR against the proxy labels", range=[0, 1], row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two bar panels on a mean-reciprocal-rank scale running from zero to one. Left, over all "
    "queries: the RRF fusion stands highest, BM25 just below it, the reranked pipeline well "
    "below that, and the dense retriever lowest. Right, the same four methods grouped by "
    "register: on the conceptual register BM25 and the fusion both reach the top of the axis; "
    "on the exact register every method falls, BM25 furthest, leaving the fusion highest; on "
    "the mixed register BM25 and the fusion stand close together above the other two. The "
    "dense retriever is the lowest bar in all three groups.",
)

# %% [markdown]
# 左侧面板呈现的正是上一节所解释的排序：最接近标签规则的两种检索器排在最高位，
# 交叉编码器流程则低于它所重排的融合结果。右侧面板按查询表达风格分别呈现同样的
# 排序；这正是各风格名称不再能预测表现的地方。

# %% [markdown]
# <a id="9-query-enhancement-hyde"></a>
#
# ## 9. 查询增强：HyDE
#
# **假设文档嵌入（HyDE）** 使用 LLM 为查询生成一个假设答案，并嵌入该答案而非原始
# 查询。这种做法试图弥合分析师提问方式与文档表达同一信息方式之间的词汇差异。
#
# **HyDE 流程**：
# 1. **查询**：“供应链有哪些风险？”
# 2. **LLM 生成假设答案**：“公司面临重大的供应链风险，包括对亚洲地区的地理集中……”
# 3. **嵌入假设答案**（而非原始查询）
# 4. **检索**与假设答案相似的文档
#
# **预期收益**：通过嵌入答案形式的查询表示弥合词汇差异。**本 Notebook 没有实现或
# 衡量 HyDE**，因此以上内容不能说明它是否有效。
#
# **权衡**：它在检索流程中加入生成调用，因此延迟会上升；假设答案若有幻觉，也会
# 误导搜索。搭配词法回退可限制这种风险。

# %% [markdown]
# <a id="10-key-insights"></a>
#
# ## 10. 主要认识
#
# <a id="what-each-method-is-for"></a>
#
# ### 各方法的适用情形
#
# 此表说明各方法的机制，并非根据上方运行结果得出的排名；第 7 节已测量出这些结果
# 无法支持排名。
#
# | 查询模式 | 适用机制 | 示例 |
# |---|---|---|
# | 股票代码、表格编号、接收编号 | BM25：稀有词项具有较高逆文档频率 | "AAPL 10-K", "Form 8-K" |
# | 精确数值和日期 | BM25：数字本身是词项 | "Q4 2023 revenue" |
# | 不含显著词项的问题 | 稠密检索：嵌入无需共享词项 | "What are the risks?" |
# | 同义改写 | 稠密检索：不同说法可映射到相近位置 | "profit margins" 与 "gross margin" |
# | 同时包含上述两类要素 | 融合：不必让一种检索器完全胜出 | "Apple supply chain Asia risk" |
#
# <a id="what-to-do-with-this-in-production"></a>
#
# ### 在生产环境中的做法
#
# 1. **先取得相关性标注，再作选择。** 第 7 节展示了标签来自某个候选方法时，基准
#    评估会是什么样子。由领域专家判断的一百对查询—文档，胜过大量基于代理标签的
#    比较。
#
# 2. **先融合，再调参。** RRF 只有一个参数且无需校准，因此它是两个检索器意见不一
#    时，成本最低的组合方法。应根据人工判断的标签调整 k 值，而非使用代理标签。
#
# 3. **重排序器会增加延迟，也需要单独的效果证据。** 它需要为每个查询—候选项配对
#    评分，因而无法预计算；本例中，它反而降低了代理评分。只有人工判断的相关性标签，
#    才能说明重排序是否改善了结果。

# %%
print("=== The run, in one place ===\n")
for method in method_order:
    row = overall.filter(pl.col("method") == method).row(0, named=True)
    hits = int(all_results.filter(pl.col("method") == method)["hits"].sum())
    print(
        f"{method:<16} MRR {row['avg_mrr']:.3f}  recall {row['avg_recall']:.3f}  "
        f"P@{TOP_K} {row['avg_precision']:.3f} (ceiling {precision_ceiling:.2f})  "
        f"{hits} of {total_labels} labelled documents retrieved"
    )
print(
    f"\nRRF constant k={hybrid.rrf_k}; rerank pool {RERANK_CANDIDATES}; "
    f"reranker backend {reranker.backend}"
)
print(f"{len(documents)} documents, {len(TEST_QUERIES)} queries, {total_labels} labels")
print(
    f"Label rule vs BM25 ordering: {bm25_agreement:.2f}; vs dense ordering: {dense_agreement:.2f}"
)

# %% [markdown]
# <a id="production-vector-database-support"></a>
#
# ### 生产级向量数据库的混合检索支持
#
# | 数据库 | 混合检索支持 | 说明 |
# |----------|----------------|-------|
# | Pinecone | Native | sparse_values + dense vectors |
# | Weaviate | Native | BM25F + vector with alpha blend |
# | Qdrant | Native | Sparse + dense with RRF fusion |
# | Milvus | Native | Sparse-dense hybrid index |
# | ChromaDB | Manual | Requires external BM25 + fusion |
# | pgvector | Manual | Combine with pg_trgm for keywords |
#
# LlamaIndex 和 LangChain 提供可用于多个后端的混合搜索抽象。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **与检索器机制相同的代理标签规则，不能用于给该检索器排名。** 第 7 节衡量了
#    标签规则生成的文档排序与各检索器排序之间的相关性。词法规则与 BM25 的一致程度
#    远高于其与稠密编码器的一致程度，因此表格中的排序部分反映的是与基准规则的
#    相似性，而非真正的检索能力。这是本 Notebook 最具普遍意义的结论：任何评估若由
#    参与比较的方法之一生成标签，都可能出现这一问题。
#
# 2. **表达风格的名称描述措辞，而非实际表现。** BM25 在标注为同义改写的类别中，
#    分数高于标注为字面匹配的类别。根据预期胜出的检索器为类别命名，是一个假设，
#    本次运行并未支持该假设。
#
# 3. **倒数排名融合无需校准。** 它只读取排名，不读取分数。因此，一个检索器输出个位数
#    分数，另一个输出余弦相似度时，只要排名相同，二者的贡献就相同。常数 $k=60$ 会
#    降低各列表中高排名的影响；它是唯一需要调节的参数，且应根据人工判断的标签调节。
#
# 4. **Precision@k 受标签数量限制。** 每个查询只有三个标签且截断为前十个结果时，
#    精确率上限为 3/10。若将精确率与 1 比较，本例中的所有方法看起来都会失败。
#
# 5. **HyDE 仅作介绍，未进行测量。** 第 9 节说明了它的工作方式，但本 Notebook 没有
#    实现它，因此本例的结果既不能支持也不能反驳 HyDE。
#
# **下一步**：[`04_ragas_evaluation`](04_ragas_evaluation.ipynb) 从检索、证据落地和
# 拒答三个方面评估完整 RAG 流程。
