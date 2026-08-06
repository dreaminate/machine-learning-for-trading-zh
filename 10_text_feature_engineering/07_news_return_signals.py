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
# # 新闻 Alpha 信号：从文本到因子
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应小节**：实务流程与 Alpha 因子设计见第 10.5 节
#
# ## 目的
# 本 notebook 演示如何根据金融新闻文本构造 Alpha 因子。任务不止于情绪分类，而是
# 构建能够使用标准因子分析方法评估的系统化信号。
#
# “新闻意外”概念参考 Bhargava、Lou、Ozik、Sadka 与 Whitmore（2023）的
# “Quantifying Narratives and their impact on Financial Markets”。该研究表明，相对于
# 近期叙事模式的语义偏离对异常收益具有预测力。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 处理 FNSPID 大规模金融新闻数据
# - 使用 sentence transformer 计算新闻嵌入
# - 构造衡量语义偏离的“新闻意外”因子
# - 按股票与日期聚合信号，供因子评估使用
# - 处理文本因子构造中的前视偏差
# - 根据实际收益率评估因子信息系数（IC）
# - 分析五分位组合价差，判断信号的实际价值
#
# ## 交叉引用
# - **基础**：第 10.4 节介绍 Transformer 嵌入
# - **因子评估**：第 9 章介绍 IC 分析与因子评估
# - **应用**：第 16 章展示如何将因子接入交易策略
# - **学术参考**：Bhargava 等（2023）关于叙事对市场的影响

# %%
"""新闻 Alpha 信号：根据金融新闻文本构造并评估 Alpha 因子。"""

import json
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from scipy.spatial.distance import cosine
from transformers import AutoModel, AutoTokenizer
from transformers import set_seed as set_transformers_seed

from data import load_fnspid
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

pl.Config.set_fmt_str_lengths(80)

# %% tags=["parameters"]
SEED = 42
MAX_ARTICLES = 50000
MAX_TICKERS = 50
LOOKBACK_DAYS = 20
SIGNAL_LAG_DAYS = 1

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch；transformers 的
# Trainer 与 pipeline 使用独立 RNG，需要显式设置随机种子
set_global_seeds(SEED)
set_transformers_seed(SEED)


def _safe_scalar(value: float | None, default: float = 0.0) -> float:
    """为报告与绘图路径返回有限浮点数。"""
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(value):
        return default
    return value


CONFIG = {
    "random_seed": SEED,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "sentiment_model": "yiyanghkust/finbert-tone",
    "lookback_days": 20,
    "signal_lag_days": 1,  # t 日新闻生成的信号从 t+1 日起可用
    "dedup_threshold": 0.9,  # 未使用；去重采用精确哈希与前缀哈希，保留以兼容 API
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)

# %%
# 参数单元执行后，应用 Papermill 注入的运行控制参数
CONFIG["lookback_days"] = LOOKBACK_DAYS
CONFIG["signal_lag_days"] = SIGNAL_LAG_DAYS
CONFIG["max_articles"] = MAX_ARTICLES
CONFIG["max_tickers"] = MAX_TICKERS

# %% [markdown]
# ## 加载金融新闻数据
#
# 使用 Hugging Face 上的 **FNSPID**（Financial News and Stock Price Integration
# Dataset）。该数据集包含 1999-2023 年 1,570 万篇带股票 ticker 与日期的金融新闻。
#
# **数据集规模**：
# - 默认下载：**100 万篇文章**，足以完成本演示
# - 完整数据集：1,570 万篇文章，需要更长处理时间
#
# 下载或修改样本规模：
# ```bash
# python data/text/fnspid_download.py              # 默认下载 100 万篇
# python data/text/fnspid_download.py --sample 0   # 下载完整的 1,570 万篇
# ```
#
# 参考：[Hugging Face 上的 FNSPID](https://huggingface.co/datasets/Zihan1004/FNSPID)

# %%
# 加载 FNSPID 数据集
print("Loading FNSPID financial news dataset...")
news_df = load_fnspid()
print(f"Loaded {len(news_df):,} articles from canonical local storage")
print("(Full FNSPID dataset contains 15.7M articles; local sample may be smaller)")

print(f"\nDataset shape: {news_df.shape}")
news_df.head(5)

# %%
# 检查数据集结构
print("Column names:", news_df.columns)
print("\nSample article:")
sample = news_df.head(1)
for col in news_df.columns:
    val = sample[col][0]
    if isinstance(val, str) and len(val) > 100:
        val = val[:100] + "..."
    print(f"  {col}: {val}")

# %% [markdown]
# ## 数据准备
#
# 清洗新闻数据并整理结构，供因子构造使用。

# %%
# 标准化列名并提取关键字段
# 列映射取决于实际 FNSPID 结构
print("Preparing news data...")

# 识别文本、日期与 ticker 列
# 优先级：headline > title > text，避免错误匹配 Textrank_summary
text_col = None
date_col = None
ticker_col = None

for col in news_df.columns:
    col_lower = col.lower()
    # 文本列：headline/title 优先于通用 text 匹配
    if (
        "headline" in col_lower
        or "title" in col_lower
        and text_col is None
        or "text" in col_lower
        and "summary" not in col_lower
        and text_col is None
    ):
        text_col = col
    # 日期列
    if ("date" in col_lower or col_lower == "timestamp") and "update" not in col_lower:
        date_col = col
    # Ticker 列
    if "ticker" in col_lower or "asset" in col_lower or "stock" in col_lower and ticker_col is None:
        ticker_col = col

print(f"Text column: {text_col}")
print(f"Date column: {date_col}")
print(f"Ticker column: {ticker_col}")

# %%
# 标准化 DataFrame
if text_col and date_col and ticker_col:
    news_clean = news_df.select(
        [
            pl.col(ticker_col).alias("ticker"),
            pl.col(date_col).alias("timestamp"),
            pl.col(text_col).alias("headline"),
        ]
    )
else:
    # 回退方案：使用前几个字符串列作为代理
    print("Warning: Could not auto-detect columns, using fallback")
    string_cols = [c for c in news_df.columns if news_df[c].dtype == pl.String]
    news_clean = news_df.select(
        [
            pl.col(string_cols[0]).alias("ticker")
            if len(string_cols) > 0
            else pl.lit("UNK").alias("ticker"),
            pl.col(string_cols[1]).alias("timestamp")
            if len(string_cols) > 1
            else pl.lit("2020-01-01").alias("timestamp"),
            pl.col(string_cols[2]).alias("headline")
            if len(string_cols) > 2
            else pl.lit("").alias("headline"),
        ]
    )

# %%
# 过滤、标准化日期并抽样
news_clean = news_clean.filter(
    pl.col("headline").is_not_null() & (pl.col("headline").str.len_chars() > 10)
)

# 确保 timestamp 为 String，统一处理；loader 可能返回 Date 或 String
if news_clean["timestamp"].dtype != pl.String:
    news_clean = news_clean.with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d"))

if MAX_TICKERS > 0:
    top_tickers = (
        news_clean.group_by("ticker")
        .len()
        .sort("len", descending=True)
        .head(MAX_TICKERS)["ticker"]
        .to_list()
    )
    news_clean = news_clean.filter(pl.col("ticker").is_in(top_tickers))

if MAX_ARTICLES > 0 and len(news_clean) > MAX_ARTICLES:
    per_ticker_limit = max(MAX_ARTICLES // max(news_clean["ticker"].n_unique(), 1), 1)
    news_clean = (
        news_clean.sort(["ticker", "timestamp"])
        .group_by("ticker", maintain_order=True)
        .head(per_ticker_limit)
        .sort(["timestamp", "ticker"])
    )

print(f"\nCleaned dataset: {len(news_clean):,} articles")
news_clean.head(5)

# %% [markdown]
# ## 从文本到信号的流水线检查表
#
# 本章给出一份将文本转换为可交易信号的关键检查表。本节通过具体实现演示每一步。
#
# | 检查项 | 实现方式 |
# |--------|----------|
# | 可用时间戳 | 使用发布日期，并将信号滞后 1 日 |
# | 通讯社新闻去重 | 在 (ticker, date) 内使用精确哈希与 50 字符前缀哈希 |
# | 实体解析 | 将 ticker 标准化为规范 symbol |

# %%
# ============================================================================
# 从文本到信号的流水线演示
# ============================================================================
print("=" * 70)
print("TEXT-TO-SIGNAL PIPELINE CHECKLIST")
print("=" * 70)

# --- 1. 通讯社新闻去重 ---
# 不同来源的新闻经常包含通讯社近重复稿件。这里使用快速哈希去重：标准化文本 → 哈希
# → 每组保留首条

print("\n1. WIRE DEDUPLICATION")
print("-" * 40)


# %% [markdown]
# ### 通讯社新闻去重
# 在每个 (ticker, date) 组内使用哈希去除近重复文章。


# %%
def deduplicate_news(
    df: pl.DataFrame,
    text_col: str,
    date_col: str,
    ticker_col: str,
    similarity_threshold: float = 0.9,  # 未使用，保留以兼容 API
) -> tuple[pl.DataFrame, float]:
    """
    使用哈希去除重复新闻。

    通讯社重复稿通常具有相同或近似相同的标题。先将文本转为小写并清理空白，再进行哈希，
    以识别各 (ticker, date) 组内的精确重复。该方法复杂度为 O(n)，而 TF-IDF 为 O(n²)。

    对近重复文本，还会对前 50 个字符哈希，以识别只在尾部内容上不同的文章。

    返回：
        去重后的 DataFrame 与移除重复率
    """
    import hashlib
    import re

    def normalize_text(text: str) -> str:
        """标准化待比较文本：转小写、移除标点、合并空白。"""
        if not text:
            return ""
        text = text.lower()
        text = re.sub(r"[^\w\s]", "", text)  # 移除标点
        text = re.sub(r"\s+", " ", text).strip()  # 合并空白
        return text

    def text_hash(text: str) -> str:
        """对标准化文本计算哈希。"""
        return hashlib.md5(normalize_text(text).encode()).hexdigest()

    def prefix_hash(text: str, n_chars: int = 50) -> str:
        """对前 N 个字符计算哈希，识别结尾不同的近重复文本。"""
        normalized = normalize_text(text)
        return hashlib.md5(normalized[:n_chars].encode()).hexdigest()

    n_before = len(df)

    # 添加哈希列
    df = df.with_columns(
        [
            pl.col(text_col).map_elements(text_hash, return_dtype=pl.String).alias("_full_hash"),
            pl.col(text_col)
            .map_elements(prefix_hash, return_dtype=pl.String)
            .alias("_prefix_hash"),
        ]
    )

    # 去重：每个 (ticker, date) 内为每项哈希保留首次出现
    # 先使用完整哈希，再使用前缀哈希识别近重复文本
    df = df.unique(subset=[ticker_col, date_col, "_full_hash"], keep="first")
    df = df.unique(subset=[ticker_col, date_col, "_prefix_hash"], keep="first")

    # 清理临时列
    df = df.drop(["_full_hash", "_prefix_hash"])

    n_after = len(df)
    dup_rate = (n_before - n_after) / max(n_before, 1)

    return df, dup_rate


# %%
# 应用去重
n_before = len(news_clean)
news_pre_dedup = news_clean  # 保存原始语料快照，供下方 TF-IDF 比较
news_clean, dup_rate = deduplicate_news(
    news_clean,
    text_col="headline",
    date_col="timestamp",
    ticker_col="ticker",
    similarity_threshold=CONFIG["dedup_threshold"],
)
n_after = len(news_clean)

print(f"   Articles before: {n_before:,}")
print(f"   Articles after:  {n_after:,}")
print(f"   Duplicates removed: {n_before - n_after:,} ({dup_rate:.1%})")
print("   Dedup method: exact + 50-char prefix hash within (ticker, date)")


# %% [markdown]
# ### 可选：TF-IDF 近重复文本比较
#
# 上述哈希流程速度快（O(n)），能够移除精确重复和共享前缀的副本，覆盖大部分通讯社重复
# 稿件。它无法识别经过*改写*、标题前缀已经变化的近重复文本。在每个 (ticker, date)
# 组内使用 TF-IDF cosine similarity 可以识别这类文本，单组复杂度为 O(n²)。本例每组
# 较小，因此额外成本有限。
#
# 两种方法互为补充。流水线默认保留快速哈希结果；下方在同一原始语料上运行模糊匹配，
# 报告额外会移除的内容，以便权衡成本并调整 `dedup_threshold` cosine 阈值。


# %%
def deduplicate_news_tfidf(
    df: pl.DataFrame,
    text_col: str,
    date_col: str,
    ticker_col: str,
    similarity_threshold: float = 0.9,
) -> tuple[pl.DataFrame, float]:
    """在每个 (ticker, date) 组内移除 TF-IDF cosine 近重复文本。

    该方法补充快速哈希：哈希以 O(n) 移除字节相同或共享前缀的副本；本方法以每个
    (ticker, date) 组 O(n²) 的成本识别哈希遗漏的改写近重复文本。组内先以 TF-IDF
    向量化标题；任意一对文本的 cosine similarity 达到 ``similarity_threshold`` 时，
    保留首篇并丢弃其余文本，相当于贪心 single-link 聚类。

    返回：
        去重后的 DataFrame 与移除重复率。
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    n_before = len(df)
    df = df.with_row_index("_tfidf_rid")
    kept: list[int] = []

    for _, grp in df.group_by([ticker_col, date_col], maintain_order=True):
        ids = grp["_tfidf_rid"].to_list()
        texts = [t or "" for t in grp[text_col].to_list()]
        if len(texts) < 2:
            kept.extend(ids)
            continue
        try:
            tfidf = TfidfVectorizer().fit_transform(texts)
        except ValueError:
            # Vocabulary 为空，即标题全为空或仅含 stop word 时，原样保留该组
            kept.extend(ids)
            continue
        sim = cosine_similarity(tfidf)
        dropped: set[int] = set()
        for i in range(len(texts)):
            if i in dropped:
                continue
            kept.append(ids[i])
            dropped.update(j for j in range(i + 1, len(texts)) if sim[i, j] >= similarity_threshold)

    df = df.filter(pl.col("_tfidf_rid").is_in(kept)).drop("_tfidf_rid")
    n_after = len(df)
    return df, (n_before - n_after) / max(n_before, 1)


# %%
# 在同一原始语料上并列比较。流水线保留哈希结果 news_clean；该单元只提供信息，用于
# 比较两种策略并调整 cosine 阈值
_cmp = news_pre_dedup.with_row_index("_rid")
_hash_kept, _ = deduplicate_news(_cmp, "headline", "timestamp", "ticker")
news_tfidf, tfidf_dup_rate = deduplicate_news_tfidf(
    _cmp,
    text_col="headline",
    date_col="timestamp",
    ticker_col="ticker",
    similarity_threshold=CONFIG["dedup_threshold"],
)

_all_ids = set(_cmp["_rid"].to_list())
_removed_hash = _all_ids - set(_hash_kept["_rid"].to_list())
_removed_tfidf = _all_ids - set(news_tfidf["_rid"].to_list())
_both = _removed_hash & _removed_tfidf
_union = _removed_hash | _removed_tfidf

print("\n1b. DEDUP METHOD COMPARISON (informational; pipeline uses the hash result)")
print("-" * 40)
print(f"   Hash   removed: {len(_removed_hash):,} ({dup_rate:.1%})")
print(f"   TF-IDF removed: {len(_removed_tfidf):,} ({tfidf_dup_rate:.1%})")
print(f"   Removed by both:        {len(_both):,}")
print(f"   TF-IDF only (paraphrased near-dups): {len(_removed_tfidf - _removed_hash):,}")
print(f"   Hash only:              {len(_removed_hash - _removed_tfidf):,}")
if _union:
    print(f"   Agreement (Jaccard of removed sets): {len(_both) / len(_union):.1%}")

# --- 2. 实体解析 ---
# Ticker 可能存在不同写法，需要标准化为规范 symbol

print("\n2. ENTITY RESOLUTION (Ticker Normalization)")
print("-" * 40)

# 常见 ticker 变体
TICKER_ALIASES = {
    "GOOGL": "GOOG",  # Google A/C 类股票
    "BRK.B": "BRK-B",  # Berkshire 格式
    "BRK.A": "BRK-A",
    "FB": "META",  # 历史更名
}


# %% [markdown]
# ### Ticker 标准化
# 将 ticker 别名映射到规范 symbol。


# %%
def normalize_ticker(ticker: str) -> str:
    """将 ticker 标准化为规范形式。"""
    if ticker is None:
        return "UNKNOWN"
    ticker = ticker.upper().strip()
    return TICKER_ALIASES.get(ticker, ticker)


# 应用标准化
news_clean = news_clean.with_columns(
    pl.col("ticker")
    .map_elements(normalize_ticker, return_dtype=pl.String)
    .alias("ticker_normalized")
)

# 展示标准化结果
original_tickers = news_clean["ticker"].n_unique()
normalized_tickers = news_clean["ticker_normalized"].n_unique()
print(f"   Original unique tickers: {original_tickers:,}")
print(f"   After normalization: {normalized_tickers:,}")
print(f"   Aliases applied: {TICKER_ALIASES}")

# 后续使用标准化 ticker
news_clean = news_clean.with_columns(pl.col("ticker_normalized").alias("ticker")).drop(
    "ticker_normalized"
)

# --- 3. 可用时间戳，见前视偏差一节 ---
print("\n3. AVAILABILITY TIMESTAMP")
print("-" * 40)
print("   Implemented in 'Look-Ahead Bias' section below:")
print("   - signal_date: when news was published")
print("   - trade_date: signal_date + 1 (when signal can be USED)")
print("   - This ensures no look-ahead bias in factor construction")

print("\n" + "=" * 70)

# %% [markdown]
# ## 计算新闻嵌入
#
# 使用预训练 Transformer 将标题转换为稠密向量表示。这些嵌入能够捕捉关键词匹配之外的
# 语义信息。
#
# **Mean Pooling**：对 token 嵌入按 attention mask 加权平均，为每条标题生成固定长度
# 向量。这是构造句子嵌入的标准方法。

# %%
# 加载用于生成嵌入的预训练模型
print("Loading embedding model...")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

# 如有 GPU 则使用 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Model loaded on {device}: {MODEL_NAME}")


# %% [markdown]
# ### 均值池化（Mean Pooling）
# 对 token 嵌入按 attention mask 加权平均，得到单个句子向量。


# %%
def mean_pooling(model_output, attention_mask):
    """按 attention mask 对 token 嵌入执行 mean pooling。"""
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


# %% [markdown]
# ### 将文本编码为嵌入
# 使用 Transformer、mean pooling 与 L2 归一化批量编码文本。


# %%
def encode_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """使用 mean pooling 将文本编码为嵌入。"""
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # 分词
        encoded = tokenizer(
            batch, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # 获取嵌入
        with torch.no_grad():
            output = model(**encoded)
            embeddings = mean_pooling(output, encoded["attention_mask"])
            # 归一化嵌入
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().numpy())

        if (i + batch_size) % 1000 == 0:
            print(f"  Processed {min(i + batch_size, len(texts)):,} / {len(texts):,}")

    return np.vstack(all_embeddings)


# %% [markdown]
# ### 使用 FinBERT 计算情绪分数
# 使用 FinBERT-tone 为标题计算极性：-1=负向，0=中性，+1=正向。


# %%
def score_sentiment_finbert(
    texts: list[str], batch_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """
    使用 FinBERT（yiyanghkust/finbert-tone）计算情绪分数。

    返回：
        scores：极性分数数组，-1=负向，0=中性，+1=正向
        confidences：模型置信度数组
    """
    from transformers import pipeline

    print("Loading FinBERT sentiment model...")
    classifier = pipeline(
        "sentiment-analysis",
        model="yiyanghkust/finbert-tone",
        device=0 if torch.cuda.is_available() else -1,
        truncation=True,
        max_length=512,
    )

    label_to_score = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}

    all_scores = []
    all_confidences = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        # FinBERT 返回标签与分数
        results = classifier(batch)

        for result in results:
            label = result["label"]
            confidence = result["score"]
            polarity = label_to_score.get(label, 0.0)
            all_scores.append(polarity)
            all_confidences.append(confidence)

        if (i + batch_size) % 5000 == 0:
            print(f"  Sentiment scored: {min(i + batch_size, len(texts)):,} / {len(texts):,}")

    return np.array(all_scores), np.array(all_confidences)


# %%
# 为全部标题计算嵌入
print("Computing embeddings for news headlines...")

headlines = news_clean["headline"].to_list()

# 重要：headlines 列表顺序决定嵌入数组索引。news_clean 行与 embeddings 数组位置保持
# 一一对应。此后不得只对 news_clean 排序或过滤而不同时更新 embeddings

# 使用自定义 mean pooling 函数编码
embeddings = encode_texts(headlines, batch_size=64)

print(f"Embedding shape: {embeddings.shape}")

# 将嵌入索引加入 DataFrame；当前以列表索引形式表示
news_with_embeddings = news_clean.with_columns(
    pl.Series("embedding_idx", list(range(len(embeddings))))
)

# %%
# 使用 FinBERT 计算情绪分数
print("\nScoring sentiment with FinBERT...")
sentiment_scores, sentiment_confidences = score_sentiment_finbert(headlines, batch_size=64)

print("Sentiment distribution:")
print(f"  Negative: {(sentiment_scores < 0).sum():,} ({(sentiment_scores < 0).mean() * 100:.1f}%)")
print(
    f"  Neutral:  {(sentiment_scores == 0).sum():,} ({(sentiment_scores == 0).mean() * 100:.1f}%)"
)
print(f"  Positive: {(sentiment_scores > 0).sum():,} ({(sentiment_scores > 0).mean() * 100:.1f}%)")

# 将情绪结果加入 DataFrame
news_with_embeddings = news_with_embeddings.with_columns(
    [
        pl.Series("sentiment_score", sentiment_scores),
        pl.Series("sentiment_confidence", sentiment_confidences),
    ]
)

# %% [markdown]
# ## 构造新闻意外因子
#
# “新闻意外”因子衡量每只股票当日新闻与近期新闻的差异。较高意外可能预测异常收益，
# 因为它反映了市场中真正新增的信息。
#
# **构造步骤：**
# 1. 对每个股票—日期，计算当日全部新闻的平均嵌入
# 2. 计算滚动基准，即每日嵌入的 20 日均值
# 3. 计算当日嵌入与基准之间的 cosine distance
# 4. 距离越大，意外程度越高，即新闻内容偏离近期叙事

# %%
# 按 ticker 与日期聚合嵌入
print("Aggregating news by ticker and date...")


def aggregate_by_ticker_date(
    news_df: pl.DataFrame, embeddings: np.ndarray, sentiment_scores: np.ndarray
) -> tuple[dict, pl.DataFrame]:
    """
    将嵌入与情绪聚合至 ticker-date 层面。

    返回：
        ticker_date_embeddings：ticker -> date -> 平均嵌入的字典
        sentiment_agg：包含 ticker、date、sentiment_mean、sentiment_std、
        coverage_count 的 DataFrame
    """
    ticker_date_data = defaultdict(lambda: defaultdict(lambda: {"embs": [], "sentiments": []}))

    # 使用 embedding_idx 列安全索引，不受 DataFrame 重排影响
    for row in news_df.iter_rows(named=True):
        ticker = row["ticker"]
        date = str(row["timestamp"])[:10]  # 截断为 YYYY-MM-DD
        idx = row["embedding_idx"]  # 使用已存索引，而不是当前行序
        ticker_date_data[ticker][date]["embs"].append(embeddings[idx])
        ticker_date_data[ticker][date]["sentiments"].append(sentiment_scores[idx])

    # 聚合嵌入与情绪
    aggregated_embeddings = {}
    sentiment_records = []

    for ticker, dates in ticker_date_data.items():
        aggregated_embeddings[ticker] = {}
        for date, data in dates.items():
            aggregated_embeddings[ticker][date] = np.mean(data["embs"], axis=0)

            sentiments = np.array(data["sentiments"])
            sentiment_records.append(
                {
                    "ticker": ticker,
                    "timestamp": date,
                    "sentiment_mean": float(np.mean(sentiments)),
                    "sentiment_std": float(np.std(sentiments)) if len(sentiments) > 1 else 0.0,
                    "coverage_count": len(sentiments),
                }
            )

    sentiment_agg = pl.DataFrame(sentiment_records)
    return aggregated_embeddings, sentiment_agg


ticker_date_embeddings, sentiment_by_ticker_date = aggregate_by_ticker_date(
    news_with_embeddings, embeddings, sentiment_scores
)

# 统计 ticker 与覆盖情况
n_tickers = len(ticker_date_embeddings)
total_ticker_dates = sum(len(dates) for dates in ticker_date_embeddings.values())
print(f"Tickers with news: {n_tickers:,}")
print(f"Total ticker-date observations: {total_ticker_dates:,}")


# %% [markdown]
# ### 计算新闻意外因子
# 衡量当日嵌入与 20 日滚动基准之间的 cosine distance。


# %%
def compute_news_surprise(ticker_embeddings: dict, lookback: int = 20) -> pl.DataFrame:
    """
    为每个 ticker-date 计算新闻意外因子。

    Surprise = 当日嵌入与此前 `lookback` 个新闻日嵌入滚动均值之间的 cosine distance。

    **重要：回看窗口按新闻日计算，而不是交易日。**
    - 要求该 ticker 此前存在 `lookback` 个有新闻的日期
    - 新闻覆盖较低的 ticker 会被全部剔除
    - 新闻频繁、覆盖较高的 ticker 会拥有更多观测

    这一设计会产生以下影响：
    - 样本偏向高覆盖 ticker，通常是大市值、高关注度股票
    - 生产系统可能更适合采用交易日窗口，并显式处理缺失新闻
    """
    results = []

    for ticker, date_embeddings in ticker_embeddings.items():
        # 对日期排序；这些是新闻日，不是交易日历日期
        sorted_dates = sorted(date_embeddings.keys())

        if len(sorted_dates) < lookback + 1:
            continue  # 需要足够新闻历史，因此剔除低覆盖 ticker

        for i in range(lookback, len(sorted_dates)):
            current_date = sorted_dates[i]
            current_emb = date_embeddings[current_date]

            # 计算基准：此前 `lookback` 个新闻日嵌入的均值
            past_embs = [date_embeddings[sorted_dates[j]] for j in range(i - lookback, i)]
            baseline_emb = np.mean(past_embs, axis=0)

            # Cosine distance，即 1 - cosine similarity
            surprise = cosine(current_emb, baseline_emb)

            results.append({"ticker": ticker, "timestamp": current_date, "news_surprise": surprise})

    return pl.DataFrame(results)


# %% [markdown]
# ### 构造方向特征
# 将意外程度与情绪方向结合，形成可用于交易检验的信号。


# %%
def create_directional_features(
    surprise_df: pl.DataFrame, sentiment_df: pl.DataFrame, lookback: int = 20
) -> pl.DataFrame:
    """
    结合意外程度与情绪，构造方向性新闻特征。

    核心思路：只有“不同”没有方向，无法形成交易信号。需要构造
    surprise × sentiment_direction。

    构造的特征：
    - news_surprise：相对于 20 日基准的语义偏离，范围 0-1
    - sentiment_mean：FinBERT 平均极性，范围 -1 至 +1
    - sentiment_std：不同文章之间的极性分歧
    - weighted_surprise：surprise × sign(sentiment)，核心特征
    - sentiment_momentum：相对于回看期的平均情绪变化
    - coverage_count：每个 ticker-date 的文章数量
    """
    # 合并意外程度与情绪聚合值
    features = surprise_df.join(sentiment_df, on=["ticker", "timestamp"], how="inner")

    # 添加方向特征：weighted_surprise = surprise × sign(sentiment)
    # 正向情绪 + 高意外 = 看涨信号
    # 负向情绪 + 高意外 = 看跌信号
    features = features.with_columns(
        (pl.col("news_surprise") * pl.col("sentiment_mean").sign()).alias("weighted_surprise")
    )

    # 计算情绪动量：相对于回看期的情绪变化
    features = features.sort(["ticker", "timestamp"]).with_columns(
        (pl.col("sentiment_mean") - pl.col("sentiment_mean").shift(lookback).over("ticker")).alias(
            "sentiment_momentum"
        )
    )

    return features


# %%
print("Computing news surprise factor...")
surprise_df = compute_news_surprise(ticker_date_embeddings, lookback=CONFIG["lookback_days"])

# 将构造字典时产生的字符串时间戳转换为 Date
if len(surprise_df) > 0 and surprise_df["timestamp"].dtype == pl.String:
    surprise_df = surprise_df.with_columns(pl.col("timestamp").str.to_date(format="%Y-%m-%d"))
if len(sentiment_by_ticker_date) > 0 and sentiment_by_ticker_date["timestamp"].dtype == pl.String:
    sentiment_by_ticker_date = sentiment_by_ticker_date.with_columns(
        pl.col("timestamp").str.to_date(format="%Y-%m-%d")
    )

print(f"Surprise observations: {len(surprise_df):,}")

if len(surprise_df) == 0:
    raise ValueError(
        f"No surprise observations produced. Each ticker needs at least "
        f"{CONFIG['lookback_days'] + 1} news dates. Increase MAX_ARTICLES or decrease "
        f"MAX_TICKERS/LOOKBACK_DAYS so tickers have enough news history."
    )

print("\nCreating directional features...")
features_df = create_directional_features(
    surprise_df, sentiment_by_ticker_date, lookback=CONFIG["lookback_days"]
)
print(f"Feature observations: {len(features_df):,}")
features_df.head(10)

# %%
# 分析因子分布
print("\nNews Surprise Factor Statistics:")
print(surprise_df["news_surprise"].describe())

# 分布图
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 直方图
axes[0].hist(surprise_df["news_surprise"].to_numpy(), bins=50, edgecolor="black", alpha=0.7)
axes[0].set_xlabel("News Surprise (cosine distance)")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Distribution of News Surprise Factor")
axes[0].axvline(surprise_df["news_surprise"].mean(), color="red", linestyle="--", label="Mean")
axes[0].legend()

# 平均意外程度时间序列：绘制完整可用日期范围，并由 matplotlib 自动缩放；不硬编码可能
# 落在已加载 FNSPID 样本之外的日期阈值。FNSPID 100 万样本大致覆盖 2009-2017 年，
# 旧版以 2019 年为起点的过滤会使该面板静默变空
daily_surprise = (
    surprise_df.group_by("timestamp")
    .agg(pl.col("news_surprise").mean().alias("avg_surprise"))
    .sort("timestamp")
)

axes[1].plot(daily_surprise["timestamp"].to_numpy(), daily_surprise["avg_surprise"].to_numpy())
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Average News Surprise")
axes[1].set_title("News Surprise Over Time")
fig.autofmt_xdate()

plt.suptitle("News Surprise Factor Analysis")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 前视偏差
#
# **因子研究的关键要求**：必须确保未来信息没有泄漏到信号中。
#
# **核心问题**：日期 t 发布的新闻可能在收盘后到达。如果用该新闻预测 t 到 t+1 的收益，
# 就会产生前视偏差，因为交易时段内尚无法获得这些信息。
#
# **解决方案**：将信号滞后 1 日。
# - 根据日期 t 的新闻计算信号
# - 从 t+1，即下一交易日起预测收益
#
# **已经实施的防护措施：**
# 1. **回看窗口**：只使用历史新闻计算基准，即 t-20 至 t-1
# 2. **信号滞后**：日期 t 的信号预测 t+1 起的收益
# 3. **不使用未来嵌入**：模型在评估期之前训练

# %%
# 正确滞后信号，避免前视偏差
print("Applying signal lag to avoid look-ahead bias...")

# 解析日期，供滞后计算
features_with_dates = features_df.with_columns(pl.col("timestamp").alias("signal_date"))

# 注意：加载价格后，将 signal_date 映射到下一交易日，以免简单加 1 日受到周末或假日影响
print("Signal date range (before trading calendar mapping):")
print(f"  {features_with_dates['signal_date'].min()} to {features_with_dates['signal_date'].max()}")

# %% [markdown]
# ## 加载价格数据进行因子评估
#
# 规范评估因子需要真实股票收益率。这里使用 1962-2018 年美国股票数据，它与
# 1999-2023 年 FNSPID 新闻窗口存在充分重叠，可提供多年日频截面 IC 观测。

# %%
# 加载美国股票数据并计算未来收益；这是构造特征与标签数据集的必要步骤
print("Loading US equities for factor evaluation...")

from data import load_us_equities

price_symbols = (
    news_clean["ticker"].unique().sort().to_list() if "ticker" in news_clean.columns else None
)
prices = load_us_equities(symbols=price_symbols)
print(f"Loaded {len(prices):,} price observations")
prices = prices.rename({"symbol": "ticker"})

if "adj_close" not in prices.columns:
    if "adj_factor" in prices.columns:
        prices = prices.with_columns((pl.col("close") * pl.col("adj_factor")).alias("adj_close"))
    elif "adjustment_factor" in prices.columns:
        prices = prices.with_columns(
            (pl.col("close") * pl.col("adjustment_factor")).alias("adj_close")
        )
    else:
        prices = prices.with_columns(pl.col("close").alias("adj_close"))

# 计算未来 1 日、5 日与 20 日收益率
prices = prices.sort(["ticker", "timestamp"]).with_columns(
    [
        (pl.col("adj_close").shift(-1).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_1d"
        ),
        (pl.col("adj_close").shift(-5).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_5d"
        ),
        (pl.col("adj_close").shift(-20).over("ticker") / pl.col("adj_close") - 1).alias(
            "fwd_ret_20d"
        ),
    ]
)

# 将日期转换为字符串以便 join
prices = prices.with_columns(pl.col("timestamp").dt.strftime("%Y-%m-%d").alias("date_str"))
print(f"Price date range: {prices['timestamp'].min()} to {prices['timestamp'].max()}")

# %%
# 将 signal_date 映射到下一交易日，避开周末与假日。使用 forward 策略的 join_asof，
# 确保取得下一有效交易日；将 datetime 转换为 date 以兼容 signal_date
trading_dates = (
    prices.select(pl.col("timestamp").dt.date().alias("trade_date")).unique().sort("trade_date")
)

# signal_date 加 1 日后，寻找不早于该日期的下一交易日
features_lagged = (
    features_with_dates.with_columns(
        (pl.col("signal_date") + pl.duration(days=CONFIG["signal_lag_days"])).alias("target_date")
    )
    .sort("target_date")
    .join_asof(
        trading_dates,
        left_on="target_date",
        right_on="trade_date",
        strategy="forward",  # 获取不早于 target_date 的下一交易日
    )
    .drop("target_date")
    .with_columns(pl.col("trade_date").dt.strftime("%Y-%m-%d").alias("trade_date_str"))
)

print("\nTrading calendar mapping applied:")
print("  - signal_date: when news was published")
print("  - trade_date: next trading date after signal_date (avoids weekends/holidays)")
print(
    f"  Signal date range: {features_lagged['signal_date'].min()} to {features_lagged['signal_date'].max()}"
)
print(
    f"  Trade date range: {features_lagged['trade_date'].min()} to {features_lagged['trade_date'].max()}"
)

# %%
# 验证新闻与价格的日期重叠
n_before = len(features_with_dates)
n_after = len(features_lagged.drop_nulls("trade_date"))
if n_before > n_after:
    print(f"  Dropped {n_before - n_after} rows with no matching trading date")

# 验证新闻与价格的日期重叠
news_dates = set(features_lagged["trade_date_str"].drop_nulls().unique().to_list())
price_dates = set(prices["date_str"].unique().to_list())
overlap_dates = news_dates & price_dates

print("\nDate overlap validation:")
print(f"  News trade dates: {len(news_dates):,}")
print(f"  Price dates: {len(price_dates):,}")
print(f"  Overlapping dates: {len(overlap_dates):,}")

if len(overlap_dates) < 100:
    print(f"  WARNING: Small date overlap ({len(overlap_dates)} days)")
    print("     Factor evaluation may have limited statistical power")
elif len(overlap_dates) < len(news_dates) * 0.5:
    pct = len(overlap_dates) / len(news_dates) * 100
    print(f"  WARNING: Only {pct:.1f}% of news dates have price data")
else:
    print("  Sufficient date overlap for evaluation")

# %% [markdown]
# ## 因子评估：信息系数（IC）
#
# 信息系数衡量因子与未来收益率之间的截面秩相关。持续为正的 IC 表示因子具有预测力。
#
# **IC 解读：**
# - |IC| > 0.03：在经济上具有意义的信号
# - ICIR（IC / std(IC)）> 0.5：统计上较稳健的信号

# %%
# 合并特征与收益率，并计算 IC
from scipy.stats import spearmanr

print("=" * 60)
print("INFORMATION COEFFICIENT ANALYSIS")
print("=" * 60)

# 关键：按滞后的 trade_date 连接，而不是 signal_date，确保日期 t 的信号与从 t+1 开始的
# 收益率匹配
factor_with_returns = features_lagged.join(
    prices.select(["ticker", "date_str", "fwd_ret_1d", "fwd_ret_5d", "fwd_ret_20d"]),
    left_on=["ticker", "trade_date_str"],
    right_on=["ticker", "date_str"],
    how="inner",
).drop_nulls(["news_surprise", "fwd_ret_1d", "weighted_surprise"])

print(f"Merged observations: {len(factor_with_returns):,}")

if len(factor_with_returns) > 100:
    # 分别计算 news_surprise 与 weighted_surprise 的日频截面 IC
    ic_surprise = []
    ic_weighted = []
    for date, group in factor_with_returns.group_by("trade_date_str"):
        if len(group) >= 10:  # 每日至少 10 只股票
            ic1, _ = spearmanr(group["news_surprise"], group["fwd_ret_1d"])
            ic2, _ = spearmanr(group["weighted_surprise"], group["fwd_ret_1d"])
            if not np.isnan(ic1):
                ic_surprise.append({"timestamp": date, "ic": ic1})
            if not np.isnan(ic2):
                ic_weighted.append({"timestamp": date, "ic": ic2})

    ic_surprise_df = pl.DataFrame(ic_surprise).sort("timestamp")
    ic_weighted_df = pl.DataFrame(ic_weighted).sort("timestamp")
else:
    ic_surprise_df = pl.DataFrame()
    ic_weighted_df = pl.DataFrame()

# %%
# 汇总 IC 统计量
if len(ic_surprise_df) > 0:
    # 新闻意外 IC
    ic_mean = _safe_scalar(ic_surprise_df["ic"].mean())
    ic_std = _safe_scalar(ic_surprise_df["ic"].std())
    icir = ic_mean / ic_std if ic_std is not None and ic_std > 0 else 0
    t_stat = (
        ic_mean / (ic_std / np.sqrt(len(ic_surprise_df)))
        if ic_std is not None and ic_std > 0
        else 0
    )

    print("\n1-Day Forward Return IC (news_surprise):")
    print(f"  Mean IC:  {ic_mean:.4f}")
    print(f"  Std IC:   {ic_std:.4f}")
    print(f"  ICIR:     {icir:.2f}")
    print(f"  t-stat:   {t_stat:.2f}")
    print(f"  N dates:  {len(ic_surprise_df)}")

# %%
# 加权新闻意外 IC，核心指标
if len(ic_surprise_df) > 0:
    wt_mean = _safe_scalar(ic_weighted_df["ic"].mean())
    wt_std = _safe_scalar(ic_weighted_df["ic"].std())
    wt_icir = wt_mean / wt_std if wt_std is not None and wt_std > 0 else 0
    wt_t_stat = (
        wt_mean / (wt_std / np.sqrt(len(ic_weighted_df)))
        if wt_std is not None and wt_std > 0
        else 0
    )

    print("\n1-Day Forward Return IC (weighted_surprise = surprise × sentiment):")
    print(f"  Mean IC:  {wt_mean:.4f}")
    print(f"  Std IC:   {wt_std:.4f}")
    print(f"  ICIR:     {wt_icir:.2f}")
    print(f"  t-stat:   {wt_t_stat:.2f}")

    # 结果解释
    print("\nInterpretation:")
    if abs(wt_mean) > abs(ic_mean):
        print("  [OK] Weighted surprise (with sentiment direction) outperforms raw surprise")
    else:
        print("  ○ Raw surprise competitive with directional version")
    if abs(wt_mean) > 0.03:
        print("  [OK] IC magnitude suggests economically meaningful signal")
    else:
        print("  ○ IC magnitude is modest (typical for single factors)")
    if wt_icir > 0.5:
        print("  [OK] ICIR > 0.5 indicates statistically robust signal")
    elif wt_icir > 0.3:
        print("  ○ ICIR moderate - signal present but noisy")
    else:
        print("  [FAIL] ICIR low - signal may not be reliable")
else:
    print("Insufficient data for IC calculation")
    ic_mean, ic_std, icir, wt_mean, wt_icir = 0, 0, 0, 0, 0

# %%
# 绘制 IC 时间序列
if len(ic_surprise_df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # IC 时间序列，使用 weighted_surprise
    axes[0].plot(
        range(len(ic_weighted_df)), ic_weighted_df["ic"].to_numpy(), alpha=0.7, linewidth=0.5
    )
    axes[0].axhline(0, color="black", linestyle="-", linewidth=0.5)
    axes[0].axhline(wt_mean, color="red", linestyle="--", label=f"Mean IC: {wt_mean:.4f}")
    axes[0].fill_between(
        range(len(ic_weighted_df)),
        wt_mean - wt_std,
        wt_mean + wt_std,
        alpha=0.2,
        color="red",
        label="±1 std",
    )
    axes[0].set_xlabel("Trading Day")
    axes[0].set_ylabel("Information Coefficient")
    axes[0].set_title("Daily Cross-Sectional IC (Weighted Surprise)")
    axes[0].legend()

    # IC 直方图
    axes[1].hist(ic_weighted_df["ic"].to_numpy(), bins=50, edgecolor="black", alpha=0.7)
    axes[1].axvline(0, color="black", linestyle="-", linewidth=0.5)
    axes[1].axvline(wt_mean, color="red", linestyle="--", label=f"Mean: {wt_mean:.4f}")
    axes[1].set_xlabel("Information Coefficient")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("IC Distribution (Weighted Surprise)")
    axes[1].legend()

    plt.suptitle("Directional News Surprise Factor IC Analysis")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 五分位价差分析
#
# 每日按因子五分位对股票分组并计算平均收益。最高与最低五分位之间的价差（Q5-Q1）
# 反映因子的方向性影响。

# %%
# 使用核心方向特征 weighted_surprise 进行五分位分析
print("\n" + "=" * 60)
print("QUINTILE SPREAD ANALYSIS (Weighted Surprise)")
print("=" * 60)

if len(factor_with_returns) > 100:
    # 按 trade date 使用 weighted_surprise 分配五分位。手工计算逐日排名百分位并分箱，
    # 因为不同版本的 Polars qcut 不一定遵守 .over() 分组
    factor_with_quintiles = factor_with_returns.with_columns(
        # 计算逐日排名百分位，范围 0-1
        (
            (pl.col("weighted_surprise").rank(method="average").over("trade_date_str") - 1)
            / (pl.len().over("trade_date_str") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    ).with_columns(
        # 分为五分位：[0, 0.2) -> Q1，[0.2, 0.4) -> Q2，依此类推
        pl.when(pl.col("rank_pct") < 0.2)
        .then(pl.lit("Q1"))
        .when(pl.col("rank_pct") < 0.4)
        .then(pl.lit("Q2"))
        .when(pl.col("rank_pct") < 0.6)
        .then(pl.lit("Q3"))
        .when(pl.col("rank_pct") < 0.8)
        .then(pl.lit("Q4"))
        .otherwise(pl.lit("Q5"))
        .alias("quintile")
    )

# %%
# 计算各五分位平均收益率
if len(factor_with_returns) > 100:
    quintile_returns = (
        factor_with_quintiles.group_by("quintile")
        .agg(
            [
                pl.col("fwd_ret_1d").mean().alias("mean_ret_1d"),
                pl.col("fwd_ret_5d").mean().alias("mean_ret_5d"),
                pl.col("fwd_ret_20d").mean().alias("mean_ret_20d"),
                pl.len().alias("n_obs"),
            ]
        )
        .sort("quintile")
    )

    print("\nAverage Forward Returns by Weighted Surprise Quintile:")
    print(quintile_returns)

    # 提取 Q5-Q1 价差
    q5_ret = _safe_scalar(quintile_returns.filter(pl.col("quintile") == "Q5")["mean_ret_1d"][0])
    q1_ret = _safe_scalar(quintile_returns.filter(pl.col("quintile") == "Q1")["mean_ret_1d"][0])
    spread = q5_ret - q1_ret

    print("\nLong-Short Spread (Q5 - Q1):")
    # 小数收益率乘 10,000 转换为 bps，因此 -0.000863 等于每日 -8.63 bps。年化结果用
    # 百分比表示；-21.8% 比 -2,175 bps 更易读
    print(f"  1-day: {spread * 10000:.2f} bps")
    print(f"  Annualized: {spread * 252 * 100:.2f}%")
else:
    print("Insufficient data for quintile analysis")
    spread = 0

# %%
# 绘制五分位收益率
if len(factor_with_returns) > 100:
    fig, ax = plt.subplots(figsize=(10, 5))

    quintiles = quintile_returns["quintile"].to_list()
    returns_1d = [_safe_scalar(r) * 10000 for r in quintile_returns["mean_ret_1d"].to_list()]

    # 使用连续蓝色梯度编码有序五分位，同时兼容灰度显示
    quintile_colors = ["#cfe2f3", "#9fc5e8", "#6fa8dc", "#3d85c6", "#0b5394"]
    bars = ax.bar(quintiles, returns_1d, color=quintile_colors)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel("Weighted Surprise Quintile (Q1=Bearish, Q5=Bullish)")
    ax.set_ylabel("Average 1-Day Forward Return (bps)")
    ax.set_title("Directional News Factor Quintile Returns")

    # 添加数值标签
    for bar, val in zip(bars, returns_1d, strict=False):
        ax.annotate(
            f"{val:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

    plt.tight_layout()
    plt.show()

# %%
# 因子摘要
print("\n=== Factor Evaluation Summary ===")
print(f"Total observations: {len(surprise_df):,}")
print(f"Unique tickers: {surprise_df['ticker'].n_unique()}")
print(f"Date range: {surprise_df['timestamp'].min()} to {surprise_df['timestamp'].max()}")

# %% [markdown]
# ## 替代因子：情绪动量
#
# 除新闻意外外，还可以构造其他文本因子：
# - **情绪动量**：平均情绪随时间的变化
# - **覆盖强度**：新闻文章数量，即注意力信号
# - **主题漂移**：主要讨论主题的变化

# %%
# 覆盖强度因子，较简单且不需要嵌入
coverage_df = (
    news_clean.group_by(["ticker", pl.col("timestamp").alias("date_str")])
    .agg(pl.len().alias("article_count"))
    .sort(["ticker", "date_str"])
)

print("\nCoverage Intensity Factor:")
print(coverage_df.describe())

# 高覆盖事件
high_coverage = coverage_df.filter(
    pl.col("article_count") > coverage_df["article_count"].quantile(0.95)
)
print(f"\nHigh coverage events (top 5%): {len(high_coverage):,}")
print(high_coverage.head(10))

# %% [markdown]
# ## 要点
#
# 1. **文本 → 嵌入 → 因子**：Sentence transformer 将文本转换为稠密向量，刻画关键词
#    之外的语义信息。
#
# 2. **加入方向**：单独使用原始 `news_surprise`（语义偏离）时，1 日截面 IC 为 0.0025
#    （ICIR 0.01，t-stat 0.26，n=867 个日期）。乘以 `sign(sentiment)` 构造
#    `weighted_surprise = surprise × sign(sentiment)` 后，1 日 IC 提高至 0.0129
#    （ICIR 0.04，t-stat 1.30）。方向化构造提高了 IC 与 t-stat，但在 2009-2017 年、
#    50 个 ticker 的 FNSPID 子集上，t-stat 仍低于任何常用显著性阈值。
#
# 3. **FinBERT 加入情绪方向**：使用 `yiyanghkust/finbert-tone` 将每条标题评分为负向
#    （-1）、中性（0）或正向（+1），再按 ticker-date 聚合。
#
# 4. **ICIR > 0.5 阈值**：筛选研究中常用 ICIR > 0.5 作为稳健信号的经验标准。本节实测
#    `weighted_surprise` ICIR 为 0.04，比该阈值低一个数量级。结论是：在该样本上，
#    信号在统计上无法与零区分；本 notebook 没有证明其可交易性。
#
# 5. **五分位价差方向错误**：按 `weighted_surprise` 分为五分位后，1 日未来收益分别为
#    Q1 0.001002、Q2 0.000461、Q3 0.000462、Q4 0.001156、Q5 0.000139。
#    预测看涨的 Q5 收益低于预测看跌的 Q1，Q5-Q1 价差为每日 -8.63 bps，年化约
#    -21.8%。因此，该样本的五分位排序**没有确认** `weighted_surprise` 隐含的看涨/
#    看跌方向。按当前构造，信号不可交易。
#
# 6. **前视偏差是关键风险**：每一步都必须遵守时间顺序，只有历史信息可以用于当日信号。
#
# 7. **同一来源可生成多个因子**：同一新闻数据可以构造意外程度、覆盖强度、情绪动量与
#    主题因子，分别刻画不同方面。
#
# 8. **去重很重要**：通讯社会把同一文章分发给多个媒体。不去重时，重复内容会抬高
#    sentiment_mean 与 coverage_count。这里在 (ticker, date) 组内使用精确哈希与
#    50 字符前缀哈希，复杂度为 O(n)，而非相似度匹配的 O(n²)。
#
# 9. **覆盖偏差**：20 日回看按新闻日而非交易日计算，会完全剔除低覆盖 ticker，使因子
#    偏向高关注度股票。生产系统应显式处理缺失新闻，例如向前填充或加入缺失指示变量。

# %% [markdown]
# ## 保存特征与标签数据集
#
# 保存完整特征组，并将未来收益率作为标签，供下游机器学习建模使用。该数据集可用于
# 第 12 章 Gradient Boosting，或第 16 章策略模拟与回测。

# %%
# 保存特征与标签数据集
from utils.paths import get_output_dir

OUTPUT_DIR = get_output_dir(8, "fnspid")
output_path = OUTPUT_DIR / "news_features.parquet"

# 如输出目录不存在则创建
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 选择最终特征列
# 注意：signal_date 是新闻发布日期，trade_date 是信号可使用日期
# 规范 date 列使用 trade_date，便于下游评估对齐
output_df = factor_with_returns.select(
    [
        "ticker",
        pl.col("trade_date").alias(
            "date"
        ),  # 规范日期：信号可用于评估的日期
        pl.col("signal_date").alias("news_date"),  # 新闻发布日期
        pl.col("trade_date_str").alias("trade_date"),  # 便于使用的字符串版本
        "news_surprise",
        "sentiment_mean",
        "sentiment_std",
        "weighted_surprise",
        "sentiment_momentum",
        "coverage_count",
        "fwd_ret_1d",
        "fwd_ret_5d",
        "fwd_ret_20d",
    ]
).drop_nulls()

output_df.write_parquet(output_path)

# %%
print("\n" + "=" * 60)
print("OUTPUT DATASET SAVED")
print("=" * 60)
print(f"Path: {output_path}")
print(f"Observations: {len(output_df):,}")
print(f"Tickers: {output_df['ticker'].n_unique()}")
print(f"News date range: {output_df['news_date'].min()} to {output_df['news_date'].max()}")
print(f"Trade date range: {output_df['trade_date'].min()} to {output_df['trade_date'].max()}")
print("\nSchema:")
for col in output_df.columns:
    dtype = output_df[col].dtype
    print(f"  {col}: {dtype}")

# %%
# 保存运行元数据，供可复现性与下游验证使用
run_metadata = {
    "embedding_model": CONFIG["embedding_model"],
    "sentiment_model": CONFIG["sentiment_model"],
    "lookback_days": CONFIG["lookback_days"],
    "signal_lag_days": CONFIG["signal_lag_days"],
    "dedup_threshold": CONFIG["dedup_threshold"],
    "lookback_type": "news_days",  # 回看该 ticker 此前 20 个新闻日，而非交易日
    "random_seed": SEED,
    "n_observations": len(output_df),
    "n_tickers": output_df["ticker"].n_unique(),
    "date_range": {
        "news_date_min": str(output_df["news_date"].min()),
        "news_date_max": str(output_df["news_date"].max()),
        "trade_date_min": str(output_df["date"].min()),
        "trade_date_max": str(output_df["date"].max()),
    },
}

metadata_path = OUTPUT_DIR / "run_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(run_metadata, f, indent=2, default=str)
print(f"\nRun metadata saved to: {metadata_path}")

# %%
# 将结果摘要保存到输出目录，与 news_features.parquet 放在一起
results_output_dir = get_chapter_dir(10) / "output" / "news_return_signals"
results_output_dir.mkdir(parents=True, exist_ok=True)
results_file = results_output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# News-Based Alpha Signals Results\n\n")
    f.write("## Data Summary\n")
    f.write(f"- News articles processed: {len(news_clean):,}\n")
    f.write(f"- Unique tickers: {n_tickers:,}\n")
    f.write(f"- Ticker-date observations: {total_ticker_dates:,}\n")
    f.write(f"- Factor observations (after lookback): {len(features_df):,}\n")
    f.write(f"- Observations with returns: {len(output_df):,}\n\n")
    f.write("## Features Computed\n")
    f.write("- `news_surprise`: Cosine distance from 20-day embedding baseline (0-1)\n")
    f.write("- `sentiment_mean`: Average FinBERT polarity per ticker-date (-1 to +1)\n")
    f.write("- `sentiment_std`: Polarity disagreement across articles\n")
    f.write("- `weighted_surprise`: surprise × sign(sentiment) - THE KEY FEATURE\n")
    f.write("- `sentiment_momentum`: Change in avg sentiment vs 20 days ago\n")
    f.write("- `coverage_count`: Article count per ticker-date\n\n")
    f.write("## Factor Evaluation\n")
    f.write(f"- Raw Surprise IC: {ic_mean:.4f} (ICIR: {icir:.2f})\n")
    f.write(f"- Weighted Surprise IC: {wt_mean:.4f} (ICIR: {wt_icir:.2f})\n")
    if "spread" in dir() and spread != 0:
        f.write(f"- Q5-Q1 Spread (1d): {spread * 10000:.1f} bps\n\n")
    else:
        f.write("- Q5-Q1 Spread: N/A (insufficient data)\n\n")
    f.write("## Output Dataset\n")
    f.write(f"- Path: {output_path}\n")
    f.write(f"- Observations: {len(output_df):,}\n\n")
    f.write("## Key Insight\n")
    f.write("Raw 'surprise' alone is insufficient—we need sentiment DIRECTION to create\n")
    f.write("a tradeable signal. The weighted_surprise = surprise × sign(sentiment)\n")
    f.write("captures whether unusual news is bullish or bearish.\n\n")
    f.write("## Look-Ahead Bias Prevention\n")
    f.write("Signals are lagged by 1 day: news from date t creates signals used on date t+1.\n")
    f.write("This ensures all information was available before the trading decision.\n")

print(f"\nResults saved to: {results_file}")

# %% [markdown]
# ## 小结
#
# 本 notebook 使用 2009-2017 年、50 个 ticker 的 FNSPID 子集构造并评估新闻 Alpha
# 信号。针对 1 日未来收益率，`news_surprise` 的日频截面 IC 为 0.0025（ICIR 0.01，
# t-stat 0.26）；`weighted_surprise = surprise × sign(sentiment)` 的 IC 为 0.0129
# （ICIR 0.04，t-stat 1.30）。方向化变换提高了 IC 与 t-stat，但 t-stat 未达到任何
# 常用显著性阈值，且 1 日五分位价差方向错误：预测看涨的 Q5 为 0.000139，预测看跌的
# Q1 为 0.001002。在该样本上，按当前方式构造的信号**不可交易**。
# `08_text_feature_evaluation` 会在更广的持有期集合上评估同一信号族。
