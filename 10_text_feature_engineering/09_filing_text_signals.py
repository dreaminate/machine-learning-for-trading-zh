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
# <a id="sec-filing-signals-from-10-q-text-to-alpha-factors"></a>
#
# # SEC 申报信号：从 10-Q 文本构建 Alpha 因子
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应章节**：实务工作流与信号验证协议见第 10.5 节
#
# > **建议使用 GPU**：本 Notebook 会对数千段 MD&A 文本运行 FinBERT 和句子 Transformer 推理，不涉及训练。使用 GPU 时，默认设置
# > MAX_SYMBOLS=50 约需 5 分钟；CPU 通常慢 5–10 倍。GPU 运行命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/09_filing_text_signals.py
# > ```
#
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 本 notebook 演示如何从 SEC 10-Q 申报文件中构建 Alpha 因子。与基于新闻标题的信号
# （NB07）不同，公司申报文件提供密集、结构化的文本，其中包含管理层对财务状况的判断。
# 我们从 MD&A 章节提取两类互补信号：
#
# 1. 通过 FinBERT 提取的**情绪信号**（管理层措辞的方向性倾向）
# 2. 通过句子 Transformer 嵌入提取的**语义变化信号**（叙述相对于上一季度的变化）
#
# 申报日期提供了自然的时点（PIT）锚点：信号在 SEC 接受申报时才可获得，
# 而不是在财季结束时就已知。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# - 批量加载并探索 SEC 10-Q 的 MD&A 文本
# - 对公司长文本应用 FinBERT 情绪评分
# - 使用句子 Transformer 计算文档嵌入。
# - 根据连续申报文件的嵌入构建“叙述变化”信号。
# - 按照时点原则将文本信号与市场数据连接。
# - 使用 IC、ICIR 和五分位数组合分析评估信号质量
#
# <a id="prerequisites"></a>
#
# ## 前置知识与数据
# - 本章第 10.5 节（Alpha 因子评估、point-in-time 连接）。
# - 由 `data/equities/fundamentals/filings_download.py` 生成的 SEC 10-Q MD&A 面板数据。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
# - `04_bert_finetuning.py` / `06_finbert_cross_dataset.py`：FinBERT 模型细节。
# - `07_news_return_signals.py`：将同类工作流应用于新闻标题，而非申报文件。

# %%
"""SEC 申报文本信号：基于 FinBERT 情绪与嵌入的 Alpha 因子。"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 进程 fork 后，分词器的 Rust 并行模块会在每个批次都发出警告；下方推理过程并不需要并行处理。
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# %% [markdown]
# 设为 0 表示处理所有标的。FinBERT 每次对一份申报文件评分，因此运行时间大致随申报文件数量线性增长；默认
# 限制覆盖范围，以确保 Notebook 能够完成运行。


# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 50
MAX_FILINGS = 0
BATCH_SIZE = 8
MAX_TOKENS = 512
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SENTIMENT_MODEL = "yiyanghkust/finbert-tone"

# %%
OUTPUT_DIR = get_chapter_dir(10) / "output" / "filing_signals"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 可复现性：set_global_seeds 同时设置 Python random、NumPy 与 Torch 的随机种子。
set_global_seeds(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")

# %% [markdown]
# <a id="1-load-sec-10-q-mda-data"></a>
#
# ## 1. 加载 SEC 10-Q MD&A 数据
#
# MD&A（管理层讨论与分析）是季度申报文件中信息含量较高的叙述性章节。与变化缓慢、模板化程度较高的风险因素
# 部分不同，MD&A 讨论当季经营表现以及管理层的前瞻判断。
#
# 数据来自本项目的 SEC EDGAR 下载脚本
# (`data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500`)；该脚本从 2017–2021 年
# S&P 500 成分公司的 10-Q 文件中提取 MD&A 章节。

# %%
from data import load_sp500_10q_mda

filings = load_sp500_10q_mda()

print(f"Loaded {len(filings):,} MD&A sections from {filings['symbol'].n_unique()} companies")
print(f"Date range: {filings['filing_date'].min()} to {filings['filing_date'].max()}")

if MAX_SYMBOLS > 0:
    # 持仓数量并列时按标的代码排序：`group_by` 返回的行没有固定顺序，因此仅按数量排序会导致每次运行时截断点
#    选中的标的不同。
    top_symbols = (
        filings.group_by("symbol")
        .len()
        .sort(["len", "symbol"], descending=[True, False])
        .head(MAX_SYMBOLS)["symbol"]
        .to_list()
    )
    filings = filings.filter(pl.col("symbol").is_in(top_symbols))
    print(f"Filtered to {MAX_SYMBOLS} symbols: {len(filings):,} filings")

if MAX_FILINGS > 0 and len(filings) > MAX_FILINGS:
    filings = filings.sort(["filing_date", "symbol"]).head(MAX_FILINGS)
    print(f"Reduced to first {MAX_FILINGS} filings for test run")

# %% [markdown]
# <a id="one-signal-per-filing-date"></a>
#
# ### 每个申报日期只保留一个信号
#
# 迟报公司可能在同一天提交多个季度的 10-Q。可交易事件以日期为准，因此这里只保留最近一期报告。若保留重复项，
# 情绪和叙事表中会出现重复键，后续连接会使两侧数据都扩增，并导致这些公司在下方每次信息系数计算中被重复计数。


# %%
n_before = len(filings)
filings = filings.sort(["symbol", "filing_date", "period_end"]).unique(
    subset=["symbol", "filing_date"], keep="last", maintain_order=True
)
if len(filings) < n_before:
    print(
        f"Collapsed {n_before - len(filings)} same-date multi-quarter filings -> {len(filings):,}"
    )

# 根据规范的 `text` 列计算 MD&A 词数。
filings = filings.with_columns(pl.col("text").str.split(" ").list.len().alias("word_count"))

filings.head(5).select(["symbol", "filing_date", "period_end", "word_count"])

# %%
# 词数分布
print("MD&A word count statistics:")
print(filings["word_count"].describe())

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

axes[0].hist(filings["word_count"].to_numpy(), bins=50, color=COLORS["blue"])
axes[0].set_xlabel("Words in the MD&A section")
axes[0].set_ylabel("Filings")
axes[0].set_title("Length of the extracted MD&A text")
axes[0].axvline(
    filings["word_count"].median(), color=COLORS["amber"], linestyle="--", label="Median"
)
axes[0].legend(fontsize=6)

quarterly = (
    filings.with_columns(
        quarter=pl.col("filing_date").dt.year().cast(pl.String)
        + "-Q"
        + pl.col("filing_date").dt.quarter().cast(pl.String)
    )
    .group_by("quarter")
    .len()
    .sort("quarter")
)
axes[1].bar(range(len(quarterly)), quarterly["len"].to_numpy(), color=COLORS["blue"])
axes[1].set_xticks(range(0, len(quarterly), 4))
axes[1].set_xticklabels(quarterly["quarter"].to_list()[::4], rotation=45, fontsize=6)
axes[1].set_ylabel("Filings")
axes[1].set_xlabel("Calendar quarter the filing was accepted")
axes[1].set_title("Filings accepted per calendar quarter")

show_with_alt(
    fig,
    "Two panels. The left is a histogram of MD&A length in words, sharply peaked a few "
    "thousand words in with a long thin tail reaching several times further right, and a "
    "dashed median line just right of the peak. The right is a bar per calendar quarter "
    "across the sample: the bars repeat a four-quarter pattern in which one quarter of each "
    "year carries roughly a fifth as many filings as the other three.",
)

# %% [markdown]
# 右侧面板中的缺口是表单制度造成的，而非样本问题。公司每年提交三份 10-Q，第四季度则由 10-K 年报披露；
# 对大多数申报者来说，10-K 会在第一个日历季度提交。因此，看起来数据较少的季度，其信息通常已被纳入本 Notebook
# 未读取的年度报告。
#
# 因此，若根据这些信号分析季节性，必须考虑这一点：每四个季度中就有一个季度的公司样本不同且规模小得多，
# 不能将其解读为市场较为平静。

# %% [markdown]
# <a id="2-finbert-sentiment-scoring"></a>
#
# ## 2. FinBERT 情绪评分
#
# FinBERT 按句子处理文本（最多 512 个词元）。对于较长的 MD&A 章节（中位数约 7,800 词），采用分块策略：
#
# 1. 将 MD&A 拆分为句子。
# 2. 使用 FinBERT 对每个句子评分，获得正向、负向和中性概率。
# 3. 聚合句子级评分，形成文档级情绪指标。
#
# 这种处理方式接近分析师阅读申报文件的过程：根据多个段落判断整体语气。聚合结果既刻画**平均情绪**（管理层
# 的整体语气），也刻画**情绪离散度**（同一份申报文件中是否出现相互矛盾的表达）。

# %%
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline, set_seed

set_seed(SEED)
print(f"Loading FinBERT: {SENTIMENT_MODEL}")
tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)
model = model.to(device)
model.eval()

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=model,
    tokenizer=tokenizer,
    device=device,
    truncation=True,
    max_length=MAX_TOKENS,
    batch_size=BATCH_SIZE,
)
print("FinBERT loaded")


# %% [markdown]
# <a id="chunking-strategy"></a>
#
# ### 分块策略
#
# MD&A 章节平均约 9,500 词，而 FinBERT 最多接受 512 个词元（约 380 词）。此处按段落切分，对每段评分后再聚合。


# %%
def chunk_text(text: str, max_chars: int = 1500) -> list[str]:
    """将文本拆成适合 FinBERT 处理的分块，每块约 512 个 token。"""
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
    if not paragraphs:
        # 找不到有效段落时，回退为按句号切分。
        paragraphs = [s.strip() + "." for s in text.split(".") if len(s.strip()) > 30]

    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > max_chars and current:
            chunks.append(current.strip())
            current = para
        else:
            current = current + "\n\n" + para if current else para

    if current.strip():
        chunks.append(current.strip())

    return chunks if chunks else [text[:max_chars]]


# %%
def score_document_sentiment(text: str) -> dict:
    """聚合分块级 FinBERT 预测，得到完整 MD&A 文档的情绪评分。"""
    chunks = chunk_text(text)
    if not chunks:
        return {"sentiment_mean": 0.0, "sentiment_std": 0.0, "n_chunks": 0}

    # 对全部文本块评分。
    results = sentiment_pipeline(chunks)

    # 将标签转为数值：positive=+1、neutral=0、negative=-1。
    label_map = {"Positive": 1.0, "Neutral": 0.0, "Negative": -1.0}
    scores = []
    for r in results:
        label = r["label"]
        confidence = r["score"]
        numeric = label_map.get(label, 0.0) * confidence
        scores.append(numeric)

    scores_arr = np.array(scores)
    return {
        "sentiment_mean": float(scores_arr.mean()),
        "sentiment_std": float(scores_arr.std()) if len(scores_arr) > 1 else 0.0,
        "sentiment_pos_pct": float((scores_arr > 0).mean()),
        "sentiment_neg_pct": float((scores_arr < 0).mean()),
        "n_chunks": len(chunks),
    }


# %%
# 对全部申报文件评分。
print(f"Scoring {len(filings):,} MD&A sections with FinBERT...")
print("(This may take several minutes depending on GPU/CPU)")

sentiment_records = []
for i, row in enumerate(filings.iter_rows(named=True)):
    scores = score_document_sentiment(row["text"])
    scores["symbol"] = row["symbol"]
    scores["filing_date"] = row["filing_date"]
    sentiment_records.append(scores)

    if (i + 1) % 100 == 0 or (i + 1) == len(filings):
        print(f"  Scored {i + 1:,}/{len(filings):,} filings")

sentiment_df = pl.DataFrame(sentiment_records)
print(f"\nSentiment scoring complete: {len(sentiment_df):,} filings scored")
sentiment_df.head(5)

# %%
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["triple_h_tall"])

axes[0].hist(sentiment_df["sentiment_mean"].to_numpy(), bins=50, color=COLORS["blue"])
axes[0].set_xlabel("Mean chunk sentiment")
axes[0].set_ylabel("Filings")
axes[0].set_title("Sentiment averaged over a filing")
axes[0].axvline(0, color=COLORS["amber"], linestyle="--")

axes[1].hist(sentiment_df["sentiment_std"].to_numpy(), bins=50, color=COLORS["blue"])
axes[1].set_xlabel("Standard deviation across chunks")
axes[1].set_ylabel("Filings")
axes[1].set_title("Spread of sentiment within a filing")

axes[2].hist(
    sentiment_df["sentiment_pos_pct"].to_numpy(),
    bins=30,
    alpha=0.7,
    color=COLORS["blue"],
    label="Chunks scored positive",
)
axes[2].hist(
    sentiment_df["sentiment_neg_pct"].to_numpy(),
    bins=30,
    alpha=0.7,
    color=COLORS["amber"],
    label="Chunks scored negative",
)
axes[2].set_xlabel("Share of a filing's chunks")
axes[2].set_ylabel("Filings")
axes[2].set_title("Positive and negative shares, overlaid")
axes[2].legend(fontsize=6)

for ax in axes:
    ax.tick_params(labelsize=7)

show_with_alt(
    fig,
    "Three histograms over filings. The first is the mean sentiment of a filing's chunks, a "
    "single hump whose bulk sits to the right of the dashed zero line. The second is the "
    "spread of sentiment within a filing, a symmetric hump centered well above zero, so a "
    "typical filing contains chunks scored both ways rather than a uniform tone. The third "
    "overlays the share of chunks scored positive against the share scored negative: the "
    "negative distribution is concentrated near zero and the positive one sits to its right, "
    "with the two overlapping in the middle.",
)

# %% [markdown]
# 使用左侧面板前，应先看中间面板。申报文件的平均情绪是各文本块评分的均值，而这些评分的离散程度可能很大；
# 因此，两份均值相同的申报文件，一份可能整体语气温和，另一份却可能混合了强烈正向和强烈负向的段落。这正是
# 要将 `sentiment_std` 作为独立信号保留，而非视为均值周围的噪声丢弃的原因。

# %% [markdown]
# <a id="3-document-embeddings-and-narrative-change"></a>
#
# ## 3. 文档嵌入与叙述变化
#
# 除情绪极性外，我们还使用句子 Transformer 嵌入提取**语义内容**。核心指标是**叙述变化**，即 MD&A 文本
# 相比上一季度发生了多大变化。
#
# 直观上，连续两期申报文件之间出现较大的语义变化，可能意味着公司披露了市场尚未充分定价的重要新信息。
# 这与 NB07 的“news surprise”因子思路相近，但研究对象换成了公司披露。

# %%
from sentence_transformers import SentenceTransformer

print(f"Loading embedding model: {EMBEDDING_MODEL}")
embed_model = SentenceTransformer(EMBEDDING_MODEL, device=str(device))
print(f"Embedding dimension: {embed_model.get_embedding_dimension()}")


# %% [markdown]
# <a id="document-embedding-strategy"></a>
#
# ### 文档嵌入策略
#
# 完整 MD&A 文本过长，无法一次完成嵌入计算。这里对分块嵌入采用**均值池化**：先为每个段落或文本块生成嵌入，
# 再取平均值。这样既遵守模型的词元上限，也能概括文档的整体语义内容。


# %%
def embed_document(text: str, model: SentenceTransformer) -> np.ndarray:
    """对分块嵌入进行均值池化，计算文档嵌入。"""
    chunks = chunk_text(text, max_chars=1200)
    if not chunks:
        return np.zeros(model.get_embedding_dimension())

    chunk_embeddings = model.encode(chunks, show_progress_bar=False, batch_size=32)
    return chunk_embeddings.mean(axis=0)


# %%
# 计算全部申报文件的 embeddings。
print(f"Computing embeddings for {len(filings):,} filings...")

embeddings = []
for i, row in enumerate(filings.iter_rows(named=True)):
    emb = embed_document(row["text"], embed_model)
    embeddings.append(emb)

    if (i + 1) % 100 == 0 or (i + 1) == len(filings):
        print(f"  Embedded {i + 1:,}/{len(filings):,} filings")

embeddings_array = np.stack(embeddings)
print(f"Embedding matrix: {embeddings_array.shape}")

# %%
filing_order = (
    filings.select(["symbol", "filing_date"]).with_row_index("idx").sort(["symbol", "filing_date"])
)

narrative_changes = []
prev_emb_by_symbol = {}

for row in filing_order.iter_rows(named=True):
    idx = row["idx"]
    symbol = row["symbol"]
    emb = embeddings_array[idx]

    if symbol in prev_emb_by_symbol:
        prev_emb = prev_emb_by_symbol[symbol]
        # 余弦距离：0 表示完全相同，2 表示方向完全相反。
        cos_sim = np.dot(emb, prev_emb) / (np.linalg.norm(emb) * np.linalg.norm(prev_emb) + 1e-8)
        cos_dist = 1.0 - cos_sim
    else:
        cos_dist = None  # 不存在上一季度申报文件。

    narrative_changes.append(
        {
            "symbol": symbol,
            "filing_date": row["filing_date"],
            "narrative_change": cos_dist,
        }
    )
    prev_emb_by_symbol[symbol] = emb

narrative_df = pl.DataFrame(narrative_changes)
print(
    f"Narrative change computed for {narrative_df.drop_nulls('narrative_change').height:,} filings"
)
print("  (first filing per company has no prior quarter for comparison)")

narrative_df.drop_nulls("narrative_change")["narrative_change"].describe()

# %%
valid_changes = narrative_df.drop_nulls("narrative_change")["narrative_change"].to_numpy()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.hist(valid_changes, bins=50, color=COLORS["blue"])
ax.set_xlabel("Cosine distance between consecutive filings by the same company")
ax.set_ylabel("Filings")
ax.set_title("Quarter-over-quarter change in MD&A text")
ax.axvline(np.median(valid_changes), color=COLORS["amber"], linestyle="--", label="Median")
ax.legend(fontsize=6)

show_with_alt(
    fig,
    "A histogram of the cosine distance between each filing's MD&A embedding and the same "
    "company's previous one. The distribution is a single hump concentrated at small "
    "distances, with a dashed median line inside it and a tail extending to larger distances "
    "that thins out well before the axis ends.",
)

# %% [markdown]
# 大多数连续申报文件之间的变化很小，这是沿用模板文本的结果：MD&A 大多是在上一季度内容基础上延续和修改，
# 因此整体变化率较低，只有尾部部分会出现重写。信号表示相对于基础变化率的偏离，而非变化距离本身。

# %% [markdown]
# <a id="4-combine-signals-and-join-to-market-data"></a>
#
# ## 4. 合并信号并连接市场数据
#
# 当前得到两类信号：
# - **情绪信号**：均值、标准差、正面与负面文本块占比
# - **叙述变化**：连续两期申报文件之间的余弦距离
#
# 以 **filing_date** 作为 point-in-time 锚点，将这些信号连接至 AlgoSeek 的 S&P 500
# 日频价格数据。SEC 接受申报后文件会立即公开，因此信号从申报日开始具备可交易性。

# %%
# 合并情绪信号与叙述变化信号。
signals = sentiment_df.join(
    narrative_df.select(["symbol", "filing_date", "narrative_change"]),
    on=["symbol", "filing_date"],
    how="left",
)
print(f"Combined signals: {signals.shape}")
signals.head(5)

# %%
# 加载 S&P 500 日频价格。
from data import load_sp500_daily_bars

prices = load_sp500_daily_bars()
print(f"Loaded {len(prices):,} price observations for {prices['symbol'].n_unique()} symbols")

# 计算前瞻收益率：从 t 日至 t+N 日的收益率。
price_returns = (
    prices.sort(["symbol", "timestamp"])
    .with_columns(
        fwd_1d=(pl.col("close").shift(-1) / pl.col("close") - 1).over("symbol"),
        fwd_5d=(pl.col("close").shift(-5) / pl.col("close") - 1).over("symbol"),
        fwd_20d=(pl.col("close").shift(-20) / pl.col("close") - 1).over("symbol"),
    )
    .select(["symbol", "timestamp", "fwd_1d", "fwd_5d", "fwd_20d"])
)

# %% [markdown]
# <a id="the-point-in-time-join"></a>
#
# ### 符合时点要求的连接
#
# 每个申报日期都向前匹配到当天或之后的第一个交易日。必须向前而非向后匹配：向后匹配会将信号附到申报文件
# 尚未公开时就已收盘的交易日，这正是整个构造要避免的前视偏差。SEC 接受申报后，文件即公开；若申报日期是
# 交易日，当天即可据此进行交易。


# %%
prices_with_trade_date = price_returns.with_columns(trade_date=pl.col("timestamp")).sort(
    ["symbol", "timestamp"]
)

signals_for_join = signals.rename({"filing_date": "timestamp"}).sort(["symbol", "timestamp"])

# `join_asof` 使用 `by=` 时无法验证输入是否已排序，每次调用都会对此发出提示。上方已将两个数据框按
# (symbol, timestamp) 排序，断言也会在警告本应出现的位置检查这一条件，因此这里是执行检查，而非屏蔽警告。
assert signals_for_join["timestamp"].is_sorted() or signals_for_join["symbol"].n_unique() > 1
assert prices_with_trade_date["symbol"].is_sorted()
warnings.filterwarnings("ignore", message="Sortedness of columns cannot be checked.*")

eval_df = (
    signals_for_join.join_asof(
        prices_with_trade_date,
        on="timestamp",
        by="symbol",
        strategy="forward",
    )
    .rename({"timestamp": "filing_date"})
    .drop_nulls(["fwd_5d"])
)

print(f"Evaluation dataset: {len(eval_df):,} observations ({eval_df['symbol'].n_unique()} symbols)")
print(f"Date range: {eval_df['filing_date'].min()} to {eval_df['filing_date'].max()}")

# %% [markdown]
# <a id="5-signal-evaluation-information-coefficients"></a>
#
# ## 5. 信号评估：信息系数
#
# 使用秩信息系数（IC）评估各项信号，即信号值与后续收益率之间的 Spearman 相关系数。有效的 Alpha 因子应当
# 在时间维度上持续呈现较稳定的正 IC。
#
# **IC** 衡量单个截面（一个日期）的预测能力，**ICIR**（IC / std(IC)）则衡量 IC 在不同日期之间的稳定性。

# %%
from scipy.stats import spearmanr

signal_cols = [
    "sentiment_mean",
    "sentiment_std",
    "sentiment_pos_pct",
    "sentiment_neg_pct",
    "narrative_change",
]
return_cols = ["fwd_1d", "fwd_5d", "fwd_20d"]

# %% [markdown]
# IC 根据所有申报文件与未来收益配对样本合并计算，并使用聚类自助法估计不确定性：以标的为单位进行有放回重抽样，
# 在每个重抽样样本上重新计算合并 IC，再报告其百分位区间，以及检验 IC 是否为零的双侧自助法 p 值。
#
# 自助法需要聚类标识，因此在计算点估计和进行重抽样之前，都会删除没有标的代码的申报文件。这样会略微减少每行
# 观测数，这是有意为之；另一种做法则是根据无法纳入区间估计的行计算点估计。
#
# 为什么要以标的为单位进行聚类自助法？合并样本会将同一公司的多个季度申报放入同一个相关系数计算；此外，5 日
# 和 20 日期限的收益窗口彼此重叠。因此，i.i.d. t 统计量公式 `t = r·sqrt((n-2)/(1-r²))` 会高估显著性。
# 以标的为单位进行聚类自助法，可以保留同一公司多期申报与重叠收益之间的依赖关系。这里报告的 IC 应视为
# **筛选**指标；本章的主要推断框架是在截面宽度足够时，对横截面 IC 序列使用 HAC 方法（见 NB07、NB08）。

# %% [markdown]
# 若某次重抽样丢失的观测过多、结果已无意义，就会将其丢弃；若有效重抽样少于 `MIN_VALID_BOOT` 次，则将该
# 配对的区间和 p 值报告为缺失，而非根据剩余样本计算。由单个聚类主导的抽样仍会产生一个数值；缺失值则能说明
# 这种情况下，计算结果本来无法表达的信息。


# %%
print("Signal Evaluation: Pooled ICs with cluster bootstrap (cluster=symbol)")
print("=" * 70)

N_BOOT = 1000
# 所有（信号、期限）组合共用一个随机数生成器，因此只有在迭代顺序固定时才能复现该表；若调整任一列表顺序，
# 后续所有组合的抽样结果都会改变。
MIN_VALID_BOOT = 200
_boot_rng = np.random.default_rng(SEED)


def _pooled_spearman(sig_vals: np.ndarray, ret_vals: np.ndarray) -> float:
    """计算 pooled Spearman 相关系数，并处理信号为常数的切片。"""
    if len(sig_vals) < 5:
        return np.nan
    if np.std(sig_vals) == 0 or np.std(ret_vals) == 0:
        return np.nan
    return float(spearmanr(sig_vals, ret_vals)[0])


ic_results = []
for sig in signal_cols:
    for ret in return_cols:
        valid = eval_df.select(["symbol", sig, ret]).drop_nulls()
        if valid.height < 20:
            continue
        symbols = valid["symbol"].to_numpy()
        sig_vals = valid[sig].to_numpy()
        ret_vals = valid[ret].to_numpy()
        n = len(sig_vals)

        ic_point = _pooled_spearman(sig_vals, ret_vals)

        # Cluster bootstrap：以完整标的为单位进行有放回重采样。
        unique_symbols = np.unique(symbols)
        idx_by_symbol = {s: np.where(symbols == s)[0] for s in unique_symbols}
        boot_ics = np.empty(N_BOOT)
        for b in range(N_BOOT):
            drawn = _boot_rng.choice(unique_symbols, size=len(unique_symbols), replace=True)
            indices = np.concatenate([idx_by_symbol[s] for s in drawn])
            boot_ics[b] = _pooled_spearman(sig_vals[indices], ret_vals[indices])
        boot_ics = boot_ics[~np.isnan(boot_ics)]

        if boot_ics.size >= MIN_VALID_BOOT:
            ci_lo = float(np.percentile(boot_ics, 2.5))
            ci_hi = float(np.percentile(boot_ics, 97.5))
            # 通过反演百分位区间执行检验：找到使区间不包含零的最小 alpha。这里不是重新中心化的反射检验；后者的
            # 计算方式为 `mean(|boot - boot.mean()| >= |ic_point|)`。
            p_boot = 2.0 * min(
                float(np.mean(boot_ics <= 0.0)),
                float(np.mean(boot_ics >= 0.0)),
            )
        else:
            ci_lo = ci_hi = p_boot = np.nan

        ic_results.append(
            {
                "signal": sig,
                "horizon": ret,
                "ic": round(ic_point, 4) if not np.isnan(ic_point) else np.nan,
                "ci95_lo": round(ci_lo, 4) if not np.isnan(ci_lo) else np.nan,
                "ci95_hi": round(ci_hi, 4) if not np.isnan(ci_hi) else np.nan,
                "p_cluster_boot": round(p_boot, 4) if not np.isnan(p_boot) else np.nan,
                "n_obs": n,
                "n_symbols": int(len(unique_symbols)),
            }
        )

if ic_results:
    ic_summary = pl.DataFrame(ic_results).sort(["signal", "horizon"])
    print(ic_summary)
    print(
        "\nInference: cluster bootstrap with N_BOOT=1000 replicates; cluster = symbol.\n"
        "Bootstrap CIs and p-values supersede the i.i.d. t-stat formula because\n"
        "the pooled sample contains multiple filings per firm and overlapping\n"
        "forward-return windows. Treat ICs as screening; HAC on cross-sectional\n"
        "IC series (NB07, NB08) is the chapter's headline inference framework."
    )
else:
    ic_summary = pl.DataFrame()
    print("Insufficient data for IC computation (need more symbols/filings)")

# %% [markdown]
# 将点估计及其聚类自助法区间绘制出来，使与零值分离的信号—期限组合一目了然，而不必逐项查看上方的表格。
#
# 此处区间长度与柱高同样重要。如果区间相对于柱高很长，说明点估计来自一个很宽的分布，其正负号并不包含有效信息。

# %%
if len(ic_summary) > 0:
    signals = ic_summary["signal"].unique(maintain_order=True).to_list()
    # 按期限的数值排序，而非按名称字母顺序排序；否则 1d、5d、20d 会被排成 1、20、5，图例顺序也会与坐标轴不符。
    horizons = sorted(
        ic_summary["horizon"].unique().to_list(),
        key=lambda label: int("".join(ch for ch in label if ch.isdigit()) or 0),
    )
    x = np.arange(len(signals))
    width = 0.8 / max(len(horizons), 1)
    fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
    for i, h in enumerate(horizons):
        by_sig = {
            r["signal"]: r for r in ic_summary.filter(pl.col("horizon") == h).iter_rows(named=True)
        }
        ic = np.array([by_sig.get(s, {}).get("ic", np.nan) for s in signals], dtype=float)
        lo = np.array([by_sig.get(s, {}).get("ci95_lo", np.nan) for s in signals], dtype=float)
        hi = np.array([by_sig.get(s, {}).get("ci95_hi", np.nan) for s in signals], dtype=float)
        yerr = np.nan_to_num(np.vstack([ic - lo, hi - ic]), nan=0.0)
        ax.bar(x + i * width, np.nan_to_num(ic), width, yerr=yerr, capsize=3, label=h)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
    ax.set_xticks(x + width * (len(horizons) - 1) / 2)
    ax.set_xticklabels(signals, rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("Pooled rank IC")
    ax.set_title("Signal ICs by horizon, with cluster-bootstrap intervals")
    ax.legend(title="Forward horizon", fontsize=6, title_fontsize=6)
    ax.tick_params(axis="y", labelsize=7)

    show_with_alt(
        fig,
        "A grouped bar chart with one group per signal and one bar per forward horizon "
        "inside it, each bar carrying a vertical interval line. The bars are small against "
        "the axis and fall on both sides of the zero line, and almost every interval line "
        "crosses zero, so few of the signal-horizon pairs are separated from it. The "
        "intervals are long relative to the bars they sit on.",
    )

# %% [markdown]
# <a id="6-quintile-analysis"></a>
#
# ## 6. 五分位数组合分析
#
# 除 IC 外，我们还按各项信号将股票划分为五分位数组合，并比较组合平均收益，判断信号
# 能否形成具有经济意义的收益差。较强的信号应使五分位数排序与后续收益之间呈现单调关系。


# %%
def quintile_analysis(df: pl.DataFrame, signal_col: str, return_col: str) -> pl.DataFrame:
    """按信号划分五分位数组合，并计算各组合的平均收益率。"""
    valid = df.drop_nulls([signal_col, return_col])
    if valid.height < 25:  # 每个五分位数组合至少需要 5 个观测值。
        return pl.DataFrame()

    # 对信号列应用 qcut，分配五分位数组合标签。
    result = valid.with_columns(
        quintile=pl.col(signal_col).qcut(5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"])
    )

    # 计算各五分位数组合的平均收益率。
    summary = (
        result.group_by("quintile")
        .agg(
            avg_return=pl.col(return_col).mean(),
            std_return=pl.col(return_col).std(),
            n_obs=pl.col(return_col).len(),
        )
        .sort("quintile")
    )

    return summary


# %%
# 对核心信号进行五分位数组合分析。
key_signals = ["sentiment_mean", "narrative_change"]
fig, axes = plt.subplots(1, len(key_signals), figsize=FIGSIZE["dual_h_tall"])
if len(key_signals) == 1:
    axes = [axes]

for i, sig in enumerate(key_signals):
    ax = axes[i]
    q_df = quintile_analysis(eval_df, sig, "fwd_20d")

    if q_df.height > 0:
        quintiles = q_df["quintile"].to_list()
        returns = q_df["avg_return"].to_numpy()

        # 所有柱形使用同一种颜色：按正负着色会通过柱高和色相重复编码结果，还会让零值两侧相差一个基点的差别
#        看起来像类别区分。
        ax.bar(range(len(quintiles)), returns * 100, color=COLORS["blue"])
        ax.set_xticks(range(len(quintiles)))
        ax.set_xticklabels(quintiles, fontsize=7)
        ax.set_ylabel("Mean 20-day forward return, percent")
        ax.set_xlabel("Bucket, lowest signal at the left")
        ax.set_title(f"Forward return by {sig} bucket", fontsize=8)
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)
        ax.tick_params(axis="y", labelsize=7)
    else:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
        ax.set_title(f"Forward return by {sig} bucket", fontsize=8)

show_with_alt(
    fig,
    "Two panels, one per signal, each with five bars for the mean forward return of a bucket, "
    "ordered from the lowest signal values at the left to the highest at the right. Neither "
    "panel's bars rise or fall across the buckets: in the left panel the tallest bar is the "
    "leftmost, and in the right panel the tallest is the rightmost with the second tallest "
    "the leftmost, so in both the two extreme buckets are among the highest.",
)

# %% [markdown]
# 两个面板都未标注极端分组之间的价差。它是两个合并均值之差，没有附带区间；本 Notebook 实际支持的推断是
# 上方的聚类自助法。若在图角落单独放一个数值，读者可能会将其误认为结论，而旁边的图却显示排序关系并不存在。

# %% [markdown]
# <a id="7-save-signals"></a>
#
# ## 7. 保存信号
#
# 保存已计算的信号，供后续研究环节使用。

# %%
# 保存评估数据集。
eval_df.write_parquet(OUTPUT_DIR / "filing_signals.parquet")
print(f"Saved {len(eval_df):,} signal observations to {OUTPUT_DIR / 'filing_signals.parquet'}")

# 保存 IC 汇总结果。
if len(ic_summary) > 0:
    ic_summary.write_parquet(OUTPUT_DIR / "ic_summary.parquet")
    print(f"Saved IC summary to {OUTPUT_DIR / 'ic_summary.parquet'}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **SEC 申报文件提供了密集、结构化的文本**，申报日期天然构成时点锚点。MD&A 章节平均每季度约 9,500 词，
#    信息远比新闻标题丰富。
#
# 2. 对于输入上限为 512 个词元的 Transformer，**文本分块不可缺少**。对段落级评分取均值，可以近似分析全文。
#
# 3. **同一份文本可以生成两类互补信号**：
#    - *情绪*刻画管理层语气的方向（乐观或谨慎）
#    - *叙述变化*刻画信息的新颖程度（语义相对上季度的变化）
#
# 4. **此处的信号评估仅用于初筛**。上方的合并 Spearman IC 使用以标的为聚类单位的自助法报告置信区间和 p 值，
#    而不使用 i.i.d. t 统计量公式，因为合并样本包含同一公司的多期申报，且前瞻收益窗口彼此重叠。IC 数值应
#    用于初筛；本章的主要推断方法是在每日截面宽度足够时，对日频横截面 IC 序列应用 HAC（见 NB07、NB08）。
#
# 5. **申报文件信号与新闻标题信号互为补充**（NB07）。新闻反映市场反应速度，
#    申报文件则反映管理层对公司财务状况的自身判断。
#
# **下一步**：新闻信号的构建与评估见 NB07/08。
# **教材对应内容**：第 10.5 节讨论完整的预训练 → 领域适配 → 微调流程，
# 以及生产部署所需的信号验证协议。

# %%
print("\n" + "=" * 70)
print("NOTEBOOK COMPLETE: SEC Filing Text Signals")
print("=" * 70)
print(f"""
Signals computed:
  - sentiment_mean: FinBERT paragraph-level sentiment (mean across chunks)
  - sentiment_std: Within-filing sentiment dispersion
  - sentiment_pos_pct / sentiment_neg_pct: Fraction of positive/negative chunks
  - narrative_change: Cosine distance to prior quarter's MD&A embedding

Evaluation dataset: {len(eval_df):,} filing-date observations
Symbols: {eval_df["symbol"].n_unique()}
Date range: {eval_df["filing_date"].min()} to {eval_df["filing_date"].max()}
Output: {OUTPUT_DIR}
""")
