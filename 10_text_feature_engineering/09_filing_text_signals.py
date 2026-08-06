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
# # SEC 申报信号：从 10-Q 文本构建 Alpha 因子
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应章节**：实务工作流与信号验证协议见第 10.5 节
#
# > **建议使用 GPU**：本 notebook 会对数千段 MD&A 文本运行 FinBERT 和
# > sentence-transformer 推理，不涉及训练。使用 GPU 时，默认设置
# > `MAX_SYMBOLS=50` 约需 5 分钟；CPU 通常慢 5–10 倍。GPU 运行命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/09_filing_text_signals.py
# > ```
#
#
# ## 研究目的
#
# 本 notebook 演示如何从 SEC 10-Q 申报文件中构建 Alpha 因子。与基于新闻标题的信号
# （NB07）不同，公司申报文件提供密集、结构化的文本，其中包含管理层对财务状况的判断。
# 我们从 MD&A 章节提取两类互补信号：
#
# 1. 通过 FinBERT 提取的**情绪信号**（管理层措辞的方向性倾向）
# 2. 通过 sentence-transformer embeddings 提取的**语义变化信号**（叙述相对上季度的变化）
#
# 申报日期提供了自然的 point-in-time（PIT）锚点：信号在 SEC 接受申报时才可获得，
# 而不是在财季结束时就已知。
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# - 批量加载并探索 SEC 10-Q 的 MD&A 文本
# - 对公司长文本应用 FinBERT 情绪评分
# - 使用 sentence-transformers 计算文档 embeddings
# - 根据连续申报文件的 embeddings 构建“叙述变化”信号
# - 按照 point-in-time 原则将文本信号与市场数据连接
# - 使用 IC、ICIR 和五分位数组合分析评估信号质量
#
# ## 前置知识与数据
# - 本章第 10.5 节（Alpha 因子评估、point-in-time 连接）。
# - 由 `data/equities/fundamentals/filings_download.py` 生成的 SEC 10-Q MD&A 面板数据。
#
# ## 相关 Notebooks
# - `04_bert_finetuning.py` / `06_finbert_cross_dataset.py`：FinBERT 模型细节。
# - `07_news_return_signals.py`：将同类工作流应用于新闻标题，而非申报文件。

# %%
"""SEC 申报文本信号：基于 FinBERT 情绪与 embedding 的 Alpha 因子。"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
# 生产环境默认值（0 表示全部标的；完整数据集包含 477 家公司、6,770 份申报文件）。
# FinBERT 按申报文件顺序评分，因此运行时间随文件数量线性增长。
# GPU 上处理 50 个标的（约 750 份申报文件）约需 5 分钟；设为 0 可处理完整数据集。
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
# ## 1. 加载 SEC 10-Q MD&A 数据
#
# MD&A（Management's Discussion and Analysis，管理层讨论与分析）是季度申报文件中
# 信息含量较高的叙述性章节。与变化缓慢、模板化程度较高的 Risk Factors 不同，
# MD&A 讨论当季经营表现以及管理层的前瞻判断。
#
# 数据来自本项目的 SEC EDGAR 下载脚本
# (`data/equities/fundamentals/filings_download.py --form 10-Q --universe sp500`),
# 该脚本从 2017–2021 年 S&P 500 成分公司的 10-Q 文件中提取 MD&A 章节。

# %%
from data import load_sp500_10q_mda

filings = load_sp500_10q_mda()

print(f"Loaded {len(filings):,} MD&A sections from {filings['symbol'].n_unique()} companies")
print(f"Date range: {filings['filing_date'].min()} to {filings['filing_date'].max()}")

if MAX_SYMBOLS > 0:
    top_symbols = (
        filings.group_by("symbol")
        .len()
        .sort("len", descending=True)
        .head(MAX_SYMBOLS)["symbol"]
        .to_list()
    )
    filings = filings.filter(pl.col("symbol").is_in(top_symbols))
    print(f"Filtered to {MAX_SYMBOLS} symbols: {len(filings):,} filings")

if MAX_FILINGS > 0 and len(filings) > MAX_FILINGS:
    filings = filings.sort(["filing_date", "symbol"]).head(MAX_FILINGS)
    print(f"Reduced to first {MAX_FILINGS} filings for test run")

# 根据标准 `text` 列计算 MD&A 词数。
filings = filings.with_columns(pl.col("text").str.split(" ").list.len().alias("word_count"))

filings.head(5).select(["symbol", "filing_date", "period_end", "word_count"])

# %%
# 词数分布
print("MD&A word count statistics:")
print(filings["word_count"].describe())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(filings["word_count"].to_numpy(), bins=50, edgecolor="white")
axes[0].set_xlabel("Word Count")
axes[0].set_ylabel("Frequency")
axes[0].set_title("MD&A Length Distribution")
axes[0].axvline(filings["word_count"].median(), color="red", linestyle="--", label="Median")
axes[0].legend()

# 每季度申报文件数量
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
axes[1].bar(range(len(quarterly)), quarterly["len"].to_numpy())
axes[1].set_xticks(range(0, len(quarterly), 4))
axes[1].set_xticklabels(quarterly["quarter"].to_list()[::4], rotation=45)
axes[1].set_ylabel("Filings")
axes[1].set_title("Filings per Quarter")

fig.tight_layout()
fig.show()

# %% [markdown]
# ## 2. FinBERT 情绪评分
#
# FinBERT 以句子为基本单位处理文本，最多接收 512 个 token。对于篇幅较长的 MD&A
# （中位数约 6,000 词），这里采用分块策略：
#
# 1. 将 MD&A 拆分为句子
# 2. 使用 FinBERT 对每个句子评分，得到 positive、negative、neutral 概率
# 3. 聚合句子评分，形成文档级情绪指标
#
# 这种处理方式接近分析师阅读申报文件的过程：从多个段落中判断整体语气。
# 聚合结果同时刻画**平均情绪**（管理层整体语气）与**情绪离散度**
# （同一份申报文件内部是否出现相互矛盾的表达）。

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
# ### 分块策略
#
# MD&A 平均约 6,000 词，而 FinBERT 只能接收 512 个 token（约 380 词）。
# 因此先按段落分块并逐块评分，再将结果聚合。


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
# 情绪指标分布
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(sentiment_df["sentiment_mean"].to_numpy(), bins=50, edgecolor="white")
axes[0].set_xlabel("Mean Sentiment Score")
axes[0].set_ylabel("Frequency")
axes[0].set_title("MD&A Sentiment Distribution")
axes[0].axvline(0, color="red", linestyle="--", alpha=0.5)

axes[1].hist(sentiment_df["sentiment_std"].to_numpy(), bins=50, edgecolor="white")
axes[1].set_xlabel("Sentiment Std Dev")
axes[1].set_title("Within-Filing Sentiment Dispersion")

axes[2].hist(
    sentiment_df["sentiment_pos_pct"].to_numpy(),
    bins=30,
    edgecolor="white",
    alpha=0.7,
    label="Positive %",
)
axes[2].hist(
    sentiment_df["sentiment_neg_pct"].to_numpy(),
    bins=30,
    edgecolor="white",
    alpha=0.7,
    label="Negative %",
)
axes[2].set_xlabel("Fraction of Chunks")
axes[2].set_title("Positive vs Negative Chunk Fractions")
axes[2].legend()

fig.tight_layout()
fig.show()

# %% [markdown]
# ## 3. 文档 Embeddings 与叙述变化
#
# 除情绪极性外，我们还使用 sentence-transformer embeddings 提取**语义内容**。
# 核心指标是**叙述变化**，即 MD&A 文本相对上一季度发生了多大变化。
#
# 直观上，连续两期申报文件之间出现较大的语义变化，可能意味着公司披露了尚未被市场
# 充分定价的重要新信息。这与 NB07 的“新闻意外”因子思路相近，但研究对象换成了公司披露。

# %%
from sentence_transformers import SentenceTransformer

print(f"Loading embedding model: {EMBEDDING_MODEL}")
embed_model = SentenceTransformer(EMBEDDING_MODEL, device=str(device))
print(f"Embedding dimension: {embed_model.get_sentence_embedding_dimension()}")


# %% [markdown]
# ### 文档 Embedding 策略
#
# 完整 MD&A 文本过长，无法一次完成 embedding。这里对分块 embeddings 采用
# **均值池化**：先对每个段落或文本块生成 embedding，再取平均值。这样既遵守模型的
# token 上限，也能概括文档的整体语义内容。


# %%
def embed_document(text: str, model: SentenceTransformer) -> np.ndarray:
    """对分块 embeddings 进行均值池化，计算文档 embedding。"""
    chunks = chunk_text(text, max_chars=1200)
    if not chunks:
        return np.zeros(model.get_sentence_embedding_dimension())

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
# 计算叙述的环比变化（余弦距离）。
# 对每份申报文件，将其 embedding 与同一公司上一季度的申报文件比较。

# 按标的和申报日期排序。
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
# 叙述变化的分布
valid_changes = narrative_df.drop_nulls("narrative_change")["narrative_change"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(valid_changes, bins=50, edgecolor="white")
ax.set_xlabel("Cosine Distance (Quarter-over-Quarter)")
ax.set_ylabel("Frequency")
ax.set_title("MD&A Narrative Change Distribution")
ax.axvline(
    np.median(valid_changes),
    color="red",
    linestyle="--",
    label=f"Median: {np.median(valid_changes):.3f}",
)
ax.legend()
fig.tight_layout()
fig.show()

# %% [markdown]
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

# %%
# 使用 asof join 将信号连接至价格数据。
# 将每个 filing_date 匹配到该日期当天或之后的首个交易日。
# 这一处理符合 PIT 原则：信号只在申报文件被接受后才可获得。

# 为价格数据增加 trade_date 列，以记录实际匹配的交易日。
prices_with_trade_date = price_returns.with_columns(trade_date=pl.col("timestamp")).sort(
    ["symbol", "timestamp"]
)

# 准备信号数据：将 filing_date 重命名为 timestamp，作为 asof join 的连接键。
signals_for_join = signals.rename({"filing_date": "timestamp"}).sort(["symbol", "timestamp"])

# Asof join：为每个信号日期查找不早于该日的最近价格日期。
# `strategy="forward"` 表示匹配信号日当天或之后的首个交易日。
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
# ## 5. 信号评估：Information Coefficient
#
# 使用秩 Information Coefficient（IC）评估各项信号，即信号值与后续收益率之间的
# Spearman 相关系数。有效的 Alpha 因子应当在时间维度上表现出较稳定的正 IC。
#
# **IC** 衡量单个截面（一个日期）的预测能力，**ICIR**（IC / std(IC)）则衡量
# IC 在不同日期之间的稳定性。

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
# 我们基于全部“申报文件—前瞻收益率”样本对计算 pooled Spearman IC，并为每个 pooled IC
# 配套进行 **cluster bootstrap** 推断：以标的为整体、进行有放回重采样，在每次 bootstrap
# 重复中重新计算 pooled IC，最后报告 95% 百分位区间，以及原假设 IC=0 的双侧 bootstrap
# p-value。cluster bootstrap 要求 cluster id 非空，因此在计算点估计与 bootstrap 之前，
# 会从 `eval_df` 中剔除 `symbol` 为空的申报记录。相较于此前只对信号列执行 `drop_nulls`，
# 这会使每行的 `n_obs` 略有减少，属于有意设计。
#
# 为什么按标的执行 cluster bootstrap？pooled 样本把同一公司的多期季度申报纳入同一个
# 相关系数，且 5 日和 20 日前瞻收益率存在窗口重叠。因此，i.i.d. t 统计量公式
# `t = r·sqrt((n-2)/(1-r²))` 会高估显著性。按标的进行 cluster bootstrap 可以保留
# 同一公司不同申报期之间，以及重叠收益率之间的依赖关系。这里的主要 IC 结果应视为
# **初筛指标**；本章的主要推断框架是在截面宽度足够时，对逐日截面 IC 序列应用 HAC
# （见 NB07、NB08）。

# %%
# 计算 pooled IC，并执行 cluster-bootstrap 推断（cluster = symbol）。
print("Signal Evaluation: Pooled ICs with cluster bootstrap (cluster=symbol)")
print("=" * 70)

N_BOOT = 1000
# 所有“信号—收益期限”迭代共享同一个随机数生成器。因此，结果表的可复现性取决于
# `signal_cols` × `return_cols` 的迭代顺序；任意一个列表重排后，后续样本对都会得到
# 不同的 bootstrap 抽样。如果剔除 NaN 后，有效重复次数少于 N_BOOT 中规定的
# MIN_VALID_BOOT，则不报告百分位区间和 p-value（记为 NaN），避免退化抽样产生的
# 不稳定估计进入结果表。例如，某次抽样可能由单一 cluster 主导。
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
            # 通过百分位法检验反演计算双侧 bootstrap p-value：寻找使
            # (1-α) bootstrap 置信区间不再包含 0 的最小 α。
            # 这不是围绕 0 重新中心化的反射检验；如需后者，可改用
            # `mean(|boot - boot.mean()| >= |ic_point|)`。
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
    print("Insufficient data for IC computation (need more symbols/filings)")
    ic_summary = pl.DataFrame()

# %% [markdown]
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
fig, axes = plt.subplots(1, len(key_signals), figsize=(6 * len(key_signals), 5))
if len(key_signals) == 1:
    axes = [axes]

for i, sig in enumerate(key_signals):
    ax = axes[i]
    q_df = quintile_analysis(eval_df, sig, "fwd_20d")

    if q_df.height > 0:
        quintiles = q_df["quintile"].to_list()
        returns = q_df["avg_return"].to_numpy()
        colors = ["#d32f2f" if r < 0 else "#2e7d32" for r in returns]

        ax.bar(range(len(quintiles)), returns * 100, color=colors, edgecolor="white")
        ax.set_xticks(range(len(quintiles)))
        ax.set_xticklabels(quintiles)
        ax.set_ylabel("Average 20-day Return (%)")
        ax.set_title(f"{sig}: Quintile Returns")
        ax.axhline(0, color="black", linewidth=0.5)

        # 多空收益差
        if len(returns) >= 2:
            spread = returns[-1] - returns[0]
            ax.text(
                0.95,
                0.95,
                f"Q5-Q1: {spread * 100:.2f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=10,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )
    else:
        ax.text(0.5, 0.5, "Insufficient data", transform=ax.transAxes, ha="center")
        ax.set_title(f"{sig}: Quintile Returns")

fig.tight_layout()
fig.show()

# %% [markdown]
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
# ## 主要结论
#
# 1. **SEC 申报文件提供密集、结构化的文本**，申报日期可以直接作为 PIT 锚点。
#    每季度 MD&A 平均约 6,000 词，信息密度远高于新闻标题。
#
# 2. 对于存在 512-token 上限的 transformer 模型，**文本分块不可缺少**。
#    对段落级评分取均值，可以近似完成全文分析。
#
# 3. **同一份文本可以生成两类互补信号**：
#    - *情绪*刻画管理层语气的方向（乐观或谨慎）
#    - *叙述变化*刻画信息的新颖程度（语义相对上季度的变化）
#
# 4. **这里的信号评估定位为初筛**。上述 pooled Spearman IC 使用
#    cluster bootstrap（cluster=symbol）报告置信区间和 p-value，而不采用 i.i.d.
#    t 统计量公式，因为 pooled 样本包含同一公司的多期申报文件，前瞻收益率窗口也存在
#    重叠。应将 IC 数值用于初筛；本章的主要推断方法是对逐日截面 IC 序列应用 HAC
#    （NB07、NB08），其前提是每个日期具备足够的截面宽度。
#
# 5. **申报文件信号与新闻标题信号互为补充**（NB07）。新闻反映市场反应速度，
#    申报文件则反映管理层对公司财务状况的自身判断。
#
# **下一步**：新闻信号的构建与评估见 NB07/08。
# **教材对应内容**：第 10.5 节讨论完整的 pre-train → adapt → fine-tune 流程，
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
