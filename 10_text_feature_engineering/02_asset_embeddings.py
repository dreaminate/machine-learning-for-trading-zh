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
# # 资产嵌入：将 Word2Vec 应用于投资组合
#
# **第 10 章：文本特征工程**
# **对应小节**：分布假设与 Word2Vec 见第 10.2 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 notebook 使用尚不支持 Python 3.14 的 `gensim`。
# > 运行命令如下：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/02_asset_embeddings.py
# > ```
#
# ## 目的
# 本 notebook 展示如何把 NLP 的基础嵌入方法 Word2Vec 从文本扩展到金融资产。正如
# 出现在相似上下文中的词具有相近含义，出现在相似投资组合中的股票也可能具有共同的
# 基本特征。
#
# 在机构 13F 持仓数据上训练 Word2Vec，并作如下映射：
# - **投资组合**视为句子，即有序词序列
# - **股票**视为词，即句子中的 token
# - **头寸排序**视为词序，即股票按持仓规模排序
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 将 Word2Vec（Skip-gram）应用于非文本数据
# - 根据机构持仓构造“投资组合句子”
# - 使用 gensim Word2Vec 训练资产嵌入
# - 使用嵌入距离寻找经济特征相近的股票
# - 理解 NLP 与量化金融之间的方法联系
#
# ## 学术基础
# - **Gabaix, Koijen, Richmond & Yogo (2025)** "Asset Embeddings"
#   NBER WP 33651。论文提出投资组合持仓包含“资产定价所需的全部相关信息”，并在机构
#   持仓数据上演示 Word2Vec、BERT 与推荐系统。
#
# ## 前置内容
# - 本章第 10.2 节：分布假设与 Word2Vec
# - `01_word2vec_training.py`：文本上的 Skip-gram 机制
# - `data/equities/positioning/13f/bulk/2024Q3/` 下的 2024Q3 13F 批量持仓面板；
#   可通过 `data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3` 下载

# %%
"""资产嵌入：将 Word2Vec 应用于投资组合，并从机构 13F 持仓训练股票嵌入。"""

import json
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec
from sklearn.manifold import TSNE

from data import load_13f_stock_features
from utils.config import ML4T_DATA_PATH
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
SEED = 42
MAX_INSTITUTIONS = 500  # 从 2024Q3 批量申报中按持仓数量选取前 K 家机构
QUARTER = "2024Q3"

# %%
# 可复现性：统一设置 Python random、NumPy 及已安装 Torch 的随机种子
set_global_seeds(SEED)

CONFIG = {
    "random_seed": SEED,
    "embedding_dim": 100,
    "window_size": 5,
    "min_count": 5,
    "sg": 1,  # Skip-gram
    "epochs": 10,
    "workers": 1,  # 单 worker 保证可复现；多线程 Word2Vec 不确定
    "benchmark": {
        "position_ranges": [(2, 10), (10, 50), (50, 200)],
        "samples_per_range": 25,
        "bootstrap_iterations": 1000,
    },
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)


# %% [markdown]
# ## 核心思想：把投资组合视为句子
#
# 在 NLP 中，Word2Vec 学习“相似上下文中的词具有相近含义”。**Skip-gram** 的目标是
# 根据目标词预测上下文词。
#
# Gabaix 等（2025）将这一思路应用于投资组合：
#
# | NLP 领域 | 金融领域 |
# |----------|----------|
# | 句子 | 投资组合，股票按权重排序 |
# | 词 | 股票 |
# | 上下文窗口 | 邻近头寸，即权重相近 |
# | 语义相近 | 投资特征相近 |
#
# **核心思路**：投资者会对特征相近的股票配置相近权重。如果 AAPL 与 MSFT 经常在
# 科技主题组合中分别位列第二、第三大持仓，两者应具有相似嵌入。

# %% [markdown]
# ## 加载并准备持仓数据
#
# 管理规模超过 1 亿美元的机构投资者必须每季度向 SEC 提交 13F-HR 披露。这里使用
# 2024Q3 批量申报窗口，并按持仓数量选择最大的 500 家机构。该规模既能为 Word2Vec
# 提供有意义的共现信号，也能控制训练成本。

# %%
bulk_path = (
    ML4T_DATA_PATH
    / "equities"
    / "positioning"
    / "13f"
    / "bulk"
    / QUARTER
    / "institutional_holdings.parquet"
)
print(f"Loading 13F bulk holdings from {bulk_path.relative_to(ML4T_DATA_PATH)}...")
holdings_full = pl.read_parquet(bulk_path)
print(
    f"Loaded: {holdings_full.height:,} holdings across {holdings_full['cik'].n_unique():,} institutions"
)

# 按持仓数量选取前 K 家机构，更偏向分散化基金；这类投资组合能提供更丰富的共现信号
institution_sizes = holdings_full.group_by("cik").len().sort("len", descending=True)
selected_ciks = institution_sizes.head(MAX_INSTITUTIONS)["cik"].to_list()
holdings = holdings_full.filter(pl.col("cik").is_in(selected_ciks))

print(
    f"Selected top-{MAX_INSTITUTIONS:,} institutions: {holdings.height:,} holdings, "
    f"{holdings['cusip'].n_unique():,} unique stocks"
)

stock_features = load_13f_stock_features()
cusip_to_name = dict(zip(stock_features["cusip"], stock_features["issuer_name"], strict=False))
# 对于规范 stock_features 文件中不存在的股票，从批量持仓 issuer 列补充名称
for cusip, name in zip(holdings["cusip"].to_list(), holdings["issuer"].to_list(), strict=False):
    if cusip and cusip not in cusip_to_name and name:
        cusip_to_name[cusip] = name
print(f"Stocks with name metadata: {len(cusip_to_name):,}")

# %%
# 按申报持仓总市值排名的主要机构
holdings.group_by("company_name").agg(
    pl.col("value_thousands").sum().alias("total_value_kusd"),
    pl.col("cusip").n_unique().alias("n_positions"),
).sort("total_value_kusd", descending=True).head(10)

# %% [markdown]
# ## 构造投资组合句子
#
# 按照 Gabaix 等（2025）的方法，将每个投资组合转换为“句子”：
# 1. 按机构 CIK 对持仓分组
# 2. 对每家机构的股票按持仓市值降序排列
# 3. 排序后的股票 ID 列表构成一个“句子”
#
# 这样可以保留核心关系：投资组合权重相近，即在句子中的“位置”相近的股票，应具有
# 相似嵌入。

# %%
# 每家机构构造一个投资组合句子。单个 CIK 在一个季度内可能提交多份 13F-HR，包括修订
# 申报与多个子公司申报；对每个 (cik, cusip) 只保留申报市值最大的头寸，再按市值降序
# 排列
portfolio_positions = (
    holdings.group_by(["cik", "cusip"])
    .agg(pl.col("value_thousands").max())
    .sort(["cik", "value_thousands"], descending=[False, True])
)

portfolio_sentences = portfolio_positions.group_by("cik", maintain_order=True).agg(
    pl.col("cusip").alias("stocks")
)

sentences = portfolio_sentences["stocks"].to_list()
sentence_lengths = [len(s) for s in sentences]

print(f"Number of portfolios (institutions): {len(sentences):,}")
print(f"Total stock-position pairs:        {sum(sentence_lengths):,}")
print(
    f"Portfolio size — min / median / max: {min(sentence_lengths)} / "
    f"{int(np.median(sentence_lengths))} / {max(sentence_lengths)}"
)

# %%
# 以可读形式预览首个投资组合的前 10 大持仓
preview_cik = portfolio_sentences["cik"][0]
preview_name = holdings.filter(pl.col("cik") == preview_cik)["company_name"].first()
preview_rows = [
    {"position": i + 1, "cusip": cusip, "issuer": cusip_to_name.get(cusip, "Unknown")[:40]}
    for i, cusip in enumerate(sentences[0][:10])
]
print(f"\nPreview portfolio: {preview_name} (CIK {preview_cik}) — top-10 positions")
pl.DataFrame(preview_rows)

# %% [markdown]
# ## 在投资组合上训练 Word2Vec
#
# 按照论文方法，使用 gensim Word2Vec 的 **Skip-gram** 架构（sg=1）。
#
# 关键参数：
# - `vector_size=100`：嵌入维度
# - `window=5`：上下文窗口，即目标位置前后 5 个头寸
# - `sg=1`：Skip-gram，根据目标词预测上下文
# - `min_count=5`：只保留至少出现在 5 个投资组合中的股票

# %%
# 训练 Word2Vec
print("Training Word2Vec on portfolio sentences...")

EMBEDDING_DIM = CONFIG["embedding_dim"]
WINDOW_SIZE = CONFIG["window_size"]
MIN_COUNT = CONFIG["min_count"]

model = Word2Vec(
    sentences=sentences,
    vector_size=EMBEDDING_DIM,
    window=WINDOW_SIZE,
    min_count=MIN_COUNT,
    sg=CONFIG["sg"],  # Skip-gram
    workers=CONFIG["workers"],
    epochs=CONFIG["epochs"],
    seed=SEED,
)

print(f"Vocabulary size (stocks): {len(model.wv):,}")
print(f"Embedding dimension: {model.wv.vector_size}")

# 统计 vocabulary 内各股票的持有广度，供下游名称检索消歧，并为 t-SNE 图选取持有最
# 广泛的股票
occurrence_counts: dict[str, int] = {c: 0 for c in model.wv.key_to_index}
for sentence in sentences:
    for cusip in sentence:
        if cusip in occurrence_counts:
            occurrence_counts[cusip] += 1

# %% [markdown]
# ## Skip-gram 为什么适用于投资组合
#
# Skip-gram 通过根据目标词预测上下文词来学习嵌入。对于投资组合：
#
# **训练示例**：如果 Berkshire 按头寸规模依次持有 [AAPL, AMEX, KO, BAC, OXY]，
# 并遮蔽第三个位置 KO，则根据上下文预测 KO，即第二个位置 AMEX 与第四个位置 BAC。
#
# **结果**：在多个投资组合中出现在相似位置的股票得到相似嵌入，因为它们具有机构
# 投资者重视的共同投资特征。
#
# Gabaix 等（2025）指出，按照投资组合理论，投资者会对资产嵌入相似的资产配置相近的
# 投资组合权重。

# %% [markdown]
# ## 寻找相似股票
#
# 学习得到嵌入后，可以寻找嵌入空间中距离最近的股票，即机构投资者采用相似方式配置的
# 股票。


# %%
import re


def neighbours_frame(query: str, top_k: int = 10) -> pl.DataFrame:
    """返回 `query` 的前 k 个嵌入邻居；query 可为 CUSIP 或完整词名称匹配。"""
    if query in model.wv:
        cusip = query
    else:
        # 对发行人名称进行完整词匹配，避免 PINEAPPLE 错误匹配 APPLE
        pattern = re.compile(rf"\b{re.escape(query.upper())}\b")
        matching = [c for c, n in cusip_to_name.items() if n and pattern.search(n.upper())]
        if not matching:
            return pl.DataFrame(
                {
                    "probe": [query],
                    "rank": [0],
                    "cusip": [None],
                    "issuer": ["<not found>"],
                    "similarity": [None],
                }
            )
        # 优先选择 vocabulary 内持有广度最大的匹配项，即持有最广泛的股票
        in_vocab = [c for c in matching if c in model.wv]
        if in_vocab:
            in_vocab.sort(key=lambda c: -occurrence_counts.get(c, 0))
            cusip = in_vocab[0]
        else:
            cusip = matching[0]
    if cusip not in model.wv:
        return pl.DataFrame(
            {
                "probe": [query],
                "rank": [0],
                "cusip": [cusip],
                "issuer": ["<below min_count>"],
                "similarity": [None],
            }
        )
    label = f"{cusip_to_name.get(cusip, 'Unknown')} ({cusip})"
    rows = []
    for rank, (sim_cusip, similarity) in enumerate(
        model.wv.most_similar(cusip, topn=top_k), start=1
    ):
        rows.append(
            {
                "probe": label,
                "rank": rank,
                "cusip": sim_cusip,
                "issuer": cusip_to_name.get(sim_cusip, "Unknown")[:40],
                "similarity": float(similarity),
            }
        )
    return pl.DataFrame(rows)


# %%
neighbour_tables = {
    query: neighbours_frame(query, top_k=8)
    for query in ["APPLE", "MICROSOFT", "COCA COLA", "JPMORGAN"]
}

# 合并为一张展示表
pl.concat(neighbour_tables.values())

# %% [markdown]
# ## 资产嵌入可视化
#
# 使用 t-SNE 将 100 维嵌入投影到二维。聚集在一起的股票具有相似的机构持股模式。

# %%
# 获取全部嵌入
all_cusips = list(model.wv.key_to_index.keys())
all_embeddings = np.array([model.wv[c] for c in all_cusips])
print(f"Visualizing {len(all_cusips):,} stock embeddings...")

# 按前面计算的出现次数选取前 500 只股票
top_cusips = sorted(occurrence_counts.keys(), key=lambda c: occurrence_counts[c], reverse=True)[
    :500
]
# 使用 O(1) 的字典查找代替 O(n) 的 list.index()，提高效率
cusip_to_idx = {c: i for i, c in enumerate(all_cusips)}
top_indices = [cusip_to_idx[c] for c in top_cusips]
subset_embeddings = all_embeddings[top_indices]
subset_cusips = [all_cusips[i] for i in top_indices]

print(f"Selected {len(subset_cusips)} most widely-held stocks for visualization")

# %%
# t-SNE 投影
print("Running t-SNE dimensionality reduction...")
tsne = TSNE(n_components=2, perplexity=30, random_state=SEED, max_iter=1000)
embeddings_2d = tsne.fit_transform(subset_embeddings)

# %%
# 可视化
fig, ax = plt.subplots(figsize=(12, 10))

# 绘制全部点
ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], alpha=0.5, s=20, c="#64748b")

# 突出显示易识别的股票
highlight_keywords = [
    "APPLE",
    "MICROSOFT",
    "NVIDIA",
    "AMAZON",
    "GOOGLE",
    "META",
    "TESLA",
    "BERKSHIRE",
    "JPMORGAN",
    "EXXON",
]
highlighted = [
    (i, cusip_to_name.get(c, ""))
    for i, c in enumerate(subset_cusips)
    if cusip_to_name.get(c, "")
    and any(kw in cusip_to_name.get(c, "").upper() for kw in highlight_keywords)
]
# 按二维纵坐标从上到下排列标签，再通过引导线向右展开，避免标签堆叠在高亮簇附近
highlighted.sort(key=lambda t: -embeddings_2d[t[0], 1])
x_max = embeddings_2d[:, 0].max()
y_min, y_max = embeddings_2d[:, 1].min(), embeddings_2d[:, 1].max()
n_h = max(len(highlighted), 1)
for slot, (i, name) in enumerate(highlighted):
    x_pt, y_pt = embeddings_2d[i, 0], embeddings_2d[i, 1]
    ax.scatter(x_pt, y_pt, s=100, c="#ef4444", zorder=5)
    short_name = name[:20] + "..." if len(name) > 20 else name
    label_x = x_max + 0.10 * (x_max - embeddings_2d[:, 0].min())
    label_y = y_max - slot * (y_max - y_min) / max(n_h - 1, 1)
    ax.annotate(
        short_name,
        xy=(x_pt, y_pt),
        xytext=(label_x, label_y),
        fontsize=9,
        alpha=0.9,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color="#ef4444", lw=0.6, alpha=0.6),
    )

ax.set_xlabel("t-SNE Dimension 1")
ax.set_ylabel("t-SNE Dimension 2")
ax.set_title(
    "Asset Embeddings from Word2Vec on Portfolios\n"
    "(Stocks with similar institutional ownership cluster together)"
)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 受管理投资组合基准：遮蔽资产预测
#
# 这是 Gabaix 等（2025）的核心经验检验。基准问题是：**嵌入能否预测哪只股票属于某个
# 投资组合？**
#
# 方法：
# 1. 对每个测试投资组合遮蔽一个头寸，例如第五大持仓
# 2. 使用周围上下文预测被遮蔽的股票
# 3. 报告 accuracy@k：真实股票是否出现在前 k 个预测中
#
# 该任务直接检验 Word2Vec 假设：出现在相似投资组合位置的股票应具有相似嵌入。

# %%
# 受管理投资组合基准简介
print("=" * 70)
print("MANAGED PORTFOLIO BENCHMARK: Masked Asset Prediction")
print("=" * 70)

# %% [markdown]
# ### 预测被遮蔽资产
# 给定一个遮蔽单项头寸的投资组合，使用周围上下文预测隐藏股票。


# %%
def predict_masked_asset(portfolio: list, mask_position: int, model, window: int = 5) -> list:
    """
    使用周围头寸的上下文预测被遮蔽资产。

    参数：
        portfolio：按持仓市值排序的 CUSIP 列表
        mask_position：待遮蔽头寸索引，从 0 开始
        model：训练完成的 Word2Vec 模型
        window：上下文窗口长度

    返回：
        排名最高的预测 (cusip, score) 元组列表
    """
    if mask_position >= len(portfolio):
        return []

    # 获取上下文窗口，即被遮蔽头寸附近的位置
    start = max(0, mask_position - window)
    end = min(len(portfolio), mask_position + window + 1)

    context = []
    for i in range(start, end):
        if i != mask_position and portfolio[i] in model.wv:
            context.append(portfolio[i])

    if not context:
        return []

    # 使用上下文预测：对上下文嵌入取平均并寻找相似项
    try:
        predictions = model.wv.most_similar(positive=context, topn=100)
        return predictions
    except KeyError:
        return []


# %% [markdown]
# ### HitRecord 与基准评估
# 记录逐样本预测结果并聚合基准指标。


# %%
@dataclass
class HitRecord:
    """单次遮蔽资产预测结果记录。"""

    bucket: str  # 头寸区间标签
    hit1: int  # rank <= 1 时为 1，否则为 0
    hit5: int  # rank <= 5 时为 1，否则为 0
    hit10: int  # rank <= 10 时为 1，否则为 0
    rr: float  # 倒数排名；找到时为 1/rank，否则为 0


# %% [markdown]
# ### 运行基准评估
# 跨投资组合抽样遮蔽头寸，并计算准确率指标。


# %%
def evaluate_benchmark(
    portfolios: list,
    model,
    position_ranges: list = [(2, 10), (10, 50), (50, 200)],
    samples_per_range: int = 100,
) -> tuple[dict, list[HitRecord]]:
    """
    使用稳健抽样运行遮蔽资产预测基准。

    由于投资组合数量较少、每个组合的股票较多，因此从每个组合抽取多个遮蔽头寸，
    以提高统计功效。

    参数：
        portfolios：投资组合句子列表
        model：训练完成的 Word2Vec 模型
        position_ranges：定义待测试头寸区间的 (start, end) 元组列表
        samples_per_range：每个区间抽取的遮蔽头寸数量

    返回：
        (aggregate_metrics_dict, list_of_hit_records) 元组
        - aggregate_metrics：按头寸区间汇总准确率指标的字典
        - hit_records：逐样本结果，用于正确计算 Bootstrap 置信区间
    """
    # 收集逐样本命中记录，供规范 Bootstrap 使用
    hit_records: list[HitRecord] = []

    np.random.seed(SEED)

    for portfolio in portfolios:
        for start, end in position_ranges:
            label = f"pos_{start + 1}-{end}"

            # 获取该区间内的有效头寸
            valid_positions = [
                i for i in range(start, min(end, len(portfolio))) if portfolio[i] in model.wv
            ]

            if not valid_positions:
                continue

            # 抽取待测试头寸
            n_samples = min(samples_per_range, len(valid_positions))
            test_positions = np.random.choice(valid_positions, n_samples, replace=False)

            for mask_pos in test_positions:
                true_asset = portfolio[mask_pos]

                predictions = predict_masked_asset(portfolio, mask_pos, model)
                if not predictions:
                    continue

                # 查找真实资产的排名
                pred_cusips = [p[0] for p in predictions]
                if true_asset in pred_cusips:
                    rank = pred_cusips.index(true_asset) + 1
                    hit_records.append(
                        HitRecord(
                            bucket=label,
                            hit1=int(rank <= 1),
                            hit5=int(rank <= 5),
                            hit10=int(rank <= 10),
                            rr=1.0 / rank,
                        )
                    )
                else:
                    hit_records.append(HitRecord(bucket=label, hit1=0, hit5=0, hit10=0, rr=0.0))

    # 根据原始记录聚合指标
    results = {}
    for start, end in position_ranges:
        label = f"pos_{start + 1}-{end}"
        bucket_records = [r for r in hit_records if r.bucket == label]
        n = len(bucket_records)
        if n > 0:
            results[label] = {
                "hits@1": sum(r.hit1 for r in bucket_records) / n,
                "hits@5": sum(r.hit5 for r in bucket_records) / n,
                "hits@10": sum(r.hit10 for r in bucket_records) / n,
                "mrr": sum(r.rr for r in bucket_records) / n,
                "total": n,
            }
        else:
            results[label] = {"hits@1": 0, "hits@5": 0, "hits@10": 0, "mrr": 0, "total": 0}

    return results, hit_records


# %%
# 运行基准
SAMPLES_PER_RANGE = CONFIG["benchmark"]["samples_per_range"]
POSITION_RANGES = CONFIG["benchmark"]["position_ranges"]
print("\nRunning masked asset prediction benchmark...")
print(f"Testing position ranges {POSITION_RANGES}")
print(f"Sampling {SAMPLES_PER_RANGE} positions per range from each portfolio.\n")

benchmark_results, hit_records = evaluate_benchmark(
    sentences,
    model,
    position_ranges=POSITION_RANGES,
    samples_per_range=SAMPLES_PER_RANGE,
)

# 展示结果
benchmark_table = pl.DataFrame(
    [
        {
            "position_range": label,
            "hits_at_1": metrics["hits@1"],
            "hits_at_5": metrics["hits@5"],
            "hits_at_10": metrics["hits@10"],
            "mrr": metrics["mrr"],
            "n": metrics["total"],
        }
        for label, metrics in benchmark_results.items()
    ]
)
benchmark_table

# %%
# 与随机基准比较，并计算 Bootstrap 置信区间
print("\n" + "=" * 70)
print("COMPARISON TO RANDOM BASELINE (with Bootstrap CI)")
print("=" * 70)

vocab_size = len(model.wv)
random_hits1 = 1 / vocab_size
random_hits5 = 5 / vocab_size
random_hits10 = 10 / vocab_size

print(f"\nVocabulary size: {vocab_size:,} stocks")
print("\nRandom baseline (analytical):")
print(f"  Hits@1:  {random_hits1:.4%} (= 1/{vocab_size:,})")
print(f"  Hits@5:  {random_hits5:.4%} (= 5/{vocab_size:,})")
print(f"  Hits@10: {random_hits10:.4%} (= 10/{vocab_size:,})")


# %% [markdown]
# ### Bootstrap 置信区间
# 使用逐样本原始命中记录计算基准指标的置信区间。


# %%
def bootstrap_metrics(
    hit_records: list[HitRecord], n_iterations: int = 1000, confidence: float = 0.95
) -> dict:
    """
    计算基准指标的 Bootstrap 置信区间。

    使用逐样本原始命中记录估计不确定性，从而保留真实抽样分布，而不是根据聚合比例
    反推分布。

    参数：
        hit_records：包含逐样本结果的 HitRecord 列表
        n_iterations：Bootstrap 抽样次数
        confidence：置信水平，默认为 95%

    返回：
        包含各头寸区间均值与置信区间的字典
    """
    alpha = (1 - confidence) / 2

    # 按区间对记录分组
    buckets = {}
    for record in hit_records:
        if record.bucket not in buckets:
            buckets[record.bucket] = []
        buckets[record.bucket].append(record)

    bootstrap_stats = {}
    for label, records in buckets.items():
        if not records:
            continue

        # 提取原始 hit5 指标，即真实逐样本结果
        hits5_indicators = np.array([r.hit5 for r in records])
        n = len(hits5_indicators)

        # 对原始指标进行 Bootstrap 重抽样
        boot_means = []
        for _ in range(n_iterations):
            sample_idx = np.random.choice(n, size=n, replace=True)
            boot_means.append(np.mean(hits5_indicators[sample_idx]))

        # 计算百分位置信区间
        lower = np.percentile(boot_means, alpha * 100)
        upper = np.percentile(boot_means, (1 - alpha) * 100)

        bootstrap_stats[label] = {
            "mean": np.mean(hits5_indicators),
            "ci_lower": lower,
            "ci_upper": upper,
            "n": n,
        }

    return bootstrap_stats


print(
    f"\nBootstrap confidence intervals ({CONFIG['benchmark']['bootstrap_iterations']} iterations):"
)
boot_stats = bootstrap_metrics(
    hit_records, n_iterations=CONFIG["benchmark"]["bootstrap_iterations"]
)

for label, stats in boot_stats.items():
    print(
        f"  {label}: Hits@5 = {stats['mean']:.1%} "
        f"[95% CI: {stats['ci_lower']:.1%} - {stats['ci_upper']:.1%}] "
        f"(n={stats['n']})"
    )

# 计算相对于随机基准的提升倍数
avg_hits5 = np.mean([m["hits@5"] for m in benchmark_results.values() if m["total"] > 0])
improvement = avg_hits5 / random_hits5

# 提升倍数的置信区间
avg_ci_lower = np.mean([s["ci_lower"] for s in boot_stats.values()])
avg_ci_upper = np.mean([s["ci_upper"] for s in boot_stats.values()])
improvement_lower = avg_ci_lower / random_hits5
improvement_upper = avg_ci_upper / random_hits5

print("\nSUMMARY")
print(f"  Word2Vec Hits@5 (avg over position buckets): {avg_hits5:.1%}")
print(f"  Random baseline Hits@5:                      {random_hits5:.4%}")
print(
    f"  Improvement over random: {improvement:.0f}x [95% CI: {improvement_lower:.0f}x – {improvement_upper:.0f}x]"
)

# %%
# 基准结果可视化
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 左图：各头寸区间的准确率
labels = list(benchmark_results.keys())
hits5 = [m["hits@5"] for m in benchmark_results.values()]
hits10 = [m["hits@10"] for m in benchmark_results.values()]

ax = axes[0]
x = np.arange(len(labels))
width = 0.35
ax.bar(x - width / 2, hits5, width, label="Hits@5", color="#3b82f6")
ax.bar(x + width / 2, hits10, width, label="Hits@10", color="#10b981")
ax.axhline(y=random_hits5, color="red", linestyle="--", label=f"Random@5 ({random_hits5:.2%})")
ax.set_xlabel("Position Range")
ax.set_ylabel("Accuracy")
ax.set_title("Masked Asset Prediction Accuracy")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15)
ax.legend()
ax.set_ylim(0, max(max(hits10), 0.01) * 1.3)

# 右图：各头寸区间的 MRR
mrrs = [m["mrr"] for m in benchmark_results.values()]
ax = axes[1]
ax.bar(x, mrrs, color="#8b5cf6")
ax.set_xlabel("Position Range")
ax.set_ylabel("Mean Reciprocal Rank")
ax.set_title("Mean Reciprocal Rank by Position")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15)

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 基准结果解释
#
# - **Hits@k**：真实被遮蔽股票出现在周围上下文前 k 个最近邻中的比例
# - **MRR**：真实股票倒数排名的均值，上界为 1
#
# 需要结合上表重点检查两种模式：
#
# 1. 头寸区间效应：最大持仓等高位头寸在不同基金之间更一致，因此上下文更有预测力；
#    低位头寸噪声更大，Hits@k 通常下降
# 2. 相对于解析随机基准（`5 / vocab_size`）的提升：即使只使用单季度、500 个投资组合
#    训练 Word2Vec，结果也应比随机基准高一至两个数量级，并明显落在 Bootstrap
#    置信区间之外
#
# 这与 Gabaix 等（2025）用于比较 Word2Vec、BERT 与推荐系统嵌入的遮蔽资产基准相同。

# %% [markdown]
# ## 与论文的对应关系
#
# Gabaix 等（2025）比较三种嵌入方法：
#
# 1. **推荐系统（RS）**：对投资者—资产持仓矩阵执行 PCA
# 2. **Word2Vec**：在投资组合句子上运行 Skip-gram，即本节方法
# 3. **BERT**：使用 attention 的 Transformer，生成上下文化嵌入
#
# 论文的主要结论：
# - **4 维嵌入解释超过 50% 的估值差异**，而传统特征约为 15%
# - Word2Vec 在**受管理投资组合基准**，即遮蔽资产预测上表现突出
# - OpenAI/Cohere 的文本嵌入表现**较弱**，说明投资组合数据包含公司描述无法提供的信息
#
# 本实现演示 Word2Vec 方法，说明 NLP 方法如何直接迁移到金融数据。

# %% [markdown]
# ## 应用
#
# 资产嵌入支持以下实际应用：
#
# ### 1. 股票替代
# 当约束使原股票无法交易时，寻找替代股票。
#
# ### 2. 投资组合分散化
# 衡量真实分散程度：嵌入空间中距离较远的头寸，比距离相近的头寸更加分散。
#
# ### 3. 拥挤度识别
# 跟踪嵌入变化；向密集区域移动的股票可能面临拥挤交易带来的压力。
#
# ### 4. 风险建模
# 嵌入相似度能够刻画收益率协方差中不可见的关系。

# %%
# 演示：投资组合分散化分析
print("\nPortfolio Diversification Analysis")
print("=" * 50)

# 随机选取 5 只持有广泛的股票
sample_cusips = np.random.choice(subset_cusips[:100], size=5, replace=False)
sample_names = [cusip_to_name.get(c, "Unknown")[:25] for c in sample_cusips]

print("Sample portfolio:")
for name in sample_names:
    print(f"  - {name}")

# 计算两两相似度
sims = []
for i, c1 in enumerate(sample_cusips):
    for c2 in sample_cusips[i + 1 :]:
        sims.append(model.wv.similarity(c1, c2))

print(f"\nAverage pairwise similarity: {np.mean(sims):.3f}")
print("(Lower = more diversified in terms of institutional ownership patterns)")

# %% [markdown]
# ## 要点
#
# 1. **Word2Vec 不只适用于文本**：可将投资组合视为句子，将股票视为词。
#
# 2. **Skip-gram 从头寸排序中学习**：在投资组合中按权重处于相似位置的股票得到相似嵌入。
#
# 3. **Gabaix 等（2025）将持仓视为资产定价的充分信息**。本 notebook 不复现该证明，
#    而是实现论文中的一种嵌入方法，即在投资组合句子上运行 Skip-gram，并在约 500 个
#    组合的单季度 13F 快照上复现遮蔽资产基准规程。本 notebook 自身得到的指标只有上方
#    打印的 Hits@k、MRR、Bootstrap 置信区间与相对随机基准的提升倍数。
#
# 4. **论文报告的比较，本节未测量**：Gabaix 等（2025）报告 4 维嵌入可解释超过 50% 的
#    估值差异，而传统特征约为 15%；同一基准上，OpenAI/Cohere 的纯文本嵌入弱于根据
#    投资组合得到的嵌入。这些数字来自论文，不是本 notebook 的基准运行结果；完整比较
#    需查阅原论文。
#
# 5. **实际应用**：股票替代、分散化、拥挤度识别和增强风险模型。

# %%
# 将模型与结果保存到输出目录
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "asset_embeddings"
output_dir.mkdir(parents=True, exist_ok=True)
model_path = output_dir / "asset_word2vec.model"
model.save(str(model_path))
print(f"\nModel saved to: {model_path}")

# %%
# 用于可复现性验证的 JSON 产物
results_artifact = {
    "config": CONFIG,
    "data_summary": {
        "portfolios": len(sentences),
        "vocabulary_size": len(model.wv),
        "embedding_dim": EMBEDDING_DIM,
        "min_count": MIN_COUNT,
    },
    "benchmark_results": {
        label: {
            "hits_at_5": m["hits@5"],
            "hits_at_10": m["hits@10"],
            "mrr": m["mrr"],
            "n_samples": m["total"],
        }
        for label, m in benchmark_results.items()
    },
    "random_baseline": {
        "hits_at_5": random_hits5,
        "hits_at_10": random_hits10,
        "vocab_size": vocab_size,
    },
    "bootstrap_ci": {
        label: {
            "mean": stats["mean"],
            "ci_lower_95": stats["ci_lower"],
            "ci_upper_95": stats["ci_upper"],
            "n": stats["n"],
        }
        for label, stats in boot_stats.items()
    },
    "improvement_over_random": {
        "point_estimate": improvement,
        "ci_lower_95": improvement_lower,
        "ci_upper_95": improvement_upper,
    },
}

# %%
json_file = output_dir / "results.json"
with open(json_file, "w") as f:
    json.dump(results_artifact, f, indent=2)

# %%
# Markdown 摘要
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# Asset Embeddings Results\n\n")
    f.write("## Method\n")
    f.write("- Word2Vec (skip-gram) trained on portfolio sentences\n")
    f.write("- Portfolios = sentences, stocks = words, position order = word order\n")
    f.write(f"- Random seed: {SEED}\n\n")
    f.write("## Data Summary\n")
    f.write(f"- Portfolios (institutions): {len(sentences):,}\n")
    f.write(f"- Vocabulary (stocks): {len(model.wv):,}\n")
    f.write(f"- Embedding dimension: {EMBEDDING_DIM}\n")
    f.write(f"- Context window: {WINDOW_SIZE}\n")
    f.write(f"- Min count (stock must appear in N portfolios): {MIN_COUNT}\n\n")
    f.write("## Managed Portfolio Benchmark\n")
    f.write("Masked asset prediction (paper's key test for Word2Vec):\n\n")
    f.write("| Position Range | Hits@5 | 95% CI | Hits@10 | MRR | N |\n")
    f.write("|----------------|--------|--------|---------|-----|---|\n")
    for label, m in benchmark_results.items():
        ci = boot_stats.get(label, {})
        ci_str = f"[{ci.get('ci_lower', 0):.1%}-{ci.get('ci_upper', 0):.1%}]" if ci else "N/A"
        f.write(
            f"| {label} | {m['hits@5']:.1%} | {ci_str} | {m['hits@10']:.1%} | {m['mrr']:.3f} | {m['total']} |\n"
        )
    f.write("\n### Random Baseline Comparison\n")
    f.write(f"- Vocabulary size: {vocab_size:,} stocks\n")
    f.write(f"- Random Hits@5: {random_hits5:.4%} (= 5/{vocab_size:,})\n")
    f.write(
        f"- **Improvement over random: {improvement:.0f}x** [95% CI: {improvement_lower:.0f}x - {improvement_upper:.0f}x]\n\n"
    )
    f.write("## Key Insight\n")
    f.write("Word2Vec on portfolio data learns stock representations that capture\n")
    f.write("institutional investor behavior. The masked asset prediction benchmark\n")
    f.write("demonstrates the method's practical utility for portfolio construction.\n\n")
    f.write("Reference: Gabaix et al. (2025).\n")

print("Results saved to:")
print(f"  - {results_file}")
print(f"  - {json_file}")
