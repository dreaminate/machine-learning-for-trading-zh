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
# <a id="asset-embeddings-word2vec-applied-to-portfolios"></a>
#
# # 资产嵌入：将 Word2Vec 应用于投资组合
#
# **第 10 章：文本特征工程**
# **对应小节**：分布假设与 Word2Vec 见第 10.2 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 Notebook 使用 `gensim`，该程序库无法在本仓库其他部分所用的 Python 版本上构建。请使用：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/02_asset_embeddings.py
# > ```
#
# <a id="purpose"></a>
#
# ## 用途
# 本 Notebook 展示了基础 NLP 嵌入方法 Word2Vec 如何从文本扩展到金融资产。正如出现在相似语境中的词语含义
# 相近，出现在相似投资组合中的股票也可能具有共同的基本特征。
#
# 我们使用机构 13F 持仓数据训练 Word2Vec，并将以下对象进行对应：
# - **投资组合**视为句子（按顺序排列的词语序列）
# - **股票**视为词语（句子中的词元）
# - **持仓排序**视为词语顺序（按持仓规模排列股票）
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 Notebook 后，你将能够：
# - 将 Word2Vec（Skip-gram）应用于非文本数据。
# - 根据机构持仓构造“投资组合句子”。
# - 使用 gensim Word2Vec 训练资产嵌入。
# - 根据嵌入距离寻找具有经济相似性的股票。
# - 理解 NLP 与量化金融之间的联系。
#
# <a id="academic-foundation"></a>
#
# ## 学术依据
# - **Gabaix、Koijen、Richmond 和 Yogo（2025）**《Asset Embeddings》，NBER 工作论文 33651。论文提出，
#   投资组合持仓包含“资产定价所需的全部相关信息”，并在机构持仓数据上演示 Word2Vec、BERT 和推荐系统。
#
# <a id="prerequisites"></a>
#
# ## 前置内容
# - 本章第 10.2 节：分布假设与 Word2Vec
# - `01_word2vec_training.py`：文本上的 Skip-gram 机制
# - `data/equities/positioning/13f/bulk/2024Q3/` 下的 2024Q3 13F 批量持仓面板；
#   可通过 `data/equities/positioning/13f_download.py --mode bulk --quarters 2024Q3` 下载

# %%
"""资产嵌入：将 Word2Vec 应用于投资组合，使用机构 13F 持仓数据训练股票嵌入。"""

import json
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec

from data import load_13f_stock_features
from utils.config import ML4T_DATA_PATH
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# gensim 使用较旧的 NumPy ABI 构建 Cython 扩展，并通过 scipy 已弃用的路径导入。两类提示都发生在导入时，
# 且与下方的计算无关；其他提示仍会正常显示。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
SEED = 42
MAX_INSTITUTIONS = 500  # 从 2024Q3 批量申报中按持仓数量选取前 K 家机构
QUARTER = "2024Q3"

# %%
# 可复现性：Python random、NumPy 和（若已安装）Torch 使用同一随机种子来源。
set_global_seeds(SEED)

CONFIG = {
    "random_seed": SEED,
    "embedding_dim": 100,
    "window_size": 5,
    "min_count": 5,
    "sg": 1,  # Skip-gram
    "epochs": 10,
    "workers": 1,  # 单个工作线程保证可复现；多线程 Word2Vec 的结果不确定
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
# <a id="the-core-insight-portfolios-as-sentences"></a>
#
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
# <a id="load-and-prepare-holdings-data"></a>
#
# ## 加载并准备持仓数据
#
# 管理资产超过 1 亿美元的机构投资者必须向 SEC 提交季度 13F-HR 披露文件。此处使用 2024 年第三季度的批量
# 申报数据，并按持仓数量选出规模最大的 500 家机构：投资组合数量足以为 Word2Vec 提供有意义的共同出现信号，
# 同时仍能控制训练成本。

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

# 按持仓数量选出前 K 家机构；这会优先选择投资组合更多元的机构，从而获得更丰富的共同出现信号。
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
# <a id="create-portfolio-sentences"></a>
#
# ## 构造投资组合句子
#
# 按照 Gabaix 等（2025）的方法，将每个投资组合转换为“句子”：
# 1. 按机构 CIK 对持仓分组
# 2. 对每家机构的股票按持仓市值降序排列
# 3. 排序后的股票 ID 列表构成一个“句子”
#
# 这样可以保留核心关系：投资组合权重相近，即在句子中的“位置”相近的股票，应具有
# 相似嵌入。

# %% [markdown]
# 每家机构对应一个句子，去重步骤不可省略。单个申报者可能在同一季度提交多份 13F-HR 文件，例如修订申报或
# 不同子公司的申报；因此同一只股票可能在同一个 `cik` 下重复出现。若保留这些重复记录，一只股票就会在自身
# 句子中与自己相邻，模型也会据此学到它与自身共同出现。排序前，先按每对标的保留报告持仓金额的最大值，即可
# 去除这些重复项。


# %%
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
    f"Portfolio size - min / median / max: {min(sentence_lengths)} / "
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
print(f"\nPreview portfolio: {preview_name} (CIK {preview_cik}) - top-10 positions")
pl.DataFrame(preview_rows)

# %% [markdown]
# <a id="train-word2vec-on-portfolios"></a>
#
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

# 各词汇表内股票的持有广度；下游用于区分名称搜索结果，并为 t-SNE 图选取持有最广泛的股票。
occurrence_counts: dict[str, int] = {c: 0 for c in model.wv.key_to_index}
for sentence in sentences:
    for cusip in sentence:
        if cusip in occurrence_counts:
            occurrence_counts[cusip] += 1

# %% [markdown]
# <a id="why-skip-gram-works-for-portfolios"></a>
#
# ## Skip-gram 为什么适用于投资组合
#
# Skip-gram 通过根据目标词预测上下文词来学习嵌入。对于投资组合：
#
# **训练示例**：如果 Berkshire 按头寸规模依次持有 [AAPL, AMEX, KO, BAC, OXY]，
# 并遮蔽第三个位置 KO，则根据上下文预测 KO，即第二个位置 AMEX 与第四个位置 BAC。
#
# **结果**：如果股票在许多投资组合中都出现在相似位置，就会获得相似嵌入，意味着它们具有机构投资者看重的
# 共同投资特征。
#
# Gabaix 等（2025）指出，按照投资组合理论，投资者会对资产嵌入相似的资产配置相近的
# 投资组合权重。

# %% [markdown]
# <a id="finding-similar-stocks"></a>
#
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
# 在发行人名称中进行整词匹配，避免搜索 "APPLE" 时匹配到 PINEAPPLE。
# 先将标点归一化为空格，使 "COCA COLA" 这样的空格查询也能匹配带连字符的发行人名称（如 "COCA-COLA CO"）；
# 同时保留 `\b` 边界检查。
        pattern = re.compile(rf"\b{re.escape(query.upper())}\b")

        def _norm(name: str) -> str:
            return re.sub(r"[^A-Z0-9]+", " ", name.upper())

        matching = [c for c, n in cusip_to_name.items() if n and pattern.search(_norm(n))]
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
# <a id="visualizing-asset-embeddings"></a>
#
# ## 资产嵌入可视化
#
# 使用 t-SNE 将 100 维嵌入投影到二维。聚在一起的股票具有相似的机构持仓模式。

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

# %% [markdown]
# <a id="measuring-the-claim-rather-than-projecting-it"></a>
#
# ### 直接检验主张，而非只看投影图
#
# 这里的主张是，同一机构持有的股票最终会彼此接近。这一主张涉及模型 100 维空间中的距离，因此应直接在该
# 空间中进行衡量。
#
# 二维投影图看似直观，却无法检验这一主张。t-SNE 对点云边缘的扭曲最严重，而此处的大市值股票恰好位于边缘：
# 对该子集运行 t-SNE 会将它们全部压到左侧边界附近的一个点上，看起来像是有力证据，实际上只是投影的性质。
#
# 因此，此处选取容易识别的大市值股票，计算它们之间所有股票对的相似度，再与这些股票和广泛持有资产池中
# 随机抽取股票的相似度进行比较。如果共同持仓决定了嵌入空间结构，前者就应高于后者。

# %%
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
mega_caps = [
    (c, cusip_to_name.get(c, ""))
    for c in subset_cusips
    if cusip_to_name.get(c, "")
    and any(kw in cusip_to_name.get(c, "").upper() for kw in highlight_keywords)
]
mega_cusips = [c for c, _ in mega_caps]
mega_labels = [name[:18] for _, name in mega_caps]
print(f"Recognizable mega-caps found in the vocabulary: {len(mega_cusips)}")

others = [c for c in subset_cusips if c not in set(mega_cusips)]
rng_pairs = np.random.default_rng(SEED)
comparison = list(rng_pairs.choice(others, size=min(100, len(others)), replace=False))

within = [
    model.wv.similarity(a, b) for i, a in enumerate(mega_cusips) for b in mega_cusips[i + 1 :]
]
across = [model.wv.similarity(a, b) for a in mega_cusips for b in comparison]

print(f"Mean similarity among the mega-caps:        {np.mean(within):.3f}")
print(f"Mean similarity to other widely-held stocks: {np.mean(across):.3f}")

# %%
similarity_matrix = np.array(
    [[model.wv.similarity(a, b) for b in mega_cusips] for a in mega_cusips]
)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
image = ax.imshow(similarity_matrix, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(mega_labels)))
ax.set_yticks(range(len(mega_labels)))
ax.set_xticklabels(mega_labels, rotation=90, fontsize=6)
ax.set_yticklabels(mega_labels, fontsize=6)
fig.colorbar(image, ax=ax, shrink=0.7, label="Cosine similarity")
ax.set_title("Cosine similarity among widely recognized holdings")

show_with_alt(
    fig,
    "A square matrix of cosine similarities between the embeddings of the large, widely "
    "recognized companies the vocabulary carries - software and consumer-technology names, a "
    "bank, an oil major, a carmaker and a conglomerate - with the same names down the side "
    "and across the bottom in the same order, and a colorbar shaded light at zero to dark at "
    "one. Drawn to put the co-ownership claim in the model's own space rather than in a "
    "two-dimensional projection.",
)

# %% [markdown]
# 两个打印出的均值是检验结果，矩阵则展示了其形状。这些公司彼此接近，与随机抽取的其他广泛持有股票则距离
# 更远，符合共同持仓关系的预期：规模大到需要提交 13F 的机构通常会持有其中大多数股票，因此这些股票会出现在
# 同一批投资组合及相近的排序位置上。
#
# 矩阵还展示了均值无法体现的内容。它分成两个区块：科技公司彼此接近，银行、石油公司、汽车制造商和综合企业
# 则形成较松散的第二组；两组之间的单元颜色较浅。这可能是不同机构共同持仓模式的表现，但它并未对此进行
# 检验：这九只股票都被广泛持有，但程度并不相同，而且此处没有固定持有频率、再比较持有人构成。下方的基准
# 才会实际比较受欢迎程度。
#
# 还应明确这并不能证明什么。这些股票是样本中持有最广泛的股票，因此它们几乎会与所有股票共同出现；一种仅仅
# 将高频项目放在一起的方法，也会产生相同图形。要区分这两种解释，需要使用一个同样基于受欢迎程度的基准；
# 下方会在均匀随机基准之外加入这一比较。

# %% [markdown]
# <a id="managed-portfolio-benchmark-masked-asset-prediction"></a>
#
# ## 受管理投资组合基准：遮蔽资产预测
#
# 这是 Gabaix 等（2025）提出的关键实证检验。基准要回答的问题是：**给定投资组合中的其他持仓，嵌入能否
# 找出被移除的那只股票？**
#
# 具体方法：
# 1. 对每个测试投资组合遮蔽一个持仓，例如第五大持仓。
# 2. 根据周围上下文预测被遮蔽的股票。
# 3. 报告准确率@k：真实股票是否出现在排名前 k 的预测中。
#
# 该任务直接检验 Word2Vec 的假设：出现在投资组合相似位置的股票应具有相似嵌入。

# %%
# 受管理投资组合基准简介
print("=" * 70)
print("MANAGED PORTFOLIO BENCHMARK: Masked Asset Prediction")
print("=" * 70)

# %% [markdown]
# <a id="predict-masked-asset"></a>
#
# ### 预测被遮蔽资产
# 给定一个遮蔽了单项持仓的投资组合，使用周围上下文预测被遮蔽的股票。


# %%
def predict_masked_asset(portfolio: list, mask_position: int, model, window: int = 5) -> list:
    """
    使用周围持仓的上下文预测被遮蔽的股票。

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
# <a id="hitrecord-and-benchmark-evaluation"></a>
#
# ### HitRecord 与基准评估
# 记录逐样本预测结果，并汇总基准指标。


# %%
@dataclass
class HitRecord:
    """单次遮蔽资产预测结果记录。"""

    # 该记录所属投资组合的索引。来自同一投资组合的持仓共享上下文，因此并非独立样本；重抽样时必须以投资组合
    # 为单位，而不能以持仓为单位。
    portfolio: int
    # 被遮蔽的股票。保留此字段，可确保其他预测方法在完全相同的样本上评分，而不是使用其自身抽取的持仓样本。
    target: str
    bucket: str  # 持仓位置区间标签
    hit1: int  # 排名不超过 1 时为 1，否则为 0
    hit5: int  # 排名不超过 5 时为 1，否则为 0
    hit10: int  # 排名不超过 10 时为 1，否则为 0
    rr: float  # 倒数排名（找到时为 1/rank，否则为 0）


# %% [markdown]
# <a id="run-benchmark-evaluation"></a>
#
# ### 运行基准评估
# 从不同投资组合中抽样并遮蔽持仓，然后计算命中率指标。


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
    # 收集逐样本命中记录，供规范自助法计算使用
    hit_records: list[HitRecord] = []

    np.random.seed(SEED)

    for portfolio_index, portfolio in enumerate(portfolios):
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
                            portfolio=portfolio_index,
                            target=true_asset,
                            bucket=label,
                            hit1=int(rank <= 1),
                            hit5=int(rank <= 5),
                            hit10=int(rank <= 10),
                            rr=1.0 / rank,
                        )
                    )
                else:
                    hit_records.append(
                        HitRecord(
                            portfolio=portfolio_index,
                            target=true_asset,
                            bucket=label,
                            hit1=0,
                            hit5=0,
                            hit10=0,
                            rr=0.0,
                        )
                    )

    # 根据原始记录汇总指标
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
# 与随机基准比较，并计算自助法置信区间
print("\n" + "=" * 70)
print("COMPARISON TO RANDOM BASELINE (with Bootstrap CI)")
print("=" * 70)

vocab_size = len(model.wv)
random_hits1 = 1 / vocab_size
random_hits5 = 5 / vocab_size
random_hits10 = 10 / vocab_size

print(f"Vocabulary size: {vocab_size:,} stocks")
print("\nRandom baseline (analytical):")
print(f"  Hits@1:  {random_hits1:.4%} (= 1/{vocab_size:,})")
print(f"  Hits@5:  {random_hits5:.4%} (= 5/{vocab_size:,})")
print(f"  Hits@10: {random_hits10:.4%} (= 10/{vocab_size:,})")


# %% [markdown]
# <a id="bootstrap-confidence-intervals"></a>
#
# ### 自助法置信区间
# 使用逐样本原始命中记录计算基准指标的置信区间。


# %%
def bootstrap_by_portfolio(
    records: list, n_iterations: int = 1000, alpha: float = 0.025
) -> tuple[float, float]:
    """计算 Hits@5 命中率的百分位区间，并以投资组合而非持仓为单位重抽样。

    每个投资组合会从同一持仓列表中贡献多个被遮蔽的持仓，这些持仓的上下文窗口彼此重叠，因此结果会共同变化。
    若以持仓为单位重抽样，就会将其视为独立样本，从而得到比实际抽样波动所允许的范围更窄的区间。以完整投资
    组合为单位重抽样，则会将每个组合中的持仓保留在一起。
    """
    by_portfolio: dict[int, list[int]] = {}
    for record in records:
        by_portfolio.setdefault(record.portfolio, []).append(record.hit5)

    groups = list(by_portfolio.values())
    rng = np.random.default_rng(SEED)
    means = []
    for _ in range(n_iterations):
        drawn = rng.integers(0, len(groups), len(groups))
        pooled = [hit for index in drawn for hit in groups[index]]
        means.append(np.mean(pooled))
    return float(np.percentile(means, alpha * 100)), float(np.percentile(means, (1 - alpha) * 100))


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

    # 按持仓区间对记录分组
    buckets = {}
    for record in hit_records:
        if record.bucket not in buckets:
            buckets[record.bucket] = []
        buckets[record.bucket].append(record)

    bootstrap_stats = {}
    for label, records in buckets.items():
        if not records:
            continue

        hits5_indicators = np.array([r.hit5 for r in records])
        n = len(hits5_indicators)

        lower, upper = bootstrap_by_portfolio(records, n_iterations=n_iterations, alpha=alpha)

        bootstrap_stats[label] = {
            "mean": np.mean(hits5_indicators),
            "ci_lower": lower,
            "ci_upper": upper,
            "n": n,
            "n_portfolios": len({r.portfolio for r in records}),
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

# %% [markdown]
# <a id="one-number-over-all-of-it-pooled-rather-than-averaged"></a>
#
# ### 合并计算整体结果，而非对各组取平均
#
# 整个基准的单一命中率必须依据所有被遮蔽的持仓合并计算，而不是先计算各组命中率再求平均。各组的持仓数量
# 差异很大，若对三个命中率取平均，就会让包含 4,000 个持仓的组与包含 12,000 个持仓的组权重相同，最终报告
# 的数值也不会对应任何一组真实试验结果。
#
# 同理，其置信区间也必须根据合并后的结果进行自助法抽样。将三个组置信区间的端点分别取平均，只会得到一对
# 完全没有覆盖率意义的数值；它既不是整体命中率的区间，也不代表其他任何区间。
#
# 重抽样单位应是投资组合，而非被遮蔽的持仓。每个投资组合在每个区间最多提供一百个持仓，这些持仓来自同一份
# 持仓列表，且上下文窗口相互重叠，因此结果会共同变化。若以持仓为单位重抽样，就会将它们误认为相互独立，并
# 得到比实际抽样波动所允许的范围更窄的区间。
#
# 整体数值是应当引用的结果，却也是此处信息量最低的数值。它受两个大型深层持仓区间主导，而这些区间的任务
# 难度最高，因此低估了该方法在投资组合靠前位置的表现，又高估了它在底部位置的表现。真正揭示发现的是上方
# 按区间划分的表格。

# %%
pooled_hits5 = np.array([r.hit5 for r in hit_records])
pooled_rate = pooled_hits5.mean()
pooled_lower, pooled_upper = bootstrap_by_portfolio(
    hit_records, n_iterations=CONFIG["benchmark"]["bootstrap_iterations"]
)

print(
    f"Masked positions scored: {len(pooled_hits5):,} "
    f"from {len({r.portfolio for r in hit_records}):,} portfolios"
)
print(f"Pooled Hits@5: {pooled_rate:.1%} [95% CI: {pooled_lower:.1%} - {pooled_upper:.1%}]")
print(f"Random baseline Hits@5: {random_hits5:.4%}")
print(
    f"Improvement over random: {pooled_rate / random_hits5:.0f}x "
    f"[95% CI: {pooled_lower / random_hits5:.0f}x - {pooled_upper / random_hits5:.0f}x]"
)

# %% [markdown]
# <a id="the-baseline-that-actually-competes"></a>
#
# ### 真正具有竞争力的基准
#
# 在一万一千多只股票中优于均匀随机抽取，并不能说明太多。真正值得检验的主张是：嵌入学到了哪些股票会一起
# 出现；另一种解释则是它只学到了哪些股票较常见。因此，基准预测器必须只利用受欢迎程度。
#
# 该基准尽可能简单：完全忽略投资组合，并始终返回样本中持有最广泛的五只股票。
#
# 该基准直接根据命中记录评分，而不是再次遍历投资组合。每个投资组合的每个区间只抽取有限数量的持仓，并跳过
# 上下文窗口为空的样本；若重新生成试验，就会得到不同的样本集合和区间权重。比较来自两组不同总体的结果没有
# 意义。

# %%
most_popular = sorted(occurrence_counts, key=occurrence_counts.get, reverse=True)[:10]
popular_top5, popular_top10 = set(most_popular[:5]), set(most_popular)

popularity_hits5 = np.array([int(r.target in popular_top5) for r in hit_records])
popularity_hits10 = np.array([int(r.target in popular_top10) for r in hit_records])
popularity_rate5 = float(popularity_hits5.mean())
popularity_rate10 = float(popularity_hits10.mean())

assert len(popularity_hits5) == len(pooled_hits5), "the two predictors must score the same trials"

print(f"Trials scored by both predictors: {len(pooled_hits5):,}")
print(f"Always answering the five most-held stocks: Hits@5 = {popularity_rate5:.1%}")
print(f"Always answering the ten most-held stocks:  Hits@10 = {popularity_rate10:.1%}")
print(f"The embeddings, on the same trials:         Hits@5 = {pooled_rate:.1%}")

# %% [markdown]
# 两种预测器都针对相同的被遮蔽持仓作答，因此两种命中率可以直接比较。应关注它们之间的差距，而非单独看任一
# 数值：这一差距体现了已知哪些股票被广泛持有之外，投资组合其余部分还提供了多少信息。

# %%
# 可视化基准结果
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

# 左图：各头寸区间的准确率
labels = list(benchmark_results.keys())
hits5 = [m["hits@5"] for m in benchmark_results.values()]
hits10 = [m["hits@10"] for m in benchmark_results.values()]

ax = axes[0]
x = np.arange(len(labels))
width = 0.35
ax.bar(x - width / 2, hits5, width, label="Hits@5", color=COLORS["blue"])
ax.bar(x + width / 2, hits10, width, label="Hits@10", color=COLORS["amber"])
ax.axhline(
    y=random_hits5, color=COLORS["neutral"], linestyle="--", label=f"Random@5 ({random_hits5:.2%})"
)
ax.set_xlabel("Position in the portfolio, by holding value")
ax.set_ylabel("Share of masked positions recovered")
ax.set_title("Hits@5 and Hits@10 by portfolio position")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, fontsize=7)
ax.legend(fontsize=7)
ax.set_ylim(0, max(max(hits10), 0.01) * 1.3)

# 右图：各头寸区间的 MRR
mrrs = [m["mrr"] for m in benchmark_results.values()]
ax = axes[1]
ax.bar(x, mrrs, color=COLORS["blue"])
ax.set_xlabel("Position in the portfolio, by holding value")
ax.set_ylabel("Mean reciprocal rank")
ax.set_title("Mean reciprocal rank by portfolio position")
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=15, fontsize=7)

show_with_alt(
    fig,
    "Two panels sharing the same three position buckets on their horizontal axes, ordered "
    "from the largest holdings in a portfolio to the smallest. The left panel has a pair of "
    "bars per bucket for the two recovery rates named in its legend, against a dashed line "
    "near zero for the uniform-random baseline; both bars fall steeply from the first bucket "
    "to the third, and by the third they sit close to that line. The right panel shows mean "
    "reciprocal rank over the same buckets and falls in the same way.",
)

# %% [markdown]
# <a id="benchmark-interpretation"></a>
#
# ## 基准结果解释
#
# - **Hits@k**：真实的被遮蔽股票出现在上下文近邻排名前 k 位的比例。
# - **MRR**：真实股票的倒数排名均值，最大值为 1。
#
# 结合上表重点检查以下两种模式：
#
# 1. **持仓位置区间效应**：不同基金更一致地持有位于前列的大额持仓，因此这些股票的上下文更有预测性；较靠后
#    的持仓噪声更大，Hits@k 通常会下降。
# 2. **相对于理论随机基准 (`5 / vocab_size`) 的提升幅度**：即使 Word2Vec 仅在一个季度的 500 个投资组合上
#    训练，其表现也应比随机高出一到两个数量级，远超自助法置信区间。
#
# 这与 Gabaix 等（2025）用于比较 Word2Vec、BERT 和推荐系统嵌入的遮蔽资产基准相同。

# %% [markdown]
# <a id="connection-to-the-paper"></a>
#
# ## 与论文的对应关系
#
# Gabaix 等（2025）比较三种嵌入方法：
#
# 1. **推荐系统（RS）**：对投资者—资产持仓矩阵执行 PCA
# 2. **Word2Vec**：在投资组合句子上运行 Skip-gram，即本节方法
# 3. **BERT**：使用注意力机制的 Transformer，生成上下文嵌入
#
# 本 Notebook 实现了第二种方法，并在一个季度的 13F 快照上复现遮蔽持仓基准流程。本文没有复现论文对三种方法
# 的比较，也没有复现关于估值方差的结果；上文的任何计算都没有衡量这些内容。下方要点会说明各数值的来源。

# %% [markdown]
# <a id="applications"></a>
#
# ## 应用
#
# 资产嵌入支持以下实际应用：
#
# <a id="1-stock-substitution"></a>
#
# ### 1. 股票替代
# 当约束使原股票无法交易时，寻找替代股票。
#
# <a id="2-portfolio-diversification"></a>
#
# ### 2. 投资组合分散化
# 衡量真实分散程度：嵌入空间中距离较远的头寸，比距离相近的头寸更加分散。
#
# <a id="3-crowding-detection"></a>
#
# ### 3. 拥挤度识别
# 跟踪嵌入变化；向密集区域移动的股票可能面临拥挤交易带来的压力。
#
# <a id="4-risk-modeling"></a>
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
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **Word2Vec 不只适用于文本**：可将投资组合视为句子，将股票视为词。
#
# 2. **Skip-gram 从头寸排序中学习**：在投资组合中按权重处于相似位置的股票得到相似嵌入。
#
# 3. **Gabaix 等（2025）将持仓视为资产定价的充分信息**。本 notebook 不复现该证明，
#    而是实现论文中的一种嵌入方法，即在投资组合句子上运行 Skip-gram，并在约 500 个
#    组合的单季度 13F 快照上复现遮蔽资产基准规程。本 notebook 自身得到的指标只有上方
#    打印的 Hits@k、MRR、自助法置信区间与相对随机基准的提升倍数。
#
# 4. **区分论文报告的数值与本 Notebook 的数值。** Gabaix 等报告了估值方差结果，以及与纯文本嵌入的比较；
#    本 Notebook 没有衡量这些内容。本 Notebook 自身的测量结果包括各区间的找回率、整体命中率及其自助法区间，
#    以及相对于随机基准的提升倍数。其他结果应查阅论文，而不应根据这里的数值推断。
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
    "popularity_baseline": {
        "hits5": popularity_rate5,
        "hits10": popularity_rate10,
    },
    "pooled_hits5": {
        "point_estimate": float(pooled_rate),
        "ci_lower_95": float(pooled_lower),
        "ci_upper_95": float(pooled_upper),
        "n_positions": int(len(pooled_hits5)),
    },
    "improvement_over_random": {
        "point_estimate": float(pooled_rate / random_hits5),
        "ci_lower_95": float(pooled_lower / random_hits5),
        "ci_upper_95": float(pooled_upper / random_hits5),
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
        f"- Pooled Hits@5: {pooled_rate:.1%} "
        f"[95% CI: {pooled_lower:.1%} - {pooled_upper:.1%}], over {len(pooled_hits5):,} positions\n"
        f"- **Improvement over random: {pooled_rate / random_hits5:.0f}x** "
        f"[95% CI: {pooled_lower / random_hits5:.0f}x - {pooled_upper / random_hits5:.0f}x]\n"
        f"- Always answering the five most-held stocks: Hits@5 = {popularity_rate5:.1%}\n\n"
    )
    f.write("## Key Insight\n")
    f.write("Word2Vec on portfolio data learns stock representations that capture\n")
    f.write("institutional investor behavior. The masked asset prediction benchmark\n")
    f.write("demonstrates the method's practical utility for portfolio construction.\n\n")
    f.write("Reference: Gabaix et al. (2025).\n")

print("Results saved to:")
print(f"  - {results_file}")
print(f"  - {json_file}")
