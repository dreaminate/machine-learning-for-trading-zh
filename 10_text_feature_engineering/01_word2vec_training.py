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
# # Word2Vec：从金融文本训练词向量
#
# **第 10 章：文本特征工程**
# **对应小节**：词嵌入理论与分布假设见第 10.2 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 notebook 使用尚不支持 Python 3.14 的 `gensim`。
# > 运行命令如下：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/01_word2vec_training.py
# > ```
#
# ## 目的
# 本 notebook 展示 Word2Vec 如何从金融文本中学习词向量。理解其训练过程，有助于说明
# 分布假设为何成立，以及同一原理为何能扩展到资产嵌入：把股票视为词，把投资组合视为
# 文档。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 使用 gensim 训练 Skip-gram 与 CBOW Word2Vec 模型
# - 理解窗口长度、嵌入维度、负采样等超参数
# - 使用词类比评估词向量
# - 使用 t-SNE 可视化学习得到的嵌入
# - 比较自训练与预训练词向量
# - 理解 Word2Vec 机制与资产嵌入之间的联系
#
# ## 前置内容
# - 本章第 10.2 节：分布假设、Word2Vec 与 GloVe
# - 熟悉 vocabulary、context window 等 token 层面的 NLP 术语
#
# ## 相关 Notebooks
# - `02_asset_embeddings.py`：将相同的 Skip-gram 机制应用于 13F 投资组合
# - `03_sentiment_evolution.py`：比较静态嵌入、TF-IDF 与 Transformer

# %%
"""Word2Vec：在金融文本上训练并评估词向量。"""

import json
import warnings
from collections import Counter

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec
from sklearn.manifold import TSNE

from data import load_financial_phrasebank as load_financial_phrasebank_canonical
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
SEED = 42

# %%
# 可复现性：统一设置 Python random、NumPy 及已安装 Torch 的随机种子
set_global_seeds(SEED)

CONFIG = {
    "random_seed": SEED,
    "word2vec": {
        "vector_size": 100,
        "window": 5,
        "min_count": 3,
        "sg": 1,  # 1 表示 Skip-gram，0 表示 CBOW
        "negative": 10,  # 负采样数量
        "workers": 1,  # 为保证可复现使用 1；workers > 1 时结果不确定
        "epochs": 20,
    },
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
    },
    "pretrained_comparison": "glove-wiki-gigaword-100",
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)


# %% [markdown]
# ## 核心思想：分布假设
#
# **“一个词的意义由与它共同出现的词决定。”** —— J.R. Firth（1957）
#
# Word2Vec 将这一思想转化为可计算方法：出现在相似上下文中的词得到相似向量表示。
# 模型通过以下预测任务学习：
#
# - **Skip-gram**：给定中心词，预测周围上下文词
# - **CBOW**：给定上下文词，预测中心词
#
# 两种方法都会使共同出现的词在嵌入空间中更加接近。

# %% [markdown]
# ## 加载金融文本数据
#
# 使用 Financial PhraseBank 数据集，其中包含带情绪标签的金融新闻句子，可以提供领域
# 专用词汇。


# %%
# 加载 Financial PhraseBank
def load_financial_phrasebank() -> pl.DataFrame:
    """从规范的本地存储中加载 Financial PhraseBank 数据集。"""
    return load_financial_phrasebank_canonical()


print("Loading Financial PhraseBank...")
df = load_financial_phrasebank()
print(f"Loaded {len(df):,} sentences")
df.head()


# %%
# 为 Word2Vec 训练执行简单分词
def tokenize(text: str) -> list[str]:
    """基础分词：转为小写、按空白切分并移除标点。"""
    import re

    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) > 1]


# 对全部句子分词
sentences = [tokenize(s) for s in df["sentence"].to_list()]
print(f"Total sentences: {len(sentences):,}")
print(f"Total tokens: {sum(len(s) for s in sentences):,}")
print("\nSample tokenized sentence:")
print(sentences[0])

# %%
# Vocabulary 分析：应用 min_count 过滤前的原始 token 频率
all_tokens = [t for s in sentences for t in s]
token_counts = Counter(all_tokens)
print(f"Distinct tokens before min_count filter: {len(token_counts):,}")

vocab_freq = pl.DataFrame(
    {
        "token": [t for t, _ in token_counts.most_common(15)],
        "count": [c for _, c in token_counts.most_common(15)],
    }
)
vocab_freq

# %% [markdown]
# ## 训练 Word2Vec
#
# 关键超参数：
# - **vector_size**：嵌入维度，常用 100-300
# - **window**：上下文窗口长度，常用 5
# - **min_count**：忽略低频词，常用 5-10
# - **sg**：1 表示 Skip-gram，0 表示 CBOW
# - **negative**：负采样数量，常用 5-20

# %%
# 训练 Word2Vec 模型
# 注意：workers > 1 会因操作系统线程调度引入不确定性。即使固定随机种子，多次运行的
# 结果也可能略有差异。CONFIG 使用 workers=1 保证可复现，代价是训练速度较慢
print("Training Word2Vec (Skip-gram)...")

w2v_config = CONFIG["word2vec"]
model = Word2Vec(
    sentences=sentences,
    vector_size=w2v_config["vector_size"],
    window=w2v_config["window"],
    min_count=w2v_config["min_count"],
    sg=w2v_config["sg"],
    negative=w2v_config["negative"],
    workers=w2v_config["workers"],
    epochs=w2v_config["epochs"],
    seed=CONFIG["random_seed"],
)

print(f"Vocabulary after min_count={w2v_config['min_count']}: {len(model.wv):,} tokens")
print(f"Embedding shape: ({len(model.wv)}, {model.wv.vector_size})")


# %% [markdown]
# ## 词语相似度
#
# 最直接的词向量检验：语义相近的词是否具有相似向量？


# %%
# 为固定的金融探针词构造相似度表
def similar_words_frame(words: list[str], top_n: int = 5) -> pl.DataFrame:
    """返回各探针词最相似的前 n 个 token 及其 cosine similarity。"""
    rows = []
    for word in words:
        if word not in model.wv:
            rows.append({"probe": word, "rank": 0, "neighbor": "<OOV>", "similarity": float("nan")})
            continue
        for rank, (neighbor, score) in enumerate(model.wv.most_similar(word, topn=top_n), start=1):
            rows.append({"probe": word, "rank": rank, "neighbor": neighbor, "similarity": score})
    return pl.DataFrame(rows)


probe_words = ["profit", "loss", "revenue", "growth", "shares", "market"]
similar_words_frame(probe_words, top_n=5).pivot(values="neighbor", index="rank", on="probe")

# %% [markdown]
# ## 词类比：向量运算
#
# Word2Vec 的一个著名性质是，语义关系可以通过向量运算表示。经典示例为：
#
# **king - man + woman ≈ queen**
#
# 使用金融语义关系测试词向量。

# %% [markdown]
# 类比质量取决于语料规模。本例使用的 Financial PhraseBank 子集只有数千个句子，因此
# 类比补全噪声较大。它只能说明嵌入空间存在几何结构，不能作为确定的语义结论。


# %%
def analogy_frame(triplets: list[tuple[str, str, str]], top_n: int = 3) -> pl.DataFrame:
    """对每组 (a, b, c)，返回 a - b + c 排名最高的补全结果。"""
    rows = []
    for a, b, c in triplets:
        try:
            results = model.wv.most_similar(positive=[a, c], negative=[b], topn=top_n)
        except KeyError as e:
            rows.append(
                {
                    "analogy": f"{a} - {b} + {c}",
                    "rank": 0,
                    "completion": f"<OOV: {e.args[0]}>",
                    "similarity": float("nan"),
                }
            )
            continue
        for rank, (word, score) in enumerate(results, start=1):
            rows.append(
                {
                    "analogy": f"{a} - {b} + {c}",
                    "rank": rank,
                    "completion": word,
                    "similarity": score,
                }
            )
    return pl.DataFrame(rows)


analogy_triplets = [
    ("profit", "increase", "decrease"),
    ("revenue", "growth", "decline"),
    ("shares", "rose", "fell"),
    ("strong", "profit", "loss"),
]
analogy_frame(analogy_triplets, top_n=3)

# %% [markdown]
# ## 比较：自训练与预训练词向量
#
# GloVe、fastText 等预训练词向量使用大规模语料训练，但可能遗漏领域专用关系。下面比较
# 两类结果。

# %%
# 加载预训练 GloVe 词向量，约 128 MB；首次下载后会缓存
print("Loading pre-trained GloVe embeddings (glove-wiki-gigaword-100)...")
glove = api.load("glove-wiki-gigaword-100")
print(f"GloVe vocabulary size: {len(glove):,}")


# %%
def neighbors(word: str, vectors, top_n: int = 5) -> list[str]:
    if word not in vectors:
        return ["<OOV>"] + [""] * (top_n - 1)
    return [f"{w} ({s:.2f})" for w, s in vectors.most_similar(word, topn=top_n)]


probe_terms = ["profit", "dividend", "shares"]
comparison_rows = []
for term in probe_terms:
    custom_n = neighbors(term, model.wv)
    glove_n = neighbors(term, glove)
    for rank, (a, b) in enumerate(zip(custom_n, glove_n), start=1):
        comparison_rows.append(
            {
                "probe": term,
                "rank": rank,
                "custom (Financial PhraseBank)": a,
                "GloVe (Wikipedia)": b,
            }
        )

pl.DataFrame(comparison_rows)

# %% [markdown]
# ## 嵌入空间可视化
#
# 使用 t-SNE 将词向量投影到二维空间。语义相近的词应聚集在一起。

# %%
# 选择待可视化词语
categories = {
    "positive": ["profit", "growth", "increase", "gain", "strong", "positive", "improved"],
    "negative": ["loss", "decline", "decrease", "weak", "negative", "dropped", "fell"],
    "financial": ["revenue", "earnings", "dividend", "shares", "market", "stock", "company"],
}

# 获取 vocabulary 中词语的嵌入
words_to_plot = []
embeddings_to_plot = []
colors = []

color_map = {"positive": "#10b981", "negative": "#ef4444", "financial": "#3b82f6"}

for category, word_list in categories.items():
    for word in word_list:
        if word in model.wv:
            words_to_plot.append(word)
            embeddings_to_plot.append(model.wv[word])
            colors.append(color_map[category])

embeddings_array = np.array(embeddings_to_plot)
print(f"Visualizing {len(words_to_plot)} words")

# %%
# t-SNE 投影；至少需要 5 个样本，结果才具有基本可读性
if len(words_to_plot) < 5:
    print(f"Too few words for t-SNE visualization (need at least 5, have {len(words_to_plot)})")
    print("Skipping visualization - train with more data or check vocabulary coverage")
    embeddings_2d = None
else:
    tsne = TSNE(
        n_components=2, perplexity=min(5, len(words_to_plot) - 1), random_state=SEED, max_iter=1000
    )
    embeddings_2d = tsne.fit_transform(embeddings_array)

# 仅在 t-SNE 成功后绘图
if embeddings_2d is not None:
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=colors, s=100, alpha=0.7)

    for i, word in enumerate(words_to_plot):
        ax.annotate(word, (embeddings_2d[i, 0], embeddings_2d[i, 1]), fontsize=10, alpha=0.9)

    # 图例
    legend_elements = [
        Patch(facecolor="#10b981", label="Positive"),
        Patch(facecolor="#ef4444", label="Negative"),
        Patch(facecolor="#3b82f6", label="Financial"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")

    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.set_title("Sentiment polarity separates from financial vocabulary")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# 即使语料只有 2,264 个句子，Skip-gram 词向量仍能恢复基本的情绪极性轴：正向词
# （`profit`、`growth`、`gain`）与负向词（`loss`、`decline`、`weak`）分别聚类。
# 领域名词（`revenue`、`earnings`、`dividend`）按主题上下文形成第三个簇，而不是按情绪
# 聚类。上方与预训练 GloVe 的比较也显示小语料模型的不稳定之处：`eur4`、`eur7` 被识别为
# `profit` 邻近词，是源文本中货币金额分词造成的伪影，不代表语义关系。

# %% [markdown]
# ## 与资产嵌入的联系
#
# Word2Vec 训练过程可以说明资产嵌入为何有效：
#
# | Word2Vec | 资产嵌入 |
# |----------|----------|
# | 同一句子中的词 | 同一投资组合中的股票 |
# | 共现关系反映相似性 | 共同持仓反映相似性 |
# | Skip-gram：根据词预测上下文 | SVD：分解共现矩阵 |
# | 类比：向量运算 | 股票替代关系：相似嵌入 |
#
# 数学机制相同，变化的只是应用领域。理解 Word2Vec 后，可以进一步理解为什么机构持仓
# 能揭示基本面数据中并不明显的股票关系。

# %% [markdown]
# ## 静态词向量的局限
#
# Word2Vec 有三项结构性局限，而上下文模型正是针对这些问题设计的：
#
# 1. **一词多义**：每个词只有一个向量，与上下文无关
#    - “Apple”（公司）与“apple”（水果）会得到同一个向量
#
# 2. **Vocabulary 外词语**：无法处理训练中未见过的词
#    - 例如新 ticker、训练数据中不存在的专业术语
#
# 3. **缺乏句子理解能力**：只在词级别建模
#    - 无法直接把“Net loss narrowed”判断为正向信息
#
# 这些局限促使 Transformer（第 10.4 节）采用上下文嵌入，使每个词的向量取决于其上下文。

# %% [markdown]
# ## 要点
#
# 1. **Word2Vec 从共现关系学习**：相似上下文中的词得到相似向量，从而实现分布假设。
#
# 2. **训练是无监督的**：只需要文本，无需标签；模型从共现模式中学习结构。
#
# 3. **领域专用训练很重要**：金融文本的模式不同于 Wikipedia，自训练模型能够捕捉这些
#    差异。
#
# 4. **同一原理可用于资产**：资产嵌入把 Word2Vec 思路用于投资组合，共同持有的股票
#    具有相似性。
#
# 5. **Transformer 弥补静态嵌入的局限**：静态词向量无法处理一词多义与 vocabulary
#    外词语，这正是 BERT 等模型的动机。

# %%
# 保存模型与结果
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "word2vec"
output_dir.mkdir(parents=True, exist_ok=True)
model.save(str(output_dir / "word2vec_financial.model"))
print(f"Model saved to: {output_dir / 'word2vec_financial.model'}")

results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# Word2Vec Training Results\n\n")
    f.write("## Model Configuration\n")
    f.write(f"- Training data: Financial PhraseBank ({len(sentences):,} sentences)\n")
    f.write(f"- Vocabulary size: {len(model.wv):,}\n")
    f.write(f"- Embedding dimension: {model.wv.vector_size}\n")
    f.write("- Window size: 5\n")
    f.write("- Algorithm: Skip-gram with negative sampling\n\n")
    f.write("## Key Insight\n")
    f.write("The distributional hypothesis (words in similar contexts are similar)\n")
    f.write("applies equally to financial assets: stocks in similar portfolios share\n")
    f.write("investment characteristics. Word2Vec mechanics illuminate asset embeddings.\n")

print(f"Results saved to: {results_file}")
