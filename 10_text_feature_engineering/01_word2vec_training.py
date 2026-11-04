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
# <a id="word2vec-what-a-words-neighbors-can-and-cannot-tell-you"></a>
#
# # Word2Vec：词语近邻能告诉我们什么、不能告诉我们什么
#
# **第 10 章：文本特征工程**
# **书中对应内容**：第 10.2 节，介绍分布假设和 Word2Vec
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 Notebook 使用 `gensim`，该程序库无法在本仓库其他部分所用的 Python 版本上构建。请使用：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/01_word2vec_training.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# Word2Vec 将一个观点转化为数值：用一个词周围出现的其他词来描述它。理解这一观点有双重意义，因为第 10 章
# 会将完全相同的机制应用于投资组合，用与某只股票同时持有的其他股票来描述它。
#
# 本 Notebook 使用一个小型金融句子语料训练模型，然后考察生成的向量学到了什么。其结果比单纯展示模型能够
# 运行更有意思：共同出现会让在同一句子中使用的词彼此接近，而金融作者会在包含 `profit` 的句子中使用
# `loss`。模型学到的是主题，而情感倾向并非主题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 使用自己的句子训练 Word2Vec 模型，并说明五个主要设置分别会如何改变结果。
# - 将近邻表解读为模型度量内容的证据，而不是同义词列表。
# - 说明为什么基于共同出现训练的模型会将反义词放在一起，并指出在哪些情况下这会使它成为错误的特征。
# - 比较仅用几千条领域句子训练的模型与用数十亿条通用语料训练的模型，并说明各自具备哪些对方没有的特点。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.2 节。
# - 词汇表是模型保留的不同词元集合；上下文窗口是词语左右两侧被视为其近邻的词数。除此之外不作其他假设。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `02_asset_embeddings.py`：将相同的 Skip-gram 机制应用于 13F 投资组合。
# - `03_sentiment_evolution.py`：比较静态嵌入、TF-IDF 和 Transformer。

# %%
"""在金融句子上训练 Word2Vec，并解读向量所编码的信息。"""

import contextlib
import io
import json
import re
import warnings
from collections import Counter

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from gensim.models import Word2Vec

from data import load_financial_phrasebank as load_financial_phrasebank_canonical
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# gensim 会基于较旧的 NumPy ABI 构建 Cython 扩展，并通过 scipy 已弃用的路径导入 `scipy.linalg`。这两类
# 提示都发生在导入时，且都与本 Notebook 自身的计算无关。其他提示仍会正常显示。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
SEED = 42

# %%
# 可复现性：Python random、NumPy 和（若已安装）Torch 使用同一随机种子来源。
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

print(json.dumps(CONFIG, indent=2))


# %% [markdown]
# <a id="the-one-assumption"></a>
#
# ## 一个基本假设
#
# 用 J. R. Firth 1957 年的表述来说：“一个词的意义，可以从与它相伴的词中得知。”Word2Vec 将这一观点转化
# 为优化问题：若两个词都出现在相同的其他词附近，就将它们的向量推向彼此。预测任务有两种设置方式，区别只在
# 方向上：**Skip-gram** 根据给定词预测其近邻；**CBOW** 则根据近邻预测该词。
#
# 这一假设发挥的作用比表面上看起来更大。它将“相似”定义为*出现在相同语境中*，但这并不等于*含义相同*。
# 如果语料在相同句式中使用两个反义词，模型就会认为它们相似。接下来的 Notebook 大部分内容都在讨论这一差距。

# %% [markdown]
# <a id="the-corpus"></a>
#
# ## 语料
#
# Financial PhraseBank 包含数千条财经新闻句子，每条都由人工标注情绪。`sentences_allagree` 子集只保留所有
# 标注者意见一致的句子；这是四个子集中最干净、规模也最小的一个。后续比较的重点正是它的规模：这是一个领域
# 语料，但并不庞大。


# %%
# 加载 Financial PhraseBank
def load_financial_phrasebank() -> pl.DataFrame:
    """从规范的本地存储中加载 Financial PhraseBank 数据集。"""
    return load_financial_phrasebank_canonical()


print("Loading Financial PhraseBank...")
df = load_financial_phrasebank()
print(f"Loaded {len(df):,} sentences")
df.head()


# %% [markdown]
# 此处刻意采用能够正常工作的最简单分词方式：转为小写、删除标点、按空白字符拆分，并丢弃单字符词元。需要
# 注意它*没有*做什么，因为这会影响下方所有结果：它保留了数字。财报语料中有大量数字，它们会与词语争夺模型
# 的注意力。


# %%
def tokenize(text: str) -> list[str]:
    """转为小写、删除标点、按空白字符拆分，并丢弃单字符词元。"""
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

# %% [markdown]
# 这是频率最高的 15 个词元，尚未应用 `min_count` 过滤。与其他语料一样，排在前面的是功能词。值得关注的是
# `eur` 和 `mn` 的排名很高：货币和数量级标记在本语料中非常常见，它们引出的数字也进入了词汇表。


# %%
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
# <a id="training"></a>
#
# ## 训练
#
# 五个设置决定模型的输出，每个都对应不同的问题：
#
# - `vector_size` 表示用于描述一个词的数值维度。容量越大，需要更多文本才能充分学习；常见范围为 100 到
#   300，而此处语料不足以支持该范围的上限。
# - `window` 表示词语左右两侧各有多少个词被视为近邻。较小窗口学习短语中哪些词可以互换；较大窗口学习哪些
#   词属于相同主题。
# - `min_count` 会丢弃出现次数少于该值的词，因为少数几次出现不足以确定一个向量的位置。
# - `sg` 选择预测方向：1 表示 Skip-gram，0 表示 CBOW。
# - `negative` 表示每次更新时将多少个随机词推*远*；这能防止优化过程将所有向量压缩到同一个点上。
#
# `workers=1` 并非为了性能。若使用多个工作线程，更新顺序将由操作系统决定，结果也就无法仅凭随机种子复现。


# %%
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
# <a id="what-the-neighbors-actually-are"></a>
#
# ## 近邻实际表示什么
#
# 检验一组嵌入最直接的问题，是看每个词与哪些其他词相邻。下表应被视为模型度量内容的证据，而不是同义词词典。


# %%
# 为固定的金融探针词构造相似度表
def similar_words_frame(words: list[str], top_n: int = 5) -> pl.DataFrame:
    """返回各探针词最相似的前 n 个词元及其余弦相似度。"""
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
# 表格中的两点构成本 Notebook 的核心论据。
#
# **`profit` 的最近邻是 `loss`，而 `loss` 的最近邻是 `profit`。** 它们含义并不相似，甚至截然相反。但报告
# 二者的句子结构几乎相同，例如“营业利润升至……百万欧元”和“营业亏损收窄至……百万欧元”，因此它们周围的
# 词也相同，共同出现关系无法区分二者。这并非训练过程的缺陷，而是如实应用分布假设后得到的结果。
#
# **一些近邻是数字或货币片段。** 分词器保留了数字，`eur4`、`eur7` 和单独的数字出现频率足够高，因此各自
# 都获得了独立向量。它们会靠近 `profit`，是因为它们出现在相同句式中。生产流水线通常会在训练前删除数字词元，
# 或将其归一化为占位符；此处则有意保留数字，让这一影响显现出来。

# %% [markdown]
# <a id="analogies-and-what-a-small-corpus-does-to-them"></a>
#
# ## 类比关系，以及小型语料对它的影响
#
# Word2Vec 广为人知的性质之一，是某些关系可以通过向量加减表示：`king` 的向量减去 `man` 的向量，再加上
# `woman` 的向量，结果会接近 `queen`。这确实是嵌入空间的性质，但也是最受语料规模影响的部分，因为这四个词
# 都需要有准确的向量位置。
#
# 只有数千条句子的语料无法充分定位这些词。下方的补全结果用于检查这里的向量运算是否有意义，而不是对类比问题
# 给出答案。


# %%
def analogy_frame(triplets: list[tuple[str, str, str]], top_n: int = 3) -> pl.DataFrame:
    """对每组 (a, b, c)，返回 a - b + c 得分最高的补全词。"""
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
# <a id="the-same-words-trained-on-six-billion-others"></a>
#
# ## 用 60 亿条其他文本训练的同一组词向量
#
# 基于 Wikipedia 和 Gigaword 训练的 GloVe 模型读取了约 60 亿个词元，而本语料只有约 4 万个。值得比较的
# 不是哪一个更好，而是它们各自具备什么：大模型有足够文本区分本模型混淆的词，小模型则读过大量大模型几乎
# 未见过的财报句子。
#
# 下载文件约 128 MB，首次运行后会缓存。下载进度条会持续输出数万行文本，因此此处会捕获这些输出，而不将其打印出来。


# %%
print("Loading pre-trained GloVe embeddings (glove-wiki-gigaword-100)...")
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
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
# <a id="the-same-finding-drawn"></a>
#
# ## 将同一发现绘制出来
#
# 近邻表逐个展示了探针词的效果。若要检查这一结果在一组词中是否成立，可以选取读者毫不犹豫就会区分的三类词：
# 通常认为具有正向含义的词、通常认为具有负向含义的词，以及表示金融主题的名词；然后计算所有词对之间的相似度。
#
# 度量采用模型自身 100 维空间中的余弦相似度，并以矩阵呈现，词语按类别排序。颜色从浅色的 0 逐渐加深至 1；
# 若这些词按情感倾向聚类，则两个对角区块——正向词之间、负向词之间——应比正负词配对的非对角区块颜色更深。
#
# 降到二维的投影图更常见，但不适合此处。t-SNE 只能近似保留近邻关系，而且会扭曲点云边缘处的点：对这些词
# 运行 t-SNE 后，`profit` 和 `loss` 会出现在图的相对两角；这与余弦相似度所反映的关系相反，会让图形结论与
# Notebook 自身打印的表格相矛盾。

# %%
categories = {
    "positive": ["profit", "growth", "increase", "gain", "strong", "positive", "improved"],
    "negative": ["loss", "decline", "decrease", "weak", "negative", "dropped", "fell"],
    "topical": ["revenue", "earnings", "dividend", "shares", "market", "stock", "company"],
}

selected_words = []
selected_groups = []
for category, word_list in categories.items():
    for word in word_list:
        if word in model.wv:
            selected_words.append(word)
            selected_groups.append(category)

vectors = np.array([model.wv[w] for w in selected_words])
unit_vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = unit_vectors @ unit_vectors.T
print(
    f"{len(selected_words)} of {sum(len(v) for v in categories.values())} words are in vocabulary"
)

# %% [markdown]
# 在查看图形前，先检查需要与其保持一致的两个数值：情感倾向组内的平均相似度，以及两个组之间的平均相似度；
# 计算时排除了每个词与其自身的相似度。
#
# 需要准确说明此处检验的内容：它检验这些词在余弦相似度下是否按情感倾向聚类，这是任何基于近邻或距离的用法
# 所依赖的性质。它不检验向量空间中是否存在情感方向：即使存在该方向，也可能被与情绪无关的变化淹没。这正是
# 监督分类器能够找到相似度排名无法呈现信息的原因。

# %%
groups = np.array(selected_groups)
polarity = np.isin(groups, ["positive", "negative"])
polarity_similarity = similarity[np.ix_(polarity, polarity)]
polarity_groups = groups[polarity]

same = polarity_groups[:, None] == polarity_groups[None, :]
off_diagonal = ~np.eye(len(polarity_groups), dtype=bool)

print(f"Mean cosine within a polarity group: {polarity_similarity[same & off_diagonal].mean():.3f}")
print(f"Mean cosine across the two groups:   {polarity_similarity[~same].mean():.3f}")

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
image = ax.imshow(similarity, cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(len(selected_words)))
ax.set_yticks(range(len(selected_words)))
ax.set_xticklabels(selected_words, rotation=90, fontsize=6)
ax.set_yticklabels(selected_words, fontsize=6)

# 标出三类词的分界线，便于查看矩阵区块，无须逐个数词。
boundary = 0
for category in list(categories)[:-1]:
    boundary += sum(1 for g in selected_groups if g == category)
    ax.axhline(boundary - 0.5, color=COLORS["amber"], linewidth=1)
    ax.axvline(boundary - 0.5, color=COLORS["amber"], linewidth=1)

fig.colorbar(image, ax=ax, shrink=0.7, label="Cosine similarity")
ax.set_title("Cosine similarity between word vectors, grouped by category")
show_with_alt(
    fig,
    "A square matrix of cosine similarities between about twenty word vectors, shaded from "
    "white at zero to dark at one, with the words ordered into three groups marked by amber "
    "lines. Apart from the dark diagonal where each word meets itself, the shading is fairly "
    "even across the whole matrix: the blocks pairing a group with itself are no darker than "
    "the blocks pairing it with a different group, and the darkest off-diagonal cell lies in "
    "the block pairing the positive words against the negative ones.",
)

# %% [markdown]
# 各区块并未分离，打印的两个均值无需借助图形也能说明同样的结论：在余弦相似度下，这些词不会按情感倾向
# 聚类；一个词与同一倾向词语的距离，并不比它与反义词的距离更近。主对角线以外颜色最深的两个单元，都位于
# 两类相反词语的交叉区块：`improved` 与 `negative`，以及 `profit` 与 `loss`。
#
# 表示主题的名词也呈现出相同情况。它们没有单独形成一个区块，因为 `revenue` 的位置取决于它出现在哪些句子中，
# 而非取决于它所指代的对象；`profit` 和 `growth` 也会出现在这些句子里。
#
# 向量几何编码的是哪些词出现在相同句式中。这是一个真实且有用的信号——它能让近邻查询成为扩展检索词或寻找
# 可替换术语的有效方法；但对于期望距离表示情感一致性的情绪模型来说，它却是错误的特征。
#
# <a id="the-same-machinery-on-portfolios"></a>
#
# ## 将相同机制应用于投资组合
#
# `02_asset_embeddings` 并未改造这项技术以适配资产，而是在另一种语料上运行相同的方法。两者的对应关系一一对应：
#
# | 这里 | 那里 |
# |---|---|
# | 一个句子 | 一位申报者的投资组合 |
# | 句子中的一个词 | 投资组合中持有的一只股票 |
# | 同一句子中的词会被推向彼此 | 同一机构持有的股票会被推向彼此 |
# | 近邻词可用于寻找可替换词 | 近邻股票可用于寻找可替换股票 |
#
# 将方法迁移过去时，本 Notebook 的发现也随之成立：共同持有不代表表现相似，正如共同出现不代表含义相似；
# 管理者作为配对交易同时持有两只股票，恰恰是因为预期它们会朝不同方向变动。下一 Notebook 要回答的问题是：
# 资产嵌入衡量的是这两种关系中的哪一种？
#
# <a id="what-static-embeddings-do-not-encode"></a>
#
# ## 静态嵌入没有编码的内容
#
# 以下四项局限按其造成的影响排列。每一项讨论的都是向量几何本身表达了什么，而不是基于它最终能够构建什么。
#
# 1. **该空间中没有表示情感倾向的方向。** 上文已展示：距离度量的是可互换的用法，因此 `profit` 和 `loss`
#    会彼此接近。使用标注句子训练的监督分类器仍能将它们区分开来——`03_sentiment_evolution` 正是在平均
#    向量上这样做的——因为即使两个向量彼此接近，它们仍是不同的点。需要由标签提供的正是情感方向，因此，
#    仅按相似度排序的无监督方法会混淆二者。
# 2. **每个词只有一个向量，不区分其含义。** 公司名称 `Apple` 和水果 `apple` 会被平均到同一个点；表示费用
#    的 `charge` 和表示指控的 `charge` 也是如此。单靠向量无法判断某次出现使用的是哪个词义，因此下游模型必须
#    读取周围词语才能区分；下方的上下文模型从构造上就能做到这一点，而非事后补救。
# 3. **模型无法表示从未见过的词。** 上个月才上市的股票代码、语料中没有的专业术语以及拼写错误都会成为未登录词，
#    完全没有向量，而不只是向量质量较差。
# 4. **无法表示词语之上的组合。** “Net loss narrowed”表达了正面含义，但这三个词单独都无法表达这一含义。对三者取
#    平均或求和会忽略顺序和否定，因此组合含义必须由下游模型学习，而不是由词向量直接提供。
#
# 第 10.4 节的上下文模型改变了被编码的内容，而不只是改变其上能够学习的内容：一个词的向量会随它所在句子
# 而变化，从而解决前三项局限；模型还会为句子本身生成向量，从而解决第四项局限。
#
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **共同出现关系衡量的是主题，而非含义。** 如果两个词出现在相同句式中，模型就会将它们放在一起。阅读近邻
#    列表时，应理解为“用法相似”，并在将其用作特征前检查目标词的反义词。
# 2. **分词器也是模型的一部分。** 保留数字词元，会让货币片段成为语料中最重要词语的近邻。在判断向量含义之前，
#    先决定如何定义词元。
# 3. **语料规模带来精度，领域语料带来覆盖。** 大型通用模型能够区分小型模型混淆的词；小型领域模型则读过大型
#    模型未见过的句子。两者不可互相替代，关键是你的任务可以容忍哪一种局限。
# 4. **复现结果需要牺牲工作线程。** 使用多个训练线程后，更新顺序由操作系统决定，结果也就不再由随机种子决定。

# %% [markdown]
# 训练得到的模型和简短摘要会写入本章的输出目录。其他 Notebook 不会读取这些文件：`02_asset_embeddings` 会
# 使用投资组合自行训练模型，`03_sentiment_evolution` 则会下载预训练向量。因此，保留这些文件是为了让读者在
# 不重复训练的情况下加载并探查向量。


# %%
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "word2vec"
output_dir.mkdir(parents=True, exist_ok=True)
model.save(str(output_dir / "word2vec_financial.model"))
print(f"Model saved to: {output_dir / 'word2vec_financial.model'}")

results_file = output_dir / "results.md"
algorithm = "Skip-gram" if w2v_config["sg"] else "CBOW"
with open(results_file, "w") as f:
    f.write("# Word2Vec training results\n\n")
    f.write("## Configuration\n")
    f.write(f"- Training data: Financial PhraseBank ({len(sentences):,} sentences)\n")
    f.write(f"- Vocabulary size: {len(model.wv):,}\n")
    f.write(f"- Embedding dimension: {model.wv.vector_size}\n")
    f.write(f"- Context window: {w2v_config['window']}\n")
    f.write(f"- Algorithm: {algorithm} with {w2v_config['negative']} negative samples\n\n")
    f.write("## What the vectors encode\n")
    f.write("Co-occurrence, which is topic rather than meaning. On this corpus the nearest\n")
    f.write("neighbor of `profit` is `loss`, because the two are reported in identical\n")
    f.write("sentence frames. Treat a neighbor list as evidence of interchangeable usage.\n")

print(f"Results saved to: {results_file}")
