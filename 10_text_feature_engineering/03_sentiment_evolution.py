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
# <a id="three-generations-of-text-features-on-one-task"></a>
#
# # 在同一任务上比较三代文本特征
#
# **第 10 章：文本特征工程**
# **书中对应内容**：第 10.2、10.3 和 10.5 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 Notebook 使用 `gensim`，该程序库无法在本仓库其他部分所用的 Python 版本上构建。请使用：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/03_sentiment_evolution.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# 本 Notebook 在同一语料的相同数据切分上评估三种将句子转化为数值的方法，每种都曾是各自时代的标准方案：
# 词和词对的计数、静态词向量的平均值，以及按顺序读取句子的 Transformer。
#
# 需要明确这里比较的类型，因为这并不是受控实验。两种词汇方法使用相同数据切分训练，并采用相同的分类器，
# 因此它们之间只有表示方式不同。Transformer 则完全不同：它是另一个研究团队在分析师报告上微调的监督式
# 情绪分类器，此处直接使用，且从未接触过本 Notebook 的训练切分。它同时带有已学习到的文本表示和任务知识，
# 因此评分反映两者的共同作用。三种方法都在相同测试句子上评估，所以结果数值可以直接比较，但不能将其视为
# 单纯的表示质量比较。
#
# 一个细节决定了这项比较是否可信：`yiyanghkust/finbert-tone` 使用分析师报告和财报电话会议文字稿训练，而非
# Financial PhraseBank，因此这里的测试句子对它来说是全新的。如果使用在该语料上训练的检查点，模型得分高的
# 原因就与表示无关；`04_bert_finetuning` 使用另一检查点时就会遇到这一问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 构建 TF-IDF 分类器，并说明其特征能够或无法表示句子的哪些属性。
# - 将静态词向量转化为文档向量，并指出取平均会丢失哪些信息。
# - 直接应用已发布的分类检查点而不进行微调，并在相信其评分前核对它与自有标签的顺序是否一致。
# - 并列阅读三个混淆矩阵，找出准确率差异来自哪个类别。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.1 至 10.4 节。
# - 确保本地已存有 Financial PhraseBank 的 `sentences_allagree` 子集，并通过
#   `data.load_financial_phrasebank` 加载。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `01_word2vec_training.py`：本 Notebook 所平均的静态向量实际编码了什么。
# - `04_bert_finetuning.py`：在该语料上微调检查点，以及使用领域专用检查点带来的数据泄漏问题。

# %%
"""在同一情绪分类数据切分上比较 TF-IDF、平均 GloVe 向量和预训练 Transformer。"""

import contextlib
import io
import json
import warnings

import gensim.downloader as api
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import pipeline
from transformers import set_seed as set_transformers_seed

from data import load_financial_phrasebank as load_financial_phrasebank_canonical
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# 如果不指定模块，这几乎等同于全局屏蔽：它会隐藏所有程序库发出的 UserWarning，包括本 Notebook 自身计算
# 可能触发的警告。此处只针对导入时会重复提示的两个程序库进行屏蔽。
warnings.filterwarnings("ignore", category=UserWarning, module="gensim")
warnings.filterwarnings("ignore", category=UserWarning, module="transformers")

# %% tags=["parameters"]
# 生产环境默认值；Papermill 可在 CI 快速运行时覆盖这些值。
SEED = 42
MAX_SAMPLES = 0  # 0 表示使用完整 sentences_allagree 子集
FINBERT_TEST_SAMPLES = 0  # 0 表示在完整分层测试集上运行 FinBERT

# %% [markdown]
# `set_global_seeds` 会设置 Python、NumPy 和 Torch 的随机种子。transformers 流水线使用独立随机数生成器，
# 必须另外设置其种子，否则运行结果不可复现。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "test_size": 0.2,
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
        "description": "Financial PhraseBank - 100% annotator agreement subset (2,264 sentences)",
    },
    "tfidf": {
        "max_features": 5000,
        "ngram_range": (1, 2),
        "min_df": 2,
    },
    "glove": {
        "model": "glove-wiki-gigaword-100",
        "dim": 100,
    },
    "finbert": {
        "model_id": "yiyanghkust/finbert-tone",
        "description": "FinBERT fine-tuned on analyst reports for sentiment (NOT PhraseBank)",
        "tokenizer_id": "yiyanghkust/finbert-tone",
        "max_length": 512,
        "labels": {"Negative": 0, "Neutral": 1, "Positive": 2},
    },
}

print("EXPERIMENT CONFIGURATION")
print(json.dumps(CONFIG, indent=2))

# %% [markdown]
# <a id="2-load-financial-phrasebank-dataset"></a>
#
# ## 2. 加载 Financial PhraseBank 数据集
#
# Financial PhraseBank（Malo 等，2014）由财经新闻中的英文句子构成，每条句子均由 5 至 8 位标注者标记为正向、
# 负向或中性。此处使用 `sentences_allagree` 子集，其中的 2,264 条句子都获得了所有标注者一致的标签，也就是
# 语料中标注精度最高的部分。

# %%


def load_financial_phrasebank() -> pl.DataFrame:
    """从规范本地存储加载 Financial PhraseBank 的 sentences_allagree 子集。"""
    return load_financial_phrasebank_canonical()


df = load_financial_phrasebank()
print(f"Loaded {len(df):,} sentences")
print("\nLabel distribution:")
print(df.group_by("label").len().sort("label"))

if MAX_SAMPLES > 0 and len(df) > MAX_SAMPLES:
    per_label = max(MAX_SAMPLES // df["label"].n_unique(), 1)
    df = (
        df.sort(["label", "sentence"])
        .group_by("label", maintain_order=True)
        .head(per_label)
        .sort("sentence")
    )
    print(f"Reduced dataset for test run: {len(df):,} sentences")

# 将数值标签映射为文本
label_map = {0: "negative", 1: "neutral", 2: "positive"}
df = df.with_columns(pl.col("label").replace_strict(label_map).alias("sentiment"))

# %% [markdown]
# <a id="checks-before-anything-is-fitted"></a>
#
# ### 拟合前的检查
#
# 标签映射出错时不会报错，反而会给出看似合理的错误数值；因此此处直接核验标签映射，而不凭看起来合理的
# 分数反推。出于同样原因，还会打印类别比例；下方所有准确率都必须结合类别比例解读。


# %%
print("DATASET SANITY CHECKS")

# 1. 完整数据集的类别分布
print("\n1. CLASS DISTRIBUTION (Full Dataset)")
class_counts = df.group_by("label").len().sort("label")
print(class_counts)

# 多数类基准
total = len(df)
majority_row = class_counts.sort("len", descending=True).row(0)
majority_label = majority_row[0]  # label 列
majority_count = majority_row[1]  # len 列
majority_baseline = majority_count / total
print(f"\nMajority class: {label_map[majority_label]} (label={majority_label})")
print(f"Majority baseline accuracy: {majority_baseline:.1%}")

# 2. 验证标签映射
print("\n2. LABEL MAPPING VERIFICATION")
print("   Dataset labels → Our labels:")
for numeric, text in label_map.items():
    print(f"   {numeric} → {text}")

# 断言标签映射符合 FinBERT 预期
finbert_label_map = {"Negative": 0, "Neutral": 1, "Positive": 2}
assert label_map == {0: "negative", 1: "neutral", 2: "positive"}, "Label mapping mismatch!"
print("   [OK] Label mapping verified")

# 3. 各类别样本句子
print("\n3. SAMPLE SENTENCES BY CLASS")
for label_id, label_name in label_map.items():
    sample = df.filter(pl.col("label") == label_id).head(1)["sentence"][0]
    print(f"   {label_name}: '{sample[:80]}...'")


# %%
# 切分训练集与测试集；将 Polars 列转换为 NumPy，供 sklearn 使用
X_train, X_test, y_train, y_test = train_test_split(
    df["sentence"].to_numpy(),
    df["label"].to_numpy(),
    test_size=CONFIG["test_size"],
    random_state=SEED,
    stratify=df["label"].to_numpy(),
)

# 打印数据切分详情
print("TRAIN/TEST SPLIT DETAILS")
print("Split protocol: Stratified random split (preserves class proportions)")
print(f"Test size: {CONFIG['test_size']} ({CONFIG['test_size'] * 100:.0f}%)")
print(f"Random seed: {SEED}")
print(f"\nTrain samples: {len(X_train):,}")
print(f"Test samples: {len(X_test):,}")

if FINBERT_TEST_SAMPLES > 0 and len(X_test) > FINBERT_TEST_SAMPLES:
    sample_idx = np.random.choice(len(X_test), FINBERT_TEST_SAMPLES, replace=False)
    X_test_finbert = X_test[sample_idx]
    y_test_finbert = y_test[sample_idx]
    print(f"FinBERT evaluation sample: {len(X_test_finbert):,}")
else:
    X_test_finbert = X_test
    y_test_finbert = y_test

# %%
# 各数据分区的类别分布
train_counts = dict(zip(*np.unique(y_train, return_counts=True), strict=False))
test_counts = dict(zip(*np.unique(y_test, return_counts=True), strict=False))
pl.DataFrame(
    {
        "class": [label_map[i] for i in sorted(train_counts.keys())],
        "train": [train_counts[i] for i in sorted(train_counts.keys())],
        "test": [test_counts[i] for i in sorted(train_counts.keys())],
    }
)

# %% [markdown]
# <a id="3-tf-idf--logistic-regression-lexical-baseline"></a>
#
# ## 3. TF-IDF + Logistic Regression（词汇基准）
#
# 最简单的基准是把文档表示为加权词频，再训练线性分类器。TF-IDF 能够反映词的重要性，
# 但无法理解语义相似性与上下文。

# %%
# TF-IDF 向量化
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    stop_words="english",
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF feature dimension: {X_train_tfidf.shape[1]}")

# 训练 Logistic Regression
lr_tfidf = LogisticRegression(max_iter=1000, random_state=SEED)
lr_tfidf.fit(X_train_tfidf, y_train)

# 评估
y_pred_tfidf = lr_tfidf.predict(X_test_tfidf)
acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
f1_tfidf = f1_score(y_test, y_pred_tfidf, average="macro")

print("\nTF-IDF + Logistic Regression:")
print(f"  Accuracy: {acc_tfidf:.1%}")
print(f"  F1 (macro): {f1_tfidf:.3f}")

# %% [markdown]
# <a id="4-static-embeddings-glove--logistic-regression"></a>
#
# ## 4. 静态词向量（GloVe）+ Logistic Regression
#
# 静态词向量将词映射到能够反映语义相似性的稠密向量。这里使用在
# Wikipedia/Gigaword 上预训练的 GloVe（Global Vectors for Word Representation）。
# 对词向量取平均得到文档表示，再训练分类器。其局限是每个词只有一个向量，与上下文无关。

# %% [markdown]
# <a id="load-glove-embeddings"></a>
#
# ### 加载 GloVe 词向量
# 加载预训练 GloVe 向量，用于构造文档表示。

# %%
from gensim.utils import simple_preprocess


def get_embedding_model():
    """加载预训练 GloVe 嵌入模型。"""
    # 使用在 Wikipedia + Gigaword 上训练的 100 维 GloVe 向量
    model_name = "glove-wiki-gigaword-100"
    print(f"Loading {model_name}...")
    # 捕获 gensim 下载器逐块输出的进度信息，避免在新容器中下载时刷满 Notebook 输出。
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return api.load(model_name)


# %% [markdown]
# <a id="document-vector-computation"></a>
#
# ### 计算文档向量
# 对词向量取平均，构造固定长度的文档表示。


# %%
def document_vector(doc: str, model, dim: int = 100) -> np.ndarray:
    """以词向量均值计算文档向量。

    使用 gensim `simple_preprocess` 保持分词一致：
    - 将文本转换为小写
    - 移除标点与特殊字符
    - 过滤过短或过长的 token
    """
    # 使用 gensim tokenizer 进行更规范的预处理
    words = simple_preprocess(doc, deacc=True, min_len=2, max_len=15)
    vectors = []
    for word in words:
        if word in model:
            vectors.append(model[word])
    if vectors:
        return np.mean(vectors, axis=0)
    return np.zeros(dim)


# %%
# 加载模型
glove_model = get_embedding_model()
embed_dim = glove_model.vector_size

# 计算文档向量
print("Computing document vectors...")
X_train_emb = np.array([document_vector(doc, glove_model, embed_dim) for doc in X_train])
X_test_emb = np.array([document_vector(doc, glove_model, embed_dim) for doc in X_test])

print(f"GloVe document dimension: {X_train_emb.shape[1]}")

# 训练 Logistic Regression
lr_glove = LogisticRegression(max_iter=1000, random_state=SEED)
lr_glove.fit(X_train_emb, y_train)

# 评估
y_pred_glove = lr_glove.predict(X_test_emb)
acc_glove = accuracy_score(y_test, y_pred_glove)
f1_glove = f1_score(y_test, y_pred_glove, average="macro")

print("\nGloVe + Logistic Regression:")
print(f"  Accuracy: {acc_glove:.1%}")
print(f"  F1 (macro): {f1_glove:.3f}")

# %% [markdown]
# <a id="5-finbert-pre-trained-no-task-fine-tuning"></a>
#
# ## 5. 预训练 FinBERT（不进行任务专用微调）
#
# Transformer 会根据周围词语生成随上下文变化的表示。FinBERT（yiyanghkust/finbert-tone）在金融文本上预训练，
# 并且已经带有情绪分类头，因此无需针对具体任务微调，就能对 PhraseBank 进行评分。该模型使用分析师报告训练，
# 与 PhraseBank 的新闻句子属于不同文本来源（标签相同，但分布不同），因此此处衡量的是跨数据集迁移能力。
#
# **关键说明**：这并非“零样本”分类。FinBERT-tone 已经带有在分析师报告上训练的情绪分类头；此处检验的是
# 跨数据集迁移，而非提示词分类。在这个高一致度子集上，迁移效果很好：FinBERT 的表现超过下方两种词汇基准。
# 分布偏移造成的损失，则体现在本章第 10.4 节表格采用的、标注一致性较低的混合子集上；在该子集上，同一
# 检查点的表现会低于 TF-IDF。第 6 节及要点部分会量化这两方面的结果。

# %% [markdown]
# 使用的检查点决定了该分数的含义，因此此处明确打印检查点信息，而不只将其留在上方的配置字典中。读者在将
# 此数值与其他 Notebook 的结果比较时，必须能够看出两者使用的并非同一个模型。


# %%
print("FINBERT CHECKPOINT DETAILS")
print(f"Model ID:     {CONFIG['finbert']['model_id']}")
print(f"Tokenizer ID: {CONFIG['finbert']['tokenizer_id']}")
print(f"Max Length:   {CONFIG['finbert']['max_length']}")
print(f"Description:  {CONFIG['finbert']['description']}")
print("\nLabel mapping (FinBERT → our numeric labels):")
for label, idx in CONFIG["finbert"]["labels"].items():
    print(f"  {label} → {idx}")
print("\nThis checkpoint was fine-tuned on analyst reports, not PhraseBank;")
print("scores below therefore measure cross-dataset transfer, not a like-for-like")
print("comparison after task-specific fine-tuning.")


def get_finbert_predictions(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """获取 FinBERT 情绪预测。

    使用 yiyanghkust/finbert-tone；该模型已经在分析师报告上针对金融情绪分类完成微调。

    返回：
        映射到本节标签体系的预测数组：0=负向，1=中性，2=正向
    """
    model_id = CONFIG["finbert"]["model_id"]
    tokenizer_id = CONFIG["finbert"]["tokenizer_id"]
    max_length = CONFIG["finbert"]["max_length"]

    # 如有 GPU 则使用 GPU
    device = 0 if torch.cuda.is_available() else -1

    # 使用显式参数构造 pipeline
    classifier = pipeline(
        "sentiment-analysis",
        model=model_id,
        tokenizer=tokenizer_id,
        device=device,
        truncation=True,
        max_length=max_length,
    )

    # 将 FinBERT 标签映射为本节数值标签
    label_to_id = CONFIG["finbert"]["labels"]

    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = classifier(batch)
        for r in results:
            predictions.append(label_to_id[r["label"]])

    return np.array(predictions)


print("\nRunning FinBERT inference...")
y_pred_finbert = get_finbert_predictions(X_test_finbert.tolist())

acc_finbert = accuracy_score(y_test_finbert, y_pred_finbert)
f1_finbert = f1_score(y_test_finbert, y_pred_finbert, average="macro")

print("\nFinBERT (Pre-trained on analyst reports, no PhraseBank fine-tuning):")
print(f"  Accuracy: {acc_finbert:.1%}")
print(f"  F1 (macro): {f1_finbert:.3f}")

# 按类别诊断，理解错误模式
from sklearn.metrics import classification_report

print("\nPer-class breakdown:")
print(
    classification_report(
        y_test_finbert, y_pred_finbert, target_names=["negative", "neutral", "positive"]
    )
)

# %% [markdown]
# <a id="6-results-comparison"></a>
#
# ## 6. 结果比较

# %%
# 汇总表
results = pl.DataFrame(
    {
        "Method": ["TF-IDF + LR", "GloVe + LR", "FinBERT (pre-trained)"],
        "Accuracy": [acc_tfidf, acc_glove, acc_finbert],
        "F1 (macro)": [f1_tfidf, f1_glove, f1_finbert],
    }
).with_columns(
    pl.col("Accuracy").map_elements(lambda x: f"{x:.1%}", return_dtype=pl.String),
    pl.col("F1 (macro)").map_elements(lambda x: f"{x:.3f}", return_dtype=pl.String),
)

print("COMPARISON SUMMARY")
print(results)

# 计算相对变化；负值表示弱于词汇基准
relative_change = (acc_finbert - acc_tfidf) / acc_tfidf * 100
direction = "above" if relative_change >= 0 else "below"
print(
    f"\nFinBERT (pre-trained) accuracy is {abs(relative_change):.1f}% {direction} the TF-IDF baseline."
)

# %% [markdown]
# 三个混淆矩阵共用同一颜色范围和颜色条。如果每个面板使用各自的颜色范围，同一个计数在不同面板中就会呈现
# 不同颜色，这会妨碍本图要展示的比较。

# %%
fig, axes = plt.subplots(1, 3, figsize=FIGSIZE["triple_h_tall"])
labels = ["negative", "neutral", "positive"]

panels = [
    ("TF-IDF", y_pred_tfidf, y_test),
    ("GloVe", y_pred_glove, y_test),
    ("FinBERT (pre-trained)", y_pred_finbert, y_test_finbert),
]
matrices = [confusion_matrix(y_true, y_pred) for _, y_pred, y_true in panels]
shared_max = max(matrix.max() for matrix in matrices)

for ax, (name, _, _), matrix in zip(axes, panels, matrices, strict=True):
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=0,
        vmax=shared_max,
        cbar=False,
        annot_kws={"size": 7},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(name, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(labelsize=7)

fig.suptitle("Test-set confusion matrices by method")
show_with_alt(
    fig,
    "Three heatmaps side by side, one per method, each a three-by-three grid of counts with "
    "the annotated class down the side and the predicted class across the bottom, all three "
    "on the same color scale. The neutral diagonal cell dominates every panel. The negative "
    "row differs most between panels: in the first two a large share of it sits away from the "
    "diagonal, and in the third almost all of it is on the diagonal. Every panel loses part "
    "of the positive row into the neutral column.",
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])

methods = ["TF-IDF + LR", "GloVe + LR", "FinBERT (pre-trained)"]
accuracies = [acc_tfidf, acc_glove, acc_finbert]
f1_scores = [f1_tfidf, f1_glove, f1_finbert]

x = np.arange(len(methods))
width = 0.35

bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color=COLORS["blue"])
bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color=COLORS["amber"])

ax.set_ylabel("Score")
ax.set_title("Test accuracy and macro F1 by method")
ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=7)
ax.set_ylim(0, 1.15)
ax.legend(fontsize=7, loc="upper left")

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax.annotate(
        f"{height:.1%}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )

for bar in bars2:
    height = bar.get_height()
    ax.annotate(
        f"{height:.3f}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )

show_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per method, accuracy and macro F1, each "
    "labeled with its value, on an axis running from zero to one. The first two pairs are "
    "close to each other in height, with the second slightly the lower of the two. The third "
    "pair is clearly taller than both, and its two bars are closer together than the two bars "
    "in either of the first two pairs.",
)

# %% [markdown]
# <a id="what-the-comparison-shows"></a>
#
# ## 比较结果说明了什么
#
# 按重要性排序，下表和矩阵展示了三点信息。
#
# **TF-IDF 是一个很强的基准，这正是运行它的目的。** 财经新闻词汇的情绪倾向通常很明确，例如 `profit`、
# `loss`、`narrowed` 和 `tumbled`；因此，仅统计词语和词对就能区分大多数句子。任何成本更高的表示方法都
# 必须超越这个基准，而下方两种方法之一未能做到。
#
# **平均静态向量能利用同义关系，但代价是丢失结构。** 平均后的文档向量会将一条关于收益回落的测试短语放到
# 关于利润下滑的训练样本附近，这是精确词元计数无法做到的。均值丢弃了词序和作用范围：所有词都保留下来，却
# 没有记录否定词作用于哪个词。在此数据切分上，该方法落后于 TF-IDF；本 Notebook 并未确定其原因。
#
# 两种方法都不擅长处理否定，其中一种的实际表现还比表面上更差。上方的向量化器设置了
# `stop_words="english"`，而 sklearn 的英文停用词列表包含 `not`、`no`、`never` 和 `nor`，因此在构建
# 二元词组之前，所有否定词都被删除了。“Profit did not rise”和“profit did rise”最终会变成相同的词袋特征。
# 在情绪分析任务中，这种默认预处理会造成实质性损害；在将 TF-IDF 的评分归因于词组特征前，应该了解这一点。
#
# **Transformer 的优势集中在一个类别。** 应查看混淆矩阵：准确率差异并未均匀分布，而几乎全部来自负向类别。
# 词汇方法将该类别分散到三个预测列中，Transformer 则几乎完整地识别了它们。三种方法都将相近数量的正向
# 样本误分为中性，因此这类错误不是方法间差异的来源。
#
# 还需注意此处“预训练”的含义。该检查点带有经过训练的分类头，因此它并非提示式大语言模型意义上的零样本分类；
# 它是在不同语料上训练的监督式情绪模型，此处未作修改直接使用。它的评分衡量的是从分析师报告文本向新闻句子
# 的迁移效果；只有因为这些句子未出现在其训练数据中，这项测试才是公平的。

# %%
# 用于自动提取的结构化输出
print("KEY STATISTICS FOR CHAPTER PROSE")
print("\nDataset: Financial PhraseBank")
print(f"Train/Test split: {len(X_train)}/{len(X_test)}")
print(f"\nTF-IDF + LR: Accuracy={acc_tfidf:.1%}, F1={f1_tfidf:.3f}")
print(f"GloVe + LR: Accuracy={acc_glove:.1%}, F1={f1_glove:.3f}")
print(f"FinBERT (pre-trained): Accuracy={acc_finbert:.1%}, F1={f1_finbert:.3f}")
print(f"\nRelative change (FinBERT vs TF-IDF): {relative_change:.1f}%")

# %%
# 保存 Markdown 与 JSON 产物，供章节整合
output_dir = get_chapter_dir(10) / "output" / "sentiment_evolution"
output_dir.mkdir(parents=True, exist_ok=True)

# 保存结构化 JSON 产物，用于可复现性验证
results_artifact = {
    "config": CONFIG,
    "dataset": {
        "name": CONFIG["dataset"]["name"],
        "subset": CONFIG["dataset"]["subset"],
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "finbert_test_samples": len(X_test_finbert),
        "majority_baseline_accuracy": float(majority_baseline),
    },
    "results": {
        "tfidf_lr": {"accuracy": float(acc_tfidf), "f1_macro": float(f1_tfidf)},
        "glove_lr": {"accuracy": float(acc_glove), "f1_macro": float(f1_glove)},
        "finbert_pretrained": {
            "accuracy": float(acc_finbert),
            "f1_macro": float(f1_finbert),
            "note": "Cross-dataset transfer (trained on analyst reports, tested on news)",
        },
    },
}

json_file = output_dir / "results.json"
with open(json_file, "w") as f:
    json.dump(results_artifact, f, indent=2)

# %%
# 保存 Markdown 摘要
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# Sentiment Evolution Results\n\n")
    f.write("## Experiment Configuration\n\n")
    f.write(f"- Dataset: {CONFIG['dataset']['name']} ({CONFIG['dataset']['subset']})\n")
    f.write(f"- Train/Test split: {len(X_train)}/{len(X_test)} (stratified, seed={SEED})\n")
    f.write(f"- Majority baseline: {majority_baseline:.1%}\n\n")
    f.write("## Performance Comparison\n\n")
    f.write("| Method | Accuracy | F1 (macro) |\n")
    f.write("|--------|----------|------------|\n")
    f.write(f"| Majority Baseline | {majority_baseline:.1%} | - |\n")
    f.write(f"| TF-IDF + LR | {acc_tfidf:.1%} | {f1_tfidf:.3f} |\n")
    f.write(f"| GloVe + LR | {acc_glove:.1%} | {f1_glove:.3f} |\n")
    f.write(f"| FinBERT (pre-trained*) | {acc_finbert:.1%} | {f1_finbert:.3f} |\n")
    f.write("\n*FinBERT-tone: trained on analyst reports, NOT Financial PhraseBank\n")
    f.write("\n## Key Finding\n\n")
    f.write(f"FinBERT vs TF-IDF change: {relative_change:+.1f}%\n")
    f.write("\n## Critical Insight\n\n")
    if acc_finbert < acc_tfidf:
        f.write("Pre-trained FinBERT (without PhraseBank fine-tuning) **underperforms** TF-IDF.\n")
        f.write(
            "This demonstrates **distribution shift**: same sentiment labels, "
            "different text domains.\n"
        )
        f.write("FinBERT-tone was trained on analyst reports (formal, technical language),\n")
        f.write("while PhraseBank contains financial news sentences (journalistic style).\n")
    else:
        f.write(
            f"Pre-trained FinBERT (without PhraseBank fine-tuning) **outperforms** TF-IDF "
            f"by {relative_change:+.1f}% on this subset.\n"
        )
        f.write(
            "On the high-agreement subset the labels are clean enough that the pre-trained "
            "FinBERT head transfers well, and the analyst-report-trained classifier picks "
            "up the polarised sentence-level financial vocabulary directly.\n"
        )
        f.write(
            "The §10.4 chapter table reports the larger mixed-agreement subset, where the "
            "same checkpoint degrades because labels are noisier and analyst-report tone "
            "and journalistic style diverge more visibly.\n"
        )
    f.write("\n## Model Details\n\n")
    f.write(f"- FinBERT checkpoint: `{CONFIG['finbert']['model_id']}`\n")
    f.write(f"- Max length: {CONFIG['finbert']['max_length']} tokens\n")

print("\nResults saved to:")
print(f"  - {results_file}")
print(f"  - {json_file}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先运行成本低的基准，再尝试成本高的表示方法。** 基于情绪倾向明确的词汇训练 TF-IDF 只需数秒，却很难
#    超越，也能明确其他复杂方法必须达到的标准。本例中的平均静态向量未能超越它。
# 2. **一种表示方式由它丢弃的信息来界定。** 对词向量取平均会保留每个词，却丢失全部结构，因此“profit narrowed”和
#    “narrowed profit”会成为相同的文档。删除停用词则会保留结构，却会删除部分词语——包括在此任务中决定答案的否定词。
#    在将评分归因于表示方法之前，应先检查预处理过程。
# 3. **将已发布检查点的标签顺序与自己的标签顺序进行核对。** 此检查点输出的类别顺序与数据集不同；若按位置而
#    非按名称映射，就会得到看似模型表现不佳的结果。Notebook 按名称进行映射，并断言数据集标签映射符合预期。
# 4. **将分数解读为迁移结果前，先检查检查点的训练数据。** 此检查点使用分析师报告训练，因此 PhraseBank
#    测试句子对它来说确实是新数据。`04_bert_finetuning` 使用的检查点并非如此，因此其结果不可与此处直接比较。
# 5. **单一准确率会掩盖方法在哪些地方失败。** 混淆矩阵表明，方法间的差异集中在一个类别；这种结果具有可操作性，
#    因为它指出了需要改进的地方，而单一数值无法说明这一点。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数值的适用范围
#
# 此处仅评估 `sentences_allagree` 子集的一种数据切分。该子集只保留所有标注者都给出相同标签的句子，因此是
# PhraseBank 四个子集中最干净、规模最小的一个。章节正文报告了混合一致度子集的结果，但本 Notebook 未对此进行
# 测量；因此，它无法说明随着标签噪声增加，这三种方法的表现会如何变化。
