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
# # 情绪分析方法演进：TF-IDF → Word2Vec → Transformer
#
# **第 10 章：从文本到特征，Transformer 的突破**
# **对应小节**：概念讨论见第 10.2、10.3 与 10.5 节
#
# **Docker 镜像**：`ml4t-py312`
#
# > **需要 Docker**：本 notebook 使用尚不支持 Python 3.14 的 `gensim`。
# > 运行命令如下：
# > ```bash
# > docker compose --profile py312 run --rm py312 python 10_text_feature_engineering/03_sentiment_evolution.py
# > ```
#
# ## 目的
# 本 notebook 通过 Financial PhraseBank 数据集上的三种方法，展示情绪分类中文本表示的
# 演进过程。每一代 NLP 技术都针对前一代的局限进行改进，最终发展到基于 Transformer
# 的模型。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 为文档分类实现 TF-IDF 向量化
# - 使用预训练静态词向量 GloVe 构造文档级特征
# - 在不进行任务专用 fine-tuning 的情况下应用预训练 Transformer FinBERT
# - 比较不同 NLP 范式的 Accuracy 与 F1
# - 解读混淆矩阵，识别各类别特定的错误
# - 理解预训练模型在新任务上为什么需要 fine-tuning
#
# ## 前置内容
# - 本章第 10.1-10.4 节：TF-IDF、静态词向量与 Transformer
# - 本地 Financial PhraseBank `sentences_allagree` 子集，通过
#   `data.load_financial_phrasebank` 加载
#
# ## 相关 Notebooks
# - `01_word2vec_training.py`：同一语料上的 Skip-gram 机制
# - `04_bert_finetuning.py`：在 PhraseBank 上 fine-tune FinBERT；本 notebook 展示
#   fine-tuning 前的基准

# %%
"""情绪分析方法演进：在 Financial PhraseBank 上比较 TF-IDF、Word2Vec 与 Transformer。"""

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

warnings.filterwarnings("ignore", category=UserWarning)

# %% tags=["parameters"]
# 生产环境默认值；Papermill 可为快速 CI 运行覆盖参数
SEED = 42
MAX_SAMPLES = 0  # 0 表示使用完整 sentences_allagree 子集
FINBERT_TEST_SAMPLES = 0  # 0 表示在完整分层测试集上运行 FinBERT

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch；transformers 的
# Trainer 和 pipeline 使用独立 RNG，需要显式设置随机种子
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "test_size": 0.2,
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
        "description": "Financial PhraseBank — 100% annotator agreement subset (2,264 sentences)",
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

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)

# %% [markdown]
# ## 2. 加载 Financial PhraseBank 数据集
#
# Financial PhraseBank（Malo 等，2014）包含金融新闻中的英文句子，每个句子由 5-8 名
# 标注者标记为正向、负向或中性。本节使用 `sentences_allagree` 子集，即全部标注者选择
# 相同标签的 2,264 个句子，也是语料中标签精度最高的部分。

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

# %%
# ============================================================================
# 合理性检查
# ============================================================================
# 这些检查用于在训练前确认数据与标签映射正确

print("\n" + "=" * 70)
print("DATASET SANITY CHECKS")
print("=" * 70)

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

print("\n" + "=" * 70)

# %%
# 切分训练集与测试集；将 Polars 列转换为 NumPy，供 sklearn 使用
X_train, X_test, y_train, y_test = train_test_split(
    df["sentence"].to_numpy(),
    df["label"].to_numpy(),
    test_size=CONFIG["test_size"],
    random_state=SEED,
    stratify=df["label"].to_numpy(),
)

# 打印切分详情
print("\n" + "=" * 70)
print("TRAIN/TEST SPLIT DETAILS")
print("=" * 70)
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
# ## 4. 静态词向量（GloVe）+ Logistic Regression
#
# 静态词向量将词映射到能够反映语义相似性的稠密向量。这里使用在
# Wikipedia/Gigaword 上预训练的 GloVe（Global Vectors for Word Representation）。
# 对词向量取平均得到文档表示，再训练分类器。其局限是每个词只有一个向量，与上下文无关。

# %% [markdown]
# ### 加载 GloVe 词向量
# 加载预训练 GloVe 向量，用于构造文档表示。

# %%
from gensim.utils import simple_preprocess


def get_embedding_model():
    """加载预训练 GloVe 嵌入模型。"""
    # 使用在 Wikipedia + Gigaword 上训练的 100 维 GloVe 向量
    model_name = "glove-wiki-gigaword-100"
    print(f"Loading {model_name}...")
    return api.load(model_name)


# %% [markdown]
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
# ## 5. 预训练 FinBERT（不进行任务专用 Fine-tuning）
#
# Transformer 学习随周围词变化的上下文表示。FinBERT（yiyanghkust/finbert-tone）在金融
# 文本上预训练，并且已经包含情绪分类 head。不过，该模型使用分析师报告训练，其表达模式
# 不同于 Financial PhraseBank 的新闻句子。两者标签相同（正向/负向/中性），文本分布不同。
#
# **关键说明**：这不是 zero-shot，因为 FinBERT-tone 已经带有在分析师报告上训练的情绪
# 分类 head。本节检验的是不在 PhraseBank 上进行任务专用 fine-tuning 的**跨数据集迁移**。
# 表现较弱说明的是**分布漂移**，而不是模型本身的质量。

# %%
# ============================================================================
# FINBERT CHECKPOINT 标识
# ============================================================================
# 明确记录 checkpoint，便于复现与审查

print("\n" + "=" * 70)
print("FINBERT CHECKPOINT DETAILS")
print("=" * 70)
print(f"Model ID:     {CONFIG['finbert']['model_id']}")
print(f"Tokenizer ID: {CONFIG['finbert']['tokenizer_id']}")
print(f"Max Length:   {CONFIG['finbert']['max_length']}")
print(f"Description:  {CONFIG['finbert']['description']}")
print("\nLabel mapping (FinBERT → our numeric labels):")
for label, idx in CONFIG["finbert"]["labels"].items():
    print(f"  {label} → {idx}")
print("\nThis checkpoint was fine-tuned on analyst reports, not PhraseBank;")
print("differences vs the TF-IDF / GloVe baselines below reflect distribution shift,")
print("not a like-for-like comparison of model quality.")
print("=" * 70)


def get_finbert_predictions(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """获取 FinBERT 情绪预测。

    使用 yiyanghkust/finbert-tone；该模型已经在分析师报告上针对金融情绪分类完成
    fine-tuning。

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

print("\nPer-class breakdown (explains why cross-dataset transfer struggles):")
print(
    classification_report(
        y_test_finbert, y_pred_finbert, target_names=["negative", "neutral", "positive"]
    )
)

# %% [markdown]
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

print("\n" + "=" * 50)
print("COMPARISON SUMMARY")
print("=" * 50)
print(results)
print("=" * 50)

# 计算相对变化；负值表示弱于词汇基准
relative_change = (acc_finbert - acc_tfidf) / acc_tfidf * 100
direction = "above" if relative_change >= 0 else "below"
print(
    f"\nFinBERT (pre-trained) accuracy is {abs(relative_change):.1f}% {direction} the TF-IDF baseline."
)

# %%
# 混淆矩阵
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Sentiment Classification Confusion Matrices", fontsize=12, y=1.02)
labels = ["negative", "neutral", "positive"]

for ax, (name, y_pred) in zip(
    axes,
    [("TF-IDF", y_pred_tfidf), ("GloVe", y_pred_glove), ("FinBERT (pre-trained)", y_pred_finbert)],
    strict=False,
):
    y_true = y_test_finbert if "FinBERT" in name else y_test
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.show()

# %%
# 柱状图比较
fig, ax = plt.subplots(figsize=(8, 5))

methods = ["TF-IDF + LR", "GloVe + LR", "FinBERT (pre-trained)"]
accuracies = [acc_tfidf, acc_glove, acc_finbert]
f1_scores = [f1_tfidf, f1_glove, f1_finbert]

x = np.arange(len(methods))
width = 0.35

bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#0a1628")
bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color="#D4A84B")

ax.set_ylabel("Score")
ax.set_title("Sentiment Classification Method Comparison")
ax.set_xticks(x)
ax.set_xticklabels(methods)
ax.legend()
ax.set_ylim(0, 1)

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

plt.show()

# %% [markdown]
# ## 比较结果说明
#
# 上表是第 10.1、10.2 节的主要结果，也是第 10.4 节的引入。需要关注三种模式：
#
# - **TF-IDF + Logistic Regression** 是较强基准。加入 bigram 并移除 stop word 后，
#   单凭词汇信号即可正确分类大多数句子，因为金融新闻词汇（`profit`、`loss`、
#   `revenue`、`narrowed`、`tumbled`）具有明显极性。
# - **GloVe 均值加入语义相似性**：同义词会聚集，因此留出短语“earnings retreated”
#   可以利用训练样本“profits falling”的邻近关系。相对于 TF-IDF 的提升有限，因为文档
#   向量均值会丢失词序与否定信息。
# - **不进行任务专用 fine-tuning 的 FinBERT-tone** 表现高度依赖 PhraseBank 子集。
#   在 `sentences_allagree` 上，即本 notebook 使用、全部标注者一致的句子，FinBERT
#   优于两个词汇基准，因为高一致性标签最干净，预训练分类 head 能够较好迁移。在第
#   10.4 节表格采用的更大混合一致性子集上，FinBERT 弱于 TF-IDF。同一 checkpoint
#   在噪声更大的标签上退化，因为其训练分布是分析师报告语气，而不是新闻写作语气。
#   这属于“预训练但没有任务专用 fine-tuning”，不是 prompted LLM 语境中的 zero-shot，
#   因为分类 head 已经存在。
#
# 后续代码单元使用实际运行结果量化各项差异；`04_bert_finetuning.py` 会展示
# fine-tuning 在更难的混合一致性子集上能够恢复多少表现。

# %%
# 供自动提取的结构化输出
print("=" * 70)
print("KEY STATISTICS FOR CHAPTER PROSE")
print("=" * 70)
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
# ## 要点
#
# 1. **TF-IDF + Logistic Regression** 在本次 `sentences_allagree` 切分上达到
#    83.2% Accuracy 与 0.742 macro F1，为嵌入方法设定了较强基准。
#
# 2. **GloVe 均值在该切分上未超过 TF-IDF**，Accuracy 为 80.6%，macro F1 为 0.709。
#    静态词向量取平均会丢失词序与否定信息，而 n-gram 特征能够保留这些信息。
#
# 3. **预训练 Transformer 的迁移表现取决于子集**：在本节高一致性 PhraseBank 子集上，
#    干净标签体现了预训练价值，FinBERT 优于词汇基准；在第 10.4 节表格使用的更大混合
#    一致性子集上，同一 checkpoint 弱于 TF-IDF。标签噪声上升后，分析师报告训练文本
#    与新闻测试文本之间的分布漂移影响更明显。
#
# 4. **分布漂移是核心问题**：同样使用正向/中性/负向标签，不代表文本分布相同。不同
#    子集的差异说明标签质量与文本领域差异会相互作用。必须同时在目标领域与目标标签
#    质量条件下验证。
#
# **下一步**：`04_bert_finetuning` 展示 fine-tuning 如何改变模型表现。
