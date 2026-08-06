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
# # FinBERT 跨数据集评估：实际检验分布漂移
#
# **第 10 章：从文本到特征，Transformer 的突破**
# **对应小节**：Transformer 与分布漂移见第 10.4 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：ProsusAI/finbert 需要对约 8,000 条标题进行推理。GPU 端到端运行
# > 约需 1 分钟，CPU 则慢 5-10 倍。使用 GPU 加速的命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/06_finbert_cross_dataset.py
# > ```
#
# ## 目的
# 在 FinMarBa 数据集上评估使用 Financial PhraseBank 训练的 ProsusAI/finbert，以演示
# 分布漂移。两个数据集使用相同标签（正向/负向/中性），但文本领域不同：
# - Financial PhraseBank：经过严格筛选的金融新闻句子
# - FinMarBa：根据金融标题对应市场反应得到的情绪
#
# 这说明标签相同并不代表数据分布相同。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 理解样本外评估的重要性
# - 比较领域内与跨领域模型表现
# - 将表现差异解释为模型过度拟合训练数据的证据
# - 理解领域专用模型为什么不能保证完全泛化
#
# ## 前置内容
# - 本章第 10.4 节：Transformer 与分布漂移
# - Hugging Face `datasets` 缓存能够获取 `baptle/financial_headlines_market_based`；
#   约 8,000 行，首次运行时下载
#
# ## 相关 Notebooks
# - `03_sentiment_evolution.py`：在 Financial PhraseBank 上进行领域内比较
# - `04_bert_finetuning.py`：领域内参考值所用的 fine-tuned 基准

# %%
"""FinBERT 跨数据集评估：衡量 Financial PhraseBank 与 FinMarBa 之间的分布漂移。"""

# 1. 环境设置与配置
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import pipeline

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

# Polars 显示配置

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
SAMPLE_SIZE = 10000

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch
set_global_seeds(SEED)

device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {'GPU' if device == 0 else 'CPU'}")


# %% [markdown]
# ## 2. 加载 FinMarBa 数据集
#
# FinMarBa（Financial Market-Based）是 2025 年发布的数据集，包含 61,252 条金融标题。
# 标签根据真实市场反应生成，而不是由人工标注，为 FinBERT 提供更客观的标签与真正的
# 样本外评估。
#
# **与 Financial PhraseBank 的主要差异：**
# - 基于市场的客观标签与人工主观标注
# - 约 61,000 个样本与约 4,800 个样本
# - FinBERT（ProsusAI/finbert）未使用该数据训练


# %%
def load_finmarba_dataset(sample_size: int = 10000) -> pl.DataFrame:
    """从 Hugging Face 加载 FinMarBa 数据集。

    参数：
        sample_size：使用的样本数；数据集超过 60,000 个样本。设为 0 表示全部使用。

    异常：
        RuntimeError：数据集因网络错误等原因无法加载时抛出
    """
    try:
        # 优先尝试 test split；若数据集结构已变化，则回退到 train
        try:
            ds = load_dataset(
                "baptle/financial_headlines_market_based",
                split="test",
            )
            print("Loaded FinMarBa test split")
        except ValueError:
            # 当前数据集可能只有 train split
            split_str = f"train[:{sample_size}]" if sample_size > 0 else "train"
            ds = load_dataset(
                "baptle/financial_headlines_market_based",
                split=split_str,
            )
            print(f"Loaded FinMarBa train split (sampled {sample_size:,} samples)")

        df = pl.DataFrame(ds.to_pandas())

        # 处理 schema 变化：新版本可能使用不同列名
        # 将 Title 映射为 text，将 Global Sentiment 映射为 label
        if "Title" in df.columns and "text" not in df.columns:
            df = df.rename({"Title": "text"})
        if "Global Sentiment" in df.columns and "label" not in df.columns:
            # Global Sentiment 为 -1/0/1，为保持一致映射至 0/1/2
            # -1（负向）-> 0，0（中性）-> 1，1（正向）-> 2
            df = df.with_columns((pl.col("Global Sentiment") + 1).cast(pl.Int64).alias("label"))

        print(f"Loaded FinMarBa dataset: {len(df):,} samples")
        return df
    except Exception as e:
        raise RuntimeError(
            f"\n"
            f"{'=' * 70}\n"
            f"DATASET NOT AVAILABLE: FinMarBa\n"
            f"{'=' * 70}\n"
            f"\n"
            f"Error: {e}\n"
            f"\n"
            f"This notebook requires the FinMarBa dataset from Hugging Face:\n"
            f"  baptle/financial_headlines_market_based\n"
            f"\n"
            f"Possible causes:\n"
            f"  - No internet connection\n"
            f"  - HuggingFace servers unavailable\n"
            f"  - Dataset has been moved or renamed\n"
            f"\n"
            f"To run this notebook, ensure you have internet access.\n"
            f"{'=' * 70}\n"
        ) from e


df = load_finmarba_dataset(sample_size=SAMPLE_SIZE)
print("\nLabel distribution:")
print(df.group_by("label").len().sort("label"))

# 将标签映射为文本
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

# %% [markdown]
# ## 3. 加载 FinBERT 模型
#
# 使用在 Financial PhraseBank 上训练的 ProsusAI/finbert。这样可以在标签相同、文本分布
# 不同的条件下，比较领域内表现（Financial PhraseBank）与跨领域表现（FinMarBa）。

# %%
# 加载 FinBERT pipeline
model_name = "ProsusAI/finbert"
print(f"Loading {model_name}...")

classifier = pipeline(
    "sentiment-analysis",
    model=model_name,
    tokenizer=model_name,
    device=device,
    truncation=True,
    max_length=512,
)

# ProsusAI/finbert 标签映射，标签为小写
FINBERT_LABEL_MAP = {"negative": 0, "neutral": 1, "positive": 2}


# %%
def get_finbert_predictions(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """获取 FinBERT 预测。"""
    predictions = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        results = classifier(batch)
        for r in results:
            predictions.append(FINBERT_LABEL_MAP[r["label"]])
    return np.array(predictions)


# %% [markdown]
# ## 4. 在 FinMarBa 上评估 FinBERT

# %%
# 获取文本列；具体列名取决于数据集版本，可能为 headline 或 text
text_col = "headline" if "headline" in df.columns else "text"
texts = df[text_col].to_list()
true_labels = df["label"].to_numpy()

print(f"Running FinBERT on {len(texts)} samples...")
predictions = get_finbert_predictions(texts)

# 计算指标
accuracy = accuracy_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions, average="macro")

print("\n" + "=" * 60)
print("FinBERT on FinMarBa (OUT-OF-SAMPLE)")
print("=" * 60)
print(f"Accuracy: {accuracy:.1%}")
print(f"F1 (macro): {f1:.3f}")
print("=" * 60)

# %% [markdown]
# ## 5. FinMarBa 跨领域测量
#
# 本 notebook 只测量**一组**结果：ProsusAI/finbert 在 FinMarBa 上的 zero-shot Accuracy
# 与 macro F1。该结果用于反映跨领域泛化：模型在 Financial PhraseBank（分析师报告）
# 上完成 fine-tuning，随后不再训练，直接在 FinMarBa（Twitter/新闻标题）上评估。
#
# Araci（2019）报告 ProsusAI/finbert 在 PhraseBank 留出测试集上的 Accuracy 约为 87%，
# macro F1 约为 0.85。本 notebook 不复现该领域内测量；在 PhraseBank 上运行同一
# pipeline 需要单独的评估代码块。本节唯一实测结果是 FinMarBa 上的跨领域 Accuracy。

# %%
print("\n" + "=" * 70)
print("FinMarBa cross-domain accuracy for ProsusAI/finbert (zero-shot)")
print("=" * 70)
print(f"  Accuracy:    {accuracy:.1%}")
print(f"  F1 (macro):  {f1:.3f}")
print(f"  Test samples: {len(true_labels)}")
print("=" * 70)
print(
    "Reference for context (not measured here): Araci (2019) reports ~87% "
    "accuracy / ~0.85 macro F1 on Financial PhraseBank held-out test."
)

# %%
# FinMarBa 混淆矩阵
fig, ax = plt.subplots(figsize=(6, 5))
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(true_labels, predictions)
im = ax.imshow(cm, cmap="Blues")

# 添加数值标注
for i in range(3):
    for j in range(3):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12)

ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title(f"ProsusAI/finbert Cross-Dataset Evaluation\nFinMarBa Accuracy: {accuracy:.1%}")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 要点
#
# ### 分布漂移说明
# - **标签相同**：两个数据集都使用正向/负向/中性标签
# - **分布不同**：Financial PhraseBank 由严格筛选的句子构成；FinMarBa 的标题标签
#   来自市场反应
# - **表现差异**：差异反映分布漂移，而不是标签不匹配
#
# ### 为什么重要
# 1. **标签相同不等于分布相同**：文本风格、长度与 vocabulary 存在差异
# 2. **领域适配存在边界**：在一个语料上训练的模型可能无法泛化
# 3. **基于市场的标签**：FinMarBa 标签反映真实市场反应，而不是人工标注，对“情绪”的
#    定义不同
#
# ### 对实务工作的含义
# - 条件允许时，应始终在不同来源的留出数据上评估
# - 将预训练模型应用于新数据时，分布漂移很常见
# - 为取得更好结果，应考虑在目标领域上 fine-tune

# %%
# 结构化输出
print("=" * 70)
print("KEY INSIGHTS")
print("=" * 70)
print("\nDataset: FinMarBa")
print(f"Samples: {len(df)}")
print("\nFinBERT Performance (ProsusAI/finbert, zero-shot):")
print(f"  Accuracy:   {accuracy:.1%}")
print(f"  F1 (macro): {f1:.3f}")
print(
    "\nReference for context (not measured in this notebook): "
    "Araci (2019) reports ~87% accuracy / ~0.85 macro F1 on Financial "
    "PhraseBank held-out test."
)

# 保存结果
output_dir = get_chapter_dir(10) / "output" / "finbert_cross_dataset"
output_dir.mkdir(parents=True, exist_ok=True)
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# FinBERT Cross-Dataset Evaluation Results\n\n")
    f.write("## Performance on FinMarBa (Out-of-Sample)\n\n")
    f.write(f"- **Accuracy**: {accuracy:.1%}\n")
    f.write(f"- **F1 (macro)**: {f1:.3f}\n")
    f.write(f"- **Samples**: {len(df):,}\n\n")
    f.write("## Reference for context (not measured in this notebook)\n\n")
    f.write(
        "Araci (2019) reports ~87% accuracy / ~0.85 macro F1 for "
        "ProsusAI/finbert on the held-out Financial PhraseBank test split.\n"
    )

print(f"\nResults saved to: {results_file}")
