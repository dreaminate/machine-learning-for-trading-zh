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
# <a id="a-model-scored-against-labels-that-mean-something-else"></a>
#
# # 用另一种含义的标签评估模型
#
# **第 10 章：文本特征工程**
# **书中对应内容**：第 10.4 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 Notebook 会对约 8,000 条标题运行 FinBERT。整个流程在 GPU 上约需一分钟，在 CPU 上
# > 则需要数倍时间。使用 GPU 加速的命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/06_finbert_cross_dataset.py
# > ```
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# 模型在自己的测试集上表现良好、在其他人的数据上表现糟糕，是常见情况。真正有用的技能，是判断造成这种现象的
# 多种不同原因中，究竟是哪一种在起作用。本 Notebook 将完整分析一个案例。
#
# 本文将 `ProsusAI/finbert` 应用于金融标题语料 FinMarBa。两个数据集都使用负向、中性和正向三种标签，也都
# 是金融文本；但模型在 FinMarBa 上的准确率远低于它在自身领域数据上的报告值。显而易见的解读是模型无法迁移。
#
# 这个解读并不正确，数据集加载后又被忽略的某一列就说明了原因。FinMarBa 的标签并非对标题情绪的判断，而是
# 标题中提到的股票代码之后的涨跌方向。两个语料的标签*名称*相同，标签*所表达的内容*却不同。因此，此处的
# 数值衡量的是情绪判断预测价格变动的能力；这不同于模型能否将情绪识别迁移到新领域，后者是一个困难得多的
# 问题，将在 `07_news_return_signals` 中讨论。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 根据标签的生成方式而非标签名称，理解数据集标签的定义，并判断两个使用同名标签的数据集是否在解决同一任务。
# - 将准确率与多数类比例进行比较后，再判断模型是否真正具备预测能力。
# - 区分跨数据集迁移时经常混淆的三种性能下降原因：文本风格不同、标注标准不同，或预测目标本身不同。
# - 当模型对类别的理解与数据集不一致时，说明混淆矩阵如何展示模型错误的倾向。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.4 节。
# - 确保 Hugging Face `datasets` 缓存可下载 `baptle/financial_headlines_market_based`；首次运行时会下载数据。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `04_bert_finetuning.py`：在 FinBERT 自身的领域数据上对同一检查点进行微调。
# - `07_news_return_signals.py`：评估新闻情绪对收益预测的价值。

# %%
"""使用基于市场走势的标签评估 FinBERT，并分析分数差距的含义。"""

import os

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import pipeline

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# tokenizer 的 Rust 并行模块会在进程已使用线程后再进行 fork，并在每个批次发出警告。对 8,000 条简短标题进行
# 一次推理不需要并行处理。
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# %% tags=["parameters"]
SEED = 42
SAMPLE_SIZE = 10000

# %%
# 可复现性：`set_global_seeds` 会设置 Python random、NumPy 和 Torch 的随机种子。
set_global_seeds(SEED)

device = 0 if torch.cuda.is_available() else -1
print(f"Using device: {'GPU' if device == 0 else 'CPU'}")


# %% [markdown]
# <a id="the-corpus-and-where-its-labels-come-from"></a>
#
# ## 语料及其标签来源
#
# FinMarBa 将金融标题与其中提到的股票代码之后的百分比变动配对。此 Notebook 使用其 `Global Sentiment` 列
# 作为标签；该标签是对提及股票的价格变动汇总后取符号所得。因此，只要标题提到的股票上涨，标题就会被标为
# “positive”，无论标题本身表达了什么。
#
# 这与 Financial PhraseBank 使用的标注标准不同：后者由标注者阅读句子并判断其表达的情绪。两个数据集都使用
# 同名的三个类别，但只有其中一个真正描述文本内容。
#
# 上游数据集在首次发布后调整过规模，因此加载器最多请求 `SAMPLE_SIZE` 行，并使用实际可用的数据量。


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
LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

print("Label distribution:")
print(df.group_by("label").len().sort("label"))

majority_rate = df.group_by("label").len()["len"].max() / len(df)
print(f"Majority-class rate: {majority_rate:.1%}")

# %% [markdown]
# 多数类比例是解读下方所有准确率的基准。如果分类器完全忽略标题、始终预测最常见标签，就能得到这一分数；
# 因此，这是衡量本数据集预测能力的零点，而不是三个类别平衡时的 33%。

# %% [markdown]
# <a id="what-the-label-is-made-of"></a>
#
# ### 标签是如何生成的
#
# 数据集包含用于生成每个标签的价格变动。将几行原始数据及其标签并列打印，就是本 Notebook 论证的核心，只需
# 一个单元格即可展示。

# %%
if "Pct_Change" in df.columns:
    evidence = df.select(["text", "Pct_Change", "label"]).head(4)
    for row in evidence.iter_rows(named=True):
        print(f"{row['text'][:70]}")
        print(f"    moves: {row['Pct_Change']}")
        print(f"    label: {LABEL_MAP[row['label']]}\n")
else:
    print("This copy of the dataset does not carry Pct_Change; the label is still its sign.")

# %% [markdown]
# 如果第二行是关于美元下跌的标题，可以看到：任何读者都会认为其情绪是负面的，但构成标签的两个股票代码却朝
# 相反方向变动。标签只是对这些变动进行计算得到的，与句子表达的情绪无关。

# %% [markdown]
# <a id="the-model"></a>
#
# ## 模型
#
# `ProsusAI/finbert` 是一个在 Financial PhraseBank 上针对情绪分类进行过微调的 BERT。此处不再训练模型，
# 因此比较结果清晰：模型根据标注者判断学到的内容，被拿来与价格变动进行对比。

# %%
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
# <a id="4-evaluate-finbert-on-finmarba"></a>
#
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

print(f"Accuracy: {accuracy:.1%}  (majority-class rate: {majority_rate:.1%})")
print(f"F1 (macro): {f1:.3f}")

# %% [markdown]
# <a id="what-that-number-is-and-is-not"></a>
#
# ## 这个数值代表什么、不代表什么
#
# 准确率略高于多数类比例。该检查点在 PhraseBank 自身留出集上的已发表结果远高于此处；本 Notebook 没有复现
# 那项评估，因此应将其视为文献背景，而非本 Notebook 内部的比较结果。
#
# 类似的性能下降可能由三种不同原因造成，对应的处理方式也不同：
#
# 1. **文本不同。** 标题比模型训练时使用的分析师句子更短、更直接。这是真实问题，解决方法是加入更多新领域训练数据。
# 2. **标注标准不同。** 两位标注者可能会对哪些内容属于中性意见产生分歧。这也是真实问题，解决方法是统一标注
#    指南或增加校准步骤。
# 3. **预测目标不同。** 标签回答的是完全不同的问题；无论如何适配文本，都无法弥合这一差距，因为模型被要求
#    回答的并非它原本设计要回答的问题。
#
# 此处发生的是第三种情况，上方的 `Pct_Change` 列就是证据。即使模型能够完美识别每条标题的情绪，只要悲观标题
# 之后市场上涨，模型仍会被判错。本 Notebook 衡量的更接近新闻情绪对收益的预测价值；这正是
# `07_news_return_signals` 要研究的主题，而这类预测能力本来也不会很高。

# %%
print(f"FinMarBa, zero-shot: accuracy {accuracy:.1%}, macro F1 {f1:.3f}, n={len(true_labels)}")
print(f"Always answering the majority class: accuracy {majority_rate:.1%}")

# %% [markdown]
# 矩阵显示了分歧的方向，而单一准确率无法说明这一点。行表示标题之后市场的变动，列表示模型对标题情绪的判断；
# 因此每个非对角线单元格代表一种分歧，整个矩阵则显示错误是均匀分布，还是集中于特定类别。
#
# 但矩阵无法说明分歧的原因。模型不确定，或模型在回答另一个问题，都可能产生相同计数；计数表本身无法区分二者。
# 此处的关键证据是前面打印的标签定义，而非这张图。
#
# 有一列值得仔细观察，但结论也应止于此：模型预测中性的频率远低于标签中的中性比例。这说明双方对中间类别
# 适用频率的判断不一致；这些计数只能证明这一点。
#
# 这一现象可能由多种原因造成。模型可能没有针对这类文本进行良好校准，在应判断为不确定时却倾向于选择某种
# 情绪极性。也可能是两种“中性”并非同一类别：市场中性表示价格变动较小，情绪中性则表示句子没有表达观点；
# 对于相同标题，这两种情况出现的比例未必相同。要区分两者，需要对这些标题进行情绪标注，但目前没有这样的
# 标注，因此本 Notebook 仅记录这种分歧，不进一步归因。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
labels = ["negative", "neutral", "positive"]

cm = confusion_matrix(true_labels, predictions)
ax.imshow(cm, cmap="Blues")

# 对计数较大的深色单元使用浅色文字；阈值设为最大计数的一半。
threshold = cm.max() / 2.0
for i in range(3):
    for j in range(3):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            fontsize=8,
            color=COLORS["silver"] if cm[i, j] > threshold else COLORS["blue"],
        )

ax.set_xticks(range(3))
ax.set_yticks(range(3))
ax.set_xticklabels(labels)
ax.set_yticklabels(labels)
ax.set_xlabel("Predicted by FinBERT from the headline")
ax.set_ylabel("Labeled by the subsequent move")
ax.set_title("Headline sentiment against the direction the market moved")

show_with_alt(
    fig,
    "A three-by-three grid of counts, with the label derived from the market move down the "
    "side and FinBERT's reading of the headline across the bottom. The counts are spread "
    "widely rather than concentrated on the diagonal, and each row puts substantial weight in "
    "more than one column. The middle column, where the model predicts neutral, is much "
    "lighter than the two beside it in all three rows, so the model rarely calls a headline "
    "neutral even on the row whose label says the market barely moved.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **根据标签生成方式理解标签定义。** 两个数据集可以使用相同的三个类别名称，却对类别含义有不同定义。此处
#    一个数据集由标注者阅读句子后生成标签，另一个则根据价格变动方向生成标签；生成标签所依据的列随数据一同提供。
# 2. **将准确率与多数类比例比较后，再判断模型是否具备预测能力。** 对于三个类别不平衡的任务，预测能力的
#    零点不是 1/3，而是始终预测最常见类别所能达到的分数。
# 3. **跨数据集性能下降至少有三种原因，处理方式各不相同。** 文本不同、标注标准不同，或预测目标不同。只有
#    前两者可以通过将模型适配到新领域来处理；第三种情况意味着问题本身改变了，继续适配并不能解决。
# 4. **识别下降原因会改变后续行动。** 若将此结果解读为领域偏移，就会主张使用标题微调模型；正确解读则要求先
#    决定要建立的是理解文本表达内容的模型，还是预测价格后续表现的模型，因为这是两个不同模型，本例只训练了
#    其中一个。
# 5. **混淆矩阵显示分歧所在，但不能说明其原因。** 它值得用来查看哪些类别相符、哪些不符，但无法判断模型是
#    不确定，还是在回答另一个问题。只有了解标签来源才能判断这一点；若要衡量该模型的情绪识别表现，还需要
#    对这些标题进行情绪标注，而目前并不存在这样的标注。

# %%
output_dir = get_chapter_dir(10) / "output" / "finbert_cross_dataset"
output_dir.mkdir(parents=True, exist_ok=True)
results_file = output_dir / "results.md"
with open(results_file, "w") as f:
    f.write("# FinBERT scored against market-derived labels\n\n")
    f.write(f"- Headlines: {len(df):,}\n")
    f.write(f"- Accuracy: {accuracy:.1%}\n")
    f.write(f"- Macro F1: {f1:.3f}\n")
    f.write(f"- Majority-class rate: {majority_rate:.1%}\n\n")
    f.write("## What this measures\n\n")
    f.write(
        "FinMarBa's label is the sign of the subsequent move of the tickers a headline\n"
        "names, not a judgment about the headline. So this is the agreement between a\n"
        "sentiment reading and a price move, and not a measurement of how well the model\n"
        "reads sentiment in a new text domain.\n"
    )

# 路径以相对于仓库根目录的形式打印，避免渲染结果带有生成它的检出目录的绝对路径。
print(f"Results saved to: {results_file.relative_to(get_chapter_dir(10).parent)}")
