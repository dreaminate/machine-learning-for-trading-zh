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
# <a id="fine-tuning-a-transformer-and-checking-what-its-checkpoint-already-saw"></a>
#
# # 微调 Transformer，并核查检查点已经见过哪些数据
#
# **第 10 章：文本特征工程**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **书中对应内容**：第 10.4 和 10.5 节
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# 针对句子分类微调预训练 Transformer，流程简短且有成熟工具支持：加载检查点、分词、交给 Trainer，再查看指标。
# 本 Notebook 在一个领域专用检查点和两个通用检查点上分别执行这一流程，使读者能在规模适中的任务上了解完整步骤。
#
# 值得谨慎解读的是比较结果。三个检查点之一 `ProsusAI/finbert` 已经在 Financial PhraseBank 上完成微调，而本
# Notebook 的测试集正是从该语料中抽取的。因此，它的测试分数是在模型已经训练过的句子上测得，并非留出集分数。
# 介绍模型时会说明这一点，结果表中也会标注，因为读者往往先看比较表，之后才会看到 Notebook 末尾的注意事项。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 使用 Hugging Face Trainer 微调预训练 Transformer 进行句子分类，并说明各项训练参数分别会产生什么影响。
# - 检查已发布的检查点是否使用了即将用于测试的数据进行训练，并说明这会如何影响测试结果。
# - 阅读三分类情绪任务的混淆矩阵，识别模型实际混淆了哪些类别。
# - 判断单一测试集上两个模型的差异是否足以支持实际决策。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.4 和 10.5 节。
# - 先阅读 `03_sentiment_evolution`，了解此处用于比较的基准方法。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `03_sentiment_evolution.py`：词典、TF-IDF 和静态嵌入基准。
# - `06_finbert_cross_dataset.py`：在不同语料上以零样本方式评估已发布的 FinBERT 检查点。
# - `12_gradient_boosting/10_shap_nlp_sentiment.py`：归因文本模型的决策。
#
# <a id="what-it-costs-to-run"></a>
#
# ## 运行成本
#
# 在一块 GPU 上执行三次微调。每次训练耗时取决于所用显卡，因此下方会测量并报告实际耗时，而非在此预先估算。

# %%
"""微调三个金融情绪 Transformer 检查点，并比较其表现。"""

import json
import time
import warnings
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch

# 通过这两个程序库导入的 `multiprocess` 会在编译阶段触发 SyntaxWarning，因此在导入后设置模块级过滤器为时已晚；
# 警告会进入提交的渲染结果，并包含生成该结果的检出目录绝对路径。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import evaluate
    from datasets import Dataset, DatasetDict

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers import (
    set_seed as set_transformers_seed,
)
from transformers import utils as transformers_utils

transformers_logging = transformers_utils.logging

from data import load_financial_phrasebank
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# sentencepiece 转换为 fast tokenizer 时，每个按此方式构建的 tokenizer 都会针对 byte fallback 警告一次。
# 该警告说明的是转换过程本身，而非本 Notebook 的数据。
warnings.filterwarnings(
    "ignore", category=UserWarning, module="transformers.convert_slow_tokenizer"
)

# %% [markdown]
# 精简运行时会覆盖下方两个参数。`MAX_TRAIN_STEPS` 用于限制优化器总步数；设为 -1 时，Trainer 会按配置的
# 轮数训练。这两个参数声明行末尾都不能加注释，因为 Papermill 会逐行解析该单元格，同一行的注释会遮蔽参数名称；
# 覆盖值随后会被静默丢弃，导致精简运行意外按生产规模训练。

# %% tags=["parameters"]
SEED = 42
MAX_TRAIN_STEPS = -1
# 在验证集和测试集中评分的句子数量；设为 0 表示使用全部句子。
# 该参数决定 CI 是否能够运行此 Notebook，详见下方数据切分前的说明。
MAX_EVAL_SAMPLES = 0

# %% [markdown]
# `set_global_seeds` 会设置 Python、NumPy 和 Torch 的随机种子。Trainer 使用自身的随机数生成器进行打乱和
# dropout；若不单独设置其种子，即使其他配置完全固定，运行结果仍不可复现。


# %%
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "dataset": {
        "name": "takala/financial_phrasebank",
        "subset": "sentences_allagree",
        "test_size": 0.15,
        "val_size": 0.15,
    },
    # `saw_phrasebank` 决定了结果表中每一行应如何解读。它是已发布检查点本身的属性，与本 Notebook 的操作
    # 无关；在此声明可避免下方比较时遗漏该信息。
    "models": {
        "finbert": {
            "model_id": "ProsusAI/finbert",
            "description": "BERT already fine-tuned for sentiment on Financial PhraseBank",
            "saw_phrasebank": True,
        },
        "deberta": {
            "model_id": "microsoft/deberta-v3-small",
            "description": "General checkpoint, disentangled attention",
            "saw_phrasebank": False,
        },
        "modernbert": {
            "model_id": "answerdotai/ModernBERT-base",
            "description": "General checkpoint, long context window",
            "saw_phrasebank": False,
        },
    },
    "training": {
        "learning_rate": 2e-5,
        "batch_size": 16,
        "num_epochs": 3,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "max_length": 128,
        "early_stopping_patience": 2,
    },
}

print(json.dumps(CONFIG, indent=2))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# %% [markdown]
# <a id="the-corpus-and-the-split"></a>
#
# ## 语料与数据切分
#
# `sentences_allagree` 子集只保留所有标注者评分一致的句子。这里按标签分层切分，因为三个类别的数量相差很大；
# 若不进行分层抽样，测试集中的类别比例就会与训练集不同，导致准确率因模型之外的原因发生变化。

# %%
df = load_financial_phrasebank(agreement="100")
print(f"Dataset size: {len(df):,}")

# %%
dataset_config = CONFIG["dataset"]
held_out_fraction = dataset_config["test_size"] + dataset_config["val_size"]

df_pd = df.to_pandas()
train_pd, temp_pd = train_test_split(
    df_pd, test_size=held_out_fraction, random_state=SEED, stratify=df_pd["label"]
)
val_pd, test_pd = train_test_split(
    temp_pd,
    test_size=dataset_config["test_size"] / held_out_fraction,
    random_state=SEED,
    stratify=temp_pd["label"],
)

train_df = pl.from_pandas(train_pd)
val_df = pl.from_pandas(val_pd)
test_df = pl.from_pandas(test_pd)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


# %% [markdown]
# Trainer 读取由 pandas 构造的 `DatasetDict`。Polars 无法直接转换为该格式，因此此处使用 pandas 作为数据边界，
# 并非出于偏好。


# %%
def create_dataset_dict(train_df: pl.DataFrame, val_df: pl.DataFrame, test_df: pl.DataFrame):
    return DatasetDict(
        {
            "train": Dataset.from_pandas(
                train_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
            "validation": Dataset.from_pandas(
                val_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
            "test": Dataset.from_pandas(
                test_df.select(["sentence", "label"]).to_pandas(), preserve_index=False
            ),
        }
    )


dataset = create_dataset_dict(train_df, val_df, test_df)

# %% [markdown]
# 本 Notebook 的耗时主要花在评分而非训练上，`MAX_TRAIN_STEPS` 不会缩短评分时间。每个模型在训练过程中每隔
# `eval_steps` 就会在验证集上评分一次，并在结束时于测试集上评分一次，因此运行时间取决于被评分的句子数量，
# 而不是训练步数。要缩短运行时间，应限制用于评分的数据集规模；若减少模型数量，三方比较就会只剩一个结果。
#
# `MAX_EVAL_SAMPLES = 0` 表示使用全部数据评分，正式运行时应采用这一设置。各数据切分已经由
# `train_test_split` 随机打乱并分层，因此截取任一切分的前缀样本，在期望上仍保持类别平衡。

# %%
if MAX_EVAL_SAMPLES > 0:
    dataset = DatasetDict(
        {
            "train": dataset["train"],
            "validation": dataset["validation"].select(
                range(min(MAX_EVAL_SAMPLES, len(dataset["validation"])))
            ),
            "test": dataset["test"].select(range(min(MAX_EVAL_SAMPLES, len(dataset["test"])))),
        }
    )
    print(
        f"Scored splits bounded to {MAX_EVAL_SAMPLES}: "
        f"val {len(dataset['validation'])}, test {len(dataset['test'])}"
    )

# %% [markdown]
# <a id="the-three-checkpoints-and-which-of-them-can-be-read-as-held-out"></a>
#
# ## 三个检查点，以及哪些结果可视为留出集评估
#
# `ProsusAI/finbert` 是其作者已在 Financial PhraseBank 上完成情绪微调的 BERT。其他两个是尚未接触该语料的
# 通用检查点。这里会在相同训练切分上微调三个检查点，因而操作流程相同；但只有其中两个会产生通常意义上的
# 测试分数。
#
# 对 FinBERT 来说，测试句子并非未见数据：它们来自用于训练其已发布权重的语料。此处得分是受到训练数据泄漏
# 影响的上界，不能与另外两个模型直接比较，也不能归因于本 Notebook 执行的微调。仍将其列入比较，是因为读者
# 通常会先选择领域检查点；这里展示了核查检查点来源的重要性。

# %%
MODELS = {
    "FinBERT": CONFIG["models"]["finbert"],
    "DeBERTa-v3": CONFIG["models"]["deberta"],
    "ModernBERT": CONFIG["models"]["modernbert"],
}

id2label = {0: "negative", 1: "neutral", 2: "positive"}
label2id = {"negative": 0, "neutral": 1, "positive": 2}


# %% [markdown]
# 分词时不进行填充。若将每个句子都填充到 `max_length`，由于句子远短于上限，大部分计算都会浪费在填充词元上；
# `DataCollatorWithPadding` 则将每个批次填充到该批次最长句子的长度。


# %%
def tokenize_function(examples, tokenizer, max_length=128):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=max_length,
        # 注意：此处不填充，使用 DataCollatorWithPadding 动态填充
    )


# %% [markdown]
# 此处使用两个指标，第二个更值得关注。在类别如此不平衡的语料上，准确率主要由多数类决定；宏平均 F1 则对
# 各类别的分数等权平均，因此从不预测最小类别的模型无法靠另外两个类别掩盖问题。

# %%
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_metric.compute(predictions=predictions, references=labels)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="macro")
    return {"accuracy": acc["accuracy"], "f1": f1["f1"]}


# %%
def fine_tune_model(model_name: str, spec: dict, dataset: DatasetDict) -> dict:
    """微调一个检查点以进行情绪分类，并在测试集上评分。"""
    model_path = spec["model_id"]
    print(f"Fine-tuning {model_name} from {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 处理没有 pad token 的模型，这是 encoder-only 模型的规范做法
    # BERT 等 encoder 模型没有 eos_token，因此使用或新增 [PAD]
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # 为 BERT 类模型新增 [PAD] token
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    # 如果新增了 token，则调整嵌入矩阵大小
    model.resize_token_embeddings(len(tokenizer))

    # 在模型配置中设置 pad token
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    # 创建动态填充 data collator；比按 max_length 填充更高效
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 对数据集分词
    # 使用 `partial` 而不是 lambda：`datasets` 会对变换函数进行 pickle 序列化并生成指纹；此处定义的 lambda
    # 无法被序列化，缓存也就永远不会命中。
    tokenized = dataset.map(
        partial(tokenize_function, tokenizer=tokenizer),
        batched=True,
        remove_columns=["sentence"],
    )

    # 训练参数；将 checkpoint 保存到本章输出目录
    chapter_dir = get_chapter_dir(10)
    output_dir = chapter_dir / "output" / "bert_finetuning" / model_name.lower().replace("-", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 统一使用 CONFIG 中的配置
    train_config = CONFIG["training"]
    num_epochs = train_config["num_epochs"]
    batch_size = train_config["batch_size"]
    train_size = len(tokenized["train"])

    max_steps = MAX_TRAIN_STEPS

    # `load_best_model_at_end` 要求 save_steps 是 eval_steps 的倍数，因此两个值需一并推导，而非独立设置。
    if max_steps > 0:
        eval_steps = max(10, max_steps // 5)
        # save_steps 必须是 eval_steps 的整数倍
        save_steps = eval_steps * 2  # 评估两次，保存一次
    else:
        eval_steps = None
        save_steps = None

    training_kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size * 2,
        "warmup_steps": min(50, max(10, train_size // batch_size // 4)),
        "weight_decay": train_config["weight_decay"],
        "logging_steps": max(10, train_size // batch_size // 3),
        "eval_strategy": "steps" if max_steps > 0 else "epoch",
        "eval_steps": eval_steps,
        "save_strategy": "steps" if max_steps > 0 else "epoch",
        "save_steps": save_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1",
        "greater_is_better": True,
        "report_to": "none",  # 禁用 wandb/tensorboard
        "fp16": torch.cuda.is_available(),
    }

    training_args = TrainingArguments(**training_kwargs)

    # 创建 Trainer，并使用 data collator 动态填充
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=train_config["early_stopping_patience"])
        ],
    )

    # 训练
    start_time = time.time()
    train_result = trainer.train()
    train_time = time.time() - start_time

    # 测试集只进行一次前向计算，而非两次。设置了 `compute_metrics` 后，`predict` 会计算与 `evaluate` 相同的
    # 指标；`metric_key_prefix="eval"` 则会保留下方调用方所读取的键名。
    predictions = trainer.predict(tokenized["test"], metric_key_prefix="eval")
    test_results = predictions.metrics
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = predictions.label_ids

    return {
        "model_name": model_name,
        "accuracy": test_results["eval_accuracy"],
        "f1": test_results["eval_f1"],
        "train_time": train_time,
        "num_params": sum(p.numel() for p in model.parameters()),
        "saw_phrasebank": spec["saw_phrasebank"],
        "y_pred": y_pred,
        "y_true": y_true,
        "train_loss": train_result.training_loss,
    }


# %% [markdown]
# <a id="fine-tuning-the-three"></a>
#
# ## 微调三个模型
#
# 在关闭日志之前，值得先阅读 `transformers` 加载模型时给出的提示；三个模型的提示含义并不相同。
#
# DeBERTa-v3 和 ModernBERT 是通用检查点，没有针对任何任务训练的分类头，因此程序库会随机初始化分类头并发出
# 提示：“部分权重是新初始化的……你可能需要训练这个模型”。这句话概括了微调的过程：编码器已完成预训练，
# 分类头尚未训练；接下来的训练会调整底层编码器，同时训练分类头。
#
# FinBERT 不会触发该提示，因为它已经带有训练好的三分类情绪头，且权重维度匹配，因此这些权重会被保留。但这
# 并不如听起来那样有利：其分类头使用的标签顺序是 `0: positive, 1: negative, 2: neutral`，而本 Notebook
# 为匹配语料使用 `0: negative, 1: neutral, 2: positive`。保留权重却重新标记输出，会使分类头学到的含义与
# 现在评分使用的标签错位；因此微调必须先纠正这一置换，之后才可能提升表现。
#
# 这也进一步说明了数据泄漏的具体形式。FinBERT 带来的并非现成可用的分类头——它从一个标签错位的分类头开始；
# 真正的问题在于，其编码器已经读过本 Notebook 即将用于测试的句子。

# %%
transformers_logging.set_verbosity_error()

# %%
results = {name: fine_tune_model(name, spec, dataset) for name, spec in MODELS.items()}

# %% [markdown]
# <a id="the-comparison-with-the-contaminated-row-marked"></a>
#
# ## 比较结果，并标出受污染的行
#
# 最后一列是解读此表的关键。若某行所用检查点已经在该语料上训练过，该结果就不是留出集评估；将它与其他行
# 排名比较，等于比较两种不同的结果。

# %%
summary_df = pl.DataFrame(
    [
        {
            "Model": r["model_name"],
            "Accuracy": f"{r['accuracy']:.1%}",
            "F1 (macro)": f"{r['f1']:.3f}",
            "Parameters": f"{r['num_params'] / 1e6:.1f}M",
            "Train Time": f"{r['train_time']:.0f}s",
            "Test split held out?": "no, checkpoint saw it" if r["saw_phrasebank"] else "yes",
        }
        for r in results.values()
    ]
)

summary_df

# %% [markdown]
# 两个面板都不用于给模型排名。左侧面板显示三个分数相对于坐标轴取值范围的差异很小；还要记住，带星号的模型
# 并非在留出数据上评估。对照右侧面板可以看到，模型训练成本之间的差异远大于分数差异，这是此处的实际发现。
# 右侧面板显示的耗时对应本次运行所用设备，设备信息已在上方打印。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
model_names = list(results.keys())
accuracies = [results[m]["accuracy"] for m in model_names]
f1_scores = [results[m]["f1"] for m in model_names]
bar_labels = [f"{m}*" if results[m]["saw_phrasebank"] else m for m in model_names]

x = np.arange(len(model_names))
width = 0.35

ax.bar(x - width / 2, accuracies, width, label="Accuracy", color=COLORS["blue"])
ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color=COLORS["amber"])

ax.set_ylabel("Score")
ax.set_title("Test accuracy and macro F1 by model")
ax.set_xticks(x)
ax.set_xticklabels(bar_labels, fontsize=7)
ax.set_ylim(0, 1.18)
ax.legend(fontsize=7, loc="upper right", framealpha=0.9)

ax = axes[1]
times = [results[m]["train_time"] for m in model_names]
bars = ax.bar(model_names, times, color=COLORS["slate"])
ax.set_ylabel("Seconds")
ax.set_title("Fine-tuning wall-clock time by model")
ax.tick_params(axis="x", labelsize=7)

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height:.0f}s",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=7,
    )

show_with_alt(
    fig,
    "Two panels. The left has a pair of bars per model, accuracy and macro F1, on an axis "
    "running from zero to one; all six bars are tall and close to the same height, and the "
    "model whose checkpoint had already seen the test corpus is marked with an asterisk. "
    "The right has one bar per model for training time in seconds, each labeled with its "
    "value, and the three differ from one another far more than the scores on the left do.",
)

# %% [markdown]
# 单一准确率只能说明模型答对了多少次，不能说明它在哪些方面出错。下方的矩阵展示了各模型混淆了哪些类别，
# 从而区分模型只是难以确定，还是已经无法识别某一类别。还应观察三个面板中较大的非对角线单元是否出现在
# 相同位置。这只是关于这三次运行的观察，而非对任务本身的测量：相关错误既可能来自训练切分中的共同局限，
# 也可能来自类别不平衡。要区分两者，需要查看误分类句子及其标签，而非只看矩阵。

# %%
n_models = len(results)
# 设置 `squeeze=False`，使此单元格不受实际运行模型数量影响。`n_models` 从 `results` 中读取；若只有一个模型，
# 不设置该值会返回单个 Axes 对象而非数组，导致下方 zip 报错：`'Axes' object is not iterable`。
fig, axes = plt.subplots(1, n_models, figsize=FIGSIZE["triple_h_tall"], squeeze=False)

labels = ["negative", "neutral", "positive"]

for ax, (name, r) in zip(axes[0], results.items(), strict=True):
    cm = confusion_matrix(r["y_true"], r["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        annot_kws={"size": 7},
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    # 各模型分数已列在上表中，因此标题不重复显示数值；重新运行后，图表不会保留与表中最新数值不符的断言。
    ax.set_title(name, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.tick_params(labelsize=7)

fig.suptitle("Test-set confusion matrices by model")
show_with_alt(
    fig,
    "Three heatmaps side by side, one per model, each a three-by-three grid of counts with "
    "the true class down the side and the predicted class across the bottom. In all three the "
    "diagonal cells carry far larger counts than any cell off it. Two of the panels have "
    "their largest off-diagonal count in the same cell, true neutral predicted positive; the "
    "third has no cell that stands out from the other off-diagonal counts.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **测试已发布的检查点前，先核查它的训练数据。** `ProsusAI/finbert` 在整个 Financial PhraseBank 上完成
#    了微调，因此从该语料抽取的测试集包含模型已经见过的句子。训练代码、指标或混淆矩阵都不会揭示这一点；
#    模型卡才会说明，所以必须阅读模型卡。人们通常会首先选择领域检查点，这也正是此类陷阱常见的原因。
# 2. **数据泄漏不会主动显露出来。** 受污染的结果不一定是表格中最好的那一行，因此仅在结果表中寻找可疑的高分
#    并不能发现问题。真正能标识泄漏的是数据来源；表格必须将其列为一列，而不是仅在 Notebook 末尾附加说明，
#    因为人们阅读和引用的往往是表格。
# 3. **跨 Notebook 比较微调前后结果时，两侧必须使用同一个检查点。** `03_sentiment_evolution` 评估的是在
#    分析师报告上训练的 `yiyanghkust/finbert-tone`。若将其数值与本 Notebook 的 `ProsusAI/finbert` 相比，
#    结果反映的是两个不同模型，而非同一模型微调前后的变化。
# 4. **类别不平衡的语料会让准确率偏向多数类。** 宏平均 F1 对三个类别等权，混淆矩阵则显示模型实际混淆了
#    哪些类别。应同时查看三项结果；单一数值无法区分模型只是犹豫不定，还是已经停止预测某个类别。
# 5. **此处微调成本和收益并不在同一量级上。** 选择检查点前，应比较训练耗时差异与得分差异；对于如此规模的
#    任务，这更像是一项工程决策，而非建模决策。
# 6. **混淆矩阵会告诉你模型错在哪里，但不会告诉你原因。** 它能定位两个类别间的混淆，却不能归因；即使两个
#    模型混淆了相同类别，也不能改变这一点。该类别对是否确实含义模糊、是否在训练切分中代表不足、或标签是否
#    不一致，都需要通过阅读样本来回答。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数值的适用范围
#
# 此处只使用一个随机种子，对一个语料进行一次分层切分。向其他来源文本的迁移能力在
# `06_finbert_cross_dataset` 中衡量；这些结果是否能转化为可交易信号，则由 `07_news_return_signals` 和
# `09_filing_text_signals` 检验。在仅有数百条测试句子的单次切分上，两个模型相差一两个百分点，仍处于随机种子
# 变化会造成的波动范围内。

# %%
for r in results.values():
    held_out = "held-out" if not r["saw_phrasebank"] else "NOT held out, checkpoint saw this corpus"
    print(f"{r['model_name']}: accuracy {r['accuracy']:.1%}, macro F1 {r['f1']:.3f} ({held_out})")
    print(f"  {r['num_params'] / 1e6:.1f}M parameters, {r['train_time']:.0f}s to fine-tune")
