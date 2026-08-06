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
# # Transformer Fine-tuning：FinBERT 与 ModernBERT
#
# **第 10 章：从文本到特征，Transformer 的突破**
#
# **Docker 镜像**：`ml4t-gpu`
#
# **对应小节**：概念讨论见第 10.4、10.5 节
#
# ## 目的
# 本 notebook 使用 Hugging Face Trainer API 演示金融情绪分类的完整 fine-tuning 流程。
# 比较 fine-tuning 后的 Accuracy 与 NB03 报告的预训练 checkpoint 结果，并在相同
# PhraseBank 切分上比较领域专用 checkpoint FinBERT 与两个通用 checkpoint
# DeBERTa-v3、ModernBERT。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 针对序列分类 fine-tune 预训练 Transformer
# - 使用 Hugging Face Trainer API 与自定义指标
# - 比较领域专用与通用预训练模型
# - 解读训练动态，包括 loss 曲线与 early stopping
# - 使用 Accuracy、F1 与混淆矩阵评估模型
#
# ## 交叉引用
# - **上游**：`sentiment_evolution.py`（基准方法）、第 5 章（文本数据）
# - **下游**：第 10 章（机器学习流水线中的文本特征）
# - **相关内容**：`shap_nlp_interpretation.py`（模型可解释性）
#
# ## 硬件要求
# - **建议使用 GPU**：GPU 约 5 分钟，CPU 超过 30 分钟
# - **显存**：FinBERT 约需 4 GB GPU 显存

# %%
"""Transformer Fine-tuning：针对金融情绪分类训练 FinBERT、DeBERTa-v3 与 ModernBERT。"""

import json
import time
import warnings

import evaluate
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
import torch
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

from data import load_financial_phrasebank
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
MAX_TRAIN_STEPS = -1  # -1 表示训练完整 epoch

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch；transformers Trainer
# 使用独立 RNG，需要显式设置随机种子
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
    "models": {
        "finbert": {
            "model_id": "ProsusAI/finbert",
            "description": "FinBERT fine-tuned on Financial PhraseBank sentiment",
        },
        "deberta": {
            "model_id": "microsoft/deberta-v3-small",
            "description": "DeBERTa-v3 with disentangled attention",
        },
        "modernbert": {
            "model_id": "answerdotai/ModernBERT-base",
            "description": "ModernBERT with 8,192 token context length",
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

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)

# 检查 GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")


# %% [markdown]
# ## 2. 加载 Financial PhraseBank 数据集

# %%
df = load_financial_phrasebank(agreement="100")
print(f"Dataset size: {len(df):,}")

# %%
# 准备训练集、验证集与测试集；先转为 pandas 供 sklearn 使用，再转回 Polars
df_pd = df.to_pandas()
train_pd, temp_pd = train_test_split(
    df_pd, test_size=0.3, random_state=SEED, stratify=df_pd["label"]
)
val_pd, test_pd = train_test_split(
    temp_pd, test_size=0.5, random_state=SEED, stratify=temp_pd["label"]
)

train_df = pl.from_pandas(train_pd)
val_df = pl.from_pandas(val_pd)
test_df = pl.from_pandas(test_pd)

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


# %% [markdown]
# ### 创建 Hugging Face DatasetDict
# 将 Polars DataFrame 转换为 Hugging Face dataset；边界处需要 pandas。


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
# ## 3. 模型配置与训练设置

# %%
# 模型配置
MODELS = {
    "FinBERT": "ProsusAI/finbert",
    "DeBERTa-v3": "microsoft/deberta-v3-small",
    "ModernBERT": "answerdotai/ModernBERT-base",
}

# 标签映射
id2label = {0: "negative", 1: "neutral", 2: "positive"}
label2id = {"negative": 0, "neutral": 1, "positive": 2}


# %% [markdown]
# ### 分词（Tokenization）
# 分词时不填充；`DataCollatorWithPadding` 会对每个 batch 动态填充。


# %%
def tokenize_function(examples, tokenizer, max_length=128):
    return tokenizer(
        examples["sentence"],
        truncation=True,
        max_length=max_length,
        # 注意：此处不填充，使用 DataCollatorWithPadding 动态填充
    )


# %% [markdown]
# ### 计算指标
# 为 Trainer API 定义自定义指标函数，计算 Accuracy 与 macro F1。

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
# 训练函数
def fine_tune_model(model_name: str, model_path: str, dataset: DatasetDict) -> dict:
    """针对情绪分类 fine-tune Transformer 模型。"""
    print(f"\n{'=' * 60}")
    print(f"Fine-tuning: {model_name}")
    print(f"Model: {model_path}")
    print(f"{'=' * 60}")

    # 加载 tokenizer 与模型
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
    tokenized = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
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

    # 使用兼容不同版本的参数名构造训练参数字典
    # transformers 4.36+ 使用 eval_strategy，旧版本使用 evaluation_strategy
    eval_strat_key = "eval_strategy"  # 默认使用新版 API
    save_strat_key = "save_strategy"
    try:
        # 检查新版 API 是否可用
        import inspect

        sig = inspect.signature(TrainingArguments)
        if "evaluation_strategy" in sig.parameters and "eval_strategy" not in sig.parameters:
            eval_strat_key = "evaluation_strategy"
            save_strat_key = "save_strategy"
    except Exception:
        pass  # 使用默认值

    # 计算 eval_steps 与 save_steps，并确保 save_steps 是 eval_steps 的整数倍；
    # load_best_model_at_end 要求如此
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
        eval_strat_key: "steps" if max_steps > 0 else "epoch",
        "eval_steps": eval_steps,
        save_strat_key: "steps" if max_steps > 0 else "epoch",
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
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    # 训练
    start_time = time.time()
    train_result = trainer.train()
    train_time = time.time() - start_time

    # 在测试集上评估
    test_results = trainer.evaluate(tokenized["test"])

    # 获取预测结果，用于计算混淆矩阵
    predictions = trainer.predict(tokenized["test"])
    y_pred = np.argmax(predictions.predictions, axis=-1)
    y_true = predictions.label_ids

    return {
        "model_name": model_name,
        "accuracy": test_results["eval_accuracy"],
        "f1": test_results["eval_f1"],
        "train_time": train_time,
        "num_params": sum(p.numel() for p in model.parameters()),
        "y_pred": y_pred,
        "y_true": y_true,
        "train_loss": train_result.training_loss,
    }


# %% [markdown]
# ## 4. Fine-tune 模型

# %%
results = {name: fine_tune_model(name, path, dataset) for name, path in MODELS.items()}

# %% [markdown]
# ## 5. 结果比较

# %%
# 汇总表
summary_df = pl.DataFrame(
    [
        {
            "Model": r["model_name"],
            "Accuracy": f"{r['accuracy']:.1%}",
            "F1 (macro)": f"{r['f1']:.3f}",
            "Parameters": f"{r['num_params'] / 1e6:.1f}M",
            "Train Time": f"{r['train_time']:.0f}s",
        }
        for r in results.values()
    ]
)

summary_df

# %%
# 可视化：表现比较
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Accuracy/F1 比较
ax = axes[0]
models = list(results.keys())
accuracies = [results[m]["accuracy"] for m in models]
f1_scores = [results[m]["f1"] for m in models]

x = np.arange(len(models))
width = 0.35

ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#0a1628")
ax.bar(x + width / 2, f1_scores, width, label="F1 (macro)", color="#D4A84B")

ax.set_ylabel("Score")
ax.set_title("Fine-Tuned Model Performance on Financial PhraseBank")
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.set_ylim(0, 1)

# 训练时间比较
ax = axes[1]
times = [results[m]["train_time"] for m in models]
bars = ax.bar(models, times, color="#1a2d4a")
ax.set_ylabel("Training Time (seconds)")
ax.set_title("Training Time on RTX 3090")

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height:.0f}s",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
    )

plt.show()

# %%
# 各模型的混淆矩阵
n_models = len(results)
fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
fig.suptitle("Fine-Tuned Model Confusion Matrices", fontsize=12, y=1.02)

labels = ["negative", "neutral", "positive"]

for ax, (name, r) in zip(axes, results.items(), strict=False):
    cm = confusion_matrix(r["y_true"], r["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(f"{name}\nAcc: {r['accuracy']:.1%}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.show()

# %% [markdown]
# ## 要点
#
# ### 实测结果
# - Fine-tuned FinBERT：Accuracy 97.4%，F1（macro）0.958
# - Fine-tuned DeBERTa-v3：Accuracy 95.3%，F1（macro）0.939
# - Fine-tuned ModernBERT：Accuracy 95.9%，F1（macro）0.953
# - 在该 PhraseBank 子集上，FinBERT 从预训练状态到 fine-tuned：93.2%（NB03）→ 97.4%
# - RTX 3090、batch size 16 时，每个模型训练 13-17 秒
#
# ### Fine-tuning 对 FinBERT 的影响
# 在约 1,600 个句子的训练集上 fine-tune 后，FinBERT 在 PhraseBank 测试集上的 Accuracy
# 从 93.2% 提升至 97.4%。前者是 NB03 在相同 `sentences_allagree` 切分上测得的预训练
# FinBERT-tone checkpoint 结果。由于 PhraseBank 属于该模型的领域内数据，预训练结果
# 已经较好，fine-tuning 进一步取得了剩余提升空间中的大部分。
#
# ### 本次运行中的模式
# - FinBERT 的 Accuracy（97.4%）与 macro F1（0.958）均为最高。在该 PhraseBank
#   测试集上，三个 fine-tuned 模型之间的差异只有几个百分点。
# - DeBERTa-v3 达到 95.3% Accuracy 与 0.939 F1。其 disentangled attention 设计
#   面向更长上下文，而单句任务没有充分利用这一优势。
# - 在 early stopping 规则下，三个模型均在 2-3 个 epoch 内收敛。
#
# ### 数值适用范围
# - 这些结果来自 Financial PhraseBank `sentences_allagree` 子集以 seed 42 进行的分层
#   随机切分。PhraseBank 是句子级金融新闻；本 notebook 未测量向其他文本来源的跨领域
#   迁移（FinMarBa 跨数据集评估见 NB06），也未测量下游 Alpha（NB07、NB08、NB09）。
# - 本节使用 Hugging Face Trainer API 统一处理三个模型的训练循环、评估计划与
#   checkpoint 保存。

# %%
# 供章节交叉引用的逐模型结构化摘要
for r in results.values():
    print(f"\n{r['model_name']}:")
    print(f"  Accuracy: {r['accuracy']:.1%}")
    print(f"  F1 (macro): {r['f1']:.3f}")
    print(f"  Parameters: {r['num_params'] / 1e6:.1f}M")
    print(f"  Train time: {r['train_time']:.0f}s")
