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
# # 金融命名实体识别（NER）Fine-tuning
#
# **第 10 章：从文本到特征，Transformer 的突破**
# **对应小节**：Transformer 与 token classification 见第 10.4 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 notebook 使用 PyTorch/CUDA 训练模型。CPU 也能运行，但训练
# > 速度可能很慢。使用 GPU 加速的命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/05_financial_ner_finetuning.py
# > ```
#
#
# ## 目的
# 本 notebook 演示如何在金融文本上 fine-tune Transformer，完成命名实体识别（NER）。
# NER 从非结构化文本中提取公司、金额、日期等结构化实体，从而自动处理业绩说明会、
# SEC 申报文件和新闻中的信息。
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 理解多词实体标注中的 BIO tagging
# - 对齐 subword token 与词级标签
# - 针对 token classification（NER）fine-tune Transformer
# - 使用训练后的模型从金融文本中提取实体
# - 使用 Precision、Recall 与 F1 评估 NER 表现
#
# ## 交叉引用
# - **上游**：`bert_finetuning.py`（fine-tuning 基础）、第 5 章（文本数据）
# - **下游**：第 10 章（根据文本构造结构化特征）
# - **相关内容**：信息提取流水线、知识图谱

# %%
"""金融命名实体识别 Fine-tuning：在金融文本上训练 Transformer NER。"""

import json
import warnings
from collections import Counter

import evaluate
import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)
from transformers import (
    set_seed as set_transformers_seed,
)

from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
N_SAMPLES = 500
N_EPOCHS = 3

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch；transformers Trainer
# 使用独立 RNG，需要显式设置随机种子
set_global_seeds(SEED)
set_transformers_seed(SEED)

CONFIG = {
    "random_seed": SEED,
    "n_samples": N_SAMPLES,
    "n_epochs": N_EPOCHS,
    "model": {
        "base": "ProsusAI/finbert",
        "description": "FinBERT - BERT pre-trained on financial text",
    },
    "dataset": {
        "source": "synthetic (teaching-focused)",
        "schema": "IOB2 (Inside-Outside-Beginning variant 2)",
        "entity_types": ["ORG", "MONEY", "DATE", "PER", "PERCENT"],
        "note": "Synthetic data matches chapter's coarse-grained taxonomy",
    },
    "training": {
        "learning_rate": 2e-5,
        "batch_size": 16,
        "weight_decay": 0.01,
        "max_length": 128,
    },
}

print("=" * 70)
print("EXPERIMENT CONFIGURATION")
print("=" * 70)
print(json.dumps(CONFIG, indent=2))
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")


# %% [markdown]
# ## 2. 生成合成金融 NER 数据集
#
# 这是教学演示：根据少量模板生成带粗粒度实体标签的合成金融句子。生产级 NER 基准应使用
# CoNLL-2003、FiNER-139 等真实标注语料；下方训练流水线保持不变。


# %% [markdown]
# ### 生成合成 NER 数据
# 构造带 BIO 实体标签、形式接近真实金融文本的训练句子。


# %%
def generate_synthetic_ner_data(n_samples: int = 500, seed: int = 42):
    """生成供测试与演示使用的合成金融 NER 数据。

    构造带实体标注、形式接近真实金融文本的句子。
    """
    import random

    random.seed(seed)

    # 模板组成部分
    orgs = ["Apple Inc.", "Microsoft", "Goldman Sachs", "JPMorgan Chase", "Tesla Motors"]
    people = ["Tim Cook", "Satya Nadella", "Warren Buffett", "Elon Musk", "Janet Yellen"]
    money = ["$500 million", "$1.2 billion", "$50,000", "€10 million", "£5.5 billion"]
    dates = ["Q3 2024", "March 15, 2024", "fiscal year 2023", "last quarter", "January 2025"]
    percents = ["15%", "2.5%", "10 percent", "25.7%", "3.2%"]

    templates = [
        ("{ORG}", "announced", "revenue", "of", "{MONEY}", "for", "{DATE}"),
        ("{PER}", "CEO", "of", "{ORG}", "reported", "growth", "of", "{PERCENT}"),
        ("The", "stock", "of", "{ORG}", "rose", "{PERCENT}", "on", "{DATE}"),
        ("{ORG}", "plans", "to", "invest", "{MONEY}", "in", "new", "facilities"),
        ("{PER}", "sold", "{MONEY}", "worth", "of", "{ORG}", "shares"),
    ]

    samples = []
    for _ in range(n_samples):
        template = random.choice(templates)
        tokens = []
        ner_tags = []

        for word in template:
            if word == "{ORG}":
                org = random.choice(orgs)
                org_tokens = org.split()
                tokens.extend(org_tokens)
                ner_tags.append(1)  # B-ORG
                ner_tags.extend([2] * (len(org_tokens) - 1))  # I-ORG
            elif word == "{PER}":
                per = random.choice(people)
                per_tokens = per.split()
                tokens.extend(per_tokens)
                ner_tags.append(7)  # B-PER
                ner_tags.extend([8] * (len(per_tokens) - 1))  # I-PER
            elif word == "{MONEY}":
                mon = random.choice(money)
                mon_tokens = mon.split()
                tokens.extend(mon_tokens)
                ner_tags.append(3)  # B-MONEY
                ner_tags.extend([4] * (len(mon_tokens) - 1))  # I-MONEY
            elif word == "{DATE}":
                date = random.choice(dates)
                date_tokens = date.split()
                tokens.extend(date_tokens)
                ner_tags.append(5)  # B-DATE
                ner_tags.extend([6] * (len(date_tokens) - 1))  # I-DATE
            elif word == "{PERCENT}":
                pct = random.choice(percents)
                pct_tokens = pct.split()
                tokens.extend(pct_tokens)
                ner_tags.append(9)  # B-PERCENT
                ner_tags.extend([10] * (len(pct_tokens) - 1))  # I-PERCENT
            else:
                tokens.append(word)
                ner_tags.append(0)  # O，非实体

        samples.append({"tokens": tokens, "ner_tags": ner_tags})

    return Dataset.from_list(samples)


# %% [markdown]
# ### 加载 NER 数据集
# 使用合成数据生成器加载数据集，并记录数据来源。


# %%
def load_ner_dataset():
    """加载金融 NER 数据集，并明确记录数据来源。

    使用与本章叙述一致的合成数据，实体采用 ORG、MONEY、DATE、PER、PERCENT 等粗粒度
    金融类别，以获得一致且可复现的教学结果。

    返回：
        (dataset, label_list) 元组，其中 label_list 为 BIO 标签 vocabulary
    """
    # 与本章叙述一致的粗粒度金融 NER 标签体系
    label_list = [
        "O",  # 0：非实体
        "B-ORG",  # 1：机构起始
        "I-ORG",  # 2：机构内部
        "B-MONEY",  # 3：金额起始
        "I-MONEY",  # 4：金额内部
        "B-DATE",  # 5：日期起始
        "I-DATE",  # 6：日期内部
        "B-PER",  # 7：人物起始
        "I-PER",  # 8：人物内部
        "B-PERCENT",  # 9：百分比起始
        "I-PERCENT",  # 10：百分比内部
    ]

    print("\n" + "=" * 70)
    print("DATASET PROVENANCE")
    print("=" * 70)
    print("  Source: Synthetic financial NER data")
    print("  Purpose: Teaching BIO tagging and token classification")
    print(f"  Schema: {CONFIG['dataset']['schema']}")
    print(f"  Entity types: {CONFIG['dataset']['entity_types']}")
    print(f"  Samples: {N_SAMPLES}")
    print("\n  Note: Synthetic data provides controlled examples matching")
    print("  the chapter's coarse-grained entity taxonomy. For production")
    print("  NER, use annotated datasets like CoNLL-2003 or domain-specific")
    print("  corpora with appropriate label mappings.")
    print("=" * 70 + "\n")

    return generate_synthetic_ner_data(n_samples=N_SAMPLES, seed=SEED), label_list


# %%
# 加载数据集与标签体系
dataset, LABEL_LIST = load_ner_dataset()

# 根据数据集标签体系构造标签映射
id2label = dict(enumerate(LABEL_LIST))
label2id = {label: i for i, label in id2label.items()}

# 切分训练集与测试集
split = dataset.train_test_split(test_size=0.2, seed=SEED)
print(f"Train: {len(split['train'])}, Test: {len(split['test'])}")

# %%
# 预览数据
print("\nSample tokens and tags:")
example = split["train"][0]
for token, tag in zip(example["tokens"][:10], example["ner_tags"][:10], strict=False):
    print(f"  {token:15} -> {id2label[tag]}")

# %% [markdown]
# ## Token Classification 的分词处理
#
# Token classification 要求将标签与 subword token 对齐。一个词被拆为多个 subword 时，
# 只给第一个 subword 分配标签，其余位置使用 -100，使 loss 忽略这些位置。

# %%
# 加载 tokenizer
model_name = "ProsusAI/finbert"  # 金融领域使用 FinBERT
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize_and_align_labels(examples):
    """执行分词，并将标签与 subword token 对齐。"""
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        padding="max_length",
        max_length=128,
    )

    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []

        for word_idx in word_ids:
            if word_idx is None:
                # 特殊 token 标记为 -100
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # 每个词的首个 token 获得标签
                label_ids.append(label[word_idx])
            else:
                # 后续 subword 标记为 -100
                label_ids.append(-100)
            previous_word_idx = word_idx

        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


# 对数据集分词
tokenized_dataset = split.map(
    tokenize_and_align_labels,
    batched=True,
    remove_columns=split["train"].column_names,
)

# %%
# 加载模型
model = AutoModelForTokenClassification.from_pretrained(
    model_name,
    num_labels=len(LABEL_LIST),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
)

# 数据整理器
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

# %%
# 指标：优先使用 seqeval；未安装时回退到 sklearn
try:
    seqeval = evaluate.load("seqeval")
    SEQEVAL_AVAILABLE = True
except Exception:
    SEQEVAL_AVAILABLE = False
    print("seqeval not available, using sklearn metrics fallback")
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(eval_pred):
    """计算 NER 评估指标。

    同时处理 (predictions, labels) 元组与 EvalPrediction 对象，以兼容不同版本的
    Hugging Face transformers。
    """
    # 同时处理元组与 EvalPrediction 对象格式
    if hasattr(eval_pred, "predictions"):
        # EvalPrediction 对象
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids
    else:
        # 元组格式
        predictions, labels = eval_pred

    predictions = np.argmax(predictions, axis=2)

    # 移除被忽略的索引，即特殊 token
    true_predictions = [
        [LABEL_LIST[pred] for (pred, lab) in zip(prediction, label, strict=False) if lab != -100]
        for prediction, label in zip(predictions, labels, strict=False)
    ]
    true_labels = [
        [LABEL_LIST[lab] for (pred, lab) in zip(prediction, label, strict=False) if lab != -100]
        for prediction, label in zip(predictions, labels, strict=False)
    ]

    if SEQEVAL_AVAILABLE:
        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }
    else:
        # 展平后计算 sklearn 指标；这是 token 级而非实体级指标
        flat_preds = [tag for seq in true_predictions for tag in seq]
        flat_labels = [tag for seq in true_labels for tag in seq]
        return {
            "precision": precision_score(
                flat_labels, flat_preds, average="weighted", zero_division=0
            ),
            "recall": recall_score(flat_labels, flat_preds, average="weighted", zero_division=0),
            "f1": f1_score(flat_labels, flat_preds, average="weighted", zero_division=0),
            "accuracy": accuracy_score(flat_labels, flat_preds),
        }


# %%
# 训练参数；将 checkpoint 保存到本章输出目录
chapter_dir = get_chapter_dir(10)
output_dir = chapter_dir / "output" / "financial_ner"
output_dir.mkdir(parents=True, exist_ok=True)

# 使用兼容不同版本的参数名构造训练参数字典
# transformers 4.36+ 使用 eval_strategy，旧版本使用 evaluation_strategy
import inspect

eval_strat_key = "eval_strategy"  # 默认使用新版 API
try:
    sig = inspect.signature(TrainingArguments)
    if "evaluation_strategy" in sig.parameters and "eval_strategy" not in sig.parameters:
        eval_strat_key = "evaluation_strategy"
except Exception:
    pass  # 使用默认值

training_kwargs = {
    "output_dir": str(output_dir),
    eval_strat_key: "epoch",
    "save_strategy": "epoch",
    "learning_rate": 2e-5,
    "per_device_train_batch_size": 16,
    "per_device_eval_batch_size": 16,
    "num_train_epochs": N_EPOCHS,
    "weight_decay": 0.01,
    "load_best_model_at_end": True,
    "metric_for_best_model": "f1",
    "report_to": "none",
    "fp16": torch.cuda.is_available(),
}

training_args = TrainingArguments(**training_kwargs)

# 训练器
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# %%
# 训练
print("Training NER model...")
trainer.train()

# 评估
results = trainer.evaluate()
print("\nTest Results:")
print(f"  Precision: {results['eval_precision']:.3f}")
print(f"  Recall: {results['eval_recall']:.3f}")
print(f"  F1: {results['eval_f1']:.3f}")

# %% [markdown]
# ## 实体提取示例
#
# 在金融样本句子上运行模型。


# %%
def extract_entities(text: str) -> list[tuple[str, str]]:
    """使用 fine-tuned 模型从文本中提取命名实体。"""
    # 分词
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )

    # 将输入移动到模型所在设备
    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(outputs.logits, dim=2)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    # 获取需要过滤的特殊 token
    special_tokens = set(tokenizer.all_special_tokens)

    # 提取实体
    entities = []
    current_entity = []
    current_type = None

    for token, pred in zip(tokens, predictions[0], strict=False):
        # 跳过 [CLS]、[SEP]、[PAD] 等特殊 token
        if token in special_tokens:
            continue

        label = id2label[pred.item()]

        if label.startswith("B-"):
            # 如存在上一实体，则先保存
            if current_entity:
                entity_text = tokenizer.convert_tokens_to_string(current_entity)
                entities.append((entity_text.strip(), current_type))

            # 开始新实体
            current_entity = [token]
            current_type = label[2:]

        elif label.startswith("I-") and current_type == label[2:]:
            # 继续当前实体
            current_entity.append(token)

        else:
            # 结束当前实体
            if current_entity:
                entity_text = tokenizer.convert_tokens_to_string(current_entity)
                entities.append((entity_text.strip(), current_type))
                current_entity = []
                current_type = None

    # 保存最后一个实体
    if current_entity:
        entity_text = tokenizer.convert_tokens_to_string(current_entity)
        entities.append((entity_text.strip(), current_type))

    return entities


# 测试句子
test_sentences = [
    "Apple Inc. reported quarterly revenue of $94.8 billion in January 2024.",
    "Goldman Sachs CEO David Solomon announced a 15% increase in dividends.",
    "Tesla shares rose 5% following Elon Musk's announcement.",
]

print("\n" + "=" * 60)
print("ENTITY EXTRACTION EXAMPLES")
print("=" * 60)

for sentence in test_sentences:
    print(f"\nText: {sentence}")
    entities = extract_entities(sentence)
    if entities:
        print("Entities:")
        for text, etype in entities:
            print(f"  - {text}: {etype}")
    else:
        print("  (No entities detected)")

# %%
# 实体分布可视化

# 获取测试集预测
predictions = trainer.predict(tokenized_dataset["test"])
pred_labels = np.argmax(predictions.predictions, axis=2)

# 统计实体类型，不含 O 与 -100
entity_counts = Counter()
for pred_seq, label_seq in zip(pred_labels, predictions.label_ids, strict=False):
    for p, l in zip(pred_seq, label_seq, strict=False):
        if l != -100 and id2label[p] != "O":
            entity_type = id2label[p].split("-")[1]
            entity_counts[entity_type] += 1

fig, ax = plt.subplots(figsize=(8, 5))
types = list(entity_counts.keys())
counts = list(entity_counts.values())

bars = ax.bar(types, counts, color="#0a1628")
ax.set_xlabel("Entity Type")
ax.set_ylabel("Count")
ax.set_title("Predicted Entity Distribution on Test Set")

for bar in bars:
    height = bar.get_height()
    ax.annotate(
        f"{height}",
        xy=(bar.get_x() + bar.get_width() / 2, height),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
    )

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 下游特征工程：从实体到机器学习特征
#
# 只有将 NER 输出转换为机器学习模型可用的结构化特征，实体提取才有实际价值。本节演示
# 如何根据提取出的实体构造量化特征。

# %%
# ============================================================================
# 下游特征示例：将实体计数作为特征
# ============================================================================
# 将 NER 输出接入机器学习特征工程

print("\n" + "=" * 70)
print("DOWNSTREAM FEATURE ENGINEERING")
print("=" * 70)


def extract_entity_features(text: str) -> dict:
    """
    从文本中提取基于 NER 的特征，供机器学习建模使用。

    返回：
        根据已提取实体构造的特征字典。
    """
    entities = extract_entities(text)

    # 初始化特征计数
    features = {
        "n_org": 0,  # 提及的机构数量
        "n_money": 0,  # 金额数量
        "n_date": 0,  # 日期数量
        "n_per": 0,  # 人物数量
        "n_percent": 0,  # 百分比数量
        "n_total_entities": 0,  # 实体总数
        "has_money": 0,  # 二元特征：是否提及金额
        "has_multiple_orgs": 0,  # 二元特征：是否提及超过一个机构
    }

    for _, etype in entities:
        features["n_total_entities"] += 1
        if etype == "ORG":
            features["n_org"] += 1
        elif etype == "MONEY":
            features["n_money"] += 1
        elif etype == "DATE":
            features["n_date"] += 1
        elif etype == "PER":
            features["n_per"] += 1
        elif etype == "PERCENT":
            features["n_percent"] += 1

    # 派生特征
    features["has_money"] = 1 if features["n_money"] > 0 else 0
    features["has_multiple_orgs"] = 1 if features["n_org"] > 1 else 0

    return features


# 在金融样本文本上演示
sample_texts = [
    "Apple Inc. reported quarterly revenue of $94.8 billion in January 2024.",
    "Goldman Sachs CEO David Solomon announced a 15% increase in dividends.",
    "The Federal Reserve raised interest rates by 0.25% following inflation data.",
    "Tesla shares rose 5% after Elon Musk announced new factory plans.",
]

import polars as pl

feature_records = []
for text in sample_texts:
    features = extract_entity_features(text)
    features["text"] = text[:50] + "..." if len(text) > 50 else text
    feature_records.append(features)

features_df = pl.DataFrame(feature_records).select(
    ["text", "n_org", "n_money", "n_per", "n_percent", "has_money", "n_total_entities"]
)
features_df

# %% [markdown]
# ## 要点
#
# 1. **Token classification** 将 Transformer 从文档级预测扩展到词级预测，从而能够从
#    非结构化文本中提取结构化信息。
#
# 2. **BIO tagging** 用于处理多词实体：B-ORG 标记起始，I-ORG 标记延续，O 表示非实体。
#
# 3. **Subword 对齐十分关键**：tokenizer 拆词后，只有第一个 subword 获得标签，其余位置
#    使用 -100，在 loss 中被忽略。
#
# 4. 金融 NER 可以从业绩说明会、申报文件和新闻中**自动提取**公司、金额、日期与人物。
#
# 5. **将实体计数作为特征**：文档中的实体数量与类型可以构造机器学习结构化特征，
#    补充情绪分析。
