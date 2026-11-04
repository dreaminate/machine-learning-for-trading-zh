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
# <a id="financial-named-entity-recognition-ner-fine-tuning"></a>
#
# # 微调模型以进行金融命名实体识别（NER）
#
# **第 10 章：从文本到特征，Transformer 的突破**
# **书中对应内容**：Transformer 与词元分类见第 10.4 节
#
# **Docker 镜像**：`ml4t-gpu`
#
# > **建议使用 GPU**：本 Notebook 使用 PyTorch/CUDA 训练模型。CPU 也能运行，但训练
# > 速度可能很慢。使用 GPU 加速的命令如下：
# > ```bash
# > docker compose run --rm ml4t-gpu python 10_text_feature_engineering/05_financial_ner_finetuning.py
# > ```
#
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# 命名实体识别会将句子转换为结构化字段：哪些片段是机构、哪些是金额、哪些是日期。这样，申报文件或财报电话
# 会议内容就可以进行查询，这是从文本到表格的关键一步。
#
# 此任务与 `04_bert_finetuning` 中的情绪分类不同，而大部分困难正源于此：标签标记的是句子的一部分，而非
# 整个句子；Transformer 处理的是与完整词语不完全对应的子词。因此，下方的大部分工作都是对齐标签与词元；
# 值得仔细阅读的是将词级标签映射到子词词元的函数。
#
# 此处以实体片段为单位：标签标记实体的起点和终点，而不是说明整个句子的主题。
#
# 此处的数据由模板生成，而非人工标注。这样能确保 Notebook 可运行，但也会带来一个本 Notebook 会测量而非回避的
# 后果：生成器会重复产出相同句子，因此测试集中的许多句子也出现在训练集中，这会使得分接近上限。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 读写 BIO 标签，并说明多词实体若以 `I-` 开始会造成什么问题。
# - 将词级标签与 Transformer 的子词词元对齐，并说明哪些子词会获得标签、哪些会被损失函数忽略。
# - 微调 Transformer 进行词元分类，并按实体而非词元逐一评分。
# - 检查生成数据中的留出切分是否真的与训练数据分离。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.4 节。
# - 先阅读 `04_bert_finetuning.py`，了解 Trainer 的操作机制；此处不再重复说明。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `04_bert_finetuning.py`：将相同的 Trainer 应用于整句分类。
# - `09_filing_text_signals.py`：大规模提取申报文件特征。

# %%
"""微调 Transformer 进行金融命名实体识别。"""

import json
import random
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch

# 通过这两个程序库导入的 `multiprocess` 会在编译阶段触发 SyntaxWarning，因此导入后设置模块级过滤器为时已晚；
# 警告会进入提交的渲染结果，并包含生成该结果的环境绝对路径。
with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import evaluate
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
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
SEED = 42
N_SAMPLES = 500
N_EPOCHS = 3

# %% [markdown]
# `set_global_seeds` 会设置 Python、NumPy 和 Torch 的随机种子。Trainer 使用自身的随机数生成器进行打乱和
# dropout；必须单独设置其种子，否则运行结果不可复现。


# %%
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

print(json.dumps(CONFIG, indent=2))

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# %% [markdown]
# <a id="the-data-and-why-it-is-generated"></a>
#
# ## 数据，以及采用合成数据的原因
#
# 标注 NER 语料成本较高，因为需要人工标记每个实体片段，因此本 Notebook 改为使用模板生成句子。需要明确其中
# 的取舍：下方的流水线与处理 CoNLL-2003、FiNER-139 或自有标注时完全相同，但在此合成数据上得到的分数不能
# 代表真实语料上的表现。
#
# 生成器使用五种句子模板，每种实体槽位有五个备选值；构造句子的同时直接写入标签，因此标签正确性由构造过程
# 保证，而非依赖人工标注。


# %%
def generate_synthetic_ner_data(n_samples: int = 500, seed: int = 42):
    """抽取 *n_samples* 条由模板生成并带有 BIO 标签的金融句子。

    每个槽位可选词汇的数量刻意保持较少，因此可生成的不同句子数量有限；抽样数量超过该上限后，就会出现重复句子。
    """
    random.seed(seed)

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
# 此处固定标签词汇表，而非根据数据推断；这样每次运行时标签 ID 的含义保持一致，即使某次样本缺少某个类别，
# 也不会导致其他类别重新编号。


# %%
def load_ner_dataset():
    """加载金融 NER 数据集，并明确记录数据来源。

    使用与本章叙述一致的合成数据，实体采用 ORG、MONEY、DATE、PER、PERCENT 等粗粒度
    金融类别，以获得一致且可复现的教学结果。

    返回：
        (dataset, label_list) 元组，其中 label_list 为 BIO 标签词汇表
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
dataset, LABEL_LIST = load_ner_dataset()

id2label = dict(enumerate(LABEL_LIST))
label2id = {label: i for i, label in id2label.items()}

split = dataset.train_test_split(test_size=0.2, seed=SEED)
print(f"Train: {len(split['train'])}, Test: {len(split['test'])}")

# %% [markdown]
# <a id="how-much-of-the-test-set-is-already-in-training"></a>
#
# ### 测试集中有多少句子已经出现在训练集中
#
# 该生成器只能生成数百条不同句子：其中四种模板各有三个实体槽位，另一种有两个槽位，每个槽位都有五个选项。
# 每次抽样彼此独立且采用有放回抽样，因此样本数量远未达到理论上限时，相同句子就会反复出现；这是生日问题
# 导致的碰撞，而非可生成句子不足。
#
# 这里真正重要的是其后果：对含有重复句子的样本进行随机切分，会使相同句子的副本同时出现在训练集和测试集中，
# 因此模型的一部分评分来自它训练时见过的句子。值得直接统计这种情况，而非凭空假设，因为它正是下方分数表现
# 如此之高的原因。计数依据是完全相同的词元序列。

# %%
train_sentences = [" ".join(row) for row in split["train"]["tokens"]]
test_sentences = [" ".join(row) for row in split["test"]["tokens"]]
distinct_test = set(test_sentences)
memorized = distinct_test & set(train_sentences)

print(f"Sentences drawn: {len(dataset):,}, distinct: {len(set(train_sentences) | distinct_test):,}")
print(f"Distinct test sentences: {len(distinct_test)}")
print(f"  of which also appear verbatim in training: {len(memorized)}")

# %% [markdown]
# 下方示例为每个词元添加了标签。`B-` 表示实体起始，`I-` 表示延续前一个实体，`O` 表示实体之外的内容。
# 因此，两词组成的公司名称会标为 `B-ORG`，后接 `I-ORG`；这样该体系才能标明一个实体的结束位置和下一个实体
# 的开始位置。

# %%
example = split["train"][0]
for token, tag in zip(example["tokens"][:10], example["ner_tags"][:10], strict=True):
    print(f"  {token:15} -> {id2label[tag]}")

# %% [markdown]
# <a id="aligning-labels-to-subwords"></a>
#
# ## 将标签与子词对齐
#
# 每个词对应一个标签；模型读取的则是子词词元，因此 "JPMorgan" 可能被拆分为三个子词。必须确定哪个子词
# 应承载该词的标签。
#
# 下方约定将标签赋给每个词的第一个子词，并将其余子词标为 -100；PyTorch 的交叉熵损失会忽略这一数值。因此，
# 损失按词而非子词计算，不会因为某个词碰巧被拆分为更多片段，就使其权重高于未拆分的词。若此处处理错误，NER
# 流水线通常仍可正常训练，却会得到很差的评分。

# %%
model_name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize_and_align_labels(examples):
    """执行分词，并将标签与子词词元对齐。"""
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
                # 特殊词元标记为 -100
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # 每个词的首个子词词元获得标签
                label_ids.append(label[word_idx])
            else:
                # 后续子词标记为 -100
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
        # 展平后计算 sklearn 指标；这是词元级而非实体级指标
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
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# %%
print("Training NER model...")
trainer.train()

results = trainer.evaluate()
print("\nTest Results:")
print(f"  Precision: {results['eval_precision']:.3f}")
print(f"  Recall: {results['eval_recall']:.3f}")
print(f"  F1: {results['eval_f1']:.3f}")

# %% [markdown]
# <a id="what-these-scores-are-measuring"></a>
#
# ### 这些分数衡量的内容
#
# 分数接近上限，而切分后打印的计数说明了原因：大多数不同的测试句子都原样出现在训练集中。模型面对的是自己
# 已经见过的句子，自然能够复现它们；指标报告的正是这一结果。
#
# 因此应将这个数值视为流程连通性检查。它说明分词器、子词到词的标签对齐、数据整理器和训练循环已正确连接；
# 这确实值得验证，而且这些环节最容易在 NER 流水线中悄然出错。但该数值并不能说明模型能否识别此前未见过的实体。
#
# 在 CoNLL-2003、FiNER-139 或自有申报文件等真实标注语料上，才会出现值得分析的错误：边界标错、将股票代码
# 识别为普通词语，或遇到模型从未见过的机构。针对这些语料，下方流水线无需更改，只需替换数据。
#
# 在相信任何 NER 指标之前，还要检查第二点。标准指标是实体级指标，只有片段的完整边界和类型都匹配时才计为
# 正确；该指标由 `seqeval` 计算。若未安装 `seqeval`，本 Notebook 会回退到 `sklearn` 的词元级评分。该评分
# 更宽松，因为一个片段即使有一个词元错误，其余部分仍能得分。在这种高度重复的数据上，两种指标结果一致；
# 在真实数据上则不会，因此应报告实体级指标。

# %% [markdown]
# <a id="reading-entities-back-out"></a>
#
# ## 还原实体片段
#
# 词元分类模型会为每个子词词元输出一个标签。若要将其还原为下游系统所需的实体片段，就要按标签对连续词元
# 分组；`B-` 和 `I-` 的区别正是为此设计的，下方函数也会执行这一操作。


# %%
def extract_entities(text: str) -> list[tuple[str, str]]:
    """使用微调后的模型从文本中提取命名实体。"""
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

    # 获取需要过滤的特殊词元
    special_tokens = set(tokenizer.all_special_tokens)

    # 提取实体
    entities = []
    current_entity = []
    current_type = None

    for token, pred in zip(tokens, predictions[0], strict=False):
        # 跳过 [CLS]、[SEP]、[PAD] 等特殊词元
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

# %% [markdown]
# <a id="how-many-of-each-type-it-found-against-how-many-there-were"></a>
#
# ## 各实体类型的识别数量与真实数量对比
#
# 只统计 `B-` 标签就能得到实体数量。统计所有非 `O` 标签，则得到带标签的词元数，会将每个多词片段重复计数；
# 而此处的机构和人物通常由两个词构成，百分比通常为一个词，这会不均匀地抬高不同类别的数量，使分布反映片段
# 长度，而非实体频率。
#
# 单看预测数量也无法回答图表暗示的问题。真实标签已经可用，因此图中同时展示真实值和预测值。对于此处数据，
# 每组的两根柱子完全重合；这正是切分后计算出的数据重叠程度在结果中的体现，而非一个独立发现。

# %%
predictions = trainer.predict(tokenized_dataset["test"])
pred_labels = np.argmax(predictions.predictions, axis=2)

predicted_counts, true_counts = Counter(), Counter()
for pred_seq, label_seq in zip(pred_labels, predictions.label_ids, strict=True):
    for predicted, actual in zip(pred_seq, label_seq, strict=True):
        if actual == -100:
            continue
        # `B-` 表示一个实体的开始，因此每个 `B-` 对应一个实体；`I-` 表示延续同一实体。
        if id2label[predicted].startswith("B-"):
            predicted_counts[id2label[predicted][2:]] += 1
        if id2label[actual].startswith("B-"):
            true_counts[id2label[actual][2:]] += 1

entity_types = sorted(set(predicted_counts) | set(true_counts))
print({t: (true_counts[t], predicted_counts[t]) for t in entity_types})

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
positions = np.arange(len(entity_types))
width = 0.38

ax.bar(
    positions - width / 2,
    [true_counts[t] for t in entity_types],
    width,
    label="In the labels",
    color=COLORS["blue"],
)
ax.bar(
    positions + width / 2,
    [predicted_counts[t] for t in entity_types],
    width,
    label="Predicted",
    color=COLORS["amber"],
)

ax.set_xticks(positions)
ax.set_xticklabels(entity_types)
ax.set_xlabel("Entity type")
ax.set_ylabel("Entities in the test split")
ax.set_title("Entity counts by type, labeled against predicted")
ax.legend(fontsize=7)

show_with_alt(
    fig,
    "A grouped bar chart over the entity types present in the test split, with one pair of "
    "bars per type: the left bar of each pair counts the entities in the test labels and the "
    "right bar counts those the model predicted, the two distinguished by color and named in "
    "the legend. Entity type runs along the horizontal axis and entity count up the vertical. "
    "Drawn to set the entity mix the fine-tuned model recovers against the mix the labels "
    "carry.",
)

# %% [markdown]
# <a id="downstream-feature-engineering-from-entities-to-ml-features"></a>
#
# ## 下游特征工程：从实体到机器学习特征
#
# 统计文档提及的实体数量，是 NER 最简单且最适合作为起点的特征：申报文件提及了多少家机构，作出了多少项带
# 日期的承诺，引用了多少个数值。这些计数可直接输入模型，但只有先识别实体片段才能得到。


# %%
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
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **检查生成数据的测试切分是否真正留出。** 词汇表有限的生成器会重复产出句子，因此随机切分后，相同句子
#    会同时出现在训练集和测试集中。只需一行代码统计两部分的不同句子数量，就能知道分数代表什么；若不进行
#    这一步，接近饱和的指标就无法与模型真正表现优秀区分开来。
# 2. **子词对齐是词元分类流水线最容易悄然出错的地方。** 标签按词标注，模型读取子词；只有第一个子词应保留
#    标签，其余子词应由损失函数忽略。即使这一步出错，代码仍会运行、完成训练并报告数值。
# 3. **BIO 不仅用于标记类别，也用于标记边界。** `B-` 开始、`I-` 延续的规则，能区分相邻的两家机构和一家由
#    两个词组成的机构。仅按类型标注词元的方案无法区分二者。
# 4. **根据实体起始标签计数。** 统计所有非 `O` 词元得到的是词元数；由于各类实体的片段长度不同，这会使类型
#    分布变成各类实体通常包含多少个词的分布。
# 5. **实体级和词元级分数是不同指标。** 只有实体边界和类型都匹配时，片段才算正确；`seqeval` 计算的正是
#    实体级分数，也是应该报告的指标。若片段边界有误，词元级评分仍会给出部分分数。
# 6. **输出是特征，而非答案。** 每份文档中的机构、金额和日期计数，都是模型可以直接读取的结构化列；这正是
#    对申报文件语料运行 NER 的目的。
