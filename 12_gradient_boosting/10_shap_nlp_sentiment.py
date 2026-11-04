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
# <a id="interpreting-financial-nlp-models-with-shap"></a>
#
# # 使用 SHAP 解释金融 NLP 模型
#
# **第 12 章：表格数据的高级模型**
# **第 12.5 节：使用 SHAP 解释模型**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 将 SHAP 的应用从表格模型扩展到预训练金融语言模型。它考察 token 归因是否支持 FinBERT 的情感判断，并展示一个 token 的贡献如何随上下文变化。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
#
# - 使用 token 级 SHAP 值解释 Transformer 的情感概率；
# - 区分 token 对单次预测的贡献与其独立的情感含义；
# - 通过控制文本扰动检验上下文解释；以及
# - 说明归因在模型验证中能证明和不能证明什么。
#
# **预备知识**：第 12.5 节的 SHAP 内容，以及第 10 章的金融文本特征。首次使用时，本 notebook 会下载固定版本的 FinBERT-tone 检查点。支持 CUDA 的 PyTorch 环境运行更快，但相同推理流程也可在 CPU 上运行。

# %%
"""对 FinBERT 应用 SHAP，进行 token 级金融情感归因。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import torch  # isort:skip  # 在 SHAP 之前导入，以先初始化 CUDA runtime。
import shap
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
MAX_SENTENCES = 0  # 0 表示使用完整教学样本
SEED = 42

# %%
set_global_seeds(SEED)

MODEL_NAME = "yiyanghkust/finbert-tone"
MODEL_REVISION = "4921590d3c0c3832c0efea24c8381ce0bda7844b"
LABEL_ORDER = ("Negative", "Neutral", "Positive")
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Inference device: {'CUDA GPU' if TORCH_DEVICE.type == 'cuda' else 'CPU'}")
print(f"FinBERT revision: {MODEL_REVISION[:12]}")

# %% [markdown]
# <a id="load-a-pinned-finbert-checkpoint"></a>
#
# ## 加载固定版本的 FinBERT 检查点
#
# FinBERT-tone 已针对三分类金融情感任务完成微调。固定模型版本会将权重和 tokenizer 纳入本 notebook 的可复现约定。我们会先验证检查点原生类别索引，再将输出统一重排为面向读者的顺序：Negative、Neutral、Positive。

# %%
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    revision=MODEL_REVISION,
).to(TORCH_DEVICE)
model.eval()

model_labels = tuple(model.config.id2label[index] for index in range(model.config.num_labels))
if set(model_labels) != set(LABEL_ORDER):
    raise ValueError(f"Unexpected FinBERT labels: {model_labels}")

# %% [markdown]
# 概率封装函数是 FinBERT 和 SHAP 之间唯一的类别顺序边界。它会将推理分批执行，对原生 logits 应用 softmax，并依据检查点的标签元数据重新排列列，而非假定模型索引具有特定含义。


# %%
def predict_proba(texts):
    """按 LABEL_ORDER 顺序返回 FinBERT 概率，供 SHAP 使用。"""
    text_batch = [str(text) for text in texts]
    encoded = tokenizer(text_batch, padding=True, return_tensors="pt").to(TORCH_DEVICE)
    with torch.inference_mode():
        native_probabilities = torch.softmax(model(**encoded).logits, dim=-1).cpu().numpy()
    display_indices = [model_labels.index(label) for label in LABEL_ORDER]
    return native_probabilities[:, display_indices]


# %% [markdown]
# 归因分析前，我们用五个短句了解模型的行为。这些句子是构造的教学示例，并非带标签的评估样本，因此置信度反映的是模型对各示例的确信程度，而非样本外准确率。

# %%
test_sentences = [
    "Revenue growth exceeded analyst expectations.",
    "The company announced significant layoffs.",
    "Net loss narrowed from the prior year.",
    "Guidance was raised for the fiscal year.",
    "Management expressed concerns about margin pressure.",
]

test_probabilities = predict_proba(test_sentences)
winner_indices = test_probabilities.argmax(axis=1)

prediction_summary = pl.DataFrame(
    {
        "text": test_sentences,
        "prediction": [LABEL_ORDER[index] for index in winner_indices],
        "confidence": test_probabilities.max(axis=1),
    }
)
prediction_summary

# %% [markdown]
# <a id="explain-individual-predictions"></a>
#
# ## 解释单次预测
#
# 文本 masker 会隐藏 token 组并调用概率封装函数，从而形成各类组合。被解释的输出是概率，因此每个 SHAP 值表示相对于解释器基准值的概率点贡献。正值会提高指定类别的概率，负值则会降低该概率。

# %%
# 每次调用都传入 silent=True：partition explainer 的 tqdm 进度条会写入 stderr。
explainer = shap.Explainer(
    predict_proba,
    tokenizer,
    output_names=list(LABEL_ORDER),
    algorithm="partition",
)

explain_sentences = [
    "Net loss narrowed significantly from the prior year.",
    "Revenue growth slowed amid weakening demand.",
    "The company raised its full-year guidance.",
]

explain_probabilities = predict_proba(explain_sentences)
explain_winners = explain_probabilities.argmax(axis=1)
shap_values = explainer(explain_sentences, silent=True)

# %% [markdown]
# 每个面板都按 token 对该句预测类别的绝对贡献值排序。颜色方向以预测类别为参照：绿色会提高其概率，红色会降低其概率。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

panel_rows = []
max_abs_contribution = 0.0
for sentence_index, (sentence, class_index) in enumerate(
    zip(explain_sentences, explain_winners, strict=True)
):
    tokens = shap_values[sentence_index].data
    values = shap_values[sentence_index, :, class_index].values
    contributions = [
        (str(token).strip(), float(value))
        for token, value in zip(tokens, values, strict=True)
        if str(token).strip() and str(token).strip() not in {"[CLS]", "[SEP]", "[PAD]"}
    ]
    strongest = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:6]
    max_abs_contribution = max(max_abs_contribution, *(abs(value) for _, value in strongest))
    predicted = LABEL_ORDER[class_index]
    panel_rows.append((sentence, predicted, strongest))

for ax, (_, predicted, strongest) in zip(axes, panel_rows, strict=True):
    tokens = [token for token, _ in strongest]
    contributions = [value for _, value in strongest]
    colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

    ax.barh(tokens, contributions, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(-1.05 * max_abs_contribution, 1.05 * max_abs_contribution)
    ax.set_title(f"Predicted: {predicted}", loc="left")
    zero_line(ax, axis="x")

axes[1].set_ylabel("Token")
axes[-1].set_xlabel("SHAP contribution to predicted-class probability")
fig.suptitle("Token contributions behind each FinBERT decision", x=0.06, ha="left")
show_with_alt(
    fig,
    "One horizontal bar chart per sentence, each showing the tokens with the largest "
    "SHAP contributions to that sentence's predicted class, coloured by sign against a "
    "line at zero.",
)

# %% [markdown]
# <a id="controlled-context-test-narrowed-versus-widened"></a>
#
# ## 控制上下文检验：narrowed 与 widened
#
# token 的 SHAP 值取决于完整输入，而非仅由 token 本身决定。为检验这一区别，我们固定句子模板，只将 *narrowed* 替换为 *widened*。由此产生的预测和 Positive 类归因可用于对上下文解释进行对抗式检验。局部解释看起来合理，并不保证模型面对相近输入时也会给出合理响应。

# %%
context_sentences = [
    "Net loss narrowed significantly from the prior year.",
    "Net loss widened significantly from the prior year.",
]
context_probabilities = predict_proba(context_sentences)
context_shap = explainer(context_sentences, silent=True)
positive_index = LABEL_ORDER.index("Positive")

context_summary = pl.DataFrame(
    {
        "wording": ["narrowed", "widened"],
        "prediction": [LABEL_ORDER[index] for index in context_probabilities.argmax(axis=1)],
        "positive_probability": context_probabilities[:, positive_index],
    }
)
context_summary

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

context_panels = []
context_limit = 0.0
for sentence_index, wording in enumerate(("narrowed", "widened")):
    tokens = context_shap[sentence_index].data
    values = context_shap[sentence_index, :, positive_index].values
    contributions = [
        (str(token).strip(), float(value))
        for token, value in zip(tokens, values, strict=True)
        if str(token).strip() and str(token).strip() not in {"[CLS]", "[SEP]", "[PAD]"}
    ]
    strongest = sorted(contributions, key=lambda item: abs(item[1]), reverse=True)[:7]
    context_limit = max(context_limit, *(abs(value) for _, value in strongest))
    context_panels.append((wording, strongest))

for ax, (wording, strongest) in zip(axes, context_panels, strict=True):
    tokens = [token for token, _ in strongest]
    contributions = [value for _, value in strongest]
    colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

    ax.barh(tokens, contributions, color=colors)
    ax.invert_yaxis()
    ax.set_xlim(-1.05 * context_limit, 1.05 * context_limit)
    ax.set_title(wording.capitalize(), loc="left")
    zero_line(ax, axis="x")

fig.supylabel("Token")
fig.supxlabel("SHAP contribution to Positive probability")
fig.suptitle("Token contributions with one word changed", x=0.06, ha="left")
show_with_alt(
    fig,
    "Two horizontal bar charts of token SHAP contributions to the Positive class, one "
    "per wording of the same sentence template, coloured by sign against a line at zero.",
)

# %% [markdown]
# <a id="aggregate-a-small-teaching-sample"></a>
#
# ## 汇总小规模教学样本
#
# 汇总有符号的 Positive 类贡献可以揭示重复模式，但下方十个构造句子的样本规模太小、选择也过于精心，不足以支持有关整体金融词汇的主张。因此，该图仅用于诊断本教学样本。语料中重复出现的 token 会在总和中重复计入。

# %%
teaching_sentences = [
    "Revenue exceeded expectations.",
    "Profit margins improved significantly.",
    "The company beat analyst estimates.",
    "Earnings per share increased.",
    "Growth accelerated in Q4.",
    "Sales declined sharply.",
    "Losses mounted during the quarter.",
    "Margins contracted due to costs.",
    "Revenue missed forecasts.",
    "Guidance was lowered.",
]
if MAX_SENTENCES > 0:
    teaching_sentences = teaching_sentences[:MAX_SENTENCES]

teaching_shap = explainer(teaching_sentences, silent=True)

token_totals: dict[str, float] = {}
for sentence_index in range(len(teaching_sentences)):
    tokens = teaching_shap[sentence_index].data
    values = teaching_shap[sentence_index, :, positive_index].values
    for token, value in zip(tokens, values, strict=True):
        normalized = str(token).strip().lower()
        if not normalized or normalized in {"[cls]", "[sep]", "[pad]"}:
            continue
        token_totals[normalized] = token_totals.get(normalized, 0.0) + float(value)

top_positive = sorted(
    ((token, value) for token, value in token_totals.items() if value > 0),
    key=lambda item: item[1],
    reverse=True,
)[:6]
top_negative = sorted(
    ((token, value) for token, value in token_totals.items() if value < 0),
    key=lambda item: item[1],
)[:6]
ranked_tokens = sorted(
    ((token, value) for token, value in top_negative + top_positive if abs(value) >= 0.01),
    key=lambda item: item[1],
)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])

tokens = [token for token, _ in ranked_tokens]
contributions = [value for _, value in ranked_tokens]
colors = [COLORS["positive"] if value >= 0 else COLORS["negative"] for value in contributions]

ax.barh(tokens, contributions, color=colors)
zero_line(ax, axis="x")
ax.set_xlabel("Summed SHAP contribution to Positive probability")
ax.set_ylabel("Token")
add_message_title(
    ax,
    "Summed token contribution to the Positive class",
    subtitle="Signed totals across the constructed teaching sentences",
)
show_with_alt(
    fig,
    "Horizontal bars of each token's summed SHAP contribution to the Positive class "
    "across the sample, coloured by sign against a line at zero.",
)

# %% [markdown]
# <a id="what-attribution-can-support"></a>
#
# ## 归因能提供什么依据
#
# - **模型验证**：token 归因可以揭示模型是否依赖不合理的线索或值得进一步检验的语言模式，但不能证明训练数据不存在泄漏。
# - **调试**：控制文本扰动有助于发现脆弱或违反直觉的决策，但解释仍局限于特定模型、masker 和输入。
# - **研究假设**：在具有代表性的语料中重复出现的归因模式，可能促使研究者提出候选信号；它们属于预测关联，本身不是因果效应或 alpha 证据。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. SHAP 可使用与表格特征相同的联盟逻辑，将 FinBERT 类别概率分解为 token 级贡献。
# 2. narrowed 与 widened 扰动展示了归因为何需要对抗式检查：局部解释看似合理，附近输入的预测却可能违反直觉。
# 3. 汇总 token 分数会受到抽样文档影响。本构造样本仅演示工作流，不能代表稳定的金融领域词汇。
# 4. 归因只是诊断层。在将文本预测用于策略之前，仍需单独进行数据泄漏检查、代表性验证和经济检验。
#
# 以上示例完成了 **第 12.5 节**中 token 归因部分的拓展。接下来，`11_conformal_gbm` 将为梯度提升模型的预测增加校准不确定性区间。
