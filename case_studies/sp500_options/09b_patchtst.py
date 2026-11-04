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
# <a id="sp-500-options-patchtst"></a>
#
# # 标普 500 期权：PatchTST
#
# 本 notebook 拟合 `09_deep_learning` 创建快照的序列模型总体中已声明的 PatchTST 成员。发布所有 PatchTST 检查点后，它会验证 NLinear、LSTM 和 PatchTST 的完整总体均已存在。
#
# 前置条件：`09_deep_learning` 和 `09a_lstm`。
#
# **为何在一个 notebook 中声明总体、由多个 notebook 填充。** 成员集合应在任何成员拟合前一次性声明，这样在结果可见后就不能再添加或删除模型家族。本 notebook 拟合最后一个已声明成员，然后检查三个成员是否齐全；此时总体才能供下游读取。
#
# <a id="what-this-model-is-and-how-it-differs-from-the-lstm-beside-it"></a>
#
# ## 该模型是什么，以及它与 LSTM 有何不同
#
# PatchTST 将回看窗口切成固定长度的片段，把每个片段嵌入为一个 token，并通过注意力机制对各 token 彼此加权。LSTM 每次读取一个交易时段并向前传递状态；该模型则一次查看整个窗口，并学习关注其中哪些部分。
#
# **这种差异带来的好处。** 循环网络只能将信息逐个传过中间的每个交易时段，才能触及较远的交易时段；注意力可以直接关注它，因此更容易表示依赖窗口中两个相距较远区段的模式。它还可以并行处理整个窗口，而循环网络在结构上必须按顺序处理。
#
# **它的代价，以及为何两者都要运行。** 注意力机制没有内置的时间距离概念，不会天然认为昨天比上个月更近——这种顺序必须从位置嵌入中学习，而非由结构保证——且在相同数据上需要拟合更多参数。让两种模型在相同总体和相同折上运行，才能把“序列模型用于期权数据”从一种主张变成实际比较；其中任一方都可能落败。

# %%
"""拟合已声明的标普 500 期权 PatchTST 请求。"""

import polars as pl

from case_studies.sp500_options.research_workflow import (
    ALL_LABELS,
    declared_dl_device,
    model_request_catalog,
    open_study,
    published_dl_device,
    resolve_model_requests,
    resolved_model_plan,
    run_official_model_subset,
    run_resolved_model_requests,
)

# %% tags=["parameters"]
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
DEVICE: str = ""

POPULATION_NAME: str = ""

# %% [markdown]
# <a id="the-device-the-population-was-fitted-on"></a>
#
# ### 拟合总体时所用的设备
#
# 同一个网络在 GPU 和 CPU 上训练时，求和顺序不同，得到的权重也不同，因此计算设备属于已拟合模型的一部分，应纳入训练身份，而非作为附属信息。总体所用设备在 `modeling.dl.device` 中声明，位于 `config/setup.yaml`；四个深度学习 notebook 都从该处读取，而非各自重复输入。若机器没有 NVIDIA 显卡，运行会在此停止，而不会悄悄改用其他设备训练：设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，即可在该设备上以独立名称拟合同一组请求。

# %%
CANONICAL_POPULATION_NAME = "sp500-options-sequence-validation-v1"

published_device = published_dl_device()
device = declared_dl_device(DEVICE)
population_name = POPULATION_NAME or CANONICAL_POPULATION_NAME
if device != published_device and population_name == CANONICAL_POPULATION_NAME:
    raise ValueError(
        f"this run fits on {device!r}, not the published {published_device!r}, so its "
        f"identities are not the ones {CANONICAL_POPULATION_NAME!r} holds; pass "
        f"POPULATION_NAME to give them a population of their own"
    )
print(f"training device: {device} (declared: {published_device})")

# %% [markdown]
# <a id="declared-request"></a>
#
# ## 已声明的请求
#
# **这些设置决定什么。** `lookback: 60` 和 `patch_size: 16` 共同决定 token 的构成：60 个交易时段的窗口被切成少数几个片段，而非 60 个步骤；这使注意力机制在此可负担，但也限制了分辨率，因为片段内部不再区分各时点。`d_model: 64` 是每个片段嵌入后的宽度，`n_heads: 4` 是并行学习的注意力模式数量，因此模型可以同时关注多种关系，而非将其平均为一种关系。`n_layers: 2` 表示将该结构堆叠两次。`dropout: 0.1` 与 LSTM 使用相同的正则化，且这是有意的：否则比较架构时也会混入正则化差异。
#
# **配置从预设文件读取，而非在此编写**，因此该架构不会与其他章节中相同架构的配置悄悄不同。
#
# **拟合所有标签**，因为下游选择会同时比较不同标签和不同配置；某个标签若没有候选项，就既无法选中，也无法排除。

# %%
study = open_study(execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
requests = model_request_catalog(
    "deep_learning",
    labels=ALL_LABELS,
    config_names=("patchtst",),
)
resolved = resolve_model_requests(
    study,
    requests,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved_model_plan(resolved)

# %% [markdown]
# <a id="execute-and-validate"></a>
#
# ## 执行并验证
#
# 共享序列运行器负责构建不会跨越时间间隙的窗口、按折拟合、重新加载已拟合状态、发布检查点、从中断处重启，以及精确验证合格键。
#
# **检查点属于配置本身，而非拟合过程的细节。** 模型训练 100 个周期，每 5 个周期发布一次，因此这个请求会产生 20 个评分候选项。网络的验证表现不会随训练时间单调变化，其峰值周期属于读者有权看到的拟合属性，而非事后挑选的数值。看到结果后再挑选最佳周期就是选择；这种选择只在下游回测中进行。
#
# **避免时间间隙泄漏，意味着窗口绝不跨越折边界。** 交给模型的序列必须在验证窗口开始前结束，否则其状态会携带正在评分时期的信息。由运行器统一负责构建窗口，正是因为这类规则很容易在不同 notebook 中被略微改写，且差异难以察觉。

# %%
if EXECUTION_TIER == "canonical":
    execution, population = run_official_model_subset(
        study,
        resolved,
        population=population_name,
        require_population_complete=True,
    )
else:
    if not WORKSPACE or not PREVIEW_REDUCTIONS:
        raise ValueError("preview execution requires WORKSPACE and PREVIEW_REDUCTIONS")
    execution = run_resolved_model_requests(study, resolved)
    population = None

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "family",
    "label",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "training_hash",
    "prediction_hash",
).sort("checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("PatchTST execution returned a partial checkpoint")
catalog

# %% [markdown]
# 官方序列总体已完整，可用于模型分析和回测。本 notebook 不比较配置，也不选择检查点。
#
# **此处完整性的含义，以及为何需要检查而非假定它成立。** 三个模型家族的每个请求检查点，都严格在其资格约定声明的行上生成预测，不多不少。若检查点不完整，就会拒绝发布：下游若将一个模型与另一个只在面板部分行上评分的模型比较，就不能算公平比较；而当人们读取结果时，缺失的部分已不可见。
#
# **三个模型家族共享一个资格组，这正是它们可比较的原因。** 所有模型都需要标的先有 60 个交易时段的数据才能评分，因此它们使用相同的行；结果差异来自模型本身。这一点不适用于从标的第一行即开始评分的横截面模型家族；`11_model_analysis` 正是因此按资格分组。
#
# **截至此处已确立和未确立的结论。** 三种架构已在相同的折、窗口和标签上拟合，且每个架构发布的检查点都已登记并完整。此处尚未进行排序。若读者想知道哪种序列模型家族在期权数据上效果更好，相关材料已经齐备；答案来自回测，而非本页的任何内容。
