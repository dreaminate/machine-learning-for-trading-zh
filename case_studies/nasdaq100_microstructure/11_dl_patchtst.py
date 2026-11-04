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
# <a id="patchtst---nasdaq-100-microstructure"></a>
#
# # PatchTST - NASDAQ-100 微观结构
#
# PatchTST 将窗口切成连续的短片段（patch），并把每个片段作为序列中的一个元素。随后，注意力机制让每个 patch 都能直接对其他所有 patch 赋权，
# 因此模型可以关联窗口中的两段数据，而不必让信息经过它们之间的所有片段。
#
# 分块使这种计算变得可行。注意力的计算成本随所比较项目数量的平方增长，因此，对 60 个独立观测值做注意力计算，远比对覆盖同一窗口的少数 patch 做计算昂贵。
# 此外，每个 patch 所含的信息也多于单个观测；当任意一分钟的数据大多是噪声时，这一点很重要。
#
# 标签在一分钟网格上向前看 15 分钟，因此相邻窗口高度重叠，相邻行也远非相互独立。这决定了下文的各项设置：如何构造窗口、在哪里切分验证折，以及抽取多少训练数据。
#
# **学习目标**：
# - 通过声明一个请求，在面板数据上拟合基于注意力机制的序列模型，而不是在笔记本中手动组装验证折和窗口
# - 阅读跨训练轮次的学习曲线，并说明它揭示了模型容量与噪声的什么信息
# - 在使用任何预测之前，检查拟合后的模型是否为要求的每个验证折都生成了预测
#
# **书籍对应内容**：第 13 章
#
# **前置要求**：[`05_evaluation`](05_evaluation.ipynb)
#
# **写入内容**：每个标签对应一次训练运行，并为每个标签和检查点生成一套完整的验证预测，写入 `run_log/registry.db` 以及 `run_log/training/` 和
# `run_log/predictions/`，并归入本笔记本单独发布的模型总体。
# [`13_model_analysis`](13_model_analysis.ipynb) 会将该总体与其他模型族并列比较。**本笔记本不进行模型选择**：选择依据是验证集回测 Sharpe，
# 并在 [`14_backtest`](14_backtest.ipynb) 中完成。

# %%
"""在逐步向前验证折上拟合已声明的 NASDAQ-100 微观结构 PatchTST 模型总体。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    open_study,
    resolved_model_plan,
    run_model_population,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = ""
DEVICE: str = ""

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="11_dl_patchtst",
)

# %% [markdown]
# <a id="1-which-labels-and-which-model"></a>
#
# ## 1. 标签与模型
#
# 这些标签是在训练菜单中声明了 `deep_learning` 的标签。一次运行拟合所有标签，才能让该模型总体与线性和梯度提升模型总体进行比较：模型族不同，预测目标相同。
# `fwd_ret_15m` 是决策分钟之后十五分钟的收益，也是策略章节交易的期限；`fwd_ret_5m` 和 `fwd_ret_60m` 使用相同构造，期限更短或更长。
#
# 分类标签 `fwd_dir_15m` 没有包含在内，这并非疏漏。序列运行器会直接拒绝非回归标签——`case_studies/utils/deep_learning.py` 中的错误信息是
# "sequence runner currently supports regression labels only"——因此该标签只声明了 `linear` 和 `gbm`，不用于其他模型族。

# %%
declared_labels(study, "deep_learning")

# %% [markdown]
# `patchtst` 是本笔记本从已声明模型族中选取的部分。菜单声明了四种架构，每种都有自己的笔记本，因为它们分别提出了窗口中何种结构重要这一不同判断。
# 四种架构都对应同一菜单、同一组验证折和同一组窗口，因此结果差异反映的是架构差异。
#
# `lookback` 表示窗口包含多少个此前的一分钟观测值——60 表示模型能看到此前一小时的数据——四种架构的设置相同，因此它们使用相同样本进行测量。
# `n_epochs` 和 `checkpoint_interval` 与架构一同声明，而不是在此处传入，因为二者共同决定每个配置应生成多少个预测集：
# 训练 100 轮、每隔 5 轮保存一次权重，会生成 20 个预测集；若训练轮数少于声明值却未说明，就会以同一名称发布不同的模型总体。

# %%
SEQUENCE_CONFIG = "patchtst"
declared = load_model_configs(study, "deep_learning", config_names=[SEQUENCE_CONFIG])
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or [SEQUENCE_CONFIG],
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 会进一步缩小本笔记本选定范围内的运行内容；缩小后的运行声明的成员集合与已发布总体不同。模型总体写入后不可变，因此这类运行必须使用自己的名称发布。
#
# 设备也在同一单元中检查，因为它属于训练身份的一部分：同一网络在 GPU 和 CPU 上训练时，累加顺序不同，得到的权重也不同。
# 运行器不会用 CPU 替代所请求的 GPU，以免将不同模型发布在已发布的名称下。因此，在没有 NVIDIA 显卡的机器上，本笔记本会在下一个单元停止；
# 设置 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，即可在该设备上拟合相同网格。

# %%
PUBLISHED_DEVICE = "gpu"
device = DEVICE or PUBLISHED_DEVICE
print(f"training device: {device}")

narrows = set(zip(configs["label"], configs["config_name"], strict=True)) != set(
    zip(declared["label"], declared["config_name"], strict=True)
)
if (narrows or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not this notebook's declared slice on {PUBLISHED_DEVICE!r}, so it cannot "
        f"publish the {SEQUENCE_CONFIG} population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单条目说明要拟合哪种网络，但不说明当前有哪些特征列、逐步向前验证折位于何处，也不说明哪些（标的、分钟）组合同时具有特征行和标签；
# 对序列模型而言，还需知道其中哪些组合之前有六十个观测值。**解析**请求会查出这些信息，但不会开始拟合，因此训练开始前可以先查看计划。
#
# 计划中有三项需要检查。
#
# - **`eligible_rows` 少于线性和梯度提升模型族在相同标签上的数量。** 生成预测需要此前有完整、无间断的窗口，因此被排除的是尚未积累足够历史数据的标的，
#   或交易时段边界落在窗口内部的区间。因此，将序列模型与表格模型比较，实际上是在不同样本上比较；[`13_model_analysis`](13_model_analysis.ipynb) 需要对此作出处理。
# - **所有位置的 `folds` 都相同**，并等于 `05_evaluation` 确定的逐步向前验证切分数。
# - **`validation_start` 和 `validation_end` 覆盖开发样本。** 不应包含留出期尾部；该尾部只在案例研究结束时评分一次。
#
# **训练窗口之间的间隔是声明的，不由执行层级决定。** 这个分钟面板的每一行都可以作为窗口起点，因此若每折中的训练窗口不做间隔抽取，会生成约四百万个近乎相同的重叠序列——
# 相邻窗口会共享 60 个观测值中的 59 个。`modeling.dl.train_sequence_stride_horizons` 在 `config/setup.yaml` 中声明间隔：步长等于各标签的预测期限，
# 因此同一标的的连续窗口所对应的标签区间不会重叠。[`02_labels`](02_labels.ipynb) 在收盘于 t 的 bar 上作出决策，在下一根 bar 的 VWAP 入场，并从该成交时点起持有一个预测期限；
# 因此，相隔 H 个观测值的两次决策，其收益区间首尾相接而不共享 bar——前一笔的退出时点就是后一笔的入场时点。
# 声明的是期限步长，而不是窗口数，因为各标签期限不同：`fwd_ret_5m` 的步长为 5 个观测值，`fwd_ret_15m` 为 15，`fwd_ret_60m` 为 60；
# 这样每个标签都能恰好按自身期限设置间隔，而单一窗口数只能适用于其中一个标签。间隔会纳入训练身份；**窗口数量则不预先声明，而是在运行时根据每个验证折的合格行数推导**，并在下方打印。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "label",
    "config_name",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型总体
#
# `run_model_population` 会拟合每个已解析的请求。对于一个请求，它逐折执行以下步骤：
#
# 1. 取出该折训练窗口内的行，并将其切分为重叠的窗口；每个窗口包含 60 个一分钟观测值，属于同一只股票，且在其预测分钟之前结束，最多取到声明的上限；
# 2. 使用训练行对每列进行标准化，并将相同尺度原样应用于验证行，确保拟合过程不会接触验证窗口中的测量值；
# 3. 按声明的轮数训练，并在每个检查点将权重写入磁盘；
# 4. 使用每组已保存的权重预测该折的验证行。
#
# **窗口不会跨越不同股票，并且只读取预测分钟时已经可观测到的数据。** 股票之间以及验证折之间都会重置隐藏状态。
# 窗口只包含该分钟已经可用的特征值，不会包含预测区间内的标签，因此不会跨越验证折设置的 purge 隔离区。
#
# 第 4 步使一次训练运行产生二十项结果。每个检查点的各折预测会拼接成覆盖整个验证期的一条序列，并分别注册为具有独立身份的预测集。
#
# **调用发布的是一个模型总体**：在首次拟合前写定的、具有名称且不可变的预测集清单。之后每个成员都必须存在且完整，
# 因此只要有一个配置报错，整个调用就会失败，而不会发布缺少成员的总体。已经完成的结果会保留在注册表中；再次运行时只训练缺失的部分。
#
# `SUPERSEDES_POPULATION` 指明本次运行要替代的模型总体哈希。任何会改变训练身份的因素——例如训练轮次安排、回看窗口长度、序列上限或设备变化，以及菜单变化——
# 都会在同一名称下产生不同的模型总体。若未告知它要替代哪个快照，注册表就会拒绝写入。拒绝发生在首次拟合之前，因此忘记填写这一参数只会损失几秒，而不会白跑一轮训练。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-patchtst-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时 `reused` 不会为零。每个身份都会从输入重新推导，注册表中已有匹配的行和已保存权重，运行器会返回已存储的结果，而不会重新训练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 学习曲线表示每个检查点在验证行上的信息系数，即预测值与实现收益之间的秩相关。它比较同一次拟合的不同检查点，而非不同配置，
# 因此揭示的是增加训练对这个模型的影响，而不是换用另一种模型会怎样。
#
# 图中展示的是信息系数如何随检查点变化，而非它达到的水平；[`13_model_analysis`](13_model_analysis.ipynb) 会在相同样本行上比较四种架构。

# %% tags=["results"]
# 仅检查该模型总体自身的成员。`catalog_rows` 是整个研究的预测表；若不先筛选，行数检查就会把本次运行与注册表中所有序列预测行比较，
# 进而因与本次运行无关的原因通过或失败。
catalog = execution.catalog_rows.filter(
    pl.col("prediction_hash").is_in(list(population.members))
).sort("label", "checkpoint_value")
if catalog.height != len(population.members) or catalog.filter(~pl.col("complete")).height:
    raise RuntimeError(
        f"the {SEQUENCE_CONFIG} population declares {len(population.members)} members and the "
        f"registry holds {catalog.height} complete ones"
    )
catalog.select("label", "config_name", "checkpoint_value", "ic_mean", "complete")

# %%
fig = go.Figure()
for _label in catalog["label"].unique().sort().to_list():
    _rows = catalog.filter(pl.col("label") == _label).sort("checkpoint_value")
    fig.add_scatter(
        x=_rows["checkpoint_value"].to_list(),
        y=_rows["ic_mean"].to_list(),
        mode="lines+markers",
        name=_label,
    )
fig.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["recede"])
fig.update_layout(
    title=f"Validation IC by checkpoint - {SEQUENCE_CONFIG}",
    xaxis_title="training epoch",
    yaxis_title="information coefficient",
)
show_plotly_with_alt(
    fig,
    "Validation information coefficient against training epoch, one line per label, with a "
    "dashed line at zero.",
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **检查点属于配置本身，而不是拟合过程的细节。** 一次拟合在二十个检查点上评分会产生二十个候选项；保留本页得分最高的检查点，就是依据错误的统计量进行选择：
#    下方曲线展示的是信息系数，而模型选择依据是已发布总体在验证集上的回测 Sharpe，具体见 [`14_backtest`](14_backtest.ipynb)。
#
# 2. **训练窗口之间的间隔属于模型定义的一部分。** 在分钟面板上，间隔决定实际拟合了哪些数据，因此它在 `config/setup.yaml` 中按每个标签的预测期限声明，
#    并纳入训练身份，而不是由调用参数临时传入。
#
# 3. **序列模型族使用的样本行数少于表格模型。** 生成预测需要完整的历史窗口，因此两者样本不同，比较时必须说明这一点。
#
# **已知局限。** 窗口固定为六十个观测值，因此模型只能看到截至预测时点往回的一小时；无论架构能表示什么，窗口之外更早的数据都不会进入模型。
# 窗口间隔是建模选择，而非计算预算——每个标签期限取一个窗口作为步长，才能避免两个训练样本携带相同收益——
# 因此每个验证折产生的窗口数取决于其中的合格行数；面板规模变化会改变窗口数，但不会改变声明。
