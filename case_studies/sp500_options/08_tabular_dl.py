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
# <a id="sp-500-options-tabular-deep-learning"></a>
#
# # 标普 500 期权：表格数据深度学习
#
# 十年来，梯度提升一直是表格数据的默认选择，而神经网络在这一领域屡次未能胜过它。TabM 是为缩小这一差距而设计的架构之一，它无需承担集成模型的全部成本就能获得集成的好处。
#
# 所有成员共享一个两层网络，因此特征只转换一次。成员之间的差异在此之后产生：每个成员都有一个向量，其长度与共享层的输出相同，并将该向量逐元素乘到共享层激活值上；每个成员还各自拥有一个最终线性层，将缩放后的激活值映射为预测。向量经过随机初始化并参与训练，因此每个成员都会以不同权重强调同一表示，从而得出不同结果；模型最终预测为这些结果的均值。成员之间的分歧正是集成模型获益的来源；此处每个成员只增加一个向量和一个输出层，无需再增加一整套网络。
#
# 本 notebook 针对卖出跨式组合收益拟合声明的三种 TabM 规模，并为每个配置设置检查点的每个训练周期发布一套预测。训练周期属于模型身份的一部分，正如 [`07_gbm`](07_gbm.ipynb) 中的提升迭代次数一样：第 50 个周期的网络与同一网络第 200 个周期的结果是两个候选项，而非同一候选项被观察两次。
#
# **学习目标**
#
# - 在与线性模型和提升模型 notebook 相同的面板上拟合集成神经网络架构，使比较反映模型家族差异，而非输入差异。
# - 将每个检查点作为独立候选项发布，而非只保留评分最高的训练周期，并说明为何只保留一个会构成选择。
# - 固定总体拟合时使用的计算设备，因为设备参与训练身份的计算。
#
# **书中参考**：第 12 章（用于交易的深度学习）。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，
# [`05_evaluation`](05_evaluation.ipynb) 已确定 walk-forward 折。
#
# **写入内容**：每个配置对应一次训练运行，每个检查点对应一套完整的验证预测；它们归入命名总体，供 [`11_model_analysis`](11_model_analysis.ipynb) 和 [`12_backtest`](12_backtest.ipynb) 按名称解析。模型在 `12_backtest` 中依据验证回测 Sharpe 进行选择。**选择在该处进行，而非此处。**此处显示的信息系数仅用于诊断，不作任何决策。

# %%
"""拟合已声明的标普 500 期权表格深度学习模型总体。"""

import plotly.graph_objects as go
import polars as pl

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    resolved_model_plan,
    run_model_population,
    supersedes_for_run,
)
from case_studies.sp500_options.research_workflow import (
    declared_dl_device,
    published_dl_device,
)
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
DEVICE: str = ""

# %%
study = open_study("sp500_options", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签集合来自研究本身的声明，而非本 notebook 中的常量。`config/setup.yaml` 声明扫描拟合哪些标签，每个标签在 `config/training/{label}.yaml` 中的菜单声明要为其拟合什么；`declared_labels` 是两者的交集。
# 这一区别在本仓库中对本案例研究尤其重要：这里保留了四个固定期限标签的完整训练菜单，`02_labels` 仍会写出这些标签供其他 notebook 读取，但扫描已不再包含它们；这四份菜单中的每一份都声明了相同的三个 TabM 规模。若 notebook 自己保存一份标签列表，在有人修改其中一处之前，两者会保持一致；一旦某处改变，notebook 就会在不作说明的情况下拟合不同的总体。

# %%
labels = tuple(LABELS) or declared_labels(study, "tabular_dl")
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=labels,
    config_names=CONFIG_NAMES or None,
)
# 每行的 `model_class` 都为空：`case_studies/config/tabm/` 下的 TabM 预设在 `params` 中声明架构，不含 `model_class` 键，LightGBM 预设也是如此。显示该列会在表格中给读者呈现一个空字段。
configs.drop("model_class")

# %% [markdown]
# 三个配置只在容量这一个维度上不同，但该维度同时体现在两处：每个隐藏层的宽度，以及共享骨干网络的集成成员数。`tabm_s` 宽度为 64 个单元、含 4 个成员；`tabm_m` 将二者都加倍；`tabm_l` 再将二者加倍。三个配置的 dropout、批次大小、训练长度和检查点间隔均相同，因此差异来自模型的表示能力及其平均的不同视角数量，而非训练时间或训练强度。

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，缩小后的运行声明的成员集合也与标准总体不同。总体一经写入便不可变，因此这类运行必须使用自己的名称发布。这里比较的是 `(label, config_name)` 配对，而非成员数量，因为扫描范围外的四份菜单恰好都声明这三个配置——缩小后的运行可能与标准总体成员数相同，却没有任何共同成员。
#
# 同一单元格也会检查计算设备。网络在 GPU 上训练与在 CPU 上训练时，求和顺序不同，最终权重也会不同，因此设备是已拟合模型身份的一部分，记录在计算身份中，而非作为附属信息。总体所用设备在 `modeling.dl.device` 中声明，位于 `config/setup.yaml`；四个深度学习 notebook 都从该处读取，而非分别重复输入。若机器没有 NVIDIA 显卡，运行会在下一个单元格停止，而不会悄悄改用其他设备训练：将 `DEVICE="cpu"` 并传入 `POPULATION_NAME`，即可在该设备上以独立名称拟合同一网格。

# %%
published_device = published_dl_device()
device = declared_dl_device(DEVICE)
print(f"training device: {device} (declared: {published_device})")

if (
    narrows_declared_catalog(study, "tabular_dl", configs) or device != published_device
) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not the complete declared catalog on {published_device!r}, so it cannot "
        f"publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 解析会读取标签和特征文件、计算折边界、确定每次拟合必须预测的确切行，并固定检查点计划。此时尚未开始拟合，因此可以先查看计划。需要核查四项内容：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致**，这样三个配置规模的度量样本与彼此以及线性模型和提升模型 notebook 所用样本相同。
# - **所有位置的 `folds` 相同**，且等于 `05_evaluation` 确定的 walk-forward 切分数量。
# - **`validation_start` 和 `validation_end` 覆盖开发样本**，且不包含留出期尾部。
# - **`checkpoints` 表示每个配置将发布预测的训练状态数。** 将它乘以行数，即得出本 notebook 即将创建的候选模型数。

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
    "config_name",
    "feature_count",
    "eligible_entities",
    "eligible_rows",
    "folds",
    "validation_start",
    "validation_end",
    "checkpoints",
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 会拟合每个已解析请求。对于一个请求，它会遍历各折；在每折中，仅使用训练行对特征进行填补和标准化，按声明的周期数训练网络，并在每个检查点周期用当时的权重预测该折验证行。各折预测会按检查点拼接成覆盖整个验证期的序列，每个检查点对应一个序列。
#
# **每个检查点都会成为独立登记的预测集。** 只保留信息系数最高的训练周期，相当于根据验证数据作出选择，却将结果报告为训练过程自然产生；这与把超参数搜索中最优者报告为单次实验的错误相同。停止点也是自由参数，因此会纳入比较，并在那里承担相应的选择代价。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续以此名称发布的沿袭；使用修正后的参数重拟合时必须这样声明，因为该值参与总体哈希计算，注册表会拒绝未指定前代、却改变成员列表的情况。`SUPERSEDES_LIVE` 无需引用哈希即可声明这一点；若写出哈希，就必须与注册表每次发布都会更新的值相同。`supersedes_for_run` 会在读者的干净克隆和预览运行中将其留空，因为这两种情况下都没有可延续的沿袭。

# %%
population_name = POPULATION_NAME or "sp500-options-tabular-dl-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION or None,
        execution_tier=EXECUTION_TIER,
    ),
)

print(f"{len(execution.runs)} configurations fitted")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置和检查点一行。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对头寸排序，再按其后来取得的收益排序，计算两个排序的相关性，并对验证期内的逐日相关性取平均。它描述预测表现；无论此处还是下游，都不据此进行选择。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort("config_name", "checkpoint_value")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("tabular execution returned a partial checkpoint")
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
if catalog.get_column("label").n_unique() > 1:
    raise NotImplementedError(
        "this notebook charts one label; facet the figure before adding a sweep variant"
    )
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each")
catalog.select("config_name", "checkpoint_value", "ic_mean", "ic_std", "ic_n_days", "full_coverage")

# %% [markdown]
# <a id="what-more-training-does"></a>
#
# ### 增加训练量会带来什么变化
#
# 每条线追踪一个配置随着训练推进而变化的样本外信息系数。检查点维度正是为了生成这张图；它能区分仅凭训练结束时的单个数值无法辨别的两种情况。
#
# 曲线先升后降，说明存在内部最优点：网络起初仍在学习，随后开始拟合训练窗口，代价是验证折上的表现下降。曲线若在零附近无趋势地游移，则说明模型没有可学的内容，而最高点只是噪声碰巧达到峰值的位置。两种情况都会产生看似不错的最大值，因此最大值不会被直接带入后续流程。

# %%
curves = catalog.filter("full_coverage").sort("config_name", "checkpoint_value")
sizes = {"tabm_s": COLORS["blue"], "tabm_m": COLORS["amber"], "tabm_l": COLORS["copper"]}
fig_curves = go.Figure()
for config_name in curves.get_column("config_name").unique(maintain_order=True):
    series = curves.filter(pl.col("config_name") == config_name)
    fig_curves.add_trace(
        go.Scatter(
            x=series.get_column("checkpoint_value").to_list(),
            y=series.get_column("ic_mean").to_list(),
            mode="lines+markers",
            name=config_name,
            line=dict(color=sizes.get(config_name, COLORS["neutral"]), width=1.8),
        )
    )
fig_curves.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
fig_curves.update_layout(
    title="Validation information coefficient against training epoch, by ensemble size",
    height=520,
    width=1000,
    margin=dict(t=70),
    legend=dict(font=dict(size=10)),
)
fig_curves.update_xaxes(title_text="Training epochs completed")
fig_curves.update_yaxes(title_text="Mean cross-sectional IC (validation)")
show_plotly_with_alt(
    fig_curves,
    "Line chart of mean cross-sectional validation information coefficient against training "
    "epoch, one line per declared TabM ensemble size.",
)

# %% [markdown]
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要增加运行，请在 workspace 中打开此研究；workspace 使用自己的注册表和制品，但读取相同的标签和特征：
#
# ```python
# study = open_study("sp500_options", workspace="~/ml4t-experiments")
# configs = load_model_configs(study, "tabular_dl", config_names=["tabm_s"])
# requests = model_requests(study, configs, overrides={"device": "cuda"})
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-tabm-v1")
# ```
#
# 若要拟合新配置，请在 `case_studies/config/tabm/tabm_xl.yaml` 添加预设，并将 `tabm_xl` 列入该标签菜单的 `tabular_dl:` 下。编辑现有预设会改变该配置的身份，因此结果会作为新行与旧行并列登记，而不会替换旧结果。
#
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 检查点属于模型身份的一部分。发布每个检查点，并由下游回测进行选择，可以将这项选择的代价纳入比较并加以核算，而不是将其隐藏在被报告为单次实验的数值中。
# - 所有进入身份标识的内容都必须固定，而非临时发现。此处的例子是计算设备：若根据当前硬件自动确定设备，同一本 notebook 在不同机器上就会具有不同身份。
# - 标签集合只有一个权威来源。notebook 若自行复述标签列表，在声明改变前两者会一致；声明改变后，它就会悄悄拟合不同的总体。
#
# **已知限制**：在一个维度上比较三个规模，只是展示如何调整容量，并非搜索 TabM 的超参数；dropout、学习率和网络深度始终保持预设值。此处展示的信息系数是跨折合并的结果，没有附带区间；预测结果及其不确定性会在 `11_model_analysis` 中比较。
