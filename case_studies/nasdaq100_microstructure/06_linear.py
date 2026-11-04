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
# <a id="nasdaq-100-microstructure-what-a-linear-map-of-order-flow-is-worth"></a>
#
# # NASDAQ-100 微观结构：订单流线性映射的价值
#
# 这是本案例研究中第一个拟合的模型，也是能使用完整特征集的最简单模型：将某一分钟观测到的微观结构特征线性映射到之后十五分钟的收益。
#
# 首先拟合它并非形式步骤。线性模型无法表示两个特征之间的交互，因此它的效果体现的是特征自身能提供什么。后续模型表达能力更强、成本更高；
# 每个模型带来的增量只有与此处结果对照才能看清。
#
# 特征以相互重叠的方式描述同一订单流——多个价差指标、多个失衡指标，以及这些指标在多个回看窗口下的版本——因此许多列携带的信息几乎相同。
# 这样的设计矩阵存在**共线性**，许多不同系数向量在训练窗口上的拟合效果几乎一样。普通最小二乘没有依据从中作出选择，可能为一个特征赋予很大的正系数，
# 同时为其近似副本赋予很大的负系数。**正则化**通过惩罚系数大小来解决这个问题，使得在相关特征间分散权重的解优于让它们相互抵消的解。
# 惩罚强度需要从数据中判断；下方网格就是用来回答这一问题的实验。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 查看本案例研究为标签声明的模型集合，并说明每个声明名称对应哪个估计器和哪些超参数
# - 将这些声明绑定到磁盘上的数据，并在拟合之前检查每个配置是否都在相同标的、相同时间戳和相同折上评估
# - 在逐步向前验证折上拟合一个模型总体，并为每个配置发布一套完整的验证预测
# - 区分惩罚对共线特征集的两种作用——收缩相关特征的系数使其彼此接近，或选择少数特征并将其余系数置零——并从结果中判断订单流数据更适合哪一种
# - 识别信息系数是否只是某模型比其他模型评分决策时点更少造成的假象，并通过覆盖率将其排除
# - 将自定义配置写入运行日志的私有副本，并与此处发布的配置按同一标准比较
#
# **Docker 镜像**：`ml4t`
#
# **书籍对应内容**：第 11 章第 11.2 节（正则化线性模型）。第 6 章第 6.7 节（搜索统计与运行日志）介绍了本笔记本写入的运行日志。
#
# **前置要求**：[`03_financial_features`](03_financial_features.ipynb) 和
# [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，且 [`05_evaluation`](05_evaluation.ipynb) 已确定逐步向前验证折。
#
# **写入内容**：每个配置对应一条训练运行和一套完整的验证预测，按命名的模型总体归组，存入 `run_log/registry.db` 以及
# `run_log/training/` 和 `run_log/predictions/` 下。[`14_backtest`](14_backtest.ipynb) 会读取该总体，将每个成员与等权基准比较，并根据验证回测 Sharpe 进行选择。
# **选择在彼处进行，而非此处。** 本笔记本依据 IC 为配置排序，用于展示正则化对共线特征集的作用；该排序不作任何选择。

# %%
"""在验证折上拟合已声明的 NASDAQ-100 微观结构线性模型总体。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    primary_label,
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

# %%
study = open_study(
    "nasdaq100_microstructure",
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="06_linear",
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 标签与模型
#
# 标签就是模型要预测的目标。本案例研究在 `config/setup.yaml` 中定义了四个标签。`fwd_ret_15m` 是决策分钟之后十五分钟的收益，
# 也是策略章节交易的主期限。`fwd_ret_5m` 和 `fwd_ret_60m` 使用相同构造但期限更短或更长，便于单独考察预测期限的影响；
# `fwd_dir_15m` 则是主标签的分类形式。
#
# **`LABELS = []` 表示在一次运行中拟合所有这些标签**：空列表的含义不是“没有标签”，而是“拟合训练菜单中声明了此特征族的每个标签”。
# 每个标签在 `config/training/{label}.yaml` 中有自己的菜单，按模型族列出该标签要拟合的命名配置，因此不同标签的网格未必相同——分类标签声明的估计器少于回归标签。

# %%
declared_labels(study, "linear")

# %% [markdown]
# 菜单中的每个名称都对应共享目录 `case_studies/config/{model_type}/` 中的预设文件，其中保存该配置的超参数。
# 下方表格列出每个已声明标签的菜单，并将名称解析为对应估计器类及其构造参数。若要更改运行内容，应修改菜单或预设，而非本笔记本。
#
# 网格覆盖惩罚的两种形式：
#
# - **Ridge** 惩罚系数平方和。它会收缩相关特征对应的系数使其彼此接近，并按 `alpha` 指定的强度保留所有特征。
#   网格将 `alpha` 按十的幂跨越十一个数量级，因为有效取值取决于设计矩阵的尺度和共线性，而这两者都无法预先得知。
# - **Lasso** 惩罚系数绝对值之和，使其中一些系数精确变为零：它会选择特征，而不是仅收缩它们。**ElasticNet** 将这两种惩罚结合起来。
#
# Lasso 和 ElasticNet 在此使用 `alpha_frac` 参数，而不是直接指定惩罚值。每个折都有一个阈值惩罚 $\alpha_{\max}$——使所有系数归零的最小惩罚值——
# 并由该折自身的数据计算。`alpha_frac` 表示施加该阈值的比例，因此同一个声明的 `alpha_frac` 在每个折中含义相同，而固定原始惩罚值在不同折中则含义不同。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行声明的成员集合与规范模型总体不同。总体一经写入便不可变，因此这类运行必须用自己的名称发布；
# 此处的防护会立即捕获任一参数的变化，而不会等到之后某个单元再以哈希差异报错。
#
# 比较单位是 `(label, config_name)` 对，而不是行数，因为行数相同并不代表成员相同。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared configurations, so it cannot publish "
        "the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单条目说明要拟合哪个估计器，但不说明当前有哪些特征列、逐步向前验证折位于何处，也不说明哪些（标的、时间戳）组合同时具有特征行和标签。
# **解析请求**会查明所有这些信息：读取标签和特征文件，根据 `config/setup.yaml` 中的逐步向前验证参数计算折边界，确定每次拟合预期预测的精确行集，
# 并将任何依赖数据的超参数转换为实际使用值——例如 Lasso 使用每个折自己的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# **规划**会推导上述信息，但不持有数据。`plan_models` 根据声明和占位折计算每项训练及预测身份，因此在第一次拟合前就能预估整组配置的执行开销；
# 规划完成后，内存中只保留计划。在此处逐个解析每项请求会付出高昂代价：解析后的请求会携带准备好的折数据；本案例研究使用分钟面板，
# 因此每个配置的一个解析请求都会让同一标准化设计矩阵在内存中重复 16 份。执行时则折在外层、配置在内层循环，因此无论声明了多少配置，内存中一次只保留一组折数据。
#
# 计划就是模型总体，在拟合任何内容前写定。需要检查两点：
#
# - **每个配置、每个检查点一行**，与上方目录一致。若某行缺失，相应配置就不会被拟合；若运行最终产生的成员集合与此处声明不同，就应失败，
#   而不能静默发布碰巧产生的结果。
# - **配置不同之处的 `training_hash` 必须不同，配置相同之处则重复。** 解析后对应同一计算的两个配置会共享一个身份并只拟合一次；不同计算的身份不能冲突。
#
# `training_hash` 是该计算的身份，由所有可能改变结果的内容推导而来。[`RUN_LOG.md`](../RUN_LOG.md#identity) 说明身份包含什么，以及身份会带来什么约束。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_linear",
)
plan = plan_models(study, requests=requests)

pl.DataFrame(
    {
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合模型总体
#
# `run_model_population` 会拟合每个已解析请求。对一个请求，它逐折执行以下步骤：
#
# 1. 取出该折训练窗口中的行；
# 2. 用训练窗口中该列的中位数填补缺失特征值，再将各列标准化为均值 0、方差 1。填补和标准化参数都只在训练行上拟合，再应用于验证行，
#    因此验证窗口数据不会进入拟合过程；
# 3. 使用该折解析出的参数拟合估计器；
# 4. 预测该折的验证行。
#
# 各折预测会拼接成一条覆盖完整验证期的序列，这就是逐步向前验证预测集：每个时间戳的预测只来自见过其之前数据的模型。
# 随后，运行会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，以及由预测计算的指标。
# 这些内容按配置逐个写入，而非等到最后一次性写入，因此若运行中断，只会影响正在处理的配置。
#
# 所有拟合线性模型的案例研究都调用同一个运行器，因此结果可以相互比较。不同于梯度提升或神经网络，线性模型没有值得评分的中间状态：
# 每个配置只拟合一次，也只有一个检查点，因此没有学习曲线可画。
#
# **调用发布的是一个模型总体**：一个命名且不可变的预测集清单。清单在第一次拟合前根据解析后的规格计算并写定，之后每个成员都必须存在且完整。
# 这样下游比较才有明确对象——`14_backtest` 回测的是该模型总体，而非注册表中碰巧存在的预测——因此若某个配置报错，整个调用会失败，而不会发布少一个成员的总体。
# 已完成的内容仍保留在注册表中，重跑时只拟合缺失部分。

# %%
population_name = POPULATION_NAME or "nasdaq100_microstructure-linear-validation-v1"
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=SUPERSEDES_POPULATION or None
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时 `reused` 不会为零。每个身份都会从输入重新推导，注册表中已有相匹配的记录，运行器会返回已存储结果而不再拟合——因此不变地重跑本笔记本，成本仅为读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要增加运行，请在工作区中打开该研究；工作区有自己的注册表和产物，但读取相同的标签与特征：
#
# ```python
# study = open_study("nasdaq100_microstructure", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_15m"], config_names=["ols", "ridge_a1.0", "ridge_a10.0"]
# )
# requests = model_requests(study, configs)
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 会从菜单已声明的配置中选择子集；若菜单未声明某名称，就会报错，而不会静默地少拟合几个模型。
# 若要新增配置，在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加预设，并将 `ridge_a3.0` 加入标签菜单的 `linear:` 项下。
# 编辑已有预设会改变该配置的身份，因此结果会在旧记录旁注册为新行，而不会替换旧记录。
#
# 为运行指定独立的 `population_name`：名称永久对应一组成员，若将同一名称用于另一组成员则会报错。
# 所有下游阶段都读取注册表而非笔记本，因此这样生成的预测会与本项目发布的预测一样参与选择和回测。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余事项，包括如何先在缩减候选范围上演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果
#
# 每个配置一行，从注册表中读取。`ic_mean` 是**信息系数**：在每个决策时点按模型预测对成分股排序，再按它们随后十五分钟的收益排序，
# 计算两种排序的相关性，并在验证期内取平均。它衡量模型能否正确排列标的；零表示没有关系。
# 日内数值小于本书其他部分的日线期限 IC：十五分钟收益大多是噪声，因此在这一期限上，几千分之一的稳定秩相关已是实际效应。
#
# **此处的 `ic_n_days` 不统计天数。** 该列名来自日线案例研究：其中每个决策日期对应一个横截面。本案例研究每十五分钟作出一次决策，
# 因此存储的计数是*决策时点*数量——验证期内有数万个，而非数百个。它仍可用于比较配置，因为每个配置都按相同方式计数；但不要将它解读为交易日数。
#
# 计数的用途如下：若模型系数只剩一两个特征，在某些时间戳上，它会对所有成分股预测近乎相同的值；常数与任何变量都没有秩相关，因此这些时间戳不贡献 IC。
# 此时，该配置的 `ic_mean` 会在比其他配置更少的决策时点上取平均，样本由其预测恰好未退化的时点决定；与其他配置比较就变成比较不同样本。
# `full_coverage` 标记在所有时点上都有测量值的配置。横截面本身也必须足够宽才能排序：至少五个成分股同时具有有限预测值和有限已实现收益时，该时间戳才计分。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "task",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    # 按两个键关联：三个收益期限声明了相同的十六个配置名称；若只按名称关联，就会把每个标签的估计器关联到所有标签的行上，使数据帧行数变为三倍。
    .join(
        configs.select("label", "config_name", "model_class", "params"),
        on=["label", "config_name"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

# 按标签分别计算，而非跨标签：五分钟和六十分钟期限的决策时点数量不同，因此使用一个全局最大值会将日历较短标签的所有配置标为覆盖不全，
# 并从所有按覆盖情况筛选的图表中删除。
catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
for row in (
    catalog.group_by("label")
    .agg(full_times=pl.col("ic_n_days").max())
    .sort("label")
    .iter_rows(named=True)
):
    print(f"{row['label']}: full coverage is {row['full_times']:,} scored decision times")

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
print(f"{catalog.height} candidate models across {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "model_class",
    "params",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
)

# %% [markdown]
# <a id="what-the-grid-does-on-each-label"></a>
#
# ### 网格在各标签上的表现
#
# 下表之所以能够比较，是因为所有声明的标签都在一次运行中完成了拟合。各标签使用相同特征和折；三个收益期限共用十六个配置的菜单，
# 因此这三行之间唯一变化的是模型需要向前预测多远。`fwd_dir_15m` 单独声明了十三个分类器，因为 Ridge 回归无法处理二元结果；
# 应将该行与它离散化而来的收益标签 `fwd_ret_15m` 对照，而非把它视为同一组参数扫描中的第四个成员。`configurations` 列用于区分配置。
#
# 每行都定义了 `ic_mean`，因此四种标签可以放在同一坐标轴上：对分类器而言，它计算预测概率与已实现收益的相关性，与使用预测收益时相同。
# 将 `n_positive` 与 `configurations` 对照阅读：若整个配置网格都位于零的一侧，说明期限本身有影响；若网格跨过零，则说明配置间的差异大于该期限下特征带来的作用。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.len(),
        scored_times=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        n_positive=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚参数网格如何排序
#
# 每个标签一个面板，共用同一纵轴尺度，以便比较不同期限，而不是将每个面板单独缩放至填满。图中只绘制在各自标签的所有可评分决策时点上都完成测量的配置；
# 覆盖不全的配置列在上表中，`full_coverage` 为 false。这里将它们排除，因为它们的 IC 是在另一组时间戳上求得的平均值。
#
# 所有面板中的配置顺序一致，按主标签上的排名排列；若某个面板没有按顺序下降，就说明该期限对配置网格给出了不同排序。


# %%
full = catalog.filter("full_coverage")
config_order = (
    full.filter(pl.col("label") == panel_labels[0])
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于共享不同列之间的坐标轴；只有一列时它不起作用，各面板会分别缩放以填满自身。
# 让每一行都与第一行共享坐标轴，才能使不同期限使用同一纵轴尺度，这正是将它们堆叠排列的目的。
fig_ic = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = full.filter(pl.col("label") == label)
    # 分类标签声明了自己的配置；保留这些配置，并将其追加到共享配置顺序之后，而不是从图中删除。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    best = panel.get_column("ic_mean").max()
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"] if value == best else COLORS["blue"]
                for value in panel.get_column("ic_mean")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_ic.update_yaxes(matches="y", row=row, col=1)
fig_ic.update_xaxes(
    title_text=f"Configuration, ordered by rank on {panel_labels[0]}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_ic.update_layout(
    title="Which side of zero the grid sits on depends on the horizon, not the penalty",
    height=280 * len(panel_labels),
    width=1100,
    margin=dict(t=90),
)
# 哪些标签越过零线是由数据帧决定的，因此 alt text 会读取实际结果，而不预先断言。
# 过去关于“最佳配置”的句子只适用于本笔记本拟合单个标签的情况，不适用于现在一次拟合的配置集合。
side_text = "; ".join(
    f"{row['label']} has {row['n_positive']} of {row['configurations']} above zero"
    for row in by_label.sort("label").iter_rows(named=True)
)
show_plotly_with_alt(
    fig_ic,
    "Bar charts of mean validation information coefficient for every full-coverage linear "
    "configuration, one panel per declared label on one shared vertical scale, each panel's "
    "highest bar in amber and the rest in dark navy, with a dashed zero line across each. The "
    "bars are held in the primary label's ranking order in every panel, so a panel that does not "
    f"descend is a horizon that orders the grid differently. Counted from the frame: {side_text}.",
)

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩的作用
#
# 条形图混合了三种估计器。只沿 Ridge 惩罚强度追踪 IC，就能单独观察收缩的作用，同时固定估计器、特征和折，仅改变 `alpha`。
# alpha 从每个配置声明的参数中读取，而不是从配置名称中解析，因此曲线展示的是实际拟合值。每个标签绘制一条线，因为要考察的是惩罚在不同期限下的作用是否相同。

# %%
ridge = (
    catalog.filter(pl.col("model_class") == "Ridge")
    .with_columns(
        alpha=pl.col("params").str.extract(r"alpha=([0-9.eE+-]+)").cast(pl.Float64),
    )
    .drop_nulls("alpha")
    .sort("label", "alpha")
)
if ridge.height:
    # 每个标签使用一种颜色，且不使用琥珀色：峰值标记是琥珀色，若线条也使用该色，就会与标记重叠。
    # 循环使用较短调色板会让两个标签使用同一种颜色，并在图例中出现两个相同色块，因此这里会直接报错。
    line_colors = [
        COLORS["blue"],
        COLORS["copper"],
        COLORS["positive"],
        COLORS["negative"],
        COLORS["slate"],
        COLORS["recede"],
    ]
    if len(panel_labels) > len(line_colors):
        raise ValueError(
            f"{len(panel_labels)} labels declared but only {len(line_colors)} distinct line "
            "colours; add colours rather than letting two labels share one"
        )
    fig_alpha = go.Figure()
    peaks: list[str] = []
    for index, label in enumerate(panel_labels):
        series = ridge.filter(pl.col("label") == label)
        if not series.height:
            continue
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        values = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(values))
        color = line_colors[index]
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=values,
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[values[peak]],
                mode="markers",
                marker=dict(size=13, color=COLORS["amber"], symbol="circle-open", line_width=3),
                showlegend=False,
            )
        )
        peaks.append(f"{label} peaks at 1e{int(round(log_alpha[peak]))}")
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over eleven orders of magnitude",
        height=520,
        width=950,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label over eleven orders of magnitude, each line's "
        "highest point ringed in amber, against a dashed zero line, and no two lines sharing a "
        f"colour. Read off the frame: {'; '.join(peaks)}.",
    )
else:
    print(
        "No declared label carries a Ridge configuration, so there is no penalty sweep to "
        "trace. Which estimators this section can show is decided by the per-label menus at "
        "config/training/{label}.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 需要关注什么
#
# **Ridge 曲线的转折位置能反映设计矩阵的共线性强弱。** 惩罚太弱、尚未发挥作用时，曲线保持平坦；收缩开始将近似重复的订单流特征压到共同方向上时，曲线升高；
# 惩罚强到连信号也一并削弱时，曲线则会下降。峰值相对于未正则化 OLS 的提升，代表多重共线性原本掩盖的信号。
# 若特征集接近正交，同一曲线会几乎平坦；在自己的数据上耗费资源扫描网格前，值得先作此比较。
#
# **同一组特征、三个期限，适用的惩罚强度不一定相同。** 下方扫描图的 alt text 会读出每条曲线的峰值。三个期限使用相同的设计矩阵——相同订单流特征、相同折、
# 相同的十六个配置——因此峰值移动说明该期限下有多少共线结构值得保留，而非该期限使用了不同特征集。只拟合一个标签，并将其最优 alpha 报作整个案例研究的结果，会掩盖这一点。
#
# **结合覆盖率列阅读排序，否则会被误导。** 最激进的 L1 设置可能得到较高的原始 IC，却无法与其他配置比较：在若干折中，它们会将除少数特征外的系数都压为零，
# 并在这些时间戳上对所有标的给出近乎相同的预测，因此不产生相关性。若不看 `ic_n_days`，表格似乎表明强特征选择胜出；结合该列看，同一张表则显示这些配置在部分样本上失效。
# 一般而言，若模型自行选择了用于计算某指标的样本集合，那么在该集合上求得的指标就不再是公平的比较指标。
#
# **此处各期限的绝对 IC 都很小，这才是日内预测应有的读数。** 日线期限的股票信号 IC 常以百分位计；分钟级信号达到千分之几就可能有效，
# 因为五分钟或十五分钟收益几乎全是噪声。可通过 `by_label` 帧检查 IC 是否随期限上升，这符合噪声论证所预期的方向。IC 本身无法回答特征是否可交易——
# 这些期限下头寸会频繁换手，最终由成本决定，而本笔记本未计入成本。
#
# **这些结果不用于选择模型。** IC 衡量预测是否正确地排列标的，而不衡量策略交易这些标的后扣除成本和换手影响是否盈利。
# 这是两个不同问题，一个配置可能在前者胜出、在后者落败。模型选择依据本笔记本刚发布的模型总体在验证集上的回测 Sharpe，并在
# [`14_backtest`](14_backtest.ipynb) 中进行。
#
# **已知局限。** 此处 IC 是逐时间戳秩相关的平均值，没有校正日内收益窗口重叠造成的序列相关；而六十分钟收益的相关性比五分钟收益更强，
# 因此 IC 是排序诊断而非检验，在不同面板上的保守程度也不相同。网格只在特征和折固定时对惩罚强度进行一维扫描，
# 不能说明惩罚强度分别与特征集合或折划分之间的交互作用。
# 而且本页所有数值都在验证折上测量；案例研究运行到此阶段时，这些数据已经被反复查看过。
#
# **下一步：** [`07_gbm`](07_gbm.ipynb) 将考察梯度提升能否发现线性映射完全无法表示的订单流交互。
