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
# <a id="fx-pairs-regularizing-when-the-cross-section-itself-is-dependent"></a>
#
# # 外汇货币对：横截面本身存在依赖时进行正则化
#
# 投资范围内的 20 个货币对并非 20 个相互独立的资产。它们是八种货币之间的报价，因此 `EUR_USD`、`GBP_USD` 和 `EUR_GBP` 受会计恒等关系约束：按适当比例持有前两个，就等价于持有第三个。只要美元是某货币对的一侧，美元变动就会同时、同方向地反映在这些货币对中。
#
# 这与特征集中的共线性是不同的问题，值得将二者区分。**共线特征**是设计矩阵中携带近乎相同信息的列；本投资范围也存在这种情况——7 个收益窗口、8 个波动率窗口、7 个滚动 Sharpe 比率，以及由这些特征计算出的 8 个横截面排名。**横截面依赖**则是另一回事：各行彼此相关，因此对货币对排序，就像是在对相互重叠的押注而非独立押注排序。若模型发现“美元走强”，它在排序上得分可能很好，但找到的其实是一条信息，而不是二十条。
#
# **正则化**是向拟合目标中增加系数大小惩罚，它能直接处理第一个问题，却无法处理第二个问题。本 notebook 会扫描惩罚强度，并在解读结果时牢记这一差别。
#
# **学习目标**。完成本 notebook 后，你将能够：
#
# - 读取案例为某个标签声明的模型集合，并说明每个声明名称对应哪个估计器及其超参数。
# - 将这些声明与磁盘上的数据绑定，并在拟合任何模型前检查所有配置是否使用相同货币对、相同日期和相同折进行测量。
# - 在向前滚动折上拟合一组模型，并为每个配置发布完整的验证预测集合。
# - 区分惩罚对相关特征集的两种作用——让相关特征对应的系数彼此收缩，或选出少数特征并将其余系数置零——并从结果中判断当前数据更支持哪一种。
# - 区分特征之间的共线性与被排序资产之间的依赖性，并说明惩罚能解决哪一种问题。
# - 将自定义配置运行结果写入单独的运行日志副本，并与此处发布的配置按相同标准比较。
#
# **书中参考**：第 11 章（机器学习流水线）。第 6 章第 6.7 节（搜索核算与运行日志）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵，[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动折。
#
# **写入内容**：每个配置对应一条训练运行记录和一套完整验证预测，保存在 `run_log/registry.db` 及 `run_log/training/`、`run_log/predictions/` 下，并归入一个命名总体。
# [`13_backtest`](13_backtest.ipynb) 会读取该总体，将其中每个成员与等权基线进行比较，并依据验证期回测 Sharpe 进行选择。**选择在那个阶段进行，而非此处**。本 notebook 按信息系数排列配置，以展示正则化对相关特征集的作用；该排序不决定任何选择。

# %%
"""在向前滚动验证折上拟合已声明的外汇线性模型总体。"""

import re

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
    population_supersedes,
    primary_label,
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
SUPERSEDES_POPULATION: str = "d1b0c5a302f8"

# %%
study = open_study("fx_pairs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 使用哪个标签和哪些模型
#
# 标签是要预测的对象。本案例在 `config/setup.yaml` 中定义了三个标签：`fwd_ret_1d` 是决策日期之后一个交易日的收益，`fwd_ret_5d` 和 `fwd_ret_21d` 对应更长预测期。单日标签是主要标签，即策略章节实际交易的预测期；另外两个是变体，用于单独考察预测期的影响。
#
# **本 notebook 会拟合所有已声明标签**。每个标签都有自己的训练菜单 `config/training/{label}.yaml`，按特征族列出该标签要拟合的配置名称；notebook 会拟合这些菜单的并集。若某标签没有菜单文件，就表示没有为它声明或配置任何待拟合模型；下方列出的标签才声明了线性模型。
#
# 在一次运行中拟合全部三个标签，才能比较不同预测期。对三个不同标签使用相同的惩罚网格，并固定特征、折和货币对，可以单独考察预测期的作用；若每次只运行一个标签，就只能手动汇总三次运行的结果，在汇总之前这些变体实际上都没有被拟合。`LABELS` 可将运行范围限制为其中一部分，默认使用菜单声明的全部标签。

# %%
declared_labels(study, "linear")


# %% [markdown]
# 菜单中的每个名称都会对应共享目录 `case_studies/config/{model_type}/` 下的一个预设文件，该文件保存该配置的超参数。下方数据框列出上述所有标签对应的菜单，并显示每个名称解析到的估计器类型及构造该估计器时使用的参数。若要改变运行内容，应编辑菜单或预设，而不是改本 notebook。
#
# 网格涵盖了惩罚的两种形式：
#
# - **Ridge** 对系数平方和施加惩罚。它会让相关特征对应的系数彼此收缩，并保留所有特征；惩罚强度由 `alpha` 控制。网格令 `alpha` 跨越 10 个数量级，按 10 的幂递增，因为合适的取值取决于设计矩阵的尺度和共线程度，而二者事先都未知。
# - **Lasso** 对系数绝对值之和施加惩罚，会将部分系数精确压到零，因此它会筛选特征，而不只是收缩系数。**ElasticNet** 混合了这两种形式。
#
# 此处 Lasso 和 ElasticNet 使用 `alpha_frac` 而非原始惩罚值进行参数化。对任何一个折，都存在惩罚阈值 $\alpha_{\max}$——这是能将所有系数置零的最小惩罚值——由该折自身的数据计算。`alpha_frac` 是施加该阈值的比例，因此同一个 `alpha_frac` 声明在每个折中的含义相同；固定的原始惩罚值则会因折而异。

# %%
configs = load_model_configs(
    study,
    "linear",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行所声明的成员集合会不同于规范总体。总体一旦写入就不可变，因此这类运行必须使用自己的名称发布：在全新工作区中，否则它会以规范名称注册不完整快照；若完整总体已经存在，注册表则会拒绝该写入。将已加载的行数与完整声明目录比较，可以发现这两个设置造成的范围缩减，并在此处直接说明，而非等到后续哈希校验失败时才报错。

# %%
if narrows_declared_catalog(study, "linear", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        "complete declared catalog, so it cannot publish the canonical population; pass "
        "POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 菜单条目说明要拟合哪个估计器，但它不会说明当前有哪些特征列、向前滚动折的边界在哪里，或哪些货币对和日期同时具有特征行与标签。**解析**是实际确定这些内容的步骤：它读取标签和特征文件，根据 `config/setup.yaml` 中的向前滚动参数计算折边界，求出每次拟合预期要预测的确切行集合，并将任何依赖数据的超参数转换成实际使用的数值——对于 Lasso，即每折自身的 $\alpha_{\max}$ 乘以 `alpha_frac`。
#
# 解析只读取输入，不会拟合任何模型，因此可在计算开始前检查下方计划。计划中有三项需要核对：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 在所有行之间一致**。它们分别表示设计矩阵的列数、货币对数量，以及需要预测的“货币对-日期”组合数。每个配置使用同一特征矩阵，因此若某行与其他行不同，它就在与其他配置不同的样本上进行测量，结果也就无法直接比较。
# - **`folds` 在所有行中相同**，并且等于 `05_evaluation` 确定的向前滚动拆分数。
# - **`validation_start` 和 `validation_end` 界定开发样本**。此处不得包含留出集尾部：留出集会在案例末尾统一评估一次；若这里出现留出集数据，就表示它被用于选择某些内容。
#
# 每行还包含 `training_hash`：该次计算的身份标识，由所有可能改变结果的输入共同计算得出。 [`RUN_LOG.md`](../RUN_LOG.md#identity) 说明其组成以及相关含义。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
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
)

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合配置总体
#
# `run_model_population` 会拟合每个已解析的请求。对于一个请求，它会遍历各折，并在每一折中：
#
# 1. 取出该折训练窗口内的行；
# 2. 用训练窗口中该列的中位数填补缺失特征值，再将每列标准化到零均值和单位方差——所有填补值和标准化参数都只在训练行上拟合，然后应用于验证行，因此验证窗口数据不会进入拟合过程；
# 3. 使用该折解析出的参数拟合估计器；
# 4. 对该折验证行生成预测。
#
# 各折预测会拼接成覆盖整个验证期的一个序列，这就是向前滚动预测集合：每个日期都由只看过此前数据的模型来预测。随后运行会写入一条 `training_runs` 记录及拟合系数、一条 `prediction_sets` 记录及预测值，以及由这些结果计算的指标。每个配置拟合完成后就立即写入，而不是等到最后统一写入，因此若中途被打断，只会影响正在运行的配置。
#
# 每个拟合线性模型的案例都调用同一运行器，因此其结果可以比较。线性模型与梯度提升或神经网络不同，没有值得单独评分的中间状态：每个配置只拟合一次，因此只有一个检查点，也不需要绘制学习曲线。
#
# **该调用发布的是一个总体**：一个带名称且不可变的预测集合清单。该清单在首次拟合前根据解析后的规格计算并写入；之后每个成员都必须存在且完整。因此，只要有一个配置报错，整个调用就会失败，而不会发布少一个成员的不完整总体。
#
# **一个总体覆盖所有标签**，因为一次运行会拟合全部标签，而总体声明的也是该次运行的成员集合。总体一旦写入就不可变：除非调用者声明它所取代的快照，否则不能在同一个已存在的名称下注册另一组成员。因此，在本 notebook 一次拟合全部标签之前，若每次只拟合一个标签并共用同一个名称，第一次会发布第一个标签，第二次则会遭到拒绝。已完成的结果都会留在注册表中；再次运行时只拟合尚未完成的配置。

# %% [markdown]
# `SUPERSEDES_POPULATION` 指明本次运行要替换的总体哈希。总体表示所发布的预测身份集合；只要训练身份发生变化，在同一名称下生成的就是不同总体，若未说明要替换哪个快照，注册表就会拒绝写入。特征产物也是身份的一部分：`03` 和 `04` 的摘要都会固定写入每个训练规格，因此即使特征值本身没有变化，只要第 04 阶段的产物增加了一个 fold，基于它拟合的所有模型身份都会随之改变。
#
# 这里明确填写被取代总体的哈希，而不留空，因为声明值本身也参与快照哈希计算：重跑时若留空，就会算出不同总体，并被注册表拒绝。携带已发布的哈希值，才能让本 notebook 重跑后仍解析到它曾经发布的那个总体。

# %%
population_name = POPULATION_NAME or "fx_pairs-linear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

fitted = sum(len(item["fitted_folds"]) for item in execution.diagnostics)
reused = sum(len(item["reused_folds"]) for item in execution.diagnostics)
print(f"{len(execution.runs)} configurations: {fitted} folds fitted, {reused} reused")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，`reused` 不会是零。程序会根据输入重新计算每个身份，发现注册表已包含匹配记录后，运行器会返回已保存结果而不重新拟合——因此若输入未变，再运行本 notebook 只需花费读取数据的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要添加运行结果，请在工作区中打开该研究；工作区拥有自己的注册表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("fx_pairs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "linear", labels=["fwd_ret_1d"], config_names=["ols", "ridge_a1.0", "ridge_a3.0"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-linear-v1")
# ```
#
# `CONFIG_NAMES` 会从菜单已声明的配置中选取子集；若指定的名称未在菜单中声明，程序会报错，而不会悄悄少拟合几个模型。若要拟合新配置，请在 `case_studies/config/ridge/ridge_a3.0.yaml` 添加名为 `ridge_a3.0` 的预设，并在标签菜单的 `linear:` 项下引用它。修改现有预设会改变该配置的身份，因此其结果会作为新行注册在旧行旁边，而不会覆盖旧结果。
#
# 请为运行指定自己的 `population_name`：每个名称永久对应一组成员，若用相同名称发布另一组成员，程序会报错。所有下游流程都从注册表读取，而非从 notebook 读取，因此在此方式下生成的预测会与本项目发布的预测一样，被选择和回测，但保存在你自己的工作区中。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余操作，包括如何先用缩减投资范围进行演练。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果是什么
#
# 下方每行对应一个配置，数据从注册表读回。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测为货币对排序，再按它们之后实际获得的收益排序，计算两组排序的相关性，最后对验证期的日度相关性取平均。它衡量模型能否正确排列货币对，取值为零表示没有关系，正值表示排序方向正确，负值表示排序方向相反。
#
# `ic_n_days` 表示相关性有定义的验证日期数量，这不是无关紧要的注脚。若模型系数塌缩到一两个特征，某些日期的所有货币对预测值就会非常接近；常数列无法与任何内容计算秩相关，因此这些日期不会参与统计。此时该模型的 `ic_mean` 就会比其他配置少一些日期，而且缺失日期恰好取决于模型何时退化；若将它与其他配置比较，实际上比较的是两个不同样本。`full_coverage` 标记在所有日期上都有测量结果的配置；保留该列是为了展示是否达到完整覆盖，而非假定总能做到。
#
# **覆盖率按标签分别判断，而非跨标签合并判断**。三个预测期本来就没有相同数量的可评分验证日期：21 日标签的前向窗口比单日标签更早到达样本尾部，因此模型拟合前，它可用的日期就更少。若将所有标签都与全局最大日期数比较，会因与模型无关的原因，把整个 21 日配置网格标为不完整。每个标签都以自身可评分日期最大值为参照；因此 `full_coverage` 的含义就是：该配置使用了该标签能提供的全部日期。

# %% tags=["results"]
catalog = (
    execution.catalog_rows.select(
        "config_name",
        "label",
        "complete",
        "ic_mean",
        "ic_std",
        "ic_n_days",
        "n_folds",
        "training_hash",
        "prediction_hash",
    )
    .sort(["label", "ic_mean"], descending=[False, True])
    .join(
        configs.select("config_name", "label", "model_class", "params"),
        on=["config_name", "label"],
        how="left",
    )
)

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("linear execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)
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
# 下方图表未纳入的配置，以及它们相对于对应标签最大可评分日期数所实际评估的日期数。若数据框为空，表示每个配置都覆盖了其标签提供的全部日期。

# %% tags=["results"]
catalog.with_columns(label_dates=pl.col("ic_n_days").max().over("label")).filter(
    ~pl.col("full_coverage")
).select("label", "config_name", "model_class", "ic_mean", "ic_n_days", "label_dates")

# %% [markdown]
# <a id="what-each-horizon-reached"></a>
#
# ### 各预测期的结果
#
# 每行对应一个标签，并且只基于该预测期实际纳入图表的配置。这是下方预测期比较所使用的数据框，因此其中引用的数值就是这些结果，而非另一个子集：`best_ic` 是该预测期内完整覆盖配置的最佳结果；它不一定等于该预测期最高 IC，因为部分覆盖配置可能在较少日期上获得更高分数。

# %% tags=["results"]
horizons = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        charted=pl.len(),
        scorable_dates=pl.col("ic_n_days").max(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="how-the-penalty-grid-ranks"></a>
#
# ### 惩罚强度网格的排序表现
#
# 每个标签对应一个面板，因此可以在各预测期分别查看相同的网格。图中仅绘制在该标签所有验证日期上都有结果的配置；部分覆盖配置列在上方表格中，其 `full_coverage` 值为 false。它们被排除在图外，因为其 IC 是在不同日期集合上取平均的。零线是需要关注的参照：低于零的柱形代表样本外排序方向错误的模型。
#
# **各面板使用各自的纵轴尺度**，因为不同预测期的 IC 大小不同；若使用相同尺度，单日面板会被压扁成一条线。阅读单个面板时应看排序形状；跨面板比较时则看数值，而非柱高。
#
# **三个面板中的配置顺序完全相同**，按它们在主要标签上的排序排列。若每个面板单独排序，最左侧就会是不同配置，无论数值如何，面板看起来都会相似。保持统一顺序后，若某面板从左向右下降，说明该预测期的惩罚网格排序与主要标签相同；若不是，则表示一个预测期有效的惩罚强度，在另一个预测期不一定有效。


# %%
def compact(params: str) -> str:
    """按标签格式化已声明的参数：`alpha=1000000.0` 会显示为 `alpha=1e+06`。"""
    return re.sub(r"\d+\.?\d*(?:[eE][+-]?\d+)?", lambda m: f"{float(m.group()):g}", params)


primary = primary_label(study)
full = catalog.filter("full_coverage")
charted = sorted(set(full.get_column("label")))
# 若拟合了主标签，面板就按主标签排序。若子集运行未包含主标签，面板会按实际拟合的标签排序，
# 而不是按本次运行中不存在的主标签排序。
panel_labels = [label for label in [primary] if label in charted] + [
    label for label in charted if label != primary
]
order_label = panel_labels[0]
config_order = (
    full.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)
leader = full.sort("ic_mean", descending=True).row(0, named=True)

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
    fig_ic.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                COLORS["amber"]
                if (name, label) == (leader["config_name"], leader["label"])
                else COLORS["blue"]
                for name in panel.get_column("config_name")
            ],
        ),
        row=row,
        col=1,
    )
    fig_ic.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_ic.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_ic.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_ic.update_layout(
    title="Validation IC across the full-coverage penalty grid, by label",
    height=320 * len(panel_labels),
    width=1100,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_ic,
    f"Stacked bar charts of mean validation information coefficient across the linear penalty "
    f"grid, one panel per label and the configurations in the same order in each, that "
    f"order being their ranking on {order_label}. Each panel carries a dashed zero line. The "
    f"highest "
    f"bar anywhere is {leader['config_name']} ({compact(leader['params'])}) on {leader['label']} "
    f"at IC {leader['ic_mean']:+.3f}, highlighted in amber.",
)

# %% [markdown]
# <a id="whether-the-ranking-transfers-between-horizons"></a>
#
# ### 排序关系能否迁移到其他预测期
#
# 将面板保持为统一顺序后，就可以用一个数值而非主观印象回答这个问题：比较两个标签对共同绘制的配置所得排序，并计算其秩相关。相关性为 1 表示两个预测期对整个网格排序一致；为 0 表示一个预测期的排序对另一个没有参考意义。
#
# 每一对标签都根据各自的数据单独构建。若将三种标签一次性 pivot 成一个数据框再删除缺失值，就会让每一对都缩减到三个标签共同绘制的配置集合；这样即使某一对标签本来共享完整网格，结果仍会在较小样本上计算，而且 `configurations` 显示的配置数也会对三对标签都相同，无论各自覆盖情况如何。


# %% tags=["results"]
def rank_transfer(label_a: str, label_b: str) -> dict:
    """在两个标签共同绘制的配置集合上，计算其配置排序之间的秩相关。"""
    pair = (
        full.filter(pl.col("label").is_in([label_a, label_b]))
        .select("label", "config_name", "ic_mean")
        .pivot(on="label", index="config_name", values="ic_mean")
        .drop_nulls()
    )
    return {
        "label_a": label_a,
        "label_b": label_b,
        "configurations": pair.height,
        "rank_correlation": pair.select(
            pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
        ).item(),
    }


transfer = pl.DataFrame(
    [rank_transfer(a, b) for index, a in enumerate(panel_labels) for b in panel_labels[index + 1 :]]
)
transfer

# %% [markdown]
# <a id="what-shrinkage-does-on-its-own"></a>
#
# ### 单独观察收缩效应
#
# 柱状图混合了三种估计器。只追踪 Ridge 惩罚强度变化时的 IC，可以单独观察收缩效应：估计器、特征和折保持不变，只有 `alpha` 变化。alpha 值从各配置声明的参数读取，而非从配置名称中解析，因此曲线展示的是实际拟合所用的值。
#
# 每个标签对应一条曲线，三种预测期绘制在同一组坐标轴上；这正是将它们放在一起拟合所要支持的比较：作用最大的惩罚强度在三个预测期是否相同，曲线形状是否一致。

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
    ridge_labels = [label for label in panel_labels if label in set(ridge.get_column("label"))]
    curve_colors = [COLORS["blue"], COLORS["copper"], COLORS["amber"]]
    fig_alpha = go.Figure()
    peaks = {}
    for index, label in enumerate(ridge_labels):
        series = ridge.filter(pl.col("label") == label)
        log_alpha = np.log10(series.get_column("alpha").to_numpy())
        ridge_ic = series.get_column("ic_mean").to_numpy()
        peak = int(np.argmax(ridge_ic))
        peaks[label] = (float(log_alpha[peak]), float(ridge_ic[peak]))
        fig_alpha.add_trace(
            go.Scatter(
                x=log_alpha,
                y=ridge_ic,
                mode="lines+markers",
                name=label,
                line=dict(color=curve_colors[index % len(curve_colors)], width=2),
                marker=dict(size=7, color=curve_colors[index % len(curve_colors)]),
            )
        )
        fig_alpha.add_trace(
            go.Scatter(
                x=[log_alpha[peak]],
                y=[ridge_ic[peak]],
                mode="markers",
                marker=dict(
                    size=15,
                    color=curve_colors[index % len(curve_colors)],
                    line=dict(width=2, color=COLORS["neutral"]),
                ),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig_alpha.add_hline(y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"])
    fig_alpha.update_layout(
        title="Ridge IC against penalty strength, over ten orders of magnitude, by label",
        height=520,
        width=900,
        margin=dict(t=70),
        legend=dict(title_text="Label"),
    )
    fig_alpha.update_xaxes(title_text="log₁₀(α)  (Ridge penalty strength)", zeroline=False)
    fig_alpha.update_yaxes(title_text="Mean cross-sectional IC (validation)")
    peak_text = ", ".join(
        f"{label} at 1e{int(round(peaks[label][0]))} (IC {peaks[label][1]:+.3f})"
        for label in ridge_labels
    )
    show_plotly_with_alt(
        fig_alpha,
        "Line chart of mean validation information coefficient against the base-ten logarithm of "
        "the Ridge penalty, one line per label, against a dashed zero line. All three lines sit "
        "below zero at weak penalties, cross it within an order of magnitude of each other and "
        "peak near the strong end of the grid before easing back. The peak on each line is ringed: "
        f"{peak_text}.",
    )
else:
    print(
        "No declared label declares Ridge configurations, so there is no penalty sweep to trace. "
        "Which estimators this section can show is decided by the menus at "
        "config/training/*.yaml."
    )

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 观察结果
#
# **收缩会让拟合结果在所有预测期都从零以下移到零以上**。未正则化拟合和惩罚较弱的 Ridge 配置，在三个标签上都对横截面排出了反向顺序；三条曲线都在惩罚范围中段穿过零线，并在网格较高处达到最大值。这一形状有明确解释：设计矩阵让未惩罚拟合追逐训练窗口内的关系，而这些关系在样本外发生反转；负的样本外 IC 正是关系反转的表现。惩罚强度每增加一个数量级，就会进一步减弱这种效应。三个标签对应不同目标，它们却呈现相同形状，这比只有一个标签出现该形状更有力地支持了这一机制，因为三个目标并不相同，共用的只有特征和折。
#
# **预测期越长，该预测期能达到的最佳结果会提高数倍**。按预测期查看结果表中的 `best_ic`：21 日标签下完整覆盖配置的最佳结果，是单日标签最佳结果的数倍；使用的是相同特征、相同折和相同投资范围。`above_zero` 也呈现相同变化方向。策略章节交易的是单日预测期，因此本案例先呈现最弱的标签。在阅读后续任何数值前都值得记住这一点；这是预测期带来的差异，并非此处选择配置所致。
#
# 这并不意味着预测期比惩罚更重要。从表中数值看，21 日网格中 `worst_ic` 到 `best_ic` 的跨度，大于 21 日最佳配置与单日最佳配置之间的差异。两种选择对结果的影响都超过了结果本身的大小；应关注的是这一点，而不是将二者排出高低。
#
# 比较双方都限于完整覆盖的配置。在 5 日标签中，两个惩罚最强的 L1 配置所得 IC 高于所有绘图配置，但它们只在上方部分覆盖表列出的一小段日期上进行了测量。若将这个分数作为该预测期的结果，就会拿一个经过筛选的子样本去和两个完整样本比较。
#
# **不同预测期对大方向意见一致，对细节则不同**。第一个面板按构造必然向下排列；关键在于另外两个面板在相同顺序下的表现，它们是锯齿形，而非平坦或一路向下。任意两个预测期之间的秩相关都明显高于零、但明显低于一；各预测期在结果表中的 `best_config` 也各不相同。不同预测期下都成立的大方向是重惩罚优于轻惩罚；不一致的是细部排序。因此，称某配置为“最佳”，必须说明它对哪个标签最佳。
#
# **在实际交易的预测期，诚实的描述是幅度小但为正**。单日网格中没有结果达到成熟的股票横截面信号的 IC 水平，且网格顶部与底部的差距也只有千分之几。若 notebook 只报告最高一行，描述的只是一个窄集合中表现最不差的配置；真正重要的是相对于零的比较，而它高于零的幅度很小。
#
# **每个标签内部覆盖一致，但不同标签间并不相同**。结果表中的 `scorable_dates` 会因标签而异，因为较长的前向窗口更早到达样本末尾。单日和 21 日网格中的每个配置都评估了各自标签能提供的所有日期；这两个网格的 `charted` 等于菜单中的配置数，5 日网格则更少。未出现在图中的配置是惩罚最强的 L1 设定，它们会把除少数列外的所有系数置零，在某些日期给几乎每个货币对相同的预测值。常数没有秩相关，因此这些日期会从均值中剔除。这些配置被标记为 `full_coverage` 为 false，并排除在图外，而非在较小的样本上与其他配置比较。
#
# **惩罚无法解决横截面依赖。**`alpha` 网格处理的是设计矩阵各列之间的共线性，却不改变被排序资产之间相互依赖的事实：20 个货币对是八种货币之间的报价。若某天模型以相同方向为所有 USD 货币对排序，那只是一笔押注被表达了 20 次，而秩相关会将其计算 20 次。该问题属于投资范围本身，而非模型，在 IC 中也不可见；这就是 `13_backtest` 会将这些预测纳入投资组合进行评估，而不是把排序直接当作结论的原因。
#
# **这里的分析不会选择任何配置**。IC 衡量预测能否正确排列货币对，不衡量扣除成本和换手后交易策略是否盈利。这是不同的问题；有些配置的排序效果很好，却会在每次再平衡时重新排列投资组合，最终输给交易成本。配置选择依据的是本 notebook 刚发布的总体在验证期回测 Sharpe，具体选择在[`13_backtest`](13_backtest.ipynb)中进行。
#
# **已知局限**。IC 是日度秩相关的平均值。单日预测期不存在窗口重叠，但 5 日和 21 日标签会重叠：相邻决策日期共享大部分前向结果窗口，因此日度相关性不是独立抽样结果；在相同名义日期数下，这两个标签的 IC 比单日标签更不精确。另一方面，货币对之间的依赖会使有效样本量大于朴素标准误所假设的样本量，所有预测期都如此。此网格只在固定特征和固定折上单独扫描惩罚强度，因此无法说明惩罚与这两者的交互作用。并且此处的每个数值都基于验证折计算；到案例运行本 notebook 时，验证折已经被反复查看多次。
#
# **下一步**：[`07_gbm`](07_gbm.ipynb) 会检查梯度提升能否找到线性模型无法表示的结构，尤其是套息与动量特征是否存在交互；线性模型只有在先将两列相乘后才能表示这种交互。
