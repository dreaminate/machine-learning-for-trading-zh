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
# <a id="fx-pairs-what-a-tree-can-express-that-a-weighted-sum-cannot"></a>
#
# # 外汇货币对：树模型能表达而加权和无法表达的内容
#
# [`06_linear`](06_linear.ipynb) 在本投资范围中确立了两个结论。20 个货币对是八种货币之间的报价，因此横截面存在依赖性——凡是 USD 位于一侧的货币对，美元变动都会在同一时点、以同一方向反映在其中——而惩罚项能处理共线特征集，却无法解决这种依赖。在这些限制下，惩罚网格将排序表现从零以下提升到了略高于零的微弱幅度。
#
# 梯度提升改变的是可表达的关系，而不是横截面本身。线性模型为每个特征分配一个权重，并在所有情况下应用该权重；树可以在某个特征定义的区域内对另一个特征进行切分，因此能够表达“美元处于趋势时按动量排序，否则按套息排序”这样的条件关系，而不需要人工构造该特征列。这里要问的是，汇率横截面是否能从这种表达方式中获益；这是一个合理的问题，因为货币收益通常被建模为依赖市场状态，而市场状态正是指一个变量改变另一个变量作用方式的条件。
#
# 三个调节项控制模型能表达的复杂程度，本 notebook 会同时改变三项：
#
# - **容量**，由 `num_leaves` 控制：一棵树可以将特征空间划分成多少个区域，也就决定了它能表达多精细的条件。
# - **损失函数**决定什么算作“预测错误”。平方误差按误差平方对观测加权；绝对误差和 Huber 不会这样做。每日汇率收益的厚尾程度低于大宗商品或加密货币收益，因此本案例可作为有用的对照，检验目标函数是否会因尾部特征所暗示的原因而影响结果。
# - **何时停止**由树的数量决定。提升模型在每次迭代后都有有意义的状态，因此每个配置会在自身训练过程中的 10 个位置上评分。
#
# **检查点是配置的一部分，而非拟合过程中的细节**。声明的 15 个配置各有 10 个检查点，共有 150 个候选模型。若把表中排名第一的行当作一次实验来报告，实际上报告的是 150 个数值中的最大值。
#
# **学习目标**。完成本 notebook 后，你将能够：
#
# - 读取已声明的梯度提升网格，并说明每个配置改变了什么。
# - 解释提升模型为什么会为每个检查点生成一个结果，而线性模型总共只生成一个结果，以及这对候选数量核算的影响。
# - 阅读样本外信息系数随树数变化的学习曲线，并判断表面峰值是转折点，还是 10 次带噪读数中的最大值。
# - 说明树集成能够表达而惩罚线性模型无法表达的内容，并根据结果判断该横截面是否能从中获益。
# - 区分能对依赖横截面进行良好排序的模型，和发现多个彼此独立事实的模型。
#
# **书中参考**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调整提升模型）。第 6 章第 6.7 节（搜索核算与运行日志）介绍本 notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写入特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定向前滚动折；[`06_linear`](06_linear.ipynb) 已拟合本 notebook 用作比较对象的线性模型总体。
#
# **写入内容**：每个配置对应一条训练运行记录，并为每个配置和检查点生成一套完整验证预测，保存在 `run_log/registry.db` 及 `run_log/training/`、`run_log/predictions/` 下，并归入一个命名总体。
# [`13_backtest`](13_backtest.ipynb) 会读取该总体，并依据验证期回测 Sharpe 进行选择。**选择在那个阶段进行，而非此处。**

# %%
"""拟合已声明的外汇货币对梯度提升总体，并在向前滚动折上进行。"""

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
SUPERSEDES_POPULATION: str = "23abc9ef1009"

# %%
study = open_study("fx_pairs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签与线性模型 notebook 拟合的相同，原因也相同：两个模型族使用完全相同的目标、折和特征，因此结果差异来自模型族本身。此处一次拟合全部三个预测期，而非只拟合一个，也使我们能继续检验线性模型的发现——随着预测期变长，网格可达到的最佳结果和高于零的配置数量都会增加。

# %%
declared_labels(study, "gbm")


# %% [markdown]
# 每个标签的菜单 `config/training/{label}.yaml` 列出 `gbm:` 下的 15 个配置名称；每个名称都会解析到 `case_studies/config/lgb/` 下的一个预设。该网格由两个维度交叉组合而成：
#
# - **五种容量设置。**`default` 使用库自带的叶子数；其余设置将叶子数固定为 7、15、31 和 63。叶子数直接控制一棵树可将特征空间划分得多精细。它决定模型能否表达“美元处于趋势时按动量排序，否则按套息排序”这样的条件关系——一个特征只有在另一个特征所定义的区域内才成立。
# - **三种目标函数。**`mse` 最小化平方误差，`mae` 最小化绝对误差，`huber` 对小残差采用平方误差，对超过阈值的残差采用绝对误差；阈值按每折自身的标签离散程度确定。
#
# 每个配置都使用相同的提升迭代次数和学习率，因此该网格能单独比较模型容量和损失函数，而不会与训练长度混淆。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围；缩小后的运行所声明的成员集合会不同于规范总体。总体一旦写入就不可变，因此这类运行必须使用自己的名称发布：在全新工作区中，否则它会以规范名称注册不完整快照；若完整总体已经存在，注册表则会拒绝该写入。将已加载的行数与完整声明目录比较，可以发现这两个设置造成的范围缩减，并在此处直接说明，而非等到后续哈希校验失败时才报错。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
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
# 解析过程会读取标签和特征文件、计算折边界、确定每次拟合必须预测的确切行，并将依赖数据的参数转换为实际使用的数值。Huber 阈值就是其中一项：它是训练标签标准差的一个比例，因此在每一折中都不同，须根据该折自身数据解析。
#
# 这里不会进行拟合，因此可在计算开始前检查计划。需要核对四项：
#
# - **`feature_count`、`eligible_entities` 和 `eligible_rows` 在所有行之间一致**。若某行不同，说明该配置在与其他配置不同的样本上进行测量。
# - **`folds` 在所有行中相同**，并且等于向前滚动拆分数。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不能包含留出集尾部。
# - **`checkpoints` 是此计划与线性模型计划不同之处**。它表示每个配置会发布多少个训练状态的预测。将其乘以行数，就能得到本 notebook 即将创建的候选模型数量。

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
    "checkpoints",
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
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会将缺失值送入专门分支；若在此用中位数填补，就会向模型提供从未出现过的观测；
# 3. 拟合声明次数的提升迭代；
# 4. 在每个检查点使用截至该次迭代已生成的树，对该折验证行进行预测。
#
# 第 4 步使一次拟合可以产生多个结果。各折预测会按检查点拼接成覆盖整个验证期的一个序列；每个检查点都会成为一套独立注册、身份各异的预测集合。
#
# 切分窗口和清理其中的行依赖数据而非模型，因此本可由多个配置共享。是否共享取决于请求如何交给运行器。若直接提交未解析的请求，运行器会走批处理路径：外层遍历折、内层遍历配置，因此每个准备好的折可以服务所有配置，内存中也只保留一个折。此处先解析请求，目的是在实际数据上展示上方计划，再开始拟合；因此每个配置都会各自准备数据。对于这种规模的横截面，该开销只需数秒，换来的是拟合前可供检查的计划。对于大到一个准备好的折集合无法舒适地放进内存的面板，权衡则会相反；因此该调用也接受尚未解析的请求。
#
# **该调用发布的是一个总体**：一个带名称且不可变的预测集合清单，会在首次拟合前写入。之后每个成员都必须存在且完整，这样下游比较才有明确定义。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替换的总体哈希。总体由预测身份集合构成，因此任何改变训练身份的因素——包括估计器参数变化和配置菜单变化——都会在相同名称下产生不同总体；若未说明要替换哪个快照，注册表就会拒绝写入。该血缘关系是记录不同版本之间对应关系的唯一依据。
#
# 默认值是已发布总体实际取代的哈希，而非空值。该哈希本身也参与快照哈希计算，因此若留空，运行会生成不同总体，并被注册表拒绝。沿用已发布运行使用的值，才能使本 notebook 重跑后解析到原先发布的总体，而不是新建一个总体。
#
# 是否允许提供该声明值，由所有发布总体的 notebook 共用的 `population_supersedes` 控制。若声明值指向当前生效版本，则允许提供，以便重新拟合并发布下一代；若它指向当前版本所取代的版本，也允许提供，以便重跑并解析到已发布的总体。其他情况都不允许：读者在干净克隆中运行时，`run_log/` 被 Git 忽略，`OfficialPopulation.create` 不允许首次创建时声称取代已有版本；使用调用者自己的 `POPULATION_NAME` 时不存在先前版本；在缩减规模运行中，隔离的注册表不会以该名称保存结果，而且总体也会随工作区丢弃。
#
# **一个总体覆盖所有标签**，因为一次运行会拟合全部标签。总体一旦写入就不可变；若每次只拟合一个标签并共用一个名称，第一次会发布一个标签，第二次就会遭到拒绝。将标签一并拟合，才能让一个名称描述全部已声明内容。

# %%
population_name = POPULATION_NAME or "fx_pairs-gbm-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

print(f"{len(execution.runs)} configurations fitted")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重跑本 notebook 只需花费读取数据的时间。每个身份都会根据输入重新推导；若注册表已包含匹配行，运行器会返回已存储结果，而不重新拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志为只读。若要添加运行结果，可在某个工作区中打开该研究；工作区拥有自己的注册表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("fx_pairs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_1d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 会从菜单已声明的配置中选取子集。若要拟合新配置，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 添加名为 `leaves_127_huber` 的预设，并在标签菜单的 `gbm:` 下列出该名称。修改现有预设会改变该配置的身份，因此其结果会作为新行注册在旧行旁边，而不会覆盖旧结果。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍其余操作。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 结果是什么
#
# 下方每行对应一个配置和一个检查点。`ic_mean` 是**信息系数**：对每个验证日期，按模型预测为货币对排序，再按它们之后实际获得的收益排序，计算两组排序的相关性，最后对验证期的日度相关性取平均。
#
# 表格先按标签、再按 IC 排序；每个标签分组中排在首位的配置正是本 notebook 要揭示的陷阱。每个标签的首行都是 150 个数值中的最大值——15 个配置分别有 10 个检查点。若把该行当作一次实验的结果来报告，就会把停止位置的影响归因于模型；下方章节会先测量这一影响有多大，再据此解读排序结果。
#
# 覆盖率以每个标签自身的可评分验证日期上限为参照。各预测期能提供的日期数本来就不同，因为较长的前向窗口更早到达样本末尾；因此若采用一个全局最大值，会因与模型无关的原因将整个标签标为不完整。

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
).sort(["label", "ic_mean"], descending=[False, True])

if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("gbm execution returned a partial prediction set")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 拟合了主标签时，面板就按主标签排序。若子集运行未包含主标签，面板会按实际拟合的标签排序，
# 而不是按本次运行中不存在的主标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
print(f"{catalog.height} candidate models: {catalog.n_unique('config_name')} configurations")
print(f"at {catalog.n_unique('checkpoint_value')} checkpoints each, on {len(panel_labels)} labels")
catalog.select(
    "label",
    "config_name",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "full_coverage",
).head(15)

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的数量会怎样
#
# 每条曲线跟踪一个配置在逐步增加树数量时的样本外 IC。这正是检查点维度要生成的图，它可以区分两个在只看训练结束时的单个数值时无法分辨的情况。
#
# 若曲线先上升再下降，就存在一个内部最优点：模型仍在学习，随后开始以牺牲验证折表现为代价拟合训练窗口。若曲线只是在零附近无趋势地波动，则模型本来就没有可学习的规律，其最高点只是噪声恰巧达到峰值的位置。二者的区别很重要，因为两种情况都可能产生看起来不错的最大值。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取损失函数。"""
    return next((key for key in objectives if name.endswith(key)), "mse")


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
legend_shown: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name)
        objective = objective_of(config_name)
        # 每种损失函数只设置一个图例条目，而不是每个配置一个：十五个名称在三个面板中重复，图例会比图表还高；
        # 图例只需说明颜色含义。
        first_of_objective = objective not in legend_shown
        legend_shown.add(objective)
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines",
                name=objective,
                legendgroup=objective,
                showlegend=first_of_objective,
                line=dict(color=objectives[objective], width=1.5),
                opacity=0.75,
            ),
            row=row,
            col=1,
        )
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Validation IC against boosting iteration, by loss function and label",
    height=330 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function", font=dict(size=10)),
)
show_plotly_with_alt(
    fig_curves,
    "Stacked line charts of mean validation information coefficient against boosting iteration, "
    "one panel per label, with one line per configuration coloured by loss function: "
    "blue for squared error, amber for absolute error, copper for Huber. Each panel carries a "
    "dashed zero line. The lines start spread out at fifty trees and cross each other repeatedly "
    "rather than rising to a common peak and falling away. In the one-day and 21-day panels the "
    "band drifts downwards as trees are added; in the five-day panel it stays where it started. "
    "A few one-day curves are above the zero line at the earliest checkpoints and two are still "
    "above it at the last. Averaged over its five configurations the blue squared-error group "
    "ends lowest in every panel, but individual blue lines are not: one starts at the top of the "
    "21-day panel and another ends above zero there.",
)

# %% [markdown]
# 曲线是否有趋势以及趋势方向，不能靠阅读一页彼此重叠的线条来判断。下方数据框会进行测量：对每个配置，计算最后一个检查点的 IC 减去第一个检查点的 IC，并指出其最佳检查点是在两端之间的内部位置，还是位于某个端点。若一个模型族仍在学习，变化量应为正且峰值出现在内部；若过拟合，变化量应为负；若模型无规律可学，变化量应围绕零分布，峰值位置也会随机散布。

# %% tags=["results"]
drift = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        change=pl.col("last_ic") - pl.col("first_ic"),
        interior_peak=pl.col("peak_checkpoint").is_between(
            pl.col("first_checkpoint"), pl.col("last_checkpoint"), closed="none"
        ),
    )
)
trees_effect = (
    drift.group_by("label")
    .agg(
        configurations=pl.len(),
        median_change=pl.col("change").median(),
        ended_lower=(pl.col("change") < 0).sum(),
        interior_peaks=pl.col("interior_peak").sum(),
    )
    .sort("label")
)
trees_effect

# %% [markdown]
# <a id="comparing-every-configuration-at-the-same-training-length"></a>
#
# ### 在相同训练长度下比较所有配置
#
# 曲线按目标函数着色，因为目标函数是背后存在机制差异的维度。若厚尾标签左右着平方误差拟合，三种颜色应当分开，而且随着树数增加，分离会更明显，因为每棵新增树都会拟合前序树留下的残差。
#
# 下方图表通过选取每个配置的最终状态去掉了检查点维度，因此所有配置都在相同训练长度上比较。这种比较不需要事后再选择训练长度。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .with_columns(objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8))
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

fig_obj = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = final.filter(pl.col("label") == label)
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[objectives[value] for value in panel.get_column("objective")],
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
fig_obj.update_xaxes(
    categoryorder="array",
    categoryarray=config_order,
    tickangle=-45,
    title_text=f"Configuration (ordered by validation IC on {order_label})",
    row=len(panel_labels),
    col=1,
)
fig_obj.update_layout(
    title="Validation IC at the final iteration, by loss function and label",
    height=320 * len(panel_labels),
    width=1000,
    showlegend=False,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, one panel per label, coloured by loss function: blue for squared error, amber for "
    "absolute error, copper for Huber. The configurations are in the same order in each panel, "
    f"that order being their ranking on {order_label}, and each panel carries a dashed zero "
    "line. In the one-day panel two amber absolute-error bars clear the line and the other "
    "thirteen hang below it, with the blue squared-error bars longest and grouped at the right of "
    "the order. The 21-day panel puts five bars above the line, three copper Huber, one amber and "
    "one blue. The five-day panel puts two amber bars barely above it and everything else below, "
    "with one squared-error bar far longer than any other in the figure.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 预测期在此是否复现了线性网格中的规律
#
# 此处要回答的是从 `06_linear` 提出的问题，并在所有配置使用相同训练长度的条件下进行比较。在线性模型中，预测期越长，最佳完整覆盖 IC 和高于零的配置数量都越高；下方的数据框会显示树集成是否也能复现这一规律。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% [markdown]
# <a id="whether-the-loss-function-separates-them"></a>
#
# ### 损失函数是否使结果有所区分
#
# 上方图表中的颜色代表要检验的主张；此处用数值表达它：列出每种损失函数在最终迭代时的平均 IC，以及其配置中最终结果高于零的数量，并按标签分别统计。厚尾案例通常呈现的顺序是 Huber 最高、绝对误差其次、平方误差最低。

# %% tags=["results"]
objective_summary = (
    final.group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        mean_ic=pl.col("ic_mean").mean(),
        best_ic=pl.col("ic_mean").max(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort(["label", "mean_ic"], descending=[False, True])
)
objective_summary

# %% [markdown]
# <a id="what-the-tails-of-each-label-look-like"></a>
#
# ### 各标签的尾部分布
#
# 通常解释损失函数为何改变排序指标时，会从标签的尾部特征谈起。平方误差拟合会按残差平方加权，因此单个极端观测的影响会超过许多普通观测；绝对误差和 Huber 则不会这样，而排序指标也不会因为追逐极端值而奖励模型。若这一机制确实起作用，那么在尾部最厚的标签上，Huber、绝对误差、平方误差的顺序应最清楚。
#
# 超额峰度可直接测量这一点，因此应在套用解释前先看数据。正态分布的超额峰度为零；数值越大，表示方差越多地来自少数罕见的大幅变动。
#
# 磁盘上的标签产物一直延伸到数据末尾，也包括留出集。若在全样本上计算，就会把部分基于封存结果的统计量放进验证阶段 notebook。因此每个标签只取到自身的 `validation_end`——与解析拟合所用的同一开发期边界，并从计划中读取而非重新推导。各标签的边界不同；下方数据框中的 `development_end` 显示每个边界的位置。

# %% tags=["results"]
# 每个标签都有自己的开发期边界，因为较长的前向窗口必须更早停止，才能保证其结果窗口落在开发期内。
# 若使用一个全局最大日期，21 日标签会按单日标签的日期截断，留下结果窗口延伸进留出集的决策日期。
development_end = dict(plan.group_by("label").agg(pl.col("validation_end").max()).iter_rows())
tails = pl.DataFrame(
    [
        {
            "label": label,
            "development_end": development_end[label],
            "rows": measured.height,
            "excess_kurtosis": measured.get_column(label).kurtosis(),
        }
        for label in panel_labels
        for measured in [
            pl.read_parquet(study.labels.get(label).path)
            .filter(pl.col("timestamp") <= development_end[label])
            .drop_nulls(label)
        ]
    ]
)
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点对配置结果影响多大
#
# 每个配置和标签对应一个数值：该配置 IC 在自身 10 个检查点间的变化范围。这一数值用来判断训练停止位置是否是需要认真选择的决定，还是由噪声决定。若一个配置自身训练过程中的 IC 变化，比不同配置之间的变化还大，那么起主要作用的就是检查点，而非模型本身。
#
# 下方数据框将其简化为每个标签各一项比较：固定训练长度时 15 个配置的离散范围，与中位配置跨检查点的自身变化范围。比值接近 1 表示二者影响大小相近，因此选哪个检查点与选哪个模型同样重要。之后还会列出各标签变化范围最大的 5 个配置。

# %%
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
comparison = (
    final.group_by("label")
    .agg(across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min())
    .join(
        spread.group_by("label").agg(within_one_configuration=pl.col("checkpoint_range").median()),
        on="label",
    )
    .with_columns(ratio=pl.col("across_configurations") / pl.col("within_one_configuration"))
    .sort("label")
)
comparison

# %% tags=["results"]
spread.group_by("label", maintain_order=True).head(5)

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 结果观察
#
# **在实际交易的预测期，梯度提升勉强高于零，线性模型族也做到了这一点。**`06_linear` 的惩罚扫描中，28 个单日配置有 10 个高于零；在这里，15 个配置中只有 2 个在训练结束时高于零，而且都不到两个千分点。首先要认真看这一点，因为结果顺序与“模型类别越灵活越好”的直觉相反。模型容量并非没有代价：树能根据一个特征的取值对另一个特征进行条件切分，却也可能找到只在训练窗口内成立、离开窗口后就失效的条件；关系被发现后又反转，就会表现为负的样本外信息系数。
#
# **依赖的横截面正是预期出现这种结果的原因**。20 个货币对是 8 种货币之间的报价，因此可发现的信息中有很多只是一个事实——哪些货币走强——以 20 种形式重复呈现。惩罚线性模型处理这一问题的表现不佳，但可预期。对同一组行使用树集成时，它有更多方式拟合这一事实在训练窗口中的具体路径，而这些额外灵活性会在样本外失效。特征集的共线性和横截面的依赖性是不同问题，两个模型类别都不能解决后者。
#
# **增加树数没有帮助，而且在三个预测期中的两个上造成了损害。**`trees_effect` 数据框量化了这一点：单日和 21 日预测期下，中位配置的结束 IC 低于起点，且有三分之二的配置结束时更低；5 日预测期下，中位配置与起点相同，精确到小数点后五位。没有任何预测期呈现模型仍在学习的曲线形状——先上升到峰值，再回落。
#
# `interior_peaks` 统计每个配置的最佳 IC 是否出现在首尾检查点之间，并直接报告数量，而非凭图估计。一个配置的 10 个读数并非 10 次独立测量：检查点 *k+1* 是树更多的同一个模型，因此每条配置曲线都具有很强的序列相关性；即使没有任何趋势，这种序列的最大值也容易落在两端。若不知道这类曲线在基线情况下的峰值分布，15 个配置中有 7、8、8 个达到内部峰值，只能作为描述，不能据此判定证据支持哪一方。
#
# 趋势变化所能支持的结论更有限，但并非“没有必要选择停止点”。单日和 21 日预测期下，三分之二的配置结束时低于起点；5 日预测期的中位变化为零。因此在三个预测期中的两个上，若在第一个检查点就停止，结果会好于训练到最后一个检查点。这说明此处的 500 棵树不是经过调优的训练长度：网格固定训练长度，以便比较模型容量和损失函数，而增加树数并没有改善比较结果。这并不说明停止点无法判断；若根据这些曲线选择停止点，就等于在查看验证折后作出选择——正因如此，检查点应作为待选择配置的一部分带入 `13_backtest`，而不是在此确定。
#
# **线性网格显示的预测期效应在此没有干净地重现。**`06_linear` 中最佳 IC 和高于零的配置数量都随三个预测期逐步上升。`horizons` 数据框的最终迭代结果显示，21 日预测期在这两项指标上都明显高于另外两个；单日和 5 日预测期则基本持平：5 日下的最佳配置略低于单日最佳配置，二者高于零的配置数量相同。因此这一规律只在较长预测期上成立，并未体现在中间预测期。每个标签只有 15 个配置的单一案例不足以解释原因；它能说明的是，不能未经检查就把“预测期越长，预测效果越好”当作规律带到下一个 notebook。
#
# **平方误差在每个预测期都排在最后；其他两者的领先者并不稳定**。查看 `objective_summary`：按最终迭代的平均 IC 排序，`mse` 在三个标签中都垫底，只有一个标签有一个配置最终高于零。Huber 在单日和 21 日预测期领先，绝对误差则在 5 日预测期领先。这就是厚尾案例得到的排序，也是该损失函数网格能够支持的结论。
#
# **尾部特征无法解释结果，本案例正好显示了这一点**。通常的解释是：平方误差拟合会追逐极端观测，而排序指标不会奖励这种做法，因此在尾部最厚的标签上应最能看出这一效应。`tails` 数据框显示，单日标签的尾部比另外两个厚得多——较长窗口汇总收益会平均掉极端值——但不同目标函数间的最大与最小 IC 差距在 5 日时最大、21 日时最小。排序顺序仍然存在，但差距大小并未按该机制预期的方向随尾部厚度变化。将同一案例的三个预测期放在一次运行中拟合，才使这项检查可行，因为特征、折和货币对范围均固定，只有标签变化。要确定因果关系还需要做网格没有进行的比较——对同一标签修剪尾部后再拟合——因此这里将其作为开放问题记录，而不作回答。
#
# **检查点与模型选择同样重要**。比较数据框将固定训练长度下 15 个配置之间的分散程度，与中位配置自身在 10 个检查点之间的变化范围进行比较。前者更大，按标签不同约为后者的 1 到 3 倍。这并不是一个让人安心的结果。21 日标签的比值接近 1，说明选择停止位置几乎与选择模型同等重要；但停止点是在看过验证折后选择的，模型本身则不是。
#
# **接近零的负值不如显著的大负值有力**。若一个案例中的模型稳定地将横截面排成反向顺序，说明学到的关系方向错了，这仍有信息价值。这里的幅度很小，比较诚实的总结是：该模型族在两个方向上都无法有效排列这个横截面，而非它总是稳定地排错。
#
# **这些结果都不用于选择配置**。IC 衡量预测能否正确排列货币对，不衡量扣除交易成本后策略是否盈利。验证期回测 Sharpe 才是本案例已发布总体的选择依据，选择在[`13_backtest`](13_backtest.ipynb)进行，届时检查点也会作为配置的一部分参与选择。IC 没有高于零的模型族进入该比较时，就没有排序优势可供它证明；这是本 notebook 得出的事实，不是回测结论。
#
# **已知局限**。IC 是日度秩相关的平均值，没有调整共用货币的货币对之间的依赖性，这正是上文所述的结构；因此每个日度相关背后的独立观测数少于货币对数量。5 日和 21 日标签还有单日标签不存在的另一种依赖：相邻决策日期共享大部分前向窗口，因此日度相关并非独立抽样。网格只在固定学习率下改变容量和损失函数，每种目标函数只有 5 个配置，作为目标函数比较的基础较薄。并且到案例运行本 notebook 时，这里的所有数值都已在验证折上被反复查看多次。
#
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 会对一个面向表格数据构建的神经网络提出相同问题。现在已有两个模型类别在该横截面上进行了拟合；值得关注的是第三种模型是否也会以与树集成相同的方向失败，因为这将指向横截面本身，而非某个特定模型。
