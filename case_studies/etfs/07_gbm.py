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
# <a id="etfs-what-trees-can-find-that-a-penalty-cannot-and-what-they-give-up-to-look"></a>
#
# # ETF：树模型能发现正则化无法发现的内容，以及为此付出的代价
#
# 在这些案例研究中，[`06_linear`](06_linear.ipynb) 是线性模型网格取得效果的唯一案例。Ridge 在很大的惩罚强度下，整个验证期内对 99 只基金的排序明显高于零；参数扫描曲线的形状解释了原因：特征集存在**共线性**，多个列携带近乎相同的信息，而将权重分散到近似重复特征上的密集惩罚，能够恢复被未正则化拟合中相互抵消系数掩盖的信号。
#
# 这一结果改变了对梯度提升的提问方式：如果线性模型毫无发现，问题会不同。这里已经有一个有效基线，因此 boosting 必须超越它；决定其能否做到的两个特性却可能相互牵制。
#
# **树模型的优势是能够表达线性模型无法表达的交互。** 线性模型只有在有人先将两列相乘、生成并命名乘积列后，才能识别交互。树则会在由其他特征划定的区域内，继续按某一特征分裂，因此交互是它自行发现的，而非由输入直接提供。本案例有理由关注的交互，是 [`04_model_based_features`](04_model_based_features.ipynb) 中的市场压力状态概率：平静状态下值得跟随的动量，在压力状态下可能值得反向操作；单个动量系数无法同时表达两者。
#
# **但共线性对树模型的影响不同于对 Ridge 的影响，并且会使树模型处于劣势。** 面对多个近乎相同的列，树会在每次分裂时选择其中一个，而选中哪一列近乎随机。Ridge 在这批数据上的优势，恰恰来自*不做选择*：将权重分散到相关特征组上，以降低噪声。贪心分裂器则在每次分裂时都要作出选择，并在每折中独立重新选择。使密集惩罚成为合适方案的同一项特征集性质，反而让 boosting 难以适配。
#
# 拟合规模由三个参数控制，本 Notebook 会同时改变这三个参数：
#
# - **容量**由 `num_leaves` 控制：每棵树最多能将特征空间划分成多少区域。7 个叶子可表达少量条件；63 个叶子则可能构造出足以描述训练窗口、却无法推广到窗口之外的精细划分。在 99 只基金的横截面上，该维度的高端既是候选配置，也是用于展示失败的配置。
# - **损失函数**决定什么算作“预测错误”。`mse` 最小化平方误差，`mae` 最小化绝对误差；`huber` 对小残差采用平方误差，对超过阈值的残差采用绝对误差，该阈值根据每折自身标签的离散程度确定。
# - **停止时机**由树的数量决定。与线性拟合不同，boosted 模型在每次迭代后都有有意义的状态，因此每个配置会在自身训练过程中的 10 个检查点评分，而不只看训练结束时的结果。
#
# 第三个参数会改变结果的解读方式。**检查点属于配置本身，而非拟合过程中的实现细节。** 对 15 个声明配置各评估 10 个检查点，会产生 150 个候选模型；若暗中为每个配置保留最佳迭代，却仍将其视为 15 个候选，就相当于把 10 个数中的最大值当作单个结果报告。
#
# **学习目标。** 完成本 Notebook 后，你将能够：
#
# - 说明树集成能够表达而正则化线性模型无法表达的内容，以及共线特征集会给贪心分裂器带来什么代价。
# - 解释为何 boosted 模型每个检查点都会产生一个结果，而线性模型总共只产生一个结果，以及这对候选数量的计算有何影响。
# - 阅读样本外信息系数随树数量变化的学习曲线，并区分模型仍在学习与已开始拟合训练窗口的情况。
# - 说明损失函数选择体现了对标签尾部的处理方式，并将其与秩指标所奖励的表现联系起来。
# - 认识到查看结果后为每个配置挑选最佳检查点本身就是一种选择决策，并明确真正执行选择的环节。
#
# **书中位置**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优 boosted 模型）。第 6 章第 6.7 节（搜索记账和运行日志）介绍本 Notebook 写入的运行日志。
#
# **前置条件**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵；[`05_evaluation`](05_evaluation.ipynb) 已确定滚动前推折；[`06_linear`](06_linear.ipynb) 已拟合本 Notebook 要与之比较的线性模型集合。
#
# **写入内容**：每个配置写入一条训练运行，每个配置和检查点写入一份完整验证预测集，记录在 `run_log/registry.db` 以及 `run_log/training/`、`run_log/predictions/` 下，并归入命名的模型集合。
# [`14_backtest`](14_backtest.ipynb) 会读取该集合，并根据验证回测 Sharpe 进行选择。**选择在该 Notebook 中进行，而非此处。**

# %%
"""在滚动前推折上拟合已声明的 ETF 梯度提升模型总体。"""

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import (
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    primary_label,
    resolved_model_plan,
    run_model_population,
)
from utils.artifact_specs import resolve_label_horizon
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
study = open_study("etfs", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="1-which-labels-and-which-models"></a>
#
# ## 1. 使用哪些标签和模型
#
# 标签与线性模型 Notebook 所拟合的相同：`fwd_ret_21d` 表示决策日期后 21 个交易日的总收益，另有五日变体 `fwd_ret_5d`。在此拟合相同的两个标签，才能比较两个模型集合——模型族不同，预测目标相同——也能将 `06_linear` 提出关于预测周期的问题再次用于树集成。每个标签在 `config/training/{label}.yaml` 中都有自己的训练菜单，本 Notebook 会拟合这些菜单的并集；若只需部分标签，可通过 `LABELS` 限制运行范围。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 菜单在 `gbm:` 下列出 15 个命名配置，每个配置都会解析到 `case_studies/config/lgb/` 中的预设文件。网格由两个维度组合而成：
#
# - **五种容量配置。** `default` 使用库的默认叶子数量；其余配置将其固定为 7、15、31 和 63。
# - **三种目标函数**，如上文所述。
#
# 每个配置都以相同学习率运行相同数量的 boosting 迭代，因此该网格只比较容量和损失函数，而不混入训练长度的影响。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小范围的运行所声明的成员集合与标准模型集合不同。模型集合写入后不可变，此类运行必须使用自己的名称发布。将加载的行与完整声明目录比较，可以发现任一参数导致的缩减，并在此处直接报告，而不是等到数个单元之后才以哈希消息的形式出现。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs, which is not the "
        f"complete declared catalog, so it cannot publish the canonical population; pass "
        f"POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 解析会读取标签和特征文件，计算折边界，确定每次拟合必须预测的确切数据行，并将依赖数据的参数转换为实际使用值。Huber 阈值就是这类参数：它是训练标签标准差的一定比例，因此每一折的数值都不同，并根据该折自身数据解析。
#
# 此处不会拟合任何模型，因此可以先检查计划。需要核对四项内容：
#
# - **所有行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 必须一致。** 若某行不同，就说明该配置使用的样本与其他配置不同。
# - **所有行的 `folds` 必须一致**，并等于滚动前推切分数。
# - **`validation_start` 和 `validation_end` 界定开发样本**，不能包含留出集尾部。
# - **`checkpoints` 是本计划与线性模型计划不同之处。** 它表示每个配置将发布预测的训练状态数。该数值乘以配置数量，即为本 Notebook 将创建的候选模型数。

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
# ## 3. 拟合模型集合
#
# `run_model_population` 会拟合每项已解析请求。对于单项请求，它会遍历各折，并在每一折中：
#
# 1. 提取该折训练窗口内的数据行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值——树会将缺失值路由到自身分支，因此在此用中位数填补会向模型提供从未实际观测到的数据；
# 3. 按声明的 boosting 迭代数进行拟合；
# 4. 在每个检查点使用截至该次迭代所构建的树，对该折验证行生成预测。
#
# 第 4 步使一次拟合能够产生多个结果。各折预测会按检查点拼接成覆盖整个验证期的序列，每个检查点都会成为具有独立身份的注册预测集。
#
# 窗口切片和数据行清理取决于数据而非模型，因此多个配置可以共享这些工作。是否共享取决于请求以何种形式传入运行器。若传入未解析的请求，则采用批处理路径：外层遍历折、内层遍历配置，使一个准备好的折供所有配置使用，并且一次只保留一个折在内存中。若先行解析（如本例，为了能依据真实数据展示上方计划），每个配置都会各自准备数据。对于此处规模的横截面，这只需几秒钟，却能在拟合前提供可读的计划。若面板大到无法将一组准备好的折舒适地放入内存，权衡就会反过来；因此该调用也接受尚未解析的请求。
#
# **该调用发布的是一个模型集合**：由一组命名且不可变的预测集构成，在首次拟合前写出。之后每个成员都必须存在且完整，才能使下游比较有明确定义。
#
# `SUPERSEDES_POPULATION` 指定本次运行所替换的模型集合哈希。模型集合由预测身份构成，因此任何会改变训练身份的因素——无论是估计器参数改变还是配置菜单改变——都会使同名模型集合发生变化。若未说明其替换的是哪个快照，注册表就会拒绝写入。该血缘信息是区分不同代际的唯一记录。
#
# 该参数默认值为空；发布本模型集合的运行则通过参数传入前一个集合的哈希。该哈希是快照哈希计算内容的一部分（模型集合注册表会据此拒绝不匹配的快照），因此不存在同时适用于两类读者的默认值：若要重新解析已发布的模型集合，必须传入发布运行使用的同一哈希；若是在全新注册表中首次运行，则必须不传任何值。仓库中没有 `run_log/`，因此读者首次运行时注册表为空，非空的替换声明会被直接拒绝——这就是默认留空、只在需要的那次运行中附带哈希的原因。
#
# 缩减规模的运行也将其留空。缩减条件下生成的模型集合会随其所在工作区一起丢弃，因此没有需要延续的血缘。
#
# 默认名称是与下游 Notebook 之间的接口契约——`13_model_analysis` 和 `14_backtest` 会按名称解析该模型集合——而非便于使用的标签。因此，成员范围较窄的运行必须传入自己的名称。

# %%
population_name = POPULATION_NAME or "etfs-gbm-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=SUPERSEDES_POPULATION or None,
)

print(f"{len(execution.runs)} configurations fitted")
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 原样重跑本 Notebook 的成本仅为读取数据所需的时间。每项身份都从输入重新推导；注册表已保存匹配行，因此运行器会返回已存结果，而不会再次拟合。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布运行日志为只读。若要添加运行记录，应在工作区中打开该研究；工作区拥有自己的注册表和产物，同时读取相同的标签和特征：
#
# ```python
# study = open_study("etfs", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_21d"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 会拟合菜单已声明配置的子集。若要新增配置，应在 `case_studies/config/lgb/leaves_127_huber.yaml` 中添加预设，并在标签菜单的 `gbm:` 项下列出 `leaves_127_huber`。修改现有预设会改变该配置的身份，因此结果会作为新行注册在旧行旁边，而非替换旧行。
# [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations) 介绍了其余内容。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置和检查点各占一行。`ic_mean` 是**信息系数**：在每个验证日期，按模型预测对基金排序，再按后续收益排序，计算两种排名的相关性，并对验证期内的日相关性求平均。
#
# 表格先按标签排序，再按 IC 排序；每个标签区块顶部的结果正是本 Notebook 要说明的陷阱。某标签下的首行是 150 个数值中的最大值——15 个配置，每个配置 10 个检查点。若将其视为单次实验结果，就会把停止时点的选择带来的效果归因于模型本身；下文会先衡量这一贡献有多大，再解读排名。
#
# `ic_n_days` 提供第二项警示，这也是 `06_linear` 重点指出的情况：若某配置评分的日期少于其他配置，就不能与其直接比较，因为它的 IC 是在模型未退化的日期子集上求得的。因此，下方所有比较都限制在覆盖完整的成员中。
#
# 覆盖率以每个标签自身可评分验证日期的最大数量为基准。不同预测周期本来就能提供不同数量的日期，因为较长的前向窗口会更早耗尽；若使用统一的全局最大值，就会因与模型无关的原因将整个标签配置标为不完整。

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
# 若主标签参与拟合，它就排在前面。若子集运行未包含主标签，则按实际拟合的标签排列面板，而非按不存在的标签排序。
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
# 每条曲线跟踪一个配置随树数增加而变化的样本外 IC。这正是引入检查点维度所要绘制的图形，它能区分单个训练结束数值无法区分的两种情况。
#
# 曲线先升后降说明存在内部最优点：模型先在学习，之后开始过度拟合训练窗口，损害了验证折表现。若曲线只是在零附近无趋势地波动，模型从一开始就没有学到有效内容，其最高点只是噪声碰巧达到峰值的位置。这一区别很重要，因为两种情况都会产生看起来不错的最大值。
#
# 每个标签使用单独面板，因为一个预测周期有可学习内容、另一个没有时，若共用坐标轴，它们会被平均成难以区分的带状区域。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {"mse": COLORS["blue"], "mae": COLORS["amber"], "huber": COLORS["copper"]}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取损失函数。"""
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for index, config_name in enumerate(members):
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数只在图例中占一项，而非每个配置各占一项：颜色代表要表达的比较，列出三十条具名曲线会淹没这一信息。
                    showlegend=row == 1 and index == 0,
                    line=dict(color=color, width=1.5),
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
    legend=dict(title_text="Loss function"),
)
# 各面板的位置以及其中低于零的曲线数量都由数据框决定，因此替代文本会读取这些事实，而非直接断言。若说明写定后不再更新，拟合结果一变，它就会过时。
panel_facts = (
    curves.group_by("label")
    .agg(
        lowest=pl.col("ic_mean").min(),
        highest=pl.col("ic_mean").max(),
        total=pl.col("config_name").n_unique(),
        below=pl.col("config_name").filter(pl.col("ic_mean") < 0).n_unique(),
    )
    .to_dicts()
)
panel_facts = {row["label"]: row for row in panel_facts}
panel_text = ". ".join(
    "The {} panel spans {:+.3f} to {:+.3f}, with {} of its {} lines dipping below zero at some "
    "checkpoint".format(
        label,
        panel_facts[label]["lowest"],
        panel_facts[label]["highest"],
        panel_facts[label]["below"],
        panel_facts[label]["total"],
    )
    for label in panel_labels
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber. One panel per label, each with its own vertical scale and a dashed "
    f"zero line. {panel_text}.",
)

# %% [markdown]
# 不能仅凭一页相互重叠的曲线判断其趋势及方向。下方数据框会进行量化：对每个配置，计算最后一个检查点 IC 减去第一个检查点 IC，并记录最佳检查点是否位于内部而非两端。仍在学习的模型族会表现为正向变化和内部峰值；过拟合模型族会表现为负向变化；无可学习内容的模型族则会出现以零为中心的变化，峰值散落在各处。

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
# 曲线按目标函数着色，因为该维度背后有明确机制。如果厚尾数据影响平方误差拟合，三种颜色应当分离；随着树数增加，它们的分离程度也应增大，因为每棵新树都拟合前一组树留下的残差。
#
# 下图取每个配置的最终状态，去除检查点维度，因此所有配置的训练量相同。这种比较无需事后选择检查点。各面板保持相同配置顺序，即按主标签的排名排列；若某面板不呈递减趋势，就表示该预测周期下的配置网格排序有所不同。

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
    vertical_spacing=0.09,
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
final_text = ". ".join(
    "The {} panel runs from {:+.3f} to {:+.3f} with {} of {} bars above zero, led by {}".format(
        label,
        final.filter(pl.col("label") == label).get_column("ic_mean").min(),
        final.filter(pl.col("label") == label).get_column("ic_mean").max(),
        final.filter((pl.col("label") == label) & (pl.col("ic_mean") > 0)).height,
        final.filter(pl.col("label") == label).height,
        final.filter(pl.col("label") == label)
        .sort("ic_mean", descending=True)
        .row(0, named=True)["config_name"],
    )
    for label in panel_labels
)
show_plotly_with_alt(
    fig_obj,
    "Stacked bar charts of mean validation information coefficient at the final boosting "
    "iteration, coloured by loss function: dark navy for squared error, gold for absolute error, "
    "copper for Huber. The configurations are in the same order in each panel, that order being "
    f"their ranking on {order_label}, and each panel carries a dashed zero line. {final_text}.",
)

# %% [markdown]
# <a id="whether-the-horizon-does-here-what-it-did-to-the-linear-grid"></a>
#
# ### 预测周期对树模型网格的影响是否与线性模型相同
#
# 本 Notebook 延续 `06_linear` 提出的问题，并在所有配置训练长度相同的条件下回答：在线性模型中对惩罚网格排序的预测周期，是否会以相同方式排列树集成配置？`rank_correlation` 表示两个标签对共同绘图配置所作排序之间的相关性；若为 1，则两个预测周期对整个网格的排序一致。

# %% tags=["results"]
horizons = (
    final.group_by("label")
    .agg(
        configurations=pl.len(),
        best_config=pl.col("config_name").sort_by("ic_mean", descending=True).first(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        above_zero=(pl.col("ic_mean") > 0).sum(),
    )
    .sort("label")
)
horizons

# %% tags=["results"]
pair = (
    final.select("label", "config_name", "ic_mean")
    .pivot(on="label", index="config_name", values="ic_mean")
    .drop_nulls()
)
if len(panel_labels) > 1:
    print(f"{pair.height} configurations charted at both horizons")
    for index, label_a in enumerate(panel_labels):
        for label_b in panel_labels[index + 1 :]:
            correlation = pair.select(
                pl.corr(pl.col(label_a).rank(), pl.col(label_b).rank())
            ).item()
            print(f"rank correlation {label_a} against {label_b}: {correlation:+.3f}")
else:
    print("one label charted, so there is no horizon comparison to make")

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 损失函数是否造成了区分
#
# 上图中不同颜色曲线表达了这一主张，下方则以数值列出证据：对于每个标签，报告最终迭代时各损失函数的平均 IC，以及其配置中 IC 高于零的数量。厚尾标签下的排序是 Huber 最高、绝对误差次之、平方误差最低；因为平方误差拟合按残差平方加权，一个极端观测可能比许多普通观测影响更大，而秩指标不会因追逐该极端值给予额外收益。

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
# ### 各标签的尾部特征
#
# 上述机制是关于标签而非模型的主张，因此无需拟合任何模型即可检验。超额峰度衡量分布方差中有多少来自罕见的大幅变动；在不同损失函数表现出现差异时，厚尾更显著的标签理应使差距更大。这是待检验的预测；第 5 节会报告两个数据框实际显示的结果。
#
# 每个标签都按其**结算日期**而非观测日期切分，并使用自身的开发边界，而非与另一个标签共用边界。这两点都很重要：开发窗口内观测到的 21 时段标签，其前向窗口可能在边界之后才结束；因此该行属于留出集，按观测日期筛选会错误地将其保留。`02_labels` 声明并应用了这一规则。另外，两个标签最后一个验证折的结算日期不同，因此若采用统一切分日期，就会描述 21 日拟合从未见过的 `fwd_ret_21d` 行。

# %% tags=["results"]
development_end = {
    label: plan.filter(pl.col("label") == label).get_column("validation_end").max()
    for label in panel_labels
}
setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text())
label_horizon = {
    label: int(resolve_label_horizon("etfs", label, setup).rstrip("Dd")) for label in panel_labels
}
tails = pl.DataFrame(
    [
        {
            "label": label,
            "observations": len(values),
            "std": float(values.std(ddof=1)),
            "excess_kurtosis": float(
                ((values - values.mean()) ** 4).mean() / values.var(ddof=0) ** 2 - 3.0
            ),
            "share_beyond_4_sd": float(
                (np.abs(values - values.mean()) > 4 * values.std(ddof=1)).mean()
            ),
        }
        for label, values in (
            (
                label,
                study.labels.get(label, execution_tier=EXECUTION_TIER)
                .load()
                .with_columns(
                    pl.col("timestamp")
                    .shift(-label_horizon[label])
                    .over("symbol")
                    .alias("_label_end")
                )
                .filter(pl.col("_label_end") <= development_end[label])
                .get_column(label)
                .drop_nulls()
                .to_numpy(),
            )
            for label in panel_labels
        )
    ]
).sort("label")
tails

# %% [markdown]
# <a id="how-much-the-checkpoint-moves-a-configuration"></a>
#
# ### 检查点会使配置变化多大
#
# 每个配置得到一个数值：其 IC 在自身十个检查点之间的变化范围。这一数值决定了选择停止点是需要谨慎作出的决策，还是由噪声决定。若某个配置在自身训练过程中的 IC 变化，大于各配置之间的差异，那么真正决定排名的是检查点而非模型。比较需在同一标签内进行，因为两个预测周期产生的 IC 量级不同。

# %% tags=["results"]
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").sort_by("checkpoint_value").last(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort(["label", "checkpoint_range"], descending=[False, True])
)
checkpoint_vs_config = (
    spread.group_by("label")
    .agg(
        across_configs=pl.col("ic_final").max() - pl.col("ic_final").min(),
        median_within_config=pl.col("checkpoint_range").median(),
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_within_config") > pl.col("across_configs"),
    )
    .sort("label")
)
checkpoint_vs_config

# %% tags=["results"]
spread

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 结果解读
#
# **几乎所有配置都能正确排列横截面，而损失函数决定模型族的排序。** `horizons` 数据框中的 `above_zero` 显示，两个标签各有 15 个配置中的 14 个 IC 高于零；每个标签各有一个配置在训练结束时指向错误方向，但差距（`worst_ic`）小到无法与零区分。`objective_summary` 给出了损失函数的排序：两个标签上 Huber 的 `mean_ic` 均最高，其次是绝对误差，平方误差最低；平方误差也是唯一未能让全部五个配置的 `above_zero` 都达到 5/5 的目标函数。模型族的平均排名清晰，但各配置之间仍有重叠，因此这是对目标函数的总体判断，而非对 15 个配置逐个排名。平方误差按残差平方为观测加权，因此最大幅度的变动主导了每棵后续树拟合的目标；信息系数是秩相关，只关心顺序而非幅度，所以为预测极值投入的努力不会改善这一指标。**目标函数的选择体现了哪些误差更重要，应与结果最终接受评判的指标相匹配。**
#
# **尾部特性预测的排序成立，但没有预测差距大小。** 第 4 节预测，厚尾更明显的标签应使不同目标函数之间差距更大。`tails` 显示 `fwd_ret_5d` 的超额峰度为 10.26，高于 `fwd_ret_21d` 的 7.00，因此五日标签尾部更厚。但 `objective_summary` 中 Huber 与平方误差的差距，在 `fwd_ret_21d` 上为 0.0143，在 `fwd_ret_5d` 上仅为 0.0075——厚尾更明显的标签反而使两者差距约减半。两个标签上的排序方向一致，但差距大小相反，因此目标函数之间的间距并非由尾部厚度决定。此处未测量真正决定差距的因素：两个标签的预测周期、自相关程度和每折包含的数据量都不同，而本 Notebook 没有控制其中任何一项。
#
# **boosting 模型集合没有胜过线性模型集合。** 在相同标签、相同特征和相同折上，此处覆盖完整的最强配置，排名低于 [`06_linear`](06_linear.ipynb) 中覆盖完整的最强配置。这正是本 Notebook 开篇关于共线性的分析所预期的结果，应认真对待，而非视为调优失败。Ridge 通过拒绝在近似重复的列之间作选择——将权重分散到相关特征组，从而平均掉噪声——取得了这一结果。树则在每次分裂时选择一列，并在每折中独立重新选择；在同一个特征集上，这与 Ridge 的做法正相反。树能表达而线性模型无法表达的交互确实存在，但在这批数据中，其收益不足以弥补贪心分裂带来的损失。
#
# **报告结果时，几乎所有配置都已超过自身最佳检查点。** `trees_effect` 数据框中的 `ended_lower` 显示，两个标签下 15 个配置中各有 14 个最终 IC 低于早期表现，且 `median_change` 对两个标签均为负，因此典型配置在声明的训练长度结束时表现更差。`interior_peaks` 显示下降并非完全一致：fwd_ret_21d 有 3 个配置、fwd_ret_5d 有 5 个配置在运行中段达到最佳 IC，而非第一个检查点。因此，声明的训练长度超过了这批数据所支持的范围；上方固定迭代数比较中的 15 个模型大多处于过拟合阶段。
# 该比较仍然是诚实的，因为每个配置都在相同训练量下测量，且没有事后选择；但它生成的排名并不等于各配置最佳状态下的排名。除非按照预先固定的标准进行选择，否则两种排名都不应被视为最终结果。
#
# **检查点对 IC 的影响几乎与模型配置同样大。** `checkpoint_vs_config` 对两者进行比较：`across_configs` 是声明训练长度下 15 个配置的 IC 范围，`median_within_config` 是单个配置在自身 10 个检查点之间的 IC 范围中位数。两个标签上，后者约为前者的八分之五；这意味着 `checkpoint_dominates` 为 false，但仍不能令人放心。看过曲线后再选择停止点，其作用与选择模型本身相当；因此，若只报告结果表首行，就等于把 150 个数中的最大值伪装成单个结果。
#
# **以上内容都不作出选择。** IC 衡量预测是否能正确排列基金，而非使用这些预测交易后扣除成本和换手是否盈利。月度周期的信号若每次再平衡都重新排列组合，微弱的排序优势恰好可能在此被交易成本抵消。选择应基于刚发布的模型集合进行验证回测 Sharpe，并在 [`14_backtest`](14_backtest.ipynb) 中进行；检查点也是选择的一部分。
#
# **已知限制。** IC 是日频秩相关的平均值，未校正重叠的 21 日收益造成的序列相关，因此它只是诊断指标而非检验统计量；它也不包含置信区间，无法说明这些配置彼此之间或与线性模型之间是否存在显著差异。该网格在学习率和训练长度固定的条件下改变容量和损失函数，因此无法分析这些参数之间的交互——而上文所述的检查点问题正是交互分析重要的原因。此外，案例研究运行到本 Notebook 时，验证折已被反复读取多次，因此此处每个数值都来自反复查看的验证数据。

# %% [markdown]
# **下一步**：[`08_tabular_dl`](08_tabular_dl.ipynb) 将对面向表格数据的神经网络提出相同问题；它又以第三种方式表示交互。值得关注的是，该模型能否恢复树模型在此发现的结构，以及共线特征集是否会像影响贪心分裂器一样影响它。
