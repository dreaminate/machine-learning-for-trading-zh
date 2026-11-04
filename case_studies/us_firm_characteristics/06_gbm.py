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
# <a id="firm-characteristics-changing-the-objective-without-changing-the-target"></a>
#
# # 公司特征：保持预测目标不变，改变优化目标
#
# [`05_linear`](05_linear.ipynb) 以诊断而非结果收尾。将整组公司特征横截面同时用于拟合，在 `fwd_ret_1m` 上没有得到有效结果；对此给出的解释并非特征所致——`04_evaluation` 已逐项显示这些特征能够排列横截面——而是目标所致。美国个股的月度横截面具有极重的尾部：多数公司的涨跌幅只有几个百分点，少数公司则会倍增。线性模型通过**最小化平方误差**进行拟合，因此，收益达到股价数倍的公司对拟合的影响按收益平方成比例增加；而**信息系数**是秩相关，将该公司只计作数千个观测中的一个。拟合恰恰受那些指标并不敏感的观测所主导。
#
# 那本笔记本通过改变目标来检验这一诊断——在缩尾版本 `fwd_ret_1m_win` 上重新拟合同一参数网格。本笔记本用第二种方式检验，设计也更清楚：**固定目标，只改变优化目标。** 声明的参数网格会在同一标签、同一特征和同一折上，针对每种容量设置分别拟合三种损失函数：
#
# - **`mse`** 最小化平方误差，也是线性模型采用的目标。
# - **`mae`** 最小化绝对误差，因此观测的贡献与误差大小成比例，而不是与误差平方成比例。
# - **`huber`** 在残差较小时表现为平方误差，超过根据每折标签自身离散程度推导的阈值后则表现为绝对误差；因此，数据表现良好时它是二次形式，数据表现不佳时则是线性形式。
#
# 若 `05_linear` 中的诊断成立，那么在这个标签上，三种优化目标应按上述顺序拉开差距，而且差距应大于收益分布更规整的案例研究。它们之间的特征和样本都没有变化。
#
# 参数网格中还有两个调节项。它们不是本次讨论的重点，但也并非无关紧要：
#
# - **模型容量**由 `num_leaves` 设置，决定每棵树可以将特征空间划分成多少个区域。树模型还引入了线性模型完全无法表示的内容——交互作用可由树在其他特征定义的区域内继续按某个特征分裂而发现，而不必由人手动相乘并命名。
# - **何时停止**由树的数量决定。提升模型在每次迭代后都有有意义的状态，因此每个配置都会在自身训练过程的十个节点上评分。
#
# 最后这一点会改变结果的解读方式。**检查点属于配置的一部分，而非拟合过程的细节。** 两个回归目标各声明 15 个配置，因此每个目标对应 150 个候选模型；`fwd_class_1m` 声明 5 个配置，因此对应 50 个候选模型。若把一个目标的 150 个候选当作 15 个，并暗中保留每个配置的最佳迭代结果，就等于把十个数值中的最大值报告成一个单独结果。
#
# **学习目标。** 学完本笔记本后，你将能够：
#
# - 说明为何平方误差拟合与秩相关会对同一模型得出不同结论，并设计能将优化目标与预测目标区分开的比较。
# - 解释为何提升模型会在每个检查点产生一个结果，而线性模型总共只产生一个结果，以及这对候选数量统计意味着什么。
# - 解读样本外信息系数相对于树数量的学习曲线，并区分仍在学习的模型与已开始拟合训练窗口的模型。
# - 认识到看过结果后再选取每个配置的最佳检查点本身就是一项筛选决策，并找到实际进行筛选的位置。
#
# **教材对应**：第 12 章第 12.2 节（GBM 库）和第 12.3 节（如何调优提升模型）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本笔记本写入的运行日志。
#
# **前置材料**：[`03_financial_features`](03_financial_features.ipynb) 已写入特征矩阵；[`04_evaluation`](04_evaluation.ipynb) 已逐项检验特征并建立滚动前推折；[`05_linear`](05_linear.ipynb) 已拟合本笔记本将与之比较的线性模型总体。
#
# **输出产物**：每个配置对应一条训练运行记录，每个配置和检查点对应一组完整的验证集预测；它们保存在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并按具名总体归组。[`11_backtest`](11_backtest.ipynb) 读取该总体，并依据验证集回测 Sharpe 进行筛选。**筛选在那本笔记本中进行，而不是在这里。**

# %%
"""在滚动前推折上拟合已声明的公司特征梯度提升模型总体。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import display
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
    supersedes_for_run,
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
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-label-and-which-models"></a>
#
# ## 1. 选择哪个标签与哪些模型
#
# 标签沿用线性模型笔记本使用的 `fwd_ret_1m`，即决策日期后一个月的未缩尾总收益。固定该标签正是本笔记本的设计——优化目标会变化，预测目标保持不变。案例还声明了 `fwd_ret_1m_win`，这是 `05_linear` 通过改变预测目标来说明同一问题时使用的缩尾版本；以及将收益转换为类别的 `fwd_class_1m`。本次运行会拟合全部三个标签，每个标签都使用自己的训练菜单 `config/training/{label}.yaml`。

# %%
declared_labels(study, "gbm")

# %% [markdown]
# 每个回归目标的菜单都在 `gbm:` 下列出 15 个具名配置，每个配置都会解析到 `case_studies/config/lgb/` 中的一个预设。该网格由两个维度构成：五种容量配置——`default` 使用库自身的叶节点数，其余固定为 7、15、31 和 63——与上述三种优化目标交叉组合。所有配置使用相同的提升迭代次数和学习率，因此网格隔离了容量与损失函数的影响，不会将它们与训练长度混为一谈。`fwd_class_1m` 在二元目标下声明相同的五种容量配置，因为三种回归损失都不适用于类别标签；它的菜单较小是由设计决定，而非有所遗漏。

# %%
configs = load_model_configs(
    study,
    "gbm",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行所声明的成员集合与标准总体不同。总体写入后不可更改，所以这类运行必须使用自己的名称发布：否则，在新工作区中会以标准名称登记为不完整快照；若完整总体已存在，注册表就会拒绝该运行。这里比较的是 `(label, config_name)` 键对，而非行数，因为子集的行数可能与标准总体相同、成员却不同；本笔记本会在此处指出这一点，而不是等到后续单元格才在哈希信息中提及。

# %%
if narrows_declared_catalog(study, "gbm", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )


# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 解析请求会读取标签和特征文件，计算折边界，确定每次拟合必须预测的准确行集，并将依赖数据的参数转成实际使用的数值。Huber 阈值就是这类参数之一，在此标签上尤其值得关注：它取训练标签标准差的一定比例，因此每一折的数值都不同，并且根据该折自身的数据解析，而非预先固定。
#
# 此处不会进行拟合，因此可以先检查计划。需核对四项内容：
#
# - **每行的 `feature_count`、`eligible_entities` 和 `eligible_rows` 都一致。** 若某行不同，就意味着该配置使用了与其他配置不同的样本进行测量。
# - **各行的 `folds` 相同**，且等于滚动前推拆分的数量。
# - **`validation_start` 和 `validation_end` 界定开发样本**，其中不能出现留出期末尾数据。
# - **`checkpoints` 是本计划与线性模型计划的不同之处。** 它表示每个配置将在哪些训练状态下发布预测。将其乘以行数，即可得到本笔记本将要创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="06_gbm",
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
# ## 3. 拟合模型总体
#
# `run_model_population` 会拟合每个已解析请求。对于每个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出属于该折训练窗口的行；
# 2. 将设计矩阵转换为 LightGBM 使用的精度，并保留缺失值原样——树会将缺失值路由到自身的分支；此处若用中位数填补，就会给模型一条实际不存在的观测。对于某些公司在某些月份根本没有报告特征值的情况，这一点尤其重要；
# 3. 按声明的提升迭代次数拟合模型；
# 4. 在每个检查点预测该折的验证行，只使用截至该迭代已构建的树。
#
# 第 4 步使一次拟合能够产生多个结果。每个检查点对应的各折预测会拼接成覆盖整个验证期的一个序列；每个序列都会成为独立登记的预测集，并拥有自己的身份。
#
# **本笔记本会在运行前解析请求，而解析方式决定了拟合顺序。** `run_model_population` 有两条执行路径，不能互换。若传入未解析请求或据此生成的计划，就会进入该模型家族的批量运行器：外层遍历折，内层遍历配置，因此同一时刻只准备一折数据。若传入已解析请求——上方单元格生成的内容，也是上方第二个单元格中计划表的来源——则一次拟合一个配置，每个配置自行准备所需各折。
#
# 这种取舍已体现在前面读到的内容中。先解析请求，计划才能显示 `eligible_entities` 和实际折边界，而不只是身份；因为只有读取数据后才能得到这些数值。代价是每个配置都要自行准备各折，而不能共享一份已准备好的数据。在当前案例中，这一成本可以接受，而且查看计划有价值。若某个案例不适合这样做，笔记本就会传入计划，并放弃展示实体数；[`07_tabular_dl`](07_tabular_dl.ipynb) 便是作出相反取舍的案例，具体原因会在那里说明。
#
# **该调用发布的是一个总体**：一个有名称且不可变的预测集列表，列出它将生成的结果，并在首次拟合前写下。此后每个成员都必须存在且完整，这样下游比较才有明确定义。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-gbm-validation-v1"
# 声明的替代哈希只有在此名称已有一个版本时才有意义。预览运行、读者首次在空的 `run_log/` 上执行标准运行，以及使用调用方自定 `POPULATION_NAME` 的运行，都不应传入该哈希；若仍传入，`OfficialPopulation.create` 会拒绝创建。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, resolved, population_name=population_name, supersedes=supersedes
)

# 运行器供不同模型家族共用，但不同执行路径记录的诊断信息并不完全相同，因此只有每次运行都记录了折统计，才会打印下方的拆分。GBM 的每条路径都会记录：批量拟合、单个请求以及整项配置从注册表复用时，都会附带 `fitted_folds` 和 `reused_folds`，因此本总体会显示该拆分。这个保护针对运行器，而不是本笔记本。TabM 配置整项从注册表复用时只记录 `reused`，没有折列表；潜在因子运行器则完全不记录。对此类运行索引这些键会引发 `KeyError`；默认设为零更糟，因为这会报告每一折都从注册表复用，与“完全未记录”正相反，而且读者无法将这个数值与实际测量区分开。
with_folds = [item for item in execution.diagnostics if "fitted_folds" in item]
print(f"{len(execution.runs)} configurations, fitted or served from the registry")
if with_folds and len(with_folds) == len(execution.diagnostics):
    fitted = sum(len(item["fitted_folds"]) for item in with_folds)
    served = sum(len(item["reused_folds"]) for item in with_folds)
    print(f"folds fitted: {fitted}, folds served from the registry: {served}")
else:
    print(
        f"{len(with_folds)} of {len(execution.diagnostics)} runs recorded fold counts, "
        "so the fitted-against-served split is not reported"
    )
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# 第二次运行时，所有配置都会从注册表读取。每个身份都会根据输入重新推导；注册表中已有匹配行，运行器便会返回已存储的结果，而不再拟合。因此，不更改内容重新运行本笔记本，耗时取决于读取数据，而非先前拟合所需的时间。
#
# <a id="running-configurations-of-your-own"></a>
#
# ### 运行自定义配置
#
# 已发布的运行日志是只读的。若要添加运行记录，可针对一个工作区打开研究；该工作区使用自己的注册表和产物，但读取相同的标签和特征：
#
# ```python
# study = open_study("us_firm_characteristics", workspace="~/ml4t-experiments")
# configs = load_model_configs(
#     study, "gbm", labels=["fwd_ret_1m"], config_names=["leaves_15_huber", "leaves_31_huber"]
# )
# requests = model_requests(study, configs)
# resolved = tuple(request.resolve() for request in requests)
# execution, population = run_model_population(study, resolved, population_name="my-gbm-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单声明模型的子集。要添加新模型，请在 `case_studies/config/lgb/leaves_127_huber.yaml` 中添加预设，并将 `leaves_127_huber` 列入标签菜单的 `gbm:` 项下。编辑已有预设会改变配置身份，因此结果会登记为旧记录旁边的新行，而非替换旧记录。
# 其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个配置、标签和检查点各对应一行。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名的相关性，再对验证期内的月度相关系数取平均。
#
# **下方所有计数和汇总都以 `(label, config_name)` 为键，而不只使用配置名称。** 名称在单个标签菜单内唯一，但跨标签并不唯一：此处两个回归目标都声明了 `leaves_15_mae`。若仅按名称分组，就会将一个配置在不同目标上的结果求平均，并把各自的学习曲线拼接成一条线，从一个目标的最后检查点接到下一个目标的第一个检查点。
#
# 覆盖率与每个标签自身可评分验证月数的最大值比较，因此不会因为某个标签可评分月份较少、且与模型无关的原因而将其标记为不完整。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "direction_label",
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
# 主标签若参与拟合，就排在首位。若子集运行将其排除，面板会按实际拟合的标签排序，而不会按一个不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
order_label = panel_labels[0]
pairs = catalog.select("label", "config_name").unique().height
print(f"{catalog.height} candidate models: {pairs} label-configuration pairs")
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
# <a id="the-same-grid-on-each-target"></a>
#
# ### 同一参数网格分别用于各目标
#
# 所有配置使用相同特征和相同折；两个回归目标共用含 15 个配置的菜单，因此这两行之间唯一变化的是预测目标。`fwd_class_1m` 自行声明 5 个配置，因为平方误差目标无法处理二元结果；应将该行与另外两行对照阅读，而不把它视为同一扫描中的第三个成员，并查看 `configurations` 了解各行配置数。
#
# 三个标签都定义了 `ic_mean`，因此可放在同一坐标轴比较。`auc_monthly` 也可用于比较，`auc_scored_against` 则说明它采用哪个目标评分：`fwd_class_1m` 以自身标签评分，但该列为空；`fwd_ret_1m` 没有自己的类别，因此作为排序信号，与同一前瞻月份中声明的方向兄弟标签 `fwd_class_1m` 比较。因此，这两行在这一指标上可比。`fwd_ret_1m_win` 没有声明兄弟标签，也没有 AUC；此处空值表示未计算，而非零。

# %% tags=["results"]
by_label = (
    catalog.filter("full_coverage")
    .group_by("label")
    .agg(
        task=pl.col("task").first(),
        configurations=pl.col("config_name").n_unique(),
        candidates=pl.len(),
        scored_months=pl.col("ic_n_days").max(),
        best_ic=pl.col("ic_mean").max(),
        worst_ic=pl.col("ic_mean").min(),
        best_auc_monthly=pl.col("auc_mean_daily").max(),
        auc_scored_against=pl.col("direction_label").drop_nulls().first(),
    )
    .sort("best_ic", descending=True)
)
by_label

# %% [markdown]
# <a id="what-more-trees-do"></a>
#
# ### 增加树的作用
#
# 每条线都在相应目标的面板内，追踪某个配置随着树数量增加而变化的样本外 IC。这正是设置检查点维度所要生成的图，它区分了单个训练结束数值无法区分的两种情况。
#
# 曲线上升后趋于平缓，表示模型已学到其能够学到的内容；若曲线到最后一个检查点仍在上升，则表示它在声明的训练长度内尚未收敛，最终数值是下界，而非稳定水平。颜色表示损失函数，这是具有作用机制的比较维度。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
objectives = {
    "mse": COLORS["blue"],
    "mae": COLORS["amber"],
    "huber": COLORS["copper"],
    "binary": COLORS["slate"],
}


def objective_of(name: str) -> str:
    """从已声明的配置名称中读取损失函数。

    遇到无法识别的名称时直接报错，而不采用默认值，正是此处的设计要点。分类目标声明的是 `*_binary` 配置；若默认采用 `mse`，这些配置就会被画成平方误差对应的颜色，而图例却声称颜色表示损失函数。
    """
    match = next((key for key in objectives if name.endswith(key)), None)
    if match is None:
        raise ValueError(f"{name!r} does not end in a declared objective: {sorted(objectives)}")
    return match


# `shared_yaxes` 用于对齐多列子图的坐标轴；这里只有一列，因此它不起作用，各面板仍会各自缩放以填满空间。将每行坐标轴与第一行对齐，才能让所有目标使用统一纵轴，这也是将面板纵向排列的目的。
fig_curves = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
drawn_objectives: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for objective, color in objectives.items():
        members = [
            name
            for name in panel.get_column("config_name").unique(maintain_order=True)
            if objective_of(name) == objective
        ]
        for config_name in members:
            series = panel.filter(pl.col("config_name") == config_name)
            fig_curves.add_trace(
                go.Scatter(
                    x=series.get_column("checkpoint_value").to_list(),
                    y=series.get_column("ic_mean").to_list(),
                    mode="lines",
                    name=objective,
                    legendgroup=objective,
                    # 每种损失函数只保留一个图例项，而不是每个配置各一个：颜色承载了要表达的结论，三十五条具名曲线会淹没这一点。
                    showlegend=objective not in drawn_objectives,
                    line=dict(color=color, width=1.5),
                    opacity=0.8,
                ),
                row=row,
                col=1,
            )
            drawn_objectives.add(objective)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
fig_curves.update_xaxes(title_text="Boosting iterations (trees kept)", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Robust losses have the ranking early; squared error climbs toward it",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Loss function"),
)
# 仍在最后一个检查点继续上升的配置数量是数据框中的事实，因此替代文本会据此读取，而不预先断言下次运行未必重现的曲线形状。
climbing = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        gain=pl.col("last_ic") - pl.col("first_ic"),
        peaks_at_the_end=pl.col("peak_checkpoint") == pl.col("last_checkpoint"),
    )
)
climb_text = "; ".join(
    f"{row['label']}: {row['at_end']} of {row['total']}"
    for row in climbing.group_by("label")
    .agg(total=pl.len(), at_end=pl.col("peaks_at_the_end").sum())
    .sort("label")
    .iter_rows(named=True)
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against boosting iteration, one line "
    "per configuration, coloured by loss function: dark navy for squared error, gold for absolute "
    "error, copper for Huber, slate for the binary objective the classification target declares. "
    "One panel per label on one shared pair of axes, each with a dashed zero line. Counted from "
    "the "
    f"frame, the configurations whose highest point is their last checkpoint are {climb_text}. "
    "The gold and copper lines sit above the navy ones in both regression panels.",
)

# %% [markdown]
# <a id="whether-the-loss-function-is-what-separates-them"></a>
#
# ### 拉开差距的是损失函数吗
#
# 下图取每个配置的最终状态，从而去掉检查点维度；因此每个配置都在相同训练量下进行比较。这种比较不需要事后挑选。各面板中的配置顺序保持一致，按其在主目标上的排名排列；若某个面板不呈递减趋势，就说明该目标对参数网格的排序不同。

# %%
final = (
    catalog.filter(pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("label"))
    .filter("full_coverage")
    .sort(["label", "ic_mean"], descending=[False, True])
)
final_iteration = int(final.get_column("checkpoint_value").max())
config_order = (
    final.filter(pl.col("label") == order_label)
    .sort("ic_mean", descending=True)
    .get_column("config_name")
    .to_list()
)

# `shared_yaxes` 用于对齐多列子图的坐标轴；这里只有一列，因此它不起作用，各面板仍会各自缩放以填满空间。将每行坐标轴与第一行对齐，才能让所有目标使用统一纵轴，这也是将面板纵向排列的目的。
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
    # 分类目标声明了自己的配置；应保留这些配置，并将它们接在共享顺序之后，而不是从图中丢弃。
    order = [name for name in config_order if name in set(panel.get_column("config_name"))]
    order += [name for name in panel.get_column("config_name").to_list() if name not in order]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    fig_obj.add_trace(
        go.Bar(
            x=panel.get_column("config_name").to_list(),
            y=panel.get_column("ic_mean").to_list(),
            marker_color=[
                objectives[objective_of(name)] for name in panel.get_column("config_name")
            ],
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig_obj.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_obj.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_obj.update_yaxes(matches="y", row=row, col=1)
fig_obj.update_xaxes(
    title_text=f"Configuration, ordered by rank on {order_label}",
    tickangle=-45,
    row=len(panel_labels),
    col=1,
)
fig_obj.update_layout(
    title="What the fit is asked to minimize separates the grid; leaf count does not",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
)
show_plotly_with_alt(
    fig_obj,
    "Bar charts of mean validation information coefficient at the final boosting iteration, one "
    "panel per label on one shared vertical scale, bars coloured by loss function and held in "
    "the "
    "primary target's ranking order in every panel. In both regression panels the gold and copper "
    "bars group together above the navy ones rather than interleaving, and within each colour "
    "group the bars are of similar height across the five leaf counts. Each panel carries a "
    "dashed zero line.",
)

# %% [markdown]
# <a id="which-of-the-two-axes-moved-the-result"></a>
#
# ### 两个维度中哪个改变了结果
#
# 下方两个数据框以计算方式给出图表所表达的结论，而不是从图上读取；它们并列展示，因为需要相互对照解读。
#
# `by_objective` 按目标列出每种优化目标覆盖的范围，以及各组是否重叠。完全分离比均值存在差异更有力，而图表看起来显示的正是完全分离。
#
# `checkpoint_vs_grid` 将某个配置在自身十个检查点间的 IC 范围，与训练长度固定时该目标整个参数网格的 IC 跨度相比较。这个数值决定了选择停止点是否值得谨慎决策，还是会被噪声左右。两者都在单个目标内部计算，因为将单次运行内的范围与跨目标的跨度比较，会把不同对象混在一起。

# %% tags=["results"]
by_objective = (
    final.with_columns(
        objective=pl.col("config_name").map_elements(objective_of, return_dtype=pl.Utf8)
    )
    .group_by("label", "objective")
    .agg(
        configurations=pl.len(),
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_median=pl.col("ic_mean").median(),
    )
    .sort(["label", "ic_median"], descending=[False, True])
)
spread = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
        ic_final=pl.col("ic_mean").filter(pl.col("checkpoint_value") == final_iteration).first(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .sort("checkpoint_range", descending=True)
)
checkpoint_vs_grid = (
    spread.group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        final.group_by("label").agg(
            across_configurations=pl.col("ic_mean").max() - pl.col("ic_mean").min()
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range") > pl.col("across_configurations")
    )
    .sort("label")
)
print(f"compared at {final_iteration} boosting iterations")
display(by_objective)
checkpoint_vs_grid

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得关注的现象
#
# **优化目标决定结果，`by_objective` 则显示组间是否完全分离。** 先看该数据框，再看排名：稳健损失与平方误差完全分离，比均值有差距更有力；对某个目标而言，这种完全分离要么成立，要么不成立。这正是 [`05_linear`](05_linear.ipynb) 在拟合任何模型前，根据该标签的分布形状作出的预测；而这里是对该预测的受控检验——网格中各配置的特征、折和评分月份都相同，IC 所依据的结果在所有情形下都是同一连续收益，只有拟合所要最小化的目标不同。
#
# **同时拟合两个收益目标，使这成为受控检验，而非个别观察。** `fwd_ret_1m_win` 是对 `fwd_ret_1m` 的每月横截面尾部进行裁剪后的版本。因此，若尾部正是惩罚平方误差拟合的因素，裁剪尾部就应提升平方误差组的结果，并使稳健损失组保持原位。这是对 `by_objective` 中两行结果方向的预测，也只有在同一次运行拟合两个目标时才能作出。
#
# **关键在于是否采用稳健损失，而非采用哪一种稳健损失。** 绝对误差与 Huber 的配置彼此交错；该组内部的跨度相较于它与平方误差之间的距离很小。Huber 的设计是在数据表现良好时采用二次形式、表现不佳时采用线性形式；对于这个重尾目标，几乎所有重要观测都落在它已经转为绝对误差的区域。因此，值得仔细决定的是是否允许极端值影响拟合方向。
#
# **损失函数的重要性远高于模型容量。** 在任一组内，将叶节点数从 7 提高到 63 对 IC 的影响都只占改变优化目标所带来影响的一小部分。就这组数据而言，文献中投入最多调优精力的参数，其重要性比通常保留默认值的参数低一个数量级。
#
# **学习曲线说明了原因，也让这一机制显现出来。** 稳健损失配置很早就达到当前水平，之后保持平缓；平方误差配置则从较低处开始并持续上升，`climbing` 数据框统计训练停止时仍处于最高点的配置数。平方误差按误差平方对观测加权，因此早期树的拟合工作会集中在收益倍增的公司上；秩相关对此并不敏感，模型只能缓慢地、作为副产物积累排序信息。绝对误差按误差大小对观测加权，能立即得到排序。若某配置到最后一个检查点仍在上升，就说明它在声明的训练长度内尚未收敛，因此其最终数值只是该优化目标最终可能达到水平的下界。
#
# **检查点影响有多大取决于数据，并非普遍规律。** 查看 `checkpoint_dominates`：若单次运行内 IC 范围的中位数超过整个网格的跨度，领先配置的名次就取决于训练运行恰好停在哪里。在本案例中，优化目标造成的差距足够大，因此停止点几乎不改变结论；这与同一参数网格在目标之间没有明显分离时呈现的情况相反。两种情况都不是普遍规律，因此检查点会作为配置的一部分登记，而不会被解析掉。
#
# **这些结果本身不能用于策略筛选。** IC 衡量预测能否正确排列公司，而不衡量按该排序交易的策略扣除成本和换手影响后是否赚钱。个股月度横截面中，排名优势与可交易优势也最容易分化，因为收益最难预测的公司往往规模较小、流动性较差。筛选依据刚刚发布的总体上计算的验证集回测 Sharpe，并在 [`11_backtest`](11_backtest.ipynb) 中进行；检查点也是筛选内容的一部分。
#
# **已知局限。** IC 是月度秩相关的平均值，没有调整序列相关性，因此它是诊断指标，而非检验；它也没有给出用于判断绝对误差与 Huber 是否彼此不同的区间。上文的解读认为两者没有差异，依据是组内跨度大小，而非统计检验。参数网格在固定学习率和训练长度下改变模型容量与损失函数；学习曲线说明了为何训练长度这一项也很重要。此外，案例研究推进到本笔记本时，所有数值都来自已经反复查看过的验证折。

# %% [markdown]
# **接下来**：[`07_tabular_dl`](07_tabular_dl.ipynb) 会针对为表格数据构建的神经网络提出同一问题。它也会优化一个损失函数，而损失函数的选择方式与本笔记本相同；因此值得关注的是，优化目标是否也会因这里所示的同一原因而影响结果。
