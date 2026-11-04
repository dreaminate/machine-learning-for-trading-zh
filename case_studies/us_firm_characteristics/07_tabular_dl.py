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
# <a id="firm-characteristics-a-neural-network-under-the-objective-that-already-failed"></a>
#
# # 公司特征：在先前已失效的优化目标下训练神经网络
#
# [`06_gbm`](06_gbm.ipynb) 在固定目标下改变了损失函数，并发现拟合所要最小化的目标会拉开参数网格，而模型容量几乎不会改变结果。本笔记本将为表格数据设计的神经网络用于相同目标、相同特征和相同折，但无法重复那项实验：共享的 TabM 运行器对回归目标最小化**平方误差**，对分类目标最小化交叉熵，而这两项都不是菜单声明的比较维度。三个配置仅在模型容量上不同。
#
# 因此，本笔记本可以进行的是另一种比较：固定在 `06_gbm` 判定为不匹配的损失函数上，改变以下因素：
#
# - **模型容量**：三个预设同时提高隐藏层宽度和集成成员数——`tabm_s` 为 64 个单元、4 个成员，`tabm_m` 为 128 个单元、8 个成员，`tabm_l` 为 256 个单元、16 个成员；
# - **训练量**：每个配置都会在声明的各个 epoch 检查点发布预测集，而不只在训练结束时发布；
# - **预测目标**：一次运行会拟合全部三个已声明标签——`fwd_ret_1m`、其缩尾版本 `fwd_ret_1m_win`，以及分类版本 `fwd_class_1m`。交叉熵目标完全不关心尾部收益的大小。
#
# **TabM 是什么。** 传统深度集成会训练多个独立网络再取其平均，因此需要多套网络。TabM 保留一个共享主干，并为每个集成成员配置一个小型适配器——一个学习得到的缩放向量，作用于主干输出而非主干内部，因此每个成员只需一行参数，而不需一个矩阵。每个成员也有自己的输出头。所有成员在一次前向传播中共同训练，仅通过这些向量彼此分化；对成员取平均会抵消各自缩放造成的相互独立误差部分。`n_members` 表示适配器数量，与隐藏层宽度一起构成区分这三个预设的维度。
#
# **学习目标**
#
# - 解读一个由运行器固定优化目标、而非由菜单声明目标的容量网格。
# - 将 epoch 检查点视为配置身份的一部分，而不是依据验证指标选出某个轮次后将其折叠掉。
# - 了解非线性模型从月度横截面中提取了线性网格未能提取的信息。
#
# **教材对应**：第 12 章第 12.3 节（表格数据的深度学习替代方法）。第 6 章第 6.7 节（搜索核算与运行记录）介绍本笔记本写入的运行日志。
#
# **前置材料**：[`03_financial_features`](03_financial_features.ipynb)、[`04_evaluation`](04_evaluation.ipynb)、[`05_linear`](05_linear.ipynb)、[`06_gbm`](06_gbm.ipynb)。
#
# **输出产物**：每个配置和标签各有一条训练运行记录；每个配置、标签和 epoch 检查点各有一组完整的验证集预测。它们保存在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并按具名总体归组。[`11_backtest`](11_backtest.ipynb) 读取该总体，并依据验证集回测 Sharpe 进行筛选。**筛选在那本笔记本中进行，而不是在这里**，且检查点也是筛选内容的一部分。

# %%
"""在滚动前推折上拟合已声明的公司特征 TabM 模型总体。"""

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

from case_studies.research import (
    SUPERSEDES_LIVE,
    declared_labels,
    load_model_configs,
    model_requests,
    narrows_declared_catalog,
    open_study,
    plan_models,
    planned_model_plan,
    primary_label,
    run_model_population,
    supersedes_for_run,
)
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
# 本次运行意在延续以该总体名称发布的版本链；这里不引用注册表每次发布都会更新的哈希。`supersedes_for_run` 会解析该哈希，并在首次运行、读者新克隆或预览运行时不提供它。
SUPERSEDES_POPULATION: str = SUPERSEDES_LIVE
# 拟合所用设备。留空表示使用 config/setup.yaml 中声明的设备。
DEVICE: str = ""

# %%
study = open_study(
    "us_firm_characteristics", execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None
)

# %% [markdown]
# <a id="1-which-labels-which-models-and-on-what-hardware"></a>
#
# ## 1. 选择哪些标签、哪些模型和硬件
#
# 本次运行会拟合训练菜单中声明了 `tabular_dl:` 的每个标签；此处三个标签都作了声明。`fwd_ret_1m` 是主标签，表示决策日期后一个月的总收益；`fwd_ret_1m_win` 是按各月横截面自身尾部裁剪后的同一收益；`fwd_class_1m` 则将该收益转换为类别。每个标签都在 `config/training/{label}.yaml` 中拥有自己的菜单。

# %%
declared_labels(study, "tabular_dl")

# %% [markdown]
# 三个预设位于 `case_studies/config/tabm/` 中，在固定 dropout、固定批量大小和固定 epoch 预算下，同时提高隐藏层宽度和集成成员数。固定训练长度使该网格比较的是模型容量，而非容量和训练时长；下方的检查点维度则用于单独考察训练时长。

# %%
configs = load_model_configs(
    study,
    "tabular_dl",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or None,
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 都会缩小拟合范围，因此缩小后的运行所声明的成员集合与标准总体不同。总体写入后不可更改，所以这类运行必须使用自己的名称发布：否则，在新工作区中会以标准名称登记为不完整快照；若完整总体已存在，注册表就会拒绝该运行。这里比较的是 `(label, config_name)` 键对，而非行数，因为子集的行数可能与标准总体相同、成员却不同。

# %%
if narrows_declared_catalog(study, "tabular_dl", configs) and not POPULATION_NAME:
    raise ValueError(
        f"this run fits {configs.height} of the declared label-configuration pairs, so it cannot "
        "publish the canonical population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# `config/setup.yaml` 的 `modeling.tabular_dl` 项声明了两个执行设置；它们属于训练身份本身，而不是附加在身份旁的来源信息。网络的计算取决于运行设备和用于归约批次的主机线程数，因此同一配置在 CUDA 和 CPU 上得到的结果属于不同计算，哈希也不同。运行器会在机器缺少指定设备时拒绝运行，而不会回退到另一设备：若静默替换设备，就会在声明未变的情况下发布按不同方式计算的结果。没有 NVIDIA 显卡的读者可以传入 `DEVICE="cpu"`，并获得自己的身份；这才是如实记录，而不是强行匹配。由于这些身份不属于已声明的总体，同样适用上述规则：使用任何不同于声明设备的设备运行，都必须通过自己的 `POPULATION_NAME` 发布。

# %%
setup = yaml.safe_load(
    (get_case_study_dir("us_firm_characteristics") / "config" / "setup.yaml").read_text()
)
execution_settings = setup["modeling"]["tabular_dl"]
PUBLISHED_DEVICE = str(execution_settings["device"])
device = DEVICE or PUBLISHED_DEVICE

if device != PUBLISHED_DEVICE and not POPULATION_NAME:
    raise ValueError(
        f"this run fits on device {device!r} rather than the declared {PUBLISHED_DEVICE!r}, so "
        "it cannot publish the canonical population; pass POPULATION_NAME to give it its own"
    )

overrides = {
    "device": device,
    "num_threads": int(execution_settings["num_threads"]),
}
overrides

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 计划阶段会读取标签和特征文件，根据 `config/setup.yaml` 中的滚动前推参数计算折边界，确定每次拟合必须预测的准确行集，并推导所有训练和预测身份；此时既不拟合模型，也不会同时为每个配置保留准备好的数据面板。读取同一标签的配置会共用该标签的一份物化数据，因此每个标签只加载一次面板，而非每个配置加载一次。
#
# 计划中需核对四项内容：
#
# - **同一标签各行的 `feature_count` 和 `eligible_rows` 一致。** 若某行不同，就意味着该配置使用了与其他配置不同的样本进行测量。
# - **各处的 `folds` 相同**，且等于 [`04_evaluation`](04_evaluation.ipynb) 建立的滚动前推拆分数量。
# - **`validation_start` 和 `validation_end` 界定开发样本**，其中不能出现留出期末尾数据。
# - **`checkpoints` 表示每个配置将在哪些训练状态下发布预测。** 它由预设中的 epoch 预算和检查点间隔决定；将检查点数乘以行数，就得到本笔记本将要创建的候选模型数。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides=overrides,
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="07_tabular_dl",
)
plan = plan_models(study, requests=requests)

planned_model_plan(plan).select(
    "label",
    "config_name",
    "task",
    "feature_count",
    "eligible_rows",
    "folds",
    "checkpoints",
    "validation_start",
    "validation_end",
)

# %% [markdown]
# 计划阶段也能看出总体是否不完整。若运行拟合的标签—配置键对少于菜单声明的数量，它仍会打印 IC 表并登记已有行，却不会报告缺口。将计划成员与上方加载的表格比较，可在拟合开始前发现这一问题。

# %%
planned_pairs = {(member.label, member.config_name) for member in plan.members}
requested_pairs = set(zip(configs["label"], configs["config_name"], strict=True))
if planned_pairs != requested_pairs:
    raise RuntimeError(
        "the plan does not match the loaded TabM menu; "
        f"missing {sorted(requested_pairs - planned_pairs)}, "
        f"unexpected {sorted(planned_pairs - requested_pairs)}"
    )
print(f"{len(requested_pairs)} label-configuration pairs")
print(f"{len(plan.expected_training_hashes)} training identities")
print(f"{len(plan.expected_prediction_hashes)} validation prediction sets")

# %% [markdown]
# <a id="3-fitting-the-population"></a>
#
# ## 3. 拟合总体
#
# `run_model_population` 会运行每个已计划请求。对于每个请求，它会依次遍历各折，并在每折中：
#
# 1. 取出该折训练窗口内的行；
# 2. 在这些行上拟合中位数填补器和标准化器，并将其应用于该折的验证行——神经网络需要完整且尺度可比的设计矩阵，不同于 [`06_gbm`](06_gbm.ipynb) 中的树模型，后者会将缺失值路由到自身分支；
# 3. 按声明的 epoch 数训练共享主干和每个成员的适配器，并在训练过程中于各检查点保存拟合状态；
# 4. 根据每个已保存状态预测该折的验证行。
#
# 第 4 步使一次拟合能够产生多个结果。每个检查点对应的各折预测会拼接成覆盖整个验证期的一个序列；每个序列都会成为独立登记的预测集，并拥有自己的身份。这里不会从中进行选择。
#
# **本笔记本传入计划，而非已解析请求；这决定了拟合顺序。** `run_model_population` 有两条执行路径。传入计划会将仍未解析的请求交给 TabM 批量运行器；该运行器把读取同一标签的配置分组，并为它们共同准备该标签的折。若传入已解析请求，则一次拟合一个配置，每个配置自行准备各折——[`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 采用的正是这种方式，并在各自笔记本中说明了原因。
#
# 这种取舍体现在上方计划表能否显示的内容上。若先解析请求，就能增加 `eligible_entities`，但这需要实际的资格键；计划阶段只根据规格推导相同的身份，无法计算该值。为 9 个配置分别保留 9 份这么大的已准备面板，代价并不划算；而 `eligible_rows` 会随股票池变化，因此仍可用它完成原本由该列承担的检查。
#
# **该调用发布的是一个总体**：一个有名称且不可变的预测集列表，列出它将生成的结果，并在首次拟合前写下。此后每个成员都必须存在且完整，这样下游比较才有明确定义。

# %%
population_name = POPULATION_NAME or "us_firm_characteristics-tabular_dl-validation-v1"
# 声明的替代哈希只有在此名称已有一个版本时才有意义。预览运行、读者首次在空的 `run_log/` 上执行标准运行，以及使用调用方自定 `POPULATION_NAME` 的运行，都不应传入该哈希；若仍传入，`OfficialPopulation.create` 会拒绝创建。解析逻辑位于共享代码中，因此笔记本无需按执行等级分支处理。
supersedes = supersedes_for_run(
    study,
    population_name=population_name,
    declared=SUPERSEDES_POPULATION,
    execution_tier=EXECUTION_TIER,
)
execution, population = run_model_population(
    study, plan, population_name=population_name, supersedes=supersedes
)

# 运行器的不同执行路径记录的诊断信息并不完全相同，因此只有每次运行都记录了折统计，才会打印下方的拆分。TabM 运行若准备了折，就会携带 `fitted_folds` 和 `reused_folds`；若整项配置从注册表读取，则只记录 `reused`，不记录折列表，因为它没有准备折，也就没有折数可统计。再次运行时，所有配置都会以后一种方式读取，因此此处会打印后备提示行，而不是 [`05_linear`](05_linear.ipynb) 和 [`06_gbm`](06_gbm.ipynb) 打印的拆分。注册表命中时索引这些键会引发 `KeyError`；默认设为零更糟，因为这会报告每一折都从注册表读取，与“未记录”正相反，而且读者无法将这个数值与实际测量区分开。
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
# configs = load_model_configs(study, "tabular_dl", labels=["fwd_ret_1m"], config_names=["tabm_s"])
# requests = model_requests(study, configs, overrides={"device": "cpu", "num_threads": 8})
# plan = plan_models(study, requests=requests)
# execution, population = run_model_population(study, plan, population_name="my-tabm-v1")
# ```
#
# `CONFIG_NAMES` 用于拟合菜单声明模型的子集。要添加新模型，请在 `case_studies/config/tabm/tabm_xl.yaml` 中添加预设，并将 `tabm_xl` 列入标签菜单的 `tabular_dl:` 项下。编辑已有预设会改变配置身份，因此结果会登记为旧记录旁边的新行，而非替换旧记录；`n_epochs` 和 `checkpoint_interval` 也包括在内，它们与模型架构同样决定检查点分布。
# 其余内容见 [`RUN_LOG.md`](../RUN_LOG.md#running-your-own-configurations)。

# %% [markdown]
# <a id="4-what-came-out"></a>
#
# ## 4. 运行结果
#
# 每个标签、配置和 epoch 检查点各对应一行。`ic_mean` 是**信息系数**：在每个验证月，分别按模型预测和随后实现的收益为公司排序，计算两个排名的相关性，再对验证期内的月度相关系数取平均。
#
# **下方所有计数和汇总都以 `(label, config_name)` 为键，而不只使用配置名称。** 三个标签都声明了这三个预设，因此若仅按名称分组，就会对一个配置在不同目标上的结果求平均，并将各自的学习曲线拼接成一条线。
#
# 发布的目录会与拟合前计划的总体核对，而不是只检查自身行数；否则，运行若丢失一个成员，只会报告一张较短的表，不会提示其他信息。

# %% tags=["results"]
catalog = execution.catalog_rows.select(
    "config_name",
    "label",
    "task",
    "complete",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean",
    "ic_std",
    "ic_n_days",
    "auc_mean_daily",
    "direction_label",
    "n_folds",
    "training_hash",
    "prediction_hash",
).sort(["label", "config_name", "checkpoint_value"])

if set(catalog.get_column("prediction_hash")) != set(plan.expected_prediction_hashes):
    raise RuntimeError("the published catalog differs from the population planned before fitting")
if catalog.filter(~pl.col("complete")).height:
    raise RuntimeError("a partial TabM checkpoint cannot pass to backtesting")
if catalog.select("label", "config_name", "checkpoint_value").n_unique() != catalog.height:
    raise RuntimeError("each label, configuration and checkpoint must identify one prediction set")
if catalog.get_column("checkpoint_value").null_count():
    raise RuntimeError("every TabM prediction must name the epoch it was taken at")

catalog = catalog.with_columns(
    full_coverage=pl.col("ic_n_days") == pl.col("ic_n_days").max().over("label")
)

primary = primary_label(study)
present = sorted(set(catalog.get_column("label")))
# 主标签若参与拟合，就排在首位。若子集运行将其排除，面板会按实际拟合的标签排序，而不会按一个不存在的标签排序。
panel_labels = [label for label in [primary] if label in present] + [
    label for label in present if label != primary
]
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
# <a id="the-same-three-presets-on-each-target"></a>
#
# ### 三个相同预设分别用于各目标
#
# 所有配置使用相同特征和相同折，且三个标签都声明了相同的三个预设，因此这些行之间只有预测目标发生变化；分类目标还会使用运行器为其指定的不同损失函数。
#
# 三个标签都定义了 `ic_mean`，因此可放在同一坐标轴比较。`auc_monthly` 也可用于比较，`auc_scored_against` 则说明评分采用了哪个目标：`fwd_class_1m` 以自身标签评分，但该列为空；`fwd_ret_1m` 没有自己的类别，因此作为排序信号，与同一前瞻月份中声明的方向兄弟标签 `fwd_class_1m` 比较。因此，这两行在这一指标上可比。`fwd_ret_1m_win` 没有声明兄弟标签，也没有 AUC；此处空值表示未计算，而非零。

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
# <a id="what-more-training-does"></a>
#
# ### 增加训练量的作用
#
# 每条线都在相应目标的面板内，追踪某个配置随着 epoch 增加而变化的样本外 IC。这正是设置检查点维度所要生成的图；需要关注的是每条线在哪个位置达到最高点。
#
# 曲线上升后趋于平缓，表示模型已学到其能够学到的内容。若曲线到最后一个检查点仍在上升，则表示它在声明的训练长度内尚未收敛，最终数值是下界，而非稳定水平。第三种情况是曲线较早达到峰值后又下降，这正是该优化目标可能导致的现象：平方误差会在后续 epoch 中持续将拟合资源用于收益绝对值最大的公司，而秩相关只把其中每家公司计作数千个观测中的一个。

# %%
curves = catalog.filter("full_coverage").sort("label", "config_name", "checkpoint_value")
capacities = {
    "tabm_s": COLORS["blue"],
    "tabm_m": COLORS["amber"],
    "tabm_l": COLORS["copper"],
}


def capacity_color(name: str) -> str:
    """返回已声明预设对应的颜色；若调色板未包含该名称，则拒绝使用。

    若采用默认颜色，未列入的预设就会使用其他预设的颜色绘制，而图例又声称颜色表示模型容量；这正是图表所要表达的唯一含义。
    """
    try:
        return capacities[name]
    except KeyError as error:
        raise ValueError(f"{name!r} is not a declared TabM preset: {sorted(capacities)}") from error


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
drawn: set[str] = set()
for row, label in enumerate(panel_labels, start=1):
    panel = curves.filter(pl.col("label") == label)
    for config_name in panel.get_column("config_name").unique(maintain_order=True):
        series = panel.filter(pl.col("config_name") == config_name).sort("checkpoint_value")
        fig_curves.add_trace(
            go.Scatter(
                x=series.get_column("checkpoint_value").to_list(),
                y=series.get_column("ic_mean").to_list(),
                mode="lines+markers",
                name=config_name,
                legendgroup=config_name,
                showlegend=config_name not in drawn,
                line=dict(color=capacity_color(config_name), width=1.5),
                marker=dict(size=5),
            ),
            row=row,
            col=1,
        )
        drawn.add(config_name)
    fig_curves.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_curves.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_curves.update_yaxes(matches="y", row=row, col=1)
fig_curves.update_xaxes(title_text="Training epochs completed", row=len(panel_labels), col=1)
fig_curves.update_layout(
    title="Every capacity setting peaks at its earliest checkpoint",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    legend=dict(title_text="Capacity preset"),
)
# 曲线峰值所在位置是数据框中的事实，因此替代文本会统计这一点，而不预先断言下次运行未必重现的形状。
peaks = (
    curves.group_by("label", "config_name")
    .agg(
        peak_checkpoint=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        peaks_at_the_start=pl.col("peak_checkpoint") == pl.col("first_checkpoint"),
        peaks_at_the_end=pl.col("peak_checkpoint") == pl.col("last_checkpoint"),
    )
)
peak_text = "; ".join(
    f"{row['label']}: {row['at_start']} of {row['total']} at the first checkpoint and "
    f"{row['at_end']} at the last"
    for row in peaks.group_by("label")
    .agg(
        total=pl.len(),
        at_start=pl.col("peaks_at_the_start").sum(),
        at_end=pl.col("peaks_at_the_end").sum(),
    )
    .sort("label")
    .iter_rows(named=True)
)
show_plotly_with_alt(
    fig_curves,
    "Line charts of mean validation information coefficient against the number of training epochs "
    "completed, one line per capacity preset - dark navy for tabm_s, gold for tabm_m, copper for "
    "tabm_l - with a marker at each declared epoch checkpoint. One panel per label on one shared "
    "pair of axes, each with a dashed zero line. Counted from the frame, the configurations whose "
    f"highest point is their first checkpoint against their last are {peak_text}.",
)

# %% [markdown]
# <a id="whether-capacity-is-what-separates-them"></a>
#
# ### 拉开差距的是模型容量吗
#
# 下图从两个端点分别去掉检查点维度。每对柱形中的左柱表示配置在第一个检查点的 IC，右柱表示其在最后一个检查点的 IC，因此所有配置都在相同的两种训练量下比较；两柱之间的差距就是后续 epoch 带来的变化。若事后挑选停止点来比较模型容量，就会让三个配置对应三个不同的训练长度。

# %%
edges = (
    curves.group_by("label", "config_name")
    .agg(
        first_ic=pl.col("ic_mean").sort_by("checkpoint_value").first(),
        last_ic=pl.col("ic_mean").sort_by("checkpoint_value").last(),
        first_checkpoint=pl.col("checkpoint_value").min(),
        last_checkpoint=pl.col("checkpoint_value").max(),
    )
    .sort("label", "config_name")
)
first_epoch = int(edges.get_column("first_checkpoint").max())
last_epoch = int(edges.get_column("last_checkpoint").max())

fig_capacity = make_subplots(
    rows=len(panel_labels),
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=[
        f"{label} ({'primary' if label == primary else 'variant'})" for label in panel_labels
    ],
)
for row, label in enumerate(panel_labels, start=1):
    panel = edges.filter(pl.col("label") == label)
    order = [name for name in capacities if name in set(panel.get_column("config_name"))]
    panel = panel.with_columns(
        rank=pl.col("config_name").replace_strict(
            {name: index for index, name in enumerate(order)}, return_dtype=pl.Int32
        )
    ).sort("rank")
    for column, color, legend in (
        ("first_ic", COLORS["blue"], f"after {first_epoch} epochs"),
        ("last_ic", COLORS["neutral"], f"after {last_epoch} epochs"),
    ):
        fig_capacity.add_trace(
            go.Bar(
                x=panel.get_column("config_name").to_list(),
                y=panel.get_column(column).to_list(),
                marker_color=color,
                name=legend,
                legendgroup=legend,
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )
    fig_capacity.add_hline(
        y=0, line_width=1, line_dash="dash", line_color=COLORS["neutral"], row=row, col=1
    )
    fig_capacity.update_yaxes(title_text="Mean IC (validation)", row=row, col=1)
    if row > 1:
        fig_capacity.update_yaxes(matches="y", row=row, col=1)
fig_capacity.update_xaxes(
    title_text="Capacity preset, smallest first", row=len(panel_labels), col=1
)
fig_capacity.update_layout(
    title="Which axis moves the result depends on the target",
    height=280 * len(panel_labels),
    width=1000,
    margin=dict(t=90),
    barmode="group",
    legend=dict(title_text="Checkpoint"),
)
# 该图用于比较每对柱形之间的差距是否大于不同预设之间的差距；这一结果因标签而异，因此替代文本会读取实际结果，而不对三个标签一概而论。
within = (
    edges.with_columns(pair_gap=(pl.col("first_ic") - pl.col("last_ic")).abs())
    .group_by("label")
    .agg(
        median_pair_gap=pl.col("pair_gap").median(),
        across_presets=pl.col("last_ic").max() - pl.col("last_ic").min(),
    )
    .sort("label")
)
gap_text = "; ".join(
    f"{row['label']}: {'wider' if row['median_pair_gap'] > row['across_presets'] else 'narrower'}"
    for row in within.iter_rows(named=True)
)
show_plotly_with_alt(
    fig_capacity,
    "Grouped bar charts of mean validation information coefficient, one pair of bars per capacity "
    f"preset: dark navy for the first checkpoint at {first_epoch} epochs and neutral grey for the "
    f"last at {last_epoch}. One panel per label on one shared vertical scale, presets ordered "
    "smallest to largest, each panel carrying a dashed zero line. Counted from the frame, the "
    "median across presets of the gap between a preset's two bars, set against the spread across "
    f"presets at the last checkpoint, is {gap_text}. It is a median, so a single preset can run "
    "against the label's direction.",
)

# %% [markdown]
# 下方数据框以计算方式给出两张图所表达的结论，而不是从图上读取。对于每个目标，它将检查点在单个配置内覆盖的范围，与固定训练量下容量在整个参数网格中覆盖的范围相比较。两者都在单个目标内部计算，因为将单次运行内的范围与跨目标的跨度比较，会把不同对象混在一起。

# %% tags=["results"]
checkpoint_vs_capacity = (
    curves.group_by("label", "config_name")
    .agg(
        ic_min=pl.col("ic_mean").min(),
        ic_max=pl.col("ic_mean").max(),
    )
    .with_columns(checkpoint_range=pl.col("ic_max") - pl.col("ic_min"))
    .group_by("label")
    .agg(median_checkpoint_range=pl.col("checkpoint_range").median())
    .join(
        edges.group_by("label").agg(
            across_capacity_first=pl.col("first_ic").max() - pl.col("first_ic").min(),
            across_capacity_last=pl.col("last_ic").max() - pl.col("last_ic").min(),
        ),
        on="label",
    )
    .with_columns(
        checkpoint_dominates=pl.col("median_checkpoint_range")
        > pl.max_horizontal("across_capacity_first", "across_capacity_last")
    )
    .sort("label")
)
print(f"capacity compared at {first_epoch} and at {last_epoch} epochs")
checkpoint_vs_capacity

# %% [markdown]
# <a id="5-what-to-notice"></a>
#
# ## 5. 值得关注的现象
#
# **此处固定的优化目标，正是 [`06_gbm`](06_gbm.ipynb) 判定为不匹配的那个。** 共享运行器对回归目标最小化平方误差，菜单没有提供其他选项。这是实现方式的属性，而不是对 TabM 的发现：可以替换按误差平方对观测加权的损失函数；本笔记本没有这样做，是因为那会改变教材发布的 TabM 总体。解读学习曲线时要记住这一点——它们展示的是一种优化目标在三种模型容量下的表现，而非该架构的一般表现。
#
# **检查点让训练长度的影响显现出来，因此它会被登记，而不会被解析掉。** 单个训练结束数值无法区分已收敛的配置与较早达到峰值后又下降的配置；`checkpoint_vs_capacity` 则显示对每个目标而言，两个维度中哪一个对结果影响更大。若检查点范围超过容量跨度，那么在事后选定的停止点比较三个预设，报告的就会是各次训练恰好停在哪里，而非模型容量带来了什么。
#
# **两个回归目标是对同一诊断的受控检验。** `fwd_ret_1m_win` 是对 `fwd_ret_1m` 的每月横截面尾部进行裁剪后的版本。若正是极端值使平方误差拟合偏离排序，那么裁剪极端值后，曲线形状应发生变化，而不只是整体平移；这是对同一张图中两个面板变化方向的预测，也只有在同一次运行拟合两个目标时才能作出。
#
# **分类目标采用完全不同的优化目标。** 对 `fwd_class_1m` 使用交叉熵，只关心收益落在分类阈值的哪一侧，而不关心收益有多大。`by_label` 通过其离散化前的连续收益，将它放到与另外两个标签相同的 IC 轴上；又通过它声明的方向兄弟标签，将它放到与 `fwd_ret_1m` 相同的 AUC 轴上。
#
# **这些结果本身不能用于策略筛选。** IC 衡量预测能否正确排列公司，而不衡量按该排序交易的策略扣除成本和换手影响后是否赚钱；因此，每个配置的所有检查点都会保留在已发布总体中。策略筛选依据 [`11_backtest`](11_backtest.ipynb) 中的验证集回测 Sharpe，检查点也是筛选内容的一部分。
#
# **已知局限。** IC 是月度秩相关的平均值，没有调整序列相关性，因此它是诊断指标，而非检验；它也没有给出用于判断两个预设是否存在差异的区间。该网格在 dropout、学习率计划和 epoch 预算固定时改变模型容量，因此不能说明经过调优的网络会有何表现；曲线则能显示这些固定设置中 epoch 预算的影响。每折预处理时会用训练折的中位数填补缺失特征值，而这是一个从未实际观测到的数值；[`06_gbm`](06_gbm.ipynb) 中的树模型不需要这种填补。此外，案例研究进行到本笔记本时，所有数值都来自已经反复查看过的验证折。

# %% [markdown]
# **接下来**：[`08_latent_factors`](08_latent_factors.ipynb) 不再直接预测收益，而是研究这 57 个特征描述了怎样的一小组因子，以及对这些因子的暴露是否承载了模型在直接拟合这些特征时一直试图捕捉的信号。
