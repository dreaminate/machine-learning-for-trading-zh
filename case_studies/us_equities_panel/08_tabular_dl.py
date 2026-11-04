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
# <a id="us-equities-panel-a-neural-network-on-the-same-flat-table-and-what-an-ensemble-of-them-costs"></a>
#
# # 美国股票面板：扁平表格上的神经网络及其集成成本
#
# [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 读取同一设计矩阵：每行对应一个股票-交易日，每列对应一个特征，表示中没有任何信息说明这些行按时间排列。两者的区别在于表达能力。惩罚线性模型为每个特征分配一个系数；若多个列携带近似相同的信息，它可以把权重分散到这些列上。树集成则能表达交互——在一个特征定义的区域内，再依据另一个特征作条件判断——但它通过每次分裂选取一列来实现；面对近似重复的列时，选中哪一列往往近乎任意。
#
# 在同一张表格上拟合神经网络，是第三种方案。网络第一层对所有特征作加权求和，因此和线性模型一样，它不必在相关特征列之间作选择；加权求和之后的非线性层则能将这些结果组合成线性模型无法表达的交互。此处拟合神经网络的理由正是这一点，而非笼统偏好神经网络：前两个笔记本中相互牵制的两项特性，在这种架构中未必彼此冲突。
#
# **TabM 是一种集成模型，而集成正是其重点。** 对多个独立初始化的网络取平均，是让神经网络拟合更稳定的常见办法；通常的代价是要训练多个网络。TabM 只需训练一个大部分共享的网络。所有成员共用一个两层网络——**骨干网络**。每个成员各自保留两个小组件：一个向量，为每个隐藏单元提供一个数值，逐元素缩放骨干网络的输出；以及一个将缩放后的输出映射为预测值的最终线性层。成员的预测值再取平均。因此，每个成员独有的只有一个向量和一个输出层，而共享骨干网络的宽度与隐藏层规模相当；这就是增加成员数时，模型规模远慢于分别训练同样数量网络的原因。
#
# **三个已声明配置同时调整两个参数。** `tabm_s`、`tabm_m` 和 `tabm_l` 分别将隐藏层宽度 64、128、256 与成员数 4、8、16 配对。因此，此网格是容量梯度，而非将宽度与集成规模分开的实验：两个档位之间的差异不能单独归因于其中任一参数。
#
# **与提升模型类似，神经网络在每个训练轮次都有有意义的状态；线性模型则没有。** 一个**训练轮次**是对训练行遍历一遍。本笔记本中的每个配置训练 200 轮，每 25 轮保存一次权重，因此会产生八个可评分模型，而不是一个；每个模型都会以独立身份登记。下游需要计数的是配置数乘以检查点数，即 3 × 8，而不是 3。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明共享权重集成模型的成员之间共享什么、各自保留什么，以及为什么训练 *k* 个成员的成本远低于训练 *k* 个独立网络。
# - 从已声明的配置中读取训练轮次安排，并计算每个配置会发布多少个可评分模型。
# - 说明为何宽度与成员数同步变化的网格无法将结果差异归因于其中任一参数，以及若要区分二者必须固定什么。
# - 识别模型是否会在某个交易日对所有股票给出近乎相同的预测、为何该日不贡献排序指标，以及一次运行为何可能已登记为完整却一个日期都没有评分。
# - 指出本案例研究实际上在哪个环节选择配置和停止点，并说明为何不是本笔记本。
#
# **教材对应内容**：第 12 章第 12.3 节（深度学习替代方案）。第 6 章第 6.7 节（搜索记账与运行日志）介绍本笔记本写出的运行日志。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵， [`05_evaluation`](05_evaluation.ipynb) 已确定走步式折，且 [`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合本模型用于比较的两个总体。
#
# **写出内容**：每个配置写出一条训练运行，并为每个配置、标签和轮次检查点写出一套完整的验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名总体。[`15_model_analysis`](15_model_analysis.ipynb) 会将该总体与其他模型族比较；[`16_backtest`](16_backtest.ipynb) 会回测所有成员，并根据验证集回测夏普比率进行选择。**选择在该笔记本中进行，而非本笔记本。**

# %%
"""通过共享研究接口生成 TabM 的验证预测。"""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
    SUPERSEDES_LIVE,
    candidate_set_supersedes,
    open_study,
    plan_models,
    run_model_population,
    supersedes_for_run,
)
from utils.modeling import load_configs
from utils.paths import get_case_study_dir
from utils.style import FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = ""
CONFIG_NAMES = []
COMMON_OVERRIDES = {}
CONFIG_OVERRIDES = {}
DIAGNOSTIC_CONFIG_NAMES = ["tabm_s"]
POPULATION_NAME = ""
SUPERSEDES_POPULATION = SUPERSEDES_LIVE
SUPERSEDES_SETS: dict = {}
DEVICE = "cuda"
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_MAX_FOLDS = 0
PREVIEW_N_EPOCHS = 0
PREVIEW_CHECKPOINT_INTERVAL = 0

# %% [markdown]
# <a id="1-which-configurations-and-on-which-label"></a>
#
# ## 1. 选择哪些配置，以及使用哪个标签
#
# `config/training/{label}.yaml` 中的菜单列出该标签声明的 TabM 配置；每个配置名都对应 `case_studies/config/tabm/` 中保存完整参数集的预设。下表展示整个菜单，并标明本次运行选择了哪些条目。
#
# 本次运行可传入哪些设置？各设置的作用如下：
#
# - **`CONFIG_NAMES`** 为空时拟合整个已声明菜单。传入 `['tabm_s']` 这样的列表则只拟合该子集；建议先这样运行：面板规模下完整菜单需要数小时，首次运行的目的是确认流程能够正常工作。
# - **`COMMON_OVERRIDES`** 会为所有选中的配置修改模型或运行器参数；**`CONFIG_OVERRIDES`** 则修改指定配置，并优先于前者。覆盖参数会改变训练身份，因此覆盖参数的运行会在已发布记录旁登记，而不会替换原记录。
# - **`DIAGNOSTIC_CONFIG_NAMES`** 指定 [`15_model_analysis`](15_model_analysis.ipynb) 要读取原始预测值的配置。其成员数有严格上限：该比较会读取每个诊断成员的预测数据框，并在两两连接时将它们全部保留；此面板上的单个数据框就有七百多万行、约 225 MB 内存。下方冻结的集合会为此标签和模型族保留一个具名配置，即最后一个轮次检查点。
# - **`EXECUTION_TIER`** 可设为 `canonical` 或 `preview`。规范运行会在每折上对完整面板按已发布的轮次安排拟合；预览运行必须声明至少一项缩减，其结果身份会记录该缩减，因此不能与规范结果比较，也不能用于留出期决策。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

published_configs = load_configs(CASE_STUDY_ID, label, family="tabular_dl")
published_names = [str(config["config_name"]) for config in published_configs]
selected_names = list(CONFIG_NAMES) if CONFIG_NAMES else published_names
unknown_names = sorted(set(selected_names) - set(published_names))
unknown_overrides = sorted(set(CONFIG_OVERRIDES) - set(selected_names))
if unknown_names:
    raise ValueError(f"Unknown TabM configurations: {unknown_names}")
if unknown_overrides:
    raise ValueError(f"Overrides supplied for unselected configurations: {unknown_overrides}")
if len(selected_names) != len(set(selected_names)):
    raise ValueError("CONFIG_NAMES contains duplicates")
unknown_diagnostics = sorted(set(DIAGNOSTIC_CONFIG_NAMES) - set(selected_names))
if not DIAGNOSTIC_CONFIG_NAMES or unknown_diagnostics:
    raise ValueError(f"Invalid diagnostic configurations: {unknown_diagnostics}")

menu = pl.DataFrame(
    {
        "config_name": [config["config_name"] for config in published_configs],
        "library": [config["library"] for config in published_configs],
        "published_params": [str(config.get("params") or {}) for config in published_configs],
        "n_epochs": [config.get("n_epochs") for config in published_configs],
        "checkpoint_interval": [config.get("checkpoint_interval") for config in published_configs],
        "selected": [config["config_name"] in selected_names for config in published_configs],
    }
)
menu

# %% [markdown]
# 若缩小了配置范围、覆盖了参数，或改用其他设备运行，得到的预测就会不同于规范名称所代表的预测。若仍以该名称发布，就会导致同一名称在不同时点指代不同的成员集合。因此，下方守卫要求这类运行指定自己的总体名称；出于同样原因，第 6 节的冻结集合名称也不会发布给它。

# %%
is_published_population = (
    EXECUTION_TIER == "canonical"
    and selected_names == published_names
    and not COMMON_OVERRIDES
    and not CONFIG_OVERRIDES
    and DEVICE == "cuda"
)
if EXECUTION_TIER == "canonical" and not is_published_population and not POPULATION_NAME:
    raise ValueError(
        "this run narrows or overrides what the menu declares, so it cannot publish the canonical "
        "population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# 两个层级都会通过 `open_study` 解析研究对象。该函数就地读取标签和特征，只将写入重定向到其他位置，因此预览运行与规范运行评分所用的输入相同，也无法覆盖规范结果。预览运行必须指定写入工作区；规范运行则让 `WORKSPACE` 保持为空，并在案例研究自身的路径中重新生成产物。

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_MAX_FOLDS:
    preview_reductions["folds"] = list(range(int(PREVIEW_MAX_FOLDS)))
if PREVIEW_N_EPOCHS:
    preview_reductions["n_epochs"] = int(PREVIEW_N_EPOCHS)
if PREVIEW_CHECKPOINT_INTERVAL:
    preview_reductions["checkpoint_interval"] = int(PREVIEW_CHECKPOINT_INTERVAL)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# **请求**是一个已解析覆盖参数的配置与一个标签、一个执行层级的组合。规划器读取的就是请求；它不包含数据，因此在加载任何数据前就可以检查下表。

# %%
requests = []
for config_name in selected_names:
    overrides = {
        "device": DEVICE,
        **COMMON_OVERRIDES,
        **dict(CONFIG_OVERRIDES.get(config_name, {})),
    }
    requests.append(
        study.model(
            family="tabular_dl",
            label=label,
            config_name=config_name,
            overrides=overrides,
            execution_tier=EXECUTION_TIER,
            preview_reductions=preview_reductions,
            notebook="08_tabular_dl",
        )
    )
requests = tuple(requests)

request_table = pl.DataFrame(
    {
        "family": [request.family for request in requests],
        "label": [request.label for request in requests],
        "config_name": [request.config_name for request in requests],
        "overrides": [str(request.overrides) for request in requests],
        "execution_tier": [request.execution_tier.value for request in requests],
        "preview_reductions": [str(request.preview_reductions) for request in requests],
    }
)
request_table

# %% [markdown]
# <a id="3-planning-then-fitting"></a>
#
# ## 3. 先规划，再拟合
#
# **规划会在任何拟合开始前推导出所有身份标识。** 每个“配置-轮次”组合都仅依据模型声明和折边界生成训练哈希和预测哈希，并将其清单写成一个**模型总体**：一份具名且不可变的成员清单，运行必须将其中所有成员全部填满。先声明成员集合，才能确保下游比较定义明确；否则，成员不全的总体看起来会像一次规模较小的实验，而非一次失败的运行。
#
# 计划以折为外层、配置为内层遍历，因此无论声明多少个配置，同一时刻只需在内存中保留一个已准备好的折。对于有三千只股票、跨十六个十年训练窗口的面板，这决定了是能完成拟合，还是会耗尽内存。释放每个折之前，会保存其中每个声明轮次的预处理结果、权重和预测值，因此中断后可以从最近完成的折继续，而不必从头开始。

# %%
plan = plan_models(study, requests=requests)

planned_population = pl.DataFrame(
    {
        "family": [member.family for member in plan.members],
        "config_name": [member.config_name for member in plan.members],
        "checkpoint_kind": [member.checkpoint_kind for member in plan.members],
        "checkpoint_value": [member.checkpoint_value for member in plan.members],
        "training_hash": [member.training_hash for member in plan.members],
        "prediction_hash": [member.prediction_hash for member in plan.members],
    }
)
planned_population

# %% [markdown]
# `run_model_population` 接收计划，先写入模型总体，再拟合所有成员，最后检查实际产出是否与声明一致。两个执行层级共用这次调用：规范运行会登记一个不可变总体，供后续笔记本绑定；预览运行的声明会先经核验，再随其工作区一起丢弃，因此此处无需让其他笔记本按执行层级分支决定发布什么。
#
# `SUPERSEDES_POPULATION` 声明本次运行要延续以该名称发布的血缘。总体是一组预测身份；任何训练身份变化——包括预设变化和菜单变化——都会在同一名称下产生不同总体，注册表会要求说明它替代的是哪个快照，否则拒绝写入。`SUPERSEDES_LIVE` 声明替代意图但不引用哈希，因为每次发布都会改变该值；`supersedes_for_run` 会在提供该声明会被拒绝的情况下将其省略，包括首次运行、读者的干净克隆和预览运行。

# %%
population_name = POPULATION_NAME or "us-equities-tabular-dl-checkpoints-v1"
execution, official_population = run_model_population(
    study,
    plan,
    population_name=population_name,
    supersedes=supersedes_for_run(
        study,
        population_name=population_name,
        declared=SUPERSEDES_POPULATION,
        execution_tier=EXECUTION_TIER,
    ),
)

print(f"population {official_population.name}: {len(official_population.members)} prediction sets")

# %% [markdown]
# <a id="4-what-was-actually-fitted"></a>
#
# ## 4. 实际拟合的内容
#
# 每个配置名指向一个预设，而预设会将大多数设置留给默认值。下表列出运行器实际使用的完整解析规格——特征数、折数、设备、训练轮次计划和批大小，以及上文没有重申的默认值。这是读者核对结果所依据的记录，训练哈希也据此计算。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    model = computation["model"]
    resolved_rows.append(
        {
            "config_name": spec["config_name"],
            "task": computation["task"]["type"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "device": computation["numerics"]["device"],
            "n_epochs": model["params"]["n_epochs"],
            "batch_size": model["params"]["batch_size"],
            "checkpoints": [item["value"] for item in computation["checkpoint_schedule"]],
            "training_hash": run.training.hash,
        }
    )

resolved_table = pl.DataFrame(resolved_rows).sort("config_name")
resolved_table

# %% [markdown]
# <a id="5-what-came-out"></a>
#
# ## 5. 结果
#
# 每个配置和轮次检查点各占一行。每行对应一套完整的验证预测，记录生成它的训练运行哈希和预测内容哈希，因此可以追溯到其背后的确切拟合状态。
#
# `ic_mean` 是**信息系数**：在每个验证日，先按模型预测值为股票排名，再按之后实际取得的收益排名，计算两组排名的相关性，最后对验证期内的逐日相关性取平均。它衡量预测是否正确排列了横截面；并不衡量交易策略能赚多少。

# %% tags=["results"]
catalog_columns = [
    "family",
    "config_name",
    "label",
    "split",
    "checkpoint_kind",
    "checkpoint_value",
    "execution_tier",
    "complete",
    "ic_mean",
    "training_hash",
    "prediction_hash",
]
catalog_rows = execution.catalog_rows.select(
    column for column in catalog_columns if column in execution.catalog_rows.columns
).sort("config_name", "checkpoint_value", "prediction_hash")
catalog_rows

# %% [markdown]
# 一套预测集可能已登记为完整，却没有评分任何日期。计算横截面信息系数前，某个交易日必须有足够多的股票报价，否则当日排名没有意义；若股票在时间上没有重叠，就不会有可评分日期，所有检查点的 IC 都会是 null，而所有覆盖率检查仍可能通过。这种运行没有报告任何结果，却看起来成功了，因此代码会对此作断言，而不把问题留待之后发现。

# %% tags=["results"]
scored = execution.catalog_rows.select("config_name", "checkpoint_value", "ic_mean", "ic_n_days")
unscored = scored.filter(pl.col("ic_n_days").is_null() | (pl.col("ic_n_days") <= 0))
if not unscored.is_empty():
    raise RuntimeError(f"prediction sets scored no dates: {unscored.to_dicts()}")
scored

# %% [markdown]
# <a id="where-more-training-stopped-helping"></a>
#
# ### 树更多时会怎样
#
# 每条曲线追踪一个配置增加训练轮次时，其验证集信息系数如何变化。这张图正是设置检查点维度的目的所在，它能区分单一训练结束值无法区分的两种情况。
#
# 曲线先升后降，说明存在一个内部最优点：模型起初仍在学习，之后开始以牺牲验证折表现为代价拟合训练窗口。这是判断容量梯度是否超出该面板所能支持范围的依据，也是唯一能让三个档位在训练长度相同的情况下进行比较的图表。若曲线只在零附近无趋势地波动，说明模型从一开始就没有可学到的规律，其最高点只是噪声偶然达到峰值的位置。两种情形都会产生看起来不错的最大值，因此应读曲线，而非只看最大值。
#
# 本图不作检查点选择。每个检查点都作为独立候选登记；策略实际使用哪个检查点，由 [`16_backtest`](16_backtest.ipynb) 根据验证集回测夏普比率决定。

# %%
curves = scored.sort("config_name", "checkpoint_value")
config_names = curves.get_column("config_name").unique(maintain_order=True).to_list()
# `ml4t_palette` 会返回指定数量的颜色，因此只调用一次并按索引取用。
palette = ml4t_palette(len(config_names), categorical=True)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for index, config_name in enumerate(config_names):
    series = curves.filter(pl.col("config_name") == config_name)
    ax.plot(
        series.get_column("checkpoint_value"),
        series.get_column("ic_mean"),
        marker="o",
        markersize=4,
        lw=1.4,
        color=palette[index],
        label=config_name,
    )
zero_line(ax)
ax.set_xlabel("Training epochs")
ax.set_ylabel("Mean validation IC")
ax.legend(fontsize=8, frameon=False)
add_message_title(
    ax,
    "Mean validation IC against training epoch",
    subtitle="One line per configuration, over the epochs the schedule checkpoints at",
)
# 替代文本应报告数量，而不是先作断言：图表就是要回答曲线是否转折；
# 若实际没有峰值却描述为有峰值，就会被数据推翻。
_peaks = (
    curves.group_by("config_name")
    .agg(
        peak=pl.col("checkpoint_value").sort_by("ic_mean", descending=True).first(),
        first=pl.col("checkpoint_value").min(),
        last=pl.col("checkpoint_value").max(),
    )
    .with_columns(
        interior=pl.col("peak").is_between(pl.col("first"), pl.col("last"), closed="none")
    )
)
_n_interior = int(_peaks.get_column("interior").sum())
show_with_alt(
    fig,
    "A line chart of mean validation information coefficient against training epoch, one line per "
    "configuration, with a dashed line at zero. Counted from the underlying frame, "
    f"{_n_interior} of {_peaks.height} configurations reach their highest information coefficient "
    "at an epoch that is neither the first nor the last, which is what an interior optimum looks "
    "like on this chart.",
)

# %%
coverage_rows = []
for run in execution.runs:
    if not run.training.complete:
        raise RuntimeError(f"Incomplete training result: {run.training.hash}")
    for prediction in run.predictions:
        record = prediction.registry_record()
        coverage = prediction.coverage()
        if not prediction.complete or coverage is None or coverage["status"] != "complete":
            raise RuntimeError(f"Incomplete prediction result: {prediction.hash}")
        coverage_rows.append(
            {
                "config_name": run.training.spec()["config_name"],
                "checkpoint": record["checkpoint_value"],
                "training_hash": run.training.hash,
                "prediction_hash": prediction.hash,
                "coverage_status": coverage["status"],
                "expected_rows": coverage["n_expected"],
                "actual_rows": coverage["n_actual"],
                "training_artifacts": len(run.training.artifacts()),
                "prediction_artifacts": len(prediction.artifacts()),
            }
        )

coverage_table = pl.DataFrame(coverage_rows).sort("config_name", "checkpoint")
coverage_table

# %%
execution_diagnostics = pl.DataFrame(execution.diagnostics)
execution_diagnostics

# %% [markdown]
# <a id="6-naming-the-sets-the-later-notebooks-open"></a>
#
# ## 6. 命名后续笔记本要读取的集合
#
# `16_backtest` 不读取总体，而是读取**具名预测集**，每个标签和特征族各一组，因为只有在同一标签的方案内比较才有意义。`15_model_analysis` 会同时读取两者——用总体确认运行填满了承诺的所有成员，再用具名预测集进行比较。冻结结果集时会创建这些名称。
#
# 只有未缩小范围的规范运行才会发布这些名称；出于相同原因，缩小范围的运行不能发布规范总体：一个名称不能先后指代不同的成员集合。若运行覆盖参数、选择子集，或使用声明设备之外的设备，就会保留运行记录行，但不发布具名集合。

# %% tags=["results"]
set_rows = []
if is_published_population:
    label_name = label.replace("_", "-")
    full_set_name = f"us-equities-{label_name}-tabular-dl-v1"
    full_set = study.predictions.freeze(
        execution.catalog_rows,
        name=full_set_name,
        supersedes=candidate_set_supersedes(
            study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
        ),
    )
    diagnostic_rows = execution.catalog_rows.filter(
        pl.col("config_name").is_in(DIAGNOSTIC_CONFIG_NAMES)
        # `.fill_null(True)` 也处理整个特征族都没有检查点值的情况；
        # 此时比较结果是 null 而非 false，否则该数据框会被筛空。
        & (
            pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
        ).fill_null(True)
    )
    diagnostic_set_name = f"us-equities-{label_name}-tabular-dl-diagnostics-v1"
    diagnostic_set = study.predictions.freeze(
        diagnostic_rows,
        name=diagnostic_set_name,
        supersedes=candidate_set_supersedes(
            study, name=diagnostic_set_name, declared=SUPERSEDES_SETS.get(diagnostic_set_name, "")
        ),
    )
    set_rows = [
        {
            "role": "backtest population",
            "set_name": full_set.name,
            "members": len(full_set.members),
        },
        {
            "role": "bounded diagnostics",
            "set_name": diagnostic_set.name,
            "members": len(diagnostic_set.members),
        },
    ]
compatible_sets = pl.DataFrame(
    set_rows,
    schema={"role": pl.String, "set_name": pl.String, "members": pl.Int64},
)
compatible_sets

# %% [markdown]
# `15_model_analysis.py` 会重新读取具名的兼容集合和诊断集合。`16_backtest.py` 会将完整集合目录中的每一行直接交给共享回测运行器。模型指标不负责选择配置或检查点。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **检查点属于配置本身，而非拟合过程中的实现细节。** 每 25 个训练轮次保存一次权重，会将三个配置扩展为二十四个可评分模型。若只按三个候选计数，却悄悄为每个配置保留其最佳轮次，就等于把八个数中的最大值当作一个数来报告；因此，每个检查点都单独登记，并作为独立候选进行比较。
#
# **运行完整不等于产生了评分。** 计算横截面信息系数前，某个交易日必须有足够多的股票报价，否则当日无法排名。若股票在时间上没有重叠，所有覆盖率检查都可能通过，但仍没有任何可评分日期，状态却显示完成，IC 为 null。上方断言会拒绝这种情况，而不是将它作为结果报告。
#
# **该网格衡量的只是整体容量。** 三个档位的隐藏宽度和成员数同步变化，因此档位之间的差异只能归因于总体容量。若要分别衡量这两个参数，必须固定其中一个、只改变另一个；本案例研究没有声明这样的网格。
#
# **已知局限。** 这里使用的仍是前两个笔记本读取的同一组时点特征列，因此它们未包含的信息在此也不存在；模型能发现给定特征之间的交互，却不会创造新信息。验证结果只说明模型在这些折上的排序表现，而到案例研究运行至本笔记本时，这些折已经被反复查看；结果不说明特征分布变化时模型会如何表现。
#
# **后续**：[`09_dl_nlinear`](09_dl_nlinear.ipynb) 将不再使用扁平表格表示，而把有序窗口直接交给模型。
