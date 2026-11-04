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
# <a id="us-equities-panel-the-simplest-thing-that-reads-a-window"></a>
#
# # 美国股票面板：能读取时间窗口的最简单模型
#
# [`06_linear`](06_linear.ipynb)、[`07_gbm`](07_gbm.ipynb) 和 [`08_tabular_dl`](08_tabular_dl.ipynb) 都读取同一张扁平表：每行对应一个股票-交易日，每列对应一个特征，表示中没有任何信息说明这些行按时间排列。模型只能通过他人预先计算好的列来读取历史，例如 21 日动量或滚动波动率；模型本身看不到序列。
#
# **序列模型**直接接收序列。此处每个训练样本是一个**窗口**：同一只股票最近 60 个交易日的特征，按时间排列成“交易日×特征”矩阵，约三个月。模型读取该窗口并输出一个数值，即预测收益。
#
# **一个窗口必须由同一只股票连续 60 个交易日构成，而在此面板上这一条件会限制样本。** 股票在某折中途上市、停牌或退市都会造成缺口；若窗口跨越缺口，模型就会把缺口两侧当作连续交易日，并将跨越缺口的价格跳变视作一天内的变动。因此，只有交易日连续的区段才会生成窗口；这也是训练样本数远少于数据行数、且各折样本数不同的原因。
#
# **NLinear 是刻意选择的最简单序列模型**，因此排在这里最先介绍。它逐列处理特征。对窗口中的每个特征列，先减去该列的最后一个值，再用线性层将 60 个交易日映射为一个数值，最后将最后一个值加回去——因此每个特征独立地被概括为一个数值，不会参考其他特征。之后再由一个线性层将各特征的这些数值组合为本笔记本预测的单一数值。模型中没有非线性、循环结构或注意力机制。
#
# 将它作为对照模型，是为了与后两个笔记本的结果比较。循环网络和混合架构的表达能力都强得多；只有当这种表达能力带来了标准化窗口上的线性映射尚未捕捉到的信息时，额外成本才值得。这个基准数值能帮助区分真正的改进与容易取得的结果。
#
# **减去再加回最后一个值，是本模型唯一的归一化步骤；对价格衍生特征而言，这一步很重要。** 若特征存在漂移，直接读取原始水平的模型就会把容量花在跟踪该序列当时的位置，而非其变化方式上。在进行线性映射前先从每列减去最后一个值、映射后再加回去，能让线性映射关注窗口形状，而非特征水平。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 描述 NLinear 如何处理窗口中的每个特征列、各列结果如何合成为一个预测值，并指出归一化发生在哪一步。
# - 说明为何比较模型时应先运行表达能力最低的模型，以及若没有它，如何解读更复杂模型的结果。
# - 解释窗口为何必须由连续交易日构成，以及跨越缺口的窗口会悄然假定什么。
# - 从已声明配置中读取训练轮次安排，并计算本次运行会为该配置发布多少个可评分模型。
#
# **神经网络在每个训练轮次都有有意义的状态**，类似提升模型在每轮迭代都有一个状态，而线性拟合没有。一个**训练轮次**是遍历全部训练窗口一次。本笔记本中的每个配置训练 100 轮，每 5 轮保存一次权重，因此会发布 20 个可评分模型，而非一个；每个模型都以独立身份登记。下游需要计数的是配置数乘以检查点数。
#
# **教材对应内容**：第 13 章。第 6 章第 6.7 节（搜索记账与运行日志）介绍本笔记本写出的运行日志。
#
# **先修要求**：[`03_financial_features`](03_financial_features.ipynb) 和 [`04_model_based_features`](04_model_based_features.ipynb) 已写出特征矩阵，且 [`05_evaluation`](05_evaluation.ipynb) 已确定走步式折。
#
# **写出内容**：每个配置写出一条训练运行，并为每个配置、标签和轮次检查点写出一套完整的验证预测，存放在 `run_log/registry.db`、`run_log/training/` 和 `run_log/predictions/` 下，并归入一个命名总体。[`15_model_analysis`](15_model_analysis.ipynb) 会将该总体与其他模型族比较；[`16_backtest`](16_backtest.ipynb) 会回测所有成员，并根据验证集回测夏普比率进行选择。**选择在该笔记本中进行，而非本笔记本。**

# %%
"""通过共享研究接口生成 NLinear 验证集预测。"""

import matplotlib.pyplot as plt
import polars as pl
import yaml

from case_studies.research import (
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
POPULATION_NAME = ""
SUPERSEDES_POPULATION = ""
SUPERSEDES_SETS: dict = {}
DEVICE = "cuda"
EXECUTION_TIER = "canonical"
WORKSPACE = ""
PREVIEW_MAX_SYMBOLS = 0
PREVIEW_FOLD_IDS = []
PREVIEW_MAX_TRAIN_SEQUENCES = 0

# %% [markdown]
# <a id="1-which-configurations-and-on-which-label"></a>
#
# ## 1. 选择哪些配置，以及使用哪个标签
#
# `config/training/{label}.yaml` 中的菜单列出该标签声明的序列模型配置；本笔记本从中选择架构为 `nlinear` 的配置。每个名称都对应保存完整参数集的预设——此处包括 60 个交易日的回看窗口、100 个训练轮次、每 5 轮保存一次检查点，以及作用于隐藏单元的 dropout。下表打印解析后的配置值。
#
# 本次运行可传入哪些设置？各设置的作用如下：
#
# - **`CONFIG_NAMES`** 为空时拟合所有已声明的 `nlinear` 配置。传入配置名子集则只拟合这些配置；建议先这样运行：面板规模下完整运行需要数小时，首次运行的目的是确认流程能够正常工作。
# - **`COMMON_OVERRIDES`** 会修改所有选中配置的参数；**`CONFIG_OVERRIDES`** 会修改指定配置，并优先于前者。覆盖参数会改变训练身份，因此覆盖参数的运行会在已发布记录旁登记，而不会替换原记录。
# - **`EXECUTION_TIER`** 可设为 `canonical` 或 `preview`。规范运行会在每折上对所有合格窗口按已发布的训练轮次安排进行拟合；预览运行必须声明至少一项缩减，且该缩减会写入结果身份，因此不能与规范结果比较，也不能用于留出期决策。
#
# 预览运行可用的缩减中刻意不包括缩短训练轮次。本模型族的预览约束由 `SEQUENCE_PREVIEW_FIELDS` 在 `case_studies/utils/preview_fields.py` 中定义：允许缩小股票池、减少折数以及限制训练序列数，但不允许减少轮次数，因为训练轮次更少的模型是另一个模型，而不是较早测量同一模型。若要缩短训练计划，应传入 `n_epochs` 参数，并通过 `COMMON_OVERRIDES` 指定。这会改变训练身份，使结果作为新记录登记在已发布结果旁；任何带覆盖参数的运行都不会发布规范总体或规范集合名称。

# %%
case_dir = get_case_study_dir(CASE_STUDY_ID)
setup = yaml.safe_load((case_dir / "config" / "setup.yaml").read_text())
label = PRIMARY_LABEL or setup["labels"]["primary"]

all_sequence_configs = load_configs(CASE_STUDY_ID, label, family="deep_learning")
published_configs = [
    config
    for config in all_sequence_configs
    if config.get("params", {}).get("architecture") == "nlinear"
]
published_names = [str(config["config_name"]) for config in published_configs]
selected_names = list(CONFIG_NAMES) if CONFIG_NAMES else published_names
unknown_names = sorted(set(selected_names) - set(published_names))
unknown_overrides = sorted(set(CONFIG_OVERRIDES) - set(selected_names))
if not published_names:
    raise ValueError("The published training menu has no NLinear configuration")
if unknown_names:
    raise ValueError(f"Unknown NLinear configurations: {unknown_names}")
if unknown_overrides:
    raise ValueError(f"Overrides supplied for unselected configurations: {unknown_overrides}")
if len(selected_names) != len(set(selected_names)):
    raise ValueError("CONFIG_NAMES contains duplicates")

menu = pl.DataFrame(
    {
        "config_name": [config["config_name"] for config in published_configs],
        "architecture": [config["params"]["architecture"] for config in published_configs],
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
# 两个执行层级都会通过 `open_study` 解析研究对象。该函数就地读取标签和特征，只将写入重定向到其他位置，因此预览运行与规范运行评分所用的输入相同，也无法覆盖规范结果。预览运行必须指定写入工作区；规范运行则让 `WORKSPACE` 保持为空，并在案例研究自身的路径中重新生成产物。

# %%
preview_reductions = {}
if PREVIEW_MAX_SYMBOLS:
    preview_reductions["max_symbols"] = int(PREVIEW_MAX_SYMBOLS)
if PREVIEW_FOLD_IDS:
    preview_reductions["folds"] = [int(fold) for fold in PREVIEW_FOLD_IDS]
if PREVIEW_MAX_TRAIN_SEQUENCES:
    preview_reductions["max_train_sequences"] = int(PREVIEW_MAX_TRAIN_SEQUENCES)

study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# %% [markdown]
# <a id="2-binding-the-declarations-to-the-data"></a>
#
# ## 2. 将声明绑定到数据
#
# 每个选中的 NLinear 配置都会变为一个请求，其中包含声明的序列缩减项。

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
            family="deep_learning",
            label=label,
            config_name=config_name,
            overrides=overrides,
            execution_tier=EXECUTION_TIER,
            preview_reductions=preview_reductions,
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
# 规划器会在拟合前解析每项训练身份和轮次检查点身份，并首先写下规范检查点总体。执行阶段只构造符合声明观测日历的序列，并排除跨越缺失预期时段的窗口。每个轮次检查点都会保存拟合后的预处理状态、模型权重、预测值和精确的合格键证据。重试时会复用有效的候选折检查点，并重新计算未完成的工作。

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
# `run_model_population` 接收计划，先写入总体，再拟合所有成员，最后检查实际产出是否与声明一致。两个执行层级共用这次调用：规范运行会登记一个不可变总体，供后续笔记本绑定；预览运行的声明会先经核验，再随其工作区一起丢弃，因此此处无需让其他笔记本按执行层级分支决定发布什么。
#
# `SUPERSEDES_POPULATION` 指定本次运行要替代的总体哈希。总体是一组预测身份；任何训练身份变化——包括预设变化和菜单变化——都会在同一名称下产生不同总体，注册表会要求说明它替代的是哪个快照，否则拒绝写入。SUPERSEDES_LIVE 声明替代意图但不引用哈希，因为每次发布都会改变该值；`supersedes_for_run` 会在提供该声明会被拒绝的情况下将其省略，包括首次运行、读者的干净克隆和预览运行。

# %%
population_name = POPULATION_NAME or "us-equities-nlinear-checkpoints-v1"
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
# 这些行列出运行器实际使用的特征、折、序列、运行环境、模型和检查点设置，包括笔记本参数中没有重述的默认值。

# %%
resolved_rows = []
for run in execution.runs:
    spec = run.training.spec()
    computation = spec["computation"]
    model = computation["model"]
    resolved_rows.append(
        {
            "config_name": spec["config_name"],
            "architecture": model["params"]["architecture"],
            "features": len(computation["feature_names"]),
            "folds": computation["expected_prediction_keys"]["n_folds"],
            "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
            "lookback": model["params"]["lookback"],
            "device": computation["numerics"]["device"],
            "n_epochs": model["params"]["n_epochs"],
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
# 目录中每行对应一个训练身份和轮次检查点的一套完整验证预测。下游笔记本会用 Polars 筛选这些行，并将选中的表直接传给回测。哈希会保留在表中，以便准确追溯来源并读取对应产物。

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
# ### 训练轮次增加何时不再带来改进
#
# 每条曲线追踪一个配置增加训练轮次时，其验证集信息系数如何变化。这张图正是设置检查点维度的目的所在，它能区分单一训练结束值无法区分的两种情况。
#
# 曲线先升后降，说明存在一个内部最优点：模型起初仍在学习，之后开始以牺牲验证折表现为代价拟合训练窗口。对于如此简单的模型——每个特征列对应一个线性映射、没有非线性——出现内部最优点说明，即使这点容量也超过了该面板所能提供的训练窗口数。曲线若只在零附近无趋势地波动，说明模型从一开始就没有可学到的规律，其最高点只是噪声偶然达到峰值的位置。两种情形都会产生看起来不错的最大值，因此应读曲线，而非只看最大值。
#
# 本图不作检查点选择。每个检查点都作为独立候选登记；策略实际使用哪个检查点，由 [`16_backtest`](16_backtest.ipynb) 根据验证集回测夏普比率决定。

# %%
curves = scored.sort("config_name", "checkpoint_value")
config_names = curves.get_column("config_name").unique(maintain_order=True).to_list()
# `ml4t_palette` 返回包含指定数量颜色的列表，因此只调用一次，再按索引取色。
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
# 替代文本应统计而非直接断言：曲线是否出现转折正是该图要回答的问题；若曲线并未见顶，却被描述为出现峰值，这一主张就被数据否定了。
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
# 规范的默认 CUDA 运行会将结果冻结为两个稳定名称；预览运行和使用自定义设置的规范请求都不会发布这些名称。
#
# 第一个名称是**完整集合**：包含本次运行返回的每一行预测结果，由 [`16_backtest`](16_backtest.ipynb) 逐成员进行回测。
#
# 第二个名称是**有界诊断集合**，并且有严格的成员数上限。[`15_model_analysis`](15_model_analysis.ipynb) 会载入每个诊断成员的原始预测数据框，并在两两连接时将它们全部保留；该面板上的单个数据框就有七百多万行、约 225 MB 内存。若成员随检查点数量增加，这个集合就无法与其他七个模型族的结果一起放入内存。集合仅保留每个已发布配置的最后一个检查点——本例只有一个成员，因为菜单只声明了一个 NLinear 配置。上方学习曲线仍然展示轮次维度；曲线取自注册表指标，而非原始预测数据框。

# %% tags=["results"]
set_rows = []
if is_published_population:
    label_name = label.replace("_", "-")
    full_set_name = f"us-equities-{label_name}-nlinear-v1"
    full_set = study.predictions.freeze(
        execution.catalog_rows,
        name=full_set_name,
        supersedes=candidate_set_supersedes(
            study, name=full_set_name, declared=SUPERSEDES_SETS.get(full_set_name, "")
        ),
    )
    diagnostic_rows = execution.catalog_rows.filter(
        # `.fill_null(True)` 覆盖完全不发布检查点值的模型家族：此时比较结果为空值而非 false，若不处理就会清空数据帧。
        (
            pl.col("checkpoint_value") == pl.col("checkpoint_value").max().over("config_name")
        ).fill_null(True)
    )
    diagnostic_set_name = f"us-equities-{label_name}-nlinear-diagnostics-v1"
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
# `15_model_analysis` 会重新读取具名的兼容集合和诊断集合：完整集合用于确认运行填满了承诺的所有成员，诊断集合则用于读取原始预测值。`16_backtest` 会将完整集合目录中的每一行直接交给共享回测运行器。这里的模型指标和回测指标都不负责选择配置或检查点；选择依据是 `16_backtest` 中的验证集回测夏普比率。

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **这是后两个笔记本要对照的基准数值。** NLinear 只有线性映射，没有非线性，因此在引入其他架构之前，它的表现就是窗口本身所含信息的表现。若循环模型或混合模型未能超过它，就不能据此证明新增容量发现了有用信息。
#
# **检查点属于配置本身，而非拟合过程中的实现细节。** 每个配置有 20 个检查点，就意味着有 20 个候选结果，并且每个都单独登记；若观察结果后再为每个配置保留最佳轮次，就等于把 20 个数中的最大值当作一个数来报告。
#
# **已知局限。** 所有窗口都只由连续交易日构成，因此股票在停牌或上市前后的历史不会贡献样本，训练集并不是面板的均匀样本。此处衡量的是模型在验证折上的排序准确性；到案例研究运行至本笔记本时，这些验证折已经被反复查看。它也不能说明交易这些排序的策略扣除成本后会获得什么结果。
#
# **后续**：[`10_dl_lstm`](10_dl_lstm.ipynb) 将把同样的窗口交给一个能在窗口间传递状态的模型。
