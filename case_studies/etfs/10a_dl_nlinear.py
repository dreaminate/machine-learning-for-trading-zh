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
# <a id="nlinear-as-a-global-etf-sequence-model"></a>
#
# # 将 NLinear 用作全局 ETF 序列模型
#
# NLinear 是仍可称为序列模型的最简形式：从回看窗口中减去最后一个观测值，再将剩余部分通过一个线性映射拟合为预测。
# 它没有门控、循环结构或混合层，因此无法表示 [`09_dl_lstm`](09_dl_lstm.ipynb) 或
# [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 能够表示的交互。这正是值得拟合它的原因：只有当两种更大的架构胜过它时，
# 它们的成本才有价值；在它们使用相同的折和相同的合格行之前，无法判断是否如此。
#
# **学习目标**
# - 声明一个序列模型群体，并在开始拟合前将其与数据解析匹配
# - 在不读取留出集的前提下，基于验证折调整训练轮次检查点；使用完整覆盖率检查，排除某些折上预测已坍缩的检查点
# - 在同一横截面上，将最简单的序列模型与线性模型和梯度提升模型的领先配置进行比较
#
# **书中参考**：第 13 章第 13.8 节（案例研究结果）
#
# **前置条件**：[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合本模型要与之比较的模型群体。

# %%
"""在滚动前推各折上拟合已声明的 ETF NLinear 模型群体。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.research import (
    OfficialPopulation,
    Result,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
    split_unpublished_members,
)
from case_studies.utils.analytics import load_best_ic_per_family, load_model_ic
from case_studies.utils.model_analysis import common_sample_daily_ic, load_predictions
from case_studies.utils.notebook_contracts import prediction_members_in_force
from case_studies.utils.registry import load_prediction_metrics
from utils.style import COLORS

# %% tags=["parameters"]
CASE_STUDY_ID = "etfs"
LABELS: list[str] = []
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
PREVIEW_REDUCTIONS: dict = {}
CONFIG_NAMES: list[str] = []
POPULATION_NAME = ""
SUPERSEDES_POPULATION: str = "7134e61da112"
DEVICE: str = ""

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="10a_dl_nlinear",
)
PRIMARY_LABEL = primary_label(study)

# %% [markdown]
# <a id="1-which-models-and-on-what"></a>
#
# ## 1. 拟合哪些模型，以及使用什么数据
#
# 训练菜单为本案例研究声明了三种架构，本 notebook 拟合第三种：[`09_dl_lstm`](09_dl_lstm.ipynb) 拟合循环网络，
# [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 拟合 mixer；而 `nlinear` 虽已声明，却一直没有被拟合，直到有了本 notebook。
# 每个 notebook 都为自己的模型群体命名，而非使用整个模型系列的名称，因为它们各自发布的是该系列的不同子集。
#
# 第 5 节的核对会使这成为实际事实，而不只是说明文字。这是最后运行的序列 notebook，因此拟合完成后，登记表会保存
# 该模型系列已拟合的内容，届时可将菜单与其核对。没有其他步骤会将声明与实际执行结果核对——因此已声明却从未拟合的
# 配置会长期不可见——所以每次运行都会打印差异，而不是只在这里陈述一次。

# %%
SEQUENCE_CONFIGS = ("nlinear",)
declared = load_model_configs(study, "deep_learning", config_names=list(SEQUENCE_CONFIGS))
configs = load_model_configs(
    study,
    "deep_learning",
    labels=LABELS or None,
    config_names=CONFIG_NAMES or list(SEQUENCE_CONFIGS),
)
configs

# %% [markdown]
# `LABELS` 和 `CONFIG_NAMES` 会将运行范围进一步缩小到本 notebook 自身声明范围的子集；缩小后的运行声明的成员集合
# 与已发布模型群体不同。模型群体写入后不可变，因此这类运行必须以自己的名称发布：否则，在新工作区中会以已发布
# 名称冻结一个不完整快照；若该模型群体已存在，登记表则会直接拒绝写入。这里比较的是标签-配置对，而非行数，
# 因为两个不同的子集可能具有相同的行数。
#
# 设备也在同一位置、出于同样的原因接受检查。在 GPU 上训练的网络与在 CPU 上训练的同一网络累加数值的顺序不同，
# 因而会得到不同权重，所以计算设备是已拟合模型*本身*的一部分。设备被纳入哈希身份，而非作为身份之外的附加信息；
# 如果请求使用 GPU，运行器不会用 CPU 替代后仍以已发布名称写入另一个模型。因此，在没有 NVIDIA 显卡的机器上，
# 本 notebook 会在下一个单元停止；可设置 `DEVICE="cpu"`，并传入 `POPULATION_NAME`，在该设备上拟合同一网格。

# %%
PUBLISHED_DEVICE = "cuda"
device = DEVICE or PUBLISHED_DEVICE
print(f"training device: {device}")

narrows = set(zip(configs["label"], configs["config_name"], strict=True)) != set(
    zip(declared["label"], declared["config_name"], strict=True)
)
if (narrows or device != PUBLISHED_DEVICE) and not POPULATION_NAME:
    raise ValueError(
        f"this run declares {configs.height} label-configuration pairs on device {device!r}, "
        f"which is not this notebook's declared slice on {PUBLISHED_DEVICE!r}, so it cannot "
        "publish the sequence population; pass POPULATION_NAME to give it its own"
    )

# %% [markdown]
# <a id="2-the-baselines-this-is-measured-against"></a>
#
# ## 2. 用于比较的基线
#
# 这些结果从登记表中读回，不在这里重新拟合：每个都是其模型系列中验证集全覆盖的领先配置，并统一以
# `load_model_ic` 返回的按日汇总 IC 报告。
#
# 全覆盖是在每个模型系列内部判断，而非跨系列判断，因此两个系列按各自标准都完整，却可能在不同时间窗口上评分，
# 而报告中并未显示这一点。即使日期*数量*相同，也不能据此解决问题：序列模型会丢弃扁平模型保留的预热行，因此
# 同一日期在各系列中可能包含不同的横截面。第 7 节会因此按精确的 `(symbol, timestamp)` 键求三个预测集的交集，并在
# 共有数据上重新计算 IC，而不是直接假定它们可比。

# %%
prior_baselines = {}
baseline_hashes = {}
# `load_best_ic_per_family` 读取不包含沿革信息的指标目录：当 `06_linear` 或 `07_gbm` 重新拟合时，被替换的那一代
# 仍会保留为已评分且完整的记录；因此这里读回的模型系列领先配置可能已经退役。这样，第 7 节就会将本网络与发布者
# 已不再认可的基线进行比较。
#
# 这里要判断的是成员归属，而非是否退役。`split_retired_members` 检查发布者是否不再使用某个身份，因此会放入所有从未
# 被任何模型群体列出的行——实验性拟合、一次性拟合、或 notebook 声明模型群体之前写入的行。没人让这些行退役，因此它们
# 会通过排除检查，甚至可能超过已发布的领先配置。`split_unpublished_members` 则会查询模型群体沿革，确认哪些行实际列在其中。
#
# 查询时使用的是完整清单。`load_model_ic` 默认会在每个模型系列和标签内筛选覆盖率最大的记录；如果退役代次在更短窗口
# 上评分，它会在拆分步骤看到该记录前就被筛掉——因此其哈希不会进入 `exclude_prediction_hashes`，而
# `load_best_ic_per_family` 应用自身覆盖率门槛时，可能又会把该行作为领先配置返回。只有不加筛选地加载，排除集合才完整。
#
# 排除操作在每个模型系列取最大值之前执行，而非之后。若对返回的数据框再过滤，只要 IC 最高的行恰好被排除，整个模型
# 系列就会被丢弃——此时在役的次优配置也已经不在结果中；而第 7 节按名称查找基线，因此不会退回次优配置，而是直接报错。
# 被排除的行以名称列出，而不是只计数，因此上游基线发生变化、重新拟合时能够看出来。
_candidates = load_model_ic(
    ["linear", "gbm"], case_studies=[CASE_STUDY_ID], require_full_coverage=False
)
_retired = split_unpublished_members(study, _candidates).retired
if not _retired.is_empty():
    print("Not listed by any current population, excluded before the family leaders are taken:")
    for _row in _retired.iter_rows(named=True):
        print(f"  {_row['family']}/{_row['config_name']}: {_row['prediction_hash']}")
_baselines = load_best_ic_per_family(
    ["linear", "gbm"],
    case_studies=[CASE_STUDY_ID],
    exclude_prediction_hashes=_retired["prediction_hash"].to_list(),
)
for row in _baselines.iter_rows(named=True):
    # 全覆盖线性模型的领先配置是 Ridge；这里明确命名，以便下方比较能够解析到它。
    name = {"linear": "Ridge (Ch11)", "gbm": "GBM (Ch12)"}.get(row["family"])
    if name:
        prior_baselines[name] = row["ic_mean"]
        baseline_hashes[name] = row.get("prediction_hash")

if prior_baselines:
    for name, ic in prior_baselines.items():
        print(f"  {name}: IC={ic:+.4f}" if ic is not None else f"  {name}: IC=n/a")
else:
    print("  No prior results registered - run 06_linear and 07_gbm first")

# %% [markdown]
# <a id="3-binding-the-declaration-to-the-data"></a>
#
# ## 3. 将声明与数据绑定
#
# 菜单项说明要拟合哪种网络，但不说明当前有哪些特征列、滚动前推各折的边界、哪些基金日期组合同时具有特征行和
# 标签，或者——对于序列模型——这些组合中哪些在此前有完整且连续的观测窗口。**解析**请求时会查明所有这些内容。
#
# 解析过程只读取输入，不进行拟合，因此可以在消耗 GPU 时间之前检查计划。需要核对四项：
#
# - **同一标签的每一行中，`feature_count`、`eligible_entities` 和 `eligible_rows` 都应一致。**它们分别表示设计矩阵
#   的宽度、基金数量以及待预测的基金日期组合数量。若某一行不同，就说明该配置使用了不同于相邻配置的样本，结果
#   因此无法与它们比较。
# - **`eligible_rows` 小于扁平特征模型系列对同一标签报告的行数。**序列预测之前必须有无缺口的窗口，因此被排除的
#   可能是历史太短、尚未积累足够观测的基金，也可能是一段窗口内部日历存在缺口的时期。因此，同一标签上的序列结果
#   与表格模型结果来自不同样本；`full_coverage` 会在本模型系列内部标示这一点，
#   [`13_model_analysis`](13_model_analysis.ipynb) 则必须在跨模型系列比较时加以考虑。
# - **`folds` 应处处相同**，并等于 [`05_evaluation`](05_evaluation.ipynb) 确定的滚动前推切分数。
# - **`validation_start` 和 `validation_end` 应界定开发样本。**留出尾段不得出现在这里：如果这段数据在此窗口中可见，
#   就意味着它曾被用于选择。
#
# 每一行还带有一个 `training_hash`，它是该计算的身份标识，由所有可能改变结果的因素共同决定，包括设备和回看窗口。

# %%
requests = model_requests(
    study,
    configs,
    execution_tier=EXECUTION_TIER,
    overrides={"device": device},
    preview_reductions=PREVIEW_REDUCTIONS,
    notebook="10a_dl_nlinear",
)
resolved = tuple(request.resolve() for request in requests)

plan = resolved_model_plan(resolved)
plan.select(
    "label",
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
# <a id="4-fitting-the-population"></a>
#
# ## 4. 拟合模型群体
#
# `run_model_population` 会拟合每个已解析的请求：对于一个请求，它遍历各折，按声明的训练轮次间隔保存检查点，
# 在该折的验证日期上为每个检查点评分，并将每个检查点单独登记为一个预测集。该调用发布的是一个**模型群体**——
# 一个有名称、不可变的预测集列表；[`14_backtest`](14_backtest.ipynb) 解析的正是该列表，而不是自行拼接查询。
#
# **身份标识只有一个构造方，由运行器负责。**如果 notebook 自行构造查找规格来判断配置是否已经拟合，就必须在每个
# 字段上都与运行器保持一致；若运行器后来将某个字段——例如设备——纳入身份，就会悄悄破坏这种一致性：模型完成训练，
# 以更完整的身份登记，而 notebook 却将自己的检查点报告为未完成。本 notebook 不推导任何身份，因此不会与运行器产生分歧。
#
# **第二次运行不会进行拟合。**每个身份都会根据输入重新推导，登记表中已有匹配的行和保存的权重；下方的 `reused`
# 统计的是从存储中取回而非由 GPU 重新训练的结果。
#
# `SUPERSEDES_POPULATION` 指明本次运行要取代的模型群体哈希。这里该值为空，因为本次运行发布的名称此前从未发布过；
# 后续若代码更改后重新拟合，会产生不同的成员集合，登记表会拒绝写入，直至告知它要使哪个快照退役。

# %%
population_name = POPULATION_NAME or "etfs-nlinear-validation-v1"
execution, population = run_model_population(
    study,
    resolved,
    population_name=population_name,
    supersedes=population_supersedes(study, name=population_name, declared=SUPERSEDES_POPULATION),
)

reused = sum(1 for item in execution.diagnostics if item.get("reused"))
print(
    f"{len(execution.runs)} configurations: {len(execution.runs) - reused} trained, {reused} read"
)
print(f"population {population.name}: {len(population.members)} prediction sets")

# %% [markdown]
# <a id="5-what-came-out-and-which-checkpoints-are-comparable"></a>
#
# ## 5. 结果及可比较的检查点
#
# 每个训练轮次检查点对应一行。这里使用每日**信息系数**：对每个验证日期，按模型预测对基金排序，再按基金随后实现的
# 收益排序，计算两个排序的相关性，并对验证期内的每日相关性取平均。0 表示两者没有关系。
#
# **每日 IC 从 `prediction_metrics` 读取，而非从目录读取，这不是风格上的选择。**研究目录并列提供了 `ic_mean` 和
# `ic_n_days`，但它们描述的不是同一个量：`ic_mean` 是各折均值，`ic_n_days` 则统计了计算 `ic_mean_daily` 所用的日期数，
# 而目录并未保存这一每日指标。将目录提供的这两项配在一起，会报告一个并非用于计算该统计量的覆盖日期数。在目录
# 保存每日 IC 之前，这个单元会从实际存放它的位置读取。
#
# `ic_n_days` 表示产生了有效相关性的验证日期数，并决定哪些行可以相互比较。如果网络趋于在某个日期对每只基金都预测
# 几乎相同的数值，该日期就没有可供排序的差异，会从平均值中剔除；这样一来，坍缩的检查点可能因为只在更少、更容易的
# 日期上评分而显得更好。`full_coverage` 标记在该标签所有可用日期上都完成测量的检查点，选择只在这些检查点中进行。

# %%
_daily = pl.concat(
    [
        load_prediction_metrics(CASE_STUDY_ID, prediction_hash=prediction_hash).select(
            "prediction_hash", "ic_mean_daily", "ic_n_days"
        )
        for prediction_hash in execution.catalog_rows["prediction_hash"].to_list()
    ]
)
coverage = (
    execution.catalog_rows.select(
        "config_name", "label", "complete", "checkpoint_value", "n_folds", "prediction_hash"
    )
    .join(_daily, on="prediction_hash", how="inner")
    .join(
        plan.select("config_name", "label", pl.col("eligible_dates").alias("expected_days")),
        on=["config_name", "label"],
        how="left",
    )
    # 根据已解析的资格信息中该配置应当评分的日期进行比较，而不是根据其自身网格实际达到的最好结果。如果网格中每个
    # 检查点都漏掉相同日期，那么其中的最大值本身也不完整；将其称作全覆盖，就会把截断的覆盖率发布为完整结果。
    .with_columns((pl.col("ic_n_days") == pl.col("expected_days")).alias("full_coverage"))
    .sort("label", "checkpoint_value")
)
if coverage.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}")
if not coverage["complete"].all():
    raise RuntimeError("an incomplete checkpoint is registered; the population cannot be read")

# 覆盖率会按本次运行拟合的每个标签分别测量，因为模型群体包含这些标签，且下方单元会重新发布该群体。本节展示的表格
# 是其中主标签对应的部分。
checkpoints = coverage.filter(pl.col("label") == PRIMARY_LABEL)
if checkpoints.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}/{PRIMARY_LABEL}")

# %% [markdown]
# 每个全覆盖检查点都会作为候选项发布；本 notebook 不会选择其中任何一个。在网格中查找验证 IC 最高点，是序列模型中
# 与提前停止相对应的做法；这里将其作为诊断信息，用来显示训练过程中信号在哪个位置达到峰值，并为下方学习曲线和逐折
# 数据表提供参照。它不是整个流程中的模型选择：该流程中任何环节都不依据 IC 排序选择，最终配置是在评估阶段从此处发布的
# 完整网格中，按验证集回测 Sharpe 选出。这里不会读取留出集。

# %% tags=["results"]
eligible = checkpoints.filter("full_coverage")
if eligible.is_empty():
    _short = checkpoints.select("checkpoint_value", "ic_n_days", "expected_days")
    raise RuntimeError(
        "no checkpoint scored on every date its resolved eligibility declares, so there is "
        f"nothing to publish as a full-coverage candidate:\n{_short}"
    )
peak_row = eligible.sort("ic_mean_daily", descending=True).row(0, named=True)
PEAK_EPOCH = int(peak_row["checkpoint_value"])
PEAK_IC = float(peak_row["ic_mean_daily"])
CONFIG_NAME = peak_row["config_name"]
PEAK_PHASH = peak_row["prediction_hash"]
FULL_DAYS = float(peak_row["ic_n_days"])
PUBLISHED_CHECKPOINTS = int(eligible.height)
partial_epochs = (
    checkpoints.filter(~pl.col("full_coverage"))["checkpoint_value"].cast(pl.Int64).to_list()
)

print(f"Config: {CONFIG_NAME}   full-coverage validation days = {int(FULL_DAYS)}")
print(checkpoints.select("checkpoint_value", "ic_mean_daily", "ic_n_days", "full_coverage"))
print(f"\nPublished as candidates: {PUBLISHED_CHECKPOINTS} full-coverage checkpoints")
print(f"Highest validation IC: epoch {PEAK_EPOCH} (IC={PEAK_IC:+.4f})")
if partial_epochs:
    print(f"Excluded before selection, partial coverage: epochs {partial_epochs}")

# %% [markdown]
# **已发布模型群体会缩减为覆盖其应评日期的候选项。**模型群体在首次拟合前声明，因此必然列出本次运行计划中的每个
# 检查点，包括最终评分日期少于其已解析资格信息所声明日期数的检查点。覆盖情况只能在拟合后得知，而
# [`14_backtest`](14_backtest.ipynb) 会搜索当前模型群体所列的所有成员——因此，若将覆盖不完整的检查点留在群体中，
# 就会把预测已坍缩的训练轮次带入验证 Sharpe 选择，而它由于未能评分某些日期反而显得更好。以相同名称重新发布全覆盖
# 子集，会取代已声明的代次；该沿革记录了哪些成员退出候选集合及其原因。
#
# 如果每个检查点都覆盖了应评分的日期，成员清单就不会变化，登记表会返回已发布快照，而不写入第二个代次。本次正是这种
# 情形，因此重跑本 notebook 不会产生新的沿革记录，也不会执行任何操作。

# %%
_full_coverage = set(coverage.filter("full_coverage")["prediction_hash"].to_list())
_declared = tuple(population.members)
_selectable = [member for member in _declared if member in _full_coverage]
if not _selectable:
    raise RuntimeError("no checkpoint covered its dates; there is nothing to publish")
if len(_selectable) != len(_declared):
    population = OfficialPopulation.create(
        study,
        name=population.name,
        member_kind="prediction",
        members=_selectable,
        supersedes=population.hash,
    )
print(
    f"population {population.name}: {len(_selectable)} of {len(_declared)} declared prediction "
    "sets are selectable"
)

# %% [markdown]
# **菜单声明与登记表内容的核对。**这项检查在此处执行，而不是拟合之前，原因有二。本 notebook 本身就是其中一个条目，
# 因此若在第 4 节拟合前检查，就会在正在拟合 NLinear 的那次运行中将它报告为从未拟合。另外，`training_runs` 中的一行
# 并不等于一个已拟合配置：运行中断后会留下记录；只针对一个标签缩小范围的运行也会留下一条无法说明其他标签情况的记录。
# 菜单项声明的标签-配置对，只有在其预测集已登记并列入当前生效的模型群体时，才算完成拟合；这也是
# [`14_backtest`](14_backtest.ipynb) 搜索成员时采用的同一标准。

# %%
_menu_pairs = set(
    load_model_configs(study, "deep_learning").select("config_name", "label").unique().iter_rows()
)
_registered = load_model_ic(
    ["deep_learning"], case_studies=[CASE_STUDY_ID], require_full_coverage=False
)
_in_force, _in_force_notes = prediction_members_in_force(study)
if _in_force is not None:
    _registered = _registered.filter(pl.col("prediction_hash").is_in(list(_in_force)))
for _note in _in_force_notes:
    print(f"  note: {_note}")
_fitted_pairs = set(_registered.select("config_name", "label").unique().iter_rows())
_unfitted = sorted(_menu_pairs - _fitted_pairs)
print(f"deep_learning menu: {len(_menu_pairs)} configuration-label pairs")
print(f"published and scored in this registry: {len(_menu_pairs & _fitted_pairs)}")
print(
    "declared and never fitted: "
    + (", ".join(f"{config}/{label}" for config, label in _unfitted) or "none")
)

# %% [markdown]
# <a id="6-the-learning-curve"></a>
#
# ## 6. 学习曲线
#
# 各训练轮次检查点上的验证 IC。峰值用琥珀色表示；由于覆盖率不完整而未发布的检查点用铜色表示。曲线先升后降，表示
# 模型先拟合验证折、随后对其过拟合；曲线平坦，则说明训练轮数从来不是决定性选择。

# %%
_epochs = checkpoints["checkpoint_value"].cast(pl.Int64).to_list()
_ics = checkpoints["ic_mean_daily"].to_list()
_days = checkpoints["ic_n_days"].to_list()
_colors = [
    COLORS["amber"]
    if epoch == PEAK_EPOCH
    else (COLORS["copper"] if epoch in partial_epochs else COLORS["blue"])
    for epoch in _epochs
]
fig_lc = go.Figure(
    go.Scatter(
        x=_epochs,
        y=_ics,
        mode="lines+markers+text",
        line=dict(color=COLORS["silver_muted"], width=1.5),
        marker=dict(
            color=_colors,
            size=[16 if epoch == PEAK_EPOCH else 11 for epoch in _epochs],
            line=dict(color="white", width=1),
        ),
        text=[
            f"{days:.0f}d" if epoch == PEAK_EPOCH or days < FULL_DAYS else ""
            for epoch, days in zip(_epochs, _days, strict=True)
        ],
        textposition="top center",
        showlegend=False,
    )
)
fig_lc.add_vline(x=PEAK_EPOCH, line=dict(color=COLORS["amber"], width=1, dash="dot"))
fig_lc.update_layout(
    title=(
        f"Validation IC by checkpoint; peak at epoch {PEAK_EPOCH}"
        + (f", partial epochs {partial_epochs} excluded" if partial_epochs else "")
    ),
    height=500,
    width=1000,
    margin=dict(t=70),
    title_font=dict(size=15),
)
fig_lc.update_xaxes(title_text="Training epoch (checkpoint)")
fig_lc.update_yaxes(title_text="Mean cross-sectional IC (validation)")
fig_lc.show()

# %% [markdown]
# <a id="7-against-the-flat-feature-baselines"></a>
#
# ## 7. 与扁平特征基线比较
#
# 将峰值检查点与线性模型和梯度提升模型的领先配置比较。本 notebook 的目的就在于此：把同一段历史作为序列读取，
# 相比把它作为多列交给模型，是否能带来额外信息。
#
# 每个模型系列存储的 IC 都是在各自样本上计算的，而这些样本并不相同：序列模型的资格条件会剔除扁平模型保留的预热行，
# 因此同一日期在各模型系列中可能对应不同的横截面。日期数相同也无法解决这个问题。因此，三个预测集会按精确的
# `(symbol, timestamp)` 键求交集，并在三者共有的行上重新计算每日排序 IC——这个样本比任何模型系列自身的样本都小，
# 但只有它能让三者构成一次比较。

# %%
_missing = [name for name, phash in baseline_hashes.items() if not phash]
if _missing:
    raise RuntimeError(
        f"no prediction_hash registered for {_missing}, so their rows cannot be intersected "
        "with this notebook's; re-run the stage that published them"
    )

_frames = {
    name: load_predictions(CASE_STUDY_ID, prediction_hash=phash)
    for name, phash in baseline_hashes.items()
}
_frames[f"NLinear ({CONFIG_NAME})"] = load_predictions(CASE_STUDY_ID, prediction_hash=PEAK_PHASH)
_empty = [name for name, frame in _frames.items() if frame.is_empty()]
if _empty:
    raise RuntimeError(f"no prediction rows on disk for {_empty}; the comparison cannot be made")

COMMON_IC, COMMON_DAYS, COMMON_ROWS = common_sample_daily_ic(_frames)
if not COMMON_IC:
    raise RuntimeError(
        "the three prediction sets share no (symbol, timestamp) rows, so there is no sample "
        "on which they can be compared"
    )
print(f"Common sample: {COMMON_ROWS:,} rows on {COMMON_DAYS:,} dates")
for _name, _ic in COMMON_IC.items():
    print(f"  {_name}: IC={_ic:+.4f} on the shared rows")

# 图表按固定顺序呈现，但只显示模型群体实际包含的成员。缩小范围的运行——例如冒烟配置，或限定为单个模型系列的拟合——
# 不会发布线性或 GBM 领先配置；如果把标签列表写成固定字面量，就会在展示单元中引发 KeyError，而无法基于已有结果作比较。
_SELF = f"NLinear ({CONFIG_NAME})"
_labels = [name for name in ["Ridge (Ch11)", "GBM (Ch12)", _SELF] if name in COMMON_IC]
_missing = [name for name in ["Ridge (Ch11)", "GBM (Ch12)"] if name not in COMMON_IC]
if _missing:
    print(
        f"No {' or '.join(_missing)} baseline in this population, so the chart compares "
        f"{len(_labels)} of 3 families. The cross-chapter comparison needs a canonical run."
    )
_vals = [COMMON_IC[name] for name in _labels]
fig_cmp = go.Figure(
    go.Bar(
        x=_labels,
        y=_vals,
        marker=dict(
            color=[
                {"Ridge (Ch11)": COLORS["slate"], "GBM (Ch12)": COLORS["copper"]}.get(
                    name, COLORS["blue"]
                )
                for name in _labels
            ],
            # 无论缺失的模型系列被移除后本 notebook 的模型排在何处，琥珀色描边都会标记它。
            line=dict(color=COLORS["amber"], width=[3 if n == _SELF else 0 for n in _labels]),
        ),
        text=[f"{value:+.4f}" for value in _vals],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    )
)
fig_cmp.update_layout(
    title="Peak-checkpoint IC by family, measured on the same validation dates",
    height=500,
    width=1000,
    margin=dict(t=70),
    title_font=dict(size=15),
)
fig_cmp.update_xaxes(title_text="Model (validation leader per family)")
fig_cmp.update_yaxes(title_text="Peak-checkpoint cross-sectional IC (validation)")
fig_cmp.show()

# %% [markdown]
# <a id="8-is-the-average-stable-across-time"></a>
#
# ## 8. 平均值在时间上是否稳定？
#
# 上面的主要 IC 是验证期内所有日期的均值，并汇总了各折；即使其中很长一段时期为负，平均值也可能为正。逐折拆分会按
# 折重新划分同一批观测，因此可以区分两种模型：一种优势较弱但稳定，另一种则由单独一折支撑其均值。这两个数字不是
# 同一统计量：各折向汇总均值贡献的日期数不同，因此下方各折的 IC 取平均后不会等于它。

# %% tags=["results"]
folds = (
    Result.open(study, PEAK_PHASH, include_preview=EXECUTION_TIER == "preview")
    .folds()
    .select("fold_id", "ic", "n_entities")
    .sort("fold_id")
)
print(f"Per-fold validation IC ({CONFIG_NAME} @ epoch {PEAK_EPOCH}):")
print(folds)
NEGATIVE_FOLDS = int(folds.filter(pl.col("ic") < 0).height)
print(f"\n  Folds with negative IC: {NEGATIVE_FOLDS} of {folds.height}")
print(f"  Peak-IC prediction_hash: {PEAK_PHASH}")

# %% [markdown]
# <a id="9-what-to-notice"></a>
#
# ## 9. 观察要点

# %%
_coverage_text = (
    f"All {checkpoints.height} checkpoints cover {FULL_DAYS:.0f} validation dates."
    if not partial_epochs
    else f"Checkpoints at epochs {partial_epochs} were not published, on partial coverage."
)
# 说明文字中提到的基线来自模型群体，而不是固定写死的名称；图表标签也出于同样的原因动态生成：如果句子中写了本次
# 运行并未拟合的模型名称，这句话就会悄悄过时。
_present = [
    f"{name.split(' (')[0]} **{COMMON_IC[name]:+.3f}**" for name in _labels if name != _SELF
]
_baseline_clause = (
    "against " + " and ".join(_present)
    if _present
    else "with no flat-feature baseline in this population to compare against"
)

display(
    Markdown(
        f"""
- **The simplest sequence model is measured against the flat-feature families on rows all three
  actually share** - {COMMON_ROWS:,} of them across {COMMON_DAYS:,} dates, intersected on
  `(symbol, timestamp)` and recomputed rather than assumed comparable. On that common sample the
  peak checkpoint scores **{COMMON_IC[_SELF]:+.3f}**, {_baseline_clause}. Its own
  mean daily IC over the whole validation sample is **{PEAK_IC:+.3f}** at epoch
  **{PEAK_EPOCH}**.
- **Coverage is comparable across the checkpoint choice.** {_coverage_text} The guard stays
  necessary either way: a collapsed checkpoint scores on fewer dates and can look better for it.
- **The average is not the whole story.** The peak checkpoint is negative in
  **{NEGATIVE_FOLDS} of {folds.height}** validation folds. The holdout is not read here; it is
  evaluated once, after the development-stage selection is fixed.

**Next**: [`11_latent_factors`](11_latent_factors.ipynb) tests whether explicit factor
  structure organizes the cross-section more effectively.
**Book**: Chapter 13, Section 13.8 (Case Study Results).
"""
    )
)
