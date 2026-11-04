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
# <a id="lstm-for-etf-cross-asset-momentum"></a>
#
# # 用于 ETF 跨资产动量的 LSTM
#
# LSTM 要回答的是：在前面各阶段已经提供给每个模型的手工构造回看特征之外，学习到的时间状态还能否提供额外信息。
# 它将每只基金的特征历史作为序列而不是单行读取，因此，如果观测值的*顺序*中存在扁平特征向量无法表达的结构，
# 这种模型系列就应当能够发现它。
#
# **学习目标**
# - 声明一个序列模型群体，并在开始拟合前将其与数据解析匹配
# - 在不读取留出集的前提下，基于验证折调整训练轮次检查点；使用完整覆盖率检查，排除某些折上预测已坍缩的检查点
# - 在同一横截面上，将结果与线性模型和梯度提升模型的领先配置进行比较
#
# **书中参考**：第 13 章第 13.8 节（案例研究结果）
#
# **前置条件**：[`06_linear`](06_linear.ipynb) 和 [`07_gbm`](07_gbm.ipynb) 已拟合本模型要与之比较的模型群体。

# %%
"""在滚动前推各折上拟合已声明的 ETF 序列模型群体。"""

import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display

from case_studies.research import (
    Result,
    load_model_configs,
    model_requests,
    open_study,
    population_supersedes,
    primary_label,
    resolved_model_plan,
    run_model_population,
    split_retired_members,
)
from case_studies.utils.analytics import load_best_ic_per_family, load_model_ic
from case_studies.utils.model_analysis import common_sample_daily_ic, load_predictions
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
SUPERSEDES_POPULATION: str = "live"
DEVICE: str = ""

# %%
study = open_study(
    CASE_STUDY_ID,
    execution_tier=EXECUTION_TIER,
    workspace=WORKSPACE or None,
    entry_point="09_dl_lstm",
)
PRIMARY_LABEL = primary_label(study)

# %% [markdown]
# <a id="1-which-models-and-on-what"></a>
#
# ## 1. 拟合哪些模型，以及使用什么数据
#
# 训练菜单为本案例研究声明了完整的 `deep_learning` 模型系列。本 notebook 拟合其中的循环网络；
# [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) 拟合 mixer，它运行在不同后端上，因此单独放置的原因是后端不同，而非模型不同。
#
# **菜单还声明了第三种架构 `nlinear`，但没有 notebook 对其进行拟合。**这里让它保持未拟合，而不是悄悄添加：
# 在迁移提交中拟合它会扩大已发布模型群体；一个已声明却从未拟合的配置是需要报告的发现，而不是无关细节。这就是
# 本次运行使用自己的模型群体名称，而不发布到整个模型系列名称下的原因。

# %%
SEQUENCE_CONFIGS = ("lstm_h64",)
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
# 全覆盖是在每个模型系列内部判断，而非跨系列判断。如果某个模型系列表现最好的运行中途失败，该系列会以自身较低的
# 覆盖标准仍报告一个全覆盖领先配置，因此两个模型系列按各自标准都完整，却可能在不同时间窗口上评分，而报告中并未
# 显示这一点。即使日期*数量*相同，也不能据此解决问题：序列模型会丢弃扁平模型保留的预热行，因此同一日期在各系列
# 中可能包含不同的横截面。第 7 节会因此按精确的 `(symbol, timestamp)` 键求三个预测集的交集，并在共有数据上重新
# 计算 IC，而不是直接假定它们可比。

# %%
prior_baselines = {}
baseline_days = {}
baseline_hashes = {}
# `load_best_ic_per_family` 读取不包含沿革信息的指标目录：当 `06_linear` 或 `07_gbm` 重新拟合时，被替换的那一代
# 仍会保留为已评分且完整的记录；因此这里读回的模型系列领先配置可能已经退役。这样，第 7 节就会将本网络与发布者
# 已不再认可的基线进行比较。`split_retired_members` 则会查询模型群体沿革。
#
# 排除操作在每个模型系列取最大值之前执行，而非之后。若对返回的数据框再过滤，只要 IC 最高的行恰好已退役，整个模型
# 系列就会被丢弃——此时在役的次优配置也已经不在结果中；而第 7 节按名称查找基线，因此不会退回次优配置，而是直接
# 报错。退役行以名称列出，而不是只计数，因此上游基线发生变化、重新拟合时能够看出来。
_candidates = load_model_ic(["linear", "gbm"], case_studies=[CASE_STUDY_ID])
_retired = split_retired_members(study, _candidates).retired
if not _retired.is_empty():
    print("Retired by their publisher, excluded before the family leaders are taken:")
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
        baseline_days[name] = row["ic_n_days"]
        baseline_hashes[name] = row.get("prediction_hash")

if prior_baselines:
    for name, ic in prior_baselines.items():
        days = baseline_days[name]
        scored = f" over {days:.0f} validation dates" if days is not None else ""
        print(f"  {name}: IC={ic:+.4f}{scored}" if ic is not None else f"  {name}: IC=n/a")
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
# `SUPERSEDES_POPULATION` 指明本次运行要取代的模型群体快照；某名称一旦发布过，若不提供此声明，登记表就会拒绝写入。
# 下方的声明会使某一代模型退役：它是在序列运行器的身份仍为其源文件哈希、尚未成为声明版本时拟合的。
#
# 该哈希是已提交的源代码，因此对每位读者而言都会不匹配：`run_log/` 被 git 忽略，干净克隆中没有用于保存它的
# `official_populations` 表。`population_supersedes` 会依据当前登记表解析该声明，在没有任何对象需要退役时不提供此值，
# 因此一个提交的值既适用于作者重新拟合，也适用于读者首次运行。

# %%
population_name = POPULATION_NAME or "etfs-lstm-validation-v1"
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
checkpoints = (
    execution.catalog_rows.select(
        "config_name", "label", "complete", "checkpoint_value", "n_folds", "prediction_hash"
    )
    .join(_daily, on="prediction_hash", how="inner")
    .filter(pl.col("label") == PRIMARY_LABEL)
    .join(
        plan.filter(pl.col("label") == PRIMARY_LABEL).select(
            "config_name", pl.col("eligible_dates").alias("expected_days")
        ),
        on="config_name",
        how="left",
    )
    # 根据已解析的资格信息中该配置应当评分的日期进行比较，而不是根据其自身网格实际达到的最好结果。如果网格中每个
    # 检查点都漏掉相同日期，那么其中的最大值本身也不完整；将其称作全覆盖，就会把截断的覆盖率发布为完整结果。
    .with_columns((pl.col("ic_n_days") == pl.col("expected_days")).alias("full_coverage"))
    .sort("checkpoint_value")
)
if checkpoints.is_empty():
    raise RuntimeError(f"no registered checkpoints for {CASE_STUDY_ID}/{PRIMARY_LABEL}")
if not checkpoints["complete"].all():
    raise RuntimeError("an incomplete checkpoint is registered; the population cannot be read")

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
    print(f"Not published, partial coverage: epochs {partial_epochs}")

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
        + (f", partial epochs {partial_epochs} not published" if partial_epochs else "")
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
# 只有三个数值描述的是同一批行，这种比较才有意义；第 2 节说明了这一点为何无法保证。日期数相同也不够：序列模型的
# 资格条件会剔除扁平模型保留的预热行，因此同一日期在各模型系列中可能对应不同的横截面，而且每个系列存储的 IC 都是
# 在各自样本上计算的。
#
# 因此，图中绘制的不是已存储的数值。三个预测集按精确的 `(symbol, timestamp)` 键求交集，再在三者共有的行上重新计算
# 每日排序 IC。这是一个不同于任何模型系列自身样本的、更小的样本，而这正是目的所在：只有在这个样本上，三者才构成
# 一次比较，而不是三次各自的比较。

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
_frames[f"LSTM ({CONFIG_NAME})"] = load_predictions(CASE_STUDY_ID, prediction_hash=PEAK_PHASH)
_empty = [name for name, frame in _frames.items() if frame.is_empty()]
if _empty:
    raise RuntimeError(f"no prediction rows on disk for {_empty}; the comparison cannot be made")

COMMON_IC, COMMON_DAYS, COMMON_ROWS = common_sample_daily_ic(_frames)
if not COMMON_IC:
    raise RuntimeError(
        "the three prediction sets share no (symbol, timestamp) rows, so there is no sample "
        "on which they can be compared"
    )
print(
    f"Common sample: {COMMON_ROWS:,} rows on {COMMON_DAYS:,} dates "
    f"(each family's own full-coverage count was {FULL_DAYS:.0f})"
)
for _name, _ic in COMMON_IC.items():
    print(f"  {_name}: IC={_ic:+.4f} on the shared rows")

_labels = ["Ridge (Ch11)", "GBM (Ch12)", f"LSTM ({CONFIG_NAME})"]
_vals = [COMMON_IC[name] for name in _labels]
fig_cmp = go.Figure(
    go.Bar(
        x=_labels,
        y=_vals,
        marker=dict(
            color=[COLORS["slate"], COLORS["copper"], COLORS["blue"]],
            line=dict(color=COLORS["amber"], width=[0, 0, 3]),
        ),
        text=[f"{value:+.4f}" for value in _vals],
        textposition="outside",
        cliponaxis=False,
        showlegend=False,
    )
)
fig_cmp.update_layout(
    title=f"Daily IC on {COMMON_ROWS:,} rows ({COMMON_DAYS:,} dates) all three families share",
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
# 报告的 IC 是各折的平均值，即使其中大多数分项为负，平均值也可能为正。逐折拆分结果可以区分两种模型：一种优势较弱
# 但稳定，另一种则由单独一折支撑其均值。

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
display(
    Markdown(
        f"""
- **The sequence model is measured against the flat-feature families on rows all three
  actually share** - {COMMON_ROWS:,} of them across {COMMON_DAYS:,} dates, intersected on
  `(symbol, timestamp)` and recomputed rather than assumed comparable. On that common sample the
  peak checkpoint scores **{COMMON_IC[f"LSTM ({CONFIG_NAME})"]:+.3f}**, against Ridge
  **{COMMON_IC["Ridge (Ch11)"]:+.3f}** and GBM **{COMMON_IC["GBM (Ch12)"]:+.3f}**. Its own
  full-sample IC is **{PEAK_IC:+.3f}** at epoch **{PEAK_EPOCH}**; the two differ because they
  are different samples.
- **Nothing here is chosen.** All **{PUBLISHED_CHECKPOINTS}** full-coverage checkpoints are
  published as candidates; the peak above is a diagnostic that says where training stopped
  helping. Selection happens in the evaluation stage, on validation backtest Sharpe.
- **Coverage is comparable across the checkpoint grid.** {_coverage_text} The guard stays
  necessary either way: a collapsed checkpoint scores on fewer dates and can look better for it.
- **The average is not the whole story.** The peak checkpoint is negative in
  **{NEGATIVE_FOLDS} of {folds.height}** validation folds. The holdout is not read here; it is
  evaluated once, after the development-stage selection is fixed.

**Next**: [`10_dl_tsmixer`](10_dl_tsmixer.ipynb) fits the other sequence architecture.
**Book**: Chapter 13, Section 13.8 (Case Study Results).
"""
    )
)
