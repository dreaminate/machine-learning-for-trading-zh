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
# <a id="us-equities-panel-what-the-fitted-models-are-worth-before-any-of-them-is-traded"></a>
#
# # 美国股票面板：交易前，这些拟合模型能说明什么
#
# 到此为止，已有八本笔记本为该面板拟合模型并写出验证预测。它们彼此没有查看对方的结果，也没有选择任何模型。本笔记本首次将这些结果放在一起读取——但仍不作选择，因为排序指标与策略是两个不同问题；后者由 [`16_backtest`](16_backtest.ipynb) 的回测决定。
#
# 本笔记本按以下顺序检查总体：
#
# 1. **总体是否完整？** 每本模型笔记本都会发布一个**具名预测集**：一份在拟合前写下、运行时必须填满的固定结果清单。若集合不完整，结果会看起来像一次规模较小的实验，而非失败的运行，因此此处首先确认每个具名集合都包含其承诺的全部成员。
# 2. **各模型对横截面的排序能力如何？** 使用信息系数衡量，并给出考虑重叠收益窗口所造成依赖性的区间。
# 3. **模型的排序能力是否稳定，还是来自某一个窗口？** 若一项配置只在一个折上表现出能力、其他折都没有，其均值就无法描述任何一个实际时期。
# 4. **两个模型是否真的不同？** 若两个模型族得分相近，且股票排序也相同，第二个模型就没有增加投资组合可以利用的信息。
# 5. **预测的不确定性有多大，且区间宽度是否校准？** 下游一个配置器会据此调整仓位；若区间持续过窄，仓位就会过大。
# 6. **因果估计说明什么，为何要与上述结果分开读取？**
#
# **关于衡量内容的说明。** **信息系数**是对某一日期上参与评分的股票进行横截面比较，计算模型预测值与股票随后实际收益之间的秩相关。它说明模型是否正确排列了横截面，但不说明按该顺序交易的策略会赚多少；在三千只股票的面板上，两者之间的差距来自换手率。
#
# **学习目标。** 完成本笔记本后，你将能够：
#
# - 说明为何模型比较必须基于事先固定的成员集合，以及若只比较碰巧完成的结果会掩盖什么。
# - 读取信息系数及其区间，并说明相比普通标准误，该区间还考虑了什么。
# - 区分在不同验证窗口中排序能力稳定的模型与均值由单一窗口支撑的模型。
# - 判断得分相近的两个模型何时携带相同信息、何时不同，并说明为何应在共有日期上取平均进行比较。
# - 解释基于历史残差校准的预测区间能保证什么、不能保证什么，以及这对按区间宽度调整仓位的配置器为何重要。
# - 说明因果估计为何不能与预测得分并列排序。
#
# **教材对应内容**：第 11 至 15 章介绍模型解释；第 16 章介绍这些结果接下来的用途。
#
# **先修要求**：模型笔记本——[`06_linear`](06_linear.ipynb) 至 [`13b_ipca`](13b_ipca.ipynb)——已发布验证结果和下方将读取的具名集合；[`14_causal_dml`](14_causal_dml.ipynb) 也已生成最后一节要读取的因果结果。
#
# **写出内容**：无。本笔记本只读运行日志，也不作选择。

# %%
"""只读解读建模笔记本已发布的结果集。"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series

from case_studies.research import (
    CandidateSet,
    CausalResult,
    OfficialPopulation,
    PredictionResult,
    Study,
    open_study,
)
from case_studies.utils.backtest_runner import normalize_prediction_columns
from case_studies.utils.insight_chapter import conformal_coverage_for_selected_prediction
from case_studies.utils.registry import canonical_json, load_prediction_metrics
from utils.style import COLORS, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
EXECUTION_TIER = "canonical"
WORKSPACE = "experiments"
PREVIEW_LABELS = []
PREVIEW_FAMILIES = []
PREVIEW_CONFIG_NAMES = []
PREVIEW_MAX_PREDICTIONS = 0
PREVIEW_MAX_DIAGNOSTICS = 0
PREDICTION_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-v1",
    "us-equities-fwd-ret-5d-linear-v1",
    "us-equities-fwd-ret-21d-linear-v1",
    "us-equities-fwd-ret-1d-gbm-v1",
    "us-equities-fwd-ret-5d-gbm-v1",
    "us-equities-fwd-ret-21d-gbm-v1",
    "us-equities-fwd-ret-1d-tabular-dl-v1",
    "us-equities-fwd-ret-1d-nlinear-v1",
    "us-equities-fwd-ret-1d-lstm-v1",
    "us-equities-fwd-ret-1d-pca-v1",
    "us-equities-fwd-ret-1d-ipca-v1",
]

# %% tags=["parameters"]
OFFICIAL_POPULATION_NAMES = [
    "us-equities-linear-checkpoints-v1",
    "us-equities-gbm-checkpoints-v1",
    "us-equities-tabular-dl-checkpoints-v1",
    "us-equities-nlinear-checkpoints-v1",
    "us-equities-lstm-checkpoints-v1",
    "us-equities-pca-checkpoints-v1",
    "us-equities-ipca-checkpoints-v1",
]

# %% tags=["parameters"]
DIAGNOSTIC_SET_NAMES = [
    "us-equities-fwd-ret-1d-linear-diagnostics-v1",
    "us-equities-fwd-ret-5d-linear-diagnostics-v1",
    "us-equities-fwd-ret-21d-linear-diagnostics-v1",
    "us-equities-fwd-ret-1d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-5d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-21d-gbm-diagnostics-v1",
    "us-equities-fwd-ret-1d-tabular-dl-diagnostics-v1",
    "us-equities-fwd-ret-1d-nlinear-diagnostics-v1",
    "us-equities-fwd-ret-1d-lstm-diagnostics-v1",
    "us-equities-fwd-ret-1d-pca-diagnostics-v1",
    "us-equities-fwd-ret-1d-ipca-diagnostics-v1",
]
CAUSAL_LABELS = ["fwd_ret_1d"]

# %% [markdown]
# <a id="1-opening-the-named-sets-and-checking-each-is-whole"></a>
#
# ## 1. 打开具名集合，并检查每个集合是否完整
#
# 结果只有在验证集、当前执行层级下覆盖其身份所承诺的每个股票-日期-折后，才纳入比较。若覆盖更少，它不是表现较弱的候选，而是在不同样本上测量的候选；将其与其他结果一起取平均，就会使排序反映谁完成了运行，而非谁排序能力更强。

# %% tags=["results"]
preview_filters = bool(PREVIEW_LABELS or PREVIEW_FAMILIES or PREVIEW_CONFIG_NAMES)
if EXECUTION_TIER == "canonical":
    if preview_filters or PREVIEW_MAX_PREDICTIONS or PREVIEW_MAX_DIAGNOSTICS:
        raise ValueError("Canonical analysis cannot declare preview reductions")
    for names, field in (
        (PREDICTION_SET_NAMES, "PREDICTION_SET_NAMES"),
        (DIAGNOSTIC_SET_NAMES, "DIAGNOSTIC_SET_NAMES"),
        (OFFICIAL_POPULATION_NAMES, "OFFICIAL_POPULATION_NAMES"),
    ):
        if not names or len(names) != len(set(names)):
            raise ValueError(f"{field} must contain unique names")
    # 若某个模型族同时出现在两张名单中，说明它没有有界集合，会以完整集合作为替代，因此
    # 第 4 至第 6 节会载入完整总体。此处检查这一点是因为它只取决于两张名单，
    # 不需要查询注册表。
    shared_names = sorted(set(DIAGNOSTIC_SET_NAMES) & set(PREDICTION_SET_NAMES))
    if shared_names:
        raise ValueError(
            f"these names are declared as both the full and the bounded set: {shared_names}"
        )
    study = Study.open(CASE_STUDY_ID)
elif EXECUTION_TIER == "preview":
    if not preview_filters or PREVIEW_MAX_PREDICTIONS < 1 or PREVIEW_MAX_DIAGNOSTICS < 1:
        raise ValueError(
            "Preview analysis requires a catalog filter and explicit prediction limits"
        )
    if PREVIEW_MAX_DIAGNOSTICS > PREVIEW_MAX_PREDICTIONS:
        raise ValueError("Preview diagnostics cannot exceed the preview prediction population")
    study = open_study(
        CASE_STUDY_ID,
        execution_tier=EXECUTION_TIER,
        workspace=Path(os.environ.get("ML4T_OUTPUT_DIR") or WORKSPACE),
    )
else:
    raise ValueError(f"Unsupported execution tier: {EXECUTION_TIER!r}")

include_preview = EXECUTION_TIER == "preview"
# 指标从执行层级对应的存储中读取。预览运行会将结果行写入隔离注册表，
# 同时仍从已发布研究中读取标签和特征，因此查询必须指向这些结果实际写入的
# 注册表，而非已发布研究的注册表。
metrics_case_dir = study.storage_root(EXECUTION_TIER)
prediction_sets = ()
diagnostic_sets = ()
official_populations = ()

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    prediction_sets = tuple(CandidateSet.one(study, name=name) for name in PREDICTION_SET_NAMES)
    diagnostic_sets = tuple(CandidateSet.one(study, name=name) for name in DIAGNOSTIC_SET_NAMES)
    official_populations = tuple(
        OfficialPopulation.one(study, name=name) for name in OFFICIAL_POPULATION_NAMES
    )
    for population in official_populations:
        if population.member_kind != "prediction":
            raise ValueError(f"{population.hash} is not a prediction population")
        population.require_complete()

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    identity_protocol_fields = {"label_artifact", "feature_artifacts", "cv"}
    for declared_set in (*prediction_sets, *diagnostic_sets):
        if declared_set.member_kind != "prediction":
            raise ValueError(f"{declared_set.hash} contains {declared_set.member_kind} results")
        comparable_fields = set(declared_set.comparison_contract.get("comparable_fields", ()))
        variable_identity_fields = identity_protocol_fields & comparable_fields
        if variable_identity_fields:
            raise ValueError(
                f"{declared_set.hash} varies identity fields {sorted(variable_identity_fields)}"
            )
        declared_protocol = declared_set.comparison_contract.get("protocol", {})
        missing_identity_fields = {
            field for field in identity_protocol_fields if not declared_protocol.get(field)
        }
        if missing_identity_fields:
            raise ValueError(
                f"{declared_set.hash} lacks identity fields {sorted(missing_identity_fields)}"
            )
        if (
            declared_protocol.get("split") != "validation"
            or declared_protocol.get("execution_tier") != "canonical"
        ):
            raise ValueError(f"{declared_set.hash} is not a canonical validation set")

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    prediction_members = tuple(
        member for declared_set in prediction_sets for member in declared_set.members
    )
    diagnostic_members = tuple(
        member for declared_set in diagnostic_sets for member in declared_set.members
    )
    prediction_set_by_member = {
        member: declared_set.name
        for declared_set in prediction_sets
        for member in declared_set.members
    }
    if len(prediction_members) != len(set(prediction_members)):
        raise ValueError("full prediction sets overlap")
    if len(diagnostic_members) != len(set(diagnostic_members)):
        raise ValueError("diagnostic prediction sets overlap")
    if not set(diagnostic_members) <= set(prediction_members):
        raise ValueError("diagnostic results must be members of the full prediction sets")
    official_members = tuple(
        member for population in official_populations for member in population.members
    )
    if len(official_members) != len(set(official_members)):
        raise ValueError("official checkpoint populations overlap")
    if set(official_members) != set(prediction_members):
        raise ValueError("official checkpoint population differs from the full prediction sets")

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    for diagnostic_set in diagnostic_sets:
        diagnostic_protocol = canonical_json(diagnostic_set.comparison_contract["protocol"])
        matching_full_sets = [
            full_set
            for full_set in prediction_sets
            if canonical_json(full_set.comparison_contract["protocol"]) == diagnostic_protocol
            and set(diagnostic_set.members) <= set(full_set.members)
        ]
        if len(matching_full_sets) != 1:
            raise ValueError(
                f"{diagnostic_set.hash} resolved {len(matching_full_sets)} matching full sets"
            )
        # 上方的 `<=` 用来确定本集合来自哪个完整集合，并确认无需缩小范围，因为集合是自己的子集。
        # 只发布一个成员的模型族没有可缩小的对象，因此
        # 仅当完整集合包含多个成员时才使用严格不等式。
        full_members = set(matching_full_sets[0].members)
        if len(full_members) > 1 and set(diagnostic_set.members) == full_members:
            raise ValueError(
                f"{diagnostic_set.name} bounds nothing: it is all {len(full_members)} members of "
                f"{matching_full_sets[0].name}"
            )

# %% tags=["results"]
if EXECUTION_TIER == "canonical":
    set_rows = [
        {
            "role": role,
            "name": declared_set.name,
            "set_hash": declared_set.hash,
            "members": len(declared_set.members),
        }
        for role, declared_sets in (
            ("strategy handoff", prediction_sets),
            ("bounded diagnostics", diagnostic_sets),
        )
        for declared_set in declared_sets
    ]
else:
    preview_selection = study.predictions.table(include_preview=True).filter(
        (pl.col("execution_tier") == "preview")
        & (pl.col("split") == "validation")
        & pl.col("complete")
    )
    if PREVIEW_LABELS:
        preview_selection = preview_selection.filter(pl.col("label").is_in(PREVIEW_LABELS))
    if PREVIEW_FAMILIES:
        preview_selection = preview_selection.filter(pl.col("family").is_in(PREVIEW_FAMILIES))
    if PREVIEW_CONFIG_NAMES:
        preview_selection = preview_selection.filter(
            pl.col("config_name").is_in(PREVIEW_CONFIG_NAMES)
        )
    preview_selection = preview_selection.sort(
        "label", "family", "config_name", "checkpoint_value", "prediction_hash"
    ).head(PREVIEW_MAX_PREDICTIONS)
    if preview_selection.is_empty():
        raise ValueError("Preview analysis selection is empty")

# %% tags=["results"]
if EXECUTION_TIER == "preview":
    prediction_members = tuple(preview_selection.get_column("prediction_hash"))
    diagnostic_members = prediction_members[:PREVIEW_MAX_DIAGNOSTICS]
    preview_group_by_member = {
        row["prediction_hash"]: f"preview:{row['label']}:{row['cv_identity']}"
        for row in preview_selection.iter_rows(named=True)
    }
    prediction_set_by_member = dict(preview_group_by_member)
    set_rows = [
        {
            "role": role,
            "name": name,
            "set_hash": None,
            "members": len(members),
        }
        for role, name, members in (
            ("strategy handoff", "preview-selection", prediction_members),
            ("bounded diagnostics", "preview-diagnostics", diagnostic_members),
        )
    ]

set_table = pl.DataFrame(set_rows)
set_table

# %% [markdown]
# <a id="2-every-result-complete-and-scored-where-it-said-it-would-be"></a>
#
# ## 2. 确认每项结果完整，并在声明的范围内评分
#
# 一个模型训练 200 轮，与同一模型训练到第 50 轮，是两个候选结果，而非同一候选被测量两次，因此下方的检查点会始终随配置保留。目录会同时保存两者及生成它们的哈希；只有确认覆盖率后才会计算指标——在本笔记本中，基于不完整集合计算出的指标会看起来完全正常，这是最容易误导的一项结果。

# %% tags=["results"]
catalog_rows = []
prediction_results = {}
prediction_identities = set()

# %% tags=["results"]
for prediction_hash in prediction_members:
    result = study.results.open(prediction_hash, include_preview=include_preview)
    if not isinstance(result, PredictionResult):
        raise TypeError(f"{prediction_hash} is not a prediction result")
    if result.execution_tier != EXECUTION_TIER or not result.complete:
        raise ValueError(f"{prediction_hash} is not a complete {EXECUTION_TIER} result")

    record = result.registry_record()
    if record["split"] != "validation":
        raise ValueError(f"{prediction_hash} is not a validation result")
    if not record["checkpoint_kind"]:
        raise ValueError(f"{prediction_hash} has no checkpoint kind")
    coverage = result.coverage()
    if coverage is None or coverage["status"] != "complete":
        raise ValueError(f"{prediction_hash} has incomplete coverage")

    training = study.results.open(record["training_hash"], include_preview=include_preview)
    specification = training.spec()
    identity = (
        record["training_hash"],
        record["checkpoint_kind"],
        record["checkpoint_value"],
    )
    if identity in prediction_identities:
        raise ValueError("prediction set repeats a configuration-checkpoint identity")
    prediction_identities.add(identity)
    catalog_rows.append(
        {
            "prediction_hash": prediction_hash,
            "training_hash": record["training_hash"],
            "compatible_set": prediction_set_by_member[prediction_hash],
            "family": specification["family"],
            "config_name": specification["config_name"],
            "label": specification["label"],
            "checkpoint_kind": record["checkpoint_kind"],
            "checkpoint_value": record["checkpoint_value"],
            "n_predictions": coverage["n_actual"],
            "n_folds": coverage["n_folds_actual"],
        }
    )
    prediction_results[prediction_hash] = result

# %% tags=["results"]
catalog = pl.DataFrame(catalog_rows).sort(
    ["label", "family", "config_name", "checkpoint_kind", "checkpoint_value", "prediction_hash"]
)
catalog

# %% [markdown]
# <a id="3-how-well-each-model-ranks-the-cross-section"></a>
#
# ## 3. 各模型对横截面的排序能力
#
# 在每个决策日，先按模型预测值为股票排名，再按它们随后实际取得的收益排名，计算两组排名的相关性；这就是该日的**信息系数**。在验证期内对所有日期取平均，使每个日期的权重相同，无论当日横截面包含多少只股票。
#
# 该平均值周围的区间会比普通区间更宽，这是刻意的。若每天都测量未来五个交易日的收益，连续两次观测会共享其中四天，因此并非独立样本；普通标准误会高估数据中包含的信息量。此处使用的校正称为 **HAC**，即异方差和自相关一致校正；它会根据重叠窗口的影响扩大区间。

# %% tags=["results"]
metric_rows = []
required_metrics = {
    "ic_mean_daily",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_t_hac",
    "ic_p_hac",
    "ic_n_days",
    "ic_pct_positive",
}

for row in catalog.iter_rows(named=True):
    metrics = load_prediction_metrics(
        CASE_STUDY_ID,
        prediction_hash=row["prediction_hash"],
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact daily metrics for {row['prediction_hash']}")
    values = metrics.row(0, named=True)
    if any(values[name] is None or not np.isfinite(values[name]) for name in required_metrics):
        raise ValueError(f"non-finite daily metric for {row['prediction_hash']}")
    metric_rows.append({**row, **{name: values[name] for name in required_metrics}})

performance = pl.DataFrame(metric_rows).sort(
    ["label", "family", "config_name", "checkpoint_kind", "checkpoint_value", "prediction_hash"]
)
performance.select(
    "label",
    "family",
    "config_name",
    "checkpoint_kind",
    "checkpoint_value",
    "ic_mean_daily",
    "ic_ci_lo",
    "ic_ci_hi",
    "ic_n_days",
    "ic_pct_positive",
)

# %% [markdown]
# 总体包含数百个候选结果，因为每个检查点都是一个候选；若每个候选单独占图中一行，图表会长达数米。值得观察的有两项，且二者都看分布：
#
# **各模型族的整体位置。** 左侧面板按标签和模型族分列，展示每个候选结果的日均 IC。应观察该列点云的高度，而非单个点：若某模型族的整个点云都在零以上，说明它能够排列横截面；若点云跨过零，则不能说明这一点。
#
# **这些差异有多少是可测量的。** 右侧面板以相同的纵轴尺度展示每个候选结果区间的半宽。若某模型族的半宽与左侧点估计的离散程度相当，那么数据无法区分该族内的排序，即使表格已经整齐地排好。
#
# 两个面板都不用于选择；任何一个候选结果的准确区间都列在上表中。

# %% tags=["results"]
plot_performance = performance.with_columns(
    half_width=(pl.col("ic_ci_hi") - pl.col("ic_ci_lo")) / 2
)
columns = (
    plot_performance.select("label", "family").unique().sort("label", "family").rows(named=True)
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, column_name, axis_label in zip(
    axes,
    ("ic_mean_daily", "half_width"),
    ("Mean daily cross-sectional IC", "HAC interval half-width"),
    strict=True,
):
    for position, column in enumerate(columns):
        values = plot_performance.filter(
            (pl.col("label") == column["label"]) & (pl.col("family") == column["family"])
        ).get_column(column_name)
        # 在每列内部确定性地错开点位，使重叠候选仍可逐个计数；
        # 水平位置本身没有含义。
        jitter = (values.arg_sort().to_numpy() % 9 - 4) / 40
        ax.scatter(
            position + jitter,
            values.to_numpy(),
            alpha=0.45,
            s=16,
            color=COLORS["blue"],
            edgecolors="none",
        )
    ax.set_xticks(
        range(len(columns)),
        [f"{column['label']}\n{column['family']}" for column in columns],
        rotation=45,
        ha="right",
        fontsize=7,
    )
    ax.set_xlim(-0.5, len(columns) - 0.5)
    ax.set_ylabel(axis_label)
zero_line(axes[0])
axes[1].set_ylim(bottom=0)
add_message_title(
    axes[0],
    "Mean daily IC and interval half-width, by label and family",
    subtitle=(
        "One point per candidate; read the height of a column's cloud rather than any single point"
    ),
)
# 替代文本应统计而非断言：某模型族是否整体高于零是图表中的事实，
# 若图中没有分离却将其描述为已分离，就会被数据
# 推翻。
_clear = plot_performance.group_by("label", "family").agg(
    above=(pl.col("ic_ci_lo") > 0).sum(), total=pl.len()
)
_n_any = int((_clear.get_column("above") > 0).sum())
show_with_alt(
    fig,
    "Two strip plots side by side, one column per label and model family, sharing that column "
    "order. The left panel places every candidate at its mean daily cross-sectional information "
    "coefficient, with a dashed line at zero; the right places the same candidates at the "
    "half-width of their heteroskedasticity-and-autocorrelation-consistent interval, on an axis "
    "starting at zero. Points are spread horizontally within a column so overlapping candidates "
    f"stay visible. Counted from the underlying frame, {_n_any} of {_clear.height} label-family "
    "columns hold at least one candidate whose interval lies entirely above zero.",
)

# %% [markdown]
# <a id="4-whether-that-ranking-ability-holds-across-windows"></a>
#
# ## 4. 排序能力是否能跨窗口保持
#
# 十六个窗口的平均值无法说明这十六折是否一致。每折是市场的不同一年，报价股票集合也不同；因此，因子模型可能只在其中少数几折上能较好地排列横截面，而在其余折中毫无作用，最后仍得到看起来不错的均值。
#
# 逐折数值从注册表读取，而不是从原始预测值重新计算：每折的信息系数会与预测集一起登记，因此查询即可读取，无需加载七百万行数据框。原始预测值只对有界诊断子集读取，而非整个总体。每个模型笔记本都会为每个标签和模型族保留一个成员，即最后一个检查点上的诊断配置；成员数量上限是基于计算量而非主观偏好设定的。此面板上的单个预测数据框就有七百多万行、约 225 MB 内存；由于第 5 节要两两连接，所有诊断数据框必须同时驻留，而完整总体则有数百个成员。

# %% tags=["results"]
KEYS = ["symbol", "timestamp", "fold_id"]
diagnostic_frames = {}
daily_rows = []

for prediction_hash in diagnostic_members:
    result = prediction_results[prediction_hash]
    frame = normalize_prediction_columns(result.load())
    required_columns = {*KEYS, "y_true", "y_score"}
    if not required_columns <= set(frame.columns):
        raise ValueError(f"{prediction_hash} lacks canonical prediction columns")
    if frame.select(KEYS).is_duplicated().any():
        raise ValueError(f"{prediction_hash} repeats canonical prediction keys")
    if frame.select(pl.any_horizontal(pl.col("y_true", "y_score").is_null())).to_series().any():
        raise ValueError(f"{prediction_hash} contains null predictions")
    if frame.select(pl.any_horizontal(~pl.col("y_true", "y_score").is_finite())).to_series().any():
        raise ValueError(f"{prediction_hash} contains non-finite predictions")

    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    model_id = f"{meta['label']} | {meta['family']}/{meta['config_name']} [{prediction_hash[:8]}]"
    diagnostic_frames[prediction_hash] = frame
    for fold_id in sorted(frame["fold_id"].unique().to_list()):
        fold_frame = frame.filter(pl.col("fold_id") == fold_id)
        daily = cross_sectional_ic_series(
            fold_frame,
            fold_frame,
            pred_col="y_score",
            ret_col="y_true",
            date_col="timestamp",
            entity_col="symbol",
            method="spearman",
            min_obs=5,
        ).drop_nulls("ic")
        daily_rows.append(
            daily.with_columns(
                pl.lit(model_id).alias("model_id"),
                pl.lit(prediction_hash).alias("prediction_hash"),
                pl.lit(fold_id).alias("fold_id"),
            )
        )

# %% tags=["results"]
daily_ic = pl.concat(daily_rows, how="vertical_relaxed")
if daily_ic.select(["prediction_hash", "fold_id", "timestamp"]).is_duplicated().any():
    raise ValueError("daily IC keys are not unique")

fold_ic = (
    daily_ic.group_by("model_id", "prediction_hash", "fold_id")
    .agg(
        pl.col("ic").mean().alias("mean_daily_ic"),
        pl.len().alias("n_decision_dates"),
    )
    .sort("model_id", "fold_id")
)
fold_ic

# %% [markdown]
# <a id="5-whether-two-models-carry-the-same-information"></a>
#
# ## 5. 两个模型是否携带相同的信息
#
# 若两个配置给股票的排序相同，那么它们得分相近也不代表提供了两份证据。投资组合若同时持有二者，就相当于将同一笔押注加倍；本节就是为了发现这种情况。
#
# 本节比较同一标签下的所有结果对，从而将各模型族彼此配对：标签固定了模型预测的目标及评分折，因此同一标签下的两个结果回答相同问题，可以并列比较其排序。不同标签之间不比较，因为一天和 21 天的未来收益是不同问题，它们之间的相关性无法回答这里的问题。
#
# 相关性只在两个结果都覆盖的观测上计算，先逐日计算，再跨日取平均。计算相关性前要做两项检查：连接必须是一对一，因为悄然扩增行数的连接会使两个模型看起来比实际更相似；双方产物对所有共有观测必须记录相同的实际收益，因为若连实际发生了什么都不一致，二者就无法比较。
#
# 不同模型族的覆盖率并不相同，下表会说明差异。序列模型只在有连续 60 个交易日历史的股票-日期上评分，因此覆盖的行少于使用扁平表的模型。若要判断相关性是否代表整个面板，读者应先查看 `n_shared_rows`。

# %% tags=["results"]
correlation_rows = []
diagnostic_hashes = list(diagnostic_members)
label_by_member = {
    row["prediction_hash"]: row["label"]
    for row in catalog.select("prediction_hash", "label").iter_rows(named=True)
}


def prediction_display_id(prediction_hash):
    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    return f"{meta['label']} | {meta['family']}/{meta['config_name']} [{prediction_hash[:8]}]"


# %% tags=["results"]
def summarize_prediction_pair(left_hash, right_hash):
    left = diagnostic_frames[left_hash].select(
        *KEYS,
        pl.col("y_true").alias("y_true_left"),
        pl.col("y_score").alias("score_left"),
    )
    right = diagnostic_frames[right_hash].select(
        *KEYS,
        pl.col("y_true").alias("y_true_right"),
        pl.col("y_score").alias("score_right"),
    )
    paired = left.join(right, on=KEYS, how="inner", validate="1:1")
    if paired.is_empty() or paired.height > min(left.height, right.height):
        raise ValueError(f"invalid paired coverage for {left_hash} and {right_hash}")
    if not np.allclose(
        paired["y_true_left"].cast(pl.Float64).to_numpy(),
        paired["y_true_right"].cast(pl.Float64).to_numpy(),
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError(f"realized returns disagree for {left_hash} and {right_hash}")
    daily_correlation = paired.group_by("timestamp", "fold_id").agg(
        pl.corr(
            pl.col("score_left").rank(method="average"),
            pl.col("score_right").rank(method="average"),
        ).alias("correlation")
    )
    return {
        "left": prediction_display_id(left_hash),
        "right": prediction_display_id(right_hash),
        "mean_daily_correlation": daily_correlation["correlation"].drop_nulls().mean(),
        "n_shared_rows": paired.height,
        "n_decision_dates": daily_correlation["correlation"].drop_nulls().len(),
    }


# %% tags=["results"]
# `left_index + 1`：结果与自身比较时，每个日期的相关性均为 1。
for left_index, left_hash in enumerate(diagnostic_hashes):
    for right_hash in diagnostic_hashes[left_index + 1 :]:
        if label_by_member[left_hash] != label_by_member[right_hash]:
            continue
        correlation_rows.append(summarize_prediction_pair(left_hash, right_hash))

# 此处显式声明表结构，使诊断成员没有共同标签的运行（例如只含一个标签的预览运行）
# 返回的仍是带列的空数据框，而不是没有列的数据框；
# 后者会使 `sort` 报错。
correlations = pl.DataFrame(
    correlation_rows,
    schema={
        "left": pl.String,
        "right": pl.String,
        "mean_daily_correlation": pl.Float64,
        "n_shared_rows": pl.Int64,
        "n_decision_dates": pl.Int64,
    },
).sort("left", "right")
correlations

# %% [markdown]
# <a id="6-how-wide-the-uncertainty-is-and-whether-the-width-is-calibrated"></a>
#
# ## 6. 不确定性区间有多宽，以及宽度是否校准
#
# 此处衡量的区间宽度会被 `conformal_weighted` 配置器用于调整仓位：对每只股票，使用在 `t - h` 时点已知的绝对残差进行校准，其中 `h` 是该标签按数据步数计算的预测周期；若某只股票自身残差不足，则退回使用所有股票汇总的分位数。当决策对应的绝对残差落在半宽区间内时，记为覆盖；禁运期确保在决策之后才确定的残差不会进入校准数据，无论折编号如何排列。
#
# 应将其视为残差离散程度的诊断，而非保证：分割保形方法的有限样本覆盖保证要求残差可交换，但收益残差并不可交换；配置器的仓位分配路径实际上也不读取区间或覆盖水平。

# %% tags=["results"]
coverage_frames = []

for prediction_hash in diagnostic_members:
    meta = catalog.filter(pl.col("prediction_hash") == prediction_hash).row(0, named=True)
    training_spec = study.results.open(
        meta["training_hash"], include_preview=include_preview
    ).spec()
    coverage_frames.append(
        conformal_coverage_for_selected_prediction(
            {
                "case_study": CASE_STUDY_ID,
                "family": meta["family"],
                "config_name": meta["config_name"],
                "prediction_hash": prediction_hash,
                "spec_json": json.dumps(training_spec),
            }
        ).with_columns(pl.lit(meta["label"]).alias("label"))
    )

conformal_coverage = pl.concat(coverage_frames, how="vertical_relaxed").sort(
    "label", "family", "config_name", "nominal_level"
)
conformal_coverage.select(
    "label",
    "family",
    "config_name",
    "prediction_hash",
    "nominal_level",
    "empirical_coverage",
    "mean_interval_width_frac_std",
)

# %% [markdown]
# <a id="7-the-causal-estimate-read-on-its-own-terms"></a>
#
# ## 7. 因果估计应按其自身含义解读
#
# 上文讨论的都是模型如何排列横截面。下方的估计则回答其他部分无法回答的问题：移除声明混杂变量所能解释的影响后，改变处理变量是否会改变结果变量？这不是得分，不作任何排序，也没有可与信息系数并列的坐标轴——因此此处单独展示，不会进入预测集。

# %% tags=["results"]
causal_columns = [
    "causal_hash",
    "label",
    "treatment",
    "confounders",
    "dml_effect",
    "dml_se_hac",
    "p_value_hac",
    "naive_effect",
    "refutation_p",
    "n_obs",
]

if len(CAUSAL_LABELS) != len(set(CAUSAL_LABELS)):
    raise ValueError("causal labels must be unique")

if CAUSAL_LABELS:
    causal_rows = []
    for label in CAUSAL_LABELS:
        result = CausalResult.one(study, label=label, execution_tier=EXECUTION_TIER)
        if not result.complete or result.execution_tier != EXECUTION_TIER:
            raise ValueError(
                f"{label} does not resolve to a complete {EXECUTION_TIER} causal result"
            )
        computation = result.spec["computation"]
        estimand = computation["estimand"]
        causal_rows.append(
            {
                "causal_hash": result.hash,
                "label": result.spec["label"],
                "treatment": estimand["treatment"],
                "confounders": estimand["confounders"],
                **{name: result.metrics[name] for name in causal_columns[4:]},
            }
        )
    causal_results = pl.DataFrame(causal_rows).sort("label", "causal_hash")
else:
    causal_results = pl.DataFrame(schema={name: pl.String for name in causal_columns})

causal_results

# %% [markdown]
# <a id="what-goes-on-to-the-backtest"></a>
#
# ## 后续回测会做什么
#
# 所有完整预测集中的每个成员都会进入回测，不作筛选。上文的任何测量都不会缩小该列表：即使某模型的排序表现较差，也仍会回测，因为排序准确率和策略表现是两个不同问题，而本笔记本无权回答后者。
# [`16_backtest`](16_backtest.ipynb) 会为每个成员执行等权回测，后续策略笔记本会根据验证集回测夏普比率作出唯一的模型选择。

# %% tags=["results"]
print(
    "Prediction candidate sets for backtesting: "
    f"{set_table.filter(pl.col('role') == 'strategy handoff').height}"
)
print(f"Members handed off: {len(prediction_members)}")
set_table.filter(pl.col("role") == "strategy handoff")

# %% [markdown]
# <a id="what-to-notice"></a>
#
# ## 观察要点
#
# **测量前要先固定总体。** 若直接比较注册表中碰巧已有的结果，某个模型被重新拟合后，比较内容就会随之变化；运行到一半失败的模型族也可能看起来只是运行成本较低。事先命名成员集合并在此核验，才能使“这个模型排序优于那个模型”成为关于模型本身的结论。
#
# **跨日期取平均时，区间必须考虑日期间的依赖性。** 每日计算未来五个交易日收益时，相邻观测会共享其中四天。若将它们当作独立观测，区间会过窄、t 统计量会过大；这种影响对所有模型相同，因此排序不变，但显著性会改变。
#
# **平均 IC 与稳定 IC 是两种不同主张。** 跨折取平均会掩盖哪些折作出了贡献；若某配置只在一个窗口里排序良好、其他窗口毫无作用，它的均值就无法描述读者实际能够经历并交易的任何时期。
#
# **两个模型得分相近，不代表有两份证据。** 若两者在共有日期上的预测高度相关，投资组合同时持有它们，就相当于将同一信号加倍。逐对比较能区分一致性与冗余；必须在共有观测上计算，并保留面板键，否则连接操作悄然扩增行数，会让两个模型显得比实际更相似。
#
# **校准后的区间是描述，不是保证。** 分割保形方法的覆盖保证要求残差可交换，但收益残差并不可交换——其波动会聚集，且股票之间共享市场因子。此处的覆盖率只能作为残差离散程度变化的诊断，而配置器正是依据区间宽度调整仓位。
#
# **因果估计回答的是另一种问题。** 它估计的是移除声明混杂变量所能解释的影响后，改变处理变量会带来什么结果。它不是用于排列股票的得分，因此不能与预测得分放在同一张表中，也不会进入预测集。
#
# **本笔记本不作选择。** 排序准确率与策略表现是两个不同问题；后者由后续笔记本根据验证集回测夏普比率决定。
#
# **已知局限。** 上述每个数值都来自验证折；到案例研究运行至本笔记本时，这些折已被反复查看。留出期只会打开一次，用于回放验证集所选出的结果；它是本流程中唯一直接涉及表现、而非选择的部分。
