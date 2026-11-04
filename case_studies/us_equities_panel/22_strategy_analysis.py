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
# <a id="us-equities-panel-what-the-one-holdout-was-spent-on-and-what-it-bought"></a>
#
# # 美股面板：唯一一次留出期检验用于什么，又带来了什么
#
# 本笔记本读取不可变的验证回测集合，按选择规则筛选，并解析该规则选出的配置所对应的留出期评估。选择规则只有一句话：选择验证回测Sharpe最高的配置；若并列，则按回测哈希决胜。所有引用都从注册表重新读取，而不手动传递，因此评估不受注册表行顺序或之后新增实验的影响。
#
# **学习目标**
#
# - 根据一个不可变的回测集合复现确定性的验证集筛选。
# - 核验留出期评估是否来自重新拟合后的选定配置，且不包含其他配置。
# - 使用不确定性区间和精确的配对比较解读表现。
# - 分别比较验证集和留出期的收益与回撤路径，不混合两个窗口的观测。
# - 区分预测验证证据与唯一一次留出期评估。
#
# **本书参考**：第16至20章，涵盖信号评估、资产配置、交易成本、风险和策略评估。
#
# **前置内容**：[`18_risk_management`](18_risk_management.ipynb)已按标签冻结本笔记本要打开的验证策略集合；
# [`20_holdout_predictions`](20_holdout_predictions.ipynb)已登记重新拟合结果，
# [`21_holdout_backtest`](21_holdout_backtest.ipynb)已登记该配置的回测。
#
# **写入内容**：只有`backtest_paired_metrics`。这里不重新拟合，也不登记回测——这些配对结果是对已有收益序列进行自助法比较所得。除此之外，所有操作都只读取注册表、应用选择规则并报告结果。

# %%
"""评估一条验证集与留出期的策略链路及其配对证据。"""

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    Study,
    split_unpublished_members,
)
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    load_backtest_metrics,
    load_paired_metrics,
    load_prediction_index,
    training_hash_from_spec,
)
from case_studies.utils.registry.specs import project_training_identity
from case_studies.utils.strategy_analysis import (
    resolve_solvent_carrier,
    select_holdout_self_backtest,
)
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
VALIDATION_BACKTEST_SET_NAME = "us-equities-fwd-ret-1d-validation-strategies-v1"

# %% [markdown]
# <a id="reopen-the-validation-set"></a>
#
# ## 重新打开验证集
#
# 候选集成员必须是已完成的规范验证回测，并带有明确的比较协议。筛选依据是验证回测Sharpe；若并列，则以回测哈希作确定性决胜。整个筛选只用这一条规则：留出期运行的是验证Sharpe最高的配置。

# %% tags=["results"]
if not VALIDATION_BACKTEST_SET_NAME:
    raise ValueError("VALIDATION_BACKTEST_SET_NAME is required")

study = Study.open(CASE_STUDY_ID)
# 20全程只读并采用规范层级，因此这里使用`study.root`；通过`storage_root`命名它，能让指标读取明确针对“本层级的注册表”，而不是默认假设。
metrics_case_dir = study.storage_root()
validation_set = CandidateSet.one(study, name=VALIDATION_BACKTEST_SET_NAME)

if validation_set.member_kind != "backtest":
    raise ValueError("strategy selection requires a backtest candidate set")

# %% [markdown]
# <a id="validate-the-comparison-protocol"></a>
#
# ## 验证比较协议
#
# 本分析将通用候选集抽象限制为一种规范比较协议。每次回测都必须使用规范验证价格窗口，并加上其声明的预热期。
#
# **候选集只能包含一个标签。**这里执行一次确定性的验证集筛选规则，而筛选后进入的留出窗口也只使用一次，因此，排名所覆盖的范围决定了这一次留出评估的用途。如果集合同时包含`fwd_ret_1d`、`fwd_ret_5d`和`fwd_ret_21d`，就会把1日期限的Sharpe与21日期限的Sharpe放在一起排名，并将留出期用于跨期限比较；这不是筛选流程要回答的问题。因此，本书中的每个案例研究都会按标签分别运行一次筛选流程。要求集合中的`label_artifact`保持恒定，就是落实这一要求的方式；这也是本笔记本打开按标签划分的集合，而不是它们并集的原因。`feature_artifacts`和`cv`可以不同：在同一个标签内，筛选流程会比较不同模型系列，而它们的特征血缘并不相同——`latent_factors`构建`feature_artifacts`时使用`input_lineage["files"]`；其他系列则使用`["artifacts"]`。如果要求这三个字段都恒定，就会拒绝筛选流程生成的所有集合。

# %% tags=["results"]
CONSTANT_IDENTITY_FIELDS = {"label_artifact"}
comparable_fields = set(validation_set.comparison_contract.get("comparable_fields", ()))
varying_identity_fields = CONSTANT_IDENTITY_FIELDS & comparable_fields
if varying_identity_fields:
    raise ValueError(
        "validation set varies identity fields, so one ranking would compare across labels: "
        f"{sorted(varying_identity_fields)}"
    )
validation_protocol = validation_set.comparison_contract.get("protocol", {})
missing_identity_fields = {
    field for field in CONSTANT_IDENTITY_FIELDS if not validation_protocol.get(field)
}
if missing_identity_fields:
    raise ValueError(f"validation set lacks identity fields {sorted(missing_identity_fields)}")
if (
    validation_protocol.get("split") != "validation"
    or validation_protocol.get("execution_tier") != "canonical"
):
    raise ValueError("strategy analysis requires canonical validation results")

# %% [markdown]
# 每个成员都必须针对自己的标签和预热期要求复现规范验证价格身份。

# %% tags=["results"]
canonical_price_digests = {}
for candidate_hash in validation_set.members:
    candidate = study.results.open(candidate_hash)
    if not isinstance(candidate, BacktestResult) or not candidate.complete:
        raise ValueError(f"{candidate_hash} is not a complete backtest result")
    candidate_protocol = candidate.protocol()
    missing_identity_fields = {
        field
        for field in ("label_artifact", "feature_artifacts", "cv")
        if not candidate_protocol.get(field)
    }
    if missing_identity_fields:
        raise ValueError(
            f"{candidate_hash} lacks input identity fields {sorted(missing_identity_fields)}"
        )
    if any(
        candidate_protocol.get(field) != validation_protocol[field]
        for field in (*CONSTANT_IDENTITY_FIELDS, "split", "execution_tier")
    ):
        raise ValueError(f"{candidate_hash} differs from the validation input protocol")
    training_spec = candidate.lineage()["training_spec"]
    label = training_spec.get("label")
    if not label:
        raise ValueError(f"{candidate_hash} has no label")
    strategy_spec = candidate.spec()
    warmup_periods = strategy_warmup_periods(strategy_spec)
    price_key = (str(label), warmup_periods)
    if price_key not in canonical_price_digests:
        canonical_prices = load_backtest_prices_for(
            CASE_STUDY_ID,
            str(label),
            split="validation",
            warmup_periods=warmup_periods,
        )
        canonical_price_digests[price_key] = value_digest(canonical_prices)
    if strategy_spec.get("input_identity", {}).get("prices") != canonical_price_digests[price_key]:
        raise ValueError(f"{candidate_hash} does not use canonical validation prices")

# %% [markdown]
# 只有所有成员都通过协议检查后，才应用筛选规则。候选集规定可以从哪些回测中选择；`resolve_solvent_carrier`决定最终选中哪一个，而且传给它的是候选集，而非整个注册表。[`20_holdout_predictions`](20_holdout_predictions.ipynb)和
# [`21_holdout_backtest`](21_holdout_backtest.ipynb)也使用同一个解析器。

# %% tags=["results"]
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(validation_set.members))
selected_validation = study.results.open(carrier["val_backtest_hash"])
if not isinstance(selected_validation, BacktestResult) or not selected_validation.complete:
    raise ValueError("selected validation backtest is incomplete")
if selected_validation.execution_tier != "canonical":
    raise ValueError("selected validation backtest is not canonical")

print(f"Validation set: {validation_set.hash} ({len(validation_set.members)} backtests)")
print(f"Selected validation backtest: {selected_validation.hash}")

# %% [markdown]
# 下方的预测集、训练运行和策略规格会通过目录重建，因此它们是注册表为该结果记录的内容，而不是手动传入的值。

# %% tags=["results"]
selected_record = selected_validation.registry_record()
selected_prediction = study.results.open(selected_record["prediction_hash"])
selected_prediction_record = selected_prediction.registry_record()
selected_training = study.results.open(selected_prediction_record["training_hash"])
selected_training_record = selected_training.registry_record()
selected_training_spec = selected_training.spec()
selected_training_identity = project_training_identity(selected_training_spec)
selected_training_computation = selected_training_identity.get(
    "computation", selected_training_identity
)

# %% [markdown]
# <a id="validation-selection-evidence"></a>
#
# ## 验证集筛选证据
#
# 证据表保留每个候选项。先按Sharpe排序、再按哈希排序，就能复现筛选规则；其他指标只作描述。候选集的资格协议规定，成本敏感性不参与筛选规则。

# %% tags=["results"]
required_selection_metrics = {"sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi"}
candidate_catalog = study.backtests.table().filter(
    pl.col("backtest_hash").is_in(validation_set.members)
)
candidate_catalog = candidate_catalog.drop(
    *sorted(required_selection_metrics & set(candidate_catalog.columns))
)
metric_frames = []
for candidate_hash in validation_set.members:
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=candidate_hash,
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_selection_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact selection metrics for {candidate_hash}")
    metric_frames.append(metrics.select("backtest_hash", *sorted(required_selection_metrics)))
selection_metrics = pl.concat(metric_frames, how="vertical_relaxed")
selection_evidence = candidate_catalog.join(
    selection_metrics,
    on="backtest_hash",
    how="inner",
    validate="1:1",
    suffix="_exact",
)

# %% [markdown]
# 联接后的行必须精确复现集合成员。每个成员都必须处于规范层级、属于验证集划分、具有完整预测覆盖、来自符合资格的策略阶段，并且Sharpe值有限。

# %% tags=["results"]
if selection_evidence.height != len(validation_set.members):
    raise ValueError("validation set contains incomplete selection evidence")
if set(selection_evidence["backtest_hash"]) != set(validation_set.members):
    raise ValueError("selection evidence differs from candidate-set membership")
if selection_evidence.filter(
    (pl.col("execution_tier") != "canonical")
    | (pl.col("split") != "validation")
    | (~pl.col("complete"))
    | (~pl.col("stage").is_in(["signal", "allocation", "risk_overlay"]))
).height:
    raise ValueError("validation set contains an ineligible selection member")
if not required_selection_metrics <= set(selection_evidence.columns) or any(
    selection_evidence[name].null_count() or not selection_evidence[name].is_finite().all()
    for name in required_selection_metrics
):
    raise ValueError("validation set contains a non-finite selection metric")

selection_evidence = selection_evidence.sort(["sharpe", "backtest_hash"], descending=[True, False])
if selected_validation.hash not in selection_evidence["backtest_hash"].to_list():
    raise ValueError("the selected configuration is not among the candidates this table describes")
# 表格按已存储的Sharpe排序；筛选则依据共同支持区间的Sharpe排序。两者不一致时，下方会明确指出。
if selection_evidence["backtest_hash"][0] != selected_validation.hash:
    print(
        f"stored-Sharpe order leads with {selection_evidence['backtest_hash'][0]}; the selected configuration "
        f"is {selected_validation.hash}, selected over the sessions every candidate prices"
    )
selection_evidence

# %% [markdown]
# <a id="resolve-the-exact-holdout-evaluation"></a>
#
# ## 定位确切的留出期评估
#
# 留出期策略链路通过注册表解析：将选定验证回测自身的策略规格，与为同一配置登记的留出回测进行匹配。这样才能重放选定策略，而不是挑出偶然得分最高的留出回测——筛选流程唯一禁止的，就是读取留出期结果后再选择配置。

# %% tags=["results"]
holdout_backtest_hash = select_holdout_self_backtest(CASE_STUDY_ID, selected_validation.hash)
if holdout_backtest_hash is None:
    raise ValueError(
        f"no holdout backtest replays the selected validation strategy "
        f"{selected_validation.hash}; run 20_holdout_predictions and 21_holdout_backtest first"
    )
holdout_backtest = study.results.open(holdout_backtest_hash)
holdout_prediction = study.results.open(holdout_backtest.registry_record()["prediction_hash"])
holdout_training = study.results.open(holdout_prediction.registry_record()["training_hash"])

if not isinstance(holdout_backtest, BacktestResult) or not holdout_backtest.complete:
    raise ValueError("holdout backtest is incomplete")
if holdout_backtest.execution_tier != "canonical":
    raise ValueError("holdout backtest is not canonical")
if holdout_prediction.registry_record()["split"] != "holdout":
    raise ValueError("holdout prediction has the wrong split")
if holdout_prediction.registry_record()["training_hash"] != holdout_training.hash:
    raise ValueError("holdout training and prediction lineage disagree")

# %% [markdown]
# 留出期链路必须是选定配置重新拟合后的结果，与验证运行相比，只能在训练区间和预测窗口上不同。检查点属于配置的一部分，因此必须相同；策略规格也必须相同；训练身份则必须是新的，因为留出折不是验证折，而返回验证哈希的运行并未重新拟合。

# %% tags=["results"]
selected_label = selected_training.spec()["label"]
selected_checkpoint = (
    selected_prediction_record["checkpoint_kind"],
    selected_prediction_record["checkpoint_value"],
)
holdout_prediction_record = holdout_prediction.registry_record()
holdout_checkpoint = (
    holdout_prediction_record["checkpoint_kind"],
    holdout_prediction_record["checkpoint_value"],
)
if holdout_checkpoint != selected_checkpoint:
    raise ValueError(
        f"holdout checkpoint {holdout_checkpoint} is not the selected checkpoint "
        f"{selected_checkpoint}"
    )
if holdout_training.hash == selected_training.hash:
    raise ValueError(
        "the holdout carries the validation training identity, which means it was not refitted"
    )

# %% [markdown]
# **找到留出期重放结果，不等于证明它使用了同一配置。**解析器会根据已声明的配置进行匹配——模型系列、配置名称、标签、检查点——也会匹配策略规格；如果重新拟合时更换了特征工件或模型参数，配置名称仍然不变，这些字段仍会全部匹配。
#
# 因此，这里会根据选定验证规格重建留出模型本应使用的规格，并将其身份与留出结果实际登记的身份比较。该哈希涵盖特征血缘、模型参数和交叉验证区间，因此哈希一致才能完整支持这一判断，而不是只提供部分证据。哈希不一致则表示已登记的留出结果回答了一个不同于验证筛选所提出的问题。

# %% tags=["results"]
expected_holdout_spec = build_holdout_training_spec(
    study,
    selected_training.spec(),
    timeline=(
        pl.read_parquet(study.root / "labels" / f"{selected_label}.parquet")
        .get_column("timestamp")
        .unique()
        .sort()
        .to_list()
    ),
    case_study=CASE_STUDY_ID,
)
expected_holdout_hash = training_hash_from_spec(expected_holdout_spec)
if holdout_training.hash != expected_holdout_hash:
    raise ValueError(
        f"the registered holdout refit {holdout_training.hash} is not the one this validation "
        f"selection derives ({expected_holdout_hash}); its feature lineage, model parameters or "
        "training interval differ from the selected configuration's"
    )
if holdout_backtest.registry_record()["prediction_hash"] != holdout_prediction.hash:
    raise ValueError("holdout backtest and prediction lineage disagree")
if holdout_backtest.spec().get("strategy") != selected_validation.spec().get("strategy"):
    raise ValueError("holdout strategy differs from the selected validation strategy")
if not holdout_backtest.spec().get("input_identity", {}).get("prices"):
    raise ValueError("holdout backtest lacks canonical price identity")

# %% [markdown]
# <a id="two-kinds-of-check-and-why-they-differ"></a>
#
# ### 两类检查及其区别
#
# 到目前为止，所有检查都是**身份**检查，要求与选定的验证链路完全相同：检查点、策略规格、预测血缘、规范价格身份，以及唯一一个必须不同的字段——训练哈希。这些因素都可能改变数值，因此任何不符合预期的差异，都意味着留出结果没有回答验证集筛选提出的问题。
#
# 下方两项检查的是**运行来源信息**，只要求字段存在。`git_commit`和`runtime_json`记录生成结果的提交和机器环境；它们不会改变结果数值。留出期在验证扫描之后评估，因此可能在较新的提交上、由配置不同的机器运行；要求这些字段一致会禁止协议规定的执行顺序。合理的要求是确保它们存在：没有提交或运行环境记录，就无法追溯结果来源。
#
# 这一区分不是“严格与宽松”的区别。所有可能改变报告数值的字段都会精确核对，另外两个不会改变数值的字段则检查是否存在。

# %% tags=["results"]
holdout_training_record = holdout_training.registry_record()
holdout_runtime_provenance = json.loads(holdout_training_record.get("runtime_json") or "{}")
if not holdout_training_record.get("git_commit") or not holdout_runtime_provenance:
    raise ValueError("holdout training lacks operational provenance")

if holdout_training.spec()["label"] != selected_label:
    raise ValueError("holdout label differs from the selected label")

print(f"Selected label: {selected_label}")
print(f"Holdout training: {holdout_training.hash}")
print(f"Holdout prediction: {holdout_prediction.hash}")
print(f"Holdout backtest: {holdout_backtest.hash}")

# %% [markdown]
# <a id="validation-and-holdout-performance"></a>
#
# ## 验证集与留出期表现
#
# 按确切的回测哈希读取点估计和自助法区间。两个窗口会并列展示以供评估；两者的统计差异则由下一节登记的独立窗口比较给出。

# %% tags=["results"]
required_performance_metrics = {
    "sharpe",
    "sharpe_ci95_lo",
    "sharpe_ci95_hi",
    "total_return",
    "max_drawdown",
    "max_dd_ci95_lo",
    "max_dd_ci95_hi",
    "volatility",
    "avg_turnover",
    "num_trades",
}
performance_rows = []

for period, result in (
    ("validation", selected_validation),
    ("holdout", holdout_backtest),
):
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=result.hash,
        case_dir=metrics_case_dir,
    )
    if metrics.height != 1 or not required_performance_metrics <= set(metrics.columns):
        raise ValueError(f"missing exact performance metrics for {result.hash}")
    values = metrics.row(0, named=True)
    if any(
        values[name] is None or not np.isfinite(values[name])
        for name in required_performance_metrics
    ):
        raise ValueError(f"non-finite performance metric for {result.hash}")
    performance_rows.append(
        {
            "period": period,
            "backtest_hash": result.hash,
            **{name: values[name] for name in required_performance_metrics},
        }
    )

selected_performance = pl.DataFrame(performance_rows)
selected_performance

# %% [markdown]
# <a id="required-paired-comparisons"></a>
#
# ## 必需的配对比较
#
# 验证窗口和留出窗口没有共同观测，因此不能构造配对差值序列；每个窗口都按自身长度进行重采样，并登记为`val_rank1_self`。没有配对不等于相互独立：两个Sharpe来自相邻时期的同一策略，仍然相关。该区间衡量的是这两个窗口之间的差值；若某种市场状态在两个窗口表现不同，区间就不涵盖这种差异。基准证据使用选定标签和窗口对应的等权收益工件。每项比较都必须唯一解析，并且区间上下界都必须是有限值。

# %% [markdown]
# 配对结果在这里构建，而不是读取后续章节留下的内容。过去，这些结果由一个遍历所有案例研究的第20章笔记本生成；按顺序学习案例的读者会因此看到一张空表，直到运行后续章节后本笔记本才可读。`case_studies/etfs/20_strategy_analysis.py`也出于相同原因作了同样修改。这里不重新拟合，也不新增回测：每组配对都是对注册表已有两条收益序列进行区块自助法比较。
#
# `replace_all=False`表示采用增量写入，因此本次调用没有生成的配对会原样保留；登记操作按挑战策略和基准策略为键执行插入或更新，所以重跑会重新计算，而不会累积重复项。候选总体取自本案例研究当前有效的验证预测集，因此已退役版本不能作为比较的任一方。

# %% tags=["results"]
live_predictions = (
    split_unpublished_members(study, load_prediction_index(CASE_STUDY_ID, split="validation"))
    .live["prediction_hash"]
    .to_list()
)
if not live_predictions:
    raise ValueError("no live validation prediction sets, so no pair has a population to draw on")
paired_rows = populate_paired_metrics(
    CASE_STUDY_ID,
    prediction_hashes=live_predictions,
    carrier=carrier,
    replace_all=False,
)
written = [row for row in paired_rows if "skip" not in row]
print(f"{len(live_predictions)} live validation prediction sets")
print(f"backtest_paired_metrics: wrote {len(written)} of {len(paired_rows)} pairs")
for row in paired_rows:
    if "skip" in row:
        print(f"  not built: {row['skip']}")

# %% tags=["results"]
holdout_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=holdout_backtest.hash,
    case_dir=metrics_case_dir,
)
validation_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=selected_validation.hash,
    case_dir=metrics_case_dir,
)
paired_identity_columns = {"benchmark_hash", "benchmark_kind"}
if holdout_pairs.is_empty() or not paired_identity_columns <= set(holdout_pairs.columns):
    raise ValueError("holdout paired evidence is missing")
if validation_pairs.is_empty() or not paired_identity_columns <= set(validation_pairs.columns):
    raise ValueError("validation paired evidence is missing")

validation_to_holdout = holdout_pairs.filter(
    (pl.col("benchmark_hash") == selected_validation.hash)
    & (pl.col("benchmark_kind") == "val_rank1_self")
)
holdout_to_benchmark = holdout_pairs.filter(
    pl.col("benchmark_kind") == "equal_weight_holdout_side_artifact"
)
validation_to_benchmark = validation_pairs.filter(
    pl.col("benchmark_kind") == "equal_weight_side_artifact"
)

# %% [markdown]
# 每个具名比较都必须唯一解析为一行有限值。等权基准标识也会携带选定配置所拟合的标签。

# %% tags=["results"]
benchmark_prefix = f"side_ew:{CASE_STUDY_ID}:{selected_label}"
if any(
    not frame["benchmark_hash"][0].startswith(benchmark_prefix)
    for frame in (holdout_to_benchmark, validation_to_benchmark)
    if frame.height == 1
):
    raise ValueError("benchmark lineage does not match the selected label")

paired_required = {
    "sharpe_diff",
    "sharpe_diff_ci95_lo",
    "sharpe_diff_ci95_hi",
    "ret_diff",
    "ret_diff_ci95_lo",
    "ret_diff_ci95_hi",
    "prob_challenger_wins",
    "p_value",
}
paired_rows = []

for comparison, frame in (
    ("holdout minus validation", validation_to_holdout),
    ("holdout minus equal weight", holdout_to_benchmark),
    ("validation minus equal weight", validation_to_benchmark),
):
    if frame.height != 1 or not paired_required <= set(frame.columns):
        raise ValueError(f"missing required paired comparison: {comparison}")
    values = frame.row(0, named=True)
    if any(values[name] is None or not np.isfinite(values[name]) for name in paired_required):
        raise ValueError(f"non-finite paired comparison: {comparison}")
    paired_rows.append(
        {
            "comparison": comparison,
            "challenger_hash": values["challenger_hash"],
            "benchmark_hash": values["benchmark_hash"],
            **{name: values[name] for name in paired_required},
        }
    )

paired_evidence = pl.DataFrame(paired_rows)
paired_evidence

# %% [markdown]
# <a id="return-and-drawdown-paths"></a>
#
# ## 收益与回撤路径
#
# 路径诊断保留每个窗口自己的日期。累计收益只复合该窗口内的日收益，回撤则衡量财富曲线相对于该窗口滚动峰值的跌幅。

# %% tags=["results"]
return_frames = {}

for period, result in (
    ("validation", selected_validation),
    ("holdout", holdout_backtest),
):
    paths = [path for path in result.artifacts() if path.name == "daily_returns.parquet"]
    if len(paths) != 1:
        raise ValueError(f"{result.hash} must have one daily return artifact")
    returns = pl.read_parquet(paths[0])
    required_columns = {"timestamp", "daily_return"}
    if not required_columns <= set(returns.columns):
        raise ValueError(f"{result.hash} return artifact has the wrong schema")
    returns = returns.select(
        pl.col("timestamp").cast(pl.Date),
        pl.col("daily_return").cast(pl.Float64),
    ).sort("timestamp")
    if returns["timestamp"].n_unique() != returns.height:
        raise ValueError(f"{result.hash} repeats a return timestamp")
    if (
        returns.select(pl.col("daily_return").is_null().any()).item()
        or returns.select((~pl.col("daily_return").is_finite()).any()).item()
    ):
        raise ValueError(f"{result.hash} has invalid daily returns")
    return_frames[period] = returns

# %% [markdown]
# 下方两列分别保留验证集和留出期的时间轴。上排显示复合收益；下排显示各自窗口内从滚动峰值的跌幅。

# %% tags=["results"]
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex="col")
summary = {}
for column, period in enumerate(("validation", "holdout")):
    returns = return_frames[period]
    values = returns["daily_return"].to_numpy()
    wealth = np.cumprod(1.0 + values)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    drawdown = wealth / running_peak - 1.0
    summary[period] = (float(wealth[-1] - 1.0), float(drawdown.min()))
    axes[0, column].plot(returns["timestamp"], wealth - 1.0, color=COLORS["blue"])
    axes[0, column].axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    axes[0, column].set_title(f"{period} cumulative return")
    axes[1, column].fill_between(
        returns["timestamp"],
        drawdown,
        0,
        color=COLORS["negative"],
        alpha=0.35,
    )
    axes[1, column].set_title(f"{period} drawdown")
axes[0, 0].set_ylabel("Cumulative return")
axes[1, 0].set_ylabel("Drawdown")
add_message_title(
    axes[0, 0],
    "Cumulative return and drawdown, validation and holdout",
    subtitle="Each column keeps its own dates; drawdown is measured from that window's own peak",
)
# 替代文本从数据框读取两个终点和两个谷值，而不描述曲线形状；因此，如果窗口实际上没有领先却被描述为期末领先，就与数据相矛盾。
_read = "; ".join(
    f"{period} ends at {total:+.1%} cumulative return with a worst drawdown of {worst:.1%}"
    for period, (total, worst) in summary.items()
)
show_with_alt(
    fig,
    "Four panels in two columns, validation on the left and holdout on the right, each column "
    "sharing a time axis. The top row traces cumulative return with a dashed line at zero; the "
    f"bottom row shades the decline from each window's running peak. Read from the frames: {_read}.",
)

# %% [markdown]
# <a id="computed-assessment"></a>
#
# ## 计算所得的评估
#
# 下方陈述直接由已登记的指标生成。如果区间整体高于或低于零，就能在其登记的置信水平上提供方向性证据；如果区间跨越零，方向就仍未确定。

# %% tags=["results"]
for row in paired_evidence.iter_rows(named=True):
    lower = row["sharpe_diff_ci95_lo"]
    upper = row["sharpe_diff_ci95_hi"]
    if lower > 0:
        interval_read = "above zero"
    elif upper < 0:
        interval_read = "below zero"
    else:
        interval_read = "spans zero"
    print(
        f"{row['comparison']}: Sharpe difference {row['sharpe_diff']:+.3f}, "
        f"interval [{lower:+.3f}, {upper:+.3f}] {interval_read}; "
        f"challenger win probability {row['prob_challenger_wins']:.3f}."
    )

# %% [markdown]
# <a id="what-the-drawdown-figure-does-and-does-not-say"></a>
#
# ## 回撤数值能说明什么、不能说明什么
#
# 选定配置登记的`max_drawdown`很大，而且它所来自的候选总体中，大多数配置的该数值也很大。读者可能会据此认为本金几乎亏光，因此有必要查看已存储的权益曲线，而不只看汇总统计。
#
# 下方单元会将验证曲线拆分为达到的峰值及从峰值回落的幅度，报告单个交易时段内最深的跌幅和组合持有期间最小的保证金缓冲，并统计候选策略中哪些回撤只是回吐盈利、哪些回撤耗尽了投入本金。这两种情形的`max_drawdown`可以相同，但后果不同；筛选规则并未读取其中任何一项。

# %% tags=["results"]
validation_returns = return_frames["validation"]["daily_return"].to_numpy()
validation_wealth = np.cumprod(1.0 + validation_returns)
peak_index = int(validation_wealth.argmax())
trough_index = int(
    (
        validation_wealth / np.maximum.accumulate(np.concatenate(([1.0], validation_wealth)))[1:]
    ).argmin()
)
validation_dates = return_frames["validation"]["timestamp"].to_list()

state_paths = [
    path for path in selected_validation.artifacts() if path.name == "portfolio_state.parquet"
]
if len(state_paths) != 1:
    raise ValueError(f"{selected_validation.hash} must have one portfolio state artifact")
state = pl.read_parquet(state_paths[0]).sort("timestamp")

# 保证金要求直接从该运行自己的规格中读取，而不在这里重复写出，因此下方比较始终与所评估的账户配置保持同步。
spec_paths = [path for path in selected_validation.artifacts() if path.name == "spec.json"]
if len(spec_paths) != 1:
    raise ValueError(f"{selected_validation.hash} must have one spec artifact")
account = json.loads(spec_paths[0].read_text())["backtest_config"]["account"]
short_maintenance_margin = float(account["short_maintenance_margin"])
equity = state["equity"].to_numpy()
gross = state["gross_exposure"].to_numpy()
# 首个交易时段组合没有持仓，因此总敞口为零，缓冲值未定义，而不是无穷大。只在组合持仓存在时才计算，这样求最小值时会排除首个交易时段，而不会让警告替代结果。
held = gross > 0.0
cushion = np.full(gross.shape, np.nan)
cushion[held] = equity[held] / gross[held]

print(
    f"peak wealth {validation_wealth[peak_index]:,.0f}x initial on {validation_dates[peak_index]}, "
    f"trough {validation_wealth[trough_index]:,.0f}x on {validation_dates[trough_index]}, "
    f"ending at {validation_wealth[-1]:,.0f}x"
)
print(
    f"the decline ran {trough_index - peak_index} sessions; "
    f"the worst single session was {validation_returns.min():+.2%}"
)
print(f"equity never fell below {equity.min():,.0f} against {equity[0]:,.0f} of initial cash")
print(
    f"the smallest equity-to-gross cushion was {np.nanmin(cushion):.4f}, "
    f"against a {short_maintenance_margin:.2f} short maintenance requirement"
)

# 在筛选规则排名的候选总体中也按同样方式分类。“回吐了盈利”和“亏掉了本金”是对大幅回撤的两种解读，计数表明哪一种在这里更常见，因此不能把下方段落理解成描述了每个候选。
deep = selection_evidence.filter(pl.col("max_drawdown") <= -0.90)
recovered = deep.filter(pl.col("total_return") > 0.0).height
lost = deep.filter(pl.col("total_return") <= -0.90).height
print(
    f"\nof {selection_evidence.height} candidates, {deep.height} draw down to -90% or worse; "
    f"of those, {lost} end having lost more than 90% of the capital committed "
    f"and {recovered} end above water"
)

# %% [markdown]
# 对选定配置而言，这次回撤只是回吐了部分盈利：期末权益远高于投入现金，保证金缓冲始终高于维持保证金要求，因此无需追加保证金，撮合引擎也没有强制平仓。上方计数表明，这种情况只占少数。大多数候选在回撤幅度相同时确实亏掉了本金；而在长窗口内按Sharpe排名时，规则选中了一个没有亏掉本金、且窗口中包含意外大幅收益的候选。
#
# 下方的日历年度表会定位这笔意外收益，也能解释为何留出期结果紧随其后。

# %% tags=["results"]
for period in ("validation", "holdout"):
    frame = return_frames[period]
    yearly = (
        frame.with_columns(pl.col("timestamp").dt.year().alias("year"))
        .group_by("year")
        .agg(((1.0 + pl.col("daily_return")).product() - 1.0).alias("annual_return"))
        .sort("year")
    )
    print(f"{period}:")
    for row in yearly.iter_rows(named=True):
        print(f"  {row['year']}  {row['annual_return']:+9.2%}")

# %% [markdown]
# 该配置的全部验证集业绩都来自2000-2002年的下跌期以及2008年，并且在2009至2014年的每一年都亏损。跨整个窗口计算的Sharpe只用一个数值概括两个市场状态，而筛选规则只读取这个数值。留出窗口处于较晚的市场状态，覆盖的每一年都亏损，因此结果延续了2009至2014年的模式，并未脱离这一模式。验证窗口结束前连续六年的亏损，在作出筛选时已经全部可见。
#
# 还有一项本章未作其他衡量、但值得说明的特征：组合总敞口约为权益的两倍，每天的换手金额约等于全部名义本金；验证运行登记的佣金和滑点则远超期末资本，达到其数倍。因此，上述收益反映的是该信号在已声明成本模型和回测假设名义本金下的表现。

# %% [markdown]
# <a id="key-takeaways-and-limitations"></a>
#
# ## 主要结论与局限
#
# - 不可变回测集合定义了验证集搜索总体，因此集合冻结后再加入注册表的结果不会改变筛选结果。
# - 配置由验证集Sharpe和回测哈希决定；预测IC、成本敏感性和留出期表现都不参与该规则。
# - 留出期评估沿用选定配置的检查点、策略、标签、特征和价格身份，并在留出窗口开始前结束的历史数据上重新拟合。
# - 已登记的配对比较将差值的不确定性与两个单独点估计的不确定性区分开来。
# - 验证集和留出期的路径诊断分别保留各自时间窗口，并列解读，而不跨越验证集/留出期边界合并观测。
# - 验证集上，选定配置的表现无法与等权基准区分：如上方计算结果所示，Sharpe差值为正，但区间跨越零。筛选规则按点估计排名，不考虑区间，因此证据如此薄弱的配置仍可能排名第一。
# - 该配置登记的回撤衡量的是从峰值下跌的幅度，而非投入本金的损失；保证金缓冲也从未接近卖空维持保证金要求。整个扫描中，多数候选的相同回撤数值确实对应本金损失，因此不同运行的同一统计量不能用相同方式解读。
# - 验证集Sharpe跨越了该配置表现截然相反的两个市场状态。留出窗口完全处于第二种状态内，因此即使不考虑重新拟合，验证集和留出期衡量的也不是同一件事。
#
# 留出模型使用留出窗口前的所有年份拟合，而每个验证模型都使用约十年的滚动窗口拟合。因此，筛选是在一种训练窗口结构的模型之间进行的，留出评估测量的则是另一种结构。这是留出期设计中已声明的属性，不是缺陷，也说明不能把验证集与留出期之间的全部差距都当作筛选偏差的估计。
#
# 本评估只覆盖一条选定策略链路及其声明的等权基准。它不会估计真实市场冲击、借券可得性，也不会估计超出选定策略规格所存成本和风险假设之外的容量。
