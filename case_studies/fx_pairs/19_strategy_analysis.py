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
# <a id="strategy-analysis---fx-pairs"></a>
#
# # 策略分析：外汇货币对
#
# 本 notebook 回读从不可变验证候选集中作出的选择，以及由该选择确定的留出血缘，并对二者进行评估。选择依据是验证期
# 回测 Sharpe，并以回测身份作为确定性的平局判定规则。成本敏感性不参与选择，留出集上的测量也不能更改选择——并非
# 因为某种锁机制禁止修改，而是因为该选择已在上游针对一个冻结集合完成。
#
# 留出结果由 `17_holdout_predictions` 和 `18_holdout_backtest` 生成。本 notebook 不写入任何内容；若缺少其中任何
# 一项，就会报错，而非自行生成它们，因此读取留出集与决定对其运行什么策略仍是两个独立操作。
#
# **学习目标**
#
# - 根据不可变且完整的候选集复现验证集选择。
# - 验证记录中的留出血缘确由该选择决定。
# - 通过受控的同级变体比较解读成本和风险结果。
# - 使用区间证据和配对证据评估验证与留出表现。
#
# **书中参考**：第 16–20 章
#
# **前置条件**：`17_holdout_predictions`、`18_holdout_backtest`，以及由 `15_risk_management` 冻结的候选集。

# %%
"""回读并评估所选外汇验证血缘及其留出结果。"""

import json
import sqlite3
import warnings
from collections import Counter
from copy import deepcopy
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    OfficialPopulation,
    PredictionResult,
    Result,
    TrainingResult,
    open_study,
)
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import (
    EngineBacktestConfig,
    cost_view,
    ensure_backtest_spec,
)
from case_studies.utils.backtest_runner import resolved_allow_short_selling
from case_studies.utils.cohort_metrics import compute_and_register
from case_studies.utils.paired_metrics import populate_paired_metrics
from case_studies.utils.registry import (
    backtest_run_status,
    load_backtest_metrics,
    load_paired_metrics,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import (
    resolve_canonical_rank1_lineage,
    resolve_solvent_carrier,
    selectable_validation_candidates,
)
from case_studies.utils.uncertainty import ENTIRE_REGISTRY
from utils.paths import get_case_study_dir
from utils.style import COLORS

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-selected-configuration-and-its-holdout-lineage"></a>
#
# ## 解析所选配置及其留出血缘
#
# 选择不是参数，也不会在此作出。`resolve_solvent_carrier` 会从基线、仓位配置和风险覆盖阶段中已登记的验证回测里，
# 选出保持偿付能力且属于当前生效代次的最高 Sharpe 运行。成本变体不属于候选项：它是某项选择的后代，而非参与选择的
# 项目。本页面上的任何内容都不能更改该选择。
#
# 留出血缘通过 CONFIGURATION 匹配所选项——模型族、配置名称、标签和检查点——而非通过验证模型的训练哈希匹配。
# 真正的重新训练不会共用该哈希；这正是它属于重新训练的原因。若以验证训练哈希查询血缘，至多只能找到在后续窗口
# 上评分的验证拟合。
#
# 这里没有锁或台账。规则只有一条：取验证排名第一的配置，用留出窗口之前的全部数据重新训练并生成预测，再对结果运行
# 同一个回测配置。早期设计会在研究锁中预先登记血缘，使留出集成为一次性事务，因而无法修正——上游任何修复都需要
# 重新训练，但锁会禁止重训，而且无法重新签发。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)

# 选择结果是基线、配置和风险覆盖阶段中已登记的验证回测里 Sharpe 最高者，并且只考虑保持偿付能力、且属于当前生效代次
# 的运行。选择从注册表读取，因此本页面不会报告验证阶段未排在首位的配置。
# 冻结集合就是候选范围，与 `17` 和 `18` 相同。本页面会将该配置作为案例结论，因此也在同一受限范围内解析，
# 而不查询整个注册表——否则，集合从未接纳的行仍可能改变共同支持交集，并进而改变被报告的获准行。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
ADMITTED = frozenset(holdout_candidates.members)
# 获准回测背后的预测集。`compute_and_register` 按预测而非按回测限定候选组；若不限定范围，它会在整个注册表上计算
# 有效试验数和 Deflated Sharpe，包括所有已退役代次和未被任何总体发布的配置。Deflated Sharpe 会除以 K，因此
# 不限定范围的调用会针对一个本页面不描述的总体计算校正值。
with sqlite3.connect(str(get_case_study_dir(CASE_STUDY_ID) / "run_log" / "registry.db")) as _con:
    ADMITTED_PREDICTIONS = [
        row[0]
        for row in _con.execute(
            "SELECT DISTINCT prediction_hash FROM backtest_runs "
            f"WHERE backtest_hash IN ({','.join('?' * len(ADMITTED))})",
            tuple(sorted(ADMITTED)),
        )
    ]
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=ADMITTED)

selected_validation = study.results.open(str(carrier["val_backtest_hash"]))
selected_prediction = study.results.open(str(carrier["val_prediction_hash"]))
selected_training = study.results.open(str(carrier["training_hash"]))
selected_record = selected_validation.registry_record()
selected_prediction_record = selected_prediction.registry_record()
selected_training_record = selected_training.registry_record()
selected_training_spec = selected_training.spec()
selected_computation = selected_training_spec.get("computation", selected_training_spec)

# 本案例在验证集上进行过回测且仍在发布的所有内容：等权基线、配置变体和风险覆盖。成本同级变体不纳入，因为成本变体
# 是选择结果的后代，而非选择候选项。
#
# `selectable_validation_candidates` 正是选择时使用的排序函数；此处传入同一冻结集合，因此下表与选择在构造上使用
# 相同范围，而非依赖两个筛选结果恰好一致。曾经在旁边的查询中重新构造范围，但结果不同：该查询排除了*已退役*
# 集合，而非*已发布*集合。未曾被任何总体列出的回测也未被任何对象取代，因此排除过滤器会将其纳入，而选择所用的
# 成员资格检查不会纳入；其中一行 `56070f34dff1` 的原始 Sharpe 高于所选配置，导致本页面拒绝渲染。
#
# 此处顺序采用 resolver 自身的顺序。候选集中若有保形方法，它会在所有成员均有价格的时间戳上重新排名；因为校准
# 预热期间弃权的决策会被记为零，否则就会与覆盖更长时期的配置器比较。因此每行都保留两个数值：注册表存储的
# `sharpe`，以及选择过程实际使用的 `comparison_sharpe`。
candidate_field = selectable_validation_candidates(CASE_STUDY_ID, admitted=ADMITTED)

pl.DataFrame(
    {
        "field": ["selected backtest", "selected stage", "candidates ranked", "validation Sharpe"],
        "value": [
            selected_validation.hash,
            str(carrier["val_stage"]),
            str(len(candidate_field)),
            f"{carrier['val_sharpe']:.4f}",
        ],
    }
)

# %% [markdown]
# <a id="the-selected-validation-lineage"></a>
#
# ## 所选验证血缘
#
# 模型族、配置、标签、检查点及拟合所读取的数据产物会一并打印，因为留出比较要固定的正是这些内容。来源信息会进行
# 检查，而不只是展示：若选中的训练运行没有记录源代码提交和运行环境，读者就无法复现；无法复现的运行所得留出数值
# 也不构成任何证据。

# %% tags=["results"]
for field in ("label_artifact", "feature_artifacts", "cv"):
    if not selected_computation.get(field):
        raise ValueError(f"the selected training run records no {field}")
if not selected_training_record.get("git_commit"):
    raise ValueError("the selected training run records no source commit")
if not json.loads(selected_training_record.get("runtime_json") or "{}"):
    raise ValueError("the selected training run records no runtime provenance")

selected_identity = pl.DataFrame(
    {
        "field": [
            "label",
            "family",
            "configuration",
            "checkpoint kind",
            "checkpoint value",
            "training hash",
            "prediction hash",
            "validation backtest hash",
            "source commit",
        ],
        "value": [
            str(selected_training_spec["label"]),
            str(selected_training_spec["family"]),
            str(selected_training_spec["config_name"]),
            str(selected_prediction_record["checkpoint_kind"]),
            str(selected_prediction_record["checkpoint_value"]),
            selected_training.hash,
            selected_prediction.hash,
            selected_validation.hash,
            str(selected_training_record["git_commit"]),
        ],
    }
)
selected_identity

# %% [markdown]
# <a id="validation-candidate-evidence"></a>
#
# ## 验证候选证据
#
# 下方保留所有候选项。展示顺序复现了选择规则；IC 和除 Sharpe 外的所有指标都仅作描述。

# %% tags=["results"]


def _metric_row(result: BacktestResult) -> dict[str, Any]:
    metrics = load_backtest_metrics(
        CASE_STUDY_ID,
        backtest_hash=result.hash,
        case_dir=study.root,
    )
    if metrics.height != 1:
        raise ValueError(f"backtest {result.hash} has {metrics.height} metric rows")
    return metrics.row(0, named=True)


candidate_rows = []
for _candidate in candidate_field:
    member_hash = _candidate["backtest_hash"]
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult) or not result.complete:
        raise ValueError(f"candidate {member_hash} is not a complete backtest")
    record = result.registry_record()
    lineage = result.lineage()
    training = lineage["training_spec"]
    prediction = Result.open(study, record["prediction_hash"])
    if not isinstance(prediction, PredictionResult):
        raise TypeError(f"candidate {member_hash} does not reference a prediction")
    prediction_record = prediction.registry_record()
    metric = _metric_row(result)
    if record["stage"] not in {"signal", "allocation", "risk_overlay"}:
        raise ValueError(f"candidate {member_hash} has an ineligible stage")
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"candidate {member_hash} lacks Sharpe interval evidence")
    candidate_rows.append(
        {
            "backtest_hash": result.hash,
            "prediction_hash": record["prediction_hash"],
            "stage": record["stage"],
            "label": training["label"],
            "family": training["family"],
            "config_name": training["config_name"],
            "checkpoint_kind": prediction_record["checkpoint_kind"],
            "checkpoint_value": prediction_record["checkpoint_value"],
            "sharpe": metric["sharpe"],
            "comparison_sharpe": _candidate["comparison_sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
        }
    )

# 不重新排序：行已经按选择规则的排名顺序到达，因此首行按构造就是所选配置。仍保留下方检查，而且它现在是真正有效
# 的检查——若 resolver 返回的候选范围首项不是它刚解析出的配置，检查就会失败；这表示同一函数的两部分逻辑已不一致。
candidate_evidence = pl.DataFrame(candidate_rows)
if candidate_evidence["backtest_hash"][0] != selected_validation.hash:
    raise ValueError(
        f"the ranked candidate field begins with {candidate_evidence['backtest_hash'][0]} "
        f"and the resolved carrier is {selected_validation.hash}. Both come from "
        "`selectable_validation_candidates` over the same admitted set, so the ranking and "
        "the resolution disagree with each other."
    )
candidate_evidence

# %% tags=["results"]
candidate_figure = px.scatter(
    candidate_evidence,
    x="sharpe",
    y="family",
    color="stage",
    facet_row="label",
    hover_data=["config_name", "backtest_hash"],
    title="Validation Sharpe distribution for the immutable FX candidate set",
    labels={"sharpe": "Validation Sharpe", "family": "Model family"},
)
candidate_figure.add_vline(x=0, line_dash="dot", line_color=COLORS["recede"])
candidate_figure.show()

# %% [markdown]
# <a id="controlled-cost-and-risk-comparisons"></a>
#
# ## 受控的成本与风险比较
#
# 成本敏感性和风险覆盖结果从各自正式总体读取。只有在移除正在变化的字段后，其预测、信号、仓位配置、再平衡、
# 执行和价格身份都与所选血缘一致，同级变体才会进入比较。

# %% tags=["results"]


def _comparison_projection(
    result: BacktestResult,
    *,
    omit_costs: bool,
    omit_risk: bool,
) -> dict[str, Any]:
    projected = deepcopy(result.spec())
    projected.pop("chapter", None)
    projected.pop("_runtime_backtest_config", None)
    if omit_risk:
        projected.get("strategy", {}).pop("risk", None)
    metadata = projected.get("backtest_config", {}).get("metadata")
    if isinstance(metadata, dict):
        metadata.pop("chapter", None)
        # 这是一个绝对文件系统路径，`case_studies/utils/registry/specs.py` 也出于相同原因将其从身份哈希中排除；
        # 在此比较它会使投影依赖于写入该行时使用的检出环境。
        metadata.pop("preset_path", None)
    if omit_costs:
        config = projected.get("backtest_config", {})
        config.pop("commission", None)
        config.pop("slippage", None)
# 比较的各行由登记时使用的引擎版本序列化，因此 `BacktestConfig` 后续新增的字段可能只出现在一侧，尽管两行描述的
# 是同一策略。`ml4t-backtest` 从 0.1.3 升至 0.1.6 时新增了 `account.lock_notional_update_mode` 和
# `position_sizing.share_rounding`；该注册表中 2026-09-12 之前写入的每一行都缺少这两个字段，因此之后写入的成本
# 同级结果无法匹配任何所选策略，本 notebook 会以 "no controlled cost siblings match" 停止。将双方都通过当前安装
# 的模式进行往返序列化，可用同一套字段表达比较，因此它回答的是两次运行是否描述相同策略，而非哪种引擎写入了被
# 比较的行；今后新增字段也会自动覆盖，无需逐项列出。`ensure_backtest_spec` 则有意不进行往返序列化，因为其结果
# 会被哈希，丢弃未知键会改变身份；而此处只作比较，不生成哈希。由于 dataclass 固定了模式并丢弃未知键，因此会
# 将元数据合并回序列化结果。
    config = projected.get("backtest_config", {})
    if EngineBacktestConfig is not None and config:
        original_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rebuilt = EngineBacktestConfig.from_dict(config).to_dict()
        if omit_costs:
            rebuilt.pop("commission", None)
            rebuilt.pop("slippage", None)
        rebuilt_metadata = dict(rebuilt.get("metadata") or {})
        rebuilt_metadata.update(original_metadata)
        rebuilt["metadata"] = rebuilt_metadata
        projected["backtest_config"] = rebuilt
    return {
        "prediction_hash": result.registry_record()["prediction_hash"],
        "spec": projected,
    }


cost_population = OfficialPopulation.one(study, name=f"{CASE_STUDY_ID}:cost-sensitivity-backtests")
risk_population = OfficialPopulation.one(study, name=f"{CASE_STUDY_ID}:risk-overlay-backtests")
cost_population.require_complete()
risk_population.require_complete()

selected_cost_core = _comparison_projection(selected_validation, omit_costs=True, omit_risk=True)
selected_risk_core = _comparison_projection(selected_validation, omit_costs=False, omit_risk=True)

cost_rows = []
for member_hash in cost_population.members:
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult):
        raise TypeError("cost population contains a non-backtest result")
    if _comparison_projection(result, omit_costs=True, omit_risk=True) != selected_cost_core:
        continue
    costs = cost_view(result.spec())
    metric = _metric_row(result)
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"cost sibling {result.hash} lacks Sharpe interval evidence")
    cost_rows.append(
        {
            "total_cost_bps": costs["commission_bps"] + costs["slippage_bps"],
            "sharpe": metric["sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
            "backtest_hash": result.hash,
        }
    )
if not cost_rows:
    raise ValueError("no controlled cost siblings match the selected strategy")
cost_evidence = pl.DataFrame(cost_rows).sort("total_cost_bps")
cost_evidence

# %% tags=["results"]
cost_figure = px.line(
    cost_evidence,
    x="total_cost_bps",
    y="sharpe",
    markers=True,
    title="Validation Sharpe for exact cost siblings of the selected FX strategy",
    labels={"total_cost_bps": "Total cost per traded leg (basis points)", "sharpe": "Sharpe"},
)
cost_figure.add_hline(y=0, line_dash="dot", line_color=COLORS["recede"])
cost_figure.show()

# %% tags=["results"]
risk_rows = []
for member_hash in risk_population.members:
    result = Result.open(study, member_hash)
    if not isinstance(result, BacktestResult):
        raise TypeError("risk population contains a non-backtest result")
    if _comparison_projection(result, omit_costs=False, omit_risk=True) != selected_risk_core:
        continue
    metric = _metric_row(result)
    if any(metric.get(name) is None for name in ("sharpe", "sharpe_ci95_lo", "sharpe_ci95_hi")):
        raise ValueError(f"risk sibling {result.hash} lacks Sharpe interval evidence")
    risk = result.spec()["strategy"]["risk"]
    risk_rows.append(
        {
            "risk_name": risk["name"],
            "sharpe": metric["sharpe"],
            "sharpe_ci95_lo": metric["sharpe_ci95_lo"],
            "sharpe_ci95_hi": metric["sharpe_ci95_hi"],
            "backtest_hash": result.hash,
        }
    )
if not risk_rows:
    raise ValueError("no controlled risk siblings match the selected strategy")
risk_evidence = pl.DataFrame(risk_rows).sort("sharpe", descending=True)
risk_evidence

# %% tags=["results"]
risk_figure = px.bar(
    risk_evidence.sort("sharpe"),
    x="sharpe",
    y="risk_name",
    orientation="h",
    title="Validation Sharpe for exact risk siblings of the selected FX strategy",
    labels={"sharpe": "Sharpe", "risk_name": "Position-risk rule"},
)
risk_figure.add_vline(x=0, line_dash="dot", line_color=COLORS["recede"])
risk_figure.show()

# %% [markdown]
# 成本曲线可以单调、非单调、全为正值或全为负值。计算出的摘要会报告实际形状，而不要求曲线与零线相交。
# 风险行按描述性指标排序，不会取代候选集选择规则。

# %% tags=["results"]
cost_differences = cost_evidence.get_column("sharpe").diff().drop_nulls()
if (cost_differences < 0).all():
    cost_shape = "strictly decreasing over the declared grid"
elif (cost_differences <= 0).all():
    cost_shape = "nonincreasing over the declared grid"
else:
    cost_shape = "nonmonotone over the declared grid"

if (cost_evidence.get_column("sharpe") > 0).all():
    sign_summary = "all observed Sharpe estimates are positive"
elif (cost_evidence.get_column("sharpe") < 0).all():
    sign_summary = "all observed Sharpe estimates are negative"
else:
    sign_summary = "the observed Sharpe estimates include both signs or zero"

controlled_summary = pl.DataFrame(
    {
        "comparison": ["cost sensitivity", "position-risk controls"],
        "finding": [
            f"Sharpe is {cost_shape}; {sign_summary}.",
            (
                f"The highest point estimate belongs to {risk_evidence['risk_name'][0]}; "
                "the interval columns determine whether that ordering is resolved."
            ),
        ],
    }
)
controlled_summary

# %% [markdown]
# <a id="require-the-holdout-lineage-the-selected-configuration-determines"></a>
#
# ## 要求使用所选配置决定的留出血缘
#
# 留出结果不能是碰巧带有 holdout split 的任意结果，而必须由所选配置决定。匹配依据不是验证训练哈希——真正的重新
# 训练不会共用验证模型的训练身份，这正是重新训练的目的——也不是模型族、配置名称和标签，因为多个训练规格可能
# 共用这三个名称。此处会按照 `17_holdout_predictions` 的方式推导留出训练身份，并按该哈希查询结果。

# %% tags=["results"]
_carrier_ck = selected_prediction_record["checkpoint_kind"]
_carrier_cv = selected_prediction_record["checkpoint_value"]
_observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{carrier['label']}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
EXPECTED_HOLDOUT_TRAINING_HASH = training_hash_from_spec(
    build_holdout_training_spec(
        study,
        study.results.open(carrier["training_hash"]).spec(),
        timeline=_observation_timeline,
        case_study=CASE_STUDY_ID,
    )
)
with sqlite3.connect(str(study.root / "run_log" / "registry.db")) as _conn:
    _holdout_rows = _conn.execute(
        """
        SELECT prediction_hash
        FROM prediction_sets
        WHERE split = 'holdout'
          AND training_hash = ?
          AND checkpoint_kind IS ? AND checkpoint_value IS ?
        ORDER BY prediction_hash
        """,
        (EXPECTED_HOLDOUT_TRAINING_HASH, _carrier_ck, _carrier_cv),
    ).fetchall()
if len(_holdout_rows) != 1:
    raise ValueError(
        f"holdout training run {EXPECTED_HOLDOUT_TRAINING_HASH} resolves "
        f"{len(_holdout_rows)} prediction sets at checkpoint {_carrier_ck}={_carrier_cv}; "
        "exactly one is required - run 17_holdout_predictions, or delete the superseded one"
    )
holdout_prediction = Result.open(study, _holdout_rows[0][0])

_holdout_backtests = (
    study.backtests.table()
    .filter((pl.col("prediction_hash") == holdout_prediction.hash) & pl.col("complete"))
    .get_column("backtest_hash")
    .to_list()
)
if len(_holdout_backtests) != 1:
    raise ValueError(
        f"holdout prediction {holdout_prediction.hash} has {len(_holdout_backtests)} complete "
        "backtests; exactly one is required - run 18_holdout_backtest"
    )
holdout_backtest = Result.open(study, _holdout_backtests[0])

# 留出预测上存在一次完整回测，并不表示它就是所选策略重放产生的回测；仅比较 `strategy` 块也无法弥补差异：
# 佣金、滑点、账户设置和价格身份都在该块之外，因此成本变体或使用过时价格、但登记在同一预测集下的运行，
# 都可能通过策略比较并被错误报告为所选策略的留出结果。
#
# 按设计，回测哈希涵盖所有会改变结果的输入。因此，此处会完全按照 `18_holdout_backtest` 的方式重建预期规格：
# 所选策略已登记的规格、留出预测、按策略声明的预热期加载的留出价格框架，以及该框架的摘要；并要求已登记回测的
# 身份必须与之完全相同，而非仅仅相似。
_holdout_prices = load_backtest_prices_for(
    CASE_STUDY_ID,
    str(carrier["label"]),
    split="holdout",
    warmup_periods=strategy_warmup_periods(json.loads(selected_record["spec_json"])),
)
_expected_spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    get_backtest_config(CASE_STUDY_ID),
    json.loads(selected_record["spec_json"]),
    prices=_holdout_prices,
    prediction_hash=holdout_prediction.hash,
    initial_cash=get_backtest_config(CASE_STUDY_ID).initial_cash,
)
_expected_spec["chapter"] = "ch20"
_expected_spec.setdefault("input_identity", {})["prices"] = value_digest(_holdout_prices)
_expected_spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(
    _expected_spec, None
)
EXPECTED_HOLDOUT_BACKTEST_HASH = backtest_run_status(
    CASE_STUDY_ID, holdout_prediction.hash, _expected_spec
).backtest_hash
if holdout_backtest.hash != EXPECTED_HOLDOUT_BACKTEST_HASH:
    raise ValueError(
        f"the registered holdout backtest is {holdout_backtest.hash}, but replaying the "
        f"carrier on the holdout produces {EXPECTED_HOLDOUT_BACKTEST_HASH}. The registered "
        "run is a different configuration, not this carrier's holdout - re-run "
        "18_holdout_backtest rather than reporting it."
    )

holdout_training = Result.open(study, holdout_prediction.registry_record()["training_hash"])

if not isinstance(holdout_training, TrainingResult) or not holdout_training.complete:
    raise ValueError("the holdout training result is incomplete")
if not isinstance(holdout_prediction, PredictionResult) or not holdout_prediction.complete:
    raise ValueError("the holdout prediction result is incomplete")
if not isinstance(holdout_backtest, BacktestResult) or not holdout_backtest.complete:
    raise ValueError("the holdout backtest result is incomplete")
if any(
    result.execution_tier != "canonical"
    for result in (holdout_training, holdout_prediction, holdout_backtest)
):
    raise ValueError("holdout lineage must use canonical execution")
# 若留出训练身份与验证训练身份相同，就说明重新设定键没有改变任何内容：模型仍是在验证集上拟合后向前预测，
# 而非训练到留出窗口之前。
if holdout_training.hash == selected_training.hash:
    raise ValueError(
        f"the holdout training identity equals the validation one ({selected_training.hash}), "
        "so the holdout model was not refitted"
    )
if not holdout_backtest.spec().get("input_identity", {}).get("prices"):
    raise ValueError("the holdout backtest lacks canonical price identity")

_holdout_fold = holdout_training.spec()["computation"]["cv"]["folds"][-1]
holdout_identity = pl.DataFrame(
    {
        "field": [
            "holdout training",
            "holdout prediction",
            "holdout backtest",
            "holdout train window",
            "holdout evaluation window",
        ],
        "value": [
            holdout_training.hash,
            holdout_prediction.hash,
            holdout_backtest.hash,
            f"{_holdout_fold['train_start']} to {_holdout_fold['train_end']}",
            f"{_holdout_fold['val_start']} to {_holdout_fold['val_end']}",
        ],
    }
)
holdout_identity

# %% [markdown]
# <a id="validation-and-holdout-evidence"></a>
#
# ## 验证与留出证据
#
# 点估计和区间按确切的所选身份展示。统计比较使用已登记的配对证据。留出结果可以否定验证结果，但不能触发回退
# 或重新选择。

# %% tags=["results"]
required_metrics = {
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
for period, result in (("validation", selected_validation), ("holdout", holdout_backtest)):
    metrics = _metric_row(result)
    if any(
        metrics.get(name) is None or not np.isfinite(metrics[name]) for name in required_metrics
    ):
        raise ValueError(f"{period} result lacks finite performance evidence")
    performance_rows.append(
        {
            "period": period,
            "backtest_hash": result.hash,
            **{name: metrics[name] for name in required_metrics},
        }
    )
selected_performance = pl.DataFrame(performance_rows)
selected_performance

# %% tags=["results"]
performance_figure = px.bar(
    selected_performance,
    x="period",
    y="sharpe",
    error_y=selected_performance.get_column("sharpe_ci95_hi")
    - selected_performance.get_column("sharpe"),
    error_y_minus=selected_performance.get_column("sharpe")
    - selected_performance.get_column("sharpe_ci95_lo"),
    title="Selected FX strategy Sharpe in validation and holdout windows",
    labels={"period": "Window", "sharpe": "Sharpe"},
)
performance_figure.add_hline(y=0, line_dash="dot", line_color=COLORS["recede"])
performance_figure.show()

# %% [markdown]
# <a id="register-the-cohort-and-paired-evidence-this-section-reads"></a>
#
# ### 登记本节读取的候选组和配对证据
#
# 自助法比较和候选组有效秩统计量会在此实际计算，而非假定已存在：读取这些结果的 notebook 也负责生成它们，因此
# 无需先在其他位置填充。
#
# 所选配置会显式传入，而非交由填充器自行选择。若由填充器自行选择，它会按原始 Sharpe 为注册表排名，成为
# `resolve_solvent_carrier` 和成本搜索之外的第二个选择器；而原始排名不识别已退役代次，因此会配对已取代的
# conformal-v2 回测，并描述本案例不会报告的配置。

# %% tags=["results"]
_periods_per_year = int(
    yaml.safe_load((get_case_study_dir(CASE_STUDY_ID) / "config" / "setup.yaml").read_text())[
        "evaluation"
    ]["periods_per_year"]
)
# 若某候选组的领先者持有恒定仓位，候选组统计量会针对每项指标分别发出警告——Deflated Sharpe 需要收益方差和
# 相关矩阵，而恒定仓位下二者都未定义。警告会收集起来而不直接打印：每条警告都包含触发它的模块绝对路径，这是
# 当前机器上的路径，不应进入提交的 notebook。警告的含义是数量，因此这里只报告计数。
with warnings.catch_warnings(record=True) as _cohort_warnings:
    warnings.simplefilter("always")
    _cohort_counts = compute_and_register(CASE_STUDY_ID, prediction_hashes=ADMITTED_PREDICTIONS)
_undefined = Counter(str(entry.message).split(" for ")[0] for entry in _cohort_warnings)
# 上方的候选组调用限定于 `ADMITTED_PREDICTIONS`，而此处不作限制：配对结果从所有已登记预测集中选取。范围在此显式
# 指定，而非采用默认值；是否缩小该范围是与此行分开的另一项决定。
_paired_rows = populate_paired_metrics(
    CASE_STUDY_ID,
    periods_per_year=_periods_per_year,
    carrier=resolve_canonical_rank1_lineage(CASE_STUDY_ID, admitted=ADMITTED),
    replace_all=True,
    prediction_hashes=ENTIRE_REGISTRY,
)
print(
    f"cohort_metrics: {sum(_cohort_counts[k] for k in ('family', 'stagelabel', 'label'))} rows; "
    f"backtest_paired_metrics: {sum(1 for row in _paired_rows if 'skip' not in row)} pairs"
)
for _metric, _count in sorted(_undefined.items()):
    print(f"  undefined on a constant-position cohort: {_metric} x{_count}")

# %% tags=["results"]
holdout_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=holdout_backtest.hash,
    case_dir=study.root,
)
validation_pairs = load_paired_metrics(
    CASE_STUDY_ID,
    challenger_hash=selected_validation.hash,
    case_dir=study.root,
)
if holdout_pairs.is_empty() or validation_pairs.is_empty():
    raise ValueError("required paired validation or holdout evidence is missing")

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
            **{name: values[name] for name in paired_required},
        }
    )
paired_evidence = pl.DataFrame(paired_rows)
paired_evidence

# %% [markdown]
# <a id="return-and-drawdown-paths"></a>
#
# ## 收益和回撤路径
#
# 每个区间都从初始财富开始复利计算各自的日收益。图中不会将互不连续的验证和留出日历拼接在一起。

# %% tags=["results"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for period, result in (("validation", selected_validation), ("holdout", holdout_backtest)):
    paths = [path for path in result.artifacts() if path.name == "daily_returns.parquet"]
    if len(paths) != 1:
        raise ValueError(f"{result.hash} must have one daily return artifact")
    returns = pl.read_parquet(paths[0]).select("timestamp", "daily_return").sort("timestamp")
    if returns.get_column("timestamp").n_unique() != returns.height:
        raise ValueError(f"{result.hash} repeats a return timestamp")
    values = returns.get_column("daily_return").to_numpy()
    wealth = np.cumprod(1.0 + values)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    dates = returns.get_column("timestamp").to_list()
    axes[0].plot(dates, wealth, label=period)
    axes[1].plot(dates, drawdown, label=period)

axes[0].set_title("Wealth within each evaluation window")
axes[0].set_ylabel("Growth of 1.0")
axes[1].set_title("Drawdown within each evaluation window")
axes[1].set_ylabel("Drawdown")
for axis in axes:
    axis.set_xlabel("Date")
    axis.legend(frameon=False)
# 此处不使用 `tight_layout`：matplotlibrc 已设置 `figure.constrained_layout.use`，图表已有布局引擎，再请求第二个
# 布局引擎会产生警告。警告会包含内核自己的临时模块路径，进而进入提交的 notebook 并导致输出卫生检查失败。
fig.show()

# %% [markdown]
# <a id="result-interpretation"></a>
#
# ## 结果解读
#
# 下方句子根据已登记指标计算。区间完全高于或低于零时会据此报告；若区间跨越零，则不会将其转化为正面或负面主张。

# %% tags=["results"]


def _interval_read(name: str, point: float, lower: float, upper: float) -> str:
    if lower > 0:
        status = "its interval is above zero"
    elif upper < 0:
        status = "its interval is below zero"
    else:
        status = "its interval includes zero"
    return f"{name}: {point:.3f} [{lower:.3f}, {upper:.3f}]; {status}."


validation_row = selected_performance.filter(pl.col("period") == "validation").row(0, named=True)
holdout_row = selected_performance.filter(pl.col("period") == "holdout").row(0, named=True)
decay_row = paired_evidence.filter(pl.col("comparison") == "holdout minus validation").row(
    0, named=True
)

interpretation = pl.DataFrame(
    {
        "evidence": ["validation", "holdout", "holdout change"],
        "reading": [
            _interval_read(
                "Validation Sharpe",
                validation_row["sharpe"],
                validation_row["sharpe_ci95_lo"],
                validation_row["sharpe_ci95_hi"],
            ),
            _interval_read(
                "Holdout Sharpe",
                holdout_row["sharpe"],
                holdout_row["sharpe_ci95_lo"],
                holdout_row["sharpe_ci95_hi"],
            ),
            _interval_read(
                "Holdout minus validation Sharpe",
                decay_row["sharpe_diff"],
                decay_row["sharpe_diff_ci95_lo"],
                decay_row["sharpe_diff_ci95_hi"],
            ),
        ],
    }
)
interpretation

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 不可变候选集决定确切的所选配置，留出血缘由该选择推导，而非与选择并列记录。
# - 受控的成本和风险证据每次只改变一个策略字段。
# - 留出集不能触发重新选择，因为选择在上游完成并已冻结。
# - 所有针对结果的解读都来自本 notebook 解析的已登记产物，因此重跑会报告相同数值，否则就会失败。
