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
# <a id="holdout-backtest---fx-pairs"></a>
#
# # 留出集回测：外汇货币对
#
# 本 notebook 使用所选配置自身的回测规格，对 `17_holdout_predictions` 登记的留出预测执行回测。策略本身不作任何
# 改动：信号、仓位配置、风险控制、再平衡规则、成本和账户设置都沿用所选配置已登记的规格。发生变化的只是规格所
# 指向的内容——预测集，以及命名本次运行实际读取的留出价格框架的身份。
#
# 将留出回测与重新拟合拆开，才能对留出结果进行诊断。过去二者作为一个事务运行时，回测部分失败会连同模型部分
# 一起丢弃；但调查问题所需的重新训练恰恰是该事务不允许的操作。
#
# **学习目标**
#
# - 使用一个已登记的策略规格，对新的预测集重放策略。
# - 区分复现策略与重新选择策略。
# - 查看留出结果，但不让它改变任何上游决定。
#
# **书中参考**：第 16–20 章
#
# **前置条件**：`17_holdout_predictions`。

# %%
"""使用所选配置的已登记策略运行留出预测回测。"""

import json
import sqlite3

import polars as pl

from case_studies.research import open_study
from case_studies.research.comparison import CandidateSet
from case_studies.research.holdout import build_holdout_training_spec
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_presets import ensure_backtest_spec
from case_studies.utils.backtest_runner import resolved_allow_short_selling, run_backtest
from case_studies.utils.conformal import (
    compute_holdout_conformal_widths,
    ensure_conformal_calibration_identity,
    holdout_conformal_embargo_steps,
)
from case_studies.utils.registry import (
    backtest_run_status,
    load_backtest_metrics,
    read_predictions,
)
from case_studies.utils.registry.specs import training_hash_from_spec
from case_studies.utils.strategy_analysis import resolve_solvent_carrier
from utils.paths import get_case_study_dir

# %% tags=["parameters"]
CASE_STUDY_ID = "fx_pairs"
EXECUTION_TIER = "canonical"
WORKSPACE: str = ""
CANDIDATE_SET_NAME = "fx_pairs:holdout-candidates"

# %% [markdown]
# <a id="resolve-the-same-configuration-and-require-its-holdout-predictions"></a>
#
# ## 解析同一配置，并要求其留出预测存在
#
# 此处会重新解析所选配置，而非从前一个 notebook 传入。解析过程查询已登记的验证回测，因此会返回同一配置；
# 若通过文件或参数传递配置，就会让两个 notebook 有机会彼此不一致，尽管它们各自的操作都没有错误。
#
# 本 notebook 无法自行推导重新拟合是否已运行。若尚未运行，会明确指出缺少的结果，而非只报告查询为空。

# %% tags=["results"]
study = open_study(CASE_STUDY_ID, execution_tier=EXECUTION_TIER, workspace=WORKSPACE or None)
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
bt_config = get_backtest_config(CASE_STUDY_ID)

# 传入与 `17_holdout_predictions` 解析时相同的冻结集合，并以相同方式将其传入解析过程，而非事后与解析结果比较。
# 本 notebook 会重新解析，而非继承上游结果，因此限制可选集合才能从构造上确保二者一致。
holdout_candidates = CandidateSet.one(study, name=CANDIDATE_SET_NAME)
carrier = resolve_solvent_carrier(CASE_STUDY_ID, admitted=frozenset(holdout_candidates.members))
LABEL = str(carrier["label"])

validation_prediction = study.results.open(carrier["val_prediction_hash"])
validation_record = validation_prediction.registry_record()

# 留出预测通过此处推导留出训练身份并精确查询来解析，而不是按所选配置的模型族、配置名称和标签匹配。
# 这些名称无法唯一识别训练规格：此前使用不同折、特征或交叉验证结构重新拟合，仍会保留相同的三个名称；若它恰好
# 是唯一一行，就会被静默选中。按照与 `17` 相同的方式推导规格并计算哈希，可确保本 notebook 接受的正是 `17`
# 会生成的运行，不接受其他运行。
observation_timeline = (
    pl.read_parquet(study.root / "labels" / f"{LABEL}.parquet")
    .get_column("timestamp")
    .unique()
    .sort()
    .to_list()
)
holdout_training_spec = build_holdout_training_spec(
    study,
    study.results.open(carrier["training_hash"]).spec(),
    timeline=observation_timeline,
    case_study=CASE_STUDY_ID,
)
EXPECTED_TRAINING_HASH = training_hash_from_spec(holdout_training_spec)

with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _conn:
    _rows = _conn.execute(
        """
        SELECT prediction_hash
        FROM prediction_sets
        WHERE split = 'holdout'
          AND training_hash = ?
          AND checkpoint_kind IS ?
          AND checkpoint_value IS ?
        ORDER BY prediction_hash
        """,
        (
            EXPECTED_TRAINING_HASH,
            validation_record["checkpoint_kind"],
            validation_record["checkpoint_value"],
        ),
    ).fetchall()

if not _rows:
    raise RuntimeError(
        f"no holdout prediction set is registered for training run {EXPECTED_TRAINING_HASH} "
        f"at checkpoint {validation_record['checkpoint_kind']}="
        f"{validation_record['checkpoint_value']}; run 17_holdout_predictions first"
    )
if len(_rows) > 1:
    raise RuntimeError(
        f"training run {EXPECTED_TRAINING_HASH} registered {len(_rows)} holdout prediction sets "
        f"at one checkpoint: {sorted(row[0] for row in _rows)}. One checkpoint has one "
        "prediction generation; delete the superseded one rather than choosing between them here."
    )
HOLDOUT_PREDICTION_HASH = _rows[0][0]

pl.DataFrame(
    {
        "field": [
            "selected backtest",
            "selected stage",
            "family",
            "configuration",
            "label",
            "validation prediction",
            "holdout prediction",
        ],
        "value": [
            str(carrier["val_backtest_hash"]),
            str(carrier["val_stage"]),
            str(carrier["family"]),
            str(carrier["config_name"]),
            LABEL,
            str(carrier["val_prediction_hash"]),
            HOLDOUT_PREDICTION_HASH,
        ],
    }
)

# %% [markdown]
# <a id="run-the-selected-configuration-on-the-holdout"></a>
#
# ## 在留出集上运行所选配置
#
# 该规格沿用所选配置自身已登记的规格，只重新指向预测集并更新章节标签。其余内容不会从本 notebook 的默认值重新
# 构造，因为只有当两次运行仅覆盖区间不同时，留出结果才可与验证结果比较。
#
# 价格框架会按照策略自身的预热期加载；预热期从规格中读取，而非自行假定。`run_backtest` 不会截去价格下界，原因
# 正在于此：该配置使用 `mvo_ledoit_wolf` 配置器，它属于调用方应额外加载前缀的滚动估计器；之后再对收益框架
# 按窗口切片，因此预热行会扩展配置器可读取的数据，而不会扩展实际测量的区间。
#
# 对当前配置而言，预热行不会改变结果：有无 63 个观测的前缀，留出收益序列逐位完全一致，因此下方数值不依赖该
# 前缀。仍然会按规格加载它；静默忽略已声明的预热期，只能算偶然正确。

# %% tags=["results"]
carrier_spec = json.loads(carrier["spec_json"])
WARMUP_PERIODS = strategy_warmup_periods(carrier_spec)
prices = load_backtest_prices_for(
    CASE_STUDY_ID, LABEL, split="holdout", warmup_periods=WARMUP_PERIODS
)
predictions = read_predictions(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH)
print(f"Prices: {len(prices):,} rows, {prices['symbol'].n_unique()} pairs")
print(f"  warmup: {WARMUP_PERIODS} observation(s) before the holdout opens")
print(f"Predictions: {predictions.height:,} rows, {predictions['timestamp'].n_unique()} sessions")

spec = ensure_backtest_spec(
    CASE_STUDY_ID,
    bt_config,
    carrier_spec,
    prices=prices,
    prediction_hash=HOLDOUT_PREDICTION_HASH,
    initial_cash=bt_config.initial_cash,
)
spec["chapter"] = "ch20"
# `ensure_backtest_spec` 除预测哈希外不会更改已经规范化的规格，因此所选配置的 `input_identity.prices` 会保留到留出
# 回测中，登记血缘由此会指向一个本次运行从未读取过的验证价格框架。此处摘要对应的是本 notebook 实际传给引擎的框架。
spec.setdefault("input_identity", {})["prices"] = value_digest(prices)

# fx 当前配置使用 `mvo_ledoit_wolf` 配置器，因此目前不会触发该问题。保留此检查是因为选择结果可能变化：
# `conformal_weighted` 配置依据验证残差校准出的区间宽度配置仓位；若留出预测旁没有相应宽度，运行器就会根据留出
# 集自身的结果生成这些宽度——这会让留出集决定自身的仓位规模。
allocation = spec.get("strategy", {}).get("allocation", {})
NEEDS_CALIBRATION = allocation.get("method") == "conformal_weighted"
if NEEDS_CALIBRATION:
    embargo_steps = holdout_conformal_embargo_steps(CASE_STUDY_ID, LABEL)
    spec = ensure_conformal_calibration_identity(spec, holdout_embargo_steps=embargo_steps)

# 此处依据回测哈希而非字段比较进行保护，因为按构造，所有会改变结果的输入都包含在该哈希中；逐字段保护则必须把
# 所有字段都列对。该检查在运行前解析，因此在确认已登记内容前，不会对留出集执行任何评估。
spec["backtest_config"]["account"]["allow_short_selling"] = resolved_allow_short_selling(spec, None)
prospective_hash = backtest_run_status(CASE_STUDY_ID, HOLDOUT_PREDICTION_HASH, spec).backtest_hash
with sqlite3.connect(str(CASE_DIR / "run_log" / "registry.db")) as _conn:
    _registered = {
        row[0]
        for row in _conn.execute(
            "SELECT backtest_hash FROM backtest_runs WHERE prediction_hash = ?",
            (HOLDOUT_PREDICTION_HASH,),
        ).fetchall()
    }
_superseded = sorted(_registered - {prospective_hash})
if _superseded:
    raise RuntimeError(
        "the holdout window already carries a backtest of a different configuration: "
        + ", ".join(_superseded)
        + f". This run would register {prospective_hash} and has not run. Delete the earlier "
        "one rather than leaving the window carrying two answers."
    )

if NEEDS_CALIBRATION:
    widths = compute_holdout_conformal_widths(
        CASE_STUDY_ID,
        carrier["val_prediction_hash"],
        HOLDOUT_PREDICTION_HASH,
        alpha=float(allocation.get("alpha", 0.2)),
        min_calibration_n=int(allocation["min_calibration_n"]),
        embargo_steps=embargo_steps,
        write=True,
    )
    print(f"Conformal widths: {widths.height:,} rows, embargo {embargo_steps} observation(s)")

result = run_backtest(
    CASE_STUDY_ID,
    HOLDOUT_PREDICTION_HASH,
    spec,
    prices=prices,
    predictions=predictions,
    label=LABEL,
    register=True,
    initial_cash=bt_config.initial_cash,
    calendar=bt_config.calendar,
)
if result.backtest_hash != prospective_hash:
    raise RuntimeError(
        f"the guard predicted {prospective_hash} and the runner registered "
        f"{result.backtest_hash}; a guard that has stopped predicting the hash lets "
        "everything through while looking correct"
    )
print(f"Holdout backtest: {result.backtest_hash}")

# %% [markdown]
# <a id="validation-and-holdout-side-by-side"></a>
#
# ## 并列展示验证结果与留出结果
#
# 此处并列打印两行结果，不作解释。二者差异是否能说明任何问题，由 `19_strategy_analysis` 回答；回答该问题需要
# 候选分布和区间证据，这两者都不属于只负责生成一项结果的 notebook。

# %% tags=["results"]
REPORTED = ("sharpe", "cagr", "volatility", "max_drawdown")


def _metrics(backtest_hash: str, split: str) -> dict[str, object]:
    metrics = load_backtest_metrics(CASE_STUDY_ID, backtest_hash=backtest_hash, case_dir=study.root)
    if metrics.height != 1:
        raise ValueError(f"backtest {backtest_hash} has {metrics.height} metric rows")
    row = metrics.row(0, named=True)
    return {
        "split": split,
        "backtest_hash": backtest_hash,
        **{name: row.get(name) for name in REPORTED},
    }


pl.DataFrame(
    [
        _metrics(str(carrier["val_backtest_hash"]), "validation"),
        _metrics(result.backtest_hash, "holdout"),
    ]
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# - 此处运行的配置是所选配置的已登记规格，而非根据本 notebook 自身默认值重建的策略。
# - 留出预测集通过此处推导的训练身份匹配，而非通过多个训练规格共用的模型族和配置名称匹配。
# - 价格框架会带上策略声明的预热区间。它不会改变当前配置的结果；这一点是测量结果，而非假设。
# - 此处不会修改已在验证集上完成并登记的选择。
