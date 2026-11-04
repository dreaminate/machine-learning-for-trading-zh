"""面向读者的加密货币永续合约资金费率案例工作流辅助函数。"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl

from case_studies.research import (
    DecisionArtifact,
    ModelPlan,
    OfficialPopulation,
    StateTransitionPolicy,
    Study,
    plan_models,
)
from case_studies.research.contracts import ExecutionTier
from case_studies.research.execution import ModelExecution
from case_studies.research.models import ModelRequest
from utils.modeling import load_configs

CASE_STUDY = "crypto_perps_funding"
ALL_LABELS = ("fwd_ret_8h", "fwd_ret_24h", "fwd_dir_8h", "fwd_dir_8h_3c")
REGRESSION_LABELS = ("fwd_ret_8h", "fwd_ret_24h")
OFFICIAL_POPULATION = "crypto-validation-predictions-v1"

CLASSIFICATION_LABELS = tuple(label for label in ALL_LABELS if label not in REGRESSION_LABELS)


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    """打开规范重建流程或隔离的读者预览。"""
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
    elif execution_tier == "preview":
        workspace = workspace or os.environ.get("ML4T_OUTPUT_DIR")
        if workspace is None:
            raise ValueError("preview execution requires an explicit workspace")
    else:
        raise ValueError("execution_tier must be canonical or preview")
    return Study.open(
        CASE_STUDY,
        workspace=Path(workspace).expanduser().resolve(),
    )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_prefix: str | tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """将已声明的标签/配置组合返回为 Polars 目录。

    若 ``config_prefix`` 没有匹配项，就会抛出异常。过去它只是通过 ``startswith`` 应用，因此即使前缀没有匹配任何已声明配置，也会悄悄返回较小的候选集合，而不是报错；只有候选集合*完全*为空时才会被捕获。于是，若前缀漏掉部分标签、但匹配其他标签，就会拟合一个子集而不作提示。这正是 `load_model_configs` 对 `config_names` 采用严格处理的原因。
    """
    prefixes = (
        (config_prefix,)
        if isinstance(config_prefix, str)
        else tuple(config_prefix)
        if config_prefix is not None
        else ()
    )
    matched: set[str] = set()
    rows = []
    for label in labels:
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            hit = next((p for p in prefixes if name.startswith(p)), None)
            if config_prefix is not None and hit is None:
                continue
            if hit is not None:
                matched.add(hit)
            rows.append(
                {
                    "family": family,
                    "label": label,
                    "config_name": name,
                }
            )
    unmatched = sorted(set(prefixes) - matched)
    if unmatched:
        raise ValueError(
            f"{family!r} configuration prefixes match nothing declared by "
            f"labels {list(labels)}: {unmatched}"
        )
    if not rows:
        raise ValueError(f"no declared requests for {family!r}")
    return pl.DataFrame(rows).unique(maintain_order=True)


def model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ModelRequest, ...]:
    """将目录中每一条可见行构建为共享的、尚未解析的模型请求。"""
    required = {"family", "label", "config_name"}
    missing = required - set(request_catalog.columns)
    if missing:
        raise ValueError(f"model request catalog is missing {sorted(missing)}")
    return tuple(
        study.model(
            **row,
            execution_tier=execution_tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
        )
        for row in request_catalog.select(*sorted(required)).iter_rows(named=True)
    )


def declared_menu() -> set[tuple[str, str, str]]:
    """返回已发布训练菜单声明的全部 `(family, label, config_name)` 组合。"""
    return {
        (family, label, str(config["config_name"]))
        for family in ("linear", "gbm", "tabular_dl", "deep_learning")
        for label in ALL_LABELS
        for config in load_configs(CASE_STUDY, label, family)
    }


def unsupported_requests() -> set[tuple[str, str, str]]:
    """返回共享运行器无法按现有方式执行的已声明成员。

    训练菜单为方向标签列出了序列模型配置，但序列运行器无条件解析为回归任务，并抛出“sequence runner currently supports regression labels only”（`case_studies/utils/deep_learning.py`）。根据该规则推导排除项，而不是逐一列出成员，可以让菜单变更后该规则仍然成立，也能让省略项保持可见，而非隐藏在标签筛选器中。
    """
    return {
        member
        for member in declared_menu()
        if member[0] == "deep_learning" and member[1] in CLASSIFICATION_LABELS
    }


def official_model_requests(study: Study) -> tuple[ModelRequest, ...]:
    """构建本案例研究声明的完整规范模型集合。"""
    declared = (
        (model_request_catalog("linear"), {}),
        (model_request_catalog("gbm"), {}),
        (
            model_request_catalog("tabular_dl", config_prefix="tabm"),
            {"class_weight": "balanced", "device": "cuda"},
        ),
        (
            model_request_catalog("deep_learning", labels=REGRESSION_LABELS),
            {"device": "cuda"},
        ),
    )
    requests = tuple(
        request
        for request_catalog, overrides in declared
        for request in model_requests(
            study,
            request_catalog,
            execution_tier="canonical",
            overrides=overrides,
        )
    )
    covered = {(request.family, request.label, request.config_name) for request in requests}
    omitted = declared_menu() - covered - unsupported_requests()
    if omitted:
        raise ValueError(
            f"the official crypto model population omits declared configurations: {sorted(omitted)}"
        )
    return requests


def plan_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelPlan:
    """在不进行拟合的情况下，解析目录中所有训练和检查点标识。"""
    return plan_models(
        study,
        requests=model_requests(
            study,
            request_catalog,
            execution_tier=execution_tier,
            overrides=overrides,
            preview_reductions=preview_reductions,
        ),
    )


def plan_official_models(study: Study) -> ModelPlan:
    """在不进行拟合的情况下，解析所有规范训练和检查点标识。"""
    return plan_models(study, requests=official_model_requests(study))


def plan_specs(plan: ModelPlan) -> tuple[dict[str, Any], ...]:
    """按计划顺序返回每个已声明检查点对应的已解析计算规格。"""
    return tuple(json.loads(member.spec_json) for member in plan.members)


def declared_contracts(plan: ModelPlan) -> pl.DataFrame:
    """将冻结计划投影为每个已声明检查点一条可见记录。"""
    rows = []
    for member, spec in zip(plan.members, plan_specs(plan), strict=True):
        computation = spec["computation"]
        task = computation.get("task") or {}
        rows.append(
            {
                "family": member.family,
                "label": member.label,
                "config_name": member.config_name,
                "task": task.get("type"),
                "continuous_eval_label": task.get("continuous_eval_label"),
                "checkpoint_kind": member.checkpoint_kind,
                "checkpoint_value": member.checkpoint_value,
                "eligible_rows": computation["expected_prediction_keys"]["n_rows"],
                "training_hash": member.training_hash,
                "prediction_hash": member.prediction_hash,
            }
        )
    # 该字段来自显式声明，而非推断。回归行的 continuous_eval_label 为 null，分类行则是标签名称；计划会先输出所有回归配置，再输出分类配置：gbm 的第一个字符串出现在第 300 行，超出了 polars 的类型推断范围，导致数据框构建失败。linear 和 tabular_dl 的字符串碰巧出现在该范围内，因此能成功构建——但这依赖行顺序，而非任何显式声明。
    return pl.DataFrame(
        rows,
        schema={
            "family": pl.String,
            "label": pl.String,
            "config_name": pl.String,
            "task": pl.String,
            "continuous_eval_label": pl.String,
            "checkpoint_kind": pl.String,
            # 对只保存一个检查点的模型系列（linear），该值为 null；对训练过程中会保存检查点的系列（gbm、tabular_dl），该值为迭代次数。
            "checkpoint_value": pl.Int64,
            "eligible_rows": pl.Int64,
            "training_hash": pl.String,
            "prediction_hash": pl.String,
        },
    )


def freeze_official_model_population(
    study: Study, *, supersedes: str | None = None
) -> OfficialPopulation:
    """在首次拟合开始前登记所有规范模型检查点。

    *supersedes* 指定此快照要替代的模型集合哈希。若自上次快照以来成员发生变化——新增检查点或模型标识改变——就必须提供此值，因为读者会将模型集合名称解析为唯一快照，登记表也不允许同时存在两个当前有效版本。其他案例研究都会从 notebook 参数传入此值；本案例研究过去没有这样做，因此防护条件可能在此处触发，却无从回应，三个模型 notebook 中任何一个都无法重跑。
    """
    return plan_official_models(study).create_population(
        name=OFFICIAL_POPULATION, supersedes=supersedes
    )


def preview_prediction_candidates(
    study: Study, *, labels: Iterable[str], limit: int
) -> pl.DataFrame:
    """返回要进行回测的预览验证集预测，并按标签分别限制数量。

    预览运行不应读取已发布的模型集合。它要回测的预测，应当是本轮运行中该工作区内自己的模型 notebook 写入的预测；这些预测按构造属于预览档位，因此应依据档位选择，而非依据名称。

    改为读取规范目录，不只是范围更大，而是会变成另一种运行：`run_backtests` 会从解析出的预测中取得计划档位，因此预览研究若接收规范预测，就会构建规范计划，并尝试向共享登记表写入官方模型集合。`OfficialPopulation.create` 会拒绝该操作，这说明防护措施正常工作；真正的问题在于提出了错误请求。

    数量上限按标签分别计算，而非对整个数据框统一限制。若对按标签排序的数据框直接取一次 head，预算会被排序最靠前的标签占满，后续标签就会数量不足或完全为空。若某标签结果为零，下方会捕获；若只是低于预算，则不会捕获，也无法察觉。
    """
    labels = list(labels)
    if not labels:
        raise ValueError("preview prediction selection requires at least one label")
    if limit < 1:
        raise ValueError("preview prediction selection requires a positive limit")
    candidates = (
        study.predictions.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("split") == "validation")
            & pl.col("complete")
            & pl.col("label").is_in(labels)
        )
        .sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")
        .group_by("label", maintain_order=True)
        .head(limit)
    )
    starved = [label for label in labels if candidates.filter(pl.col("label") == label).is_empty()]
    if starved:
        raise RuntimeError(
            f"no complete preview validation predictions for {', '.join(starved)}; the model "
            "notebooks have to run in the same workspace before this one"
        )
    return candidates


def _preview_traded_backtests(
    study: Study, label: str, stages: tuple[str, ...] = ("signal", "allocation")
) -> pl.DataFrame:
    """返回此工作区内某个标签的基准和仓位配置结果，并排除空仓结果。

    从未开仓的组合会在每个时段记录恰好为零的收益，因此 Sharpe 为 0.0；在缩减测试样例中所有策略都会亏损，这一数值反而会胜过它们。`14_portfolio_management` 通过只准入交易过所有已声明折的结果，将这类情况排除在规范筛选漏斗之外；预览运行没有可用的折日历，因此只能应用规则中可执行的部分，并剔除完全没有交易的结果。

    实际测得：缩减后的 `conformal_weighted` 运行没有足够历史数据来校准宽度，因此整个区间都空仓，登记的交易数为 0。按 Sharpe 排名时，它在自己的标签中胜出；其所有风险覆盖结果的每一项数值都与它完全相同；`15_risk_management` 因此触发了一项防护，该防护本来用于捕获引擎未安装控制规则的情况——对于没有持仓的组合，这一判断成立；对于引擎本身则不成立。
    """
    return study.backtests.table(include_preview=True).filter(
        (pl.col("label") == label)
        & (pl.col("split") == "validation")
        & (pl.col("execution_tier") == "preview")
        & pl.col("stage").is_in(list(stages))
        & pl.col("complete")
        & pl.col("sharpe").is_not_null()
        & (pl.col("num_trades") > 0)
    )


def allocation_pool(study: Study, *, label: str, canonical: bool) -> list[str]:
    """返回某标签的 `crypto-signal-allocation-{label}` 所准入的回测标识。

    规范运行时，结果就是冻结集合自身的成员。预览运行时没有冻结集合——候选集属于规范数据，且 `CandidateSet.create` 会拒绝预览成员——因此此处返回该工作区生成的基准和仓位配置结果。

    `15_risk_management` 既需要候选池，也需要胜出项：它会将每项风险覆盖结果与其运行所基于的无保护结果配对。若配对差异使用的是另一代次的结果，比较的就是两个不同研究。
    """
    from case_studies.research import CandidateSet

    if canonical:
        return list(CandidateSet.one(study, name=f"crypto-signal-allocation-{label}").members)
    rows = _preview_traded_backtests(study, label)
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline or allocation backtest for {label} traded in this "
            "workspace; 13_backtest and 14_portfolio_management have to run in it first, "
            "and at least one of their results has to open a position"
        )
    return rows.get_column("backtest_hash").to_list()


def selected_final_result(study: Study, *, label: str, canonical: bool):
    """返回 `16_costs` 对某标签定价的配置：风险管理阶段的胜出项。

    筛选漏斗按顺序推进，因此成本敏感性分析应针对上一阶段选出的配置——也就是风险管理阶段的结果，而非仓位配置阶段的结果。若读取仓位配置阶段的胜出项，只要某项风险覆盖改善了无保护组合，成本分析就会针对一个本案例研究不会交付的配置进行，而且这一错误不会显现：成本行已被排除在选择池之外，因此下游不会与成本阶梯结果矛盾。以 `cme_futures` 为例，二者确实不同：覆盖前胜出项的 Sharpe 为 1.209，风险管理后的排名第 1 项为 1.274。

    `crypto-final-validation-{label}` 是 `15_risk_management` 冻结的集合，其中同时包含基准、仓位配置结果和风险覆盖结果，因此其最佳成员就是通过整个筛选漏斗的配置。**无保护组合也可以成为有效的胜出项**：该集合也会准入没有覆盖规则的结果；若某标签的最佳成员不包含风险模块，表示没有控制规则带来改善，而非该标签运行失败。

    预览运行没有冻结集合。等价做法是读取本工作区中第 13、14、15 阶段自身生成的结果，并按相同方式排名、使用相同标识打破并列。
    """
    from case_studies.research import CandidateSet, Result

    if canonical:
        return CandidateSet.one(
            study, name=f"crypto-final-validation-{label}"
        ).best_validation_sharpe()
    rows = _preview_traded_backtests(
        study, label, stages=("signal", "allocation", "risk_overlay")
    ).sort("sharpe", "backtest_hash", descending=[True, False])
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline, allocation or overlay backtest for {label} traded in this "
            "workspace; 13, 14 and 15 have to run in it first, and at least one of their "
            "results has to open a position"
        )
    return Result.open(study, rows.item(0, "backtest_hash"), include_preview=True)


def selected_allocation_results(
    study: Study, *, label: str, canonical: bool, top_n: int = 1
) -> tuple:
    """返回 `15_risk_management` 对某个标签应用风险覆盖规则的配置。

    ``top_n`` 对应 `backtest.sweep.top_n_predictions.risk_overlay`；本案例研究将其声明为 1。2026-09-20 之前，它并不是参数：这里将排名第一项写成了字面值，因此无法读取声明宽度，也无法通过启动参数执行更宽的搜索，而另外四个案例研究都已支持这一能力。当 ``top_n=1`` 时，本函数会按相同排名返回原来由单数函数 ``selected_allocation_result`` 返回的配置。

    排序依据是冻结集合自身的验证集 Sharpe；并列时按标识打破。因此，扩大范围会在原范围后追加结果，而不会改变原有排序。
    """
    from case_studies.research import CandidateSet, Result

    if top_n < 1:
        raise ValueError("the risk overlay needs at least one parent per label")
    if canonical:
        return CandidateSet.one(
            study, name=f"crypto-signal-allocation-{label}"
        ).ranked_validation_sharpe(limit=top_n)
    rows = _preview_traded_backtests(study, label).sort(
        "sharpe", "backtest_hash", descending=[True, False]
    )
    if rows.is_empty():
        raise RuntimeError(
            f"no preview baseline or allocation backtest for {label} traded in this "
            "workspace; 13_backtest and 14_portfolio_management have to run in it first, "
            "and at least one of their results has to open a position"
        )
    return tuple(
        Result.open(study, value, include_preview=True)
        for value in rows.get_column("backtest_hash").to_list()[:top_n]
    )


def run_model_plan(
    plan: ModelPlan,
    *,
    population_name: str | None = None,
    supersedes: str | None = None,
) -> ModelExecution:
    """先冻结计划中的检查点集合，再且仅执行该集合。

    ``supersedes`` 指定本次运行要替代的 ``population_name`` 代次。若某名称已存在但成员不同，必须由运行明确声明要替代该代次，否则会被拒绝；拒绝信息会打印应在此处传入的哈希。这项声明应由调用方提供，而不能自行推断：模型集合必须在工作开始前声明，因此运行必须明确表示要替代现有集合，而不能事后再发现这一点。
    """
    canonical = plan.execution_tier is ExecutionTier.CANONICAL
    population = None
    if canonical:
        if not population_name:
            raise ValueError("canonical model execution requires an official population name")
        population = plan.create_population(name=population_name, supersedes=supersedes)
    elif population_name is not None:
        raise ValueError("preview model execution cannot create an official population")
    execution = plan.run()
    if execution.catalog_rows.height != len(plan.expected_prediction_hashes):
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    if population is not None:
        population.require_complete()
    return execution


def run_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    population_name: str | None = None,
    supersedes: str | None = None,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelExecution:
    """规划完整的已声明模型集合，将其冻结，然后执行。"""
    return run_model_plan(
        plan_model_catalog(
            study,
            request_catalog,
            execution_tier=execution_tier,
            overrides=overrides,
            preview_reductions=preview_reductions,
        ),
        population_name=population_name,
        supersedes=supersedes,
    )


def target_positions(
    predictions: pl.DataFrame,
    *,
    long_count: int = 1,
    short_count: int = 1,
) -> pl.DataFrame:
    """在每个决策时点将评分确定性地映射为多空目标仓位。"""
    if long_count < 1 or short_count < 1:
        raise ValueError("long_count and short_count must be positive")
    required = {"symbol", "timestamp", "fold", "prediction"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"prediction frame is missing canonical columns: {sorted(missing)}")
    ranked = predictions.with_columns(
        pl.col("prediction").rank("ordinal").over("timestamp").alias("ascending_rank"),
        pl.col("prediction")
        .rank("ordinal", descending=True)
        .over("timestamp")
        .alias("descending_rank"),
    )
    result = (
        ranked.with_columns(
            pl.when(pl.col("descending_rank") <= long_count)
            .then(1.0)
            .when(pl.col("ascending_rank") <= short_count)
            .then(-1.0)
            .otherwise(0.0)
            .alias("position")
        )
        .select("symbol", "timestamp", "position", "fold")
        .sort("timestamp", "symbol")
    )
    return result


def publish_exploratory_positions(
    study: Study,
    prediction_hash: str,
    predictions: pl.DataFrame,
    *,
    long_count: int = 1,
    short_count: int = 1,
    cadence: str = "8h",
) -> DecisionArtifact:
    """发布可立即用于回测的非规范 Python 决策。"""
    return DecisionArtifact.publish(
        study,
        kind="target_positions",
        decisions=target_positions(
            predictions,
            long_count=long_count,
            short_count=short_count,
        ),
        prediction_hashes=[prediction_hash],
        parameters={"long_count": long_count, "short_count": short_count, "cadence": cadence},
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="liquidate",
            temporal_gap="reset",
        ),
        canonical=False,
    )


def target_positions_source_digest() -> str:
    """返回此决策生成器在重放后晋升时使用的摘要。"""
    return hashlib.sha256(inspect.getsource(target_positions).encode()).hexdigest()
