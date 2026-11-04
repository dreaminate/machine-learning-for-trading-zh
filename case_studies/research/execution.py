from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from case_studies.utils.backtest_presets import serializable_backtest_spec
from case_studies.utils.registry.specs import (
    backtest_hash_from_parts,
    canonical_json,
    compute_hash,
    prediction_hash_from_parts,
    training_hash_from_spec,
)
from case_studies.utils.registry.store import _open_registry, _utc_now

from .adapters import get_adapter
from .catalog import _resolve_authoritative_selection
from .contracts import ExecutionTier
from .model_planning import ModelPlan, plan_models
from .models import ModelRequest, ModelRun, ResolvedModelRequest
from .population import OfficialPopulation
from .results import BacktestResult, PredictionResult, Result
from .strategy import Strategy
from .workspace import Study

if TYPE_CHECKING:
    from .decisions import DecisionArtifact


@dataclass(frozen=True)
class ModelExecution:
    runs: tuple[ModelRun, ...]
    catalog_rows: pl.DataFrame
    diagnostics: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PreviewPopulation:
    """preview 运行声明并生成、已验证但未登记的内容。

    preview 会在临时工作区中对缩小后的标的池拟合；:class:`~case_studies.research.population.OfficialPopulation` 会
    拒绝将此类结果作为成员，以免下游绑定到它。声明仍有价值且需要检查——它可以发现运行生成的预测集合与预先声明的不一致。
    因此，preview 使用此对象，其中包含 Notebook 读取的相同两个字段。
    """

    name: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class BacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    diagnostics: tuple[dict[str, Any], ...]
    population: OfficialPopulation | None

    @property
    def population_hash(self) -> str | None:
        return self.population.hash if self.population is not None else None

    @property
    def n_computed(self) -> int:
        """本次调用实际运行的回测数。

        `len(results)` 统计 sweep 解析出的项目数，而不是实际执行的数量：对已有注册表重新运行时，每个成员都会从缓存读取，
        但返回的仍是完整数量。基于此数生成的摘要无法区分首次运行的 sweep 与空操作，因此会把错误数量显示得像正确结果。
        `run_backtests` 已逐个记录成员是重新计算还是复用；此处返回前者的数量，下面的 `n_reused` 则是剩余部分。
        """
        return sum(1 for entry in self.diagnostics if entry["status"] == "completed")

    @property
    def n_reused(self) -> int:
        """从注册表读取、没有重新运行的回测数。"""
        return sum(1 for entry in self.diagnostics if entry["status"] == "reused")

    def disclosure(self, n_failed: int = 0) -> str:
        """用一句话说明本次执行计算和复用了什么。"""
        return reuse_disclosure(self.n_computed, self.n_reused, n_failed)


def reuse_disclosure(n_computed: int, n_reused: int, n_failed: int = 0) -> str:
    """用一句话说明本次执行实际计算了什么，以及注册表中已有什么。

    Notebook 若使用注册表结果却不予说明，就是悄悄跳过，因此必须披露。披露不应以零开头：注册表已有结果时，
    数量配对的表述会显示为 ``0 computed, 262 served from the registry``；阅读章节而非运行记录的读者会把
    开头理解为回测部分什么都没计算。实际上，它复用了 262 项，这是预期的幂等行为，恰与什么都没做相反。

    因此，全部复用时先说明已有结果，并指出由谁生成；全部重新计算时先说明执行的工作；只有混合情况才同时显示两个数量。
    失败项另行追加，而不合并进数量，因为失败不是第三种复用方式。
    """
    total = n_computed + n_reused
    if total == 0:
        text = "nothing to compute"
    elif n_computed == 0:
        text = f"reused all {n_reused} from the registry, computed by an earlier run"
    elif n_reused == 0:
        text = f"computed all {n_computed}"
    else:
        text = f"computed {n_computed}, reused {n_reused} from the registry"
    if n_failed:
        text += f", {n_failed} failed"
    return text


@dataclass(frozen=True)
class PlannedBacktest:
    training_hash: str
    prediction_hash: str
    backtest_hash: str
    spec_json: str


@dataclass(frozen=True)
class BacktestPlan:
    members: tuple[PlannedBacktest, ...]
    execution_tier: ExecutionTier

    @property
    def expected_hashes(self) -> tuple[str, ...]:
        return tuple(member.backtest_hash for member in self.members)


@dataclass(frozen=True)
class _ResolvedBacktest:
    member: PlannedBacktest
    prediction: PredictionResult
    strategy: Strategy


def run_models(
    study: Study,
    *,
    requests: Iterable[ModelRequest | ResolvedModelRequest],
) -> ModelExecution:
    submitted = list(requests)
    if not submitted:
        raise ValueError("run_models requires at least one request")
    for request in submitted:
        if request.study != study:
            raise ValueError("model request belongs to another study")

    ordered_runs: list[ModelRun | None] = [None] * len(submitted)
    unresolved: dict[str, list[tuple[int, ModelRequest]]] = {}
    for index, request in enumerate(submitted):
        if isinstance(request, ModelRequest):
            unresolved.setdefault(request.family, []).append((index, request))
            continue
        study.activate(ExecutionTier(request.spec["execution_tier"]))
        ordered_runs[index] = request.run()

    for family, indexed_requests in unresolved.items():
        module = get_adapter("model", family)
        batch_runner = getattr(module, "run_model_requests", None)
        if callable(batch_runner):
            batch_runs = tuple(
                batch_runner(study, [request.as_dict() for _, request in indexed_requests])
            )
            if len(batch_runs) != len(indexed_requests):
                raise ValueError(
                    f"{family!r} batch runner returned {len(batch_runs)} results for "
                    f"{len(indexed_requests)} requests"
                )
            for (index, _), run in zip(indexed_requests, batch_runs, strict=True):
                ordered_runs[index] = run
            continue
        for index, request in indexed_requests:
            resolved = request.resolve()
            study.activate(ExecutionTier(resolved.spec["execution_tier"]))
            ordered_runs[index] = resolved.run()

    if any(run is None for run in ordered_runs):
        raise RuntimeError("model execution did not produce a result for every request")
    runs = tuple(run for run in ordered_runs if run is not None)
    hashes = [prediction.hash for run in runs for prediction in run.predictions]
    catalog_rows = study.predictions.table(include_preview=True).filter(
        pl.col("prediction_hash").is_in(hashes)
    )
    diagnostics = tuple(
        {"status": "completed", "training_hash": run.training.hash, **run.diagnostics}
        for run in runs
    )
    return ModelExecution(runs, catalog_rows, diagnostics)


def _copy_row(
    source: sqlite3.Connection,
    destination: sqlite3.Connection,
    table: str,
    where: str,
    params: tuple[Any, ...],
) -> None:
    def quoted(column: str) -> str:
        return '"' + column.replace('"', '""') + '"'

    source_tables = {
        row[0]
        for row in source.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    if table not in source_tables:
        return
    source_columns = [row[1] for row in source.execute(f"PRAGMA table_info({table})")]
    destination_columns = {row[1] for row in destination.execute(f"PRAGMA table_info({table})")}
    columns = [column for column in source_columns if column in destination_columns]
    rows = source.execute(
        f"SELECT {', '.join(quoted(column) for column in columns)} FROM {table} WHERE {where}",
        params,
    ).fetchall()
    if not rows:
        return
    destination.executemany(
        f"INSERT OR IGNORE INTO {table} ({', '.join(quoted(column) for column in columns)}) "
        f"VALUES ({', '.join('?' for _ in columns)})",
        rows,
    )


def _import_released_prediction(study: Study, prediction: PredictionResult) -> None:
    if prediction.origin != "released":
        return
    source_path = prediction.root / "run_log" / "registry.db"
    prediction_record = prediction.registry_record()
    training_hash = prediction_record["training_hash"]
    with closing(sqlite3.connect(f"file:{source_path}?mode=ro&immutable=1", uri=True)) as source:
        destination = _open_registry(study.root)
        try:
            destination.execute("BEGIN IMMEDIATE")
            _copy_row(source, destination, "training_runs", "training_hash = ?", (training_hash,))
            _copy_row(
                source,
                destination,
                "prediction_sets",
                "prediction_hash = ?",
                (prediction.hash,),
            )
            for table in ("prediction_coverage", "prediction_metrics", "fold_metrics"):
                _copy_row(
                    source,
                    destination,
                    table,
                    "prediction_hash = ?",
                    (prediction.hash,),
                )
            destination.executemany(
                "INSERT OR IGNORE INTO overlay_references "
                "(result_hash, result_kind, source_root, created_at) VALUES (?,?,?,?)",
                [
                    (training_hash, "training", str(prediction.root), _utc_now()),
                    (prediction.hash, "prediction", str(prediction.root), _utc_now()),
                ],
            )
            destination.commit()
        except Exception:
            destination.rollback()
            raise
        finally:
            destination.close()


def _validate_selection(study: Study, predictions: pl.DataFrame) -> list[PredictionResult]:
    resolved = _resolve_authoritative_selection(
        study,
        predictions,
        kind="prediction",
        canonical=False,
    )
    if not all(isinstance(result, PredictionResult) for result in resolved):
        raise RuntimeError("prediction selection resolved a non-prediction result")
    return list(resolved)


def _resolve_backtest_plan(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None,
    allocation: dict[str, Any] | None,
    risk: dict[str, Any] | None,
    costs: dict[str, Any] | None,
    chapter: str | None,
    execution_mode: str | None,
    decision: DecisionArtifact | None,
) -> tuple[BacktestPlan, tuple[_ResolvedBacktest, ...]]:
    resolved_predictions = _validate_selection(study, predictions)
    if decision is not None and len(resolved_predictions) != 1:
        raise ValueError("one decision artifact requires exactly one selected prediction")
    tiers = {ExecutionTier(prediction.execution_tier) for prediction in resolved_predictions}
    if len(tiers) != 1:
        raise ValueError("one backtest plan cannot mix canonical and preview predictions")
    tier = tiers.pop()
    resolved: list[_ResolvedBacktest] = []
    for prediction in resolved_predictions:
        strategy = study.strategy(
            prediction=prediction,
            signal=signal,
            decision=decision,
            allocation=allocation,
            risk=risk,
            costs=costs,
            chapter=chapter,
            execution_mode=execution_mode,
        )
        spec = strategy.resolve(prices=prices)
        serializable = serializable_backtest_spec(spec)
        backtest_hash = backtest_hash_from_parts(
            prediction.hash,
            serializable,
            identity_version=spec.get("identity_version"),
        )
        member = PlannedBacktest(
            training_hash=str(prediction.registry_record()["training_hash"]),
            prediction_hash=prediction.hash,
            backtest_hash=backtest_hash,
            spec_json=canonical_json(serializable),
        )
        resolved.append(_ResolvedBacktest(member, prediction, strategy))
    plan = BacktestPlan(tuple(item.member for item in resolved), tier)
    return plan, tuple(resolved)


def plan_backtests(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None = None,
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    decision: DecisionArtifact | None = None,
) -> BacktestPlan:
    """解析全部预期回测身份，不执行也不写入回测。"""
    plan, _ = _resolve_backtest_plan(
        study,
        predictions=predictions,
        signal=signal,
        prices=prices,
        allocation=allocation,
        risk=risk,
        costs=costs,
        chapter=chapter,
        execution_mode=execution_mode,
        decision=decision,
    )
    return plan


def run_backtests(
    study: Study,
    *,
    predictions: pl.DataFrame,
    signal: dict[str, Any],
    prices: pl.DataFrame | None = None,
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    chapter: str | None = None,
    execution_mode: str | None = None,
    decision: DecisionArtifact | None = None,
    population_name: str | None = None,
    supersedes: str | None = None,
) -> BacktestExecution:
    """``supersedes`` 指明本次运行要取代的 ``population_name`` 代次。

    若某个名称已存在但成员列表不同，除非调用方指出要取代哪个代次，否则会拒绝操作，并在拒绝信息中显示哈希。
    若成员未改变，传入该参数不会产生操作：检查前就会返回已有总体。若名称尚不存在，也会拒绝此参数，
    因为首个代次没有可取代的对象。
    """
    study.require_writable()
    if not isinstance(predictions, pl.DataFrame):
        raise TypeError("run_backtests requires a Polars prediction catalog selection")
    plan, resolved = _resolve_backtest_plan(
        study,
        predictions=predictions,
        signal=signal,
        prices=prices,
        allocation=allocation,
        risk=risk,
        costs=costs,
        chapter=chapter,
        execution_mode=execution_mode,
        decision=decision,
    )
    population = None
    canonical_decision = decision is None or decision.canonical
    if plan.execution_tier is ExecutionTier.CANONICAL and canonical_decision:
        ordered_hashes = tuple(sorted(plan.expected_hashes))
        if population_name is None:
            suffix = compute_hash(canonical_json({"members": list(ordered_hashes)}))
            population_name = f"backtests-{suffix}"
        population = OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="backtest",
            members=ordered_hashes,
            supersedes=supersedes,
        )
    elif population_name is not None:
        ancestry = "preview" if plan.execution_tier is ExecutionTier.PREVIEW else "exploratory"
        raise ValueError(f"{ancestry} backtests cannot create an official population")
    for item in resolved:
        _import_released_prediction(study, item.prediction)

    results = []
    diagnostics = []
    for item in resolved:
        try:
            existing = Result.open(
                study,
                item.member.backtest_hash,
                include_preview=plan.execution_tier is ExecutionTier.PREVIEW,
            )
        except KeyError:
            existing = None
        if isinstance(existing, BacktestResult) and existing.complete:
            result = existing
            status = "reused"
        else:
            result = item.strategy.run(prices=prices)
            status = "completed"
        if result.hash != item.member.backtest_hash:
            raise RuntimeError(
                "backtest execution returned an identity different from its plan: "
                f"{item.member.backtest_hash} -> {result.hash}"
            )
        results.append(result)
        diagnostics.append(
            {
                "status": status,
                "prediction_hash": item.prediction.hash,
                "backtest_hash": result.hash,
            }
        )
    if population is not None:
        population.require_complete()
    result_hashes = [result.hash for result in results]
    catalog_rows = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash").is_in(result_hashes)
    )
    return BacktestExecution(tuple(results), catalog_rows, tuple(diagnostics), population)


def prediction_hashes_from_specs(specs: Iterable[dict[str, Any]]) -> tuple[str, ...]:
    """仅根据规格，将已声明检查点转换为预测身份。

    此处只需要规格。若改为接收已解析的请求对象，就必须同时持有所有对象；而已解析的线性请求会保留其解析所依据的
    预处理折。在 `us_equities_panel` 中，一组折占用 90 GB，因此本程序运行的任何机器都无法同时解析已声明的 16 个配置。
    规划过程能够生成相同规格，而不保留这些数组。
    """
    hashes = []
    for spec in specs:
        computation = spec.get("computation", spec)
        identity = training_hash_from_spec(spec)
        for checkpoint in computation["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=spec["identity_version"],
                )
            )
    if len(hashes) != len(set(hashes)):
        raise ValueError("declared request population contains duplicate prediction identities")
    return tuple(hashes)


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    """将已声明检查点转换为它们将生成的验证预测身份。

    仅根据已解析规格计算，因此可以在任何模型拟合*之前*评估。这使 canonical 运行能够预先声明完整的预期总体，
    并在之后据此检查实际结果。
    """
    return prediction_hashes_from_specs(request.spec for request in resolved_requests)


def require_resolved_requests_cover_the_catalog(
    request_catalog: pl.DataFrame,
    resolved: Iterable[ResolvedModelRequest],
) -> None:
    """若已解析集合与声明目录不同，则拒绝据此生成快照。

    将 ``resolved_requests`` 与 ``request_catalog`` 一同传入，可以避免重复解析——解析依赖数据的惩罚项会预处理每一折，
    因此大型面板无法承担为规划和运行各解析一次的开销。这样做不是缩小总体内容的方式，也没有其他机制区分这两种用法：总体根据
    已解析集合声明，因此不完整集合会以目录名称生成快照，并被报告为完整。

    ``require_complete`` 无法发现这一问题。它根据刚刚声明的成员检查总体，而部分集合恰好满足这项检查。总体定义了一项
    比较——在其中根据验证集回测 Sharpe 选择最佳结果——因此已解析集合遗漏的每个配置并非只是不予报告，而是被从竞争中移除，
    最终胜者也会从剩余成员中选出。结果内部一致、完整且哈希正确，但回答的问题比它的名称所宣称的更窄。

    比较的是 ``family``/``label``/``config_name`` 三元组，而不是数量：即使目录大小相同，若来自不同标签，也属于不同的比较。
    """
    declared = set(request_catalog.select("family", "label", "config_name").unique().iter_rows())
    submitted = {
        (request.family, request.spec["label"], request.spec.get("config_name"))
        for request in resolved
    }
    if submitted != declared:
        missing = sorted(declared - submitted)
        extra = sorted(submitted - declared)
        raise ValueError(
            f"resolved requests do not match the declared catalog: missing={missing}, extra={extra}"
        )


def snapshot_official_models(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> OfficialPopulation:
    """在任何成员执行前记录所有预期的 canonical 预测身份。"""
    resolved = tuple(resolved_requests)
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    return OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected_prediction_hashes(resolved),
        supersedes=supersedes,
    )


def run_official_model_subset(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest | ModelRequest],
    *,
    population: OfficialPopulation | str,
    expected: Iterable[str] | None = None,
    require_population_complete: bool = False,
) -> tuple[ModelExecution, OfficialPopulation]:
    """执行案例级正式总体已声明的成员。

    `expected` 是已声明的预测集合。请求已解析时可由请求推导；请求尚未解析时则由调用方传入——未解析请求无法在不解析的
    情况下声明自身身份，而大型面板恰恰无法同时解析每个配置。
    """
    resolved = tuple(resolved_requests)
    tiers = {
        request.spec["execution_tier"]
        if isinstance(request, ResolvedModelRequest)
        else request.execution_tier.value
        for request in resolved
    }
    if tiers != {"canonical"}:
        raise ValueError("official model subsets require canonical requests")
    if isinstance(population, str):
        population = OfficialPopulation.one(study, name=population)
    elif population.study != study:
        raise ValueError("official model population belongs to another study")
    if expected is None:
        unresolved = [
            request for request in resolved if not isinstance(request, ResolvedModelRequest)
        ]
        if unresolved:
            # `expected_prediction_hashes` 会读取 `request.spec`，而该属性只有已解析请求才有。直接说明这一点，
            # 比让三层调用之后才抛出 AttributeError 更清楚。
            raise ValueError(
                "unresolved model requests cannot state their expected predictions; "
                "pass `expected` or resolve the requests first"
            )
        expected = expected_prediction_hashes(resolved)
    expected = tuple(expected)
    undeclared = sorted(set(expected) - set(population.members))
    if undeclared:
        raise ValueError(f"model subset contains undeclared predictions: {undeclared}")
    execution = run_models(study, requests=resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if require_population_complete:
        population.require_complete()
    return execution, population


def run_official_models(
    study: Study,
    requests: ModelPlan | Iterable[ModelRequest | ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    """为一个完整的 canonical 模型总体生成快照、执行并验证。

    在首次拟合之前写入总体，因此若运行生成的预测集合与声明不符，就会失败，而不是悄悄发布实际碰巧生成的集合。
    这是模型执行 Notebook 使用的 canonical 入口。

    未解析的请求会先经过规划而不是解析，然后仍以未解析状态交给批量运行器。在大型面板上的收益比之前描述的更有限。
    **只要折集合大小仍在缓存预算内**，预先解析所有请求既不会重复公共工作，也不会为每个配置各保留一份：
    `_load_inputs` 会保留正在解析标签所用的面板（`case_studies/utils/linear.py`），`prepare_standardized_folds` 会保留
    预处理后的折集合（`case_studies/utils/folds.py`）。因此，同一标签的一组配置只读取一次面板、每折只构建一次；
    所有已解析请求都引用相同数组。在冷缓存下对 `fx_pairs/fwd_ret_5d` 的测量结果为：读取一次数据集并构建八折，
    配置数量为 1、2 或 6 时都相同，且它们都引用同一组折对象。

    生产规模下需要考虑的限定条件是预算。`holds_in_memory` 只允许折集合占用不超过 `memo_budget_bytes`（默认 8 GB）；
    因此，预处理折超出预算的面板会针对每个配置重新构建，而且每份副本都会随持有它的已解析请求一直保留。对这类面板，
    逐请求处理会产生额外开销；批量运行器正是为了避免它，规划路径不是一种可选偏好。

    剩余差别在于何时构建折、以及折在内存中保留多久：规划过程根据占位折计算身份，把预处理留给运行器；运行器以折为外层、
    配置为内层循环，因此每组折只在一轮中存活，而不是随着已解析请求一直保留。无论采用哪条路径，声明都不变：
    同一批身份会在相同拟合之前写入，`pre_run_gate.py` 会检查两种路径生成的身份是否一致。

    若 Notebook 已构建 :class:`ModelPlan` 来展示即将拟合的内容，就应直接传入该计划。若改为传入其中的请求，就会再次规划；
    大型面板的规划并非没有成本，因为解析依赖数据的惩罚项需要预处理每一折。

    两条路径都只根据 ``requests`` 声明总体，除此之外没有其他依据，因此无法区分完整提交与部分提交——这里没有另一份声明指出
    该名称应包含什么。如果调用方掌握这份目录（例如，它读取了已声明目录，并同时传入单独解析的请求集合），就在写入快照前
    使用 :func:`require_resolved_requests_cover_the_catalog` 检查二者是否一致。
    """
    if isinstance(requests, ModelPlan):
        if requests.study != study:
            raise ValueError("model plan belongs to another study")
        submitted = requests.requests
        plan: ModelPlan | None = requests
    else:
        submitted = tuple(requests)
        plan = None
    unresolved = tuple(request for request in submitted if isinstance(request, ModelRequest))
    if len(unresolved) == len(submitted):
        if plan is None:
            plan = plan_models(study, requests=list(unresolved))
        if plan.execution_tier is not ExecutionTier.CANONICAL:
            raise ValueError("official model populations require canonical requests")
        population = plan.create_population(name=population_name, supersedes=supersedes)
        return run_official_model_subset(
            study,
            submitted,
            population=population,
            expected=plan.expected_prediction_hashes,
            require_population_complete=True,
        )

    resolved = tuple(
        request.resolve() if isinstance(request, ModelRequest) else request for request in submitted
    )
    population = snapshot_official_models(
        study, resolved, population_name=population_name, supersedes=supersedes
    )
    return run_official_model_subset(
        study,
        resolved,
        population=population,
        require_population_complete=True,
    )


def run_model_population(
    study: Study,
    requests: ModelPlan | Iterable[ModelRequest | ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation | PreviewPopulation]:
    """按请求声明的层级执行一个模型总体。

    两种层级都会在首次拟合之前声明完整的预期预测集合；若运行生成的集合不同，就会失败。这项检查最可能在漫长的 canonical
    运行结束时发现错误，因此 preview 也必须演练这项检查。

    两者的差别在于声明之后结果的用途。canonical 运行会登记不可变总体，供下游工作绑定。preview 的总体是临时工作区中
    计算出的缩减结果，而 :class:`OfficialPopulation` 按设计会拒绝此类成员，因此 preview 使用一份先验证再随工作区丢弃的声明。

    每个模型执行 Notebook 都调用此函数，而不是自行按层级分支。它接收请求或由这些请求构建的 :class:`ModelPlan`；
    若 Notebook 在运行前展示计划，就应传入计划，从而只规划一次面板。

    ``supersedes`` 指明本次运行要取代的总体哈希。总体是预测身份的集合，因此任何会改变训练身份的因素——无论是估计器参数
    改变还是配置菜单改变——都会使相同名称对应不同总体；若不说明要取代哪个快照，:class:`OfficialPopulation` 就会拒绝写入。
    用修正后的 ``max_bin`` 重新拟合九个 GBM sweep 正是这种情况：成员仍是相同配置，预测却不同，只有谱系记录能区分二者。
    仅适用于 canonical 层级。
    """
    if isinstance(requests, ModelPlan):
        if requests.study != study:
            raise ValueError("model plan belongs to another study")
        plan = requests
        submitted = requests.requests
    else:
        plan = None
        submitted = tuple(requests)
    if not submitted:
        raise ValueError("run_model_population requires at least one request")
    tiers = {
        ExecutionTier(
            request.spec["execution_tier"]
            if isinstance(request, ResolvedModelRequest)
            else request.execution_tier
        )
        for request in submitted
    }
    if len(tiers) != 1:
        raise ValueError(
            f"one population cannot mix execution tiers: {sorted(t.value for t in tiers)}"
        )
    tier = tiers.pop()

    if tier is ExecutionTier.CANONICAL:
        return run_official_models(
            study,
            requests if isinstance(requests, ModelPlan) else submitted,
            population_name=population_name,
            supersedes=supersedes,
        )

    if supersedes is not None:
    # preview 总体会随工作区一起丢弃，因此没有可延续的沿袭。若在此接受该参数，会让调用方误以为某个快照已被取代，
    # 实际上却没有任何记录写入。
        raise ValueError("preview populations cannot supersede a snapshot")
    if study.output_root is None:
        raise ValueError("preview execution requires an isolated workspace")
    for request in submitted:
        if isinstance(request, ResolvedModelRequest):
    # 已解析规格将缩减设置放在 ``computation`` 中，使其成为身份的一部分：preview 和 canonical 结果绝不能得到相同哈希。
            reductions = request.spec.get("computation", {}).get("preview_reductions")
        else:
            reductions = request.preview_reductions
        if not reductions:
            raise ValueError("preview execution requires every request to declare its reductions")

    if plan is not None:
        # 执行计划本身，而不是计划背后的请求。在此处解析每个请求会丢弃计划载荷，并针对每个配置重新加载建模数据集——
        # 在 nasdaq100_microstructure 分钟面板上的测量结果约为每次 12.5 秒；在生长任何一棵树之前，这就耗尽了全部 preview
        # 预算，而且每个配置还会各自保留一组预处理折。`run_official_models` 说明了 canonical 分支将未解析请求交给批量运行器的
        # 两个原因；同一函数中的这个分支之前偏离了该策略。
        declared = plan.expected_prediction_hashes
        execution = plan.run()
    else:
        resolved = tuple(
            request.resolve() if isinstance(request, ModelRequest) else request
            for request in submitted
        )
        declared = expected_prediction_hashes(resolved)
        execution = run_models(study, requests=resolved)
    produced = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(produced) != set(declared) or len(produced) != len(declared):
        missing = sorted(set(declared) - set(produced))
        extra = sorted(set(produced) - set(declared))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    return execution, PreviewPopulation(name=population_name, members=declared)
