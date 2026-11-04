"""面向读者的标普 500 期权决策与回测流程。"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    DecisionArtifact,
    OfficialPopulation,
    PredictionResult,
    ResolvedModelRequest,
    Result,
    Study,
    plan_backtests,
    require_resolved_requests_cover_the_catalog,
    run_models,
)
from case_studies.research.execution import ModelExecution
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.sp500_options._htm_backtest import (
    _apply_cohort_allocator,
    _select_cohorts,
    option_contract_source_identity,
    option_data_paths,
    option_source_identity,
    prime_option_lifecycle,
)
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import load_backtest_prices_for
from case_studies.utils.backtest_runner import (
    apply_universe_filter,
    normalize_prediction_columns,
)
from case_studies.utils.registry import prediction_hash_from_parts
from case_studies.utils.runtime import source_commit
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "sp500_options"
PRIMARY_LABEL = "ret_to_expiry"
ALL_LABELS = (PRIMARY_LABEL,)


@dataclass(frozen=True)
class OptionBacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    population: OfficialPopulation | None


def _dl_config() -> dict[str, Any]:
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    return (setup.get("modeling") or {}).get("dl") or {}


def published_dl_device() -> str:
    """已发布的深度学习总体拟合时所使用的设备。

    从 `modeling.dl.device` 读取，不检查当前是否具备该设备，因为这里回答的是总体使用了什么设备，而非本机能运行什么设备。
    二者恰好会在读者使用 CPU 重新拟合时不同；08、09、09a 和 09b 中的总体名称保护逻辑就是为发现这种情况而设。
    """
    declared = _dl_config().get("device")
    if not declared:
        raise ValueError(
            f"case_studies/{CASE_STUDY}/config/setup.yaml declares no modeling.dl.device, "
            "so there is no published device for the fitted populations to be checked against"
        )
    device = str(declared).lower()
    return "cuda" if device == "gpu" else device


def declared_dl_device(requested: str | None = None) -> str:
    """通过共享序列模型约定解析本次运行所使用的设备。

    读取 `modeling.dl.device`，而不是让每个 notebook 各自维护常量：这样 08、09、09a 和 09b 共用一个身份空间；
    若分别录入同一个设备设置，就有四次机会产生不一致。`requested` 是 notebook 的 DEVICE 参数；留空表示“使用案例研究声明的设备”。

    `resolve_dl_device` 会拒绝未声明的设备，也会拒绝当前不可用的 GPU，而不会退回 CPU：设备属于训练身份的一部分，
    悄悄回退会让拟合结果登记在一个与其实际设备不符的身份下。
    """
    # 在函数内导入，而非模块顶层：`case_studies.utils.deep_learning` 会导入 torch；本模块也会由不含 torch 的 `test-unit` 作业导入，
    # 该作业有意排除 torch，避免必需的每次提交检查耗费数 GB。只有深度学习 notebook 会调用此函数，而且它们都有 torch。
    from case_studies.utils.deep_learning import resolve_dl_device

    return resolve_dl_device(_dl_config(), requested)


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    """打开规范重建、在工作区执行规范运行，或供读者预览。

    过去只有预览分支会读取 ``workspace``，因此规范运行即使传入工作区，也会调用 ``Study.regenerate``，并写入已发布的案例目录。
    该操作既不报错也不警告：调用方从其指定的工作区读取数据，回测却登记在别处。2026-09-15，一次使用私有注册表的演练运行
    就以这种方式在已发布的 ``sp500_options`` 存储中留下了 60 行配置结果和 60 个制品目录。

    规范运行若带工作区，执行的仍是相同的完整计算，只是改为写入该根目录；对于没有生成制品符号链接的工作树，这也是唯一可用的运行形式——
    CI 会将夹具写入工作区，没有可供覆盖重建的既有制品。
    """
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
        return Study.open(CASE_STUDY, workspace=Path(workspace).expanduser().resolve())
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = Path(workspace).expanduser().resolve()
    generated = tuple(
        REPO_ROOT / "case_studies" / CASE_STUDY / name for name in ("features", "labels", "run_log")
    )
    if all(path.is_symlink() for path in generated):
        workspace.mkdir(parents=True, exist_ok=True)
        shared_config = workspace / "config"
        if not shared_config.exists():
            shared_config.symlink_to(
                REPO_ROOT / "case_studies" / "config", target_is_directory=True
            )
        study = Study(
            case_study=CASE_STUDY,
            root=REPO_ROOT / "case_studies" / CASE_STUDY,
            release_root=REPO_ROOT,
            output_root=workspace,
            read_only=False,
            manifest={
                "schema_version": 1,
                "case_study": CASE_STUDY,
                "baseline_source_commit": source_commit(REPO_ROOT),
                "preview_only": True,
            },
        )
        study.activate(execution_tier)
        return study
    return Study.open(CASE_STUDY, workspace=workspace)


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """以可见的 Polars 行返回已声明的模型总体。"""
    selected = set(config_names) if config_names is not None else None
    if selected is not None and not selected:
        # 空选择由调用方传入，应明确说明。若继续执行，所有行都会被筛掉，函数会报告 "no declared requests for <family>"，
        # 并把调用方传入空列表的问题错误归咎于模型家族菜单。
        raise ValueError("config_names is empty; omit it to request every declared configuration")
    rows = []
    for label in labels:
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            if selected is None or name in selected:
                rows.append({"family": family, "label": label, "config_name": name})
    if not rows:
        raise ValueError(f"no declared requests for {family!r}")
    return pl.DataFrame(rows).unique(maintain_order=True)


def resolve_model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ResolvedModelRequest, ...]:
    """通过共享的模型家族边界解析可见目录行。

    该函数的三个调用方——`09_deep_learning`、`09a_lstm`、`09b_patchtst`——都属于 `deep_learning` 家族，
    而 `case_studies/utils/deep_learning.py` 并未定义 `run_model_requests` 或 `plan_model_requests`。因此，
    `run_models` 和 `plan_models` 都会落到此处相同的逐请求 `resolve()`，这里没有可供调用或遗漏的批量运行器。
    将结果交给 `run_resolved_model_requests`，从调用形状看似绕过批处理，实际并非如此。

    真正调用批量运行器的三个 notebook——`06_linear`、`07_gbm`、`08_tabular_dl`——会在各自代码中解析请求，
    并调用共享的 `run_model_population`，而不经过此函数。
    """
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
        ).resolve()
        for row in request_catalog.select(*sorted(required)).iter_rows(named=True)
    )


def run_resolved_model_requests(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
) -> ModelExecution:
    """执行已解析的请求，不再重新解析其输入。"""
    resolved = tuple(resolved_requests)
    if not resolved:
        raise ValueError("resolved model requests cannot be empty")
    execution = run_models(study, requests=resolved)
    expected_rows = sum(len(run.predictions) for run in execution.runs)
    if execution.catalog_rows.height != expected_rows:
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    return execution


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    """将已声明检查点映射到不可变的验证期预测身份。"""
    hashes = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        for checkpoint in computation["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    request.identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=request.spec["identity_version"],
                )
            )
    if len(hashes) != len(set(hashes)):
        raise ValueError("declared request population contains duplicate prediction identities")
    return tuple(hashes)


def run_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    """快照并执行一个完整的规范模型总体。

    ``supersedes`` 指定本次运行要替换的总体哈希；这是用户查看注册表后手动设置的值，notebook 无法自行推导。它属于快照内容，
    因此传入该值会改变总体身份：提供它重跑时，会登记一个记录被替代对象的新总体，而不是再次登记原总体。若该名称下已有总体，
    但成员发生变化，``OfficialPopulation.create`` 会在未提供该值时拒绝创建，并指出所需哈希。
    """
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    population = snapshot_official_model_catalog(
        study,
        request_catalog,
        population_name=population_name,
        resolved_requests=resolved,
        supersedes=supersedes,
    )
    execution, population = run_official_model_subset(
        study,
        resolved,
        population=population,
        require_population_complete=True,
    )
    return execution, population


def snapshot_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> OfficialPopulation:
    """在任何成员开始执行前，先为所有预期的规范预测创建快照。"""
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    require_resolved_requests_cover_the_catalog(request_catalog, resolved)
    expected = expected_prediction_hashes(resolved)
    return OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected,
        supersedes=supersedes,
    )


def run_official_model_subset(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
    *,
    population: OfficialPopulation | str,
    require_population_complete: bool = False,
) -> tuple[ModelExecution, OfficialPopulation]:
    """执行已由案例级正式总体声明的成员。"""
    resolved = tuple(resolved_requests)
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model subsets require canonical requests")
    if isinstance(population, str):
        population = OfficialPopulation.one(study, name=population)
    elif population.study != study:
        raise ValueError("official model population belongs to another study")
    expected = expected_prediction_hashes(resolved)
    undeclared = sorted(set(expected) - set(population.members))
    if undeclared:
        raise ValueError(f"model subset contains undeclared predictions: {undeclared}")
    execution = run_resolved_model_requests(study, resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if require_population_complete:
        population.require_complete()
    return execution, population


def resolved_model_plan(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> pl.DataFrame:
    """展示每个请求所用的数据、数据折、检查点和资格状态。"""
    rows = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        entity = next(
            (column for column in ("symbol", "product") if column in expected.columns), None
        )
        fold = next((column for column in ("fold", "fold_id") if column in expected.columns), None)
        if entity is None or fold is None:
            raise ValueError("resolved model eligibility has no entity or fold key")
        timestamps = expected.get_column("timestamp")
        rows.append(
            {
                "family": request.family,
                "label": request.spec["label"],
                "config_name": request.spec.get("config_name"),
                "task": (computation.get("task") or {}).get("type", "regression"),
                "feature_count": len(computation.get("feature_names") or []),
                "eligible_entities": expected.get_column(entity).n_unique(),
                "eligible_rows": expected.height,
                "folds": expected.get_column(fold).n_unique(),
                "validation_start": timestamps.min(),
                "validation_end": timestamps.max(),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": request.spec["execution_tier"],
                "training_hash": request.identity,
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")


def official_prediction_catalog(
    study: Study,
    population_names: Iterable[str],
) -> pl.DataFrame:
    """将命名的完整预测总体解析为准确的 Polars 目录行。"""
    members = []
    for name in population_names:
        population = OfficialPopulation.one(study, name=name)
        if population.member_kind != "prediction":
            raise ValueError(f"official population {name!r} does not contain predictions")
        members.extend(population.require_complete())
    if len(members) != len(set(members)):
        raise ValueError("official prediction populations overlap")
    catalog = study.predictions.table().filter(pl.col("prediction_hash").is_in(members))
    if catalog.height != len(members) or catalog.filter(~pl.col("complete")).height:
        raise ValueError("official prediction catalog is incomplete")
    return catalog.sort(
        "label",
        "family",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
    )


def preview_prediction_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    """返回供预览回测的验证期预测，并按标签设定上限。

    规范运行会解析命名总体，预览则无法如此，因为预览结果不会进入这类总体。以前预览只能将预测集写成哈希常量，
    因此 `12_backtest` 只能在刚生成这些哈希的工作站上运行——哈希是运行产生的结果，无法预先声明，所以该 notebook
    在 CI 中被跳过而没有执行。

    现在改为声明式选择：指定标签，以及要交易该标签多少个配置。上限逐标签应用，而非针对整个数据帧，
    因此排在前面的标签不会挤占后续标签的名额；sp500_options 目前只声明一个标签，按标签分组可确保将来
    声明更多标签时仍维持此规则。

    此逻辑放在这里而非直接写在 notebook 中，使 notebook 与其测试调用相同的代码。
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
            f"preview execution found no complete validation predictions for {starved}"
        )
    return candidates


def preview_baseline_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    """返回下游阶段在预览模式中建立其上的基线回测，并按标签设定上限。

    这是 :func:`preview_prediction_candidates` 的下游一阶段对应实现。规范运行会读取已命名的基线总体；预览则读取
    同一工作区内刚由预览基线阶段登记的结果。出于相同原因，此处按标签而非哈希选择。

    上限按模型配置计数，而非按回测行计数：基线阶段会为每个集中度和每个已保存检查点各登记一行，因此若按行限额，
    第一个配置的网格就会耗尽全部名额，交给下一阶段的候选清单中只剩一个模型。每个入选配置的所有行都会返回，
    因为下游阶段先在配置内排序，再跨配置排序。
    """
    labels = list(labels)
    if not labels:
        raise ValueError("preview baseline selection requires at least one label")
    if limit < 1:
        raise ValueError("preview baseline selection requires a positive limit")
    baselines = (
        study.backtests.table(include_preview=True)
        .filter(
            (pl.col("execution_tier") == "preview")
            & (pl.col("stage") == "signal")
            & pl.col("complete")
            & pl.col("label").is_in(labels)
        )
        .sort("label", "family", "config_name", "backtest_hash")
    )
    selected = []
    for label in labels:
        rows = baselines.filter(pl.col("label") == label)
        if rows.is_empty():
            raise RuntimeError(
                f"preview execution found no complete baseline backtests for {label!r}"
            )
        keep = rows.select("family", "config_name").unique(maintain_order=True).head(limit)
        selected.append(rows.join(keep, on=["family", "config_name"], how="semi"))
    return pl.concat(selected)


def option_decision_dates(
    study: Study,
    prediction_hashes: Iterable[str],
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
) -> pl.Series:
    """返回引擎将根据这些预测执行入场的每周决策日期。

    引擎根据传入的预测数据帧而非合约制品解析日程：``weekly_friday`` 表示在这些时间戳所属的每个 ISO 周内，
    选择实际出现的最后一个交易时段。因此，若预测集缺少周五数据，就会在该周周四再平衡；若按完整合约制品生成日程，
    就会指定引擎无法交易的时段。

    此处使用请求携带的 ``prices`` 和 ``signal``，因为引擎实际排序的是筛选后的数据帧：
    ``resolve_short_straddle_decisions`` 会在排序前应用已声明的股票池筛选，而该筛选通过价格行进行半连接，
    因此可能清空某个决策日期，并让该周的最后一个时段提前。

    不同预测集不会共用同一日程。序列模型必须先积累回溯窗口才能产生分数，因此初期几周没有预测，其日程也开始得较晚。
    此处返回这些日期的并集：请求中至少一个预测集会入场的每个日期。
    """
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    schedules: list[pl.Series] = []
    for prediction_hash in prediction_hashes:
        result = Result.open(study, str(prediction_hash), include_preview=True)
        if not isinstance(result, PredictionResult):
            raise TypeError(f"{prediction_hash} is not a prediction result")
        predictions = apply_universe_filter(
            normalize_prediction_columns(result.load()),
            prices,
            CASE_STUDY,
            signal,
            prediction_hash=result.hash,
        )
        timestamps = predictions.get_column("timestamp").cast(pl.Date).unique().sort()
        schedules.append(resolve_rebalance_timestamps(timestamps, "weekly_friday"))
    if not schedules:
        raise ValueError("no prediction set was given to resolve a decision schedule from")
    return pl.concat(schedules).unique().sort()


def option_trade_calendar(decision_dates: pl.Series) -> pl.DataFrame:
    """返回每个候选跨式组合的决策日、入场日和到期日。

    对策略所选用的期权制品，在排序前按 ``(decision date, symbol)`` 每项一行。这三个日期可用于检查实际交易区间是否与
    标签衡量区间一致：决策使用截至该交易时段收盘的信息，头寸在下一交易时段收盘时开仓，并持有至合约到期。

    ``decision_dates`` 是引擎根据其交易的预测解析出的日程，来自 :func:`option_decision_dates`。制品中每个交易时段都有一个
    候选项；引擎从未入场的时段对应的区间，不是任何头寸能够持有的区间。
    """
    labels_dir, _raw_options_dir = option_data_paths()
    calendar = pl.read_parquet(labels_dir / "contract_returns.parquet").select(
        pl.col("feature_date").alias("decision_date"),
        "symbol",
        "entry_date",
        "expiration",
    )
    calendar = calendar.filter(
        pl.col("decision_date").is_in(decision_dates.cast(pl.Date).implode())
    )
    if calendar.is_empty():
        raise ValueError("no option candidate falls on a decision date the engine enters on")
    if calendar.n_unique(["decision_date", "symbol"]) != calendar.height:
        raise ValueError("option candidates are not unique by decision date and symbol")
    if calendar.filter(pl.col("entry_date") <= pl.col("decision_date")).height:
        raise ValueError("an option entry does not follow its own decision session")
    if calendar.filter(pl.col("expiration") < pl.col("entry_date")).height:
        raise ValueError("an option expires before it is entered")
    return calendar.sort("decision_date", "symbol")


def paired_sharpe_on_common_support(
    study: Study,
    pairs: pl.DataFrame,
    *,
    include_preview: bool = False,
) -> pl.DataFrame:
    """在两项回测实际交易日期的交集上，重新计算每一对结果各自的 Sharpe 比率。

    ``pairs`` 包含 ``baseline_hash`` 和 ``backtest_hash``。需要仅使用过去数据的校准窗口的配置器，在首个可校准入场日之前
    没有权重，因此其收益序列会比基线开始得晚。两者登记的 Sharpe 分别基于各自的序列计算，直接比较会把配置器差异和
    时段差异混在一起。此处会在双方日期交集上重新计算，并由 ``n_periods`` 表示比较中保留了基线的多少期。

    ``include_preview`` 会将查询路由至预览命名空间，预览运行的回测结果保存在该处。
    """
    from case_studies.utils.backtest_runner import compute_portfolio_metrics

    def _returns(backtest_hash: str) -> pl.DataFrame:
        result = Result.open(study, backtest_hash, include_preview=include_preview)
        if not isinstance(result, BacktestResult):
            raise TypeError(f"{backtest_hash} is not a backtest result")
        frame = pl.read_parquet(
            result.root / "run_log" / "backtest" / backtest_hash / "daily_returns.parquet"
        )
        value = next(
            column for column in ("daily_return", "ret", "return") if column in frame.columns
        )
        return frame.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col(value).cast(pl.Float64).alias("ret"),
        ).unique(subset="timestamp", keep="first")

    cache: dict[str, pl.DataFrame] = {}
    rows = []
    for pair in pairs.iter_rows(named=True):
        baseline_hash, variant_hash = str(pair["baseline_hash"]), str(pair["backtest_hash"])
        for candidate in (baseline_hash, variant_hash):
            if candidate not in cache:
                cache[candidate] = _returns(candidate)
        common = cache[baseline_hash].join(
            cache[variant_hash], on="timestamp", how="inner", suffix="_variant"
        )
        if common.height < 2:
            raise ValueError(
                f"backtests {baseline_hash} and {variant_hash} share fewer than two dates"
            )
        rows.append(
            {
                "backtest_hash": variant_hash,
                "baseline_hash": baseline_hash,
                "baseline_sharpe": compute_portfolio_metrics(
                    common.get_column("ret").to_numpy(),
                    periods_per_year=252,
                    uncertainty=False,
                )["sharpe"],
                "allocation_sharpe": compute_portfolio_metrics(
                    common.get_column("ret_variant").to_numpy(),
                    periods_per_year=252,
                    uncertainty=False,
                )["sharpe"],
                "n_periods": common.height,
                "baseline_periods": cache[baseline_hash].height,
            }
        )
    return pl.DataFrame(rows)


def selected_prediction(study: Study, catalog_row: dict[str, Any]) -> PredictionResult:
    """解析一行完整的已选预测记录。"""
    result = Result.open(
        study,
        str(catalog_row["prediction_hash"]),
        include_preview=catalog_row.get("execution_tier") == "preview",
    )
    if not isinstance(result, PredictionResult) or not result.complete:
        raise ValueError("selected catalog row does not identify a complete prediction")
    return result


def resolve_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    label: str | None = None,
    data_paths: tuple[Path, Path] | None = None,
    option_contract_returns: dict[str, Any] | None = None,
    option_sources: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """将排序后的预测解析为确切的期权合约和批次权重。

    ``data_paths`` 会显式绑定已解析的 ``(labels_dir, raw_options_dir)``，使独立重放使用父进程的输入复现其决策，
    而非使用子进程自行解析出的路径。

    ``option_contract_returns`` 和 ``option_sources`` 是记录在决策制品 ``declared_inputs`` 中的期权制品身份。
    ``research.holdout`` 在留出期预测上重放已锁定决策时，会将所有已声明输入重新传回此函数，因此这里必须接受这些参数。
    这些参数用于核对，而非用于消费：期权制品不可变，因此留出期重放若解析出的摘要与锁定记录不同，就说明读取了不同数据，
    必须报错，而不是悄悄生成第二个总体。
    """
    if prediction.lineage()["training_spec"]["label"] != PRIMARY_LABEL:
        raise ValueError("short-straddle decisions require ret_to_expiry predictions")
    predictions = normalize_prediction_columns(prediction.load())
    predictions = apply_universe_filter(
        predictions,
        prices,
        CASE_STUDY,
        signal,
        prediction_hash=prediction.hash,
    )
    labels_dir, raw_options_dir = option_data_paths() if data_paths is None else data_paths
    if (
        option_contract_returns is not None
        and option_contract_source_identity(labels_dir) != option_contract_returns
    ):
        raise ValueError(
            "locked option contract-return identity does not match the resolved artifact"
        )
    if (
        option_sources is not None
        and option_source_identity(labels_dir, raw_options_dir) != option_sources
    ):
        raise ValueError("locked option source identity does not match the resolved artifacts")
    contract_returns = pl.read_parquet(labels_dir / "contract_returns.parquet")
    decisions = _select_cohorts(
        predictions,
        contract_returns,
        method=str(signal.get("method", "equal_weight_top_k")),
        top_k=int(signal.get("top_k", 20)),
        percentile=float(signal.get("percentile", 90.0)),
        raw_options_dir=raw_options_dir,
    )
    if allocation:
        # 标签与配置器同时传入。Conformal 配置器需要区间宽度；若尚无宽度，生成时需要由标签提供 embargo。
        # 若缺少标签，预测集上的首次 conformal 请求就会拒绝执行，而不是进行校准。
        decisions = _apply_cohort_allocator(
            decisions,
            raw_options_dir,
            allocation,
            prediction_hash=prediction.hash,
            label=label,
        )
    fold_columns = [column for column in ("fold", "fold_id") if column in predictions.columns]
    if len(fold_columns) != 1:
        raise ValueError("option predictions require exactly one fold column")
    fold = fold_columns[0]
    fold_by_time = (
        predictions.select("timestamp", fold)
        .unique()
        .group_by("timestamp")
        .agg(pl.col(fold).n_unique().alias("n_folds"), pl.col(fold).first().alias("fold"))
    )
    if fold_by_time.filter(pl.col("n_folds") != 1).height:
        raise ValueError("each option decision timestamp must belong to exactly one fold")
    decisions = decisions.with_columns(
        pl.col("timestamp").cast(fold_by_time.schema["timestamp"])
    ).join(fold_by_time.select("timestamp", "fold"), on="timestamp", how="left")
    if decisions.get_column("fold").null_count():
        raise ValueError("option decisions contain timestamps outside prediction eligibility")
    return decisions.drop("y_score").sort("timestamp", "symbol")


def publish_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    label: str | None = None,
    canonical: bool = False,
    clean_replay_digest: str | None = None,
) -> DecisionArtifact:
    """发布确切的卖出跨式组合合约及其结算和对冲策略。"""
    if signal.get("exit_at_max_days") is not None:
        raise ValueError("short-straddle decisions are hold-to-expiry and cannot declare an exit")
    decisions = resolve_short_straddle_decisions(
        prediction,
        prices=prices,
        signal=signal,
        allocation=allocation,
        label=label,
    )
    return _publish_resolved_short_straddle_decisions(
        prediction,
        decisions=decisions,
        prices=prices,
        signal=signal,
        allocation=allocation,
        canonical=canonical,
        clean_replay_digest=clean_replay_digest,
    )


def _publish_resolved_short_straddle_decisions(
    prediction: PredictionResult,
    *,
    decisions: pl.DataFrame,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None,
    canonical: bool,
    clean_replay_digest: str | None,
) -> DecisionArtifact:
    if canonical and clean_replay_digest is None:
        raise ValueError("canonical option decisions require a clean-process replay digest")
    labels_dir, raw_options_dir = option_data_paths()
    contract_identity = option_contract_source_identity(labels_dir)
    source_identity: dict[str, Any] | None = None
    if canonical:
        source_identity = {
            "module": "case_studies.sp500_options.research_workflow",
            "source_digest": hashlib.sha256(
                inspect.getsource(resolve_short_straddle_decisions).encode()
            ).hexdigest(),
            "holdout_replay": {
                "version": 1,
                "function": "resolve_short_straddle_decisions",
            },
            "declared_inputs": {
                "prediction_hashes": [prediction.hash],
                "prices": value_digest(prices),
                "option_contract_returns": contract_identity,
                "option_sources": option_source_identity(labels_dir, raw_options_dir),
                "signal": signal,
                "allocation": allocation,
            },
            "determinism": {"deterministic": True},
            "clean_replay_digest": clean_replay_digest,
        }
    return DecisionArtifact.publish(
        prediction.study,
        kind="short_straddles",
        decisions=decisions,
        prediction_hashes=[prediction.hash],
        parameters={
            "decision_cadence": "weekly_friday",
            "entry_policy": "next_session_close",
            "exit_policy": "hold_to_expiry",
            "settlement_policy": "cash_intrinsic_at_expiration",
            "hedge_policy": "retained_underlying_delta_with_threshold",
            "signal": signal,
            "allocation": allocation,
        },
        source_identity=source_identity,
        canonical=canonical,
    )


def _clean_replay_digests(
    study: Study,
    requests: list[dict[str, Any]],
    *,
    split: str,
) -> dict[str, str]:
    """在全新解释器中重放完整的决策请求集。

    ``split`` 指定解析决策所用的价格窗口，必须传入重放流程，因为重放返回的摘要要与本进程计算的摘要比较。
    若重放总是加载验证期窗口，就会与所有留出期运行不一致，并将其报告为重放不一致。
    """
    tiers = {str(request["execution_tier"]) for request in requests}
    if len(tiers) != 1:
        raise ValueError("clean option decision replay cannot mix execution tiers")
    labels_dir, raw_options_dir = option_data_paths()
    payload = {
        "data_paths": {"labels": str(labels_dir), "raw_options": str(raw_options_dir)},
        "study": {
            "case_study": study.case_study,
            "root": str(study.root),
            "release_root": str(study.release_root),
            "output_root": str(study.output_root) if study.output_root is not None else None,
            "manifest": study.manifest,
        },
        "execution_tier": tiers.pop(),
        "split": split,
        "requests": requests,
    }
    completed = subprocess.run(
        [sys.executable, "-m", "case_studies.sp500_options.research_workflow", "--replay"],
        cwd=REPO_ROOT,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            "clean option decision replay failed: "
            + (completed.stderr.strip() or completed.stdout.strip())
        )
    marker = "OPTION_DECISION_REPLAY="
    lines = [line for line in completed.stdout.splitlines() if line.startswith(marker)]
    if len(lines) != 1:
        raise RuntimeError("clean option decision replay did not return one digest set")
    replayed = json.loads(lines[0].removeprefix(marker))
    return {str(row["request_name"]): str(row["decision_digest"]) for row in replayed}


def strategy_request_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """构建可见的期权策略行，同时保留嵌套的请求字段。"""
    if not rows:
        raise ValueError("strategy request rows cannot be empty")
    nested = ("signal", "allocation", "risk", "costs")
    scalar_rows = [{key: value for key, value in row.items() if key not in nested} for row in rows]
    frame = pl.DataFrame(scalar_rows)
    return frame.with_columns(
        *(pl.Series(name, [row.get(name) for row in rows], dtype=pl.Object) for name in nested)
    )


def run_official_backtest_requests(
    study: Study,
    requests: pl.DataFrame,
    *,
    population_name: str | None,
    supersedes: str | None = None,
    split: str = "validation",
) -> OptionBacktestExecution:
    """解析并执行类型化期权请求，同时为规范总体创建快照。

    ``split`` 是决策解析和回测使用的价格窗口。本案例研究所有扫描都使用验证期窗口，因此将其设为默认值；留出期 notebook
    会传入 ``"holdout"``，也是唯一这样做的调用方。窗口作为参数传入，而不另建代码路径，因为两个窗口的入场日程、对冲规则和
    结算方式都相同，只有价格不同；若为留出期复制此函数，副本可能逐渐偏离所有验证数值所用的函数。

    ``supersedes`` 指定本次运行要替换的 ``population_name`` 代际；此处传递它的原因与 ``run_backtests`` 相同：
    若某名称已存在但成员列表不同，除非调用方指定要替换的代际，否则会拒绝运行。此路径原先未接收该参数，因此任何会改变回测身份的
    情况——例如修正标签或更改核算字段——都会触发拒绝，而 notebook 无法处理，导致基线扫描无法重跑。若成员列表未变，传入该值
    不会产生作用；若该名称尚不存在，则会拒绝传入。
    """
    required = {"request_name", "prediction_hash", "label", "signal"}
    missing = required - set(requests.columns)
    if missing:
        raise ValueError(f"strategy requests are missing columns: {sorted(missing)}")
    if (
        requests.is_empty()
        or requests.get_column("request_name").null_count()
        or requests.get_column("request_name").n_unique() != requests.height
        or any(not str(value).strip() for value in requests.get_column("request_name"))
    ):
        raise ValueError("strategy request names must be non-empty and unique")
    request_rows = list(requests.iter_rows(named=True))
    for row in request_rows:
        if row.get("risk") is not None:
            raise ValueError("the specialized option path does not support risk overlays")
        if row.get("costs") is not None:
            raise ValueError(
                "option cost variants use signal.option_spread_fraction; generic costs are unsupported"
            )
        if row["signal"].get("exit_at_max_days") is not None:
            raise ValueError("official short-straddle requests must hold to expiration")
    catalog = study.predictions.table(include_preview=True)
    price_cache: dict[tuple[str, int], pl.DataFrame] = {}
    resolved = []
    replay_requests = []
    execution_tiers = set()
    for row in request_rows:
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError(
                f"prediction {row['prediction_hash']!r} is absent, ambiguous, or incomplete"
            )
        if selected.item(0, "label") != row["label"] or row["label"] != PRIMARY_LABEL:
            raise ValueError("option request label does not match its prediction catalog row")
        prediction = selected_prediction(study, selected.row(0, named=True))
        execution_tiers.add(prediction.execution_tier)
        allocation = row.get("allocation")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_backtest_prices_for(
                CASE_STUDY,
                str(row["label"]),
                split=split,
                warmup_periods=warmup,
            )
        prices = price_cache[cache_key]
        decisions = resolve_short_straddle_decisions(
            prediction,
            prices=prices,
            signal=row["signal"],
            allocation=allocation,
            label=row["label"],
        )
        resolved.append((row, prediction, prices, decisions))
        replay_requests.append(
            {
                "request_name": row["request_name"],
                "prediction_hash": prediction.hash,
                "label": row["label"],
                "signal": row["signal"],
                "allocation": allocation,
                "execution_tier": prediction.execution_tier,
            }
        )
    if len(execution_tiers) != 1:
        raise ValueError("one option request population cannot mix execution tiers")
    execution_tier = execution_tiers.pop()
    if execution_tier == "canonical" and population_name is None:
        raise ValueError("canonical option execution requires an official population name")
    if execution_tier == "preview" and population_name is not None:
        raise ValueError("preview option execution cannot create an official population")
    replay_digests = _clean_replay_digests(study, replay_requests, split=split)
    local_digests = {
        row["request_name"]: value_digest(decisions)
        for row, _prediction, _prices, decisions in resolved
    }
    if replay_digests != local_digests:
        raise RuntimeError("clean option decision replay differs from the prepared request set")

    prepared = []
    expected = []
    all_decisions = []
    for row, prediction, prices, decisions in resolved:
        allocation = row.get("allocation")
        decision = _publish_resolved_short_straddle_decisions(
            prediction,
            decisions=decisions,
            prices=prices,
            signal=row["signal"],
            allocation=allocation,
            canonical=execution_tier == "canonical",
            clean_replay_digest=replay_digests[row["request_name"]],
        )
        prediction_row = catalog.filter(pl.col("prediction_hash") == prediction.hash)
        if prediction_row.height != 1:
            raise RuntimeError("prepared option prediction no longer resolves uniquely")
        plan = plan_backtests(
            study,
            predictions=prediction_row,
            signal=row["signal"],
    # 留出期 split 下，`Strategy` 会拒绝读者提供的价格，并自行加载规范窗口；这一保护机制可防止用 notebook 自行拼装的数据帧
    # 生成留出期结果。上方决策解析所用的窗口与此处一致——相同的 split、相同的预热期——因此被隔离的是数据帧，而非窗口。
            prices=None if split == "holdout" else prices,
            allocation=allocation,
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        if len(plan.members) != 1:
            raise RuntimeError("one option strategy request must resolve to one backtest")
        expected_hash = plan.expected_hashes[0]
        expected.append(expected_hash)
        all_decisions.append(decision.load())
        prepared.append((row, prediction, prices, decision, expected_hash))
    if len(expected) != len(set(expected)):
        raise ValueError("strategy requests resolve to duplicate backtest identities")
    population = (
        OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="backtest",
            members=expected,
            supersedes=supersedes,
        )
        if population_name is not None
        else None
    )
    _, raw_options_dir = option_data_paths()
    # 整次运行只读取一次期权链。`prime_option_lifecycle` 会将构建结果按其读取文件的摘要存储，
    # 下方每个请求都使用自己声明的摘要查找，因此共享数据不会降低信任边界：没有数据帧跨越该边界。
    #
    # 这里只保留加载器会读取的列，并采用 relaxed 模式连接数据。不同模型家族发布的决策中，`fold` 列宽度不同——
    # 一个生产方使用 Int32，另一个使用 Int64。若直接严格连接完整数据帧，就会因此失败，而这与此处合并的合约无关。
    lifecycle_columns = [
        "timestamp",
        "symbol",
        "strike",
        "expiration",
        "entry_date",
        "entry_call_mid",
        "entry_put_mid",
    ]
    prime_option_lifecycle(
        pl.concat(
            [decisions.select(lifecycle_columns) for decisions in all_decisions],
            how="vertical_relaxed",
        ),
        raw_options_dir,
    )
    results = []
    rows = []
    for row, prediction, prices, decision, expected_hash in prepared:
        strategy = study.strategy(
            prediction=prediction,
            signal=row["signal"],
            allocation=row.get("allocation"),
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        result = strategy.run(prices=None if split == "holdout" else prices)
        if result.hash != expected_hash:
            raise RuntimeError(f"backtest identity changed: {expected_hash} -> {result.hash}")
        results.append(result)
        rows.append(
            {
                "request_name": row["request_name"],
                "label": row["label"],
                "prediction_hash": prediction.hash,
                "decision_hash": decision.hash,
                "backtest_hash": result.hash,
                "complete": result.complete,
            }
        )
    if tuple(result.hash for result in results) != tuple(expected):
        raise RuntimeError("backtest execution did not preserve declared request order")
    if population is not None:
        population.require_complete()
    return OptionBacktestExecution(tuple(results), pl.DataFrame(rows), population)


def _replay_from_stdin() -> None:
    payload = json.load(sys.stdin)
    descriptor = payload["study"]
    study = Study(
        case_study=str(descriptor["case_study"]),
        root=Path(descriptor["root"]),
        release_root=Path(descriptor["release_root"]),
        output_root=(
            Path(descriptor["output_root"]) if descriptor["output_root"] is not None else None
        ),
        read_only=False,
        manifest=descriptor["manifest"],
    )
    study.activate(payload["execution_tier"])
    data_paths = (
        Path(payload["data_paths"]["labels"]),
        Path(payload["data_paths"]["raw_options"]),
    )
    catalog = study.predictions.table(include_preview=True)
    split = str(payload["split"])
    price_cache: dict[tuple[str, int], pl.DataFrame] = {}
    replayed = []
    for row in payload["requests"]:
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError("clean replay prediction is absent, ambiguous, or incomplete")
        prediction = selected_prediction(study, selected.row(0, named=True))
        allocation = row.get("allocation")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_backtest_prices_for(
                CASE_STUDY,
                str(row["label"]),
                split=split,
                warmup_periods=warmup,
            )
        decisions = resolve_short_straddle_decisions(
            prediction,
            prices=price_cache[cache_key],
            signal=row["signal"],
            allocation=allocation,
            label=row["label"],
            data_paths=data_paths,
        )
        replayed.append(
            {"request_name": row["request_name"], "decision_digest": value_digest(decisions)}
        )
    print("OPTION_DECISION_REPLAY=" + json.dumps(replayed, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    arguments = parser.parse_args()
    if not arguments.replay:
        parser.error("--replay is required")
    _replay_from_stdin()
