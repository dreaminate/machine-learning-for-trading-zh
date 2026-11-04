"""面向读者的 CME 期货模型与期货策略工作流。"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl
import yaml

from case_studies.research import (
    BacktestResult,
    CandidateSet,
    DecisionArtifact,
    OfficialPopulation,
    PredictionResult,
    ResolvedModelRequest,
    Result,
    StateTransitionPolicy,
    Study,
    candidate_set_supersedes,
    plan_backtests,
    require_resolved_requests_cover_the_catalog,
    run_backtests,
    run_models,
)
from case_studies.research.contracts import ExecutionTier
from case_studies.research.execution import ModelExecution
from case_studies.research.strategy import strategy_warmup_periods
from case_studies.utils.artifact_digest import value_digest
from case_studies.utils.backtest_loaders import get_backtest_config, load_backtest_prices_for
from case_studies.utils.backtest_runner import precompute_weights
from case_studies.utils.registry import prediction_hash_from_parts
from case_studies.utils.runtime import source_commit
from case_studies.utils.sweep_config import top_n_cap
from data import load_cme_futures
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "cme_futures"


def _declared_sweep_labels() -> tuple[str, ...]:
    """读取 ``config/setup.yaml`` 为扫描声明的标签，主标签排在首位。

    应直接从声明读取，而不要在此处重复写一份。若在此处使用字面量元组，就会重复保存
    ``setup.yaml`` 的内容，且两者之间没有任何校验：扫描中新增一个变体后，所有笔记本
    仍会对旧标签集拟合，并静默发布少一个标签的模型总体。这与其他案例研究中
    ``PRIMARY_LABEL`` 默认值导致的问题相同，只是触发路径不同。

    标签列表以 ``REPO_ROOT`` 为根，而不是调用尊重 ``ML4T_OUTPUT_DIR`` 的
    ``get_case_study_dir``。扫描声明是已提交的源文件，不是输出，因此预览工作区或测试重定向
    不得改变已声明的标签。顺序遵循 ``sweep_labels``：先主标签，再按声明顺序排列变体；
    因为模型总体会按有序列表计算成员哈希，重新排序会改变所有已发布模型总体的身份。
    """
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    labels = (setup or {}).get("labels") or {}
    primary = labels.get("primary")
    if not primary:
        raise ValueError(f"{CASE_STUDY}: setup.yaml declares no labels.primary")
    ordered = [str(primary)]
    ordered += [str(name) for name in (labels.get("variants") or []) if str(name) != str(primary)]
    return tuple(ordered)


ALL_LABELS = _declared_sweep_labels()
FRONT_CONTRACT_POSITION = 0
ROLL_POLICY = "volume_rolled_multiplicative_back_adjustment"
EXPIRY_POLICY = "continuous_front_contract_rolls_before_delivery"
# 两个收益期限之间不同的结果协议字段，也是最终跨期限比较所涵盖的维度。
HORIZON_DEPENDENT_PROTOCOL_FIELDS = ("cv", "feature_artifacts", "label_artifact")
# 此处的每个名称都必须由某个笔记本实际登记：`official_prediction_catalog` 会对每个名称调用
# `OfficialPopulation.one`；若名称不存在，该调用会抛错。因此，声明了却从未写入的名称会使
# `12_model_analysis` 停止运行，而不是被忽略。目前六个名称都遵循
# `<case study>-<what the producer publishes>-validation-v1` 格式，与其他八个案例研究一致。
# 前四个名称标注训练模型族；10a 和 10b 将同一模型族拆分到两个笔记本中，因此这两个名称改为标注模型。
MODEL_POPULATION_NAMES = (
    "cme_futures-linear-validation-v1",
    "cme_futures-gbm-validation-v1",
    "cme_futures-tabular_dl-validation-v1",
    "cme_futures-deep_learning-validation-v1",
    "cme_futures-pca-validation-v1",
    "cme_futures-sdf-validation-v1",
)


@dataclass(frozen=True)
class FuturesPricePath:
    """面向读者展示的价格数据，以及证明其展期系谱的各行。"""

    prices: pl.DataFrame
    audit: pl.DataFrame
    roll_transitions: pl.DataFrame
    expiry_rules: pl.DataFrame


@dataclass(frozen=True)
class FuturesBacktestExecution:
    results: tuple[BacktestResult, ...]
    catalog_rows: pl.DataFrame
    # 预览运行时为 None。模型总体按定义只能是 canonical，而 `OfficialPopulation.create` 会直接拒绝
    # 预览成员（research/population.py:101-103），因此缩减后的重跑不会发布快照。
    population: OfficialPopulation | None


def open_study(
    *,
    execution_tier: str,
    workspace: str | Path | None = None,
    entry_point: str | None = None,
) -> Study:
    """以 canonical 模式原位再生成、将 canonical 计算写入工作区，或以读取者模式预览。

    未指定工作区时，canonical 模式会在原位置重新生成案例研究工件。这是正式运行路径，
    需要维护者工作树中提供生成工件目录的符号链接。指定工作区时，canonical 模式执行相同的
    计算，但将输出写入该根目录；没有这些符号链接的检出目录只能使用这种形式运行：CI 会将
    测试夹具写入 ``ML4T_OUTPUT_DIR``，但没有指向 `features`、`labels` 或 `run_log` 的
    符号链接可供原位重新生成，因此 `Study.regenerate` 在那里会拒绝执行，使笔记本 13 至
    17 每次运行都失败。

    返回的 study 会明确写入 ``execution_tier`` 和 ``entry_point``，而不是使用默认值。此包装器
    曾漏掉这两个字段，而底层库会设置它们；这正是私有包装器的风险：它重复了库的对象构造，
    两个字段都与库发生了漂移。若构建 study 时没有指定层级，它无论实际以何种模式打开，都会
    报告 ``canonical``；而 `OfficialPopulation.create` 正是读取该字段来拒绝预览成员。因此，
    通过此包装器进行预览，可能会发布底层库本来会拒绝的模型总体。
    """
    if execution_tier == "canonical":
        if workspace is None:
            return Study.regenerate(CASE_STUDY, entry_point=entry_point)
        return Study.open(
            CASE_STUDY,
            workspace=Path(workspace).expanduser().resolve(),
            entry_point=entry_point,
        )
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    workspace = Path(workspace).expanduser().resolve()
    try:
        return Study.open(
            CASE_STUDY,
            workspace=workspace,
            entry_point=entry_point,
            execution_tier=ExecutionTier.PREVIEW,
        )
    except ValueError as error:
        generated = tuple(
            REPO_ROOT / "case_studies" / CASE_STUDY / name
            for name in ("features", "labels", "run_log")
        )
        if "artifact bundle" not in str(error) or not all(path.is_symlink() for path in generated):
            raise
        workspace.mkdir(parents=True, exist_ok=True)
        shared_config = workspace / "config"
        if not shared_config.exists():
            shared_config.symlink_to(
                REPO_ROOT / "case_studies" / "config", target_is_directory=True
            )
        return Study(
            case_study=CASE_STUDY,
            root=REPO_ROOT / "case_studies" / CASE_STUDY,
            release_root=REPO_ROOT,
            output_root=workspace,
            read_only=False,
            entry_point=entry_point,
            execution_tier=ExecutionTier.PREVIEW,
            manifest={
                "schema_version": 1,
                "case_study": CASE_STUDY,
                "baseline_source_commit": source_commit(REPO_ROOT),
                "preview_only": True,
            },
        )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] = ALL_LABELS,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """将已声明的模型总体作为可见的 Polars 行返回。"""
    selected = set(config_names) if config_names is not None else None
    if selected is not None and not selected:
        # 空选择由调用方传入，应明确指出。若继续执行，所有行都会被筛掉，函数随后报告
        # "no declared requests for <family>"，把调用方传入空列表归咎于模型族菜单。
        raise ValueError("config_names is empty; omit it to request every declared configuration")
    rows = []
    missing_by_label = {}
    for label in labels:
        configs = load_configs(CASE_STUDY, label, family)
        available = {str(config["config_name"]) for config in configs}
        missing = sorted((selected or set()) - available)
        if missing:
            missing_by_label[label] = missing
        for config in configs:
            name = str(config["config_name"])
            if selected is None or name in selected:
                rows.append({"family": family, "label": label, "config_name": name})
    if missing_by_label:
        raise ValueError(f"unknown {family!r} configurations by label: {missing_by_label}")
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
    """通过共享的模型族边界解析可见目录行。"""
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


def run_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> ModelExecution:
    """执行所有可见模型请求，并要求目录输出完整。"""
    resolved = resolve_model_requests(
        study,
        request_catalog,
        execution_tier=execution_tier,
        overrides=overrides,
        preview_reductions=preview_reductions,
    )
    return run_resolved_model_requests(study, resolved)


def run_resolved_model_requests(
    study: Study,
    resolved_requests: Iterable[ResolvedModelRequest],
) -> ModelExecution:
    """执行已解析的请求，不再重复加载其输入工件。"""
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


def run_official_model_catalog(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    population_name: str,
    resolved_requests: Iterable[ResolvedModelRequest] | None = None,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation]:
    """快照并执行一个完整的正式模型总体。

    ``supersedes`` 指定本次运行要替代的模型总体哈希。该值应由人员读取注册表后设置，而不是由笔记本推导。
    它属于快照的一部分，因此传入该值会改变模型总体身份：提供它的重跑是在登记一个记录替代关系的新模型总体，
    而不是重新登记旧模型总体。如果该名称对应的模型总体已存在且成员发生变化，
    ``OfficialPopulation.create`` 会拒绝执行，并指出所需的哈希值。
    """
    resolved = tuple(resolved_requests or ())
    if not resolved:
        resolved = resolve_model_requests(study, request_catalog, execution_tier="canonical")
    if any(request.spec["execution_tier"] != "canonical" for request in resolved):
        raise ValueError("official model populations require canonical requests")
    require_resolved_requests_cover_the_catalog(request_catalog, resolved)
    expected = expected_prediction_hashes(resolved)
    population = OfficialPopulation.create(
        study,
        name=population_name,
        member_kind="prediction",
        members=expected,
        supersedes=supersedes,
    )
    execution = run_resolved_model_requests(study, resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if set(actual) != set(expected) or len(actual) != len(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    population.require_complete()
    return execution, population


def resolved_model_plan(resolved_requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    """展示每个请求将使用的数据、折、检查点和适用范围。"""
    rows = []
    for request in resolved_requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        entity = next(
            (column for column in ("product", "symbol") if column in expected.columns),
            None,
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


def product_universe_table() -> pl.DataFrame:
    """返回配置中各 CME 品种组及其到期参考信息。"""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    rows = [
        {"sector": sector, "product": product}
        for sector, products in setup["universe"]["product_groups"].items()
        for product in products
    ]
    universe = pl.DataFrame(rows)
    return universe.join(
        _expiry_rules(universe.get_column("product").to_list()),
        on="product",
        how="left",
    ).sort("sector", "product")


def official_prediction_catalog(
    study: Study,
    population_names: Iterable[str],
) -> pl.DataFrame:
    """返回已声明正式模型总体中的完整目录行。"""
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
    return catalog.sort("label", "family", "config_name", "checkpoint_kind", "checkpoint_value")


def expected_prediction_hashes(resolved_requests) -> tuple[str, ...]:
    """将已声明的检查点集合映射为不可变的预测身份。"""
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


def _expiry_rules(products: list[str]) -> pl.DataFrame:
    path = REPO_ROOT / "data" / "futures" / "market" / "futures_specs.yaml"
    configured = yaml.safe_load(path.read_text())["products"]
    missing = sorted(set(products) - set(configured))
    if missing:
        raise ValueError(f"products have no contract specification: {missing}")
    rows = []
    for product in products:
        spec = configured[product]
        if not spec.get("expiry_rule") or not spec.get("contract_months"):
            raise ValueError(f"{product} has an incomplete expiry specification")
        rows.append(
            {
                "product": product,
                "expiry_rule": str(spec["expiry_rule"]),
                "contract_months": ",".join(str(value) for value in spec["contract_months"]),
            }
        )
    return pl.DataFrame(rows).sort("product")


def load_futures_price_path(
    label: str,
    *,
    split: Literal["validation", "holdout"] = "validation",
    max_products: int = 0,
    products: Iterable[str] | None = None,
    warmup_periods: int = 0,
) -> FuturesPricePath:
    """加载近月合约价格，同时保留用于证明每次展期的行。"""
    selected_products = sorted(set(products or ()))
    if max_products and selected_products:
        raise ValueError("select CME prices by max_products or products, not both")
    engine_prices = load_backtest_prices_for(
        CASE_STUDY,
        label,
        split=split,
        max_symbols=max_products,
        warmup_periods=warmup_periods,
    ).rename({"symbol": "product"})
    if selected_products:
        engine_prices = engine_prices.filter(pl.col("product").is_in(selected_products))
        loaded_products = set(engine_prices.get_column("product"))
        missing_products = sorted(set(selected_products) - loaded_products)
        if missing_products:
            raise ValueError(f"selected CME products have no backtest prices: {missing_products}")
    resolved_products = sorted(engine_prices.get_column("product").unique().to_list())
    if not resolved_products:
        raise ValueError(f"CME backtest prices for {label!r} resolved to no products")
    price_keys = engine_prices.select("product", "timestamp").unique()
    start = str(price_keys.get_column("timestamp").min())[:10]
    end = str(price_keys.get_column("timestamp").max())[:10]
    loaded_audit = load_cme_futures(
        products=resolved_products,
        start_date=start,
        end_date=end,
    )
    audit = (
        cast(pl.DataFrame, loaded_audit.collect())
        if isinstance(loaded_audit, pl.LazyFrame)
        else loaded_audit
    )
    audit = audit.rename({"session_date": "timestamp", "tenor": "position"})
    required = {
        "product",
        "position",
        "timestamp",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "raw_close",
        "cum_ratio",
    }
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"CME price source is missing columns: {sorted(missing)}")
    audit = audit.filter(pl.col("position") == FRONT_CONTRACT_POSITION).with_columns(
        pl.col("timestamp").cast(price_keys.schema["timestamp"]),
        pl.col("product").cast(price_keys.schema["product"]),
    )
    audit = audit.join(price_keys, on=["product", "timestamp"], how="semi").sort(
        "product", "timestamp"
    )
    if audit.n_unique(["product", "position", "timestamp"]) != audit.height:
        raise ValueError("front-contract roll audit contains duplicate keys")
    missing_audit = price_keys.join(
        audit.select("product", "timestamp"), on=["product", "timestamp"], how="anti"
    )
    if not missing_audit.is_empty():
        raise ValueError("backtest price keys are missing from the front-contract roll audit")
    ratio = pl.col("cum_ratio").cast(pl.Float64)
    invalid_ratio = audit.filter(
        ratio.is_null() | ratio.is_nan() | ratio.is_infinite() | (ratio <= 0)
    )
    if not invalid_ratio.is_empty():
        raise ValueError("front-contract roll ratios must be finite positive values")
    scale = pl.max_horizontal(pl.col("adj_close").abs(), pl.lit(1.0))
    inconsistent = audit.filter(
        (pl.col("adj_close") - pl.col("raw_close") * pl.col("cum_ratio")).abs() > scale * 1e-10
    )
    if not inconsistent.is_empty():
        raise ValueError("roll-adjusted prices do not equal raw prices times the roll ratio")
    previous_ratio = pl.col("cum_ratio").shift(1).over("product")
    audit = audit.with_columns(
        previous_ratio.alias("previous_cum_ratio"),
        (previous_ratio.is_not_null() & (pl.col("cum_ratio") != previous_ratio)).alias(
            "roll_transition"
        ),
    )
    transitions = audit.filter(pl.col("roll_transition")).select(
        "product",
        "timestamp",
        "raw_close",
        "adj_close",
        "previous_cum_ratio",
        "cum_ratio",
        (pl.col("cum_ratio") / pl.col("previous_cum_ratio")).alias("roll_adjustment_factor"),
    )
    return FuturesPricePath(
        prices=engine_prices.sort("timestamp", "product"),
        audit=audit,
        roll_transitions=transitions,
        expiry_rules=_expiry_rules(resolved_products),
    )


def _resolved_signal(signal: dict[str, Any]) -> dict[str, Any]:
    resolved = dict(signal)
    resolved.setdefault("long_short", get_backtest_config(CASE_STUDY).long_short)
    return resolved


def _resolved_allocation(allocation: dict[str, Any] | None) -> dict[str, Any] | None:
    if allocation is None:
        return None
    resolved = dict(allocation)
    resolved.setdefault("long_short", get_backtest_config(CASE_STUDY).long_short)
    return resolved


def resolve_product_weights(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
) -> pl.DataFrame:
    """解析内置研究决策，并返回规范的按品种权重。"""
    if "product" not in prices.columns or "symbol" in prices.columns:
        raise ValueError("reader-facing CME prices require product and cannot contain symbol")
    study = prediction.study
    signal = _resolved_signal(signal)
    allocation = _resolved_allocation(allocation)
    unresolved = study.strategy(
        prediction=prediction,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=costs,
    )
    spec = unresolved.resolve(prices=prices)
    engine_prices = prices.rename({"product": "symbol"})
    weights = precompute_weights(
        prediction.load(),
        spec,
        engine_prices,
        label=unresolved.label,
        case_study=CASE_STUDY,
        prediction_hash=prediction.hash,
    ).rename({"symbol": "product"})
    prediction_frame = prediction.load()
    entity_columns = [
        column for column in ("symbol", "product") if column in prediction_frame.columns
    ]
    if len(entity_columns) != 1:
        raise ValueError("CME predictions require exactly one entity key: symbol or product")
    fold_columns = [column for column in ("fold", "fold_id") if column in prediction_frame.columns]
    if len(fold_columns) != 1:
        raise ValueError("CME predictions require exactly one fold key: fold or fold_id")
    entity = entity_columns[0]
    fold = fold_columns[0]
    if entity == "symbol":
        prediction_frame = prediction_frame.rename({"symbol": "product"})
    prediction_frame = prediction_frame.with_columns(
        pl.col("product").cast(weights.schema["product"]),
        pl.col("timestamp").cast(weights.schema["timestamp"]),
    )
    fold_by_time = (
        prediction_frame.select("timestamp", fold)
        .unique()
        .group_by("timestamp")
        .agg(pl.col(fold).n_unique().alias("n_folds"), pl.col(fold).first().alias("fold"))
    )
    if fold_by_time.filter(pl.col("n_folds") != 1).height:
        raise ValueError("each CME decision timestamp must belong to exactly one fold")
    eligible = prediction_frame.select("product", "timestamp").unique()
    missing = weights.select("product", "timestamp").join(
        eligible, on=["product", "timestamp"], how="anti"
    )
    if not missing.is_empty():
        raise ValueError("resolved CME decisions contain keys outside prediction eligibility")
    return (
        weights.join(fold_by_time.select("timestamp", "fold"), on="timestamp", how="left")
        .select("product", "timestamp", "weight", "fold")
        .sort("timestamp", "product")
    )


def publish_product_weights(
    prediction: PredictionResult,
    *,
    prices: pl.DataFrame,
    signal: dict[str, Any],
    allocation: dict[str, Any] | None = None,
    risk: dict[str, Any] | None = None,
    costs: dict[str, Any] | None = None,
    canonical: bool = False,
) -> DecisionArtifact:
    """发布经过验证的 CME 权重，并保留品种、展期、到期及折的系谱。"""
    signal = _resolved_signal(signal)
    allocation = _resolved_allocation(allocation)
    weights = resolve_product_weights(
        prediction,
        prices=prices,
        signal=signal,
        allocation=allocation,
        risk=risk,
        costs=costs,
    )
    source_identity: dict[str, Any] | None = None
    if canonical:
        replay = resolve_product_weights(
            prediction,
            prices=prices,
            signal=signal,
            allocation=allocation,
            risk=risk,
            costs=costs,
        )
        if value_digest(replay) != value_digest(weights):
            raise RuntimeError("canonical CME decision replay was not deterministic")
        source_identity = {
            "module": "case_studies.cme_futures.research_workflow",
            "source_digest": hashlib.sha256(
                inspect.getsource(resolve_product_weights).encode()
            ).hexdigest(),
            "declared_inputs": {
                "prediction_hashes": [prediction.hash],
                "prices": value_digest(prices),
            },
            "determinism": {"deterministic": True},
            "clean_replay_digest": value_digest(replay),
        }
    return DecisionArtifact.publish(
        prediction.study,
        kind="target_weights",
        decisions=weights,
        prediction_hashes=[prediction.hash],
        parameters={
            "signal": signal,
            "allocation": allocation,
            "risk": risk,
            "costs": costs,
            "cadence": "7d",
            "contract_position": FRONT_CONTRACT_POSITION,
            "roll_policy": ROLL_POLICY,
            "expiry_policy": EXPIRY_POLICY,
        },
        source_identity=source_identity,
        # 持仓会跨折边界延续，而不会被清算。
        #
        # 五个扩展窗口折在日历时间上相邻，分隔它们的四个日期并没有市场事件，因此在这些位置清仓会产生评估索引带来的假象，
        # 而不是策略本身的行为。此外，这里也无法执行清算：配置的 weekly_friday_close -> monday_open 延迟意味着引擎没有
        # 可供重置对齐的权重行；research/strategy.py:128-149 会拒绝把重置向后移动，因为那样会让旧状态跨越边界，
        # 随后又在敞口未变时支付一轮往返交易成本。
        #
        # 这样做的代价是：逐折指标不再从空仓起步计算，因此每一折最多继承前一折一周的敞口。大约 260 个每周决策中，
        # 有四个边界，即约 1.5%。任何报告逐折结果的笔记本都必须说明这一点，不得声称每折都从空仓开始。
        state_transition_policy=StateTransitionPolicy(
            fold_boundary="continue",
            temporal_gap="continue",
        ),
        canonical=canonical,
    )


def selected_prediction(study: Study, catalog_row: dict[str, Any]) -> PredictionResult:
    """解析一条选中的目录行，不向笔记本控制流暴露其哈希。"""
    result = Result.open(
        study,
        str(catalog_row["prediction_hash"]),
        include_preview=catalog_row.get("execution_tier") == "preview",
    )
    if not isinstance(result, PredictionResult):
        raise ValueError("selected catalog row does not identify a prediction")
    return result


def strategy_request_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    """构建可见的请求行，同时保留每个嵌套策略字典。"""
    if not rows:
        raise ValueError("strategy request rows cannot be empty")
    nested = ("signal", "allocation", "risk", "costs")
    scalar_rows = [{key: value for key, value in row.items() if key not in nested} for row in rows]
    frame = pl.DataFrame(scalar_rows)
    return frame.with_columns(
        *(pl.Series(name, [row.get(name) for row in rows], dtype=pl.Object) for name in nested)
    )


def supersedes_declaration(execution_tier: str, declared: str) -> str | None:
    """`06_linear` 和 `07_gbm` 可提供的模型总体替代声明 `supersedes`。

    `population_supersedes` 会通过读取 `study.root` 回答一个注册表问题：该名称的当前版本是否与此声明相符。
    对维护者工作树中的预览运行而言，问题本身正确，但读取的根目录不对。只有当案例研究的生成目录是真实目录时，
    `open_study` 才会为预览指定独立根目录；如果这些目录是指向共享工件的符号链接（`create_experiment` 无法复制链接），
    它就会原位读取，并只重定向写入。`root` 仍指向正式案例目录，因此查找会找到正式版本；辅助函数正确地返回了一个
    本次运行不可使用的哈希：`run_model_population` 会拒绝携带该哈希的预览运行，所以它会在首次拟合前失败。
    这只会在维护者工作树中失败，因为 CI 检出目录没有符号链接。

    因此，应在查询注册表之前确定执行层级，而不是之后。预览模型总体会随工作区一起丢弃，没有可延续的系谱；
    因此，只有 canonical 层级下的声明才有意义。

    此逻辑放在这里，而不是内联到各个笔记本中，以便两者传入相同表达式，并让测试直接覆盖该函数。
    此处刻意不包装 `population_supersedes`：它的判断属于注册表逻辑，并通过真实注册表测试。
    """
    return declared if execution_tier == "canonical" else None


def preview_prediction_candidates(
    study: Study,
    *,
    labels: Iterable[str],
    limit: int,
) -> pl.DataFrame:
    """返回供回测使用的预览验证预测，并按标签分别限制数量。

    数量上限按标签分别应用，而不是作用于整个数据框。在按标签排序的数据框上统一取 head，预算会被排序靠前的
    标签占用，因此后续标签会少于分配给它的行数；若第一个标签单独占满预算，后续标签甚至一行也没有。

    下游只会捕获第二种情况中的“降为零”：空值检查会拒绝某标签没有任何行的情况，但若该标签行数只是*少于*
    预算，则不会捕获，且缩减过程不可见。这两种情况都属于扫描约定要防止的静默缩窄，因此应按组应用上限，
    而不是事后修补。

    此逻辑放在这里，而不是内联到 `13_backtest`，以便笔记本和测试调用同一段代码。测试会重新构建该表达式，
    断言 Polars 的语义，因此即使笔记本回退，也能继续发现问题。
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


def run_official_backtest_requests(
    study: Study,
    requests: pl.DataFrame,
    *,
    population_name: str | None,
    supersedes: str | None = None,
) -> FuturesBacktestExecution:
    """解析、快照并执行可见的期货策略请求。

    预览运行的 ``population_name`` 为 None，因此不会发布快照：回测从所读取的预测继承执行层级
    （research/execution.py:364），预览结果不会被纳入正式回测总体，保存它们的工作区也会在之后丢弃。
    其余所有要求——引擎运行前保存预期身份快照、检查顺序，以及逐请求检查完整性——对两种执行层级都适用。

    ``supersedes`` 指定本次运行要从 ``population_name`` 名称下退役的版本。任何改变回测身份的事项——
    修正标签、修改核算字段，或在注册表重置后重跑——都会让同一名称对应不同的成员列表；若未指定要替代哪个快照，
    ``OfficialPopulation.create`` 会拒绝写入。笔记本会将其声明为参数，因此重跑扫描时无需修改此模块。
    """
    required = {"request_name", "prediction_hash", "label", "signal"}
    missing = required - set(requests.columns)
    if missing:
        raise ValueError(f"strategy requests are missing columns: {sorted(missing)}")
    if requests.is_empty() or requests.get_column("request_name").n_unique() != requests.height:
        raise ValueError("strategy request names must be non-empty and unique")
    catalog = study.predictions.table(include_preview=True)
    price_cache: dict[tuple[str, int], FuturesPricePath] = {}
    prepared = []
    expected = []
    for row in requests.iter_rows(named=True):
        selected = catalog.filter(pl.col("prediction_hash") == row["prediction_hash"])
        if selected.height != 1 or not selected.item(0, "complete"):
            raise ValueError(
                f"prediction {row['prediction_hash']!r} is absent, ambiguous, or incomplete"
            )
        if selected.item(0, "label") != row["label"]:
            raise ValueError("strategy request label does not match its prediction catalog row")
        prediction = selected_prediction(study, selected.row(0, named=True))
        allocation = _resolved_allocation(row.get("allocation"))
        risk = row.get("risk")
        costs = row.get("costs")
        warmup = strategy_warmup_periods({"strategy": {"allocation": allocation}})
        cache_key = (str(row["label"]), warmup)
        if cache_key not in price_cache:
            price_cache[cache_key] = load_futures_price_path(
                str(row["label"]),
                split="validation",
                warmup_periods=warmup,
            )
        price_path = price_cache[cache_key]
        signal = _resolved_signal(row["signal"])
        decision = publish_product_weights(
            prediction,
            prices=price_path.prices,
            signal=signal,
            allocation=allocation,
            risk=risk,
            costs=costs,
            # 决策工件是否为 canonical，取决于它所基于的预测，而不是声明值：`DecisionArtifact.publish` 会用
            # `include_preview=not canonical`（research/decisions.py:192）解析系谱。因此，若对预览预测声明
            # canonical，就会查错注册表，并在发布时因输入本身而报 `Unknown result hash`。
            canonical=prediction.execution_tier == "canonical",
        )
        plan = plan_backtests(
            study,
            predictions=selected,
            signal=signal,
            decision=decision,
            prices=price_path.prices,
            allocation=allocation,
            risk=risk,
            costs=costs,
            chapter=row.get("chapter"),
        )
        if len(plan.members) != 1:
            raise RuntimeError("one futures strategy request must resolve to one backtest")
        expected_hash = plan.expected_hashes[0]
        expected.append(expected_hash)
        prepared.append((row, selected, price_path, signal, allocation, decision, expected_hash))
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
    results = []
    rows = []
    for row, selected, price_path, signal, allocation, decision, expected_hash in prepared:
        # `run_backtests` 会逐个成员标明回测是由本次运行计算，还是从注册表读取了相同结果；该区别会保留下来，不会丢弃。
        # 若不保留该字段，重跑已登记的扫描会显示与实际计算时相同的 N 行完整表格，读者无法分辨一次全新扫描和一次空操作——
        # 错误解读看起来与正确解读完全相同，并会随着扫描反复重跑而越来越具有误导性。
        executed = run_backtests(
            study,
            predictions=selected,
            signal=signal,
            prices=price_path.prices,
            allocation=allocation,
            risk=row.get("risk"),
            costs=row.get("costs"),
            chapter=row.get("chapter"),
            decision=decision,
        )
        result = executed.results[0]
        source = "computed" if executed.diagnostics[0]["status"] == "completed" else "reused"
        if result.hash != expected_hash:
            raise RuntimeError(f"backtest identity changed: {expected_hash} -> {result.hash}")
        results.append(result)
        rows.append(
            {
                "request_name": row["request_name"],
                "label": row["label"],
                "prediction_hash": row["prediction_hash"],
                "decision_hash": decision.hash,
                "backtest_hash": result.hash,
                "complete": result.complete,
                "source": source,
            }
        )
    if tuple(result.hash for result in results) != tuple(expected):
        raise RuntimeError("backtest execution did not preserve declared request order")
    if population is not None:
        population.require_complete()
    elif not all(result.complete for result in results):
        raise RuntimeError("a preview backtest did not complete")
    return FuturesBacktestExecution(tuple(results), pl.DataFrame(rows), population)


CANDIDATE_SET_STAGES = ("signal", "allocation", "risk", "pre-overlay", "final-validation")


def candidate_set_name(stage: str, label: str) -> str:
    """为逐标签候选集生成名称。

    逐标签集合的所有写入和读取都经过此函数。筛选流程未定义的阶段会在此被拒绝，而不会创建第二套命名空间，
    让读者之后打开时发现内容为空：按无人写入的名称打开候选集不会明显报错，只会把缺失或过时的候选池带入下游笔记本。
    """
    if stage not in CANDIDATE_SET_STAGES:
        raise ValueError(
            f"unknown candidate set stage {stage!r}, expected one of {CANDIDATE_SET_STAGES}"
        )
    return f"cme_futures-{stage}-{label}-v1"


# `setup` 是案例研究的配置摘要，不是特征输入。潜在因子适配器将其与特征制品一并记录，其他模型家族则不会，因此应在比较前排除它，而不是把它当成成员训练输入的差异。
NON_FEATURE_ARTIFACT_ROLES = frozenset({"setup"})
_NORMALIZED_FEATURE_ARTIFACT_CONTRACT = {"comparable_fields": ["feature_artifacts"]}


def _feature_artifact_digests(result: Result) -> dict[str, str]:
    """从任意已记录格式的特征输入中返回 ``{role: digest}``。

    注册表中同一信息有三种格式。表格模型族记录
    ``{role: {"sha256": <hex>, "size": int}}``，潜在因子适配器记录
    ``[{"role": ..., "sha256": "sha256:<hex>"}]``，而某个 role 也可能直接携带摘要字符串。
    因此，若直接按字段值比较，混合模型族的候选集会因同一摘要的表示方式不同而遭拒。先将格式标准化，
    就能保留协议检查要保证的条件——可比较集合中的每个成员都读取了相同特征——而不是放弃该字段的比较。
    """
    recorded = result.protocol()["feature_artifacts"]
    if isinstance(recorded, dict):
        entries = recorded.items()
    else:
        entries = [(entry["role"], entry) for entry in recorded or ()]
    digests = {}
    for role, value in entries:
        if role in NON_FEATURE_ARTIFACT_ROLES:
            continue
        digest = value.get("sha256") if isinstance(value, dict) else value
        if not digest:
            raise ValueError(f"result {result.hash} records no digest for {role!r}")
        digests[role] = str(digest).removeprefix("sha256:")
    return digests


def _require_agreeing_feature_artifacts(members: Iterable[Result]) -> None:
    """若候选集成员读取的特征工件不同，则拒绝该候选集。"""
    baseline = None
    for member in members:
        digests = _feature_artifact_digests(member)
        if baseline is None:
            baseline = digests
            continue
        if digests != baseline:
            differing = sorted(set(baseline) ^ set(digests)) or sorted(
                role for role in baseline if baseline[role] != digests[role]
            )
            raise ValueError(f"candidate set members read different feature artifacts: {differing}")


def _create_comparable_set(
    study: Study,
    name: str,
    members: list[Result],
    *,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> CandidateSet:
    """创建一个经过检查、确保成员共用相同特征工件的集合。

    ``supersedes_by_set`` 将集合名称映射到本次运行要退役的版本。它按名称映射，而不是只接收一个值，
    因为一个笔记本可能冻结多个集合，且 ``scripts/check_supersedes_literals.py`` 会按声明中写出的名称
    放置对应值。该声明会通过 :func:`case_studies.research.candidate_set_supersedes` 解析，而不是直接传入；
    因此，读者从没有可替代版本、通常甚至没有 ``candidate_sets`` 表的干净副本运行时，会发布第一代，
    而不会遭到拒绝。

    此前没有参数传入该函数；同时候选集以名称为键保持不可变，因此任何成员发生变化的运行都会在此停止，
    并显示 ``a changed candidate set named '...' must explicitly supersedes <hash>``，却没有参数可作回应。
    扩大扫描范围必然改变成员列表，因此此前所有更宽范围的运行都无法完成。
    """
    _require_agreeing_feature_artifacts(members)
    return CandidateSet.create(
        study,
        name,
        members,
        comparison_contract=dict(_NORMALIZED_FEATURE_ARTIFACT_CONTRACT),
        supersedes=candidate_set_supersedes(
            study, name=name, declared=(supersedes_by_set or {}).get(name)
        ),
    )


def create_label_candidate_sets(
    study: Study,
    execution: FuturesBacktestExecution,
    *,
    stage: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> dict[str, CandidateSet]:
    """为每个标签创建一个不可变、可比较的回测集合。

    ``supersedes_by_set`` 以集合自身名称为键，因此一个声明即可覆盖本阶段冻结的所有标签。
    """
    labels = execution.catalog_rows.get_column("label").unique().sort().to_list()
    output = {}
    for label in labels:
        hashes = execution.catalog_rows.filter(pl.col("label") == label).get_column("backtest_hash")
        members_by_hash = {result.hash: result for result in execution.results}
        members = [members_by_hash[value] for value in hashes]
        output[label] = _create_comparable_set(
            study,
            candidate_set_name(stage, label),
            members,
            supersedes_by_set=supersedes_by_set,
        )
    return output


# 候选集的阶段名称与注册表中的 ``backtest_runs.stage`` 值属于两套词汇。集合名称表示它冻结的筛选步骤；
# 行名表示生成该行的计算阶段。只有三个实际执行阶段会同时出现在两套名称中；`pre-overlay` 和
# `final-validation` 是并集名称，没有任何回测行会直接携带这两个阶段名。
REGISTRY_STAGE_BY_SET_STAGE = {
    "signal": "signal",
    "allocation": "allocation",
    "risk": "risk_overlay",
}


def stage_backtest_results(
    study: Study,
    *,
    stage: str,
    label: str,
    execution_tier: str,
) -> tuple[BacktestResult, ...]:
    """返回某标签在生成它们的执行层级中，符合条件的单个筛选步骤结果。

    canonical 模式会读取不可变的逐标签候选集，因此仅凭注册表就能复现选择：候选池在排序前已经固定。
    预览模式没有集合可读，因为 `CandidateSet.create` 会直接拒绝预览成员（research/comparison.py:50-51）；
    因此它会读取自己工作区中同一阶段的行。两种执行层级的保证不同，笔记本也会明确说明：canonical
    从冻结候选池中选择，preview 则从自身缩减运行所生成的结果中选择。
    """
    if execution_tier == "canonical":
        members = CandidateSet.one(study, name=candidate_set_name(stage, label)).members
        return tuple(Result.open(study, value) for value in members)
    if execution_tier != "preview":
        raise ValueError("execution_tier must be canonical or preview")
    registry_stage = REGISTRY_STAGE_BY_SET_STAGE.get(stage)
    if registry_stage is None:
        raise ValueError(f"{stage!r} names a union of steps, which no backtest row carries")
    rows = study.backtests.table(include_preview=True).filter(
        (pl.col("execution_tier") == "preview")
        & (pl.col("split") == "validation")
        & (pl.col("stage") == registry_stage)
        & (pl.col("label") == label)
        & pl.col("complete")
    )
    return tuple(
        Result.open(study, value, include_preview=True)
        for value in rows.get_column("backtest_hash")
    )


def rank_by_validation_sharpe(
    study: Study,
    results: Iterable[Result],
) -> tuple[BacktestResult, ...]:
    """按验证 Sharpe 对回测结果排序；并列时按身份排序。

    这里采用与 `CandidateSet._ranked_validation_hashes` 相同的规则，因此 preview 与 canonical 排名的区别
    仅在于各自能看到哪些行。若成员没有 Sharpe，则拒绝该成员，而不会让 null 悄然将其排到末尾。

    破产路径除外。过去，Sharpe 为 null 只有一种含义——该运行未经测量——因此拒绝它就是完整且正确的处理。
    现在 null 还可能有第二种含义：路径权益降至零后停止复利，因而有意将 `sharpe`、`sortino`、`calmar`、
    `omega`、`stability` 和 `tail_ratio` 登记为 null。该问题正是为防止破产路径参与排序。`ruin` 列用于
    区分这两种情况，因此此处会读取该列，而不是只检查 Sharpe：

    * ``ruin = 1.0`` 表示破产。该项排在最后，永远不会入选；但它不会使整个集合失效，因为扫描中即使有一个成员破产，
      另外十一个成员仍然具备有效排序。
    * Sharpe 为 null 且没有 ruin 标记，表示未经测量。与之前一样，拒绝该成员。

    对这种情况采用排到最后而不是删除，已与 `strategy_analysis.rank_returns_on_common_support` 中的做法一致；
    读者比较二者时看到的是同一规则。

    #920 之前写入的注册表完全没有 `ruin` 列，但这并不意味着其中没有破产成员；对此类注册表，检查会回退到当时唯一的
    null 判定规则。
    """
    members = {result.hash: result for result in results}
    if not members:
        raise ValueError("ranking by validation Sharpe requires at least one result")
    table = study.backtests.table(include_preview=True)
    ruined = (
        (pl.col("ruin") == 1.0).fill_null(False) if "ruin" in table.columns else pl.lit(False)  # noqa: FBT003
    )
    rows = (
        table.filter(
            pl.col("backtest_hash").is_in(list(members)) & (pl.col("sharpe").is_not_null() | ruined)
        )
        .with_columns(ruined.alias("_ruined"))
        .sort(
            "_ruined", "sharpe", "backtest_hash", descending=[False, True, False], nulls_last=True
        )
    )
    if rows.height != len(members):
        raise ValueError("a result being ranked has no validation Sharpe recorded")
    return tuple(members[value] for value in rows.get_column("backtest_hash"))


def pre_overlay_results(
    study: Study,
    *,
    label: str,
    execution_tier: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> tuple[BacktestResult, ...]:
    """返回一个标签在生成它的执行层级下的信号与配置候选池。

    ``supersedes_by_set`` 会转发给此处创建的集合。若未传入，调用方即使声明了
    `cme_futures-pre-overlay-<label>-v1` 的替代版本，仍会被拒绝，因为创建该集合的 canonical 分支位于此处，
    声明值此前并未传到这里。2026-09-19 的周末风险流程将六个集合名称都设为 ``live`` 后，就在本函数负责的
    那个名称处停止了。
    """
    if execution_tier == "canonical":
        pool = pre_overlay_candidate_set(study, label=label, supersedes_by_set=supersedes_by_set)
        return tuple(Result.open(study, value) for value in pool.members)
    return (
        *stage_backtest_results(study, stage="signal", label=label, execution_tier=execution_tier),
        *stage_backtest_results(
            study, stage="allocation", label=label, execution_tier=execution_tier
        ),
    )


def final_validation_results(
    study: Study,
    *,
    label: str,
    execution_tier: str,
    supersedes_by_set: Mapping[str, str] | None = None,
) -> tuple[BacktestResult, ...]:
    """返回一个标签的完整选择候选池：信号、配置和风险覆盖结果。"""
    if execution_tier == "canonical":
        pool = final_validation_candidate_set(
            study, label=label, supersedes_by_set=supersedes_by_set
        )
        return tuple(Result.open(study, value) for value in pool.members)
    return (
        *pre_overlay_results(
            study,
            label=label,
            execution_tier=execution_tier,
            supersedes_by_set=supersedes_by_set,
        ),
        *stage_backtest_results(study, stage="risk", label=label, execution_tier=execution_tier),
    )


def shortlist_signal_configurations(
    study: Study,
    *,
    label: str,
    limit: int,
    execution_tier: str = "canonical",
) -> tuple[BacktestResult, ...]:
    """为每个不同的模型配置选择最强信号结果。

    ``limit`` 是数量承诺，而不是上限：若指定正数而候选池无法满足，就会抛出错误；因为请求 20 个、
    实际只得到 8 个，说明候选池退化，若悄悄对这 8 个排序，就会掩盖问题。``limit=0`` 表示请求所有不同配置，
    这也是每个 ``setup.yaml`` 中 ``top_n_predictions.signal`` 已使用的写法；它是在不知道配置总数时
    请求全部配置的唯一方式，而计算总数正是此函数的用途。传入一个“足够大”的数值（例如候选池为 50 时传入 999）
    无法与候选池退化的情形区分，因此也会抛出错误。
    """
    cap = top_n_cap(limit)
    pool = stage_backtest_results(study, stage="signal", label=label, execution_tier=execution_tier)
    selected = []
    configurations = set()
    for result in rank_by_validation_sharpe(study, pool):
        assert isinstance(result, BacktestResult)
        training = result.lineage()["training_spec"]
        key = (training["family"], training.get("config_name"))
        if key in configurations:
            continue
        configurations.add(key)
        selected.append(result)
        if len(selected) == cap:
            break
    if cap is None:
        if not selected:
            raise ValueError("signal population holds no distinct configurations")
    elif len(selected) != cap:
        raise ValueError(
            f"signal population has {len(selected)} distinct configurations, expected {limit}"
        )
    return tuple(selected)


def _union_members(study: Study, *pools: Iterable[str]) -> list[Result]:
    """按首次出现的顺序，返回多个阶段候选池中的不同结果。

    回测由其预测和策略规格标识，筛选阶段不属于其中任何一项。因此，只要后续阶段没有改变配置，
    两个阶段就会登记同一行——例如配置阶段解析出的规格与信号阶段已运行的规格相同；于是两个阶段的
    候选池会重叠。`CandidateSet.create` 会拒绝重复成员，因此直接拼接候选池会恰好在两个阶段一致时
    抛错，而集合并集正是为了处理这种情形。
    """
    seen: dict[str, None] = {}
    for pool in pools:
        for value in pool:
            seen.setdefault(value, None)
    return [Result.open(study, value) for value in seen]


def pre_overlay_candidate_set(
    study: Study, *, label: str, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    """返回信号与配置验证结果的不可变并集。"""
    signal = CandidateSet.one(study, name=candidate_set_name("signal", label))
    allocation = CandidateSet.one(study, name=candidate_set_name("allocation", label))
    members = _union_members(study, signal.members, allocation.members)
    return _create_comparable_set(
        study,
        candidate_set_name("pre-overlay", label),
        members,
        supersedes_by_set=supersedes_by_set,
    )


def final_validation_candidate_set(
    study: Study, *, label: str, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    """返回信号、配置和风险覆盖阶段共同构成的选择候选池。"""
    pre_overlay = pre_overlay_candidate_set(study, label=label, supersedes_by_set=supersedes_by_set)
    risk = CandidateSet.one(study, name=candidate_set_name("risk", label))
    members = _union_members(study, pre_overlay.members, risk.members)
    return _create_comparable_set(
        study,
        candidate_set_name("final-validation", label),
        members,
        supersedes_by_set=supersedes_by_set,
    )


def final_selection_candidate_set(
    study: Study, *, supersedes_by_set: Mapping[str, str] | None = None
) -> CandidateSet:
    """返回用于选择案例研究配置的唯一不可变候选池。

    筛选流程按标签运行至风险覆盖阶段。选择目标是一个案例研究配置，因此会将逐标签候选池合并后作为一个集合比较；
    最终标签来自获胜行，而不是预先固定。

    比较按收益期限展开，名称用于区分各项比较：两个候选池携带不同的标签工件、衍生特征和清除间隔。
    其余内容必须相同；若成员的 split 或执行层级不一致，候选集会拒绝该成员。
    """
    members = []
    for label in ALL_LABELS:
        pool = final_validation_candidate_set(
            study, label=label, supersedes_by_set=supersedes_by_set
        )
        members.extend(Result.open(study, value) for value in pool.members)
    name = "cme_futures-final-selection-v1"
    return CandidateSet.create(
        study,
        name,
        members,
        comparison_contract={"comparable_fields": list(HORIZON_DEPENDENT_PROTOCOL_FIELDS)},
        supersedes=candidate_set_supersedes(
            study, name=name, declared=(supersedes_by_set or {}).get(name)
        ),
    )


def selection_catalog(study: Study, members: Iterable[str]) -> pl.DataFrame:
    """根据成员哈希，返回一个选择候选池已登记的目录行。

    此函数接收哈希，而不是 `CandidateSet`，因为只有 canonical 候选池才是集合：preview 候选池由其缩减运行
    生成的行构成，没有不可变对象可供传入。对所有成员都必须能在目录中查到描述的检查，两种模式都会执行。
    """
    members = list(members)
    table = study.backtests.table(include_preview=True).filter(
        pl.col("backtest_hash").is_in(members)
    )
    if table.height != len(members):
        raise ValueError("the backtest catalog does not describe every candidate")
    return table.select(
        "label",
        "family",
        "config_name",
        "checkpoint_kind",
        "checkpoint_value",
        "stage",
        "signal_method",
        "allocation_method",
        "risk_method",
        "sharpe",
        "max_drawdown",
        "num_trades",
        "avg_turnover",
        "complete",
        "training_hash",
        "prediction_hash",
        "backtest_hash",
    ).sort("sharpe", "backtest_hash", descending=[True, False])
