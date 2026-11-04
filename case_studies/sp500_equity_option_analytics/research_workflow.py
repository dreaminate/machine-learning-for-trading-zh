"""标普 500 股票与期权分析的模型工作流辅助函数。

**本案例研究没有任何 notebook 导入此模块。**模型 notebook 直接调用
``case_studies.research``；潜在因子 notebook 则通过
``case_studies.utils.latent_factors.case_study``；唯一的导入方是
``tests/test_sp500_equity_option_analytics_research.py``。保留该模块，是因为它封装的结构——每个案例研究各有一处同时解析标签集合、模型菜单和总体名称——
正是 ``cme_futures`` 为其 notebook 接入的结构；本案例研究要么也沿用这种结构，要么就移除该模块。在此决定作出之前，这里不会声称
notebook 会使用这条路径。
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.research import (
    ExecutionTier,
    ModelExecution,
    OfficialPopulation,
    ResolvedModelRequest,
    Study,
    run_models,
)
from case_studies.research import configured_model_menu as _configured_model_menu
from case_studies.research import (
    require_declared_menu_coverage as _require_declared_menu_coverage,
)
from case_studies.utils.registry import prediction_hash_from_parts
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "sp500_equity_option_analytics"


def published_labels() -> tuple[str, ...]:
    """返回主要标签，后接已配置的变体。"""
    setup = yaml.safe_load(
        (REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml").read_text()
    )
    labels = setup["labels"]
    return (str(labels["primary"]), *(str(label) for label in labels.get("variants", [])))


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    """打开 canonical 重新生成、在 workspace 中执行 canonical 流程，或为读者提供预览。

    canonical 分支此前完全没有读取 ``workspace``，因此传入该路径的 canonical 运行会从那里读取，却静默写入已发布的案例目录。参见
    ``sp500_options`` 中的同一修正；在那里一次演练运行曾在已发布存储中登记 60 行。
    """
    tier = ExecutionTier(execution_tier)
    if tier is ExecutionTier.CANONICAL:
        if workspace is None:
            return Study.regenerate(CASE_STUDY)
        return Study.open(CASE_STUDY, workspace=Path(workspace).expanduser().resolve())
    if workspace is None:
        raise ValueError("preview execution requires an explicit workspace")
    return Study.open(
        CASE_STUDY,
        workspace=Path(workspace).expanduser().resolve(),
    )


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """返回一个 notebook 所请求的所有已配置标签和模型。

    有意让两个选择参数对空集合采取不同的处理方式。
    本案例研究的模型 notebook 会在参数单元格中保留 `LABELS = []`，表示使用所有已发布标签，并通过 `LABELS or None` 将其转换后再调用
    ``load_model_configs``，因此在此将空列表扩展为全部标签与该约定一致。
    ``config_names`` 是 notebook 代码中的字面量，而不是供读者设置的参数，因此空列表不能沿用相同约定；遇到这种情况会拒绝，而不是静默扩展为整个菜单。

    这是本案例研究自己的约定，不是整个代码库的通用约定：只有 `cme_futures` 和
    `crypto_perps_funding` 这两个同类案例包含此函数；两者都声明
    `labels: Iterable[str] = ALL_LABELS`，并不将空值视作全部标签。
    """
    selected_labels = tuple(labels or published_labels())
    unknown = sorted(set(selected_labels) - set(published_labels()))
    if unknown:
        raise ValueError(f"unknown labels: {unknown}")
    selected_names = set(config_names) if config_names is not None else None
    if selected_names is not None and not selected_names:
        raise ValueError(
            "config_names is empty; omit it to request every declared configuration. "
            "An empty labels list does mean every published label - see the docstring."
        )
    rows = []
    declared_names: set[str] = set()
    declaring_labels = []
    case_dir = REPO_ROOT / "case_studies" / CASE_STUDY
    for label in selected_labels:
        menu = yaml.safe_load((case_dir / "config" / "training" / f"{label}.yaml").read_text())
        if not menu.get(family):
            continue
        declaring_labels.append(label)
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            declared_names.add(name)
            if selected_names is None or name in selected_names:
                rows.append({"family": family, "label": label, "config_name": name})
    # 该结果为空有两种实际可达的原因，且每种情况各有其对应原因：没有任何所选标签声明该模型系列；或者其中一些标签声明了它，但调用方指定的配置没有任何一个这类标签声明。
    # 若将一种情况报告成另一种，读者就会被引向错误之处——该函数的第一个版本将配置名称写错归咎于模型系列，而修复版本又将标签未声明该模型系列归咎于配置。
    # 若某个标签的菜单列出的是其他模型系列，就跳过该标签而不是拒绝；这使潜在因子 notebook 可以传入所有已发布标签。
    if not declaring_labels:
        raise ValueError(f"no declared requests for {family!r}")
    if selected_names is not None:
        missing = sorted(selected_names - declared_names)
        if missing:
            raise ValueError(
                f"requested configurations are not declared for {family!r} on "
                f"{declaring_labels}: {missing}"
            )
    if not rows:
        # 当 load_configs 在空菜单项上抛错、而不是返回空菜单时，此处不可达。保留它作为一致性检查，并明确说明对应原因。
        raise ValueError(
            f"{family!r} is declared for {declaring_labels} but resolved no configurations"
        )
    return pl.DataFrame(rows).unique(maintain_order=True)


def configured_model_menu() -> pl.DataFrame:
    """返回已发布的 YAML 菜单在每个标签下声明的所有预测模型。

    此处是共享实现的轻量封装；该实现适用于各案例研究，并由每个模型分析 notebook 使用；参见
    `case_studies.research.configured_model_menu`.
    """
    return _configured_model_menu(CASE_STUDY)


def require_declared_menu_coverage(
    catalog: pl.DataFrame,
    *,
    unfitted: dict[tuple[str, str], str],
) -> pl.DataFrame:
    """若总体未覆盖每个标签所声明的全部模型，则失败。

    此处是 `case_studies.research.require_declared_menu_coverage` 的轻量封装；该共享实现维护这项约定及其测试。
    保留此封装，使本案例研究的 notebook 在导入时只需指定一次案例研究，而不用在每次调用时重复指定。
    """
    return _require_declared_menu_coverage(catalog, case_study=CASE_STUDY, unfitted=unfitted)


def resolve_model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
) -> tuple[ResolvedModelRequest, ...]:
    """通过共享的模型系列边界解析可见目录行。"""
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
        for row in request_catalog.select("family", "label", "config_name").iter_rows(named=True)
    )


def require_complete_canonical_requests(
    request_catalog: pl.DataFrame,
    *,
    family: str,
    execution_tier: str,
    config_names: Iterable[str] | None = None,
) -> None:
    """canonical 执行时，拒绝不完整的已声明请求集。"""
    if ExecutionTier(execution_tier) is ExecutionTier.PREVIEW:
        return
    complete = model_request_catalog(family, config_names=config_names)
    identity = ["family", "label", "config_name"]
    requested_rows = set(request_catalog.select(identity).iter_rows())
    complete_rows = set(complete.select(identity).iter_rows())
    if requested_rows != complete_rows:
        missing = sorted(complete_rows - requested_rows)
        extra = sorted(requested_rows - complete_rows)
        raise ValueError(
            "canonical execution requires the complete declared request surface: "
            f"missing={missing}, extra={extra}"
        )


def expected_prediction_hashes(
    resolved_requests: Iterable[ResolvedModelRequest],
) -> tuple[str, ...]:
    """将已解析的检查点总体映射为不可变的预测标识。"""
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
    if not hashes or len(hashes) != len(set(hashes)):
        raise ValueError("resolved requests produced an empty or duplicate prediction population")
    return tuple(hashes)


def resolved_model_plan(requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    """展示每个已解析请求对应的数据、折、检查点和资格信息。"""
    rows = []
    for request in requests:
        computation = request.spec.get("computation", request.spec)
        expected = request._context.expected_keys
        fold = next((column for column in ("fold", "fold_id") if column in expected.columns), None)
        if fold is None or "symbol" not in expected.columns:
            raise ValueError("resolved prediction eligibility lacks symbol or fold identity")
        timestamps = expected.get_column("timestamp")
        rows.append(
            {
                "family": request.family,
                "label": request.spec["label"],
                "config_name": request.spec["config_name"],
                "features": len(computation.get("feature_names") or []),
                "eligible_symbols": expected.get_column("symbol").n_unique(),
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


def run_model_population(
    study: Study,
    requests: Iterable[ResolvedModelRequest],
    *,
    population_name: str,
    supersedes: str | None = None,
) -> tuple[ModelExecution, OfficialPopulation | None]:
    """在拟合前为 canonical 总体创建快照，并随后要求精确完成。

    ``supersedes`` 指定本次运行要取代的 ``population_name`` 代际。总体由预测标识组成，因此只要训练标识发生变化，同名总体下的成员列表就会不同；
    若未告知 ``OfficialPopulation.create`` 要替换哪个快照，它会拒绝写入。仅适用于 canonical 层级。
    """
    resolved = tuple(requests)
    if not resolved:
        raise ValueError("model population requires at least one resolved request")
    tiers = {ExecutionTier(request.spec["execution_tier"]) for request in resolved}
    if len(tiers) != 1:
        raise ValueError("one model population cannot mix canonical and preview requests")
    tier = tiers.pop()
    expected = expected_prediction_hashes(resolved)
    population = None
    if tier is ExecutionTier.CANONICAL:
        population = OfficialPopulation.create(
            study,
            name=population_name,
            member_kind="prediction",
            members=expected,
            supersedes=supersedes,
        )

    execution = run_models(study, requests=resolved)
    actual = tuple(prediction.hash for run in execution.runs for prediction in run.predictions)
    if len(actual) != len(expected) or set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise RuntimeError(f"model population mismatch: missing={missing}, extra={extra}")
    if execution.catalog_rows.height != len(expected):
        raise RuntimeError("model execution did not return every checkpoint catalog row")
    if execution.catalog_rows.filter(~pl.col("complete")).height:
        raise RuntimeError("model execution returned incomplete prediction rows")
    if population is not None:
        population.require_complete()
    return execution, population
