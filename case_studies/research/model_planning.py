from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import polars as pl
import yaml

from case_studies.utils.registry.specs import (
    canonical_json,
    prediction_hash_from_parts,
    training_hash_from_spec,
)
from utils.paths import get_case_study_dir

from .adapters import get_adapter, registered_adapters
from .contracts import ExecutionTier
from .models import ModelRequest

if TYPE_CHECKING:
    from .execution import ModelExecution
    from .population import OfficialPopulation
    from .workspace import Study


@dataclass(frozen=True)
class PlannedModel:
    family: str
    label: str
    config_name: str
    training_hash: str
    checkpoint_kind: str
    checkpoint_value: int | None
    prediction_hash: str
    spec_json: str


@dataclass(frozen=True)
class _FamilyPlan:
    family: str
    indexes: tuple[int, ...]
    payload: Any


@dataclass(frozen=True)
class ModelPlan:
    study: Study
    requests: tuple[ModelRequest, ...]
    members: tuple[PlannedModel, ...]
    execution_tier: ExecutionTier
    _family_plans: tuple[_FamilyPlan, ...] = field(repr=False)

    @property
    def expected_training_hashes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(member.training_hash for member in self.members))

    @property
    def expected_prediction_hashes(self) -> tuple[str, ...]:
        return tuple(member.prediction_hash for member in self.members)

    def create_population(
        self,
        *,
        name: str,
        supersedes: str | None = None,
    ) -> OfficialPopulation:
        """在执行前持久化完整的规范检查点总体。"""
        from .population import OfficialPopulation

        if self.execution_tier is not ExecutionTier.CANONICAL:
            raise ValueError("preview model plans cannot create an official population")
        return OfficialPopulation.create(
            self.study,
            name=name,
            member_kind="prediction",
            members=self.expected_prediction_hashes,
            supersedes=supersedes,
        )

    def run(self) -> ModelExecution:
        from .execution import ModelExecution

        ordered_runs: list[Any | None] = [None] * len(self.requests)
        failures = []
        for family_plan in self._family_plans:
            module = get_adapter("model", family_plan.family)
            batch_runner = getattr(module, "run_model_plan", None)
            if callable(batch_runner):
                try:
                    runs = tuple(batch_runner(self.study, family_plan.payload))
                except Exception as error:
                    failures.append(error)
                    continue
            else:
                completed = []
                for request in family_plan.payload:
                    try:
                        completed.append(request.run())
                    except Exception as error:
                        failures.append(error)
                        completed.append(None)
                runs = tuple(completed)
            if len(runs) != len(family_plan.indexes):
                raise RuntimeError(
                    f"{family_plan.family!r} planned runner returned {len(runs)} results for "
                    f"{len(family_plan.indexes)} requests"
                )
            for index, run in zip(family_plan.indexes, runs, strict=True):
                if run is not None:
                    ordered_runs[index] = run
        if failures:
            raise failures[0]
        if any(run is None for run in ordered_runs):
            raise RuntimeError("planned model execution did not produce every result")
        runs = tuple(run for run in ordered_runs if run is not None)
        actual_predictions = tuple(
            prediction.hash for run in runs for prediction in run.predictions
        )
        actual_training = tuple(run.training.hash for run in runs)
        if actual_training != self.expected_training_hashes:
            raise RuntimeError("model execution changed its planned training population")
        if actual_predictions != self.expected_prediction_hashes:
            raise RuntimeError("model execution changed its planned checkpoint population")
        catalog_rows = self.study.predictions.table(include_preview=True).filter(
            pl.col("prediction_hash").is_in(actual_predictions)
        )
        diagnostics = tuple(
            {"status": "completed", "training_hash": run.training.hash, **run.diagnostics}
            for run in runs
        )
        return ModelExecution(runs, catalog_rows, diagnostics)


def _planned_members(spec: dict[str, Any]) -> tuple[PlannedModel, ...]:
    computation = spec.get("computation", spec)
    schedule = computation.get("checkpoint_schedule")
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("resolved model request has no checkpoint schedule")
    training_hash = training_hash_from_spec(spec)
    spec_json = canonical_json(spec)
    members = []
    for checkpoint in schedule:
        kind = checkpoint.get("kind")
        value = checkpoint.get("value")
        if not isinstance(kind, str) or not kind:
            raise ValueError("resolved model checkpoint has no kind")
        if value is not None and not isinstance(value, int):
            raise TypeError("resolved model checkpoint value must be an integer or null")
        members.append(
            PlannedModel(
                family=str(spec["family"]),
                label=str(spec["label"]),
                config_name=str(spec["config_name"]),
                training_hash=training_hash,
                checkpoint_kind=kind,
                checkpoint_value=value,
                prediction_hash=prediction_hash_from_parts(
                    training_hash,
                    value,
                    "validation",
                    checkpoint_kind=kind,
                    identity_version=spec["identity_version"],
                ),
                spec_json=spec_json,
            )
        )
    return tuple(members)


def plan_models(
    study: Study, *, requests: tuple[ModelRequest, ...] | list[ModelRequest]
) -> ModelPlan:
    """解析全部训练身份和检查点身份，不拟合模型。"""
    submitted = tuple(requests)
    if not submitted:
        raise ValueError("plan_models requires at least one request")
    if any(not isinstance(request, ModelRequest) for request in submitted):
        raise TypeError("plan_models requires unresolved ModelRequest objects")
    if any(request.study != study for request in submitted):
        raise ValueError("model request belongs to another study")
    tiers = {request.execution_tier for request in submitted}
    if len(tiers) != 1:
        raise ValueError("one model plan cannot mix canonical and preview requests")

    ordered_specs: list[dict[str, Any] | None] = [None] * len(submitted)
    family_plans = []
    grouped: dict[str, list[tuple[int, ModelRequest]]] = {}
    for index, request in enumerate(submitted):
        grouped.setdefault(request.family, []).append((index, request))
    for family, indexed_requests in grouped.items():
        module = get_adapter("model", family)
        batch_planner = getattr(module, "plan_model_requests", None)
        if callable(batch_planner):
            planned = batch_planner(
                study,
                [request.as_dict() for _, request in indexed_requests],
            )
            if not isinstance(planned, tuple) or len(planned) != 2:
                raise TypeError(f"{family!r} planner must return specifications and a payload")
            specs = tuple(planned[0])
            payload = planned[1]
        else:
            resolved = tuple(request.resolve() for _, request in indexed_requests)
            specs = tuple(request.spec for request in resolved)
            payload = resolved
        if len(specs) != len(indexed_requests):
            raise ValueError(
                f"{family!r} planner returned {len(specs)} specifications for "
                f"{len(indexed_requests)} requests"
            )
        for (index, request), spec in zip(indexed_requests, specs, strict=True):
            if spec.get("family") != request.family or spec.get("label") != request.label:
                raise ValueError("family planner changed the requested family or label")
            if spec.get("execution_tier") != request.execution_tier.value:
                raise ValueError("family planner changed the execution tier")
            ordered_specs[index] = spec
        family_plans.append(
            _FamilyPlan(
                family,
                tuple(index for index, _ in indexed_requests),
                payload,
            )
        )
    if any(spec is None for spec in ordered_specs):
        raise RuntimeError("model planning did not resolve every request")

    members = tuple(
        member for spec in ordered_specs if spec is not None for member in _planned_members(spec)
    )
    training_hashes = [member.training_hash for member in members]
    expected_training_count = len(submitted)
    if len(set(training_hashes)) != expected_training_count:
        raise ValueError("model plan contains duplicate training identities")
    prediction_hashes = [member.prediction_hash for member in members]
    if len(set(prediction_hashes)) != len(prediction_hashes):
        raise ValueError("model plan contains duplicate checkpoint identities")
    return ModelPlan(study, submitted, members, tiers.pop(), tuple(family_plans))


def configured_model_menu(case_study: str, *, labels: Iterable[str] | None = None) -> pl.DataFrame:
    """返回案例研究已发布的 YAML 菜单中声明的所有预测模型。

    每个 ``(family, label, config_name)`` 对应一行。若共享模型适配器能够按名称识别某个模型族，该模型族就计为
    预测模型。因此，像 ``causal_dml`` 这样的已声明条目会按此规则排除，而不是依靠一份会随着适配器增加而过时的
    手工维护列表。

    若某标签的菜单未列出某个模型族，则跳过该标签，而不是拒绝它：大多数案例研究只在分类标签上声明 linear 和 gbm，
    其他模型族则只在收益标签上声明。
    """
    from utils.artifact_specs import load_setup_config
    from utils.modeling import load_configs

    setup = load_setup_config(case_study)
    declared = setup.get("labels") or {}
    primary = declared.get("primary")
    if not primary:
        # 对无法解析的路径，load_setup_config 会返回 {}；这通常是因为 ML4T_OUTPUT_DIR 重定向从未初始化。
        # 若将其转成字符串，str(None) 会成为字面标签 "None"，从而把无法读取的配置报告为未声明任何模型的案例研究。
        raise ValueError(f"{case_study}: setup.yaml declares no primary label, or was unreadable")
    published = (str(primary), *(str(v) for v in declared.get("variants") or []))
    selected = tuple(labels) if labels is not None else published
    unknown = sorted(set(selected) - set(published))
    if unknown:
        raise ValueError(f"{case_study}: unknown labels {unknown}")

    predictive = {binding.name for binding in registered_adapters("model")}
    case_dir = get_case_study_dir(case_study)
    rows = []
    for label in selected:
        menu_path = case_dir / "config" / "training" / f"{label}.yaml"
        if not menu_path.is_file():
            # 已发布标签缺少菜单文件表示配置有误，并不表示该标签没有声明任何模型；只有菜单未列出的模型族才会跳过。
            raise ValueError(f"{case_study}: {label} is published but has no {menu_path.name}")
        menu = yaml.safe_load(menu_path.read_text()) or {}
        for family in menu:
            if family not in predictive or not menu.get(family):
                continue
            for config in load_configs(case_study, label, family):
                rows.append(
                    {
                        "family": family,
                        "label": label,
                        "config_name": str(config["config_name"]),
                    }
                )
    if not rows:
        raise ValueError(f"{case_study}: no predictive model is declared for {list(selected)}")
    menu_frame = pl.DataFrame(rows)
    # 在这里去重会掩盖菜单重复列出同一配置的问题，调用方之后也看不到重复项：传到测试的表格已被折叠，
    # 因此在那里检查重复项的断言永远不会失败。重复条目属于配置缺陷：同一模型被列出两次，会让读者误以为网格
    # 比实际更大。因此，应在仍能看到重复项的位置拒绝该配置，而不是将其平滑处理掉。
    duplicates = (
        menu_frame.group_by("family", "label", "config_name")
        .len()
        .filter(pl.col("len") > 1)
        .sort("family", "label", "config_name")
    )
    if duplicates.height:
        listed = ", ".join(
            f"{row['family']}/{row['label']}/{row['config_name']} x{row['len']}"
            for row in duplicates.iter_rows(named=True)
        )
        raise ValueError(f"{case_study}: training menus declare a model more than once: {listed}")
    return menu_frame


def require_declared_menu_coverage(
    produced: pl.DataFrame,
    *,
    case_study: str,
    unfitted: dict[tuple[str, str], str] | None = None,
) -> pl.DataFrame:
    """若某个总体未覆盖每个标签所声明的全部模型，则报错。

    只比较数量，会让行数正确但标签错误的总体通过检查；单标签计划只要菜单长度相同，就可能蒙混过关。因此，
    此处比较 ``(family, label, config_name)``，并指出缺少的条目。

    每个 Notebook 自己的完整性检查只针对它请求的配置，因此看不到任何 Notebook 都没有请求的成员。此检查能够
    发现这类遗漏，应放在模型族重新汇总的模型分析环节，而不是某个执行 Notebook 中。

    ``unfitted`` 将案例研究声明但没有任何 Notebook 拟合的 ``(family, config_name)`` 映射到原因。它适用于声明了
    该模型的每个标签，无需逐个列出三元组。若某项排除条目没有匹配任何内容，就会报错：过期的排除项会在它描述的
    缺口消失后继续存在，并掩盖下一个缺口。

    返回被排除的行及其原因，以便 Notebook 显示它有意缺少哪些内容，而不是让读者只能相信并无遗漏。
    """
    identity = ["family", "label", "config_name"]
    missing_columns = set(identity) - set(produced.columns)
    if missing_columns:
        raise ValueError(f"produced population is missing {sorted(missing_columns)}")

    entries = dict(unfitted or {})
    declared = configured_model_menu(case_study)
    keys = pl.DataFrame(
        {
            "family": [family for family, _ in entries],
            "config_name": [config for _, config in entries],
            "reason": list(entries.values()),
        },
        schema={"family": pl.String, "config_name": pl.String, "reason": pl.String},
    )
    excluded = declared.join(keys, on=["family", "config_name"], how="inner")
    stale = sorted(set(entries) - set(excluded.select("family", "config_name").iter_rows()))
    if stale:
        raise ValueError(
            f"{case_study}: declared-but-unfitted entries match no configured model: {stale}"
        )

    declared_rows = set(declared.select(identity).iter_rows())
    excluded_rows = set(excluded.select(identity).iter_rows())
    produced_rows = set(produced.select(identity).unique().iter_rows())
    absent = sorted(declared_rows - produced_rows - excluded_rows)
    if absent:
        raise RuntimeError(
            f"{case_study}: the population omits declared models that nothing excludes: {absent}"
        )
    undeclared = sorted(produced_rows - declared_rows)
    if undeclared:
        raise RuntimeError(
            f"{case_study}: the population holds models no menu declares: {undeclared}"
        )
    return excluded.sort(identity)
