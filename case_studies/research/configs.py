"""以可见目录呈现已声明的模型总体。

案例研究通过训练菜单 ``config/training/<label>.yaml`` 声明要拟合的模型。本模块将这些菜单转换为 Polars 表，
让 Notebook 可以直接*展示*即将拟合的总体，而不是用文字描述；模型请求也由读者刚看过的同一张表构建。

在此模块建立之前，有三个案例研究各自编写了一个私有副本，后来这些副本出现了偏差：其中两个在配置名称拼错时
会悄悄缩小总体。因此，这里的筛选采用严格匹配。
"""

from __future__ import annotations

import json
from collections.abc import Iterable

import polars as pl
import yaml

from case_studies.utils.registry.specs import training_hash_from_spec
from utils.modeling import load_configs

from .contracts import ExecutionTier
from .model_planning import ModelPlan
from .models import ModelRequest, ResolvedModelRequest
from .workspace import Study

CATALOG_COLUMNS = ("family", "label", "config_name", "model_class", "params")
REQUEST_COLUMNS = ("family", "label", "config_name")


def _format_params(params: dict | None) -> str:
    if not params:
        return "defaults"
    return ", ".join(f"{key}={value}" for key, value in params.items())


def _setup_labels(study: Study) -> dict:
    setup_path = study.root / "config" / "setup.yaml"
    return (yaml.safe_load(setup_path.read_text()) or {}).get("labels") or {}


def primary_label(study: Study) -> str:
    """返回案例研究根据 ``config/setup.yaml`` 声明的交易标签。

    对所有已声明标签进行拟合的 Notebook，需要一个标签来确定比较顺序；主标签就是策略章节交易所用的期限。
    在此处读取该值，而不让每个 Notebook 分别解析 ``setup.yaml``，可以确保所有调用得到相同答案。
    """
    name = _setup_labels(study).get("primary")
    if not name:
        raise ValueError(f"{study.case_study} declares no labels.primary in setup.yaml")
    return str(name)


def sweep_labels(study: Study) -> tuple[str, ...]:
    """返回 sweep 拟合的标签，顺序为 ``labels.primary``，然后是 ``labels.variants``。"""
    labels = _setup_labels(study)
    primary = labels.get("primary")
    if not primary:
        raise ValueError(f"{study.case_study} declares no labels.primary in setup.yaml")
    ordered = [str(primary)]
    ordered += [str(name) for name in (labels.get("variants") or []) if str(name) != primary]
    return tuple(ordered)


def declared_labels(study: Study, family: str) -> tuple[str, ...]:
    """按训练菜单文件中的顺序，返回 sweep 标签中声明了 ``family`` 的那些标签。

    两个文件都参与定义，但含义不同。``config/setup.yaml`` 声明 sweep 要拟合哪些标签；训练菜单声明每个标签要拟合
    *什么*。如果只读取菜单目录，就会混淆二者：``sp500_options`` 保留了四个固定期限标签的完整菜单；
    这些标签由 ``02_labels`` 写入，供 ``03_financial_features``、``05_evaluation`` 和 ``90_ic_diagnostic`` 读取；
    但 ``setup.yaml`` 已在 2026-05-17 将这四个标签从 sweep 中移除。若 Notebook 对所有已声明标签进行拟合，
    就会拟合 140 个线性配置而非 28 个，并把四个 sweep 外标签的预测发布到 ``12_backtest`` 所选用的总体中。

    其他八个案例研究声明的标签与菜单中的标签完全一致，因此其成员不变。顺序仍采用菜单文件中的顺序，而不是
    改为 ``setup.yaml`` 顺序：总体哈希按有序成员列表计算，重新排序会使每个已发布总体都获得新身份，并使下一次运行
    必须声明 ``supersedes``。若某个 sweep 标签的菜单未声明 ``family``，则跳过而不报错，因为并非每个标签都声明
    了每个模型族。
    """
    menu_dir = study.root / "config" / "training"
    if not menu_dir.is_dir():
        raise FileNotFoundError(f"{study.case_study} has no training menus: {menu_dir}")
    in_sweep = set(sweep_labels(study))
    labels = []
    for path in sorted(menu_dir.glob("*.yaml")):
        if path.stem not in in_sweep:
            continue
        menu = yaml.safe_load(path.read_text()) or {}
        if menu.get(family):
            labels.append(path.stem)
    if not labels:
        raise ValueError(f"no sweep label of {study.case_study} declares {family!r} in {menu_dir}")
    return tuple(labels)


def narrows_declared_catalog(study: Study, family: str, configs: pl.DataFrame) -> bool:
    """判断 ``configs`` 是否少于 ``family`` 完整声明目录中的配置。

    缩小成员集合的运行声明的是不同于规范总体的另一个总体，必须使用自己的名称发布。仅比较行数并不足够：
    ``sp500_options`` 保留的四个 sweep 外菜单，恰好与规范菜单包含相同数量的配置：28 个线性配置和 15 个 GBM 配置。
    因此，``LABELS=["fwd_ret_5d"]`` 虽然数量相同，成员集合却完全不同。比较对象应为 ``(label, config_name)`` 对。
    """
    declared = load_model_configs(study, family)
    return set(zip(configs["label"], configs["config_name"], strict=True)) != set(
        zip(declared["label"], declared["config_name"], strict=True)
    )


def load_model_configs(
    study: Study,
    family: str,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """以可见的 Polars 行返回 ``study`` 中已声明的 ``family`` 总体。

    ``labels`` 默认包含训练菜单中声明了该模型族的所有标签，因此总体跟随菜单变化，无需维护一个必须同步更新的常量。

    ``config_names`` 用于选择子集；若请求的标签未声明其中任何名称，就会报错。配置名称拼错时必须失败，
    而不能悄悄拟合一个更小的总体。
    """
    requested = tuple(labels) if labels is not None else declared_labels(study, family)
    selected = set(config_names) if config_names is not None else None

    rows: list[dict] = []
    declared: set[str] = set()
    for label in requested:
        for config in load_configs(study.case_study, label, family, case_dir=study.root):
            name = str(config["config_name"])
            declared.add(name)
            if selected is not None and name not in selected:
                continue
            rows.append(
                {
                    "family": family,
                    "label": label,
                    "config_name": name,
                    "model_class": str(config.get("model_class", "")),
                    "params": _format_params(config.get("params")),
                }
            )

    if selected is not None:
        unknown = sorted(selected - declared)
        if unknown:
            raise ValueError(
                f"{family!r} configurations not declared by labels {list(requested)}: {unknown}"
            )
    if not rows:
        raise ValueError(f"no declared {family!r} requests for labels {list(requested)}")
    return pl.DataFrame(rows).unique(subset=REQUEST_COLUMNS, maintain_order=True)


def model_requests(
    study: Study,
    catalog: pl.DataFrame,
    *,
    execution_tier: str | ExecutionTier = ExecutionTier.CANONICAL,
    overrides: dict | None = None,
    preview_reductions: dict | None = None,
    notebook: str | None = None,
) -> tuple[ModelRequest, ...]:
    """为目录中的每一行构建一个尚未解析的请求。

    只有身份列会传入请求；展示列供读者查看。

    ``notebook`` 是提交这些请求的 Notebook 文件名主干，并记录在 ``runtime_provenance["notebook_path"]`` 中，
    让已登记的行能够指出由哪个 Notebook 生成。它属于溯源信息而非身份信息，因此传入它不会改变任何哈希。

    :meth:`ModelRequest.from_request` 会将其默认设为 ``study.entry_point``，因为这两个字段回答的是同一个问题：
    前者填入 ``training_runs.entry_point``，此处则填入 ``notebook_path``。同时传入两个字段的 Notebook 会把同一
    字符串重复传两次。显式传入 ``notebook=`` 时仍以它为准；若 study 没有入口点，就不记录任何内容，因为错误的
    Notebook 名称比缺失名称更糟。
    """
    missing = set(REQUEST_COLUMNS) - set(catalog.columns)
    if missing:
        raise ValueError(f"model catalog is missing {sorted(missing)}")
    tier = ExecutionTier(execution_tier)
    return tuple(
        study.model(
            **row,
            execution_tier=tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
            notebook=notebook,
        )
        for row in catalog.select(*REQUEST_COLUMNS).iter_rows(named=True)
    )


def planned_model_plan(plan: ModelPlan) -> pl.DataFrame:
    """展示每个规划请求将要计算什么，而不持有这些计算所依据的数据。

    这是供 Notebook 规划而非解析时使用的 :func:`resolved_model_plan`。大型面板必须采用此方式：解析每个请求以构建
    表格，会同时持有每个配置准备好的折。此处所有信息都从规划规格中读取，因此每个配置只需解析一次 JSON。

    唯一差别是此表没有 ``eligible_entities`` 列。实体数量需要读取资格键本身，而规划路径正是为了避免占用这部分内存。
    检查该列的目的，是发现请求悄悄缩小了总体；这项检查由 ``eligible_rows`` 和资格摘要承担，二者会随总体变化而变化。
    """
    rows = []
    for spec_json in dict.fromkeys(member.spec_json for member in plan.members):
        spec = json.loads(spec_json)
        computation = spec.get("computation", spec)
        expected = computation["expected_prediction_keys"]
        folds = computation["cv"]["folds"]
        rows.append(
            {
                "family": spec["family"],
                "label": spec["label"],
                "config_name": spec.get("config_name"),
                "task": (computation.get("task") or {}).get("type", "regression"),
                "feature_count": len(computation.get("feature_names") or []),
                "eligible_rows": expected["n_rows"],
                "folds": expected["n_folds"],
                "validation_start": min(fold["val_start"] for fold in folds),
                "validation_end": max(fold["val_end"] for fold in folds),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": spec["execution_tier"],
                "training_hash": training_hash_from_spec(spec),
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")


def resolved_model_plan(resolved_requests: Iterable[ResolvedModelRequest]) -> pl.DataFrame:
    """在实际计算之前，展示每个已解析请求将计算的内容。

    已声明目录列出请求了哪些模型；此处则展示每个模型最终对应的数据、折、检查点和验证窗。若某个请求悄悄缩小了
    总体或折的范围，只能在此处看到。
    """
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
                "eligible_dates": timestamps.n_unique(),
                "folds": expected.get_column(fold).n_unique(),
                "validation_start": timestamps.min(),
                "validation_end": timestamps.max(),
                "checkpoints": len(computation["checkpoint_schedule"]),
                "execution_tier": request.spec["execution_tier"],
                "training_hash": request.identity,
            }
        )
    return pl.DataFrame(rows).sort("label", "family", "config_name")
