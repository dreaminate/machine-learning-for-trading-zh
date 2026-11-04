"""面向读者的美国公司特征研究流程。"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from case_studies.research import ModelRequest, OfficialPopulation, ResolvedModelRequest, Study
from case_studies.utils.registry import prediction_hash_from_parts
from utils.modeling import load_configs
from utils.paths import REPO_ROOT

CASE_STUDY = "us_firm_characteristics"
PREVIEW_DIR_NAME = ".preview"
PREDICTIVE_FAMILIES = ("linear", "gbm", "tabular_dl", "latent_factors")
# 模型需要、但模型家族声明未提供的运行参数。`setup.yaml` 将潜在因子家族放在 CUDA 上，这适用于三个神经网络成员；IPCA 是在面板上运行的交替最小二乘，没有 GPU 实现，因此会在受限数量的 CPU 工作进程上运行。
# 两个键都属于参与哈希的计算内容，而非附加在计算旁的来源记录，因此它们会决定结果。`08a_ipca` 读取同一映射，使这项声明只有一个来源。
MODEL_RUNTIME_OVERRIDES = {
    ("latent_factors", "ipca"): {"device": "cpu", "fold_workers": 4},
}


def open_study(*, execution_tier: str, workspace: str | Path | None = None) -> Study:
    """打开可写的标准或预览工作区，不更改已发布版本。

    在此处激活预览工作区，而不将这项责任留给各个请求；这样会话写入的所有内容都会进入隔离的预览根目录，而不是只有恰好带有该等级标记的结果才写入其中。
    """
    if execution_tier not in {"canonical", "preview"}:
        raise ValueError("execution_tier must be canonical or preview")
    output_root = os.environ.get("ML4T_OUTPUT_DIR") or workspace
    if output_root is None:
        raise ValueError("execution requires an explicit writable workspace")
    resolved_root = Path(output_root).expanduser()
    if not resolved_root.is_absolute():
        resolved_root = REPO_ROOT / resolved_root
    # 激活预览时会将 ML4T_OUTPUT_DIR 重写为预览根目录，因此若不作处理，在同一个内核中再次调用就会把预览根目录嵌套到另一个预览根目录下。
    if resolved_root.name == PREVIEW_DIR_NAME:
        resolved_root = resolved_root.parent
    study = Study.open(CASE_STUDY, workspace=resolved_root)
    study.activate(execution_tier)
    return study


def declared_labels() -> tuple[str, ...]:
    """按发布顺序返回完整的标签集合。"""
    setup_path = REPO_ROOT / "case_studies" / CASE_STUDY / "config" / "setup.yaml"
    setup = yaml.safe_load(setup_path.read_text())
    labels = setup["labels"]
    return (str(labels["primary"]), *(str(label) for label in labels.get("variants", [])))


def model_request_catalog(
    family: str,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """将已声明的模型总体作为 Polars 请求目录返回。"""
    selected_names = set(config_names) if config_names is not None else None
    rows = []
    for label in declared_labels() if labels is None else tuple(labels):
        for config in load_configs(CASE_STUDY, label, family):
            name = str(config["config_name"])
            if selected_names is None or name in selected_names:
                rows.append({"family": family, "label": label, "config_name": name})
    if not rows:
        raise ValueError(f"no declared requests for {family!r}")
    return pl.DataFrame(rows).unique(maintain_order=True)


def causal_estimand_labels(study: Study, labels: Iterable[str] | None = None) -> tuple[str, ...]:
    """返回 DML 估计器实际能够拟合其目标的已声明标签。

    干扰模型和结果模型都是回归器，因此分类标签会生成一个数值，虽然可以算出，却没有实际意义。此处根据每个标签自身声明的任务来划分，而不是维护一份名单，因此新增标签不会在无提示的情况下扩大或缩小估计目标集合。
    """
    requested = tuple(labels) if labels is not None else declared_labels()
    tasks = {label: study.labels.get(label).definition.task_type for label in requested}
    continuous = tuple(label for label, task in tasks.items() if task == "regression")
    excluded = tuple(label for label, task in tasks.items() if task != "regression")
    if not continuous:
        raise ValueError(f"no continuous label among {requested}; DML has no estimand to fit")
    if excluded:
        print(
            "Excluded from causal estimation, the target is not continuous: "
            + ", ".join(f"{label} ({tasks[label]})" for label in excluded)
        )
    return continuous


def causal_request_catalog(
    study: Study,
    *,
    labels: Iterable[str] | None = None,
    config_names: Iterable[str] | None = None,
) -> pl.DataFrame:
    """将已声明的 DML 估计目标作为 Polars 请求目录返回。"""
    selected_names = set(config_names) if config_names is not None else None
    rows = []
    for label in causal_estimand_labels(study, labels):
        for config in load_configs(CASE_STUDY, label, "causal_dml"):
            name = str(config["config_name"])
            if selected_names is None or name in selected_names:
                rows.append({"method": "dml", "label": label, "config_name": name})
    if not rows:
        raise ValueError("no declared causal requests")
    return pl.DataFrame(rows).unique(maintain_order=True)


def causal_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
):
    """为每个已声明的估计目标构造可见的因果请求。"""
    required = {"method", "label", "config_name"}
    missing = required - set(request_catalog.columns)
    if missing:
        raise ValueError(f"causal request catalog is missing {sorted(missing)}")
    return tuple(
        study.causal(
            **row,
            execution_tier=execution_tier,
            overrides=dict(overrides or {}),
            preview_reductions=dict(preview_reductions or {}),
        )
        for row in request_catalog.select("method", "label", "config_name").iter_rows(named=True)
    )


def model_requests(
    study: Study,
    request_catalog: pl.DataFrame,
    *,
    execution_tier: str,
    overrides: dict[str, Any] | None = None,
    preview_reductions: dict[str, Any] | None = None,
):
    """为已声明目录中的每一行构造可见请求。"""
    required = {"family", "label", "config_name"}
    missing = required - set(request_catalog.columns)
    if missing:
        raise ValueError(f"model request catalog is missing {sorted(missing)}")
    return tuple(
        study.model(
            **row,
            execution_tier=execution_tier,
            overrides={
                **MODEL_RUNTIME_OVERRIDES.get((row["family"], row["config_name"]), {}),
                **dict(overrides or {}),
            },
            preview_reductions=dict(preview_reductions or {}),
        )
        for row in request_catalog.select("family", "label", "config_name").iter_rows(named=True)
    )


def resolved_request_table(requests: Iterable[Any]) -> pl.DataFrame:
    """解析请求，并在执行前公开其完整身份。"""
    rows = []
    for request in requests:
        resolved = request.resolve() if isinstance(request, ModelRequest) else request
        if not isinstance(resolved, ResolvedModelRequest):
            raise TypeError("expected model requests or resolved model requests")
        computation = resolved.spec["computation"]
        runtime = computation.get("runtime") or {}
        rows.append(
            {
                "family": resolved.family,
                "label": resolved.spec["label"],
                "config_name": resolved.spec["config_name"],
                "training_hash": resolved.identity,
                "checkpoints": len(computation["checkpoint_schedule"]),
                "device": runtime.get("device"),
                "fold_workers": runtime.get("fold_workers"),
                "execution_tier": resolved.spec["execution_tier"],
            }
        )
    return pl.DataFrame(rows)


def expected_prediction_hashes(requests: Iterable[Any]) -> tuple[str, ...]:
    """将每个请求和检查点映射为对应的验证集预测身份。"""
    hashes = []
    for request in requests:
        resolved = request.resolve() if isinstance(request, ModelRequest) else request
        if not isinstance(resolved, ResolvedModelRequest):
            raise TypeError("expected model requests or resolved model requests")
        for checkpoint in resolved.spec["computation"]["checkpoint_schedule"]:
            hashes.append(
                prediction_hash_from_parts(
                    resolved.identity,
                    checkpoint["value"],
                    "validation",
                    checkpoint_kind=checkpoint["kind"],
                    identity_version=resolved.spec["identity_version"],
                )
            )
    if len(hashes) != len(set(hashes)):
        raise ValueError("declared request population contains duplicate prediction identities")
    return tuple(hashes)


def snapshot_model_population(
    study: Study, *, name: str, supersedes: str | None = None
) -> OfficialPopulation:
    """在模型执行前冻结完整的标准预测总体。

    ``supersedes`` 指明本次运行要替代的 ``name`` 版本。总体是预测身份的集合，因此只要训练身份发生变化，同一名称下的成员列表就会不同；若未说明它将替代哪个快照，``OfficialPopulation.create`` 就会拒绝写入。
    """
    requests = tuple(
        request
        for family in PREDICTIVE_FAMILIES
        for request in model_requests(
            study,
            model_request_catalog(family),
            execution_tier="canonical",
        )
    )
    return OfficialPopulation.create(
        study,
        name=name,
        member_kind="prediction",
        members=expected_prediction_hashes(requests),
        supersedes=supersedes,
    )


def completed_prediction_rows(study: Study, prediction_hashes: Iterable[str]) -> pl.DataFrame:
    """返回已执行请求总体的完整当前行。"""
    hashes = tuple(prediction_hashes)
    rows = study.predictions.table(include_preview=True).filter(
        pl.col("prediction_hash").is_in(hashes)
    )
    if rows.height != len(hashes) or rows.filter(~pl.col("complete")).height:
        raise RuntimeError("execution did not publish every complete declared checkpoint")
    return rows.sort("family", "label", "config_name", "checkpoint_value")
