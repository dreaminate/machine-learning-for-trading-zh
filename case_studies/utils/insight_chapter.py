"""第 11–15 章洞察笔记本使用的跨案例研究汇总工具。

在 `model_analysis` 各案例研究辅助函数外增加轻量的“跨 N 个案例研究汇总”层，并提供洞察章节所需的绘图函数。

这些章节对 9 个案例研究提出同一个问题：哪个配置排名第一，它在各折上的表现如何？因此流程始终是*先选择一次，再据此推导*——
`collect_rank1_per_cs` 为每个案例研究选出获胜配置，其他所有分析都使用该数据帧，而不自行重新选择，避免得出不同答案。

选择时只比较可比结果。一个配置在 3 折上评估，另一个在 6 折上评估，二者的 IC 不可直接比较。因此，候选项必须先限制为覆盖所有声明折、且
评估天数相同的配置；随后才选择日频汇总 IC 最高者。

Usage::

    from case_studies.utils.insight_chapter import (
        collect_rank1_per_cs,
        collect_fold_ic_per_cs,
        plot_cross_cs_forest,
    )
    from case_studies.utils.analytics import CASE_STUDY_IDS

    rank1 = collect_rank1_per_cs(CASE_STUDY_IDS, family="linear")
    folds = collect_fold_ic_per_cs(rank1)
    plot_cross_cs_forest(rank1, family="linear",
                         title="Linear: rank-1 per case study (primary label)")
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
from collections.abc import Callable, Iterable
from functools import lru_cache

import polars as pl

# ml4t.diagnostic 会 dlopen cudart；应先加载 torch，使其捆绑的 CUDA 运行时优先。与 case_studies/utils/model_analysis.py 采用相同方式。
import torch  # noqa: F401

from case_studies.research.population import retired_prediction_hashes
from case_studies.utils.analytics import PRIMARY_LABELS, SHORT_NAMES
from case_studies.utils.booster_paths import booster_dir
from case_studies.utils.conformal import (
    sizing_conformal_lag,
    walk_forward_conformal_coverage,
)
from case_studies.utils.cv_window import (
    IntradayFoldBoundaryError,
    modeling_fold_boundaries,
)
from case_studies.utils.gbm_importance import top_features_by_gain
from case_studies.utils.registry.specs import declared_fold_count
from utils.paths import get_case_study_dir

LabelResolver = Callable[[str], str | None]


class RegistrySelectionError(ValueError):
    """注册表候选项不足以支持可比的第一名选择时抛出。"""


class IncomparableFoldGeometryError(RegistrySelectionError):
    """两个候选项均覆盖声明的折数，但所覆盖的折不同。

    这不同于“没有候选项达到声明折数”：后者表示某案例研究没有完整候选项，因此可以不纳入表格。若两个完整折几何互相矛盾，则注册表根本无法
    排名，所以所有调用方都会报告错误，而不是跳过该案例研究。
    """


def compare_ic_on_shared_timestamps(
    left: pl.DataFrame,
    right: pl.DataFrame,
) -> dict[str, float | int]:
    """在两个 IC 序列评估时间戳的精确交集上求均值。"""
    required = {"date", "ic"}
    for name, frame in (("left", left), ("right", right)):
        missing = required - set(frame.columns)
        if missing:
            raise RegistrySelectionError(f"{name} daily IC is missing {sorted(missing)}")

    def _daily(frame: pl.DataFrame, value_name: str) -> pl.DataFrame:
        return (
            frame.select("date", "ic")
            .drop_nulls()
            .with_columns(pl.col("date").cast(pl.Datetime("ns")))
            .filter(pl.col("ic").is_finite())
            .group_by("date")
            .agg(pl.col("ic").mean().alias(value_name))
        )

    shared = _daily(left, "left_ic").join(_daily(right, "right_ic"), on="date", how="inner")
    if shared.is_empty():
        raise RegistrySelectionError("IC series have no shared evaluation timestamps")
    return {
        "left_ic": float(shared["left_ic"].mean()),
        "right_ic": float(shared["right_ic"].mean()),
        "n_timestamps": shared.height,
    }


def _resolve_label(case_study: str, label_resolver: LabelResolver | None) -> str:
    if label_resolver is None:
        return PRIMARY_LABELS[case_study]
    out = label_resolver(case_study)
    return out if out is not None else PRIMARY_LABELS[case_study]


def select_rank1(
    metrics: pl.DataFrame,
    folds: pl.DataFrame,
    *,
    expected_fold_ids: Iterable[int],
) -> dict:
    """在可比候选项中选择最佳配置。

    候选项只有在每个声明折上都有有限 IC，且覆盖天数与覆盖面最大的候选项相同时，才可参与比较。若对在不同折或不同天数上评估的候选项直接按 IC
    排名，就会奖励较短的评估窗口，而非更好的模型。
    """
    metric_columns = {
        "prediction_hash",
        "training_hash",
        "config_name",
        "ic_mean_daily",
        "ic_n_days",
        "ic_se_hac",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_p_hac",
        "ic_hac_lag",
    }
    fold_columns = {"prediction_hash", "fold_id", "ic"}
    missing_metrics = metric_columns - set(metrics.columns)
    missing_folds = fold_columns - set(folds.columns)
    if missing_metrics or missing_folds:
        raise RegistrySelectionError(
            f"missing selection columns: metrics={sorted(missing_metrics)}, "
            f"folds={sorted(missing_folds)}"
        )
    if metrics.is_empty():
        raise RegistrySelectionError("no registry candidates")

    expected = set(expected_fold_ids)
    if not expected:
        raise RegistrySelectionError("expected fold set is empty")

    eligible: list[dict] = []
    finite_columns = [
        "ic_mean_daily",
        "ic_n_days",
        "ic_se_hac",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_p_hac",
        "ic_hac_lag",
    ]
    for row in metrics.iter_rows(named=True):
        prediction_hash = row["prediction_hash"]
        if any(
            row[column] is None or not math.isfinite(float(row[column]))
            for column in finite_columns
        ):
            continue
        if float(row["ic_n_days"]) <= 0:
            continue

        candidate_folds = folds.filter(pl.col("prediction_hash") == prediction_hash)
        fold_ids = candidate_folds["fold_id"].to_list()
        if len(fold_ids) != len(set(fold_ids)) or set(fold_ids) != expected:
            continue
        if any(value is None or not math.isfinite(float(value)) for value in candidate_folds["ic"]):
            continue
        eligible.append(row)

    if not eligible:
        raise RegistrySelectionError("no finite candidate covers every declared fold")
    full_days = max(float(row["ic_n_days"]) for row in eligible)
    comparable = [row for row in eligible if float(row["ic_n_days"]) == full_days]
    return max(comparable, key=lambda row: float(row["ic_mean_daily"]))


def resolve_expected_fold_ids(folds: pl.DataFrame, n_folds: int) -> tuple[int, ...]:
    """从候选项中读取可比候选必须报告的折编号。

    此函数只判断同一个 (case study, family, label) 分组内部的可比性。该分组是否覆盖案例研究的完整折网格是另一问题，由 `canonical_fold_ids`
    回答，并通过 ``n_folds_canonical`` 和 ``covers_fold_grid`` 两列保存在选中行中。

    当前两种 spec 格式都不声明某次运行使用了*哪些*折。身份版本 3 将折数嵌套在 ``computation.expected_prediction_keys`` 中，版本 2
    则在顶层记录 ``n_folds``；`declared_fold_count` 同时读取两种格式，但两者都不包含折编号列表。过去所有调用方都用 ``range(n_folds)``
    代替实际折编号；只有编号从 0 开始连续排列时才正确，而一个现存分组不符合该条件：``us_equities_panel/deep_learning/fwd_ret_5d`` 声明
    有 4 折，其 30 个预测集均报告 0、5、10、15，因此所有候选项都未通过比较，`select_rank1` 在已有选择结果、尚未出现这些记录时却抛出了异常。

    **这些编号是规范编号，运行使用的是子样本，而不是重新编号。** ``us_equities_panel/12_dl_weekly`` 设置 ``MAX_FOLDS = 4``，从该案例研究
    的 16 个建模折中等间距选取 4 折，并保留每折的规范编号。因此在此按折数判断完整性会形成循环定义：运行声明了自己所选子样本的大小，再用该
    声明验证自身。完整性必须根据折网格判断，所以此函数不负责作出该判断。

    折编号取自达到声明折数的候选项：恰好报告 ``n_folds`` 个不同折的候选项必须对折编号达成一致，校验门将按该共同编号集进行比较。报告折数
    更少的候选项仍会被拒绝——较短的评估更容易。若同一分组内两个完整折几何不一致，二者也不可比较；此时应抛出异常，而不是让出现次数更多的
    几何定义标准。
    """
    if n_folds <= 0:
        raise RegistrySelectionError("n_folds is not declared")
    if folds.is_empty() or "fold_id" not in folds.columns:
        raise RegistrySelectionError("no fold rows to resolve the declared fold ids from")
    per_candidate = (
        folds.select("prediction_hash", "fold_id")
        .unique()
        .group_by("prediction_hash")
        .agg(pl.col("fold_id").sort())
    )
    full_length = {
        tuple(int(fold_id) for fold_id in ids)
        for ids in per_candidate["fold_id"].to_list()
        if len(ids) == n_folds
    }
    if not full_length:
        raise RegistrySelectionError(f"no candidate reports all {n_folds} declared folds")
    if len(full_length) > 1:
        raise IncomparableFoldGeometryError(
            f"candidates disagree on which {n_folds} folds they cover: {sorted(full_length)}"
        )
    return next(iter(full_length))


@lru_cache(maxsize=256)
def canonical_fold_ids(case_study: str, label: str) -> tuple[int, ...] | None:
    """返回某个标签对应的案例研究完整建模折网格；无法推导时返回 ``None``。

    ``None`` 表示此处无法推导网格，且只有两种原因。第一种是边界带有具体时刻；目前对应两个日内案例研究：`modeling_fold_boundaries` 会将边界
    传给 `fold_boundary_date`，而后者会拒绝带时刻的时间戳，因为“读取这些边界的区间按日计算，截断时刻会改变折”。这占整个语料 105 个
    (case study, family, label) 分组中的 28 个，分别是 8 小时频率的 `crypto_perps_funding`，以及 5、15、60 分钟频率的
    `nasdaq100_microstructure`。第二种原因是标签数据文件不在磁盘上，此时 `modeling_fold_boundaries` 会直接返回 ``None``：
    `case_studies/*/labels` 被 gitignore 排除，读者包只包含 `run_log/`，因此，未训练、仅下载产物来运行洞察章节的读者会对每个标签（而不只是
    日内标签）得到该结果。

    对调用方而言，这两种情况都表示未测量完整性；这不同于某个分组已经测量并确认完整。选中行会将 ``n_folds_canonical`` 设为 null，而不是数值，
    以区分未测量与已测量。生成排除列表的调用方必须说明有多少单元从未测量，否则“无排除项”会被误读为“每个单元都已检查”。

    配置错误不会被吞掉。`_derive_modeling_splits` 会有意对配置漂移抛出 `ValueError`——例如标签 parquet 存在但未声明 buffer，或 parquet 中既没有
    ``timestamp`` 也没有 ``date``；`cv_window` 将此规定为必须明确失败的契约。若在此捕获异常，它就会成为 ``None`` 的第三种含义，且该单元
    会按日内案例研究的规则进入统计，但没有任何提示。
    """
    try:
        boundaries = modeling_fold_boundaries(case_study, label)
    except IntradayFoldBoundaryError:
        return None
    if not boundaries:
        return None
    return tuple(sorted(int(boundary["fold"]) for boundary in boundaries))


def _fold_grid_columns(
    case_study: str, label: str, expected_fold_ids: tuple[int, ...]
) -> dict[str, int | bool | None]:
    """所选候选项实际评估了案例研究折网格的多少部分。

    每条选中记录都携带该值，使声称覆盖完整网格的调用方能遵循这一信息。`13_dl_time_series/12_case_study_insights` 的预测期图必须使用该字段：
    图中按标签绘制每个案例研究的一条折线，共享的纵轴是“平均日频 IC”；但 ``us_equities_panel/fwd_ret_5d`` 是按周五重采样的面板，只评估了
    16 折中的 4 折。若将其与日频 ``fwd_ret_1d`` 点连接起来，就会在同一条随预测期变化的曲线上混合两个不同量。
    """
    canonical = canonical_fold_ids(case_study, label)
    return {
        "n_folds_scored": len(expected_fold_ids),
        "n_folds_canonical": len(canonical) if canonical is not None else None,
        "covers_fold_grid": (
            None if canonical is None else set(expected_fold_ids) == set(canonical)
        ),
    }


def _raw_primary_candidates(
    case_study: str, family: str, label: str
) -> tuple[pl.DataFrame, pl.DataFrame, int]:
    """返回一个 (case study, family, label) 的候选行，并移除已退役的版本。

    该查询有两项关键逻辑，直到 2026-09-18 才补齐。

    查询除 ``ic_*`` 列外，还会选取 ``auc_*`` 列。两者位于同一条 ``prediction_metrics`` 记录中，章节也会展示 AUC：第 11 章表 11.6 有
    "Native AUC" 列，第 12 章表 12.4 有 "Classifier -> AUC" 列。此前查询只指定了 7 个 IC 列，未指定 5 个 AUC 列，因此两个笔记本都
    无法复现自己已经发布的表格。

    查询会剔除被重新拟合所退役的版本。注册表保留每一代记录——哪些记录被替代本身就是证据——而替代关系保存在上层的
    ``official_populations`` 中。因此，若读取者直接连接 ``training_runs`` 和 ``prediction_metrics``，就会把历史结果与当前结果一起排名。
    这不是中性的误差：被替代版本往往正是因为样本太短或覆盖太窄而重新拟合的版本；更短、更窄的样本更容易获得较好表现，因此过期行会偏向排名前列。
    2026-09-18 在 ``cme_futures`` 上实测：被退役的深度学习版本覆盖 38,262 个已声明 (entity, session) 对中的 27,326 个，即 71.4%，
    排名高于取代它的完整重拟合结果。
    """
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db_path.exists():
        return pl.DataFrame(), pl.DataFrame(), 0
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute(
            """
            SELECT p.prediction_hash, t.training_hash, t.family, t.config_name, t.label,
                   p.checkpoint_value, p.checkpoint_kind, t.git_commit, t.spec_json,
                   t.created_at AS training_created_at, pm.computed_at,
                   pm.ic_mean, pm.ic_std, pm.ic_mean_daily, pm.ic_n_days,
                   pm.ic_se_hac, pm.ic_ci_lo, pm.ic_ci_hi, pm.ic_t_hac,
                   pm.ic_p_hac, pm.ic_hac_lag,
                   pm.auc_mean_daily, pm.auc_se_hac, pm.auc_ci_lo, pm.auc_ci_hi,
                   pm.auc_n_days
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash
            JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
            WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
            """,
            (family, label),
        ).fetchall()
        fold_rows = db.execute(
            """
            SELECT p.prediction_hash, fm.fold_id, fm.ic
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash
            JOIN fold_metrics fm ON fm.prediction_hash = p.prediction_hash
            WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
            """,
            (family, label),
        ).fetchall()
        retired = retired_prediction_hashes(db)
    rows = [row for row in rows if row["prediction_hash"] not in retired]
    # 折数据帧只保留指标数据帧中存在的预测集；这与剔除已退役记录的筛选条件不同。指标查询连接 `prediction_metrics`，折查询不连接；两张表又由
    # 两次独立调用写入——先 `register_prediction_set`，再 `register_fold_metrics`——因此若两次调用之间进程中断，或登记时传入 `metrics=None`，
    # 就会出现有折行、无指标行的预测集。它无法排名，却过去仍会传入 `resolve_expected_fold_ids`：来自该集的完整折数但编号不同的几何会触发
    # `IncomparableFoldGeometryError`，导致整个章节因一个 `select_rank1` 永远不会返回的候选项而停止。这里统一过滤，而不是在每个调用点分别处理，
    # 因为使用此数据帧的三个汇总函数都从中解析几何，但只有一个做了保护。第四个解析函数 `collect_checkpoint_fold_trajectories` 不使用此数据帧，
    # 而是自行查询注册表，并在查询中执行相同的两个筛选条件。
    rankable = {row["prediction_hash"] for row in rows}
    fold_rows = [
        row
        for row in fold_rows
        if row["prediction_hash"] not in retired and row["prediction_hash"] in rankable
    ]
    if not rows:
        return pl.DataFrame(), pl.DataFrame(), 0
    metrics = pl.DataFrame([dict(row) for row in rows], infer_schema_length=None)
    fold_metrics = pl.DataFrame([dict(row) for row in fold_rows], infer_schema_length=None)
    declared_folds = []
    for spec_json in metrics["spec_json"].drop_nulls().to_list():
        with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
            value = declared_fold_count(json.loads(spec_json))
            if value > 0:
                declared_folds.append(value)
    return metrics, fold_metrics, max(declared_folds, default=0)


def collect_rank1_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
) -> pl.DataFrame:
    """按日频汇总 IC 为每个案例研究选出排名第一的配置。

    某案例研究若没有该模型族的注册表记录，则不纳入结果；因此缺少该案例研究时表现为缺行，而不是异常。其他所有汇总函数都使用此函数返回的数据帧。
    """
    rows = []
    for case_study in case_studies:
        label = _resolve_label(case_study, label_resolver)
        metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
        if metrics.is_empty():
            continue
        if n_folds <= 0:
            raise RegistrySelectionError(f"{case_study}/{family}/{label}: n_folds is not declared")
        try:
            expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
            row = select_rank1(metrics, folds, expected_fold_ids=expected_fold_ids)
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(f"{case_study}/{family}/{label}: {exc}") from exc
        except RegistrySelectionError as exc:
            raise RegistrySelectionError(f"{case_study}/{family}/{label}: {exc}") from exc
        row.update(
            case_study=case_study,
            short_name=SHORT_NAMES.get(case_study, case_study),
            **_fold_grid_columns(case_study, label, expected_fold_ids),
        )
        rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_fold_ic_per_cs(rank1: pl.DataFrame) -> pl.DataFrame:
    """返回 `collect_rank1_per_cs` 为每个案例研究选出的配置的逐折 IC。"""
    rows = []
    for selected in rank1.iter_rows(named=True):
        db_path = get_case_study_dir(selected["case_study"]) / "run_log" / "registry.db"
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            fold_rows = db.execute(
                """
                SELECT fold_id, ic, ic_std, n_entities, rmse, mae
                FROM fold_metrics WHERE prediction_hash = ? ORDER BY fold_id
                """,
                (selected["prediction_hash"],),
            ).fetchall()
        for fold in fold_rows:
            rows.append(
                {
                    "case_study": selected["case_study"],
                    "short_name": selected["short_name"],
                    "family": selected["family"],
                    "config_name": selected["config_name"],
                    "label": selected["label"],
                    "prediction_hash": selected["prediction_hash"],
                    **dict(fold),
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_checkpoint_fold_trajectories(rank1: pl.DataFrame) -> pl.DataFrame:
    """返回每个选中训练运行在所有检查点上的逐折 IC。"""
    rows = []
    for selected in rank1.iter_rows(named=True):
        spec = json.loads(selected["spec_json"])
        n_folds = declared_fold_count(spec)
        if n_folds <= 0:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: n_folds is not declared"
            )
        db_path = get_case_study_dir(selected["case_study"]) / "run_log" / "registry.db"
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            # 按 `_raw_primary_candidates` 的相同理由连接 `prediction_metrics` 并筛除已退役哈希；这里是第四个解析折几何的位置。只有折行、没有指标行的
            # 检查点无法排名，却仍会在此处设定比较标准；同一 `training_hash` 下的退役版本也会如此。第 13 章在排名第一选择后立即调用此汇总函数，
            # 因此若没有连接表，章节只会比前一处限制晚一个单元格停止，并错误报告折几何不一致，而不是指出登记记录多余。
            # 2026-09-19 对全部 9 个标准注册表实测：没有缺少指标的验证预测集，也没有重复的 (training_hash, checkpoint_value) 组，因此当前不会触发此处错误。
            checkpoint_rows = db.execute(
                """
                SELECT p.prediction_hash, p.checkpoint_value, fm.fold_id, fm.ic
                FROM prediction_sets p
                JOIN fold_metrics fm ON fm.prediction_hash = p.prediction_hash
                JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
                WHERE p.training_hash = ? AND p.split = 'validation'
                ORDER BY p.checkpoint_value, fm.fold_id
                """,
                (selected["training_hash"],),
            ).fetchall()
            retired = retired_prediction_hashes(db)
        checkpoint_rows = [r for r in checkpoint_rows if r["prediction_hash"] not in retired]
        checkpoints = pl.DataFrame([dict(row) for row in checkpoint_rows], infer_schema_length=None)
        if checkpoints.is_empty():
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: no checkpoint folds"
            )
        try:
            expected_folds = set(resolve_expected_fold_ids(checkpoints, n_folds))
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(
                f"{selected['case_study']}/{selected['training_hash']}: {exc}"
            ) from exc
        except RegistrySelectionError as exc:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['training_hash']}: {exc}"
            ) from exc
        for checkpoint in checkpoints["checkpoint_value"].unique().sort().to_list():
            current = checkpoints.filter(pl.col("checkpoint_value") == checkpoint)
            fold_ids = current["fold_id"].to_list()
            if len(fold_ids) != len(set(fold_ids)) or set(fold_ids) != expected_folds:
                raise RegistrySelectionError(
                    f"{selected['case_study']}/{selected['training_hash']}/{checkpoint}: "
                    "checkpoint fold coverage is incomplete or duplicate"
                )
            if any(value is None or not math.isfinite(float(value)) for value in current["ic"]):
                raise RegistrySelectionError(
                    f"{selected['case_study']}/{selected['training_hash']}/{checkpoint}: "
                    "checkpoint IC is non-finite"
                )
            for row in current.iter_rows(named=True):
                rows.append(
                    {
                        "case_study": selected["case_study"],
                        "short_name": selected["short_name"],
                        "config_name": selected["config_name"],
                        "training_hash": selected["training_hash"],
                        **row,
                    }
                )
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def conformal_coverage_for_selected_prediction(
    selected: dict,
    *,
    levels: tuple[float, ...] = (0.80, 0.90, 0.95),
    embargo_steps: int | None = None,
) -> pl.DataFrame:
    """计算一个精确选中预测产物中仓位宽度的实际覆盖率。

    对 `conformal_weighted` 实际用于仓位配置的估计器进行测量——参见
    :func:`~case_studies.utils.conformal.walk_forward_conformal_coverage`，其中还说明了该图为何用于诊断残差离散程度，而非提供保证。

    ``embargo_steps`` 默认为该行所属案例研究和标签对应的 :func:`~case_studies.utils.conformal.sizing_conformal_lag`。
    若选中行包含标签，则从该行读取；否则从训练 spec 读取——`us_equities_panel/15_model_analysis` 将标签附加到返回的数据帧，而不是传入的
    行中，但两处标签相同。
    """
    required = {
        "case_study",
        "family",
        "config_name",
        "prediction_hash",
        "spec_json",
    }
    missing = required - set(selected)
    if missing:
        raise RegistrySelectionError(f"selected row missing conformal fields: {sorted(missing)}")

    spec = json.loads(selected["spec_json"])
    n_folds = declared_fold_count(spec)
    if n_folds < 2:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            "conformal coverage requires at least two declared folds"
        )

    prediction_path = (
        get_case_study_dir(selected["case_study"])
        / "run_log"
        / "predictions"
        / selected["prediction_hash"]
        / "predictions.parquet"
    )
    if not prediction_path.exists():
        raise RegistrySelectionError(f"missing prediction artifact: {prediction_path}")
    predictions = pl.read_parquet(prediction_path)
    required_columns = {"timestamp", "y_true", "y_score", "fold_id"}
    legacy_columns = {"actual": "y_true", "prediction": "y_score", "fold": "fold_id"}
    present_legacy = {
        legacy: canonical
        for legacy, canonical in legacy_columns.items()
        if legacy in predictions.columns and canonical not in predictions.columns
    }
    if present_legacy:
        predictions = predictions.rename(present_legacy)
    missing_columns = required_columns - set(predictions.columns)
    if missing_columns:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            f"prediction artifact missing {sorted(missing_columns)}"
        )
    usable = predictions.drop_nulls(required_columns)
    for column in ("y_true", "y_score"):
        usable = usable.filter(pl.col(column).cast(pl.Float64, strict=False).is_finite())
    # 产物必须覆盖 spec 声明的所有折。这里按数量比较，而不与 ``range(n_folds)`` 比较，因为运行可以采用任意折编号；一个现有 sweep 就是如此：
    # ``us_equities_panel/deep_learning/fwd_ret_5d`` 声明 4 折，实际编号为 0、5、10、15。
    #
    # 精确折几何也可获取——``fold_metrics`` 以 ``prediction_hash`` 为键记录本次运行评分所用的编号——但此处使用数量，因为下游完全不读取编号。
    # `walk_forward_widths` 会选取 ``fold_id`` 并原样传递到输出；先后次序由基于不同时间戳构建的 ``step`` 索引决定，因此重命名所有折不会改变
    # 任一宽度。会破坏校准的是折缺失，而数量检查正是为了捕获这一情况。
    fold_ids = sorted(usable["fold_id"].unique().to_list())
    if len(fold_ids) != n_folds:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: "
            f"expected {n_folds} declared folds, observed {fold_ids}"
        )
    if embargo_steps is None:
        label = selected.get("label") or spec.get("label")
        if not label:
            raise RegistrySelectionError(
                f"{selected['case_study']}/{selected['prediction_hash']}: neither the selected "
                "row nor its training spec names a label, so no reviewed conformal embargo "
                "can be resolved"
            )
        embargo_steps = sizing_conformal_lag(selected["case_study"], label)
    try:
        coverage_rows = walk_forward_conformal_coverage(
            predictions, levels=levels, embargo_steps=embargo_steps
        )
    except ValueError as error:
        raise RegistrySelectionError(
            f"{selected['case_study']}/{selected['prediction_hash']}: {error}"
        ) from error
    rows = [
        {
            "case_study": selected["case_study"],
            "family": selected["family"],
            "config_name": selected["config_name"],
            "prediction_hash": selected["prediction_hash"],
            **row,
        }
        for row in coverage_rows
    ]
    return pl.DataFrame(rows)


def collect_grid_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
    config_parser: Callable[[str], dict] | None = None,
) -> pl.DataFrame:
    """按案例研究返回每个配置的最佳检查点。

    `collect_rank1_per_cs` 为每个案例研究保留一行；此函数保留完整网格，使章节能够展示获胜配置所在的结果分布。
    """
    rows = []
    for case_study in case_studies:
        label = _resolve_label(case_study, label_resolver)
        metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
        if metrics.is_empty() or n_folds <= 0:
            continue
        # 在整个分组上只解析一次：否则候选项都较短的配置会自行定义标准，再与完整候选项比较排名。
        try:
            expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
        except IncomparableFoldGeometryError as exc:
            raise IncomparableFoldGeometryError(f"{case_study}/{family}/{label}: {exc}") from exc
        except RegistrySelectionError:
            continue
        selected = []
        # `Series.unique` 不保证顺序，因此此循环决定 `dl_grid` 的行顺序以及下游每个分组的顺序。排序后，数据帧将由注册表内容唯一决定。
        for config_name in sorted(metrics["config_name"].unique().to_list()):
            config_metrics = metrics.filter(pl.col("config_name") == config_name)
            try:
                selected.append(
                    select_rank1(config_metrics, folds, expected_fold_ids=expected_fold_ids)
                )
            except RegistrySelectionError:
                continue
        if not selected:
            continue
        full_days = max(float(row["ic_n_days"]) for row in selected)
        # 循环不变项，但并非零成本：此操作会读取标签 parquet 的时间列。
        grid_columns = _fold_grid_columns(case_study, label, expected_fold_ids)
        for selected_row in selected:
            if float(selected_row["ic_n_days"]) != full_days:
                continue
            row = {
                **selected_row,
                "case_study": case_study,
                "short_name": SHORT_NAMES.get(case_study, case_study),
                **grid_columns,
            }
            if config_parser is not None:
                row.update(config_parser(row["config_name"]))
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_multi_label_per_cs(
    case_studies: Iterable[str],
    family: str,
    labels: list[str] | Callable[[str], list[str]],
) -> pl.DataFrame:
    """按案例研究和标签返回排名第一的配置。

    `labels` 可以是应用于所有案例研究的一个列表，也可以是 `case_study -> list[label]` 形式的可调用对象，供各案例研究标签集不同时使用。
    """
    rows = []
    for case_study in case_studies:
        case_labels = labels(case_study) if callable(labels) else labels
        for label in case_labels:
            metrics, folds, n_folds = _raw_primary_candidates(case_study, family, label)
            if metrics.is_empty():
                continue
            if n_folds <= 0:
                raise RegistrySelectionError(
                    f"{case_study}/{family}/{label}: n_folds is not declared"
                )
            try:
                expected_fold_ids = resolve_expected_fold_ids(folds, n_folds)
                selected = select_rank1(metrics, folds, expected_fold_ids=expected_fold_ids)
            except IncomparableFoldGeometryError as exc:
                raise IncomparableFoldGeometryError(
                    f"{case_study}/{family}/{label}: {exc}"
                ) from exc
            except RegistrySelectionError as exc:
                raise RegistrySelectionError(f"{case_study}/{family}/{label}: {exc}") from exc
            selected.update(
                case_study=case_study,
                short_name=SHORT_NAMES.get(case_study, case_study),
                **_fold_grid_columns(case_study, label, expected_fold_ids),
            )
            rows.append(selected)
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()


def collect_gbm_checkpoint_trajectories(rank1: pl.DataFrame) -> pl.DataFrame:
    """绘制每个选中 GBM 训练运行的学习曲线。"""
    from case_studies.utils.registry import get_training_dir

    frames = []
    for row in rank1.iter_rows(named=True):
        spec = json.loads(row["spec_json"])
        path = get_training_dir(row["case_study"], spec) / "learning_curves.parquet"
        if not path.exists():
            raise RegistrySelectionError(f"missing learning curve for {row['training_hash']}")
        curve = pl.read_parquet(path).filter(pl.col("config") == row["config_name"])
        if curve.is_empty() or "iteration" not in curve.columns:
            raise RegistrySelectionError(f"incomplete learning curve for {row['training_hash']}")
        trajectory = (
            curve.group_by("iteration")
            .agg(
                pl.col("ic_mean").mean().alias("ic_mean"),
                pl.col("ic_std").mean().alias("ic_std"),
            )
            .sort("iteration")
            .with_columns(
                pl.lit(row["case_study"]).alias("case_study"),
                pl.lit(row["short_name"]).alias("short_name"),
                pl.lit(row["config_name"]).alias("config_name"),
                pl.lit(row["training_hash"]).alias("training_hash"),
            )
        )
        frames.append(trajectory)
    return pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()


def load_gbm_feature_importance(
    case_study: str,
    training_hash: str,
    config_name: str,
    *,
    top_n: int,
    num_iteration: int | None = None,
) -> pl.DataFrame:
    """从一个选中的 GBM 训练身份读取 booster 特征重要性。

    训练过程保存每一轮 boosting 的状态，而配置是在该轨迹的某个检查点处选出的。将该检查点传给 `num_iteration`，重要性就按前相应数量的树
    计算，即按选择实际采用的模型计算；传入 None 则读取整个 booster。
    """
    import lightgbm as lgb

    case_dir = get_case_study_dir(case_study)
    run_booster_dir = booster_dir(case_dir, training_hash)
    if run_booster_dir is None:
        return pl.DataFrame()

    rows = []
    for booster_file in sorted(run_booster_dir.glob("*.txt")):
        fold_text = booster_file.stem.split("fold")[-1].lstrip("_")
        with contextlib.suppress(ValueError):
            fold_id = int(fold_text)
            model = lgb.Booster(model_file=str(booster_file))
            if num_iteration is not None and num_iteration < model.num_trees():
                model = lgb.Booster(model_str=model.model_to_string(num_iteration=num_iteration))
            rows.extend(
                {
                    "config_name": config_name,
                    "training_hash": training_hash,
                    "fold_id": fold_id,
                    "feature": feature,
                    "importance": float(importance),
                }
                for feature, importance in zip(
                    model.feature_name(),
                    model.feature_importance(importance_type="gain"),
                    strict=False,
                )
            )
    if not rows:
        return pl.DataFrame()
    result = pl.DataFrame(rows).with_columns(
        fold_max=pl.col("importance").max().over(["config_name", "fold_id"])
    )
    if result.filter(pl.col("fold_max") <= 0).height:
        raise RegistrySelectionError(f"{case_study}/{training_hash}: zero feature importance")
    result = result.with_columns(importance_norm=pl.col("importance") / pl.col("fold_max")).drop(
        "fold_max"
    )
    return result.filter(pl.col("feature").is_in(top_features_by_gain(result, top_n)))


def plot_cross_cs_forest(
    df: pl.DataFrame,
    family: str,
    title: str,
    *,
    sort_by: str = "ic_mean_daily",
    figsize: tuple[float, float] | None = None,
    sig_t: float = 2.0,
):
    """绘制每个案例研究排名第一的日频汇总 IC 及 HAC 95% CI 森林图。

    标记样式表示 HAC CI 是否排除零：
      - 实心圆：|t_hac| > sig_t（与零可区分）
      - 空心圆：|t_hac| ≤ sig_t（区间与零重叠）

    Y 轴按 `sort_by` 升序排列，因此最大值位于顶部。

    返回 (fig, ax)。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from utils.style import COLORS

    if df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, f"No {family} runs in registry", ha="center", va="center")
        ax.set_title(title)
        ax.set_axis_off()
        return fig, ax

    d = df.sort(sort_by, descending=False, nulls_last=False).to_pandas()
    n = len(d)
    if figsize is None:
        figsize = (7.5, max(2.5, 0.45 * n + 1.2))
    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    y = np.arange(n)
    ic = d["ic_mean_daily"].to_numpy()
    lo = d["ic_ci_lo"].to_numpy()
    hi = d["ic_ci_hi"].to_numpy()
    t_hac = d["ic_t_hac"].to_numpy() if "ic_t_hac" in d.columns else np.full(n, np.nan)

    ax.errorbar(
        ic,
        y,
        xerr=[ic - lo, hi - ic],
        fmt="none",
        color=COLORS["neutral"],
        lw=1.0,
        capsize=3,
    )
    t_arr = np.asarray(t_hac, dtype=float)
    sig = (np.abs(t_arr) > sig_t) & ~np.isnan(t_arr)
    if sig.any():
        ax.scatter(
            ic[sig],
            y[sig],
            s=60,
            marker="o",
            facecolor=COLORS["blue"],
            edgecolor=COLORS["blue"],
            zorder=3,
            label=f"|t_hac| > {sig_t:g}",
        )
    if (~sig).any():
        ax.scatter(
            ic[~sig],
            y[~sig],
            s=60,
            marker="o",
            facecolor="white",
            edgecolor=COLORS["blue"],
            zorder=3,
            label=f"|t_hac| ≤ {sig_t:g}",
        )

    ax.axvline(0, color=COLORS["neutral"], lw=0.7, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d["short_name"].tolist())
    ax.set_xlabel("Daily-pooled IC (HAC 95% CI)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def plot_per_fold_violin(
    fold_df: pl.DataFrame,
    order: list[str],
    *,
    title: str,
    figsize: tuple[float, float] | None = None,
    jitter_color: str = "#3B82F6",
):
    """以箱线图叠加散点的方式展示各案例研究逐折 IC。

    `fold_df` 必须包含 `short_name` 和 `ic` 列。`order` 指案例研究的显示顺序（从左到右）。`fold_df` 中缺少的案例研究会跳过。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    present = [c for c in order if c in fold_df["short_name"].unique().to_list()]
    if not present:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, "No fold IC data", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    if figsize is None:
        figsize = (max(6.5, 1.0 * len(present) + 2), 4.5)
    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    data = [fold_df.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
    positions = np.arange(len(present))
    ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
    for i, arr in enumerate(data):
        if len(arr):
            ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=jitter_color)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(present, rotation=30, ha="right")
    ax.set_ylabel("Per-fold Spearman IC")
    ax.set_title(title)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def _rank1_full_coverage_hash(case_study: str, label: str) -> str | None:
    """返回没有遗漏任何折的线性配置中日频 IC 最高者的验证 prediction_hash。

    选择过程会考虑覆盖范围：若配置在某折上的路径输出全零，该折 IC 就为 NULL，其日频 IC 也会在更少天数上汇总；因此，直接使用
    ``MAX(ic_mean_daily)`` 可能会让一个只在不可比子集上评分的配置获胜。我们只在 fold_metrics 中所有 IC 均非 NULL 的配置之间排名。若
    注册表中该标签没有覆盖完整的线性配置记录，则返回 None。
    """
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """
            SELECT p.prediction_hash, pm.ic_mean_daily, pm.ic_n_days,
                   (SELECT COUNT(*) FROM fold_metrics fm
                    WHERE fm.prediction_hash = p.prediction_hash AND fm.ic IS NULL) AS n_null
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash AND p.split = 'validation'
            JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
            WHERE t.family = 'linear' AND t.label = ? AND pm.ic_mean_daily IS NOT NULL
            """,
            (label,),
        ).fetchall()
    full = [r for r in rows if r[2] is not None and r[3] == 0]
    if not full:
        return None
    max_n_days = max(r[2] for r in full)
    full = [r for r in full if r[2] == max_n_days]
    full.sort(key=lambda r: -r[1])
    return full[0][0]


def plot_rolling_daily_ic(
    case_studies: Iterable[str],
    *,
    window: int = 63,
    label_resolver: LabelResolver | None = None,
    common_window: bool = True,
    title: str = "Persistence of linear ranking signal (rolling daily IC)",
    figsize: tuple[float, float] = (10, 4),
    colors: list[str] | None = None,
    selected_prediction_hashes: dict[str, str] | None = None,
):
    """绘制每个案例研究排名第一的线性模型日频 IC 滚动均值持续性图。

    对每个案例研究，选择覆盖范围完整的排名第一线性配置（无折遗漏时日频 IC 最高），从 ``daily_metrics.parquet`` 加载逐日 IC 序列，按日历日
    对重叠折取均值，再绘制 ``window`` 日滚动均值（63 ≈ 三个交易月）。

    各案例研究覆盖的验证窗口不同，因此除非时间段有重叠，否则不能共用日历轴。设置 ``common_window=True`` 时，序列会截取到所有输入案例研究
    时间跨度的交集——因此只应传入时间窗口重叠的案例研究（例如 2016–2023 年的 ``etfs`` 和 ``fx_pairs``）。没有日频 IC 序列的案例研究会跳过。

    返回 (fig, ax)。
    """
    import matplotlib.pyplot as plt

    from case_studies.utils.model_analysis import load_daily_metrics_series

    if colors is None:
        from utils.style import COLORS

        colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]]

    series: dict[str, pl.DataFrame] = {}
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        h = (
            selected_prediction_hashes.get(cs)
            if selected_prediction_hashes is not None
            else _rank1_full_coverage_hash(cs, label)
        )
        if h is None:
            continue
        d = load_daily_metrics_series(cs, h)
        if d.is_empty() or "date" not in d.columns:
            continue
        roll = (
            d.group_by("date")
            .agg(pl.col("ic").mean())
            .sort("date")
            .with_columns(
                pl.col("ic").rolling_mean(window_size=window, min_periods=window).alias("roll")
            )
            .drop_nulls("roll")
        )
        if not roll.is_empty():
            series[cs] = roll

    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    if not series:
        ax.text(0.5, 0.5, "No daily-IC series available", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    lo = max(s["date"].min() for s in series.values()) if common_window else None
    hi = min(s["date"].max() for s in series.values()) if common_window else None
    for idx, (cs, roll) in enumerate(series.items()):
        sub = roll
        if common_window:
            sub = roll.filter((pl.col("date") >= lo) & (pl.col("date") <= hi))
        ax.plot(
            sub["date"].to_numpy(),
            sub["roll"].to_numpy(),
            color=colors[idx % len(colors)],
            linewidth=1.6,
            label=SHORT_NAMES.get(cs, cs),
        )
    from utils.style import COLORS

    ax.axhline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
    ax.set_ylabel(f"{window}-day rolling daily IC")
    ax.set_xlabel("Validation date")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


# 所有章节洞察笔记本共用的预测期 → 交易日映射。
HORIZON_DAYS: dict[str, float] = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}


def plot_multi_label_horizon(
    horizon_df: pl.DataFrame,
    *,
    title: str,
    min_labels_per_cs: int = 2,
    figsize: tuple[float, float] = (10, 5),
    palette: list[str] | None = None,
):
    """分面展示每个案例研究的日频汇总 IC 与交易日预测期之间的关系。

    `horizon_df` 必须包含 `short_name`、`label`、`ic_mean_daily`、`ic_ci_lo`、`ic_ci_hi`。映射预测期少于 `min_labels_per_cs` 个的案例研究会
    从图中省略（这是覆盖情况，不是缺陷）。
    """
    import matplotlib.pyplot as plt

    plot_df = horizon_df.with_columns(
        horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
    ).filter(pl.col("horizon_days").is_not_null())
    multi_cs = (
        plot_df.group_by("short_name")
        .len()
        .filter(pl.col("len") >= min_labels_per_cs)["short_name"]
        .to_list()
    )
    plot_df = plot_df.filter(pl.col("short_name").is_in(multi_cs))
    if plot_df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, "No multi-horizon coverage", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    fig, ax = plt.subplots(figsize=figsize, layout="tight")
    if palette is None:
        from utils.style import COLORS

        palette = [
            COLORS["blue"],
            COLORS["amber"],
            COLORS["copper"],
            COLORS["positive"],
            COLORS["negative"],
            COLORS["neutral"],
            COLORS["slate"],
            COLORS["amber_light"],
        ]
    cs_sorted = sorted(plot_df["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        # 按 (horizon_days, label) 排序。HORIZON_DAYS 会将多个标签映射到同一个预测期——fwd_ret_1d 和 fwd_ret_24h 映射到 1.0，
        # fwd_ret_5d 和 fwd_ret_risk_adj_5d 映射到 5.0，fwd_ret_21d、fwd_ret_1m 和 fwd_ret_1m_win 映射到 21.0——因此，同一案例研究
        # 若同时包含一对标签，图上会在同一 x 位置出现两个点，平局时的排序决定折线先连接哪一个。这种平局实际存在，并非假设：2026-09-19 实测，
        # SP500 Eq+Opt 的 deep_learning 统计中同时有 fwd_ret_5d 和 fwd_ret_risk_adj_5d；gbm、linear、tabular_dl 也都将 US Firms 的
        # fwd_ret_1m 与 fwd_ret_1m_win 同时纳入。只按预测期排序会让绘图顺序取决于数据帧的行顺序；目前恰好相同，因此固定平局顺序不会改变任何已提交图表。
        sub = plot_df.filter(pl.col("short_name") == cs).sort(["horizon_days", "label"])
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Horizon (trading days, log scale)")
    ax.set_ylabel("Daily-pooled IC (HAC 95 % CI band)")
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    return fig, ax


def parse_gbm_config(config: str) -> dict:
    """将 GBM `config_name` 解码为 profile / loss / leaves / objective_kind。

    示例
    --------
    >>> parse_gbm_config("leaves_31_huber")
    {"profile": "leaves_31", "loss": "huber", "leaves": 31, "objective_kind": "regression"}
    >>> parse_gbm_config("default_binary")
    {"profile": "default", "loss": "binary", "leaves": None, "objective_kind": "classification"}
    """
    out = {"profile": config, "loss": "unknown", "leaves": None, "objective_kind": "regression"}
    parts = config.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in ("mse", "mae", "huber"):
        out["profile"], out["loss"] = parts
    elif config.endswith("_binary"):
        out["loss"] = "binary"
        out["objective_kind"] = "classification"
        out["profile"] = config.removesuffix("_binary")
    if "leaves_" in out["profile"]:
        with contextlib.suppress(ValueError, IndexError):
            out["leaves"] = int(out["profile"].split("_")[1])
    return out


SYMMETRY_TABLE_SCHEMA: dict[str, pl.DataType] = {
    "short_name": pl.Utf8,
    "reg_label": pl.Utf8,
    "dir_label": pl.Utf8,
    "cls_config": pl.Utf8,
    "cls_score_ic": pl.Float64,
    "cls_score_ic_lo": pl.Float64,
    "cls_score_ic_hi": pl.Float64,
    "cls_score_ic_t": pl.Float64,
    "cls_score_auc": pl.Float64,
    "cls_score_auc_lo": pl.Float64,
    "cls_score_auc_hi": pl.Float64,
    "reg_config": pl.Utf8,
    "reg_score_auc": pl.Float64,
    "n_b": pl.Int64,
    "n_b_days": pl.Int64,
}
"""第 11、12 章对称性表格的列，只在此声明一次。

这里使用完整 schema，而非 ``schema_overrides``：`discover_symmetry_pairs` 可以合理地返回空结果，例如所有声明的配对都被跳过，或该模型族的注册表中没有分类运行。若根据空列表构建数据帧时只指定部分覆盖类型，就不会生成任何字符串列；选择 ``short_name`` 会抛出 ``ColumnNotFoundError``，使这条路径上构成全部输出的跳过原因无法呈现给读者。

两份笔记本共用此定义，因为分别维护的列清单会逐渐不一致，而且测试只有在约定只有一处定义时才能固定它。第 11 章包含 ``n_b_days``，第 12 章不包含；二者都能接受空帧中的额外列，这比维护两份 schema 更省事。
"""


# 回归标签与用于评估它的二元方向标签配对关系，应通过发现获得，而不是在每个绘制交叉评估的章节中各自维护字面列表。字面列表会静默变短：若从一个章节
# 副本中删掉 `us_firm_characteristics: [("fwd_ret_1m", "fwd_class_1m")]`，却保留另一个副本，一个章节就会发布 4 行，另一个发布 3 行，
# 但两者都声称自身列表完整。字面列表无法说明自己缺少什么，因此应发现配对并明确列出跳过项。


def _binary_label_domain(case_study: str, label: str) -> set[int] | None:
    """返回一个标签面的不同取值；文件缺失时返回 None。"""
    path = get_case_study_dir(case_study) / "labels" / f"{label}.parquet"
    if not path.is_file():
        return None
    values = pl.scan_parquet(path).select(pl.col(label)).unique().collect().to_series().drop_nulls()
    return {int(value) for value in values.to_list()}


def _declared_classification_pairs(case_study: str) -> dict[str, str]:
    """按 ``setup.yaml`` 声明返回 ``{direction_label: regression_label}`` 映射。

    从 ``labels.classification_eval_label`` 读取，而不是根据标签名称推断。按名称匹配会错判 9 个案例研究中的 2 个：crypto 将
    ``fwd_dir_8h`` 和 ``fwd_dir_8h_3c`` 都映射到 ``fwd_ret_8h``，因此若依据回归标签后缀生成方向标签，就无法发现三分类标签，也无法报告跳过
    它的原因；本函数正是为避免这一问题而设。
    """
    import yaml

    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.is_file():
        return {}
    with setup_path.open() as handle:
        setup = yaml.safe_load(handle)
    labels = (setup or {}).get("labels") or {}
    declared = labels.get("classification_eval_label") or {}
    return {str(k): str(v) for k, v in declared.items()}


def discover_symmetry_pairs(
    case_studies: Iterable[str], family: str
) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
    """根据声明，按案例研究返回回归标签与二元方向标签的配对。

    当 ``setup.yaml`` 声明了方向标签的 ``classification_eval_label``、此模型族为两个标签都登记了验证预测，且方向标签本身为二元标签面时，
    配对才符合条件。三元方向标签需要多分类 AUC，不属于本次比较范围；因此应检查其取值域并明确跳过，而不是从列表中直接漏掉。

    返回 ``(pairs, skipped)``。每个已声明但不符合条件的候选项都会连同原因出现在 ``skipped`` 中；因此，若比较覆盖的案例研究少于语料总数，
    结果会说明具体缺少哪些案例以及原因，而不会把自身计数误报为完整覆盖。
    """
    pairs: dict[str, list[tuple[str, str]]] = {}
    skipped: list[str] = []
    for case_study in case_studies:
        declared = _declared_classification_pairs(case_study)
        if not declared:
            continue
        db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
        if not db_path.is_file():
            continue
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
            registered = {
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT t.label FROM training_runs t "
                    "JOIN prediction_sets p ON p.training_hash = t.training_hash "
                    "WHERE t.family = ? AND p.split = 'validation'",
                    (family,),
                )
            }
        found: list[tuple[str, str]] = []
        for direction, regression in sorted(declared.items()):
            if direction not in registered or regression not in registered:
                # 这不是缺陷，不值得单独报告：该模型族在此处只是没有运行两个标签中的一个。只有模型族已运行声明配对、但配对仍不符合条件时，才应明确
                # 报告为跳过项。
                continue
            domain = _binary_label_domain(case_study, direction)
            if domain is None:
                skipped.append(f"{case_study}/{direction}: no label surface on disk")
            elif not domain.issubset({0, 1}):
                skipped.append(
                    f"{case_study}/{direction}: domain {sorted(domain)} is not binary, "
                    "a multi-class AUC is out of scope here"
                )
            else:
                found.append((regression, direction))
        if found:
            pairs[case_study] = found
    return pairs, skipped
