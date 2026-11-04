"""回测切片所用的 (cs, label, split) 规范时间窗口。

本模块是回测日收益 parquet 应覆盖日期范围的唯一来源。

验证窗口 = CV 各折 val_starts/val_ends 的并集 → (最早开始日期, 最晚结束日期)。
留出窗口 = setup.yaml.evaluation.{holdout_start, holdout_end}。

同一 (cs, label, split) 下的每个策略使用相同窗口。操作具有幂等性——对已切片的 parquet 再次运行
``run_backtest`` 不会产生变化。
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from datetime import date, datetime, time
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
import yaml

from utils.paths import get_case_study_dir

Split = Literal["validation", "holdout"]

_LEGACY_TEMPORAL_FOLD_ROUTES = {
    "cme_futures": ("primary_label", False),
    "crypto_perps_funding": ("primary_label", True),
    "etfs": ("primary_label", True),
    "fx_pairs": ("primary_label", False),
    "nasdaq100_microstructure": ("primary_label", True),
    "sp500_equity_option_analytics": ("primary_label", True),
    "sp500_options": ("financial", False),
    "us_equities_panel": ("primary_label", True),
}
_TEMPORAL_FOLD_FIELDS = ("fold", "train_start", "train_end", "val_start", "val_end")


def _to_date(x) -> date:
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if isinstance(x, datetime):
        return x.date()
    return datetime.fromisoformat(str(x)[:19]).date()


class IntradayFoldBoundaryError(ValueError):
    """折边界含有具体时刻，因此不能视作日历日期。

    这是 `ValueError` 的子类，因此现有在 :func:`modeling_fold_boundaries` 外捕获
    `ValueError` 的调用方行为不变。设置此类是为了让调用方能将此错误与该调用路径上另一种
    `ValueError` 区分开来：若标签已有 parquet 却没有声明 buffer，`_derive_modeling_splits`
    会拒绝继续处理；这种配置错误必须暴露，不能被调用方吞掉。
    """


def fold_boundary_date(boundary: Any) -> date:
    """将折边界转换为日跨度所用的日历日期。

    :func:`generate_cv_splits` 使用 pandas ``DatetimeIndex`` 为标签时间轴建立索引，因此它返回
    的每个边界——也就是 :func:`modeling_fold_boundaries` 传递的每个边界——都是 ``Timestamp``，
    与标签 parquet 中存储的 dtype 无关。``str()`` 将其转换为 ``2020-01-06 00:00:00``，而日期解析器
    无法接受该格式；若调用方将边界保存为文本，再用它重建筛选条件，就会报错而不是得到数据行。
    在这里一次性转换，才能保证时间跨度与其筛选的日期列可比较。

    边界若包含时刻，则直接拒绝，而不是截断。调用 :func:`modeling_fold_boundaries` 的案例研究都使
    用日频日历，因此其时间跨度无法表示一天中的具体时刻。日内产物使用
    :func:`temporal_artifact_fold_boundaries`，该函数保留生产方给出的边界精度。
    """
    if isinstance(boundary, datetime):
        clock = boundary.time()
    elif isinstance(boundary, date):
        clock = time.min
    else:
        clock = datetime.fromisoformat(str(boundary)).time()
    if clock != time.min:
        raise IntradayFoldBoundaryError(
            f"fold boundary {boundary!r} carries a time of day; the spans that read it are "
            "daily, so truncating it would move the fold"
        )
    return _to_date(boundary)


@lru_cache(maxsize=32)
def _load_setup_yaml(case_study: str) -> dict | None:
    """缓存解析 ``case_studies/<cs>/config/setup.yaml`` 的结果。

    ``_fold_splits`` 和 ``_holdout_window`` 都会调用本函数（也会经由
    ``generate_cv_splits → load_evaluation_config`` 间接调用）；文件虽小，但重复解析
    O(K_labels × N_runs) 次是无谓开销。文件不存在时返回 ``None``。
    """
    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        return None
    return yaml.safe_load(setup_path.read_text())


def _derive_modeling_splits(case_study: str, label: str) -> list[dict] | None:
    """根据标签时间轴推导完整的规范建模折。

    若标签产物本身缺失（无法推导折），则返回 ``None``。若标签已有 parquet 却缺少
    ``label_buffer``，则视为配置错误，并抛出 ``ValueError``，提供与
    :func:`utils.modeling.load_modeling_dataset` 相同的可操作提示（明确报错的约定：配置漂移必须
    显示为错误，不能在下游静默退化为基于预测时间范围最小值/最大值的回退方案）。

    只读取标签 parquet 的时间列来推导折。``generate_cv_splits`` 能识别日历，只使用唯一时间戳
    （见其文档）。函数会检查 schema，优先选择 ``timestamp``，否则选择 ``date``（与
    ``load_us_equities`` / ``load_sp500_daily_bars`` 一致）；无需执行特征、标签和时序数据之间的完整连接。
    """
    import logging

    import polars as pl

    from utils.artifact_specs import (
        load_label_spec,
        resolve_label_buffer,
        resolve_label_buffer_unit,
        resolve_label_horizon,
        resolve_storage_path,
    )
    from utils.cv_splits import generate_cv_splits

    logger = logging.getLogger(__name__)

    try:
        label_spec = load_label_spec(case_study, label)
        label_path = resolve_storage_path(case_study, label_spec, f"labels/{label}.parquet")
    except (KeyError, FileNotFoundError) as e:
        logger.debug("_fold_splits(%s, %s): no folds (%s)", case_study, label, e)
        return None

    if not label_path.exists():
        logger.debug(
            "_fold_splits(%s, %s): label parquet missing at %s",
            case_study,
            label,
            label_path,
        )
        return None

    setup = _load_setup_yaml(case_study)
    label_buffer = resolve_label_buffer(case_study, label, setup)
    if not label_buffer:
        raise ValueError(
            f"No explicit label buffer found for '{label}' in "
            f"case_studies/{case_study}/config/setup.yaml. "
            f"Add buffer to labels.buffer (primary) or labels.variant_buffers (variants)."
        )

    schema_names = pl.scan_parquet(label_path).collect_schema().names()
    if "timestamp" in schema_names:
        date_col = "timestamp"
    elif "date" in schema_names:
        date_col = "date"
    else:
        raise ValueError(
            f"Label parquet for '{label}' in case_study '{case_study}' "
            f"({label_path}) has neither 'timestamp' nor 'date' column. "
            f"Found: {schema_names}. Canonical schema requires 'timestamp'."
        )

    ts_df = cast(
        pl.DataFrame,
        pl.scan_parquet(label_path).select(date_col).unique().sort(date_col).collect(),
    )
    splits = generate_cv_splits(
        ts_df,
        case_study_id=case_study,
        label_buffer=label_buffer,
        outcome_horizon=resolve_label_horizon(case_study, label, setup),
        date_col=date_col,
    # 已声明的边界必须与拟合时采用相同方式推导，否则 `utils/modeling.py` 和此解析器对 buffer 的计数口径
    # 就会不一致，注册表就会记录没有任何模型实际拟合过的折。
        buffer_unit=resolve_label_buffer_unit(case_study, label, setup),
    )
    return splits or None


@lru_cache(maxsize=128)
def _fold_splits(case_study: str, label: str) -> tuple[tuple[int, date, date], ...] | None:
    """按 ``((fold_id, val_start, val_end), ...)`` 形式返回所有 CV 折。"""
    splits = _derive_modeling_splits(case_study, label)
    if splits is None:
        return None
    return tuple(
        (int(split["fold"]), _to_date(split["val_start"]), _to_date(split["val_end"]))
        for split in splits
    )


def modeling_fold_boundaries(case_study: str, label: str) -> list[dict] | None:
    """返回特征生产方所需的完整训练集和验证集边界。"""
    splits = _derive_modeling_splits(case_study, label)
    if splits is None:
        return None
    return [
        {
            "fold": int(split["fold"]),
            "train_start": fold_boundary_date(split["train_start"]),
            "train_end": fold_boundary_date(split["train_end"]),
            "val_start": fold_boundary_date(split["val_start"]),
            "val_end": fold_boundary_date(split["val_end"]),
        }
        for split in splits
    ]


def validated_temporal_folds(raw_folds: Any, *, source: str) -> list[dict[str, Any]]:
    """返回已声明的折几何结构；若拒绝，则指出错误声明的来源。

    将其设为公开函数，是为了让生产方在写入声明前，使用消费者读取时同一套规则进行校验
    （见 :func:`write_model_based`）。若几何结构只在读取端校验失败，问题就会在数小时后的笔记本中
    暴露，而届时机器上已没有生成该结构的数据帧。
    """
    if not isinstance(raw_folds, list) or not raw_folds:
        raise ValueError(f"{source} has no temporal fold geometry")
    folds: list[dict[str, Any]] = []
    for raw in raw_folds:
        if not isinstance(raw, dict) or any(field not in raw for field in _TEMPORAL_FOLD_FIELDS):
            raise ValueError(f"{source} has invalid temporal fold geometry")
        folds.append(
            {
                field: int(raw[field]) if field == "fold" else raw[field]
                for field in _TEMPORAL_FOLD_FIELDS
            }
        )
    if len({fold["fold"] for fold in folds}) != len(folds):
        raise ValueError(f"{source} has duplicate temporal fold ids")
    return folds


def temporal_artifact_fold_boundaries(
    case_study: str,
    primary_label: str,
    artifact_path: str | Path,
) -> list[dict[str, Any]]:
    """读取生产方的折元数据，或复现锁定的 Stage 04 生产流程。"""
    from case_studies.utils.artifact_digest import sidecar_path
    from utils.artifact_specs import (
        load_feature_spec,
        load_label_spec,
        resolve_label_buffer,
        resolve_label_buffer_unit,
        resolve_label_horizon,
    )
    from utils.cv_splits import generate_cv_splits

    artifact_path = Path(artifact_path)
    metadata_path = sidecar_path(artifact_path)
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text())
        if "fold_geometry" in metadata:
            return validated_temporal_folds(
                metadata["fold_geometry"],
                source=str(metadata_path),
            )

    route = _LEGACY_TEMPORAL_FOLD_ROUTES.get(case_study)
    if route is None:
        raise ValueError(
            f"no verified legacy temporal-fold resolver exists for case study {case_study!r}"
        )
    timeline_source, include_outcome_horizon = route
    setup = _load_setup_yaml(case_study) or {}
    label_buffer = resolve_label_buffer(case_study, primary_label, setup)
    if not label_buffer:
        raise ValueError(f"no label buffer configured for primary label {primary_label!r}")

    if timeline_source == "financial":
        timeline_spec = load_feature_spec(case_study, "financial")
        fallback = "features/financial.parquet"
    else:
        timeline_spec = load_label_spec(case_study, primary_label)
        fallback = f"labels/{primary_label}.parquet"
    relative_path = str((timeline_spec or {}).get("storage", {}).get("path", fallback))
    timeline_path = artifact_path.parent.parent / relative_path
    if not timeline_path.is_file():
        raise FileNotFoundError(timeline_path)

    import polars as pl

    schema = pl.scan_parquet(timeline_path).collect_schema()
    date_col = "timestamp" if "timestamp" in schema else "date"
    timeline = cast(
        pl.DataFrame,
        pl.scan_parquet(timeline_path).select(date_col).unique().collect(),
    )
    split_kwargs: dict[str, Any] = {
        "case_study_id": case_study,
        "label_buffer": label_buffer,
        "date_col": date_col,
        "buffer_unit": resolve_label_buffer_unit(case_study, primary_label, setup),
    }
    if include_outcome_horizon:
        split_kwargs["outcome_horizon"] = resolve_label_horizon(case_study, primary_label, setup)
    folds = generate_cv_splits(timeline, **split_kwargs)
    return validated_temporal_folds(
        folds,
        source=f"legacy Stage 04 route for {case_study}",
    )


def configured_labels(case_study: str) -> list[str]:
    """返回案例研究配置的所有标签，并将主标签放在首位。"""
    setup = _load_setup_yaml(case_study) or {}
    labels = setup.get("labels", {}) or {}
    primary = labels.get("primary")
    variants = list(labels.get("variants", []) or [])
    return ([primary] if primary else []) + [v for v in variants if v != primary]


def assert_variant_folds_are_out_of_sample(
    case_study: str,
    primary_label: str,
    *,
    variants: Sequence[str] | None = None,
) -> list[dict]:
    """主标签的第 F 折停止训练后，每个变体标签的第 F 折都必须开始验证。

    Stage 04 产物包含一组折，按主标签的几何结构构建；使用变体标签训练的模型会按 ``fold`` id
    读取该产物。因此，它读取的第 F 折数值是使用截至主标签 ``train_end`` 的数据拟合的。变体标签
    自身的验证窗口必须在那之后开始，否则模型评分时会使用特征已经见过的交易时段：

        variant.val_start > primary.train_end,  per fold, per configured variant

    此前没有任何检查验证这一条件。2026-08-09 对八个 Stage 04 案例研究进行测量，共有
    20 个变体标签，未发现违反条件的情况，因此当前没有产物泄漏；缺少的是在标签 buffer 变化时
    能够发现问题的检查。在会执行断言的两个笔记本中，只有 sp500_equity_option_analytics 测试此
    性质；fx_pairs 比较的是外层范围
    （``variant.train_start >= primary.train_start and variant.val_end <= primary.val_end``），没有读取
    ``val_start``，即使几何结构泄漏也会通过。

    **比较时间戳，而不是日期。** 若按日期精度比较，nasdaq100_microstructure 的某一折会被误判为
    违反条件：变体折日期为 2020-12-29，主标签折日期也是 2020-12-29；但 bar 的频率是分钟级，拟合
    在 15:22 结束，变体的验证在 15:38 开始。

    每个 (label, fold) 返回一行并记录间隔，因此笔记本可以展示刚刚检查的内容。若变体标签没有
    parquet，则跳过该标签，生产方也是这样处理的。
    """
    primary = _derive_modeling_splits(case_study, primary_label)
    if primary is None:
        raise ValueError(
            f"No folds derivable for the primary label '{primary_label}' of "
            f"'{case_study}', so no variant geometry can be checked against it."
        )
    by_fold = {int(s["fold"]): s for s in primary}

    if variants is None:
        variants = [x for x in configured_labels(case_study) if x != primary_label]

    rows: list[dict] = []
    violations: list[str] = []
    for label in variants:
        splits = _derive_modeling_splits(case_study, label)
        if splits is None:
            continue
        for split in splits:
            fold = int(split["fold"])
            if fold not in by_fold:
                violations.append(f"{label} fold {fold} has no counterpart in {primary_label}")
                continue
            fit_end = pd.Timestamp(by_fold[fold]["train_end"])
            val_start = pd.Timestamp(split["val_start"])
            rows.append(
                {
                    "label": label,
                    "fold": fold,
                    f"{primary_label} train_end": fit_end,
                    "val_start": val_start,
                    "gap": val_start - fit_end,
                }
            )
            if val_start <= fit_end:
                violations.append(
                    f"{label} fold {fold}: validation opens {val_start}, and the features "
                    f"for that fold were fit through {fit_end}"
                )

    if violations:
        raise AssertionError(
            "the artifact's per-fold estimation windows reach into a variant label's "
            "validation span, so a model reading fold F by id is scored on sessions its "
            "features already saw: " + "; ".join(violations)
        )
    return rows


def _validation_window_for_label(case_study: str, label: str) -> tuple[date, date] | None:
    """CV 折的验证窗口：min(val_start) → max(val_end)。"""
    splits = _fold_splits(case_study, label)
    if splits is None:
        return None
    starts = [s[1] for s in splits]
    ends = [s[2] for s in splits]
    return min(starts), max(ends)


def fold_boundaries(case_study: str, label: str) -> list[dict] | None:
    """折边界的公开访问函数，返回 ``[{fold, val_start, val_end}, ...]``。

    当 daily_returns 只有验证集数据时，请使用本函数，而不是调用
    ``generate_cv_splits(daily_returns, ...)``。对于 CV 配置中 train_size 大于验证窗口的案例研究，
    后一种路径会失败（例如在 8 年验证期上要求 ``train_size=10Y``）。本函数与 canonical_window
    辅助函数使用相同数据源，因此 fold ID 保持稳定。
    """
    splits = _fold_splits(case_study, label)
    if splits is None:
        return None
    return [{"fold": fold, "val_start": vs, "val_end": ve} for fold, vs, ve in splits]


@lru_cache(maxsize=32)
def _holdout_window(case_study: str) -> tuple[date, date] | None:
    setup = _load_setup_yaml(case_study)
    if setup is None:
        return None
    e = setup.get("evaluation", {})
    hs, he = e.get("holdout_start"), e.get("holdout_end")
    if hs is None or he is None:
        return None
    return _to_date(hs), _to_date(he)


def canonical_window(
    case_study: str,
    label: str,
    *,
    split: Split = "validation",
) -> tuple[date, date] | None:
    """daily_returns parquet 对应的每个 (cs, label, split) 日期范围。

    若无法推导（例如标签没有 CV 折、未配置留出窗口等），则返回 None。调用方必须将 None 处理为
    “跳过切片”。
    """
    if split == "holdout":
        return _holdout_window(case_study)
    return _validation_window_for_label(case_study, label)


def lookup_split(case_study: str, prediction_hash: str) -> Split | None:
    """根据注册表确定 prediction_hash 对应的拆分。

    以下情况返回 None：
      - 注册表数据库不存在
      - 找不到该 prediction_hash
      - 存储的拆分值不属于 {"validation", "holdout"}
        （NULL、空字符串或 "oos" 等 schema 漂移值）。调用方必须自行决定如何处理，不能默认是
        "validation"。
    """
    db = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db.exists():
        return None
    con = sqlite3.connect(str(db))
    try:
        row = con.execute(
            "SELECT split FROM prediction_sets WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()
    finally:
        con.close()
    if row is None:
        return None
    if row[0] == "holdout":
        return "holdout"
    if row[0] == "validation":
        return "validation"
    return None
