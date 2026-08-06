"""用于回测切片的规范 (cs, label, split) 窗口。

该模块是回测日收益 parquet 日期覆盖范围的唯一事实来源。

Validation 窗口 = 所有 CV fold 的 val_start/val_end 并集，即 (最早开始, 最晚结束)。
Holdout 窗口 = setup.yaml.evaluation.{holdout_start, holdout_end}。

同一 (cs, label, split) 下所有策略使用相同窗口。该处理具备幂等性：
对已切片 parquet 再次运行 ``run_backtest`` 不会产生变化。
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml

from utils.paths import get_case_study_dir

Split = Literal["validation", "holdout"]


def _to_date(x) -> date:
    if isinstance(x, date) and not isinstance(x, datetime):
        return x
    if isinstance(x, datetime):
        return x.date()
    return datetime.fromisoformat(str(x)[:19]).date()


@lru_cache(maxsize=32)
def _load_setup_yaml(case_study: str) -> dict | None:
    """缓存解析 ``case_studies/<cs>/config/setup.yaml`` 的结果。

    ``_fold_splits`` 和 ``_holdout_window`` 都会调用该函数，
    ``generate_cv_splits → load_evaluation_config`` 也会间接调用。文件虽小，
    但重复解析 O(K_labels × N_runs) 次没有必要。文件缺失时返回 ``None``。
    """
    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    if not setup_path.exists():
        return None
    return yaml.safe_load(setup_path.read_text())


@lru_cache(maxsize=128)
def _fold_splits(case_study: str, label: str) -> tuple[tuple[int, date, date], ...] | None:
    """以 ((fold_id, val_start, val_end), ...) 返回所有 CV fold。

    数据来源与 canonical_window 相同。返回不可变且可哈希的 tuple-of-tuples，
    便于 lru_cache 缓存。标签工件缺失、无法推导 fold 时返回 ``None``。
    若标签已有 parquet 但配置缺少 ``label_buffer``，则抛出 ``ValueError``，
    并给出与 :func:`utils.modeling.load_modeling_dataset` 相同的修复提示。
    这是显式失败约定：配置漂移必须报错，不能在下游静默降级为根据预测最小值
    和最大值推导窗口。

    推导 fold 时只读取标签 parquet 的时间列。``generate_cv_splits`` 能识别
    交易日历，并且只使用唯一时间戳，详见其 docstring。函数检查 schema，
    优先选取 ``timestamp``，否则选取 ``date``，与 ``load_us_equities`` 和
    ``load_sp500_daily_bars`` 保持一致；不需要执行完整的特征、标签与时序连接。
    """
    import logging

    import polars as pl

    from utils.artifact_specs import load_label_spec, resolve_label_buffer, resolve_storage_path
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

    ts_df = pl.scan_parquet(label_path).select(date_col).unique().sort(date_col).collect()
    splits = generate_cv_splits(
        ts_df,
        case_study_id=case_study,
        label_buffer=label_buffer,
        date_col=date_col,
    )
    out = tuple((i, _to_date(s["val_start"]), _to_date(s["val_end"])) for i, s in enumerate(splits))
    return out if out else None


def _validation_window_for_label(case_study: str, label: str) -> tuple[date, date] | None:
    """根据 CV fold 返回 validation 窗口：min(val_start) 至 max(val_end)。"""
    splits = _fold_splits(case_study, label)
    if splits is None:
        return None
    starts = [s[1] for s in splits]
    ends = [s[2] for s in splits]
    return min(starts), max(ends)


def fold_boundaries(case_study: str, label: str) -> list[dict] | None:
    """公开读取 fold 边界：``[{fold, val_start, val_end}, ...]``。

    当 daily_returns 只含 validation 数据时，应使用该函数，不要调用
    ``generate_cv_splits(daily_returns, ...)``。如果案例 CV 配置的 train_size
    大于 validation 窗口，后者会失败，例如在 8 年 validation 期间上设置
    ``train_size=10Y``。该函数与 canonical_window 使用同一数据源，因此 fold ID
    保持稳定。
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
    """返回逐 (cs, label, split) 的 daily_returns parquet 日期范围。

    无法推导时返回 None，例如标签没有 CV fold 或未配置 holdout。调用方必须将
    None 解释为“跳过切片”。
    """
    if split == "holdout":
        return _holdout_window(case_study)
    return _validation_window_for_label(case_study, label)


def lookup_split(case_study: str, prediction_hash: str) -> Split | None:
    """从 registry 解析 prediction_hash 所属的 split。

    以下情况返回 None：
      - registry 数据库不存在
      - 找不到 prediction_hash
      - 已存 split 不属于 {"validation", "holdout"}，例如 NULL、空字符串或
        schema 漂移产生的 "oos"

    调用方必须自行决定处理方式，不能默认使用 "validation"。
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
