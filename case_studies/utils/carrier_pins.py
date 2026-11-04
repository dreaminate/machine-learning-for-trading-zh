"""管理由所有者指定的 carrier 固定项，并从注册表解析 carrier 身份。"""

from __future__ import annotations

import sqlite3
from functools import cache
from pathlib import Path

import polars as pl

from utils.paths import get_case_study_dir

# 这些值由各案例研究的所有者维护。调用方应导入此映射，而非复制值或将其转换成
# 针对配置名称的筛选条件。
#
# 固定项会以事先声明的选择覆盖文档规定的规则——验证集回测 Sharpe 最高者。只有当
# 所有者有不依赖于查看结果的理由时才加入。每次重建案例研究扫描后，都必须手动重新
# 推导固定值，因为回测哈希涵盖整个策略规格，而重建会生成新哈希。因此，默认状态
# 应当是没有固定项：未在此列出的案例按规则选择，无需维护。
#
# `us_firm_characteristics` 曾有一个条目，直到 2026-08-25 删除；当时已没有充分理由
# 保留它。重建后它没有匹配到任何行，导致该案例策略分析的首个实质性单元中
# `resolve_canonical_rank1_lineage` 抛出异常。唯一说得通的替代值就是规则本身已经
# 选出的值：这种固定项没有覆盖任何内容，之后也会再次过时。
#
# `sp500_options` 是最后一个条目，也于 2026-09-01 以同样方式移除。该值来自原始
# 发布版本，没有说明理由；扫描重建后，它未匹配到任何行，导致 `select_best_model`
# 在 holdout 运行前就抛出异常。唯一可推导的替代值只能从当前结果中读取，而文档
# 规定固定项不能这样确定。现在映射为空，正如上一段所述，这是正常状态。
CARRIER_PINS: dict[str, str] = {}


def carrier_pin(case_study: str) -> str | None:
    """若有所有者指定的验证回测哈希前缀，则返回该前缀。"""
    return CARRIER_PINS.get(case_study)


@cache
def _carrier_config_name(case_study: str, db_path_str: str) -> str:
    pin = carrier_pin(case_study)
    if pin is None:
        raise ValueError(f"No carrier pin is configured for {case_study}")

    db_path = Path(db_path_str)
    if not db_path.exists():
        raise FileNotFoundError(f"Carrier registry does not exist: {db_path}")

    with sqlite3.connect(str(db_path)) as db:
        rows = db.execute(
            """
            SELECT DISTINCT t.config_name
            FROM backtest_runs b
            JOIN prediction_sets p ON p.prediction_hash = b.prediction_hash
            JOIN training_runs t ON t.training_hash = p.training_hash
            WHERE b.backtest_hash LIKE ?
            """,
            (pin + "%",),
        ).fetchall()
    names = {row[0] for row in rows if row[0] is not None}
    if len(names) != 1:
        raise RuntimeError(
            f"Carrier pin {pin!r} for {case_study} resolved to {sorted(names)!r}; "
            "expected exactly one config_name"
        )
    return names.pop()


def carrier_config_name(case_study: str, db_path: Path | None = None) -> str:
    """将固定项解析为模型配置，避免重复维护所有者的选择。"""
    path = db_path or (get_case_study_dir(case_study) / "run_log" / "registry.db")
    return _carrier_config_name(case_study, str(path.resolve()))


def filter_to_carrier_config(
    df: pl.DataFrame,
    case_study: str,
    *,
    db_path: Path | None = None,
) -> pl.DataFrame:
    """将候选数据框筛选为固定模型；若配置漂移则拒绝通过。"""
    if carrier_pin(case_study) is None or df.is_empty():
        return df
    if "config_name" not in df.columns:
        raise pl.exceptions.ColumnNotFoundError(
            f"config_name is required to apply carrier pin for {case_study}"
        )
    name = carrier_config_name(case_study, db_path)
    pinned = df.filter(pl.col("config_name") == name)
    if pinned.is_empty():
        raise ValueError(
            f"Carrier config {name!r} for {case_study} is absent after candidate filters"
        )
    return pinned


def prioritize_carrier_hash(df: pl.DataFrame, case_study: str) -> pl.DataFrame:
    """将固定行置于首位并保留回退候选；无法确认时拒绝继续。"""
    pin = carrier_pin(case_study)
    if pin is None or df.is_empty():
        return df
    if "backtest_hash" not in df.columns:
        raise pl.exceptions.ColumnNotFoundError(
            f"backtest_hash is required to apply carrier pin for {case_study}"
        )
    is_pinned = pl.col("backtest_hash").str.starts_with(pin)
    if df.filter(is_pinned).is_empty():
        raise ValueError(f"Carrier pin {pin!r} for {case_study} is absent after candidate filters")
    return pl.concat([df.filter(is_pinned), df.filter(~is_pinned)], how="vertical")
