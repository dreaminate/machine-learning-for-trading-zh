"""测试 ``case_studies/utils/cv_window.py`` 的 P2.6 修正（#2471）。

覆盖范围：

1. ``setup.yaml`` 缺少 ``label_buffer`` 时，``_fold_splits`` 抛出
   ``ValueError``，并提供 "Add buffer to labels.buffer..." 修复提示；恢复与
   ``utils.modeling.load_modeling_dataset`` 一致的显式失败契约。
2. ``_fold_splits`` 从 parquet schema 检测时间列，优先 ``timestamp``，否则使用
   ``date``；尚未迁移到规范 ``timestamp`` 列名的旧 parquet 不会因
   ``ColumnNotFoundError`` 崩溃。
3. 标签 parquet 不存在时，``_fold_splits`` 仍返回 ``None``，保持原契约。
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml


@pytest.fixture
def isolated_case_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """通过 ``ML4T_OUTPUT_DIR`` 将 ``get_case_study_dir`` 重定向到 ``tmp_path``。

    同时清空 ``_fold_splits``、``_load_setup_yaml`` 与 ``_holdout_window`` 的 LRU
    缓存，避免不同测试运行之间泄漏案例状态。
    """
    monkeypatch.setenv("ML4T_OUTPUT_DIR", str(tmp_path))

    from case_studies.utils import cv_window

    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    cv_window._holdout_window.cache_clear()
    yield tmp_path
    cv_window._fold_splits.cache_clear()
    cv_window._load_setup_yaml.cache_clear()
    cv_window._holdout_window.cache_clear()


def _seed_setup_yaml(cs_dir: Path, *, with_buffer: bool, label: str) -> None:
    cs_dir.mkdir(parents=True, exist_ok=True)
    cfg = cs_dir / "config"
    cfg.mkdir(exist_ok=True)
    setup: dict = {
        "strategy_id": cs_dir.name,
        "labels": {"primary": label},
        "evaluation": {
            "n_splits": 2,
            "train_size": "1Y",
            "val_size": "6M",
            "holdout_start": "2023-01-01",
            "holdout_end": "2023-12-31",
            "calendar": "NYSE",
            "periods_per_year": 252,
        },
    }
    if with_buffer:
        setup["labels"]["buffer"] = "21D"
    (cfg / "setup.yaml").write_text(yaml.safe_dump(setup))


def _seed_label_parquet(cs_dir: Path, *, label: str, date_col: str) -> None:
    """写入使用指定时间列名的最小标签 parquet。"""
    labels_dir = cs_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    dates = pl.date_range(start=date(2020, 1, 1), end=date(2023, 12, 31), interval="1d", eager=True)
    df = pl.DataFrame(
        {
            date_col: dates,
            "symbol": ["AAA"] * len(dates),
            label: [0.01] * len(dates),
        }
    )
    df.write_parquet(labels_dir / f"{label}.parquet")


def test_missing_label_buffer_raises_with_actionable_hint(
    isolated_case_study: Path,
) -> None:
    """``setup.yaml`` 缺少 ``labels.buffer`` 时必须显式抛出异常。"""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_missing_buffer"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=False, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="timestamp")

    with pytest.raises(ValueError, match=r"No explicit label buffer found for 'fwd_ret_21d'"):
        _fold_splits(cs, "fwd_ret_21d")


def test_missing_label_parquet_returns_none(isolated_case_study: Path) -> None:
    """没有 parquet 表示无法推导折，仍应返回 ``None``。"""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_no_parquet"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    # 注意：此处不写入 parquet

    assert _fold_splits(cs, "fwd_ret_21d") is None


def test_schema_detection_picks_timestamp_column(isolated_case_study: Path) -> None:
    """包含 ``timestamp`` 列的规范 schema parquet 应能解析出折。"""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_ts"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="timestamp")

    splits = _fold_splits(cs, "fwd_ret_21d")
    assert splits is not None
    assert len(splits) >= 1
    fold_id, val_start, val_end = splits[0]
    assert fold_id == 0
    assert isinstance(val_start, date) and isinstance(val_end, date)
    assert val_start <= val_end


def test_schema_detection_falls_back_to_date_column(
    isolated_case_study: Path,
) -> None:
    """使用旧版 ``date`` 列的 parquet 仍应可用，不触发 ``ColumnNotFoundError``。"""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_date"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    _seed_label_parquet(cs_dir, label="fwd_ret_21d", date_col="date")

    splits = _fold_splits(cs, "fwd_ret_21d")
    assert splits is not None
    assert len(splits) >= 1


def test_schema_without_timestamp_or_date_raises(
    isolated_case_study: Path,
) -> None:
    """parquet 同时缺少 ``timestamp`` 与 ``date`` 时，必须抛出可定位问题的异常。"""
    from case_studies.utils.cv_window import _fold_splits

    cs = "test_cs_no_time_col"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label="fwd_ret_21d")
    # 写入同时不含两种时间列的 parquet
    labels_dir = cs_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"symbol": ["AAA"], "fwd_ret_21d": [0.01]}).write_parquet(
        labels_dir / "fwd_ret_21d.parquet"
    )

    with pytest.raises(ValueError, match=r"neither 'timestamp' nor 'date'"):
        _fold_splits(cs, "fwd_ret_21d")
