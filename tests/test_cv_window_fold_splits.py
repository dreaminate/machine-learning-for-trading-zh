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

from datetime import date, datetime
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


def _seed_setup_yaml(
    cs_dir: Path,
    *,
    with_buffer: bool,
    label: str,
    horizon: str | None = None,
) -> None:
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
    if horizon is not None:
        setup["labels"]["horizons"] = {label: horizon}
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


def test_fold_splits_uses_outcome_horizon_for_holdout_boundary(
    isolated_case_study: Path,
) -> None:
    """A conservative train gap must not truncate the validation outcome window."""
    from case_studies.utils.cv_window import _fold_splits
    from utils.cv_splits import generate_cv_splits

    cs = "test_cs_distinct_horizon"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(
        cs_dir,
        with_buffer=True,
        label=label,
        horizon="5D",
    )
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    splits = _fold_splits(cs, label)
    expected = generate_cv_splits(
        pl.read_parquet(cs_dir / "labels" / f"{label}.parquet"),
        case_study_id=cs,
        label_buffer="21D",
        outcome_horizon="5D",
    )

    assert splits is not None
    assert max(split[2] for split in splits) == max(split["val_end"].date() for split in expected)


def test_modeling_fold_boundaries_match_consumer_order(
    isolated_case_study: Path,
) -> None:
    """Feature producers must receive the same fold IDs as model consumers."""
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_producer_consumer_folds"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(
        cs_dir,
        with_buffer=True,
        label=label,
        horizon="5D",
    )
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    producer = modeling_fold_boundaries(cs, label)

    assert producer is not None
    assert [split["fold"] for split in producer] == [0, 1]
    assert producer[0]["val_start"] < producer[1]["val_start"]
    assert producer[0]["train_end"] < producer[0]["val_start"]
    assert producer[1]["train_end"] < producer[1]["val_start"]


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


def test_a_fold_boundary_survives_the_trip_into_a_polars_date_filter(
    isolated_case_study: Path,
) -> None:
    """A fold span must still select the sessions it names after it reaches polars.

    ``generate_cv_splits`` indexes the label timeline with a pandas ``DatetimeIndex``, so every
    boundary it hands back is a ``Timestamp`` regardless of whether the parquet stored ``Date`` or
    ``Datetime``. ``str()`` on one is ``2020-01-06 00:00:00``, and a consumer that stores the
    boundary as text and rebuilds the filter with ``str.to_date`` gets a ``ComputeError`` instead
    of rows: that is what stopped ``sp500_equity_option_analytics/04_model_based_features``.
    ``fold_boundary_date`` is the one conversion, so the span stays a calendar date the whole way.
    """
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_fold_boundary_into_polars"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label=label, horizon="5D")
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    folds = modeling_fold_boundaries(cs, label)
    assert folds is not None
    fold = folds[0]
    start = fold["val_start"]
    end = fold["val_end"]
    assert isinstance(start, date) and not isinstance(start, datetime)

    sessions = pl.DataFrame(
        {"timestamp": pl.date_range(date(2015, 1, 1), date(2024, 12, 31), "1d", eager=True)}
    )
    selected = sessions.filter(
        (pl.col("timestamp") >= pl.lit(start, dtype=pl.Date))
        & (pl.col("timestamp") <= pl.lit(end, dtype=pl.Date))
    )["timestamp"]

    assert selected.min() == start
    assert selected.max() == end


def test_fold_boundary_date_refuses_a_boundary_carrying_a_time_of_day() -> None:
    """Dropping a time of day would silently move the span, so the conversion refuses instead.

    The feature producers that use this conversion write daily spans. Intraday artifacts retain
    their timestamps through ``temporal_artifact_fold_boundaries`` instead.
    """
    import pandas as pd

    from case_studies.utils.cv_window import fold_boundary_date

    assert fold_boundary_date(pd.Timestamp("2020-01-06")) == date(2020, 1, 6)
    assert fold_boundary_date(date(2020, 1, 6)) == date(2020, 1, 6)
    assert fold_boundary_date("2020-01-06") == date(2020, 1, 6)

    with pytest.raises(ValueError, match="time of day"):
        fold_boundary_date(pd.Timestamp("2020-01-06 09:30:00"))
    with pytest.raises(ValueError, match="time of day"):
        fold_boundary_date("2020-01-06 00:00:00.500000")


def test_a_fold_end_is_comparable_to_the_holdout_start_the_configuration_states(
    isolated_case_study: Path,
) -> None:
    """An evaluation notebook seals its folds by comparing the latest fold end to the holdout.

    ``setup.yaml`` states ``evaluation.holdout_start`` as a calendar date and the fold generator
    returns pandas ``Timestamp`` boundaries, and Python refuses that comparison outright rather
    than answering it. So the seal - the check that no validation window reaches the holdout -
    raised a ``TypeError`` instead of passing or failing, which is what stopped
    ``sp500_equity_option_analytics/05_evaluation``. Both sides have to be calendar dates for the
    seal to mean anything.
    """
    from case_studies.utils.cv_window import modeling_fold_boundaries

    cs = "test_cs_fold_end_against_holdout"
    label = "fwd_ret_5d"
    cs_dir = isolated_case_study / cs
    _seed_setup_yaml(cs_dir, with_buffer=True, label=label, horizon="5D")
    _seed_label_parquet(cs_dir, label=label, date_col="timestamp")

    setup = yaml.safe_load((cs_dir / "config" / "setup.yaml").read_text())
    holdout_start = date.fromisoformat(str(setup["evaluation"]["holdout_start"]))

    folds = modeling_fold_boundaries(cs, label)
    assert folds is not None
    latest_end = max(f["val_end"] for f in folds)

    assert latest_end < holdout_start
