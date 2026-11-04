"""针对期权评估中仅限验证集的时间对齐进行回归测试。"""

from __future__ import annotations

import ast
import os
from datetime import date, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

from utils.cv_splits import generate_cv_splits

NOTEBOOK = Path("case_studies/sp500_options/05_evaluation.py")
JOIN_COLS = ["timestamp", "symbol"]


def _load_alignment_function():
    """Load the pure alignment functions without executing the notebook."""
    tree = ast.parse(NOTEBOOK.read_text())
    wanted = {
        "_as_date",
        "_validate_temporal_keys",
        "build_validation_temporal_panel",
        "keep_outcomes_resolved_before_holdout",
    }
    definitions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in definitions} == wanted
    namespace = {
        "DATE_COL": "timestamp",
        "date": date,
        "datetime": datetime,
        "JOIN_COLS": JOIN_COLS,
        "pl": pl,
    }
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, NOTEBOOK, "exec"), namespace)
    return namespace


def _synthetic_splits() -> list[dict]:
    return [
        {
            "fold": 0,
            "train_start": date(2018, 1, 5),
            "train_end": date(2019, 11, 12),
            "val_start": date(2020, 1, 6),
            "val_end": date(2020, 12, 31),
        },
        {
            "fold": 1,
            "train_start": date(2017, 2, 2),
            "train_end": date(2018, 11, 12),
            "val_start": date(2019, 1, 7),
            "val_end": date(2020, 1, 3),
        },
    ]


def test_validation_alignment_keeps_only_dates_inside_a_validation_window() -> None:
    """每个日期和标的只保留一个值，而且只保留至少被某一折评分的日期。

    `04_model_based_features` 按重新拟合日程拟合，因此没有逐折估计需要择一，也没有留出运行需要排除；剩下可能出错的，是让训练日期或留出日期进入面板。
    """
    temporal = pl.DataFrame(
        {
            "timestamp": [
                date(2018, 6, 4),  # inside fold 1's training window, scored by nobody
                date(2019, 6, 3),  # fold 1's validation window
                date(2020, 6, 3),  # fold 0's validation window
                date(2021, 6, 3),  # the holdout
            ],
            "symbol": ["AAA"] * 4,
            "temporal_value": [1.0, 11.0, 20.0, 99.0],
        }
    )

    aligned = _load_alignment_function()["build_validation_temporal_panel"](
        temporal, _synthetic_splits()
    ).sort("timestamp")

    assert aligned["timestamp"].to_list() == [date(2019, 6, 3), date(2020, 6, 3)]
    assert aligned["temporal_value"].to_list() == [11.0, 20.0]
    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()


def test_a_date_two_folds_both_score_is_kept_once() -> None:
    """验证窗口重叠时只贡献一行，而非每折一行。

    案例研究当前的折并不重叠，因此这里构造了重叠情形。旧逐折制品会为同一日期和标的产生两行，这正是此前检查键被多次分配的原因。按窗口选择相当于取并集，该检查不再需要；这里固定的是它确实不再需要，而不只是被删掉了。
    """
    overlapping = [
        {
            "fold": 0,
            "train_start": date(2018, 1, 5),
            "train_end": date(2019, 11, 12),
            "val_start": date(2020, 1, 6),
            "val_end": date(2020, 12, 31),
        },
        {
            "fold": 1,
            "train_start": date(2017, 2, 2),
            "train_end": date(2018, 11, 12),
            "val_start": date(2019, 1, 7),
            "val_end": date(2020, 6, 30),
        },
    ]
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2020, 3, 16)],
            "symbol": ["AAA", "AAA"],
            "temporal_value": [7.0, 8.0],
        }
    )

    aligned = _load_alignment_function()["build_validation_temporal_panel"](temporal, overlapping)

    # 2020-03-16 falls inside both windows and appears once.
    assert aligned.height == 2
    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()


def test_validation_alignment_fails_closed_on_a_fold_column() -> None:
    """出现 fold 列，说明制品来自本次改动已替代的旧设计。"""
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2019, 6, 3), date(2020, 6, 3)],
            "symbol": ["AAA", "AAA", "AAA"],
            "fold": [0, 1, 1],
            "temporal_value": [10.0, 10.5, 21.0],
        }
    )

    with pytest.raises(ValueError, match="fold"):
        _load_alignment_function()["build_validation_temporal_panel"](temporal, _synthetic_splits())


def test_validation_alignment_fails_closed_on_duplicate_date_symbol_keys() -> None:
    temporal = pl.DataFrame(
        {
            "timestamp": [date(2019, 6, 3), date(2019, 6, 3), date(2020, 6, 3)],
            "symbol": ["AAA", "AAA", "AAA"],
            "temporal_value": [10.0, 10.5, 21.0],
        }
    )

    with pytest.raises(ValueError, match="duplicate date-symbol keys"):
        _load_alignment_function()["build_validation_temporal_panel"](temporal, _synthetic_splits())


def test_primary_label_purge_uses_each_rows_actual_expiry() -> None:
    labels = pl.DataFrame(
        {
            "timestamp": [date(2020, 11, 20), date(2020, 12, 10)],
            "symbol": ["AAA", "AAA"],
            "dte_calendar": [35, 35],
            "ret_to_expiry": [0.1, 0.2],
        }
    )

    purge = _load_alignment_function()["keep_outcomes_resolved_before_holdout"]
    selected = purge(labels, date(2021, 1, 1))
    assert selected["timestamp"].to_list() == [date(2020, 11, 20)]
    assert selected["_label_end"].to_list() == [date(2020, 12, 25)]


def test_real_artifact_alignment_is_safe_after_regeneration() -> None:
    """使用现有生产制品检查时间对齐约定。"""
    # Features come from the artifact store and the config from the repo, because they
    # stopped living under one root on 2026-08-21 when the store moved out of ~/ml4t/code
    # so that repo could be archived. This test kept the old single root and every path
    # under it has been absent since, so it has skipped on the workstation too - the only
    # place it can run, since the artifact store is in no CI job.
    store = Path(
        os.environ.get("ML4T_ARTIFACT_ROOT", Path.home() / "ml4t" / "artifacts" / "case_studies")
    )
    artifact_root = Path(
        os.environ.get("ML4T_SP500_OPTIONS_ARTIFACT_ROOT", store / "sp500_options")
    )
    financial_path = artifact_root / "features/financial.parquet"
    temporal_path = artifact_root / "features/model_based.parquet"
    # An explicitly-pointed root may carry its own config; otherwise the repo's is the
    # only copy there is.
    setup_path = artifact_root / "config/setup.yaml"
    if not setup_path.exists():
        setup_path = Path("case_studies/sp500_options/config/setup.yaml")
    if not all(path.exists() for path in (financial_path, temporal_path, setup_path)):
        pytest.skip("Full sp500_options artifacts are not available")

    financial = pl.read_parquet(financial_path)
    temporal = pl.read_parquet(temporal_path)
    setup = yaml.safe_load(setup_path.read_text())
    # setup_path rather than case_study_id: the buffer above is read from this file, and
    # case_study_id would take the evaluation section from somewhere else - the repo, or
    # ML4T_OUTPUT_DIR's seeded copy when one is set. The folds and the buffer that shifts
    # them have to come from the same config or the artifact is checked against neither.
    folds = generate_cv_splits(
        financial.select("timestamp"),
        setup_path=setup_path,
        label_buffer=str(setup["labels"]["buffer"]),
        # Read from the same config as the buffer, for the same reason. The splitter defaults
        # this to `sessions`, so leaving it out derives 35 sessions from a 35-calendar-day
        # declaration and checks the artifact against windows nothing produced.
        buffer_unit=str(setup["labels"].get("buffer_unit", "sessions")),
    )

    align = _load_alignment_function()["build_validation_temporal_panel"]

    if "fold" in temporal.columns:
        # The artifact on disk still comes from the per-fold design; `04` has been converted
        # to a refit schedule but not yet re-executed against the production store. Rejecting
        # it is the contract, so that is what is asserted - not skipped, because a silent skip
        # here is how a stale artifact reaches a model.
        with pytest.raises(ValueError, match="fold"):
            align(temporal, folds)
        return

    aligned = align(temporal, folds)

    assert aligned.group_by(JOIN_COLS).len().filter(pl.col("len") > 1).is_empty()
    earliest = min(split["val_start"].date() for split in folds)
    latest = max(split["val_end"].date() for split in folds)
    assert aligned["timestamp"].min() >= earliest
    assert aligned["timestamp"].max() <= latest
    for split in folds:
        window = aligned.filter(
            pl.col("timestamp").is_between(
                split["val_start"].date(), split["val_end"].date(), closed="both"
            )
        )
        assert not window.is_empty()
        assert split["train_end"].date() < window["timestamp"].min()


def test_notebook_reads_the_temporal_panel_through_the_alignment_function() -> None:
    """面板应按验证窗口选择，而不是靠删除一个键后去重来合并。

    制品仍有 fold 时，`drop("fold").unique` 正是此测试要防止的做法。如今制品没有该列，等价错误变成不作窗口筛选，直接按连接键执行 `unique`；这会悄悄纳入训练和留出日期。
    """
    source = NOTEBOOK.read_text()
    assert 'drop("fold").unique' not in source
    assert "build_validation_temporal_panel(temporal, cv_folds)" in source
    assert f"temporal.unique(subset={JOIN_COLS}" not in source
