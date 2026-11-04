"""值摘要应对数据值敏感，不受其他内容影响。

若行重排会改变摘要，每次重跑都会触发变化；若值发生变化而摘要不变，它就无法作为数据沿袭记录。
两种失效都不会显现，因此都要测试。
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import polars as pl
import pytest

from case_studies.utils.artifact_digest import (
    digest_sidecar,
    read_digest,
    sidecar_path,
    value_digest,
    write_artifact,
)


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "timestamp": [1, 2, 3, 4],
            "symbol": ["A", "A", "B", "B"],
            "fwd_ret_21d": [0.01, -0.02, 0.03, 0.04],
        }
    )


def test_digest_is_invariant_to_row_order(frame: pl.DataFrame) -> None:
    shuffled = frame.sort("fwd_ret_21d", descending=True)
    assert value_digest(shuffled) == value_digest(frame)


def test_digest_is_invariant_to_column_order(frame: pl.DataFrame) -> None:
    assert value_digest(frame.select(sorted(frame.columns, reverse=True))) == value_digest(frame)


def test_digest_changes_when_a_single_value_changes(frame: pl.DataFrame) -> None:
    moved = frame.with_columns(
        pl.when(pl.col("timestamp") == 1)
        .then(0.010000001)
        .otherwise(pl.col("fwd_ret_21d"))
        .alias("fwd_ret_21d")
    )
    assert value_digest(moved) != value_digest(frame)


def test_digest_changes_when_a_row_is_dropped(frame: pl.DataFrame) -> None:
    assert value_digest(frame.head(3)) != value_digest(frame)


def test_digest_changes_when_a_column_is_added(frame: pl.DataFrame) -> None:
    assert value_digest(frame.with_columns(extra=pl.lit(1))) != value_digest(frame)


def test_column_subset_is_honoured(frame: pl.DataFrame) -> None:
    keys = ["symbol", "timestamp"]
    relabelled = frame.with_columns(fwd_ret_21d=pl.lit(0.0))
    assert value_digest(relabelled, keys) == value_digest(frame, keys)
    assert value_digest(relabelled) != value_digest(frame)


def test_missing_column_raises(frame: pl.DataFrame) -> None:
    with pytest.raises(KeyError):
        value_digest(frame, ["not_a_column"])


def test_sidecar_records_the_shape_and_the_inputs(frame: pl.DataFrame) -> None:
    record = digest_sidecar(
        frame, keys=["timestamp", "symbol"], written_by="02_labels", inputs={"market_data": "abc"}
    )
    assert record["digest"] == value_digest(frame)
    assert record["n_rows"] == 4
    assert record["columns"] == ["fwd_ret_21d", "symbol", "timestamp"]
    assert record["keys"] == ["timestamp", "symbol"]
    assert record["written_by"] == "02_labels"
    assert record["inputs"] == {"market_data": "abc"}


def test_sidecar_rejects_a_key_the_frame_does_not_have(frame: pl.DataFrame) -> None:
    with pytest.raises(KeyError):
        digest_sidecar(frame, keys=["instrument_id"], written_by="02_labels")


def test_write_artifact_round_trips(frame: pl.DataFrame, tmp_path) -> None:
    path = tmp_path / "labels" / "fwd_ret_21d.parquet"
    record = write_artifact(
        frame, path, keys=["timestamp", "symbol"], written_by="02_labels", inputs={"m": "d"}
    )

    assert path.exists()
    assert sidecar_path(path) == path.parent / "fwd_ret_21d.parquet.digest.json"
    assert read_digest(path) == record
    assert json.loads(sidecar_path(path).read_text())["digest"] == value_digest(
        pl.read_parquet(path)
    )


def test_metadata_reaches_the_sidecar_and_the_reader_that_needs_it(
    frame: pl.DataFrame, tmp_path
) -> None:
    """若缺少这条记录，`generate_cv_splits` 未生成的 fold 就无法被看到。

    `temporal_artifact_fold_boundaries` 会在 sidecar 中读取 `fold_geometry`；若没有该字段，则会根据标签时间线重新生成 fold 集合，结果只包含交叉验证 folds。
    因此，携带一个留出 fold 的 stage-04 产物会向每个使用方暴露八个 folds，而 parquet 中实际有九个；frame 中没有任何信息说明各个 fold 的边界。
    """
    geometry = [
        {
            "fold": 8,
            "train_start": "2011-01-05",
            "train_end": "2023-11-29",
            "val_start": "2024-01-01",
            "val_end": "2025-12-31",
        }
    ]
    path = tmp_path / "features" / "model_based.parquet"
    record = write_artifact(
        frame,
        path,
        keys=["timestamp", "symbol"],
        written_by="04_model_based_features",
        metadata={"fold_geometry": geometry},
    )

    assert record["fold_geometry"] == geometry
    assert read_digest(path)["fold_geometry"] == geometry
    # 合并 metadata 时，record 自身的字段会保留，不会被覆盖。
    assert record["digest"] == value_digest(frame)
    assert record["n_rows"] == frame.height


def test_real_date_boundaries_reach_the_sidecar_as_iso_strings(
    frame: pl.DataFrame, tmp_path
) -> None:
    """生产者将 fold 边界保存为日期对象，而 `json.dumps` 无法序列化它们。

    如果等 parquet 写入后再序列化，新文件旁就会留下上次运行的 sidecar，导致文件和摘要描述不同的数据。
    """
    geometry = [
        {
            "fold": 8,
            "train_start": date(2011, 1, 5),
            "train_end": pd.Timestamp("2023-11-29"),
            "val_start": date(2024, 1, 1),
            "val_end": date(2025, 12, 31),
        }
    ]
    path = tmp_path / "features" / "model_based.parquet"
    record = write_artifact(
        frame,
        path,
        keys=["timestamp", "symbol"],
        written_by="04_model_based_features",
        metadata={"fold_geometry": geometry},
    )

    written = read_digest(path)["fold_geometry"][0]
    assert written["train_start"] == "2011-01-05"
    assert written["train_end"].startswith("2023-11-29")
    assert written["val_end"] == "2025-12-31"
    assert written["fold"] == 8
    assert record["fold_geometry"][0]["train_start"] == "2011-01-05"


def test_an_unserializable_record_leaves_no_parquet_without_its_sidecar(
    frame: pl.DataFrame, tmp_path
) -> None:
    path = tmp_path / "features" / "model_based.parquet"
    with pytest.raises(TypeError):
        write_artifact(
            frame,
            path,
            keys=["timestamp", "symbol"],
            written_by="04_model_based_features",
            metadata={"producer": object()},
        )
    assert not path.exists()
    assert not sidecar_path(path).exists()


def test_metadata_may_not_redefine_the_record_it_is_merged_into(frame: pl.DataFrame) -> None:
    """覆盖 `digest` 会导致 sidecar 描述的文件并非计算该摘要时使用的文件。"""
    with pytest.raises(ValueError, match="digest"):
        digest_sidecar(
            frame,
            keys=["timestamp", "symbol"],
            written_by="02_labels",
            metadata={"digest": "0" * 16},
        )


def test_absent_metadata_leaves_the_record_exactly_as_it_was(frame: pl.DataFrame) -> None:
    baseline = digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels")
    assert (
        digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels", metadata={})
        == baseline
    )
    assert (
        digest_sidecar(frame, keys=["timestamp", "symbol"], written_by="02_labels", metadata=None)
        == baseline
    )
