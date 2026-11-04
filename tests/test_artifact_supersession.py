"""每个 fold 独立计算摘要，并记录产物是扩展另一产物而非替代它。

某个 stage-04 时间产物会通过全文件 sha256 固定到每个基于它拟合的训练身份中，因此，为留出集重训追加所需的 holdout fold 时，即使其他 fold 的值都未改变，摘要锚点也会随之变化。全文件摘要无法说明新文件是扩展旧文件还是重写旧文件；只有在两个文件同时仍存于磁盘时，才能确定这一点。以下测试固定了判定依据。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.artifact_digest import (
    digest_sidecar,
    fold_digests,
    read_digest,
    value_digest,
    write_artifact,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RECORDER = REPO_ROOT / "scripts" / "record_artifact_supersession.py"


def _frame(folds: range, *, bump: int | None = None) -> pl.DataFrame:
    """一个按 fold 划分的小型 frame；``bump`` 只扰动一个 fold 的值，不影响其他 fold。"""
    return pl.DataFrame(
        {
            "fold": [f for f in folds for _ in range(3)],
            "symbol": [s for _ in folds for s in ("AAA", "BBB", "CCC")],
            "feature": [
                float(f * 10 + i) + (100.0 if bump == f else 0.0) for f in folds for i in range(3)
            ],
        }
    )


def _write(frame: pl.DataFrame, path: Path) -> Path:
    write_artifact(frame, path, keys=["fold", "symbol"], written_by="test", fold_column="fold")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record(old: Path, new: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(RECORDER), "--superseded", str(old), "--current", str(new), *args],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


# --------------------------------------------------------------------------- 各 fold 摘要


def test_fold_digest_moves_only_for_the_fold_whose_values_moved():
    before = fold_digests(_frame(range(3)))
    after = fold_digests(_frame(range(3), bump=1))
    assert set(before) == set(after) == {"0", "1", "2"}
    assert before["1"] != after["1"]
    assert before["0"] == after["0"]
    assert before["2"] == after["2"]


def test_fold_digest_is_invariant_to_row_order():
    frame = _frame(range(2))
    assert fold_digests(frame) == fold_digests(frame.reverse())


def test_appending_a_fold_leaves_every_earlier_fold_digest_alone():
    two = fold_digests(_frame(range(2)))
    three = fold_digests(_frame(range(3)))
    assert {fold: three[fold] for fold in two} == two
    assert set(three) - set(two) == {"2"}


def test_a_single_fold_frame_digests_to_the_frame_digest():
    """这样可避免逐 fold 摘要与整个 frame 摘要的定义出现偏差。"""
    frame = _frame(range(1))
    assert fold_digests(frame) == {"0": value_digest(frame)}


def test_the_sidecar_records_fold_digests_only_when_a_producer_asks():
    frame = _frame(range(2))
    assert "fold_digests" not in digest_sidecar(frame, keys=["fold"], written_by="test")
    asked = digest_sidecar(frame, keys=["fold"], written_by="test", fold_column="fold")
    assert asked["fold_digests"] == fold_digests(frame)


def test_fold_digest_refuses_a_column_the_frame_does_not_have():
    with pytest.raises(KeyError, match="missing_fold"):
        fold_digests(_frame(range(2)), fold_column="missing_fold")


# ------------------------------------------------------------------ 记录产物替代关系


def test_an_appended_fold_is_recorded_as_a_supersession(tmp_path):
    old = _write(_frame(range(2)), tmp_path / "old.parquet")
    old_sha, old_folds = _sha256(old), fold_digests(pl.read_parquet(old))
    new = _write(_frame(range(3)), tmp_path / "new.parquet")

    result = _record(old, new, "--expect-sha256", old_sha)
    assert result.returncode == 0, result.stderr

    supersedes = read_digest(new)["supersedes"]
    assert supersedes == {"sha256": old_sha, "fold_digests": old_folds}
    assert "2" not in supersedes["fold_digests"]


def test_a_rewritten_fold_is_refused_and_nothing_is_written(tmp_path):
    """新增 fold 2 的同时 fold 1 发生变化，这属于替换，任何 lock 都不得将其视为扩展。"""
    old = _write(_frame(range(2)), tmp_path / "old.parquet")
    new = _write(_frame(range(3), bump=1), tmp_path / "new.parquet")
    before = read_digest(new)

    result = _record(old, new)
    assert result.returncode == 1
    assert "hold different values" in result.stdout
    assert read_digest(new) == before


def test_a_dropped_fold_is_refused(tmp_path):
    old = _write(_frame(range(3)), tmp_path / "old.parquet")
    new = _write(_frame(range(2)), tmp_path / "new.parquet")

    result = _record(old, new)
    assert result.returncode == 1
    assert "are in old.parquet and not in new.parquet" in result.stdout
    assert "supersedes" not in read_digest(new)


def test_the_expected_sha256_is_what_ties_the_record_to_one_pin(tmp_path):
    """粘贴 lock 中的摘要后，来自不同数据版本时点的文件就无法登记。"""
    old = _write(_frame(range(2)), tmp_path / "old.parquet")
    new = _write(_frame(range(3)), tmp_path / "new.parquet")

    result = _record(old, new, "--expect-sha256", "0" * 64)
    assert result.returncode == 1
    assert "not the artifact the lock pins" in result.stderr
    assert "supersedes" not in read_digest(new)


def test_a_dry_run_reports_without_writing(tmp_path):
    old = _write(_frame(range(2)), tmp_path / "old.parquet")
    new = _write(_frame(range(3)), tmp_path / "new.parquet")

    result = _record(old, new, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert "added:      ['2']" in result.stdout
    assert "supersedes" not in read_digest(new)


def test_an_artifact_cannot_supersede_itself(tmp_path):
    only = _write(_frame(range(2)), tmp_path / "only.parquet")
    result = _record(only, only)
    assert result.returncode == 1
    assert "cannot supersede itself" in result.stderr


def test_two_copies_of_one_artifact_are_one_artifact(tmp_path):
    """lock 固定的是摘要而非路径，因此两个路径下的相同字节不构成替代关系。"""
    frame = _frame(range(2))
    old = _write(frame, tmp_path / "archived" / "model_based.parquet")
    new = _write(frame, tmp_path / "current" / "model_based.parquet")
    assert _sha256(old) == _sha256(new)

    result = _record(old, new)
    assert result.returncode == 1
    assert "cannot supersede itself" in result.stderr
    assert "supersedes" not in read_digest(new)


def test_the_recorded_block_survives_json_round_tripping(tmp_path):
    old = _write(_frame(range(2)), tmp_path / "old.parquet")
    new = _write(_frame(range(3)), tmp_path / "new.parquet")
    assert _record(old, new).returncode == 0
    sidecar = json.loads((tmp_path / "new.parquet.digest.json").read_text())
    assert sidecar["fold_digests"] == fold_digests(pl.read_parquet(new))
    assert set(sidecar["supersedes"]["fold_digests"]) == {"0", "1"}


def test_a_replacement_with_no_fold_column_is_refused_and_says_what_to_do(tmp_path):
    """最彻底的替换，也是作者实际会遇到的情况。

    `us_equities_panel` 的 stage 04 于 2026-09-10 从逐 fold 行重新生成，改为每个 (symbol, timestamp) 一行，因此新产物完全没有 `fold` 列。这相当于所有旧 fold 同时缺失，应该进入此脚本已有的拒绝路径。但实际调用到了 `fold_digests`；对于库函数，这里的 KeyError 是合理的，而对于正在按文档命令操作的作者，它却没有提供有用的答案。
    """
    old = _write(_frame(range(3)), tmp_path / "old.parquet")
    new_frame = _frame(range(3)).drop("fold")
    write_artifact(new_frame, tmp_path / "new.parquet", keys=["symbol"], written_by="test")
    new = tmp_path / "new.parquet"

    result = _record(old, new)
    assert result.returncode == 1
    assert "has no 'fold' column" in result.stdout
    assert "replaces the pinned artifact rather than extending it" in result.stderr
    assert "declare_artifact_supersession" in result.stderr
    assert "supersedes" not in read_digest(new)


def test_a_superseded_file_with_no_fold_column_has_nothing_to_record(tmp_path):
    """同一检查的另一面：旧产物本来就没有可沿用的逐 fold 值。"""
    old_frame = _frame(range(3)).drop("fold")
    write_artifact(old_frame, tmp_path / "old.parquet", keys=["symbol"], written_by="test")
    old = tmp_path / "old.parquet"
    new = _write(_frame(range(3)), tmp_path / "new.parquet")

    result = _record(old, new)
    assert result.returncode == 1
    assert "holds no per-fold values" in result.stderr
    assert "supersedes" not in read_digest(new)
