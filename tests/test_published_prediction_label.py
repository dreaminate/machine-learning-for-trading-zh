"""A published prediction frame states which label it was produced under.

The declared validation axis is sized by the label's own outcome horizon, because the last
validation fold ends early enough that a decision's label is observable before the holdout
opens. Two labels on one case study therefore declare different session counts - measured on
`crypto_perps_funding`, `fwd_ret_8h` declares 2,189 validation sessions and `fwd_ret_24h`
2,187 - so checking one label's artifact against another's declaration reports a small,
plausible, entirely spurious gap.

The mistake is invisible in one direction: a shorter declared horizon makes the observed frame
a strict subset of the declaration, which no condition in the coverage gate can tell from a
real gap. `case_studies/utils/coverage.py` has refused a frame whose own `label` column
disagrees with the label it was asked to check against since that was found, and skipped the
cross-check where the column is absent - which was everywhere. These tests pin that the column
is now written, and that writing it costs nothing already registered.

"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils.artifact_digest import published_prediction_digest, value_digest
from case_studies.utils.registry.registration import (
    register_prediction_set,
    register_training_run,
)

CASE_STUDY = "etfs"
LABEL = "fwd_ret_21d"
OTHER_LABEL = "fwd_ret_5d"


def _keys() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "symbol": ["AAA", "BBB", "AAA", "BBB"],
            "timestamp": [date(2020, 1, 2), date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 3)],
            "fold": [0, 0, 0, 0],
        }
    )


def _predictions() -> pl.DataFrame:
    return _keys().with_columns(
        pl.Series("prediction", [0.1, -0.2, 0.3, -0.4]),
        pl.Series("actual", [0.01, -0.02, 0.03, -0.04]),
    )


def _training(case_dir: Path, *, label: str = LABEL, config: str = "ridge_default") -> str:
    return register_training_run(
        CASE_STUDY,
        {
            "identity_version": 2,
            "execution_tier": "canonical",
            "family": "linear",
            "label": label,
            "seed": 42,
            "config_name": config,
            "computation": {"model": {"class": "Ridge", "config": config}},
        },
        case_dir=case_dir,
    )


def _publish(case_dir: Path, training_hash: str, **kwargs) -> str:
    return register_prediction_set(
        CASE_STUDY,
        training_hash,
        checkpoint_kind="final",
        checkpoint_value=None,
        split="validation",
        predictions=kwargs.pop("predictions", _predictions()),
        expected_keys=_keys(),
        case_dir=case_dir,
        **kwargs,
    )


def _frame(case_dir: Path, prediction_hash: str) -> pl.DataFrame:
    return pl.read_parquet(
        case_dir / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
    )


def _recorded_digest(case_dir: Path, prediction_hash: str) -> str:
    with closing(sqlite3.connect(case_dir / "run_log" / "registry.db")) as db:
        return db.execute(
            "SELECT artifact_digest FROM prediction_coverage WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()[0]


def test_a_published_frame_states_its_label(tmp_path: Path) -> None:
    """完整修复要求：制品必须注明适用于自身的标签声明。"""
    p_hash = _publish(tmp_path, _training(tmp_path), label=LABEL)
    frame = _frame(tmp_path, p_hash)
    assert "label" in frame.columns
    assert frame.get_column("label").unique().to_list() == [LABEL]


def test_the_label_comes_from_the_training_run_when_the_caller_omits_it(tmp_path: Path) -> None:
    """`publish_predictions` 中的 `label` 参数是可选的，且大多数调用方不会传入。

    `training_runs.label` 是权威字段且始终存在，因此省略该参数不能表示制品没有标签；此前整个代码库都处于这种状态。
    """
    p_hash = _publish(tmp_path, _training(tmp_path))
    assert _frame(tmp_path, p_hash).get_column("label").unique().to_list() == [LABEL]


def test_a_frame_whose_label_disagrees_with_the_publication_is_refused(tmp_path: Path) -> None:
    """两个标签分别描述所拟合的内容，静默选择其中一个正是原先的错误。"""
    mislabelled = _predictions().with_columns(pl.lit(OTHER_LABEL).alias("label"))
    with pytest.raises(ValueError, match="is being published as"):
        _publish(tmp_path, _training(tmp_path), predictions=mislabelled, label=LABEL)


# ---------------------------------------------------------------------------
# ...and it strands nothing, which is why the label column was deferred
# ---------------------------------------------------------------------------


def test_the_recorded_digest_is_the_digest_of_the_frame_without_the_label(
    tmp_path: Path,
) -> None:
    """该列描述数据帧自身，因此不属于数据帧的内容身份。

    2026-09-07 对全代码库的测量显示：九个注册表中的 4,469 条 `prediction_coverage.artifact_digest` 记录都能使用此摘要重现，因此写入该列不会使任何记录失效。
    """
    p_hash = _publish(tmp_path, _training(tmp_path), label=LABEL)
    assert _recorded_digest(tmp_path, p_hash) == value_digest(_predictions())
    assert published_prediction_digest(_frame(tmp_path, p_hash)) == value_digest(_predictions())


def test_republishing_a_labelled_artifact_is_not_a_conflict(tmp_path: Path) -> None:
    """不可变性检查会重新读取文件，因此必须使用相同方式计算摘要。

    按设计，重复登记已有身份是幂等的。若重新运行时重复登记而非跳过，不能误报该运行自身的制品发生了变化。
    """
    training_hash = _training(tmp_path)
    first = _publish(tmp_path, training_hash, label=LABEL)
    assert _publish(tmp_path, training_hash, label=LABEL) == first


def test_the_immutability_check_still_catches_a_changed_frame(tmp_path: Path) -> None:
    """上方测试的对照：排除标签列不能掩盖真实的数据变化。"""
    training_hash = _training(tmp_path)
    _publish(tmp_path, training_hash, label=LABEL)
    moved = _predictions().with_columns(pl.Series("prediction", [9.0, 9.0, 9.0, 9.0]))
    with pytest.raises(ValueError, match="immutable prediction artifact conflict"):
        _publish(tmp_path, training_hash, predictions=moved, label=LABEL)


def test_the_coverage_guard_now_has_evidence_to_refuse_on(tmp_path: Path) -> None:
    """说明写入该列的价值，具体体现为它恢复了哪项行为。

    `_reject_label_mismatch` 原本就是为此编写；但在列缺失时它会变成空操作，而当时整个代码库发布的所有数据帧都缺少该列。
    """
    from case_studies.utils.coverage import CoverageError, _reject_label_mismatch

    published = _frame(tmp_path, _publish(tmp_path, _training(tmp_path), label=LABEL))
    _reject_label_mismatch(
        published, case_study=CASE_STUDY, label=LABEL, split="validation", source="predictions"
    )
    with pytest.raises(CoverageError, match="not 'fwd_ret_5d'"):
        _reject_label_mismatch(
            published,
            case_study=CASE_STUDY,
            label=OTHER_LABEL,
            split="validation",
            source="predictions",
        )
    # 若缺少该列，就没有可供校验的标签；本测试正是为了堵住这种状态。
    _reject_label_mismatch(
        published.drop("label"),
        case_study=CASE_STUDY,
        label=OTHER_LABEL,
        split="validation",
        source="predictions",
    )


def test_a_caller_label_the_training_run_contradicts_is_refused(tmp_path: Path) -> None:
    """父级运行记录为权威来源，因此与其不一致的参数就是错误值。

    若采信该参数，就会给制品加上一个训练运行并未使用的标签；随后 `_reject_label_mismatch` 会接受错误的标签声明并拒绝正确标签。这正是该列要防范的问题，只不过发生在上游一层。没有任何模型族运行器会传入 `label`；它们都会通过 `publish_predictions` 调用此函数，并将其留为 None。
    """
    with pytest.raises(ValueError, match="is registered against label 'fwd_ret_21d'"):
        _publish(tmp_path, _training(tmp_path), label=OTHER_LABEL)


def test_a_caller_label_agreeing_with_the_training_run_is_fine(tmp_path: Path) -> None:
    """对照情况：传入正确标签并非错误，只是重复信息。"""
    p_hash = _publish(tmp_path, _training(tmp_path, label=OTHER_LABEL), label=OTHER_LABEL)
    assert _frame(tmp_path, p_hash).get_column("label").unique().to_list() == [OTHER_LABEL]


def test_the_published_artifact_re_registers_as_it_was_read(tmp_path: Path) -> None:
    """重复登记时返回的应是此前写入的原始数据帧，包括 label 列。

    `schema_json` 会根据传入的数据帧记录，并与下一检查点的数据帧比较。因此，若写入的 parquet 包含 label 列，记录的 schema 却不包含该列，就会导致已发布制品与自身冲突：读取后再次登记相同内容时，会抛出 "prediction schema differs from an existing checkpoint"。现在这两处都会像摘要一样排除该列。
    """
    training_hash = _training(tmp_path)
    first = _publish(tmp_path, training_hash, label=LABEL)
    published = _frame(tmp_path, first)
    assert "label" in published.columns
    assert _publish(tmp_path, training_hash, predictions=published) == first
    assert _recorded_digest(tmp_path, first) == value_digest(_predictions())


def test_a_read_back_artifact_published_under_another_run_is_still_refused(
    tmp_path: Path,
) -> None:
    """对照情况：label 会随数据帧传递，且仍须保持一致。"""
    published = _frame(tmp_path, _publish(tmp_path, _training(tmp_path), label=LABEL))
    other = _training(tmp_path, label=OTHER_LABEL, config="ridge_other")
    with pytest.raises(ValueError, match="is being published as"):
        _publish(tmp_path, other, predictions=published)
