"""`prediction_admissibility` 记录 `prediction_coverage` 无法保存的分母。

`prediction_coverage.status` 在九个 registry 共 6,480 行中都显示为 `complete`。这由两种机制共同保证：coverage 不完整时，registration 会抛出异常；
生产环境中 `allow_partial` 均默认为 False，因此不完整的 evaluation 会在写入行之前被拒绝。
此外，`evaluate_prediction_coverage` 会将 prediction 与 `expected_keys` 比较；该列表由模型族自身的 adapter 根据其准备好的 fold 输入，
在应用自身的 eligibility 过滤后生成。因此，`complete` 表示“模型完成了自身计划的产出”，而不是“模型覆盖了声明的 universe”。
声明 universe 的比较由 `measure_prediction_cross_sections` 测量，现在与判定结果一并存储为数值。
在 `sp500_equity_option_analytics` 中，所有 140 个被判为 inadmissible 的成员都有一条 `prediction_coverage` 记录，显示 `complete` 且 `n_missing = 0`；
其中 `n_expected` 为 126,458，正好是相对于已声明 248,460 而缩小后的分子。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.coverage import CrossSectionReport
from case_studies.utils.notebook_contracts import (
    incompletely_registered_predictions,
    record_prediction_admissibility,
)

# issue 中被缩小的序列模型成员，以及旁边一个完整成员。
NARROWED = CrossSectionReport(
    case_study="sp500_equity_option_analytics",
    label="fwd_ret_risk_adj_5d",
    split="validation",
    source="deep_learning/lstm_h64",
    expected=248_460,
    delivered=126_458,
    achievable=194_748,
    delivered_achievable=126_458,
    never_scored=("AAA",),
    partially_scored=(),
    entities_declared=549,
    per_fold=(),
)
WHOLE = CrossSectionReport(
    case_study="sp500_equity_option_analytics",
    label="fwd_ret_risk_adj_5d",
    split="validation",
    source="gbm/default_mae",
    expected=248_460,
    delivered=248_460,
    achievable=194_748,
    delivered_achievable=194_748,
    never_scored=(),
    partially_scored=(),
    entities_declared=549,
    per_fold=(),
)


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    root = tmp_path / "case_study"
    (root / "run_log").mkdir(parents=True)
    sqlite3.connect(str(root / "run_log" / "registry.db")).close()
    return root


def _row(case_dir: Path, prediction_hash: str) -> dict:
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        db.row_factory = sqlite3.Row
        row = db.execute(
            "SELECT * FROM prediction_admissibility WHERE prediction_hash = ?",
            (prediction_hash,),
        ).fetchone()
    return dict(row)


def test_a_refused_member_stores_both_numerator_and_denominator(case_dir):
    assert (
        record_prediction_admissibility(
            case_dir,
            admitted=[],
            short={"pred_narrowed": NARROWED.summary()},
            measured={"pred_narrowed": NARROWED},
        )
        == []
    )
    row = _row(case_dir, "pred_narrowed")
    assert row["admitted"] == 0
    assert row["n_declared"] == 248_460
    assert row["n_delivered"] == 126_458
    assert row["n_offered"] == 194_748
    assert row["n_delivered_offered"] == 126_458
    assert row["n_entities_declared"] == 549


def test_an_admitted_member_stores_its_numbers_too(case_dir):
    """读取方要比较两者，因此也需要为通过检查的成员保存相应记录。"""
    record_prediction_admissibility(
        case_dir, admitted=["pred_whole"], short={}, measured={"pred_whole": WHOLE}
    )
    row = _row(case_dir, "pred_whole")
    assert row["admitted"] == 1
    assert (row["n_declared"], row["n_delivered"]) == (248_460, 248_460)


def test_an_unmeasured_member_stores_nulls_not_zeros(case_dir):
    """零除以零仍是一种测量结果；“从未测量”则不是。"""
    record_prediction_admissibility(case_dir, admitted=["pred_unmeasured"], short={}, measured={})
    row = _row(case_dir, "pred_unmeasured")
    assert row["admitted"] == 1
    assert row["n_declared"] is None
    assert row["n_delivered"] is None


def test_the_numbers_survive_a_second_recording(case_dir):
    record_prediction_admissibility(
        case_dir, admitted=["pred_whole"], short={}, measured={"pred_whole": WHOLE}
    )
    record_prediction_admissibility(
        case_dir,
        admitted=[],
        short={"pred_whole": NARROWED.summary()},
        measured={"pred_whole": NARROWED},
    )
    row = _row(case_dir, "pred_whole")
    assert row["admitted"] == 0
    assert row["n_delivered"] == 126_458


def _coverage_registry(case_dir: Path, **columns) -> None:
    db_path = case_dir / "run_log" / "registry.db"
    with sqlite3.connect(str(db_path)) as db:
        db.executescript(
            """
            CREATE TABLE prediction_coverage (
                prediction_hash TEXT PRIMARY KEY, expected_key_digest TEXT,
                actual_key_digest TEXT, n_expected INTEGER, n_actual INTEGER,
                n_duplicates INTEGER, n_missing INTEGER, n_extra INTEGER,
                n_folds_expected INTEGER, status TEXT
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL);
            """
        )
        db.execute(
            "INSERT INTO prediction_coverage VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                "pred",
                columns.get("expected_key_digest", "d"),
                columns.get("actual_key_digest", "d"),
                100,
                100,
                columns.get("n_duplicates", 0),
                columns.get("n_missing", 0),
                columns.get("n_extra", 0),
                1,
                columns.get("status", "complete"),
            ),
        )
        db.execute("INSERT INTO fold_metrics VALUES ('pred', 0.1)")
    (case_dir / "run_log" / "predictions" / "pred").mkdir(parents=True, exist_ok=True)
    (case_dir / "run_log" / "predictions" / "pred" / "predictions.parquet").write_bytes(b"PAR1")


def test_a_row_claiming_complete_while_carrying_a_gap_is_caught(case_dir):
    """检查门槛会读取计数本身，而不只读取由这些计数得出的判定结果。"""
    _coverage_registry(case_dir, status="complete", n_missing=7)
    short = incompletely_registered_predictions(case_dir, ["pred"])
    assert "missing" in short["pred"]


def test_a_row_whose_key_sets_disagree_is_caught(case_dir):
    _coverage_registry(case_dir, expected_key_digest="a", actual_key_digest="b")
    assert incompletely_registered_predictions(case_dir, ["pred"]) == {
        "pred": "coverage key set differs from the expected one"
    }


def test_a_whole_row_still_passes(case_dir):
    _coverage_registry(case_dir)
    assert incompletely_registered_predictions(case_dir, ["pred"]) == {}
