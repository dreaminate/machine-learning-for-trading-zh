"""一个被筛选规则拒绝的 prediction set，也不能成为已发布 pair 的 carrier。

``degenerate_prediction_sql`` 说明判定规则：LASSO 或 ElasticNet 拟合在某折中将所有系数收缩到零时，该折只会预测一个常数，因此无法进行排序；
基于该折计算出的 pooled IC 也会产生偏差，不能代表模型结果。该规则包含两个分支：若某折预测值全部并列，就存储 NULL IC；若预测值仅在显示精度上看似常数、
但实际数值并不完全相同，则存储一个已定义的非正规值。
``selectable_validation_candidates`` 会应用这一规则，因此已发布的 carrier 从结构上就不可能是这类 prediction set。

chapter-20 pair 是另一条发布路径，但没有应用此筛选。sweep 会对整个已声明的 population 做 backtest，而不是只跑候选列表，因此 registry 确实包含基于退化集合的
backtest——2026-09-14 在 us_equities_panel 测到四个——并且 ``paired_metrics`` 中的每次排名都会基于 registry 现有记录的 ``sharpe`` 排序。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import paired_metrics

FIXTURE_CASE_STUDY = "fixture_case_study"
_SPEC = json.dumps({"strategy": {"signal": {"method": "equal_weight_top_k", "top_k": 5}}})
_REFIT = json.dumps({"computation": {"cv": {"split": "holdout"}}})


def _registry(case_dir: Path) -> Path:
    db_path = case_dir / "run_log" / "registry.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, config_name TEXT, family TEXT, label TEXT,
                spec_json TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value TEXT, checkpoint_kind TEXT
            );
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, stage TEXT, spec_json TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, max_drawdown REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL, ic_std REAL);
            """
        )
    return db_path


def _degenerate_fold(degenerate: bool | str) -> tuple[float | None, float]:
    """第二折的 ``(ic, ic_std)``，按规则读取的方式写入。

    ``degenerate_prediction_sql`` 有两个判定分支；此前只测试第一个分支，曾让这类缺陷漏网：若某折预测值全部并列，则存储 NULL IC；
    若数值只是在显示精度下相同、但底层二进制表示不同，则存储一个已定义的非正规值。``"denormal"`` 会写入第二种情况，确保筛选器同时覆盖两种情形。
    """
    if degenerate == "denormal":
        return 1e-18, 1e-18
    return (None, 0.0) if degenerate else (0.02, 0.3)


def _candidate(case_dir: Path, name: str, *, sharpe: float, degenerate: bool | str = False) -> None:
    """一个 validation candidate，并配有 carrier walk 能找到的 holdout sibling。

    两侧具有相同的 family、config 和 label，供 walk 的探测逻辑匹配。``degenerate`` 会写入使 validation set 不可采纳的 fold：
    True 表示 NULL-IC 情况，``"denormal"`` 表示数值已定义但接近于零的情况；其余 fold 均按正常方式评分。
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        for split, spec in (("validation", None), ("holdout", _REFIT)):
            training_hash = f"train_{name}_{split}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, ?, 'linear', 'fwd_ret_1m', ?)",
                (training_hash, f"config_{name}", spec),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, ?, NULL, NULL)",
                (f"pred_{name}_{split}", training_hash, split),
            )
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, 'signal', ?)",
                (f"bt_{name}_{split}", f"pred_{name}_{split}", _SPEC),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, -0.2)", (f"bt_{name}_{split}", sharpe)
            )
        db.executemany(
            "INSERT INTO fold_metrics VALUES (?, ?, ?)",
            [
                (f"pred_{name}_validation", 0.03, 0.4),
                (f"pred_{name}_validation", *_degenerate_fold(degenerate)),
            ],
        )


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    case_dir = tmp_path / FIXTURE_CASE_STUDY
    _registry(case_dir)
    monkeypatch.setattr(paired_metrics, "get_case_study_dir", lambda cs, **_: case_dir)
    return case_dir


class _Explorer:
    """按 ``BacktestExplorer.best`` 的方式返回该 stage 的 validation 行。"""

    def __init__(self, rows: list[tuple[str, str, float]]) -> None:
        self.rows = rows

    def best(self, *, stage: str, top_n: int, prediction_hashes=None) -> pl.DataFrame:
        if stage != "signal":
            return pl.DataFrame(schema={"backtest_hash": pl.Utf8})
        return pl.DataFrame(
            {
                "backtest_hash": [row[0] for row in self.rows],
                "prediction_hash": [row[1] for row in self.rows],
                "sharpe": [row[2] for row in self.rows],
                "family": ["linear"] * len(self.rows),
                "label": ["fwd_ret_1m"] * len(self.rows),
            }
        )


class TestTheFilterItself:
    def test_a_null_ic_fold_drops_its_prediction_set(self, case_dir: Path) -> None:
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        _candidate(case_dir, "clean", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_deg_validation", "pred_clean_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_clean_validation"]

    def test_a_fully_scored_field_is_returned_untouched(self, case_dir: Path) -> None:
        """对照组：没有任何 NULL IC，因此既不会丢弃记录，也不会改变行顺序。"""
        _candidate(case_dir, "a", sharpe=0.9)
        _candidate(case_dir, "b", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_a_validation", "pred_b_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_a_validation", "pred_b_validation"]

    def test_a_frame_without_the_column_is_not_filtered(self, case_dir: Path) -> None:
        """stage 数据帧不包含 ``prediction_hash`` 时，无法据此判定其是否退化。"""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        cand = pl.DataFrame({"backtest_hash": ["bt_deg_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["backtest_hash"].to_list() == ["bt_deg_validation"]

    def test_a_registry_with_no_fold_metrics_drops_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """空结果必须表示“没有记录退化”，而不能表示“所有记录都退化”。"""
        case_dir = tmp_path / "bare"
        (case_dir / "run_log").mkdir(parents=True)
        with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
            db.execute("CREATE TABLE prediction_sets (prediction_hash TEXT)")
        monkeypatch.setattr(paired_metrics, "get_case_study_dir", lambda cs, **_: case_dir)
        cand = pl.DataFrame({"prediction_hash": ["anything"]})

        assert paired_metrics._drop_degenerate_predictions("bare", cand)[
            "prediction_hash"
        ].to_list() == ["anything"]

    def test_a_denormal_ic_is_as_degenerate_as_a_null_one(self, case_dir: Path) -> None:
        """规则的第二个分支；若只检查 NULL，就会漏掉这种情况。"""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate="denormal")
        _candidate(case_dir, "clean", sharpe=0.5)
        cand = pl.DataFrame({"prediction_hash": ["pred_deg_validation", "pred_clean_validation"]})

        kept = paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand)

        assert kept["prediction_hash"].to_list() == ["pred_clean_validation"]

    def test_an_empty_field_is_returned_as_it_came(self, case_dir: Path) -> None:
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        cand = pl.DataFrame(schema={"prediction_hash": pl.Utf8})

        assert paired_metrics._drop_degenerate_predictions(FIXTURE_CASE_STUDY, cand).is_empty()


class TestTheCarrierWalk:
    """必须在实际排名的位置应用筛选，而不只是提供筛选函数。"""

    def test_a_degenerate_row_does_not_become_the_carrier_by_outranking(
        self, case_dir: Path
    ) -> None:
        """核心验证：该项 Sharpe 最高，但仍不得成为 pair 的 carrier。"""
        _candidate(case_dir, "deg", sharpe=0.9, degenerate=True)
        _candidate(case_dir, "clean", sharpe=0.5)
        explorer = _Explorer(
            [
                ("bt_deg_validation", "pred_deg_validation", 0.9),
                ("bt_clean_validation", "pred_clean_validation", 0.5),
            ]
        )

        carrier = paired_metrics._val_rank1_carrier(
            FIXTURE_CASE_STUDY, explorer, label_restriction=None, rung=None
        )

        assert carrier is not None, "the clean candidate has a holdout sibling and must be found"
        assert carrier["prediction_hash"] == "pred_clean_validation"

    def test_the_same_row_is_the_carrier_when_its_folds_are_scored(self, case_dir: Path) -> None:
        """让上一个测试有意义的对照组。

        registry 和排名均相同，只移除一个 NULL IC。如果没有该对照，即使 walk 根本未访问排名第一的行，上一个断言也可能通过。
        """
        _candidate(case_dir, "deg", sharpe=0.9)
        _candidate(case_dir, "clean", sharpe=0.5)
        explorer = _Explorer(
            [
                ("bt_deg_validation", "pred_deg_validation", 0.9),
                ("bt_clean_validation", "pred_clean_validation", 0.5),
            ]
        )

        carrier = paired_metrics._val_rank1_carrier(
            FIXTURE_CASE_STUDY, explorer, label_restriction=None, rung=None
        )

        assert carrier is not None
        assert carrier["prediction_hash"] == "pred_deg_validation"
