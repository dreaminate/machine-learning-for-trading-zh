"""重建时必须能够移除不再生成的记录。

`register_paired_metrics` 是以 `(challenger_hash, benchmark_hash)` 为键的 UPSERT 操作。这适用于追加数据的调用方，但也意味着使用不同选择重建时，新配对会*追加在*旧选择的记录旁边，而非替换旧记录。`derived_tables_off_canonical_universe` 报告该表过时时，`18_strategy_analysis` 会触发重建；若重建后表仍然过时，下次运行就会再次报告过时，而且表中会同时包含两套选择对应的比较结果。
"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from case_studies.utils import paired_metrics as pm
from case_studies.utils.paired_metrics import _prune_paired_metrics
from case_studies.utils.registry.store import _open_registry
from case_studies.utils.uncertainty import ENTIRE_REGISTRY, NO_CARRIER


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    case_dir = tmp_path / "nasdaq100_microstructure"
    (case_dir / "run_log").mkdir(parents=True)
    # 使用注册表自身的 schema，而非手工构造的替代项：`register_paired_metrics`
    # 会写入所有列，因此只有两列的表格可能通过本测试，却在实际使用时失败。
    _open_registry(case_dir).close()
    return case_dir


def _pairs(case_dir: Path) -> set[tuple[str, str]]:
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        return set(
            db.execute("SELECT challenger_hash, benchmark_hash FROM backtest_paired_metrics")
        )


def _seed(case_dir: Path, *pairs: tuple[str, str]) -> None:
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.executemany(
            "INSERT INTO backtest_paired_metrics "
            "(challenger_hash, benchmark_hash, computed_at) VALUES (?, ?, '2026-01-01T00:00:00Z')",
            pairs,
        )


def _seed_run(case_dir: Path, backtest_hash: str) -> None:
    """`backtest_paired_metrics.challenger_hash` 有外键；`benchmark_hash` 则有意不设外键。"""
    with sqlite3.connect(case_dir / "run_log" / "registry.db") as db:
        db.execute(
            "INSERT OR IGNORE INTO backtest_runs "
            "(backtest_hash, prediction_hash, created_at) VALUES (?, 'pred', ?)",
            (backtest_hash, "2026-01-01T00:00:00Z"),
        )


def test_a_pair_from_an_earlier_selection_is_removed(case_dir: Path) -> None:
    _seed(case_dir, ("full_leader", "side_ew:x"), ("feasible_leader", "side_ew:x"))

    n = _prune_paired_metrics(
        "nasdaq100_microstructure", {("feasible_leader", "side_ew:x")}, case_dir, False
    )

    assert n == 1
    assert _pairs(case_dir) == {("feasible_leader", "side_ew:x")}


def test_the_pairs_this_run_wrote_survive(case_dir: Path) -> None:
    written = {("a", "b"), ("c", "d")}
    _seed(case_dir, *written)

    assert _prune_paired_metrics("nasdaq100_microstructure", written, case_dir, False) == 0
    assert _pairs(case_dir) == written


def test_a_run_that_wrote_nothing_destroys_nothing(case_dir: Path) -> None:
    """任何配对被跳过都意味着重建失败，而非规范快照为空。

    基准制品缺失时会跳过所有配对。若将其视为“快照为空”，就会删除最后一批有效记录，且没有可用结果回退。
    """
    _seed(case_dir, ("a", "b"))

    assert _prune_paired_metrics("nasdaq100_microstructure", set(), case_dir, False) == 0
    assert _pairs(case_dir) == {("a", "b")}


def test_a_case_dir_with_no_registry_is_not_an_error(tmp_path: Path) -> None:
    assert _prune_paired_metrics("nasdaq100_microstructure", {("a", "b")}, tmp_path, False) == 0


class TestTheRebuildEntryPoint:
    """验证 `18_strategy_analysis` 调用的 `populate_paired_metrics(replace_all=True)`。"""

    @staticmethod
    def _explorer(rows: pl.DataFrame):
        class _Explorer:
            def best(
                self,
                *,
                stage: str,
                top_n: int,
                prediction_hashes: list[str] | None = None,
            ) -> pl.DataFrame:
                if prediction_hashes is None:
                    return rows
                return rows.filter(pl.col("prediction_hash").is_in(prediction_hashes))

            def champion_lineage(self, _prediction_hash: str) -> dict:
                return {}

        return _Explorer()

    @staticmethod
    def _leader_row() -> pl.DataFrame:
        return pl.DataFrame(
            {
                "backtest_hash": ["feasible_leader"],
                "prediction_hash": ["pred"],
                "label": ["fwd_ret_5m"],
                "family": ["gbm"],
                "sharpe": [1.5],
            }
        )

    def _stub_pair_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """让第 1 组配对成功，后续配对全部被跳过。"""
        returns = pl.DataFrame(
            {
                "timestamp": pl.date_range(date(2024, 1, 1), date(2024, 12, 31), "1d", eager=True),
                "ret": [0.001] * 366,
            }
        )
        monkeypatch.setattr(pm, "_aligned_returns", lambda cs, h: returns)
        monkeypatch.setattr(
            pm,
            "_benchmark_returns_from_artifact",
            lambda cs, label, period="overall": (
                ("side_ew:nasdaq100_microstructure:fwd_ret_5m", returns, label)
                if period == "overall"
                else None
            ),
        )
        monkeypatch.setattr(pm, "compute_paired_uncertainty", lambda *a, **k: {"sharpe_diff": 0.1})
        monkeypatch.setattr(
            pm, "_val_rank1_carrier", lambda *a, **k: {"spec": {}, "prediction_hash": None}
        )
        monkeypatch.setattr(pm, "_holdout_lineage_for", lambda *a, **k: None)

    def test_the_previous_selections_rows_are_gone_after_a_rebuild(
        self, case_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_run(case_dir, "full_leader")
        _seed_run(case_dir, "feasible_leader")
        _seed(case_dir, ("full_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m"))
        self._stub_pair_one(monkeypatch)

        pm.populate_paired_metrics(
            "nasdaq100_microstructure",
            self._explorer(self._leader_row()),
            replace_all=True,
            carrier=NO_CARRIER,
            prediction_hashes=ENTIRE_REGISTRY,
            verbose=False,
            write_case_dir=case_dir,
        )

        assert _pairs(case_dir) == {
            ("feasible_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m")
        }

    def test_replace_all_false_leaves_the_earlier_rows(
        self, case_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """replace_all 为 False 时采用追加方式；显式请求该行为的调用方必须继续获得此结果。"""
        _seed_run(case_dir, "full_leader")
        _seed_run(case_dir, "feasible_leader")
        _seed(case_dir, ("full_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m"))
        self._stub_pair_one(monkeypatch)

        pm.populate_paired_metrics(
            "nasdaq100_microstructure",
            self._explorer(self._leader_row()),
            replace_all=False,
            carrier=NO_CARRIER,
            prediction_hashes=ENTIRE_REGISTRY,
            verbose=False,
            write_case_dir=case_dir,
        )

        assert ("full_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m") in _pairs(case_dir)

    def test_a_run_that_produced_no_candidate_leaves_the_table_alone(self, case_dir: Path) -> None:
        """没有候选项表示该注册表无法用于重建，而非快照为空。"""
        _seed(case_dir, ("full_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m"))

        pm.populate_paired_metrics(
            "nasdaq100_microstructure",
            self._explorer(pl.DataFrame()),
            replace_all=True,
            carrier=NO_CARRIER,
            prediction_hashes=ENTIRE_REGISTRY,
            verbose=False,
            write_case_dir=case_dir,
        )

        assert _pairs(case_dir) == {("full_leader", "side_ew:nasdaq100_microstructure:fwd_ret_5m")}
