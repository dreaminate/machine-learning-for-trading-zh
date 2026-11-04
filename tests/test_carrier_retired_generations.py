"""carrier 必须从其发布方仍在发布的代次中选择。

已被 supersede 的 backtest 在其 schema version 下仍然完整，也仍被标记为 ``current``，所以依然会参与排名：
``identity_status`` 表示 registry 能识别该行，并不表示它就是案例研究正在发布的那一行。发布状态记录在 population lineage 中，
本处查询的是 ``resolve_canonical_rank1_lineage``。

本测试固定两种行为，其中第二种不会主动暴露问题。已退役的行即使排名更高，也必须排在有效行之后；
若某字段中*所有*已排名的行都已退役，则必须拒绝，而不是回退，因为回退会返回案例研究未发布的 carrier，且下游无法察觉。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from case_studies.utils import strategy_analysis

FIXTURE_CASE_STUDY = "fixture_case_study"


def _registry(path: Path, rows: list[tuple[str, str, str, float]]) -> None:
    """供 canonical resolver 选择的 registry。

    每行都是 ``(backtest_hash, prediction_hash, stage, sharpe)``。每个出现的 prediction hash 都有其对应的 training run 和 prediction set，
    因此退役一个 prediction 代次不会影响其他代次的行。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as db:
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
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_n_days REAL
            );
            CREATE TABLE official_populations (
                population_hash TEXT PRIMARY KEY, name TEXT, member_kind TEXT,
                supersedes_hash TEXT
            );
            CREATE TABLE official_population_members (
                population_hash TEXT, member_hash TEXT
            );
            """
        )
        for prediction_hash in sorted({prediction for _, prediction, _, _ in rows}):
            training_hash = f"train_{prediction_hash}"
            db.execute(
                "INSERT INTO training_runs VALUES (?, 'owner_config', 'gbm', 'fwd_ret_1m', NULL)",
                (training_hash,),
            )
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, ?, 'validation', NULL, NULL)",
                (prediction_hash, training_hash),
            )
            db.execute(
                "INSERT INTO fold_metrics (prediction_hash, ic) VALUES (?, 0.02)",
                (prediction_hash,),
            )
            db.execute("INSERT INTO prediction_metrics VALUES (?, 0.02, 250)", (prediction_hash,))
        for backtest_hash, prediction_hash, stage, sharpe in rows:
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?, ?)",
                (backtest_hash, prediction_hash, stage, '{"strategy": {"signal": {}}}'),
            )
            db.execute("INSERT INTO backtest_metrics VALUES (?, ?, -0.20)", (backtest_hash, sharpe))


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )
    return tmp_path / FIXTURE_CASE_STUDY


def _supersede(case_dir: Path, *, backtests=None, predictions=None) -> None:
    """写入 lineage，退役部分成员并发布其余成员。

    每种 member kind 都有两个 generation：第一个列出已退役成员，第二个 supersede 它，并列出案例研究当前发布的成员。将数据直接写入 registry，
    而非给 reader 打补丁，因为 resolver 要回答的是*成员关系*问题——当前生效的 population 仍列出了哪些 identity——只有真实 lineage 能回答。
    没有 population 的 registry 不声明任何成员关系；此时排名应保持原样。
    """
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        for member_kind, generations in (
            ("backtest", backtests),
            ("prediction", predictions),
        ):
            if generations is None:
                continue
            retired, published = generations
            db.execute(
                "INSERT INTO official_populations VALUES (?, ?, ?, NULL)",
                (f"{member_kind}_gen1", f"fixture-{member_kind}s", member_kind),
            )
            db.execute(
                "INSERT INTO official_populations VALUES (?, ?, ?, ?)",
                (
                    f"{member_kind}_gen2",
                    f"fixture-{member_kind}s",
                    member_kind,
                    f"{member_kind}_gen1",
                ),
            )
            db.executemany(
                "INSERT INTO official_population_members VALUES (?, ?)",
                [(f"{member_kind}_gen1", member) for member in sorted(retired)]
                + [(f"{member_kind}_gen2", member) for member in sorted(published)],
            )


def test_a_retired_backtest_loses_to_the_live_row_it_outranks(
    case_dir: Path,
) -> None:
    """只按排名会选中 ``retired_run``；是 lineage 将它降了下去。"""
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("retired_run", "pred_old", "allocation", 2.40),
            ("live_run", "pred_new", "allocation", 1.10),
        ],
    )
    _supersede(case_dir, backtests=({"retired_run"}, {"live_run"}))

    assert (
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)["val_backtest_hash"]
        == "live_run"
    )


def test_a_retired_prediction_demotes_the_backtests_that_read_it(
    case_dir: Path,
) -> None:
    """隐藏问题的一侧。

    若重拟合没有改变任何数值，却以新 identity 重新发布了完全相同的预测，那么新旧 backtest 的 Sharpe 会精确到最后一位都相同，
    ORDER BY 会任意返回其中一项。这里特意制造平局：若不筛选 prediction 一侧，本测试选中的结果将取决于运气，而非 lineage。
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("a_retired_run", "pred_old", "allocation", 1.75),
            ("b_live_run", "pred_new", "allocation", 1.75),
        ],
    )
    _supersede(case_dir, predictions=({"pred_old"}, {"pred_new"}))

    resolved = strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)
    assert resolved["val_backtest_hash"] == "b_live_run"
    assert resolved["val_prediction_hash"] == "pred_new"


def test_an_all_retired_field_refuses_rather_than_returning_a_retired_carrier(
    case_dir: Path,
) -> None:
    """不会主动暴露的问题形态。

    所有候选项都属于重建前的代次，而且没有任何候选项以仍然有效的名称重新登记。该案例研究没有发布任何配置，
    因此任何返回结果都不代表它实际发布的配置；而返回的 hash 在下游看来与有效选择完全一样。拒绝信息会指出参与排名的行数。
    """
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("retired_alloc", "pred_old", "allocation", 2.40),
            ("retired_signal", "pred_old", "signal", 1.10),
        ],
    )
    _supersede(
        case_dir,
        backtests=({"retired_alloc", "retired_signal"}, {"a_backtest_from_another_label"}),
    )

    with pytest.raises(RuntimeError, match="superseded generation"):
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)


def test_an_empty_lineage_retires_nothing(case_dir: Path) -> None:
    """从未 supersede 过 population 的案例研究只依据排名进行选择。"""
    _registry(
        case_dir / "run_log" / "registry.db",
        [
            ("top_run", "pred_only", "allocation", 2.40),
            ("second_run", "pred_only", "signal", 1.10),
        ],
    )

    assert (
        strategy_analysis.resolve_canonical_rank1_lineage(FIXTURE_CASE_STUDY)["val_backtest_hash"]
        == "top_run"
    )
