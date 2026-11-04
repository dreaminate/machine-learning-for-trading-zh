"""allocator 名称和与其并列显示的 Sharpe 必须来自同一行。

`BacktestExplorer.compare_allocators` 按每个 allocator 所运行配置的平均 Sharpe 对 allocator 排名。若 synthesis 页面从该排名读取名称，
却从 Sharpe 最高的单条 allocation 记录读取数值，就会把两种不同结果配在一起：sweep 中每个 prediction、每种 allocator 的持仓集中度都不同，
因此平均排名最佳的 allocator 通常并不是单条最佳记录所属的 allocator。

2026-09-07 在生产 registry 中检查每个案例研究排名第一的 allocation-stage 行时发现：`etfs` 将 Sharpe 0.8769 与 `risk_parity` 并列显示，
但该数值实际由 `hrp` 产生；`sp500_equity_option_analytics` 将 2.0408 与 `mvo_ledoit_wolf` 并列显示，该数值同样来自 `hrp`。
六个案例中有四个结果一致，因此问题看起来像是正确的。

`allocation_method_of` 会直接从记录行读取 allocator，因此不会出现信息不一致。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.strategy_analysis import allocation_method_of

CASE_STUDY = "fixture_case_study"

# `hrp` 的单条最佳记录 Sharpe 最高，但第二条较差；`risk_parity` 的两条记录都居中，但平均值更高。这对应生产中的实际情形，而非人为构造：
# 当一种 allocator 对 top_k 敏感、另一种不敏感时，持仓集中度 sweep 就会产生这种结果。
_ROWS = [
    ("bt_hrp_best", "hrp", 2.10),
    ("bt_hrp_poor", "hrp", 0.10),
    ("bt_rp_one", "risk_parity", 1.30),
    ("bt_rp_two", "risk_parity", 1.20),
    ("bt_baseline", None, 0.50),
]


@pytest.fixture
def case_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    case_dir = tmp_path / CASE_STUDY
    (case_dir / "run_log").mkdir(parents=True)
    monkeypatch.setattr(
        "utils.paths.get_case_study_dir", lambda case_study, **_: tmp_path / case_study
    )
    with sqlite3.connect(str(case_dir / "run_log" / "registry.db")) as db:
        db.executescript(
            """
            CREATE TABLE training_runs (
                training_hash TEXT PRIMARY KEY, family TEXT, config_name TEXT, label TEXT
            );
            CREATE TABLE prediction_sets (
                prediction_hash TEXT PRIMARY KEY, training_hash TEXT, split TEXT,
                checkpoint_value REAL, checkpoint_kind TEXT
            );
            CREATE TABLE prediction_metrics (
                prediction_hash TEXT PRIMARY KEY, ic_mean REAL, ic_mean_daily REAL,
                ic_ci_lo REAL, ic_ci_hi REAL, ic_n_days REAL
            );
            CREATE TABLE fold_metrics (prediction_hash TEXT, ic REAL);
            CREATE TABLE backtest_runs (
                backtest_hash TEXT PRIMARY KEY, prediction_hash TEXT, spec_json TEXT, stage TEXT
            );
            CREATE TABLE backtest_metrics (
                backtest_hash TEXT PRIMARY KEY, sharpe REAL, cagr REAL, max_drawdown REAL,
                total_return REAL, volatility REAL, num_trades REAL
            );
            INSERT INTO training_runs VALUES ('train', 'gbm', 'cfg', 'fwd_ret_5d');
            INSERT INTO prediction_sets VALUES ('pred', 'train', 'validation', 0, 'iteration');
            INSERT INTO prediction_metrics VALUES ('pred', 0.02, 0.02, 0.0, 0.04, 250);
            INSERT INTO fold_metrics VALUES ('pred', 0.02);
            """
        )
        for backtest_hash, allocator, sharpe in _ROWS:
            strategy: dict = {"signal": {"method": "equal_weight_top_k", "top_k": 10}}
            if allocator is not None:
                strategy["allocation"] = {"method": allocator}
            # 使用 `is_backtest_spec` 能识别的 canonical 结构，即 version 2 且同时包含 `strategy` 和 `backtest_config`；
            # 对其他格式，`strategy_view` 会将整个 spec 当作 strategy 区块读取，而两个 reader 都会经过该逻辑。
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'pred', ?, 'allocation')",
                (
                    backtest_hash,
                    json.dumps({"version": 2, "strategy": strategy, "backtest_config": {}}),
                ),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.2, 0.3, 0.1, 100)",
                (backtest_hash, sharpe),
            )
    return case_dir


def test_the_allocator_reported_is_the_one_on_the_highest_sharpe_row(case_dir: Path) -> None:
    """页面显示的配对值，以及过去为其提供的两种结果。

    `compare_allocators` 会将 `risk_parity` 排在首位，因为它两条记录的平均值高于 `hrp` 的两条记录。页面显示的 Sharpe 来自 `bt_hrp_best`。
    两项单独看都正确，缺陷在于将它们配在了一起。
    """
    explorer = BacktestExplorer(CASE_STUDY, case_dir=case_dir)
    leading = explorer.best(stage="allocation", top_n=10).head(1)
    assert leading["backtest_hash"][0] == "bt_hrp_best"

    mean_ranked = explorer.compare_allocators(stages=("allocation",))["allocator"][0]
    assert mean_ranked == "risk_parity", (
        "the fixture is meant to make the two rankings disagree; if compare_allocators now "
        f"answers {mean_ranked!r} the case no longer exercises the defect"
    )

    assert allocation_method_of(CASE_STUDY, leading["backtest_hash"][0]) == "hrp"


def test_an_allocation_row_with_no_allocation_block_is_named_equal_weight(
    case_dir: Path,
) -> None:
    """等权也是一种 allocation 决策，因此应明确命名，而不是留空。

    ``reference/CASE_STUDY_PIPELINE.md`` 第 12 节指出：baseline 实际执行了 allocation，却"acts as if we didn't allocate"。此处若留空就会被理解为缺少数据。
    """
    assert allocation_method_of(CASE_STUDY, "bt_baseline") == "equal_weight"


@pytest.mark.parametrize("backtest_hash", [None, "", "a_hash_the_registry_has_never_seen"])
def test_an_absent_row_answers_with_nothing_rather_than_raising(
    case_dir: Path, backtest_hash: str | None
) -> None:
    """没有 allocation stage 的案例研究没有 allocator，这并不算错误。"""
    assert allocation_method_of(CASE_STUDY, backtest_hash) == ""
