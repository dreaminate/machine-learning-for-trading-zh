"""顶部表格应标明每一行预测时对应的 checkpoint。

一个配置会为每个 checkpoint 发布一个 prediction set，而这些 checkpoint 分别排名；因此十行表格可能会把同一配置按六个 Sharpe 显示六次，
却没有说明它们之间的区别。在 `us_firm_characteristics` 上测得，`best(stage="signal", top_n=10, label="fwd_ret_1m")` 的十行中，
有六行属于 `gbm/leaves_7_mse`，其 `top_k` 为 50，迭代次数分别为 200、
250、300、350、400 和 450，Sharpe 为 2.70 至 2.82。

`checkpoint_kind` 和 `checkpoint_value` 位于 `prediction_sets` 中，而 `best` 已经会连接该表。这与上一层 `top_k` 遇到的是同一缺陷：
展示列无法区分实际存在差异的行。
"""

from __future__ import annotations

import json
import sqlite3

import polars as pl
import pytest

from case_studies.utils.backtest_explorer import (
    BacktestExplorer,
    _drop_rows_a_reader_cannot_tell_apart,
)

# 一个配置、一种集中度、四个 checkpoint，均来自同一次拟合。
CHECKPOINTS = [(200, 2.70), (250, 2.75), (300, 2.82), (350, 2.71)]


def _build_registry(case_dir) -> None:
    run_log = case_dir / "run_log"
    run_log.mkdir(parents=True)
    with sqlite3.connect(run_log / "registry.db") as db:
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
            CREATE TABLE backtest_fold_metrics (
                backtest_hash TEXT, fold_id INTEGER, sharpe REAL
            );
            """
        )
        # 同一次拟合，因此下方所有 checkpoint 都使用同一个 training_hash。
        db.execute(
            "INSERT INTO training_runs VALUES ('train', 'gbm', 'leaves_7_mse', 'fwd_ret_1m')"
        )
        spec = {
            "version": 2,
            "strategy": {
                "signal": {"method": "equal_weight_top_k", "top_k": 50},
                "allocation": {"method": "equal_weight"},
            },
            "backtest_config": {},
        }
        for checkpoint, sharpe in CHECKPOINTS:
            prediction_hash = f"pred_{checkpoint}"
            db.execute(
                "INSERT INTO prediction_sets VALUES (?, 'train', 'validation', ?, 'iteration')",
                (prediction_hash, checkpoint),
            )
            db.execute(
                "INSERT INTO prediction_metrics VALUES (?, 0.1, 0.1, 0.0, 0.2, 4.0)",
                (prediction_hash,),
            )
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, ?, ?, 'signal')",
                (f"bt_{checkpoint}", prediction_hash, json.dumps(spec)),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, ?, 0.1, -0.2, 0.2, 0.1, 100)",
                (f"bt_{checkpoint}", sharpe),
            )


@pytest.fixture
def explorer(tmp_path) -> BacktestExplorer:
    case_dir = tmp_path / "cs"
    _build_registry(case_dir)
    return BacktestExplorer("us_firm_characteristics", case_dir=case_dir)


def test_the_top_table_names_the_checkpoint(explorer) -> None:
    top = explorer.best(stage="signal", top_n=10)

    assert top.height == len(CHECKPOINTS)
    # 如果不显示这些列，结果看起来就像同一策略对应四个 Sharpe。
    assert top["source"].n_unique() == 1
    assert top["top_k"].n_unique() == 1
    assert sorted(top["checkpoint_value"].to_list()) == [c for c, _ in CHECKPOINTS]
    assert set(top["checkpoint_kind"].to_list()) == {"iteration"}


def test_the_checkpoint_sits_beside_the_configuration_it_disambiguates(explorer) -> None:
    columns = explorer.best(stage="signal", top_n=10).columns

    assert columns.index("checkpoint_kind") == columns.index("config_name") + 1
    assert columns.index("checkpoint_value") == columns.index("checkpoint_kind") + 1


def test_the_collapse_does_not_drop_a_row_that_differs_only_by_checkpoint() -> None:
    # `best` 会删除除 `backtest_hash` 外、调用方可见列完全相同的行。
    # 同一次拟合的两个 checkpoint 是两次测量，因此 checkpoint 必须参与比较；
    # 若将其从比较子集中移除，归并就会删掉其中一个结果，页面上也没有信息说明原因。
    rows = pl.DataFrame(
        [
            {
                "backtest_hash": "bt_a",
                "config_name": "leaves_7_mse",
                "checkpoint_kind": "iteration",
                "checkpoint_value": 200,
                "sharpe": 2.70,
            },
            {
                "backtest_hash": "bt_b",
                "config_name": "leaves_7_mse",
                "checkpoint_kind": "iteration",
                "checkpoint_value": 250,
                "sharpe": 2.70,
            },
        ]
    )

    kept = _drop_rows_a_reader_cannot_tell_apart(rows)

    assert kept.height == 2
    assert sorted(kept["checkpoint_value"].to_list()) == [200, 250]


def test_an_empty_result_carries_the_checkpoint_columns(explorer) -> None:
    # 空 frame 按声明的 schema 设置了类型，因此调用方选择这些列时会得到空结果，而非 SchemaError。
    empty = explorer.best(stage="risk_overlay", top_n=10)

    assert empty.is_empty()
    assert "checkpoint_kind" in empty.columns
    assert "checkpoint_value" in empty.columns
