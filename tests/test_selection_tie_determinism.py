"""两条排序路径必须采用相同规则处理并列结果。

此数据中的 Sharpe 精确并列是通过构造产生的，而非偶然。一个模型的两次回测若只在不影响收益的 spec 字段上不同——例如从未触发的 overlay、
重跑后输入完全相同的运行，或对已是等权的 top-k 信号再次使用等权 allocation——就会得到完全相同的收益序列，Sharpe 也会逐位一致。根据
2026-09-07 对九个生产注册表的测量，253 个 cohort 中有 17 个 leader 并列，其中 12 个并列会决定最终报告哪个哈希。

有两条彼此独立的路径会从这些数据中选出 rank-1，而它们以前都没有指定并列处理方式：

* `BacktestExplorer.best` 只按 `bm.sharpe DESC` 排序，因此 SQLite 会返回扫描时最先遇到的并列行；
* `uncertainty._cohort_bundle` 使用 `np.nanargmax`，它会返回第一个最大值——这里的“第一个”取决于调用方构造映射的顺序，也就是 SQLite 返回 cohort 的行顺序。

这两条路径反映的是同一个数据库文件的存储特性，而非结果本身，因此同样的注册表内容在重建前后可能得到不同答案；即使读者看到相同行，
若插入历史不同也会产生分歧。并列时应按 backtest hash 决胜，因为它是唯一属于结果本身的键。
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from case_studies.utils.backtest_explorer import BacktestExplorer
from case_studies.utils.uncertainty import compute_cohort_metrics

# 两条序列不同，另两条序列逐位相同。相同的两条构成并列；第三条序列确保 cohort 有一个可能被选错的 leader。
_PERIODS = 60
_RNG = np.random.default_rng(0)
_STRONG = list(_RNG.normal(0.004, 0.01, _PERIODS))
_WEAK = list(_RNG.normal(0.000, 0.01, _PERIODS))


def _frame(values: list[float]) -> pl.DataFrame:
    start = dt.datetime(2024, 1, 1)
    return pl.DataFrame(
        {
            "timestamp": [start + dt.timedelta(days=i) for i in range(len(values))],
            "ret": values,
        }
    )


def test_the_cohort_leader_does_not_depend_on_the_order_the_mapping_was_built_in() -> None:
    """相同记录以两种顺序插入后，必须得到相同 leader。

    `aaa...` 和 `zzz...` 携带同一序列，因此完全并列，数据本身无法区分它们。过去由 `np.nanargmax` 返回映射中顺序最前的最大值，
    而映射顺序取决于 SQLite 返回 cohort 列表的顺序；因此重建注册表后答案会变化，持有相同结果的两个读者也可能意见不同。
    """
    tied_a, tied_z = "aaa000000000", "zzz000000000"
    forward = {
        tied_a: _frame(_STRONG),
        tied_z: _frame(_STRONG),
        "mmm000000000": _frame(_WEAK),
    }
    reverse = {
        tied_z: _frame(_STRONG),
        tied_a: _frame(_STRONG),
        "mmm000000000": _frame(_WEAK),
    }

    leader_forward = compute_cohort_metrics(forward, periods_per_year=252)["leader_hash"]
    leader_reverse = compute_cohort_metrics(reverse, periods_per_year=252)["leader_hash"]

    assert leader_forward == leader_reverse, (
        f"the same cohort named {leader_forward} built one way and {leader_reverse} built "
        "the other; the leader is a property of the results, not of how the mapping was "
        "assembled"
    )
    assert leader_forward == tied_a, (
        f"the leader is {leader_forward}; among rows that tie exactly it has to be the "
        "lowest hash, which is the only key that is a property of the result"
    )


def test_the_explorer_returns_tied_rows_in_hash_order(tmp_path: Path) -> None:
    """只使用 `ORDER BY bm.sharpe DESC` 会把选择权交给 SQLite，而它会按存储顺序返回。

    此处先插入较大的哈希，因此按存储顺序扫描时会先遇到它；没有第二排序键的查询就会将其作为 rank-1。注册表中没有任何依据说明它应当胜出；
    它只是写入得更早。
    """
    case_dir = tmp_path / "fixture_case_study"
    (case_dir / "run_log").mkdir(parents=True)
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
        for backtest_hash in ("zzz_written_first", "aaa_written_second"):
            db.execute(
                "INSERT INTO backtest_runs VALUES (?, 'pred', '{\"strategy\": {}}', 'signal')",
                (backtest_hash,),
            )
            db.execute(
                "INSERT INTO backtest_metrics VALUES (?, 1.25, 0.1, -0.2, 0.3, 0.1, 100)",
                (backtest_hash,),
            )

    ranked = BacktestExplorer("fixture_case_study", case_dir=case_dir).best(top_n=10)

    assert ranked["backtest_hash"].to_list()[0] == "aaa_written_second", (
        f"the explorer ranked {ranked['backtest_hash'].to_list()} first-to-last; the two "
        "carry the same Sharpe, so the order has to come from the hash rather than from "
        "which row was written first"
    )


@pytest.mark.parametrize(
    ("scores", "names", "expected"),
    [
        ([1.0, 3.0, 2.0], ["b", "a", "c"], "a"),
        ([3.0, 1.0, 3.0], ["z", "m", "a"], "a"),
        ([np.nan, 2.0, 2.0], ["a", "z", "m"], "m"),
        ([2.0, np.nan], ["z", "a"], "z"),
    ],
)
def test_the_tie_break_takes_the_lowest_hash_among_the_maxima(
    scores: list[float], names: list[str], expected: str
) -> None:
    """先按最高分排序，再按哈希决胜；NaN 不应进入并列集合。

    第三种情况需要明确说明：`a` 排序最靠前但值为 NaN，因此它不是最大值，不能因字母顺序靠前而胜出。NaN 与任何值都不相等，包括自身，
    所以它不会进入并列集合。

    该函数在测试内部导入，而非模块级导入；这样若构建环境中缺少辅助函数，上面两项测试会因行为不符而失败，而不是在收集阶段导致整个文件失败。
    """
    from case_studies.utils.uncertainty import _leader_index

    assert names[_leader_index(np.asarray(scores), names)] == expected
