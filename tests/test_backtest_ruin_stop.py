"""An account that loses its capital stops there.

Measured on the `us_firm_characteristics` registry, 2026-09-07: 46 registered
backtests hold a period return below -100%, so their equity compounds through
zero and `(1 + r)` inverts the sign of every later period. The worst of them,
`e7708f4f376a`, reports sharpe 1.547 and cagr 0.687 against a total return of
-202.3. The series below is that run's shape.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from case_studies.utils.backtest_runner import compute_portfolio_metrics

# 109 个月度时期中有一期为 -103.42%，这与 e7708f4f376a 的情况一致。
_RUINED = np.array([0.03] * 40 + [-1.0342] + [0.03] * 68)
_SOLVENT = np.array([0.03] * 40 + [-0.30] + [0.03] * 68)


def _metrics(returns: np.ndarray) -> dict:
    return compute_portfolio_metrics(returns, periods_per_year=12, uncertainty=False)


def test_a_bankrupt_path_reports_no_sharpe() -> None:
    """缺陷所在：权益已经穿过零点的路径仍然参与了排名。"""
    out = _metrics(_RUINED)
    assert out["ruin"] == 1.0
    assert math.isnan(out["sharpe"])
    assert math.isnan(out["sortino"])
    assert math.isnan(out["calmar"])


def test_the_unrankable_value_survives_the_round_trip_a_reader_makes() -> None:
    """应返回 NaN，这样 SQLite 才会存为 NULL，notebook 中的 `f"{x:.3f}"` 仍能打印。

    如果返回 None，`12_portfolio_management` 的进度行会触发 TypeError；其 `except Exception` 会将运行计为失败，
    即使该运行已经成功登记，也会被报告为执行失败。
    """
    sharpe = _metrics(_RUINED)["sharpe"]
    assert f"{sharpe:.3f}" == "nan"
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE m (sharpe REAL)")
    db.execute("INSERT INTO m VALUES (?)", (sharpe,))
    db.execute("INSERT INTO m VALUES (2.0)")
    assert db.execute("SELECT COUNT(*) FROM m WHERE sharpe IS NOT NULL").fetchone()[0] == 1
    assert db.execute("SELECT sharpe FROM m ORDER BY sharpe DESC").fetchall() == [(2.0,), (None,)]


def test_a_path_that_ruins_in_its_first_period_still_reports_the_loss() -> None:
    """诊断库会除以数值为零的滚动最大值，从而返回 NaN。

    `_safe` 会将其变成与 `ruin=1` 并列的 0.0 回撤，看起来就像破产没有造成任何损失。
    """
    out = compute_portfolio_metrics(np.array([-1.2, 0.1]), periods_per_year=12, uncertainty=False)
    assert out["ruin"] == 1.0
    assert out["max_drawdown"] == -1.0
    assert out["total_return"] == -1.0
    assert out["cagr"] == -1.0


def test_a_single_period_wipeout_is_not_a_flat_series() -> None:
    """短序列分支曾将所有指标都报告为零，包括 ruin。"""
    out = compute_portfolio_metrics(np.array([-1.2]), periods_per_year=12, uncertainty=False)
    assert out["ruin"] == 1.0
    assert out["total_return"] == -1.0
    assert out["max_drawdown"] == -1.0
    assert math.isnan(out["sharpe"])


def test_a_bankrupt_path_reports_the_loss_it_actually_took() -> None:
    """这里报告的是本金全部损失，而非原始序列中符号翻转后的乘积。"""
    out = _metrics(_RUINED)
    assert out["total_return"] == -1.0
    assert out["max_drawdown"] == -1.0
    assert out["cagr"] == -1.0
    assert out["ruin_period"] == 40.0


def test_a_solvent_path_is_untouched() -> None:
    """对照组：形态相同但损失仍可承受的路径会保留所有指标。"""
    out = _metrics(_SOLVENT)
    assert out["ruin"] == 0.0
    assert out["ruin_period"] is None
    assert not math.isnan(out["sharpe"])
    assert out["total_return"] > 0.0


def test_the_stop_floors_equity_at_zero_and_holds_it_there() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    stopped, index = apply_ruin_stop(_RUINED)
    assert index == 40
    assert stopped[39] == 0.03  # 破产前的时期保持不变
    assert stopped[40] == -1.0  # 引擎不模拟债权人追索
    assert (stopped[41:] == 0.0).all()  # 无本金、无持仓、无收益
    assert float(np.cumprod(1.0 + stopped)[-1]) == 0.0


def test_the_stop_is_idempotent() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    once, first = apply_ruin_stop(_RUINED)
    twice, second = apply_ruin_stop(once)
    assert first == second == 40
    assert (once == twice).all()


def test_a_solvent_series_passes_through_the_stop_unchanged() -> None:
    from case_studies.utils.backtest_runner import apply_ruin_stop

    stopped, index = apply_ruin_stop(_SOLVENT)
    assert index is None
    assert (stopped == _SOLVENT).all()


def test_the_registered_return_path_stops_where_the_account_does() -> None:
    from case_studies.utils.backtest_runner import stop_returns_at_ruin

    frame = pl.DataFrame(
        {
            "timestamp": pl.date_range(
                pl.date(2009, 1, 1), pl.date(2009, 1, 1) + pl.duration(days=108), eager=True
            ),
            "daily_return": _RUINED,
        }
    )
    stopped, index = stop_returns_at_ruin(frame)
    assert index == 40
    assert stopped.height == frame.height
    assert stopped["timestamp"].to_list() == frame["timestamp"].to_list()
    assert stopped["daily_return"].to_list()[40:] == [-1.0] + [0.0] * 68


def test_a_loss_that_the_book_survives_is_not_ruin() -> None:
    """单期收益低于 -100% 本身并不意味着破产：此前的收益可能吸收这笔损失。"""
    from case_studies.utils.backtest_runner import apply_ruin_stop

    # 权益达到 4.0 后经历 -120% 的时期，结果降至 -0.8：仍属于破产。
    through_zero, index = apply_ruin_stop(np.array([1.0, 1.0, -1.2, 0.1]))
    assert index == 2
    # 若从 4.0 的权益开始经历 -60% 的时期，剩余 1.6，属于回撤而非破产。
    survived, no_index = apply_ruin_stop(np.array([1.0, 1.0, -0.6, 0.1]))
    assert no_index is None
    assert (survived == np.array([1.0, 1.0, -0.6, 0.1])).all()


def test_a_common_support_ranking_puts_a_bankrupt_candidate_last() -> None:
    """null Sharpe 不得在 polars 降序排列中排到最前。

    SQL 的 `ORDER BY ... DESC` 会把 NULL 放在最后；polars 除非另行指定，否则会把它们放在最前。因此，读取这些指标的排名逻辑必须显式规定这一点。
    """
    from case_studies.utils.strategy_analysis import rank_returns_on_common_support

    timestamps = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=108), "1d", eager=True
    )
    ranking = rank_returns_on_common_support(
        {
            "ruined": pl.DataFrame({"timestamp": timestamps, "daily_return": _RUINED}),
            "solvent": pl.DataFrame({"timestamp": timestamps, "daily_return": _SOLVENT}),
        },
        periods_per_year=12,
    )
    assert ranking["backtest_hash"].to_list() == ["solvent", "ruined"]
    assert ranking["sharpe"][1] is None


def test_a_comparison_window_that_misses_the_ruin_does_not_make_it_rankable() -> None:
    """交集窗口可能在账户被清零的时期之前就已结束。

    若将已破产的资产组合限制在破产前的月份，它就不再是可排名的策略；否则，它可能仅凭比较时恰好选中的窗口，排在 Sharpe 为负的偿付能力正常候选项之前。
    """
    from case_studies.utils.strategy_analysis import rank_returns_on_common_support

    early = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=29), "1d", eager=True
    )
    full = pl.datetime_range(
        pl.datetime(2009, 1, 1), pl.datetime(2009, 1, 1) + pl.duration(days=108), "1d", eager=True
    )
    ranking = rank_returns_on_common_support(
        {
            # 它在第 40 期破产，远晚于下方仅 30 天的交集窗口。
            "ruined": pl.DataFrame({"timestamp": full, "daily_return": _RUINED}),
            "losing": pl.DataFrame({"timestamp": early, "daily_return": [-0.01] * 30}),
        },
        periods_per_year=12,
    )
    assert ranking["backtest_hash"].to_list() == ["losing", "ruined"]
    assert ranking["sharpe"][1] is None


def test_the_plumbing_test_refuses_a_bankrupt_random_run(monkeypatch) -> None:
    """没有 Sharpe 可用于容差比较，因此测试会说明原因。"""
    from types import SimpleNamespace

    import case_studies.utils.backtest_runner as br

    spec = {
        "version": 2,
        "strategy": {"rebalance": {"mode": "vectorized"}},
        "backtest_config": {},
    }
    predictions = pl.DataFrame(
        {
            "timestamp": [pl.datetime(2024, 1, 1)] * 2,
            "symbol": ["A", "B"],
            "y_score": [0.8, 0.2],
            "y_true": [0.1, -0.1],
        }
    )
    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kwargs: args[2])
    monkeypatch.setattr(
        br,
        "run_backtest",
        lambda *a, **k: SimpleNamespace(
            metrics={"sharpe": None, "ruin": 1.0, "ruin_period": 40.0, "n_periods": 109}
        ),
    )

    with pytest.raises(ValueError, match="went bankrupt at period 40.0 of 109"):
        br.run_plumbing_test(
            "demo", pl.DataFrame(), spec, predictions=predictions, label="fwd_ret_1m", seed=7
        )


def test_a_bankrupt_run_served_from_the_cache_still_formats(monkeypatch, tmp_path) -> None:
    """skip-if-complete 分支会从 SQLite 读回指标，其中 NaN 会变成 NULL。

    因此，缓存中的破产运行会把 `None` 传给 `f"{sharpe:.3f}"` 格式化语句，而这些语句原本就是为 NaN 设计的；结果它在原本可正常打印的地方失败了。
    """
    import case_studies.utils.backtest_runner as br
    import case_studies.utils.conformal as conformal
    import case_studies.utils.registry.store as store

    case_dir = tmp_path / "cs"
    run_log = case_dir / "run_log"
    backtest_dir = run_log / "backtest" / "cachedhash"
    backtest_dir.mkdir(parents=True)
    pl.DataFrame({"timestamp": [datetime(2009, 1, 1)], "daily_return": [0.0]}).write_parquet(
        backtest_dir / "daily_returns.parquet"
    )
    with sqlite3.connect(run_log / "registry.db") as db:
        db.execute(
            "CREATE TABLE backtest_metrics (backtest_hash TEXT PRIMARY KEY, computed_at TEXT, "
            "sharpe REAL, total_return REAL, ruin REAL)"
        )
        # 引擎写入的情况：输入 NaN，写出 NULL。
        db.execute(
            "INSERT INTO backtest_metrics VALUES ('cachedhash', 'now', ?, -1.0, 1.0)",
            (float("nan"),),
        )
    assert (
        sqlite3.connect(run_log / "registry.db")
        .execute("SELECT sharpe FROM backtest_metrics")
        .fetchone()[0]
        is None
    )

    monkeypatch.setattr(br, "get_backtest_config", lambda _: object())
    monkeypatch.setattr(br, "ensure_backtest_spec", lambda *args, **kw: args[2])
    monkeypatch.setattr(conformal, "ensure_conformal_calibration_identity", lambda spec: spec)
    monkeypatch.setattr(br, "substitute_continuous_return_for_classification", lambda p, *_: p)
    monkeypatch.setattr(store, "_case_dir", lambda _cs: case_dir)
    monkeypatch.setattr(
        br,
        "_refuse_an_allocation_that_produced_no_target",
        lambda *a, **k: None,
        raising=False,
    )

    from case_studies.utils.registry import completeness

    monkeypatch.setattr(
        completeness,
        "backtest_run_status",
        lambda *a, **k: SimpleNamespace(
            complete=True, backtest_hash="cachedhash", summary=lambda: "cached"
        ),
    )
    import case_studies.utils.registry as registry

    monkeypatch.setattr(
        registry,
        "backtest_run_status",
        lambda *a, **k: SimpleNamespace(
            complete=True, backtest_hash="cachedhash", summary=lambda: "cached"
        ),
    )
    monkeypatch.setattr(registry, "backtest_dir", lambda _cs, h: backtest_dir)

    spec = {
        "version": 2,
        "strategy": {
            "signal": {"method": "equal_weight_top_k", "top_k": 1, "long_short": False},
            "rebalance": {"mode": "vectorized", "cadence": "daily", "step": 1},
        },
        "backtest_config": {"cash": {"initial": 1.0}, "account": {}},
    }
    result = br.run_backtest(
        "us_firm_characteristics",
        "pred1",
        spec,
        prices=pl.DataFrame({"timestamp": [datetime(2024, 1, 1)], "symbol": ["A"], "close": [1.0]}),
        predictions=pl.DataFrame(
            {
                "timestamp": [datetime(2024, 1, 1)],
                "symbol": ["A"],
                "y_score": [1.0],
                "y_true": [0.1],
            }
        ),
        register=True,
    )
    assert result.metrics["ruin"] == 1.0
    assert math.isnan(result.metrics["sharpe"])
    # 每个 sweep 结果都会执行 `12_portfolio_management.py:245` 这一行。
    assert f"Sharpe={result.metrics.get('sharpe', 0):.3f}" == "Sharpe=nan"
