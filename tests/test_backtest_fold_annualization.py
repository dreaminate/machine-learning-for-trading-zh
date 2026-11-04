"""逐 fold 回测指标必须按收益序列的频率年化。

`daily_returns` 无论策略多久调仓，每个交易时段都保留一行。若按*调仓频率*年化，Sharpe、
Sortino 和波动率会按 sqrt(true_ppy / cadence_ppy) 被低估。对于按月调仓、使用日收益的 ETF 策略，
该比率是 sqrt(252/12) = 4.583。正因如此，ETF 各 fold 的 Sharpe 落在 [-0.040, +0.618]，
而同一收益序列的全区间 Sharpe 为 +1.3256。CAGR 的复利指数中也包含该因子，因此 CAGR 也会变化，
但变化幅度不按该比率缩放；Calmar 会随 CAGR 变化。total_return 和 max_drawdown 不变。

权威来源是每个案例研究 setup.yaml 中的 `evaluation.periods_per_year`。只有它能区分真正的月度序列
（`us_firm_characteristics`，12）和按月调仓、每日盯市的策略（`etfs`，252）。查日历会把前者判错，
查调仓频率会把后者判错。
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.uncertainty import periods_per_year_from_setup

CASE_STUDIES = [
    "cme_futures",
    "crypto_perps_funding",
    "etfs",
    "fx_pairs",
    "nasdaq100_microstructure",
    "sp500_equity_option_analytics",
    "sp500_options",
    "us_equities_panel",
    "us_firm_characteristics",
]


@pytest.mark.parametrize("case_study", CASE_STUDIES)
def test_every_case_study_declares_periods_per_year(case_study: str) -> None:
    """修复依赖每个案例研究都声明该值，因此固定这一要求。"""
    assert periods_per_year_from_setup(case_study) > 0


def test_daily_marked_case_studies_are_not_annualized_at_rebalance_cadence() -> None:
    """`etfs` 按月调仓，却按日盯市 → 252，而非 12。

    这正是 bug 的具体混淆。若有人根据 `rebalance.cadence` 重新推导年化因子，本测试就会失败。
    """
    assert periods_per_year_from_setup("etfs") == 252
    assert periods_per_year_from_setup("crypto_perps_funding") == 365
    # 唯一一个收益网格确实为月度的案例研究。
    assert periods_per_year_from_setup("us_firm_characteristics") == 12


def _sharpe(returns: np.ndarray, ppy: int) -> float:
    return float(returns.mean() / returns.std(ddof=1) * math.sqrt(ppy))


def test_fold_metrics_use_setup_value_when_caller_passes_zero(monkeypatch) -> None:
    """`periods_per_year=0` 必须通过 setup.yaml 解析，而不是查询日历。

    修复前，零值分支会直接进入交易所日历查询；该查询对每个股票市场都返回 ~252，因此与
    `us_firm_characteristics` 声明的 12 不同。此处直接提供 fold 边界，而不从建模数据集读取，
    以便在不依赖磁盘数据的情况下固定解析分支。

    区分性检查：对照修复前实现，计算出的 Sharpe 是按 252 年化的结果，第一条断言会失败。
    """
    import case_studies.utils.cv_window as cv_window
    from case_studies.utils.registry.metrics import compute_backtest_fold_metrics

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [{"fold": 0, "val_start": "2020-01-31", "val_end": "2021-12-31"}],
    )

    ts = pl.date_range(date(2020, 1, 31), date(2021, 12, 31), interval="1mo", eager=True)
    rng = np.random.default_rng(7)
    rets = rng.normal(0.004, 0.03, len(ts))
    frame = pl.DataFrame({"timestamp": ts, "daily_return": rets})

    out = compute_backtest_fold_metrics(
        frame, "us_firm_characteristics", label="fwd_ret_1m", periods_per_year=0
    )

    assert set(out) == {0}
    assert out[0]["sharpe"] == pytest.approx(_sharpe(rets, 12), rel=1e-6)
    # 交易所日历回退逻辑原本会得到的值。
    assert out[0]["sharpe"] != pytest.approx(_sharpe(rets, 252), rel=1e-6)


def test_fold_metrics_reconcile_the_setup_value_against_a_thinned_grid(monkeypatch) -> None:
    """省略参数的路径用于回填，也会遇到被稀疏化的网格。

    `BacktestExplorer.backfill_fold_metrics` 会读取已存储的 `daily_returns.parquet`，并在未传入年化因子的情况下
    调用 `compute_backtest_fold_metrics`。这些产物包括向量化路径写出的文件，后者已稀疏到调仓日期。若在此处使用
    声明的 252，就会按日频率对每年约 74 行的数据年化，导致回填的 fold 指标与其旁边保存的整体指标相矛盾。

    区分性检查：无条件读取 setup.yaml（该路径在调整前的做法）会得到 252，而最后一条断言正是要拒绝该值。
    """
    import case_studies.utils.cv_window as cv_window
    from case_studies.utils.registry.metrics import compute_backtest_fold_metrics

    monkeypatch.setattr(
        cv_window,
        "fold_boundaries",
        lambda cs, label: [{"fold": 0, "val_start": "2014-01-01", "val_end": "2021-12-31"}],
    )

    ts = pl.date_range(
        date(2014, 1, 1), date(2021, 12, 31), interval="1d", eager=True
    ).gather_every(5)
    rng = np.random.default_rng(13)
    rets = rng.normal(0.001, 0.02, len(ts))
    frame = pl.DataFrame({"timestamp": ts, "daily_return": rets})

    out = compute_backtest_fold_metrics(frame, "sp500_options", label="ret_to_expiry")

    observed = int(len(ts) / ((ts[-1] - ts[0]).days / 365.25))
    assert observed < 120, "expected the thinned grid to be materially coarser than daily"
    assert out[0]["sharpe"] == pytest.approx(_sharpe(rets, observed), rel=1e-6)
    assert out[0]["sharpe"] != pytest.approx(_sharpe(rets, 252), rel=1e-6)


def _vectorized(case_study: str, label: str, cadence: str, ts) -> tuple[dict, np.ndarray]:
    from case_studies.utils.backtest_runner import _run_vectorized

    rng = np.random.default_rng(11)
    y_true = rng.normal(0.002, 0.02, len(ts))
    frame = {"timestamp": ts, "symbol": ["AAA"] * len(ts)}
    out = _run_vectorized(
        weights=pl.DataFrame({**frame, "weight": [1.0] * len(ts)}),
        predictions=pl.DataFrame({**frame, "y_true": y_true, "y_pred": y_true}),
        prices=pl.DataFrame({**frame, "close": 100.0}),
        cost_spec={"model": "percentage", "commission_bps": 0.0, "slippage_bps": 0.0},
        cadence=cadence,
        label=label,
        case_study=case_study,
        initial_cash=1e6,
        prediction_hash=None,
    )
    return out, out["daily_returns"]["daily_return"].to_numpy()


def test_vectorized_path_uses_declared_frequency_when_the_grid_matches_it() -> None:
    """生产环境会通过此路径处理 `us_firm_characteristics` 案例研究。

    其 rebalance_step 为 1，预测频率为月度，因此该函数写出的网格也是月度的，声明的 12 与之相符。
    """
    ts = pl.date_range(date(2014, 1, 31), date(2021, 12, 31), interval="1mo", eager=True)
    out, realized = _vectorized("us_firm_characteristics", "fwd_ret_1m", "monthly_month_end", ts)

    assert out["metrics"]["sharpe"] == pytest.approx(_sharpe(realized, 12), rel=1e-6)


def test_vectorized_path_defers_to_the_grid_it_wrote_when_thinning_coarsens_it() -> None:
    """声明值描述的是已登记的网格，并非总能描述当前网格。

    该路径会先将预测稀疏到调仓日期。`sp500_options` 的 rebalance_step 为 5，因此日频预测网格每年约剩 74 行，
    而声明值为 252。此处按 252 年化会使 Sharpe 膨胀 sqrt(252/74) 倍。双向区分性检查：修复前的代码会从
    cadence 表中为 "daily" 取 252；无条件读取 setup.yaml 也会得到 252。
    """
    ts = pl.date_range(date(2014, 1, 1), date(2021, 12, 31), interval="1d", eager=True)
    out, realized = _vectorized("sp500_options", "ret_to_expiry", "daily", ts)

    n = len(realized)
    span_years = (ts[-1] - ts[0]).days / 365.25
    observed = n / span_years
    assert observed < 120, "expected the thinned grid to be materially coarser than daily"
    assert out["metrics"]["sharpe"] == pytest.approx(_sharpe(realized, int(observed)), rel=1e-6)
    assert out["metrics"]["sharpe"] != pytest.approx(_sharpe(realized, 252), rel=1e-6)


def test_overall_and_fold_metrics_resolve_the_same_factor() -> None:
    """同一次回测的整体指标和逐 fold 指标必须采用相同的年化频率。

    `run_backtest` 和 `_run_vectorized` 都会针对同一个收益 frame 调用 `resolve_periods_per_year`，因此，若稀疏网格使整体指标偏离声明值，逐 fold 指标也会同步偏离。
    """
    from case_studies.utils.backtest_runner import resolve_periods_per_year

    daily = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 1), date(2021, 12, 31), "1d", eager=True),
            "daily_return": 0.001,
        }
    )
    assert resolve_periods_per_year("etfs", daily) == 252

    # 网格已明显稀疏到低于声明的 252 时，不得仍按 252 年化。
    thinned = daily.gather_every(5)
    assert resolve_periods_per_year("sp500_options", thinned) < 120

    # 真正的月度序列若声明值为 12，就应保持这一整数值。
    monthly = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 31), date(2021, 12, 31), "1mo", eager=True),
            "daily_return": 0.001,
        }
    )
    assert resolve_periods_per_year("us_firm_characteristics", monthly) == 12


def test_a_long_internal_gap_does_not_look_like_a_coarser_grid() -> None:
    """日频序列中出现缺口，并不能证明该序列不是日频的。

    按行数除以经过时长的比率无法区分市场停牌与网格稀疏；若把有缺口的日频序列误认为低频序列，就会按低于
    其自身惯例的频率年化。这里改为按典型间隔测量频率，因此会同时从计数和时间跨度中剔除该缺口。

    区分性检查：断言朴素密度远低于 252，足以越过校准阈值并覆盖声明值。
    """
    from case_studies.utils.backtest_runner import (
        observed_periods_per_year,
        reconcile_periods_per_year,
    )

    sessions = pl.date_range(date(2016, 1, 1), date(2021, 12, 31), "1d", eager=True).filter(
        pl.date_range(date(2016, 1, 1), date(2021, 12, 31), "1d", eager=True).dt.weekday() <= 5
    )
    # 市场在六年中的三年半处于停摆状态。
    gapped = sessions.filter((sessions < date(2017, 7, 1)) | (sessions >= date(2021, 1, 1)))
    frame = pl.DataFrame({"timestamp": gapped, "daily_return": 0.001})

    naive_density = len(gapped) / ((gapped[-1] - gapped[0]).days / 365.25)
    assert naive_density < 126, "test is only meaningful if the naive measure would have fired"

    assert observed_periods_per_year(frame) == pytest.approx(252, rel=0.05)
    assert reconcile_periods_per_year(252, frame, case_study="etfs") == 252

    # 稀疏网格仍必须被识别，否则这一守卫就没有作用。
    thinned = pl.DataFrame({"timestamp": sessions.gather_every(5), "daily_return": 0.001})
    assert reconcile_periods_per_year(252, thinned, case_study="sp500_options") < 120


def test_an_intraday_grid_is_not_annualized_above_its_declared_convention() -> None:
    """网格比声明值更密，说明 setup.yaml 已过时，不代表可以夸大指标。

    去掉隔夜间隔会让 NYSE 的 15 分钟序列看起来连续，因此测得的频率约为每年 35,000 次，而声明频率为 252，
    适用于 `nasdaq100_microstructure`。采用该测量值会使 Sharpe 约放大 12 倍。只有当网格比声明值更稀疏时
    才会覆盖声明值，而稀疏化正是网格唯一可能发生的变化。
    """
    from case_studies.utils.backtest_runner import (
        observed_periods_per_year,
        reconcile_periods_per_year,
    )

    session_bars = []
    for day in pl.date_range(date(2021, 1, 4), date(2021, 12, 31), "1d", eager=True):
        if day.weekday() > 5:
            continue
        session_bars += [
            datetime(day.year, day.month, day.day, 9, 30) + timedelta(minutes=15 * i)
            for i in range(26)
        ]
    frame = pl.DataFrame({"timestamp": session_bars, "daily_return": 0.0001})

    assert observed_periods_per_year(frame) > 20_000, "overnight gaps are dropped by design"
    assert reconcile_periods_per_year(252, frame, case_study="nasdaq100_microstructure") == 252


def test_engine_path_annualizes_like_the_rest_of_the_pipeline() -> None:
    """引擎路径读取交易所日历，但没有任何案例研究声明使用该日历值。

    `calendar_periods_per_year` 对每个股票市场都返回 252，因此由引擎运行的 `us_firm_characteristics` 会将整体指标
    按 252 年化，而逐 fold 指标使用声明的 12；并列保存的两个 Sharpe 相差 4.58 倍。区分性检查：直接断言了日历值，
    因此再次采用该值会导致第二条断言失败。
    """
    from case_studies.utils.backtest_runner import (
        calendar_periods_per_year,
        overall_periods_per_year,
    )

    monthly = pl.DataFrame(
        {
            "timestamp": pl.date_range(date(2014, 1, 31), date(2021, 12, 31), "1mo", eager=True),
            "daily_return": 0.001,
        }
    )

    assert calendar_periods_per_year("NYSE") == 252
    assert overall_periods_per_year("us_firm_characteristics", "NYSE", monthly) == 12
    # 未指定案例研究 → 没有声明值，因此继续采用日历值。
    assert overall_periods_per_year(None, "NYSE", monthly) == 252


def test_cadence_table_is_gone() -> None:
    """已删除的表格是缺陷来源；应保持删除状态。"""
    import case_studies.utils.backtest_runner as br

    assert not hasattr(br, "_PERIODS_PER_YEAR")
