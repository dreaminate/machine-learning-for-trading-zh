"""按标签设置决策频率：在包含多个标签期限的案例研究中，每个标签使用自身的交易网格。

单个 ``decision.cadence`` 会强制案例研究中的所有标签使用同一再平衡日程，因此月频案例研究中的 5 日预测会持有 21 个交易时段——标签衡量的区间与回测交易的区间不同。``decision.cadence_by_label`` 可逐标签覆盖默认频率；未列出某标签时，该标签保持原有行为，从而确保所有已登记规格仍保持一致。
"""

from datetime import date, datetime

import polars as pl
import pytest

from case_studies.utils.backtest_loaders import BacktestConfig, resolve_rebalance_timestamps


def _weekdays(start: str, end: str) -> pl.Series:
    dates = pl.date_range(
        pl.lit(datetime.strptime(start, "%Y-%m-%d")),
        pl.lit(datetime.strptime(end, "%Y-%m-%d")),
        interval="1d",
        eager=True,
    )
    return pl.DataFrame({"ts": dates}).filter(pl.col("ts").dt.weekday() <= 5)["ts"].sort()


def _config(**over) -> BacktestConfig:
    base = dict(
        case_study_id="etfs",
        primary_label="fwd_ret_21d",
        label_buffer="",
        calendar="NYSE",
        cadence="monthly_month_end",
        execution_delay="next_bar_open",
        commission_bps=1.0,
        slippage_bps=1.0,
        costs_class="material",
        long_short=False,
        holdout_start="2024-01-01",
        holdout_end="2024-12-31",
        n_splits=8,
        raw_costs={},
    )
    base.update(over)
    return BacktestConfig(**base)


class TestCadenceFor:
    def test_no_overrides_every_label_gets_the_case_study_cadence(self):
        cfg = _config()
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"
        assert cfg.cadence_for("fwd_ret_5d") == "monthly_month_end"
        assert cfg.cadence_for(None) == "monthly_month_end"

    def test_declared_label_gets_its_own_cadence(self):
        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        assert cfg.cadence_for("fwd_ret_5d") == "weekly_friday_close"
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"

    def test_unlabelled_caller_gets_the_default_not_an_override(self):
        """覆盖设置绝不能泄漏到未指定标签的调用中。"""
        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        assert cfg.cadence_for() == "monthly_month_end"
        assert cfg.cadence_for("") == "monthly_month_end"


class TestBiweeklySchedule:
    def test_biweekly_is_half_of_weekly(self):
        ts = _weekdays("2020-01-01", "2020-12-31")
        weekly = resolve_rebalance_timestamps(ts, "weekly_friday_close")
        biweekly = resolve_rebalance_timestamps(ts, "biweekly")
        assert 0 < len(biweekly) < len(weekly)
        assert abs(len(biweekly) - len(weekly) / 2) <= 1

    def test_biweekly_dates_are_a_subset_of_weekly_dates(self):
        ts = _weekdays("2020-01-01", "2020-12-31")
        weekly = set(resolve_rebalance_timestamps(ts, "weekly_friday_close").to_list())
        biweekly = set(resolve_rebalance_timestamps(ts, "biweekly").to_list())
        assert biweekly <= weekly

    def test_biweekly_phase_does_not_depend_on_the_window_loaded(self):
        """两个调用方即使加载不同长度的窗口，也必须落在相同的日历日期上。

        若根据解析列表中的位置确定奇偶关系，两个窗口会发生交错：晚一周开始的切分会恰好在另一个切分跳过的周进行再平衡，同一策略也会因读取历史数据的长度不同而登记不同日程。
        """
        full = resolve_rebalance_timestamps(_weekdays("2020-01-01", "2020-12-31"), "biweekly")
        late = resolve_rebalance_timestamps(_weekdays("2020-04-06", "2020-12-31"), "biweekly")
        overlap = [t for t in full.to_list() if t >= date(2020, 4, 6)]
        assert late.to_list() == overlap

    def test_gaps_stay_fourteen_days_across_a_52_week_year_boundary(self):
        """2020 年是 53 周的 ISO 年；2021 和 2022 年则各为 52 周。

        采用 ``iso_year * 53 + iso_week`` 形式的计数器，在每个 52 周边界都会跳增两次，从而翻转奇偶性，并在此处产生 7 日或 21 日的间隔。以固定星期一为起点计算经过的周数则不会产生此问题。

        窗口跨越两个边界：从 53 周的 2020 年进入 2021 年，以及从 2021 年进入 2022 年。这样选择是因为缺陷会在 52 周年份末尾出现，而本测试旧版未覆盖该位置。本测试还精确断言间隔为 14 天，而非范围；若上限设为 21 天，就会允许缺陷产生的 21 天间隔通过。
        """
        ts = _weekdays("2020-10-01", "2022-04-01")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        gaps = [(b - a).days for a, b in zip(dates, dates[1:], strict=False)]
        assert gaps, "no rebalance dates resolved"
        assert set(gaps) == {14}, sorted(set(gaps))
        assert any(d.year == 2021 and d.month == 12 for d in dates), dates[:5]
        assert any(d.year == 2022 and d.month == 1 for d in dates), dates[:5]

    def test_every_gap_is_two_calendar_weeks_apart_in_monday_terms(self):
        """不变量：相邻再平衡日期恰好相隔 2 个 ISO 周。"""
        from datetime import timedelta

        ts = _weekdays("2019-01-01", "2022-12-31")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        mondays = [d - timedelta(days=d.weekday()) for d in dates]
        deltas = {(b - a).days for a, b in zip(mondays, mondays[1:], strict=False)}
        assert deltas == {14}, sorted(deltas)

    def test_gaps_are_about_fourteen_days(self):
        """按星期一计相隔两周，但周内交易时段会变化。

        再平衡发生在该周最后一个可用交易时段，因此遇到假期缩短的一周时，会在周四结束，与下一周周五相隔 13 天而非 14 天。精确不变量是上方按星期一计算的规则；本测试则限制真实日历可能造成的最大偏差。
        """
        ts = _weekdays("2020-01-01", "2020-12-31")
        dates = resolve_rebalance_timestamps(ts, "biweekly").to_list()
        gaps = {(b - a).days for a, b in zip(dates, dates[1:], strict=False)}
        assert min(gaps) >= 10 and max(gaps) <= 18, sorted(gaps)


class TestBuildSpecRefusesAnUnlabelledCall:
    def test_declaring_overrides_makes_label_required(self):
        """若静默使用默认频率，就会在错误网格上登记规格。"""
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        with pytest.raises(ValueError, match="cadence_by_label"):
            build_backtest_spec(
                "etfs",
                cfg,
                prices=pl.DataFrame({"symbol": ["A"], "timestamp": [datetime(2020, 1, 2)]}),
                prediction_hash="h",
                initial_cash=100_000.0,
                signal={"method": "equal_weight_top_k", "top_k": 2},
            )

    def test_no_cadence_override_means_the_case_study_default(self):
        """Declaring no per-label cadence still resolves to the case-study cadence.

        The label is passed because `labels.rebalance_step` makes it mandatory for every
        case study that declares one - etfs does - not because
        this case study overrides a cadence. What is asserted here is the cadence.
        """
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config()
        spec = build_backtest_spec(
            "etfs",
            cfg,
            prices=pl.DataFrame(
                {
                    "symbol": ["A", "A"],
                    "timestamp": [datetime(2020, 1, 2), datetime(2020, 1, 3)],
                    "close": [1.0, 1.1],
                }
            ),
            prediction_hash="h",
            initial_cash=100_000.0,
            signal={"method": "equal_weight_top_k", "top_k": 2},
            label="fwd_ret_21d",
        )
        assert spec["strategy"]["rebalance"]["cadence"] == "monthly_month_end"


class TestTwoLabelsTradeDifferentGrids:
    def test_the_cadence_reaches_the_spec_and_separates_the_two(self):
        """此功能的目的：同一信号、两个标签、两种日程、两个身份。"""
        from case_studies.utils.backtest_presets import build_backtest_spec

        cfg = _config(cadence_by_label={"fwd_ret_5d": "weekly_friday_close"})
        prices = pl.DataFrame(
            {
                "symbol": ["A", "A"],
                "timestamp": [datetime(2020, 1, 2), datetime(2020, 1, 3)],
                "close": [1.0, 1.1],
            }
        )
        kw = dict(
            prices=prices,
            prediction_hash="h",
            initial_cash=100_000.0,
            signal={"method": "equal_weight_top_k", "top_k": 2},
        )
        long_spec = build_backtest_spec("etfs", cfg, label="fwd_ret_21d", **kw)
        short_spec = build_backtest_spec("etfs", cfg, label="fwd_ret_5d", **kw)
        assert long_spec["strategy"]["rebalance"]["cadence"] == "monthly_month_end"
        assert short_spec["strategy"]["rebalance"]["cadence"] == "weekly_friday_close"
        assert long_spec["strategy"]["rebalance"] != short_spec["strategy"]["rebalance"]


class TestEffectiveScheduleAfterThinning:
    """cadence 与 rebalance_step 共同作用；两者决定持有期。

    rebalance_step 的存在，是因为过去所有标签共用一个频率网格：若 10 时段标签按周频交易，就必须隔次跳过决策，否则持有期会重叠。现在每个标签都有自身网格，步长应针对该网格按 ceil(horizon / cadence) 计算；若沿用旧值，就会对已稀疏的日程再次抽稀。本测试使用真实 setup.yaml，而非夹具，以捕捉该问题。
    """

    def test_seoa_ten_day_labels_end_up_ten_sessions_apart(self):
        from case_studies.utils.backtest_loaders import (
            get_backtest_config,
            get_rebalance_step,
            resolve_rebalance_timestamps,
        )

        cfg = get_backtest_config("sp500_equity_option_analytics")
        ts = _weekdays("2020-01-01", "2020-12-31")
        for label, horizon_sessions in [("fwd_ret_10d", 10), ("fwd_dir_10d", 10)]:
            schedule = resolve_rebalance_timestamps(ts, cfg.cadence_for(label))
            step = get_rebalance_step("sp500_equity_option_analytics", label)
            traded = schedule.to_list()[::step]
            gaps = [(b - a).days for a, b in zip(traded, traded[1:], strict=False)]
            # 10 个交易时段约为 14 个日历日；若步长加倍，间隔就会接近 28 天。
            assert max(gaps) <= 18, (label, step, sorted(set(gaps)))
            assert horizon_sessions <= max(gaps) <= 18

    def test_seoa_five_day_labels_are_unchanged_at_weekly(self):
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        cfg = get_backtest_config("sp500_equity_option_analytics")
        for label in ["fwd_ret_5d", "fwd_ret_risk_adj_5d", "fwd_dir_5d"]:
            assert cfg.cadence_for(label) == "weekly_friday_close"
            assert get_rebalance_step("sp500_equity_option_analytics", label) == 1

    def test_etfs_five_day_label_trades_weekly_with_step_one(self):
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        cfg = get_backtest_config("etfs")
        assert cfg.cadence_for("fwd_ret_5d") == "weekly_friday_close"
        assert cfg.cadence_for("fwd_ret_21d") == "monthly_month_end"
        assert get_rebalance_step("etfs", "fwd_ret_5d") == 1
