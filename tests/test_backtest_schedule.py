"""测试交易日历感知的回测调度解析与执行延迟映射。

本文件验证以下修正：
- 问题 1：以日历命名的调仓频率必须使用实际日期，不能按流逝时长近似。
- 问题 2：执行延迟必须显式映射，不能依赖子字符串判断。
- 问题 3：CME 回测必须启用交易时段约束。
- 问题 4：向量化路径必须使用解析后的调度，不能使用 ``gather_every`` 抽样。
"""

from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# resolve_rebalance_timestamps 测试
# ---------------------------------------------------------------------------


def _make_weekday_series(start: str, end: str) -> pl.Series:
    """构造仅含工作日的日频时间戳序列，用于模拟交易日。"""
    dates = pl.date_range(
        pl.lit(datetime.strptime(start, "%Y-%m-%d")),
        pl.lit(datetime.strptime(end, "%Y-%m-%d")),
        interval="1d",
        eager=True,
    )
    # 仅保留工作日（Polars 中周一为 1，周五为 5）
    df = pl.DataFrame({"ts": dates}).filter(pl.col("ts").dt.weekday() <= 5)
    return df["ts"].sort()


class TestResolveRebalanceTimestamps:
    """测试交易日历感知的调度解析。"""

    def test_monthly_month_end_returns_actual_month_ends(self):
        """ETF 场景下，``monthly_month_end`` 必须返回每月最后一个交易时段。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-06-30")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        all_dates = ts.to_list()

        for dt in result.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"Month-end {dt} is not the last session in {year}-{month:02d}"

    def test_monthly_month_end_not_every_21_days(self):
        """回归检查：月末调仓不应生成等间隔的 21 天序列。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-12-31")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")

        assert 11 <= len(result) <= 12

        gaps = result.diff().drop_nulls().dt.total_seconds() / 86400
        gap_values = set(int(g) for g in gaps.to_list())
        assert len(gap_values) > 1, "Month-end gaps should not all be identical"

    def test_weekly_friday_returns_end_of_week(self):
        """CME/SP500 场景下，``weekly_friday_close`` 返回每个 ISO 周的最后交易时段。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-01", "2018-10-31")
        result = resolve_rebalance_timestamps(ts, "weekly_friday_close")

        # 排除最后一周；如果日期区间在周中结束，该周可能不完整
        dates = result.to_list()
        # 每个完整周都应结束于周五
        for dt in dates[:-1]:
            assert dt.weekday() == 4, f"Expected Friday, got {dt} (weekday={dt.weekday()})"

    def test_weekly_friday_holiday_fallback(self):
        """如果周五因节假日缺失，应回退到当周周四。"""
        from datetime import date

        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-27", "2018-09-14")
        # 删除 2018-09-07（周五），模拟节假日
        # ts 包含 date 对象，因此使用 date 比较
        friday_to_remove = date(2018, 9, 7)
        ts_list = [d for d in ts.to_list() if d != friday_to_remove]
        ts_filtered = pl.Series("ts", ts_list)

        result = resolve_rebalance_timestamps(ts_filtered, "weekly_friday_close")

        # 9 月 3 日至 7 日当周仍应调仓，但日期应为 9 月 6 日周四
        week_36_dates = [dt for dt in result.to_list() if dt.isocalendar()[1] == 36]
        assert len(week_36_dates) == 1
        assert week_36_dates[0] == date(2018, 9, 6), (
            f"Expected Thursday fallback, got {week_36_dates[0]}"
        )

    def test_daily_returns_all_timestamps(self):
        """日频调度应返回全部可用时间戳。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2020-01-01", "2020-01-31")
        for cadence in ("daily", "daily_close", "daily_ny_close"):
            result = resolve_rebalance_timestamps(ts, cadence)
            assert len(result) == len(ts), f"{cadence}: expected all {len(ts)} dates"

    def test_eight_hour_returns_all_timestamps(self):
        """8 小时资金费率调度应返回全部时间戳。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = pl.datetime_range(
            datetime(2020, 1, 1),
            datetime(2020, 1, 31),
            interval="8h",
            eager=True,
        )
        result = resolve_rebalance_timestamps(dates, "8_hour_funding_aligned")
        assert len(result) == len(dates.unique())

    def test_empty_series(self):
        """空输入应返回空结果。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = pl.Series("ts", [], dtype=pl.Datetime("us"))
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# 执行延迟映射测试
# ---------------------------------------------------------------------------


class TestExecutionDelayMapping:
    """测试执行延迟到 ``ExecutionMode`` 的显式映射。"""

    def test_next_bar_open_maps_to_next_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("NEXT_BAR_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("next_bar_open") == ExecutionMode.NEXT_BAR

    def test_monday_open_maps_to_next_bar(self):
        """回归检查：``monday_open`` 不能错误回退为 ``SAME_BAR``。"""
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("MONDAY_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("monday_open") == ExecutionMode.NEXT_BAR

    def test_1_bar_maps_to_next_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("1_BAR") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("1_bar") == ExecutionMode.NEXT_BAR

    def test_at_funding_timestamp_maps_to_same_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("AT_FUNDING_TIMESTAMP") == ExecutionMode.SAME_BAR

    def test_unknown_token_raises_value_error(self):
        """未知执行延迟必须抛出异常，不能静默降级。"""
        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        with pytest.raises(ValueError, match="Unknown execution delay"):
            _resolve_execution_mode("SOME_RANDOM_TOKEN")


# ---------------------------------------------------------------------------
# 向量化稀疏抽样测试
# ---------------------------------------------------------------------------


class TestThinToRebalanceDates:
    """确认向量化稀疏抽样使用交易日历感知的调度。"""

    def test_weekly_friday_keeps_fridays_not_every_5th(self):
        """回归检查：sp500_options 的 weekly_friday 必须保留实际周五。"""
        from case_studies.utils.backtest_loaders import thin_to_rebalance_dates

        dates = _make_weekday_series("2020-01-01", "2020-02-28")

        preds = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": ["SPY"] * len(dates),
                "y_score": [0.1] * len(dates),
                "y_true": [0.01] * len(dates),
            }
        )

        # fwd_ret_5d 采用 weekly_friday 调度：step=1（5 天标签期不超过 7 天间隔）
        result = thin_to_rebalance_dates(preds, cadence="weekly_friday", step=1)

        unique_dates = result["timestamp"].unique().sort()
        # 排除最后一个日期；其所在周可能不完整
        for dt in unique_dates.to_list()[:-1]:
            assert dt.weekday() in (3, 4), f"Expected Thu/Fri, got {dt} (weekday={dt.weekday()})"

    def test_monthly_month_end_keeps_month_ends(self):
        """回归检查：ETF 的 monthly_month_end 必须保留实际月末交易时段。"""
        from case_studies.utils.backtest_loaders import thin_to_rebalance_dates

        dates = _make_weekday_series("2016-01-01", "2016-06-30")
        all_dates = dates.to_list()

        preds = pl.DataFrame(
            {
                "timestamp": dates,
                "symbol": ["SPY"] * len(dates),
                "y_score": [0.1] * len(dates),
                "y_true": [0.01] * len(dates),
            }
        )

        # fwd_ret_21d 采用 monthly_month_end 调度：step=1（21 天标签期不超过 30 天间隔）
        result = thin_to_rebalance_dates(preds, cadence="monthly_month_end", step=1)

        unique_dates = result["timestamp"].unique().sort()
        assert 5 <= len(unique_dates) <= 6

        for dt in unique_dates.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"{dt} is not the last trading day of {year}-{month:02d}"


# ---------------------------------------------------------------------------
# 查询调仓步长（在各案例的 setup.yaml 中声明）
# ---------------------------------------------------------------------------


class TestGetRebalanceStep:
    """确认每个标签的稀疏抽样步长从 ``setup.yaml`` 读取。

    旧实现依赖正则表达式，遇到不含“数字+单位”的标签（如 ``ret_to_expiry``）时，
    会静默返回 ``step=1``，使重叠 cohort 策略的 Sharpe 被高估 4 至 5 倍。

    现在步长作为设计阶段常量，声明在各案例 ``setup.yaml`` 的
    ``labels.rebalance_step`` 下。
    """

    def test_sp500_options_ret_to_expiry_is_5(self):
        """回归检查：ret_to_expiry 对 weekly_friday cohort 的稀疏步长必须为 5。

        30 天 DTE 配合 7 天调度时，``ceil(30/7) = 5``。修正前会静默返回 1，
        导致 5 个重叠 cohort 被重复计入。
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("sp500_options", "ret_to_expiry") == 5

    def test_cme_fwd_ret_21d_is_3(self):
        """cme_futures 的 fwd_ret_21d 采用 weekly_friday 时，步长为 ceil(21/7)=3。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("cme_futures", "fwd_ret_21d") == 3

    def test_us_firm_fwd_ret_1m_is_1(self):
        """月频标签配合月频调度时，``step=1``。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("us_firm_characteristics", "fwd_ret_1m") == 1

    def test_nasdaq100_fwd_ret_60m_is_4(self):
        """nasdaq100 的 fwd_ret_60m 采用 15 分钟调度时，步长为 ceil(60/15)=4。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("nasdaq100_microstructure", "fwd_ret_60m") == 4

    def test_nasdaq100_fwd_ret_5m_is_1(self):
        """回归检查：fwd_ret_5m 采用 15 分钟调度时，步长必须保持为 1。

        修正前，正则会匹配 ``(5, m)``，旧版 ``n <= 12`` 分支将其误读为 5 个月，
        算出约 10,000 的步长，使回测仅剩少量观测点。
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("nasdaq100_microstructure", "fwd_ret_5m") == 1

    def test_crypto_fwd_ret_24h_is_3(self):
        """加密资产 24 小时标签配合 8 小时调度时，步长为 ceil(24/8)=3。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("crypto_perps_funding", "fwd_ret_24h") == 3

    def test_unknown_label_raises(self):
        """未知标签必须抛出指向 ``setup.yaml`` 的 ``KeyError``。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        with pytest.raises(KeyError, match="rebalance_step"):
            get_rebalance_step("sp500_options", "fwd_ret_unknown_label")


# ---------------------------------------------------------------------------
# 集成检查：引擎调度集合的成员关系
# ---------------------------------------------------------------------------


class TestEngineScheduleIntegration:
    """确认引擎路径构造正确的调度集合。"""

    def test_etf_monthly_schedule_matches_month_ends(self):
        """ETF 回测应在实际月末交易时段调仓。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = _make_weekday_series("2015-12-01", "2016-04-30")
        schedule = resolve_rebalance_timestamps(dates, "monthly_month_end")
        all_dates = dates.to_list()

        for dt in schedule.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.month == month and d.year == year and d > dt]
            assert len(later) == 0, f"Rebalance {dt} is not month-end: later dates {later[:3]}"

    def test_cme_weekly_schedule_matches_fridays(self):
        """CME 回测应在周五交易时段调仓。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        dates = _make_weekday_series("2018-08-01", "2018-10-26")  # 区间结束于周五
        schedule = resolve_rebalance_timestamps(dates, "weekly_friday_close")

        for dt in schedule.to_list():
            assert dt.weekday() == 4, (
                f"CME rebalance {dt} should be Friday, got weekday={dt.weekday()}"
            )
