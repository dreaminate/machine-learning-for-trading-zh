"""日历感知的回测调度解析与执行延迟映射测试。

这些测试验证以下修复：
- 发现 1：名称中包含日历规则的 cadence 必须使用实际日历日期，而非经过时长。
- 发现 2：执行延迟映射必须显式定义，不能通过子字符串判断。
- 发现 3：CME 必须启用 session 强制检查。
- 发现 4：向量化路径必须使用解析出的 schedule，不能使用 gather_every。
"""

from datetime import datetime

import polars as pl
import pytest

# ---------------------------------------------------------------------------
# resolve_rebalance_timestamps 测试
# ---------------------------------------------------------------------------


def _make_weekday_series(start: str, end: str) -> pl.Series:
    """创建每日时间戳序列（仅包含工作日，用于模拟交易日）。"""
    dates = pl.date_range(
        pl.lit(datetime.strptime(start, "%Y-%m-%d")),
        pl.lit(datetime.strptime(end, "%Y-%m-%d")),
        interval="1d",
        eager=True,
    )
    # 按星期筛选（Mon=1..Fri=5 是 Polars 中的编号）。
    df = pl.DataFrame({"ts": dates}).filter(pl.col("ts").dt.weekday() <= 5)
    return df["ts"].sort()


class TestResolveRebalanceTimestamps:
    """测试日历感知的 schedule 解析。"""

    def test_monthly_month_end_returns_actual_month_ends(self):
        """ETF 场景：monthly_month_end 必须返回每个月的最后一个交易时段。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-06-30")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        all_dates = ts.to_list()

        for dt in result.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"Month-end {dt} is not the last session in {year}-{month:02d}"

    def test_monthly_month_end_not_every_21_days(self):
        """回归测试：月末调仓不得生成间隔均匀的 21 天序列。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2016-01-01", "2016-12-31")
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")

        assert 11 <= len(result) <= 12

        gaps = result.diff().drop_nulls().dt.total_seconds() / 86400
        gap_values = set(int(g) for g in gaps.to_list())
        assert len(gap_values) > 1, "Month-end gaps should not all be identical"

    def test_weekly_friday_returns_end_of_week(self):
        """CME/SP500 场景：weekly_friday_close 返回每个 ISO 周的最后一个交易时段。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-01", "2018-10-31")
        result = resolve_rebalance_timestamps(ts, "weekly_friday_close")

        # 排除最后一周（日期范围若在周中结束，该周可能不完整）。
        dates = result.to_list()
        # 所有完整周都应在周五结束。
        for dt in dates[:-1]:
            assert dt.weekday() == 4, f"Expected Friday, got {dt} (weekday={dt.weekday()})"

    def test_weekly_friday_holiday_fallback(self):
        """如果周五缺失（例如遇到假日），应选取该周的周四。"""
        from datetime import date

        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2018-08-27", "2018-09-14")
        # 移除周五 2018-09-07（模拟假日）。
        # ts 中包含 date 对象，因此直接与 date 比较。
        friday_to_remove = date(2018, 9, 7)
        ts_list = [d for d in ts.to_list() if d != friday_to_remove]
        ts_filtered = pl.Series("ts", ts_list)

        result = resolve_rebalance_timestamps(ts_filtered, "weekly_friday_close")

        # Sep 3-7 这一周仍应调仓，但应在周四 Sep 6 执行。
        week_36_dates = [dt for dt in result.to_list() if dt.isocalendar()[1] == 36]
        assert len(week_36_dates) == 1
        assert week_36_dates[0] == date(2018, 9, 6), (
            f"Expected Thursday fallback, got {week_36_dates[0]}"
        )

    def test_daily_returns_all_timestamps(self):
        """daily cadence 应返回所有可用时间戳。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = _make_weekday_series("2020-01-01", "2020-01-31")
        for cadence in ("daily", "daily_close", "daily_ny_close"):
            result = resolve_rebalance_timestamps(ts, cadence)
            assert len(result) == len(ts), f"{cadence}: expected all {len(ts)} dates"

    def test_eight_hour_returns_all_timestamps(self):
        """8-hour 资金费率 cadence 应返回所有时间戳。"""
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
        """输入为空时应返回空结果。"""
        from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

        ts = pl.Series("ts", [], dtype=pl.Datetime("us"))
        result = resolve_rebalance_timestamps(ts, "monthly_month_end")
        assert len(result) == 0


# ---------------------------------------------------------------------------
# 执行延迟映射测试
# ---------------------------------------------------------------------------


class TestExecutionDelayMapping:
    """测试显式的执行延迟到 ExecutionMode 的映射。"""

    def test_next_bar_open_maps_to_next_bar(self):
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("NEXT_BAR_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("next_bar_open") == ExecutionMode.NEXT_BAR

    def test_monday_open_maps_to_next_bar(self):
        """回归测试：monday_open 不得回退到 SAME_BAR。"""
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("MONDAY_OPEN") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("monday_open") == ExecutionMode.NEXT_BAR

    def test_next_session_close_maps_to_next_bar(self):
        """回归测试：sp500_options 的 token 不得落入静默回退分支。

        `build_resolved_backtest_config` 会通过 `.get(fill_timing, "next_bar")` 解析无法识别的 token；
        即使 token 从未声明，也会得到正确的 mode。本测试验证的是显式声明的路径。
        """
        from ml4t.backtest import ExecutionMode

        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        assert _resolve_execution_mode("NEXT_SESSION_CLOSE") == ExecutionMode.NEXT_BAR
        assert _resolve_execution_mode("next_session_close") == ExecutionMode.NEXT_BAR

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
        """未知的执行延迟必须抛出异常，不能静默降级。"""
        from case_studies.utils.backtest_presets import (
            resolve_execution_mode as _resolve_execution_mode,
        )

        with pytest.raises(ValueError, match="Unknown execution delay"):
            _resolve_execution_mode("SOME_RANDOM_TOKEN")


# ---------------------------------------------------------------------------
# 向量化稀疏化测试
# ---------------------------------------------------------------------------


class TestThinToRebalanceDates:
    """测试向量化稀疏化是否使用日历感知的 schedule。"""

    def test_weekly_friday_keeps_fridays_not_every_5th(self):
        """回归测试：sp500_options 的 weekly_friday 必须保留实际的周五。"""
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

        # fwd_ret_5d 在 weekly_friday schedule 上的 step=1（5d horizon <= 7d gap）。
        result = thin_to_rebalance_dates(preds, cadence="weekly_friday", step=1)

        unique_dates = result["timestamp"].unique().sort()
        # 排除最后一天（对应的一周可能不完整）。
        for dt in unique_dates.to_list()[:-1]:
            assert dt.weekday() in (3, 4), f"Expected Thu/Fri, got {dt} (weekday={dt.weekday()})"

    def test_monthly_month_end_keeps_month_ends(self):
        """回归测试：ETFs 的 monthly_month_end 必须保留实际的月末交易时段。"""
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

        # fwd_ret_21d 在 monthly_month_end schedule 上的 step=1（21d horizon <= 30d gap）。
        result = thin_to_rebalance_dates(preds, cadence="monthly_month_end", step=1)

        unique_dates = result["timestamp"].unique().sort()
        assert 5 <= len(unique_dates) <= 6

        for dt in unique_dates.to_list():
            month, year = dt.month, dt.year
            later = [d for d in all_dates if d.year == year and d.month == month and d > dt]
            assert len(later) == 0, f"{dt} is not the last trading day of {year}-{month:02d}"


# ---------------------------------------------------------------------------
# 调仓 step 查询（声明于各案例研究的 setup.yaml）
# ---------------------------------------------------------------------------


class TestGetRebalanceStep:
    """验证逐标签的稀疏化 step 是否从 setup.yaml 读取。

    这取代了旧版基于 regex 的实现；对于不含数字-单位 token 的标签（例如 ``ret_to_expiry``），
    旧版会静默返回 step=1，导致重叠 cohort 策略的 Sharpe 被夸大 4-5×。

    现在，step 是设计时常量，声明在各案例研究 setup.yaml 的 ``labels.rebalance_step`` 下。
    """

    def test_sp500_options_ret_to_expiry_is_5(self):
        """回归测试：ret_to_expiry 必须将 weekly_friday cohort 每 5 期稀疏一次。

        7-day schedule 下的 30-day DTE -> ceil(30/7) = 5。修复前会静默返回 1，
        导致 5 个重叠 cohort 被重复计数。
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("sp500_options", "ret_to_expiry") == 5

    def test_cme_fwd_ret_21d_is_3(self):
        """cme_futures 的 fwd_ret_21d 在 weekly_friday 下为 ceil(21/7) = 3。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("cme_futures", "fwd_ret_21d") == 3

    def test_us_firm_fwd_ret_1m_is_1(self):
        """月度标签使用月度 schedule -> step=1。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("us_firm_characteristics", "fwd_ret_1m") == 1

    def test_nasdaq100_trades_each_label_on_its_own_horizon(self):
        """Each label declares a cadence equal to its horizon, so one slot is one holding.

        These steps read as `ceil(horizon / cadence)` and are all 1 because the cadence now
        varies per label rather than being a single fifteen-minute default. What changed is
        not the arithmetic but what a slot is: `resolve_rebalance_timestamps` builds the
        schedule from the declared cadence instead of returning the panel unchanged, and
        this panel carries every minute.
        """
        from case_studies.utils.backtest_loaders import get_backtest_config, get_rebalance_step

        config = get_backtest_config("nasdaq100_microstructure")
        expected = {
            "fwd_ret_5m": "5_minute",
            "fwd_ret_15m": "15_minute",
            "fwd_dir_15m": "15_minute",
            "fwd_ret_60m": "60_minute",
        }
        for label, cadence in expected.items():
            assert config.cadence_for(label) == cadence, label
            assert get_rebalance_step("nasdaq100_microstructure", label) == 1, label

    def test_nasdaq100_fwd_ret_5m_is_not_read_as_five_months(self):
        """回归测试：`(5, m)` 曾被解析为 5 MONTHS，导致 step 接近 10,000。

        minute 网格下，该值从 1 变为 5；本测试固定的是数量级，而错误地将单位读成月份正是导致数量级错误的原因。
        """
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("nasdaq100_microstructure", "fwd_ret_5m") < 60

    def test_crypto_fwd_ret_24h_is_3(self):
        """crypto 的 24h 标签使用 8h schedule -> ceil(24/8) = 3。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        assert get_rebalance_step("crypto_perps_funding", "fwd_ret_24h") == 3

    def test_unknown_label_raises(self):
        """未知标签必须抛出 KeyError，并指向 setup.yaml。"""
        from case_studies.utils.backtest_loaders import get_rebalance_step

        with pytest.raises(KeyError, match="rebalance_step"):
            get_rebalance_step("sp500_options", "fwd_ret_unknown_label")


# ---------------------------------------------------------------------------
# 集成测试：引擎调度集合成员关系
# ---------------------------------------------------------------------------


class TestEngineScheduleIntegration:
    """验证引擎路径是否构建了正确的 schedule 集合。"""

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

        dates = _make_weekday_series("2018-08-01", "2018-10-26")  # 结束日期为周五
        schedule = resolve_rebalance_timestamps(dates, "weekly_friday_close")

        for dt in schedule.to_list():
            assert dt.weekday() == 4, (
                f"CME rebalance {dt} should be Friday, got weekday={dt.weekday()}"
            )
