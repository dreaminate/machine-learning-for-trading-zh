"""``data/equities/loader.py`` 中的常规交易时段过滤会遵循交易所日历。

每年有 250 个交易时段适用固定的 09:30-16:00 时钟边界，但有两个交易日不适用：感恩节次日和圣诞前夕，NYSE 与 NASDAQ 会在美国东部时间 13:00 收市；这些日期的午后成交数据却被所有下游笔记本当作常规 bar 读入。`nasdaq100_microstructure` 的第 01 至 04 阶段都会读取此加载器。

此处的 bar 是构造出来的，而非从样本中抽取，因此测试明确说明所检查的情形——半日、完整交易日和假日——而不依赖历史档案。
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from data.equities.loader import _exchange_sessions, _filter_to_exchange_sessions

HALF_DAYS = [dt.date(2020, 11, 27), dt.date(2020, 12, 24)]
FULL_DAY = dt.date(2020, 11, 25)
HOLIDAY = dt.date(2020, 11, 26)  # Thanksgiving


def _bars(dates: list[dt.date]) -> pl.LazyFrame:
    """每天从 09:00 至 16:45，每 15 分钟生成一个 bar。"""
    rows = []
    for date in dates:
        stamp = dt.datetime.combine(date, dt.time(9, 0))
        while stamp.time() <= dt.time(16, 45):
            rows.append({"timestamp": stamp, "symbol": "AAPL", "close": 1.0})
            stamp += dt.timedelta(minutes=15)
    return pl.DataFrame(rows).lazy()


def _kept(dates: list[dt.date]) -> pl.DataFrame:
    return _filter_to_exchange_sessions(_bars(dates)).collect()


class TestSessionBounds:
    def test_a_full_session_runs_to_the_close(self):
        kept = _kept([FULL_DAY])

        assert kept["timestamp"].min().time() == dt.time(9, 30)
        assert kept["timestamp"].max().time() == dt.time(15, 45)

    @pytest.mark.parametrize("half_day", HALF_DAYS)
    def test_an_early_close_ends_the_session(self, half_day: dt.date):
        kept = _kept([half_day])

        assert kept["timestamp"].min().time() == dt.time(9, 30)
        # 13:00 为收市时间，因此 12:45 的 bar 是该交易时段内最后一个。
        assert kept["timestamp"].max().time() == dt.time(12, 45)
        assert kept.filter(pl.col("timestamp").dt.hour() >= 13).height == 0

    @pytest.mark.parametrize("half_day", HALF_DAYS)
    def test_a_clock_bound_would_keep_the_afternoon(self, half_day: dt.date):
        """明确写出过滤器此前的行为，避免回退后悄然通过。"""
        clock_bound = (
            _bars([half_day])
            .filter(
                (pl.col("timestamp").dt.hour() >= 10)
                | ((pl.col("timestamp").dt.hour() == 9) & (pl.col("timestamp").dt.minute() >= 30))
            )
            .filter(pl.col("timestamp").dt.hour() < 16)
            .collect()
        )

        after_close = clock_bound.filter(pl.col("timestamp").dt.hour() >= 13)
        assert after_close.height == 12, "the market was shut for these twelve bars"
        assert _kept([half_day]).height == clock_bound.height - 12

    def test_a_holiday_keeps_nothing(self):
        assert _kept([HOLIDAY]).height == 0

    def test_the_schema_is_unchanged(self):
        assert _kept([FULL_DAY]).columns == ["timestamp", "symbol", "close"]

    def test_only_the_early_closes_are_shortened(self):
        """修复不得影响每年那些在 16:00 收市的 250 个交易时段。"""
        kept = _kept([FULL_DAY, *HALF_DAYS])
        last = (
            kept.group_by(pl.col("timestamp").dt.date().alias("date"))
            .agg(pl.col("timestamp").max().dt.time().alias("last"))
            .sort("date")
        )

        assert dict(zip(last["date"], last["last"], strict=True)) == {
            FULL_DAY: dt.time(15, 45),
            HALF_DAYS[0]: dt.time(12, 45),
            HALF_DAYS[1]: dt.time(12, 45),
        }


class TestThroughTheLoader:
    """只有 `load_nasdaq100_bars` 仍会调用该辅助函数时，它才有实际作用。"""

    @pytest.fixture
    def archive(self, tmp_path, monkeypatch):
        """按照加载器扫描的布局构造的分钟 bar 档案。"""
        rows = []
        for date in [FULL_DAY, HOLIDAY, *HALF_DAYS]:
            stamp = dt.datetime.combine(date, dt.time(9, 0))
            while stamp.time() <= dt.time(16, 45):
                rows.append(
                    {
                        "timestamp": stamp,
                        "symbol": "AAPL",
                        "date": date,
                        "first_trade_price": 100.0,
                        "high_trade_price": 101.0,
                        "low_trade_price": 99.0,
                        "last_trade_price": 100.5,
                        "volume": 1_000.0,
                        # 档案中始终包含该字段（AlgoSeek `VolumeWeightPrice`），且加载器会投影该字段，因此夹具若缺少它，就不能再代替真实数据。
                        # 它与此处其他价格值均不同，因此若测试将 vwap 与收盘价或成交价混淆，就会失败，而不会因数值巧合而通过。
                        "vwap": 100.25,
                    }
                )
                stamp += dt.timedelta(minutes=15)

        partition = tmp_path / "equities" / "market" / "nasdaq100" / "minute_bars" / "year=2020"
        partition.mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(partition / "part.parquet")

        from data.equities import loader

        monkeypatch.setattr(loader, "ML4T_DATA_PATH", tmp_path)
        return loader

    def test_regular_hours_stops_at_the_early_close(self, archive):
        bars = archive.load_nasdaq100_bars(regular_hours=True)
        last = (
            bars.group_by(pl.col("timestamp").dt.date().alias("date"))
            .agg(pl.col("timestamp").max().dt.time().alias("last"))
            .sort("date")
        )

        assert dict(zip(last["date"], last["last"], strict=True)) == {
            FULL_DAY: dt.time(15, 45),
            HALF_DAYS[0]: dt.time(12, 45),
            HALF_DAYS[1]: dt.time(12, 45),
        }
        assert HOLIDAY not in last["date"].to_list()

    def test_regular_hours_false_keeps_everything(self, archive):
        bars = archive.load_nasdaq100_bars(regular_hours=False)

        assert bars["timestamp"].min().time() == dt.time(9, 0)
        assert bars["timestamp"].max().time() == dt.time(16, 45)
        assert bars["timestamp"].dt.date().n_unique() == 4


class TestTheSessionTable:
    def test_the_two_early_closes_are_the_only_ones_in_the_window(self):
        sessions = _exchange_sessions().filter(
            pl.col("session_date").is_between(dt.date(2020, 1, 1), dt.date(2021, 7, 1))
        )

        early = sessions.filter(pl.col("session_close").dt.hour() < 16)
        assert early["session_date"].to_list() == HALF_DAYS
        assert sessions.height == 378

    def test_open_and_close_are_naive_eastern(self):
        """档案中的时间戳是无时区的美国东部时间，因此边界也必须与之匹配。"""
        sessions = _exchange_sessions()
        full = sessions.filter(pl.col("session_date") == FULL_DAY)

        assert sessions.schema["session_open"] == pl.Datetime("us")
        assert full["session_open"][0].time() == dt.time(9, 30)
        assert full["session_close"][0].time() == dt.time(16, 0)
