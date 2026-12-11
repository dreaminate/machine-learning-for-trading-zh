"""A declared intraday cadence builds the decision schedule; it does not assume one.

`resolve_rebalance_timestamps` used to return an intraday panel's timestamps unchanged, on
the comment that the data was already at the right granularity. That is a precondition and
nothing checked it. nasdaq100_microstructure did not meet it: its prediction panel carries
every minute, so a declared fifteen-minute cadence produced a decision every minute and the
backtest traded fifteen times more often than its config said.

"""

from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

# 特征面板会在特征预热所需的一小时之后才开始，而非开盘时开始；提前收市的交易时段则更短。二者长度都不是 15 或 60 分钟的整数倍，因此按每个交易时段锚定会实质改变日程，而非仅影响形式。
REGULAR_FIRST, REGULAR_SLOTS = "10:31", 329
EARLY_SLOTS = 149


def _minutes(day: str, first: str, n: int) -> list[datetime]:
    t0 = datetime.fromisoformat(f"{day}T{first}:00")
    return [t0 + timedelta(minutes=i) for i in range(n)]


def _panel() -> pl.Series:
    return pl.Series(
        "ts",
        _minutes("2024-07-01", REGULAR_FIRST, REGULAR_SLOTS)
        + _minutes("2024-07-03", REGULAR_FIRST, EARLY_SLOTS)
        + _minutes("2024-07-05", REGULAR_FIRST, REGULAR_SLOTS),
    )


def test_a_minute_panel_under_a_fifteen_minute_cadence_decides_every_fifteen_minutes() -> None:
    """由已声明的频率决定日程，而非面板自身的时间分辨率。"""
    schedule = resolve_rebalance_timestamps(_panel(), "15_minute")
    gaps = schedule.diff().drop_nulls().dt.total_seconds().unique().sort().to_list()
    within_session = [g for g in gaps if g < 24 * 3600]
    assert within_session == [900], f"expected only 15-minute gaps inside a session: {gaps}"


def test_the_panel_is_not_the_schedule() -> None:
    """旧分支产生的结果；若回退到 `return ts`，本测试就会失败。"""
    panel = _panel()
    assert resolve_rebalance_timestamps(panel, "15_minute").len() < panel.len() / 10


def test_decisions_land_on_the_clock_in_every_session() -> None:
    """无论面板从何时开始，15 分钟频率都会在每刻一刻作出决策。

    这就是 `03_financial_features.py` 已称为决策网格的时间网格（`minute % DECISION_MINUTES == 0`）。若改为以面板首行为锚点，则该面板的决策时点会是 10:31、10:46、11:01，与案例研究中的其他部分都不一致。
    """
    for cadence, seconds in (("5_minute", 300), ("15_minute", 900), ("60_minute", 3600)):
        schedule = resolve_rebalance_timestamps(_panel(), cadence)
        assert schedule.len() > 0, cadence
        offsets = {t.hour * 3600 + t.minute * 60 + t.second for t in schedule.dt.time().to_list()}
        assert all(o % seconds == 0 for o in offsets), cadence


def test_an_early_close_simply_holds_fewer_decisions() -> None:
    """交易时段缩短时，网格不会移动；该时段只是更早结束。

    若从首行开始计数，则每个长度不是该频率整数倍的交易时段，其决策网格都会落在一天中的不同时间；329 分钟和 149 分钟都不是 5、15 或 60 的整数倍。
    """
    schedule = resolve_rebalance_timestamps(_panel(), "60_minute")
    per_session = (
        pl.DataFrame({"ts": schedule})
        .with_columns(d=pl.col("ts").dt.date())
        .group_by("d")
        .agg(pl.col("ts").min().dt.time().alias("first"), pl.len())
        .sort("d")
    )
    # 面板在 10:31 开始，因此每个交易时段的首个整点都是 11:00。
    assert per_session.get_column("first").cast(pl.String).to_list() == ["11:00:00"] * 3
    # 完整交易时段为 11:00 至 15:00；若提前在 13:00 收市，则只有 11:00 和 12:00。
    assert per_session.get_column("len").to_list() == [5, 2, 5]


def test_the_sweep_arms_differ_only_in_the_token() -> None:
    """第 18 章会在同一面板上扫描 15/30/60/240 分钟频率；每种方案都必须使用自己的日程。"""
    panel = _panel()
    counts = {
        c: resolve_rebalance_timestamps(panel, c).len()
        for c in ("15_minute", "30_minute", "1_hour", "4_hour")
    }
    assert counts["15_minute"] > counts["30_minute"] > counts["1_hour"] > counts["4_hour"]


def test_a_daily_or_coarser_cadence_is_untouched() -> None:
    """未指定日内区间的标记仍保持其他案例研究使用的行为。"""
    daily = pl.Series("ts", [datetime(2024, 7, 1, 16, 0) + timedelta(days=i) for i in range(30)])
    for cadence in ("daily_close", "daily_ny_close", "8_hour_funding_aligned"):
        out = resolve_rebalance_timestamps(daily, cadence)
        assert out.len() == daily.len(), cadence


def test_an_eight_hourly_panel_under_its_own_cadence_is_unchanged() -> None:
    """crypto_perps_funding 已完成，构建日程时不得移动其中任何时点。

    其标记会解析为日内间隔，因此现在会走构建日程的分支。该分支生成的是原时间点的子集；若面板本身已符合声明的间隔，该子集就等于整个面板，即使中间存在缺口也如此，因为每个日期都以自身的首个时间点为锚。
    """
    stamps = [
        datetime(2024, 7, 1) + timedelta(hours=8 * i)
        for i in range(30)
        # 交易场所中断会导致一个资金费率时间点缺失
        if i != 11
    ]
    panel = pl.Series("ts", stamps)
    out = resolve_rebalance_timestamps(panel, "8_hour_funding_aligned")
    assert out.to_list() == panel.to_list()


def test_a_stepped_intraday_schedule_does_not_move_when_a_slot_is_missing() -> None:
    """crypto_perps_funding 每三个资金费率时间点交易一次；发生中断时不得改变后续相位。

    `gather_every(3)` 按行计数，因此缺少一个资金费率时间点会使之后的每次决策都偏移到一天中的其他时刻，并持续偏移；策略此后交易哪些资金费率时间点，就取决于数据缺口。将步长合并到时间间隔中，则会按时钟时间解析 24 小时周期，因此中断只会影响中断期间的决策，不会影响其他时点。RoboRev job #17879。
    """
    from case_studies.utils.backtest_loaders import resolve_decision_schedule

    complete = [datetime(2024, 7, 1) + timedelta(hours=8 * i) for i in range(30)]
    with_outage = pl.Series("ts", [t for i, t in enumerate(complete) if i != 11])

    chosen = resolve_decision_schedule(with_outage, "8_hour_funding_aligned", 3)
    assert {t.isoformat() for t in chosen.dt.time().to_list()} == {"00:00:00"}

    unaffected = resolve_decision_schedule(pl.Series("ts", complete), "8_hour_funding_aligned", 3)
    assert chosen.to_list() == unaffected.to_list()


def test_a_daily_cadence_still_counts_sessions() -> None:
    """在日频或更粗的网格上，一个时点代表一个交易时段，这正是该频率下步长的含义。"""
    from case_studies.utils.backtest_loaders import resolve_decision_schedule

    daily = pl.Series("ts", [datetime(2024, 7, 1, 16, 0) + timedelta(days=i) for i in range(30)])
    assert (
        resolve_decision_schedule(daily, "daily_close", 3).to_list()
        == daily.gather_every(3).to_list()
    )
