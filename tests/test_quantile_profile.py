"""case_studies/utils/feature_engineering.py 中共享分位数画像辅助函数的测试。

固定验证以下行为：
- 先在单个决策时点内对资产求均值，再对各决策时点求均值，避免资产数量较多的时点比资产数量较少的时点权重更大。此前九个第 05 阶段笔记本中有五个会将所有行合并后只求一次均值，而且这一问题是静默的：画像仍会生成，只是按横截面大小而非时间加权。
- 在每个决策时点内部划分分位数，因此即使某一时期整个面板的数值都偏高，该时期的资产也不会因此占满最高分位。
- 若某个决策时点的横截面低于最低值，或不同特征值数量少于分位数数量，则应丢弃该时点，而非在并列值之间强行划分。
- 超额收益模式会先用标签减去其对应决策时点的均值，再划分分位数。

第 05 阶段有八个笔记本调用此函数，因此此处的回归会同时影响八个已渲染页面。
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from case_studies.utils.feature_engineering import quantile_profile


def _panel(rows: list[tuple[date, str, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "feature", "label"], orient="row")


def _two_sessions_of_different_widths() -> pl.DataFrame:
    """一个宽横截面时特征有效，另一个窄横截面时特征反向。

    宽横截面有 50 个资产，窄横截面有 5 个，二者的画像数值大小相同但方向相反。按行加权会由宽横截面决定结果；按时点加权则正好互相抵消。
    """
    wide, narrow = date(2020, 1, 2), date(2020, 1, 3)
    rows = []
    for i in range(50):
        rows.append((wide, f"W{i}", float(i), float(i) / 50.0))
    for i in range(5):
        rows.append((narrow, f"N{i}", float(i), -float(i) / 5.0))
    return _panel(rows)


def test_sessions_are_weighted_equally_not_by_cross_section() -> None:
    frame = _two_sessions_of_different_widths()
    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None

    pooled = (
        frame.with_columns(
            ((pl.col("feature").rank().over("timestamp") - 1) / pl.len().over("timestamp") * 5)
            .floor()
            .clip(0, 4)
            .alias("quantile")
        )
        .group_by("quantile")
        .agg(pl.col("label").mean())
        .sort("quantile")["label"]
        .to_list()
    )

    # 两个时点构造为相互抵消：宽横截面的分位收益相差 0.8，窄横截面则反向变化 0.8。因此，若诊断对二者等权，就会报告该特征完全没有可用形态。
    assert profile.spread == pytest.approx(0.0, abs=1e-9)
    # 合并样本后，50 个资产的时点会以 10 比 1 压过 5 个资产的时点，因此反向变化几乎不会体现，同一特征看起来会成为清晰的阶梯形。
    assert pooled[-1] - pooled[0] == pytest.approx(0.6545, abs=1e-3)


def test_quantiles_are_cut_inside_each_decision_time() -> None:
    """不同时点之间的整体水平偏移，不得决定资产落在哪个分位数。

    第二个时点的所有数值都高于第一个时点。若在合并样本上划分分位数，第二个时点的所有资产都会落在顶部几个分位中；若在时点内部划分，每个时点都能填满五个分位。
    """
    rows = []
    for offset, base in ((0, 0.0), (1, 100.0)):
        when = date(2020, 1, 2) + timedelta(days=offset)
        for i in range(10):
            rows.append((when, f"S{i}", base + float(i), float(i)))
    frame = _panel(rows)

    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None
    assert profile.periods_used == 2
    # 两个时点的资产排名完全一致，因此画像与标签阶梯相同：第 k 个分位包含排名 2k 和 2k+1，均值依次为 0.5、2.5、4.5、6.5、8.5。
    assert profile.means == pytest.approx([0.5, 2.5, 4.5, 6.5, 8.5])
    assert profile.monotonicity == pytest.approx(1.0)


def test_thin_and_tied_decision_times_are_dropped() -> None:
    """低于最低样本量，或不同特征值少于分位数时，都无法进行划分。"""
    wide = date(2020, 1, 2)
    thin = date(2020, 1, 3)
    tied = date(2020, 1, 6)
    rows = [(wide, f"W{i}", float(i), float(i)) for i in range(10)]
    rows += [(thin, f"T{i}", float(i), float(i)) for i in range(3)]
    rows += [(tied, f"C{i}", 1.0 if i % 2 else 0.0, float(i)) for i in range(10)]
    frame = _panel(rows)

    profile = quantile_profile(frame, "feature", "label", date_col="timestamp")
    assert profile is not None
    assert profile.periods_available == 3
    assert profile.periods_used == 1


def test_a_feature_with_no_usable_decision_time_has_no_profile() -> None:
    rows = [(date(2020, 1, 2), f"A{i}", 1.0, float(i)) for i in range(10)]
    assert quantile_profile(_panel(rows), "feature", "label", date_col="timestamp") is None


def test_min_cross_section_is_a_floor_over_the_quantile_count() -> None:
    rows = [(date(2020, 1, 2), f"A{i}", float(i), float(i)) for i in range(10)]
    frame = _panel(rows)
    assert quantile_profile(frame, "feature", "label", date_col="timestamp") is not None
    assert (
        quantile_profile(frame, "feature", "label", date_col="timestamp", min_cross_section=20)
        is None
    )


def test_excess_mode_removes_the_decision_time_average() -> None:
    """每个分位都包含该时段的漂移收益；只有分位间差异可用于比较。"""
    rows = []
    for offset, drift in ((0, 0.0), (1, 10.0)):
        when = date(2020, 1, 2) + timedelta(days=offset)
        for i in range(10):
            rows.append((when, f"S{i}", float(i), drift + float(i)))
    frame = _panel(rows)

    raw = quantile_profile(frame, "feature", "label", date_col="timestamp")
    excess = quantile_profile(
        frame, "feature", "label", date_col="timestamp", demean_within_date=True
    )
    assert raw is not None and excess is not None
    # 漂移为每个分位都增加相同的 5.0，不改变分位间距。
    assert raw.means == pytest.approx([5.5, 7.5, 9.5, 11.5, 13.5])
    assert excess.means == pytest.approx([-4.0, -2.0, 0.0, 2.0, 4.0])
    assert excess.spread == pytest.approx(raw.spread)
