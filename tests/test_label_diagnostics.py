"""面板自相关与有效样本量，并与已知答案核对。

这两项统计量都容易以低成本算错，而且错误结果看起来也合理：自相关可能会悄然将一个实体的最后一行与下一个实体的第一行配对；若窗口实际并不重叠，有效样本量却仍返回行数；二者也可能跨过网格缺口计算，导致毫无重叠的窗口被视为相邻。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from ml4t.engineer.labeling import calculate_label_uniqueness

from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation


def _panel(n_per_symbol: int = 60, symbols: tuple[str, ...] = ("A", "B")) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    return pl.DataFrame(
        {
            "symbol": [s for s in symbols for _ in range(n_per_symbol)],
            "timestamp": list(range(n_per_symbol)) * len(symbols),
            "bar": list(range(n_per_symbol)) * len(symbols),
            "x": rng.normal(size=n_per_symbol * len(symbols)),
        }
    )


def test_autocorrelation_of_a_repeating_series_is_one_at_the_period() -> None:
    period = 4
    frame = pl.DataFrame(
        {
            "symbol": ["A"] * 40,
            "timestamp": list(range(40)),
            "bar": list(range(40)),
            "x": [float(i % period) for i in range(40)],
        }
    )
    acf = panel_autocorrelation(frame, "x", max_lag=period, bar_col="bar")
    assert acf[period - 1] == 1.0
    assert acf[0] < 0


def test_level_differences_between_entities_are_not_persistence() -> None:
    """A 恒定，B 也恒定但处于另一水平：实体内部没有变化，因此没有可报告的自相关。若合并原始值，此处会返回 1.0，将横截面水平差异误读为持续性。"""
    frame = pl.DataFrame(
        {
            "symbol": ["A"] * 10 + ["B"] * 10,
            "timestamp": list(range(10)) * 2,
            "bar": list(range(10)) * 2,
            "x": [1.0] * 10 + [5.0] * 10,
        }
    )
    acf = panel_autocorrelation(frame, "x", max_lag=3, bar_col="bar")
    assert np.all(np.isnan(acf)), acf


def test_a_one_session_horizon_loses_no_information() -> None:
    """用于固定计算约定的情形。

    t 时点的一时段前瞻收益由 t 至 t+1 之间实现的单期收益构成，而 t+1 时点的收益则取自下一期。二者没有重叠，因此每个标签完全独立，N_eff 等于 N。若将期限为 h 的标签视为闭区间 [i, i+h]，它就会覆盖 h+1 个单位；即使在此处，相邻标签看起来也会共享一个单位，计算结果便变为 N/2。
    """
    frame = _panel(n_per_symbol=50)
    rows, n_eff = effective_sample_size(frame, horizon=1, bar_col="bar")
    assert rows == 100
    assert n_eff == pytest.approx(rows)


def test_overlapping_windows_shrink_the_effective_count_toward_n_over_h() -> None:
    horizon = 10
    frame = _panel(n_per_symbol=1000)
    rows, n_eff = effective_sample_size(frame, horizon=horizon, bar_col="bar")
    assert rows == 2000
    assert n_eff < rows
    # A label spans h return intervals and its neighbour shares h-1 of them, so
    # average uniqueness tends to 1/h - the reference the stage standard cites.
    assert n_eff / rows == pytest.approx(1 / horizon, abs=0.005)


@pytest.mark.parametrize(
    ("n", "horizon", "expected"),
    [
        # h=1：每个标签占用一个收益区间，且彼此不重叠，因此每个权重均为 1。
        (3, 1, 3.0),
        # n=4、h=2：柱 0..4 上的区间为 [0,1]、[1,2]、[2,3]、[3,4]，因此并发数为 (1, 2, 2, 2, 1)，权重为 (3/4, 1/2, 1/2, 3/4)。
        (4, 2, 2.5),
        # n=5、h=3：权重为 (11/18, 7/18, 1/3, 7/18, 11/18)。
        (5, 3, 7 / 3),
    ],
)
def test_effective_sample_size_matches_uniqueness_computed_by_hand(
    n: int, horizon: int, expected: float
) -> None:
    """同时固定两项约定：每个标签覆盖 h 个区间；边界处只使用完整窗口，不将端点截断在行数范围内。"""
    frame = _panel(n_per_symbol=n, symbols=("A",))
    rows, n_eff = effective_sample_size(frame, horizon=horizon, bar_col="bar")
    assert rows == n
    assert n_eff == pytest.approx(expected)


def test_the_anchor_bar_is_not_counted_as_consumed() -> None:
    """防止该辅助函数出现曾经存在的差一错误。

    若将锚点计入，标签就会覆盖 horizon + 1 个单位，使每个期限的表观重叠都恰好多一个区间，并将 N_eff 算成 N/(h+1)，而非 N/h。
    """
    n, horizon = 400, 4
    ev = np.arange(n)
    correct = calculate_label_uniqueness(ev, ev + horizon - 1, n_bars=n + horizon - 1).sum()
    with_anchor = calculate_label_uniqueness(ev, ev + horizon, n_bars=n + horizon).sum()
    assert correct / n == pytest.approx(1 / horizon, abs=0.005)
    assert with_anchor / n == pytest.approx(1 / (horizon + 1), abs=0.005)


def _gapped_alternating(blocks: tuple[tuple[int, int], ...]) -> pl.DataFrame:
    """一个实体按带缺口的网格采样，并根据网格奇偶性赋值 +1/-1。

    *blocks* 是由（首根柱、长度）区间组成的序列；因此两个区间之间的柱并不在网格中，而非仅仅缺失数据。
    """
    bars = [b for start, length in blocks for b in range(start, start + length)]
    return pl.DataFrame(
        {
            "symbol": ["A"] * len(bars),
            "bar": bars,
            "x": [1.0 if b % 2 == 0 else -1.0 for b in bars],
        }
    )


def test_a_hole_in_the_grid_is_not_read_as_adjacency() -> None:
    """说明本参数要阻止的缺陷。

    序列随网格奇偶性而交替，因此真实的一阶滞后自相关恰为 -1。此处每个区间都从偶数柱开始；若按剩余行的位置配对，就会将一个区间的最后一行与下一区间的第一行连在一起——这两行奇偶性相同——于是会在网格表明不存在持续性的地方错误报告持续性。
    """
    frame = _gapped_alternating(((0, 3), (4, 3), (8, 3), (12, 3)))
    acf = panel_autocorrelation(frame, "x", max_lag=1, bar_col="bar")
    assert acf[0] == pytest.approx(-1.0)

    positional = frame.with_columns(pl.int_range(pl.len()).over("symbol").alias("row"))
    spurious = panel_autocorrelation(positional, "x", max_lag=1, bar_col="row")[0]
    assert spurious == pytest.approx(-4 / 7)  # 十一对中的三对跨越了网格缺口


def test_labels_either_side_of_a_hole_do_not_overlap() -> None:
    """两个区间相距足够远，不共享任何前瞻窗口，因此有效样本量应是单个区间的两倍；若将六行视为连续六柱，就会得到更小的数值。"""
    horizon = 3
    two_runs = _gapped_alternating(((0, 3), (10, 3)))
    one_run = _gapped_alternating(((0, 3),))

    rows, n_eff = effective_sample_size(two_runs, horizon=horizon, bar_col="bar")
    assert rows == 6
    assert n_eff == pytest.approx(
        2 * effective_sample_size(one_run, horizon=horizon, bar_col="bar")[1]
    )
    assert n_eff == pytest.approx(10 / 3)  # 每个区间为 5/3，按上方方式手动计算得出

    positional = two_runs.with_columns(pl.int_range(pl.len()).over("symbol").alias("row"))
    contiguous = effective_sample_size(positional, horizon=horizon, bar_col="row")[1]
    assert contiguous == pytest.approx(8 / 3)  # 六根连续柱，重叠被高估


def test_bars_are_taken_from_the_grid_regardless_of_row_order() -> None:
    """由网格列而非数据帧行顺序决定哪些观测相邻。"""
    frame = _gapped_alternating(((0, 8),))
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=0)
    assert panel_autocorrelation(shuffled, "x", max_lag=2, bar_col="bar") == pytest.approx(
        panel_autocorrelation(frame, "x", max_lag=2, bar_col="bar")
    )
    assert effective_sample_size(shuffled, horizon=3, bar_col="bar") == pytest.approx(
        effective_sample_size(frame, horizon=3, bar_col="bar")
    )


def test_effective_sample_size_is_computed_per_entity() -> None:
    """一个有 2n 行的标的所含独立信息少于两个各有 n 行的标的：并发计数不会跨越实体边界。"""
    horizon = 10
    one = _panel(n_per_symbol=200, symbols=("A",))
    two = _panel(n_per_symbol=100, symbols=("A", "B"))
    assert effective_sample_size(one, horizon=horizon, bar_col="bar")[0] == 200
    assert effective_sample_size(two, horizon=horizon, bar_col="bar")[0] == 200
    assert (
        effective_sample_size(two, horizon=horizon, bar_col="bar")[1]
        > effective_sample_size(one, horizon=horizon, bar_col="bar")[1]
    )


def test_effective_sample_size_sums_entities_in_a_fixed_order() -> None:
    """相同的数据帧每次都应返回逐位相同的浮点结果。

    `effective_sample_size` 会为每个实体累加一个浮点数，而浮点加法不满足结合律，因此若总和接近舍入边界，结果会因分组返回顺序不同而落在边界两侧。`sp500_options/02_labels` 曾在输入完全相同、标签摘要也未变化的情况下，一次生产运行报告 N_eff 为 39,746，下一次则为 39,747。这里特意使用大小不等的实体，使求和顺序影响显现出来：不同排列的精确总和确实不同，因此固定顺序与不固定顺序的实现不可能同时满足下方断言。
    """
    sizes = [4000] + [7] * 120
    symbols = [f"S{i:03d}" for i in range(len(sizes))]
    frame = pl.DataFrame(
        {
            "symbol": [s for s, n in zip(symbols, sizes, strict=True) for _ in range(n)],
            "bar": [b for n in sizes for b in range(n)],
        }
    )
    first = effective_sample_size(frame, horizon=10, bar_col="bar")
    for _ in range(4):
        assert effective_sample_size(frame, horizon=10, bar_col="bar") == first

    # 固定顺序即实体出现的顺序；按该顺序从左到右累加各实体结果，就会精确复现总值。
    by_hand = 0.0
    for symbol in symbols:
        by_hand += effective_sample_size(
            frame.filter(pl.col("symbol") == symbol), horizon=10, bar_col="bar"
        )[1]
    assert first[1] == by_hand
