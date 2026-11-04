"""测试 case_studies/utils/signals.py 的“预测→权重”契约。

信号构造位于全部模型与回测之间的关键路径；这里的静默行为变化会污染第 16-20 章的
全部策略结果。测试固定以下可观测契约：

- threshold 与 percentile cutoff 使用文档约定的不等式：固定阈值为 ``>``，
  横截面 percentile 为 ``>=``，滚动阈值为 ``>``；
- long-short 变体生成对称的信号与权重；
- 等权 top-K 权重和为 1，剔除资产为 0；按 score 加权时权重和为 1，幅度与 score 成比例；
- 配置 dispatcher 可路由全部已记录方法，并对未知方法报错；
- ``direction=short_only`` 只对权重列取反；
- 输出会过滤零权重行；
- 对相同输入重复调用时，输出保持确定性。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from case_studies.utils.signals import (
    build_target_weights,
    build_target_weights_from_config,
    cross_sectional_percentile_signal,
    fixed_threshold_signal,
    per_symbol_rolling_percentile_signal,
    rolling_percentile_signal,
)

# -----------------------------------------------------------------------------
# 测试夹具
# -----------------------------------------------------------------------------


@pytest.fixture
def predictions_2d5s() -> pl.DataFrame:
    """2 个时间戳 × 5 个标的（A-E），每个日期内 y_score 递增。"""
    return pl.DataFrame(
        {
            "timestamp": ["2024-01-01"] * 5 + ["2024-01-02"] * 5,
            "symbol": list("ABCDE") * 2,
            "y_score": [0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.4, 0.6, 0.8, 1.0],
        }
    ).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture
def predictions_2d6s() -> pl.DataFrame:
    """2 个时间戳 × 6 个标的（A-F），用于对称 top/bottom 测试。"""
    return pl.DataFrame(
        {
            "timestamp": ["2024-01-01"] * 6 + ["2024-01-02"] * 6,
            "symbol": list("ABCDEF") * 2,
            "y_score": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 0.1, 0.3, 0.5, 0.6, 0.8, 1.0],
        }
    ).with_columns(pl.col("timestamp").str.to_date())


@pytest.fixture
def predictions_rolling() -> pl.DataFrame:
    """50 个时间戳 × 2 个标的，用于滚动窗口测试。"""
    rng = np.random.default_rng(42)
    ts = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 2, 19), "1d", eager=True)
    rows = [(t, s, float(rng.random())) for s in ("A", "B") for t in ts]
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "y_score"], orient="row").sort(
        "timestamp", "symbol"
    )


# -----------------------------------------------------------------------------
# fixed_threshold_signal
# -----------------------------------------------------------------------------


def test_fixed_threshold_long_only_strict_greater_than(predictions_2d5s) -> None:
    """仅当 score 严格大于 threshold 时 signal=1；等于阈值时为 0。"""
    out = fixed_threshold_signal(predictions_2d5s, threshold=0.5, signal_type="long_only")
    # 0.5 → 0（并非严格大于）；0.7/0.9/0.6/0.8/1.0 → 1
    expected = [0, 0, 0, 1, 1, 0, 0, 1, 1, 1]
    assert out["signal"].to_list() == expected


def test_fixed_threshold_signal_is_int8(predictions_2d5s) -> None:
    out = fixed_threshold_signal(predictions_2d5s, threshold=0.5)
    assert out["signal"].dtype == pl.Int8


def test_fixed_threshold_preserves_row_count_and_columns(predictions_2d5s) -> None:
    out = fixed_threshold_signal(predictions_2d5s, threshold=0.5)
    assert out.height == predictions_2d5s.height
    assert set(predictions_2d5s.columns) <= set(out.columns)


def test_fixed_threshold_long_short_uses_symmetric_mirror() -> None:
    """long_short 在 threshold=0.7 时，高于 0.7 为 1，低于 0.3 为 -1。"""
    df = pl.DataFrame({"y_score": [0.1, 0.4, 0.5, 0.6, 0.9]})
    out = fixed_threshold_signal(df, threshold=0.7, signal_type="long_short")
    assert out["signal"].to_list() == [-1, 0, 0, 0, 1]


def test_fixed_threshold_deterministic_across_calls(predictions_2d5s) -> None:
    a = fixed_threshold_signal(predictions_2d5s, threshold=0.5)
    b = fixed_threshold_signal(predictions_2d5s, threshold=0.5)
    assert_frame_equal(a, b)


# -----------------------------------------------------------------------------
# rolling_percentile_signal
# -----------------------------------------------------------------------------


def test_rolling_percentile_adds_threshold_column(predictions_rolling) -> None:
    out = rolling_percentile_signal(predictions_rolling, window=10, percentile=80.0)
    assert "rolling_threshold" in out.columns


def test_rolling_percentile_early_window_has_null_threshold(predictions_rolling) -> None:
    """每个标的前 window-1 行历史不足，threshold 应为 null。"""
    out = rolling_percentile_signal(predictions_rolling, window=10, percentile=80.0)
    # 2 个标的 × 各自前 window-1=9 行 = 18 个 null
    assert out["rolling_threshold"].null_count() == 18


def test_rolling_percentile_long_short_adds_both_thresholds(predictions_rolling) -> None:
    out = rolling_percentile_signal(
        predictions_rolling, window=10, percentile=80.0, signal_type="long_short"
    )
    assert "rolling_threshold" in out.columns
    assert "rolling_lower_threshold" in out.columns
    # 随机数据中至少应产生一个多头信号和一个空头信号
    counts = dict(out.group_by("signal").len().iter_rows())
    assert counts.get(1, 0) > 0
    assert counts.get(-1, 0) > 0


def test_rolling_percentile_per_asset_independence() -> None:
    """每个标的独立计算滚动分位数，标的排列顺序不应改变其自身信号序列。"""
    ts = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 20), "1d", eager=True)
    rows_a = [(t, "A", float(i)) for i, t in enumerate(ts)]
    rows_b = [(t, "B", float(-i)) for i, t in enumerate(ts)]
    df = pl.DataFrame(rows_a + rows_b, schema=["timestamp", "symbol", "y_score"], orient="row")
    a_only_thresholds = rolling_percentile_signal(
        df.filter(pl.col("symbol") == "A"), window=5, percentile=80.0
    )["rolling_threshold"]
    with_both = rolling_percentile_signal(df, window=5, percentile=80.0).filter(
        pl.col("symbol") == "A"
    )["rolling_threshold"]
    assert a_only_thresholds.to_list() == with_both.to_list()


# -----------------------------------------------------------------------------
# cross_sectional_percentile_signal
# -----------------------------------------------------------------------------


def test_cs_percentile_long_only_at_or_above_cutoff(predictions_2d5s) -> None:
    """cs_percentile 使用 ``>=``，因此等于阈值的 score 也会获得信号。

    当 5 个标的采用 ``percentile=80`` 时，第 80 百分位插值结果为第二高分。
    第一个日期的分数递增且 D=0.7、E=0.9，因此 ``cs_threshold=0.7``，
    D 与 E 的 ``signal`` 均为 1。
    """
    out = cross_sectional_percentile_signal(predictions_2d5s, percentile=80.0).sort(
        "timestamp", "symbol"
    )
    # 每个日期应选择 score 最高的两个标的
    assert out.filter(pl.col("signal") == 1).height == 4  # 2 个日期 × 2 个入选标的


def test_cs_percentile_threshold_differs_per_timestamp(predictions_2d5s) -> None:
    """不同日期的 score 分布不同，threshold 也应不同。"""
    out = cross_sectional_percentile_signal(predictions_2d5s, percentile=80.0)
    per_date = out.group_by("timestamp").agg(pl.col("cs_threshold").first()).sort("timestamp")
    thresholds = per_date["cs_threshold"].to_list()
    assert thresholds[0] != thresholds[1]


def test_cs_percentile_long_short_produces_both_signs(predictions_2d5s) -> None:
    out = cross_sectional_percentile_signal(
        predictions_2d5s, percentile=80.0, signal_type="long_short"
    )
    signs = set(out["signal"].to_list())
    assert 1 in signs
    assert -1 in signs


# -----------------------------------------------------------------------------
# build_target_weights — equal_weight_top_k
# -----------------------------------------------------------------------------


def test_equal_weight_top_k_long_only_weights_sum_to_1(predictions_2d5s) -> None:
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum()).sort("timestamp")
    for w in per_date["weight"].to_list():
        assert abs(w - 1.0) < 1e-9


def test_equal_weight_top_k_selects_exactly_k_assets_per_date(predictions_2d5s) -> None:
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    per_date = out.group_by("timestamp").agg(pl.col("symbol").count().alias("n")).sort("timestamp")
    assert per_date["n"].to_list() == [2, 2]


def test_equal_weight_top_k_picks_highest_scores(predictions_2d5s) -> None:
    """score 按 A-E 递增时，前两名始终应为 D、E。"""
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    selected = set(out["symbol"].unique().to_list())
    assert selected == {"D", "E"}


def test_equal_weight_top_k_long_short_weights_are_symmetric(predictions_2d6s) -> None:
    """6 个标的、long_short top_k=2 时，应有 2 个 +0.5、2 个 -0.5，另 2 个零权重被过滤。"""
    out = build_target_weights(
        predictions_2d6s, method="equal_weight_top_k", top_k=2, long_short=True
    )
    longs = out.filter(pl.col("weight") > 0)
    shorts = out.filter(pl.col("weight") < 0)
    assert longs.height == 4  # 2 个日期 × 2 个多头
    assert shorts.height == 4
    # 多空两侧的权重绝对值相等
    assert all(abs(w - 0.5) < 1e-9 for w in longs["weight"])
    assert all(abs(w + 0.5) < 1e-9 for w in shorts["weight"])


def test_equal_weight_top_k_clamps_when_k_exceeds_n_assets(predictions_2d5s) -> None:
    """每个日期仅 5 个标的时，top_k=100 应选择全部 5 个，权重均为 1/5。"""
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=100)
    assert out.height == 10  # 所有行均保留
    assert all(abs(w - 0.2) < 1e-9 for w in out["weight"])


def test_equal_weight_top_k_filters_zero_weights(predictions_2d5s) -> None:
    """辅助函数应从输出中删除零权重行。"""
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    assert (out["weight"] == 0.0).sum() == 0


def test_equal_weight_top_k_output_sorted_by_time_then_asset(predictions_2d5s) -> None:
    out = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    pairs = list(zip(out["timestamp"].to_list(), out["symbol"].to_list(), strict=True))
    assert pairs == sorted(pairs)


# -----------------------------------------------------------------------------
# build_target_weights — score_weighted_top_k
# -----------------------------------------------------------------------------


def test_score_weighted_top_k_long_only_weights_sum_to_1(predictions_2d5s) -> None:
    out = build_target_weights(predictions_2d5s, method="score_weighted_top_k", top_k=2)
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum())
    for w in per_date["weight"].to_list():
        assert abs(w - 1.0) < 1e-9


def test_score_weighted_top_k_weight_proportional_to_abs_score(predictions_2d6s) -> None:
    """[0.8, 0.9] 的前两名权重应为 0.8/1.7 和 0.9/1.7。"""
    out = build_target_weights(predictions_2d6s, method="score_weighted_top_k", top_k=2).sort(
        "timestamp", "symbol"
    )
    date1 = out.filter(pl.col("timestamp") == pl.date(2024, 1, 1)).sort("symbol")
    weights = dict(zip(date1["symbol"].to_list(), date1["weight"].to_list(), strict=True))
    assert abs(weights["E"] - 0.8 / 1.7) < 1e-9
    assert abs(weights["F"] - 0.9 / 1.7) < 1e-9


def test_score_weighted_top_k_deterministic(predictions_2d6s) -> None:
    a = build_target_weights(predictions_2d6s, method="score_weighted_top_k", top_k=2)
    b = build_target_weights(predictions_2d6s, method="score_weighted_top_k", top_k=2)
    assert_frame_equal(a.sort("timestamp", "symbol"), b.sort("timestamp", "symbol"))


# -----------------------------------------------------------------------------
# build_target_weights — inverse_vol（占位路径：等权）
# -----------------------------------------------------------------------------


def test_inverse_vol_placeholder_uses_equal_weight(predictions_2d5s) -> None:
    """inverse_vol 当前为占位实现，输出应与 equal_weight_top_k 相同。"""
    eq = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    iv = build_target_weights(predictions_2d5s, method="inverse_vol", top_k=2)
    assert_frame_equal(
        eq.sort("timestamp", "symbol"),
        iv.sort("timestamp", "symbol"),
    )


# -----------------------------------------------------------------------------
# build_target_weights_from_config — 分发器
# -----------------------------------------------------------------------------


def test_from_config_equal_weight_top_k_matches_direct_call(predictions_2d5s) -> None:
    direct = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    via = build_target_weights_from_config(
        predictions_2d5s, {"method": "equal_weight_top_k", "top_k": 2}
    )
    assert_frame_equal(direct.sort("timestamp", "symbol"), via.sort("timestamp", "symbol"))


def test_from_config_decile_long_short_on_small_universe(predictions_2d6s) -> None:
    """6 个标的按 decile 分组时，top_cutoff=floor(6/10)=0，再截断为 1，得到 1 多 1 空。"""
    out = build_target_weights_from_config(predictions_2d6s, {"method": "decile_long_short"}).sort(
        "timestamp", "symbol"
    )
    # 每个日期：最高分标的为 1 个 +1.0 多头，最低分标的为 1 个 -1.0 空头
    assert out.height == 4
    assert sorted(out["weight"].unique().to_list()) == [-1.0, 1.0]


def test_from_config_cross_sectional_percentile(predictions_2d5s) -> None:
    out = build_target_weights_from_config(
        predictions_2d5s,
        {"method": "cross_sectional_percentile", "percentile": 80.0},
    )
    # 每个日期选择前 2 个标的，因此逐日权重之和为 1
    per_date = out.group_by("timestamp").agg(pl.col("weight").sum())
    for w in per_date["weight"].to_list():
        assert abs(w - 1.0) < 1e-9


def test_from_config_fixed_threshold_selects_above_cutoff(predictions_2d5s) -> None:
    out = build_target_weights_from_config(
        predictions_2d5s, {"method": "fixed_threshold", "threshold": 0.5}
    )
    # 日期 1：D (0.7)、E (0.9) 两个标的各占 0.5，合计为 1。
    # 日期 2：C (0.6)、D (0.8)、E (1.0) 三个标的各占 1/3。
    date1 = out.filter(pl.col("timestamp") == pl.date(2024, 1, 1))
    date2 = out.filter(pl.col("timestamp") == pl.date(2024, 1, 2))
    assert date1.height == 2 and abs(date1["weight"].sum() - 1.0) < 1e-9
    assert date2.height == 3 and abs(date2["weight"].sum() - 1.0) < 1e-9


def test_from_config_short_only_negates_weights(predictions_2d5s) -> None:
    """direction=short_only 只翻转符号，绝对权重与 long_only 相同。"""
    long_w = build_target_weights_from_config(
        predictions_2d5s, {"method": "equal_weight_top_k", "top_k": 2}
    )
    short_w = build_target_weights_from_config(
        predictions_2d5s,
        {"method": "equal_weight_top_k", "top_k": 2, "direction": "short_only"},
    )
    # 排序并逐项配对，再核对取反契约
    long_sorted = long_w.sort("timestamp", "symbol")
    short_sorted = short_w.sort("timestamp", "symbol")
    assert long_sorted["symbol"].to_list() == short_sorted["symbol"].to_list()
    for lw, sw in zip(
        long_sorted["weight"].to_list(), short_sorted["weight"].to_list(), strict=True
    ):
        assert abs(lw + sw) < 1e-9


def test_from_config_rejects_unknown_method(predictions_2d5s) -> None:
    with pytest.raises(ValueError, match="Unknown signal method"):
        build_target_weights_from_config(predictions_2d5s, {"method": "bogus"})


def test_from_config_rejects_unknown_direction(predictions_2d5s) -> None:
    with pytest.raises(ValueError, match="Unknown signal direction"):
        build_target_weights_from_config(
            predictions_2d5s,
            {"method": "equal_weight_top_k", "top_k": 2, "direction": "bogus"},
        )


def test_from_config_quintile_long_short_uses_5_buckets(predictions_2d5s) -> None:
    """5 个标的按 quintile 分组时 top_cutoff=1，每个日期应有 1 多 1 空。"""
    out = build_target_weights_from_config(predictions_2d5s, {"method": "quintile_long_short"})
    per_date = out.group_by("timestamp").agg(pl.col("symbol").count().alias("n"))
    assert per_date["n"].to_list() == [2, 2]  # 每个日期 1 多 1 空


# -----------------------------------------------------------------------------
# 确定性
# -----------------------------------------------------------------------------


def test_cross_sectional_percentile_deterministic(predictions_2d5s) -> None:
    a = cross_sectional_percentile_signal(predictions_2d5s, percentile=80.0)
    b = cross_sectional_percentile_signal(predictions_2d5s, percentile=80.0)
    assert_frame_equal(a, b)


def test_rolling_percentile_deterministic(predictions_rolling) -> None:
    a = rolling_percentile_signal(predictions_rolling, window=10, percentile=80.0)
    b = rolling_percentile_signal(predictions_rolling, window=10, percentile=80.0)
    assert_frame_equal(a, b)


def test_build_target_weights_deterministic(predictions_2d5s) -> None:
    a = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    b = build_target_weights(predictions_2d5s, method="equal_weight_top_k", top_k=2)
    assert_frame_equal(a, b)


# -----------------------------------------------------------------------------
# per_symbol_rolling_percentile_signal — stay_q 扩展
# -----------------------------------------------------------------------------


@pytest.fixture
def per_symbol_intraday() -> pl.DataFrame:
    """30 天 × 2 个标的 × 每日 14 根 bar；score 使用固定 seed。"""
    from datetime import datetime, timedelta

    rng = np.random.default_rng(11)
    rows = []
    for d in range(30):
        for i in range(14):
            ts = datetime(2024, 1, 2, 9, 30) + timedelta(days=d, minutes=15 * i)
            for sym in ("AAA", "BBB"):
                rows.append((ts, sym, float(rng.standard_normal())))
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "y_score"], orient="row").sort(
        "symbol", "timestamp"
    )


def test_per_symbol_default_excludes_stay_thresh(per_symbol_intraday) -> None:
    """stay_q 为 None 时不应出现 stay_thresh 列，以保持向后兼容。"""
    out = per_symbol_rolling_percentile_signal(
        per_symbol_intraday,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
    )
    assert "stay_thresh" not in out.columns
    assert "signal" in out.columns


def test_per_symbol_stay_q_adds_stay_thresh(per_symbol_intraday) -> None:
    """设置 stay_q 后应增加 stay_thresh 列，并在 warm-up 后非空。"""
    out = per_symbol_rolling_percentile_signal(
        per_symbol_intraday,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        stay_q=0.40,
    )
    assert "stay_thresh" in out.columns
    # 预热结束后（每个标的约 5 个交易时段，即 70 根 bar），stay_thresh 应为非空
    by_sym = out.group_by("symbol").agg(pl.col("stay_thresh").is_not_null().sum().alias("n"))
    for n in by_sym["n"].to_list():
        assert n > 100  # 已充分超过 W//2=70 的预热长度


def test_per_symbol_stay_thresh_monotonic_in_stay_q(per_symbol_intraday) -> None:
    """``stay_thresh`` 必须随 ``stay_q`` 单调递增。

    因此，只要 ``stay_q < long_q``，持有阈值就应低于入场阈值。输出会删除
    ``long_thresh``，函数也禁止 ``stay_q == long_q``，所以无法直接读取入场阈值。
    这里改用黑盒方式核对底层不变量：同一行中，较低 ``stay_q`` 产生的
    ``stay_thresh`` 不得高于较高 ``stay_q`` 的结果。入场阈值是 ``long_q`` 分位数，
    分位数单调性可进一步保证所有 ``stay_q < long_q`` 的阈值都位于其下方。
    该检查能识别 ``stay_thresh`` 与 ``long_thresh`` 之间的符号翻转，优于此前
    “score 超过触发自身的阈值”这一同义反复的检查。
    """
    kw = dict(long_q=0.80, lookback_days=10, bars_per_day=14)
    lo = per_symbol_rolling_percentile_signal(per_symbol_intraday, stay_q=0.40, **kw)
    hi = per_symbol_rolling_percentile_signal(per_symbol_intraday, stay_q=0.79, **kw)

    joined = (
        lo.select(["symbol", "timestamp", "stay_thresh"])
        .join(
            hi.select(["symbol", "timestamp", pl.col("stay_thresh").alias("stay_thresh_hi")]),
            on=["symbol", "timestamp"],
            how="inner",
        )
        .filter(pl.col("stay_thresh").is_not_null() & pl.col("stay_thresh_hi").is_not_null())
    )

    assert joined.height > 100  # 已充分超过预热期
    # q=0.40 分位数不得超过 q=0.79 分位数，后者仍低于 q=0.80 入场阈值。
    assert (joined["stay_thresh"] - joined["stay_thresh_hi"]).max() <= 1e-9


def test_per_symbol_rejects_stay_q_at_or_above_long_q(per_symbol_intraday) -> None:
    with pytest.raises(ValueError, match="stay_q must be < long_q"):
        per_symbol_rolling_percentile_signal(
            per_symbol_intraday,
            long_q=0.60,
            lookback_days=10,
            bars_per_day=14,
            stay_q=0.60,
        )
