"""测试 ``case_studies/utils/slot_strategy.py`` 的 persistent-slot 选样机制。

slot 机制面向日内案例，适用于逐标的 score 分布和信号退出都很重要的场景。
本文件固定高层入口 ``build_persistent_slot_weights_hybrid`` 与底层
``_run_slot_simulation`` 的可观测契约：

  - 无论 score 如何，max-hold 都限制持仓期限；
  - 当前 score 低于持有阈值时触发信号退出；
  - 同时持仓数量不得超过 ``max_slots``；
  - 容量受限时，新入场标的按 score 排序；
  - ``short_only`` 只翻转权重符号；
  - 超过 freshness 容差的陈旧预测在入场前删除；
  - 空输入返回具有规范 schema 的空表。
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from case_studies.utils.slot_strategy import (
    _align_predictions_to_bars,
    _run_slot_simulation,
    build_persistent_slot_weights_hybrid,
)

# -----------------------------------------------------------------------------
# 测试 fixture
# -----------------------------------------------------------------------------


def _bars(n: int, start: datetime | None = None, step: timedelta | None = None) -> list[datetime]:
    """生成 ``n`` 个等间隔 bar 时间戳。"""
    start = start or datetime(2024, 1, 2, 9, 30)
    step = step or timedelta(minutes=15)
    return [start + i * step for i in range(n)]


# -----------------------------------------------------------------------------
# _run_slot_simulation：纯机制测试
# -----------------------------------------------------------------------------


def test_simulation_single_symbol_fill_then_maxhold_exit() -> None:
    """单个标的在第 0 根 bar 入场；当 ``hold_bars=4`` 时，必须在第 4 根退出。"""
    bars = _bars(8)
    signals = {bars[0]: [("AAA", 1.0)]}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=4,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    # 持有第 0 至第 3 根 bar，在第 4 根退出（entry_i=0，i-entry_i=4 >= hold_bars）
    held_ts = weights["timestamp"].to_list()
    assert held_ts == bars[:4]
    assert (weights["symbol"] == "AAA").all()
    assert stats["n_entries"] == 1
    assert stats["n_exits_maxhold"] == 1
    assert stats["n_exits_signal"] == 0


def test_simulation_max_slots_caps_concurrent_holdings() -> None:
    """5 个标的同时发出信号时，``max_slots=2`` 只保留 score 最高的两个。"""
    bars = _bars(3)
    signals = {bars[0]: [(s, sc) for s, sc in zip("ABCDE", [0.1, 0.9, 0.5, 0.7, 0.3])]}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=2,
        weight_per_slot=0.5,
        hold_bars=10,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    held_first_bar = set(weights.filter(pl.col("timestamp") == bars[0])["symbol"].to_list())
    assert held_first_bar == {"B", "D"}  # score 前两名分别为 0.9 和 0.7
    assert stats["n_entries"] == 2


def test_simulation_signal_exit_fires_when_score_below_stay() -> None:
    """当前 score 跌破持有阈值时，应触发信号退出。"""
    bars = _bars(5)
    signals = {bars[0]: [("AAA", 0.9)]}
    score_lookup = {(bars[i], "AAA"): 0.9 if i < 2 else 0.1 for i in range(5)}
    stay_lookup = {(bars[i], "AAA"): 0.5 for i in range(5)}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=10,
        score_by_ts_sym=score_lookup,
        stay_threshold_by_ts_sym=stay_lookup,
    )
    held_ts = weights["timestamp"].to_list()
    # 持有第 0、1 根；第 2 根的 score (0.1) < stay (0.5)，因此在该 bar 开始时退出
    assert held_ts == bars[:2]
    assert stats["n_exits_signal"] == 1
    assert stats["n_exits_maxhold"] == 0


def test_simulation_signal_exit_skipped_when_score_unknown() -> None:
    """如果 ``score_lookup`` 缺少某个 (ts, sym)，不得触发信号退出。"""
    bars = _bars(4)
    signals = {bars[0]: [("AAA", 0.9)]}
    score_lookup = {(bars[0], "AAA"): 0.9}  # 只有第 0 根 bar
    stay_lookup = {(bars[i], "AAA"): 0.5 for i in range(4)}
    weights, stats = _run_slot_simulation(
        signals_by_ts=signals,
        all_bars_sorted=bars,
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=10,
        score_by_ts_sym=score_lookup,
        stay_threshold_by_ts_sym=stay_lookup,
    )
    # 第 1、2、3 根均缺少 score，因此不触发信号退出，连续持有全部 4 根 bar
    assert weights.height == 4
    assert stats["n_exits_signal"] == 0


def test_simulation_validates_positive_max_slots() -> None:
    with pytest.raises(ValueError, match="max_slots must be positive"):
        _run_slot_simulation(
            signals_by_ts={},
            all_bars_sorted=[],
            max_slots=0,
            weight_per_slot=1.0,
            hold_bars=1,
            score_by_ts_sym=None,
            stay_threshold_by_ts_sym=None,
        )


def test_simulation_validates_weight_per_slot_range() -> None:
    with pytest.raises(ValueError, match="weight_per_slot must be in"):
        _run_slot_simulation(
            signals_by_ts={},
            all_bars_sorted=[],
            max_slots=1,
            weight_per_slot=1.5,
            hold_bars=1,
            score_by_ts_sym=None,
            stay_threshold_by_ts_sym=None,
        )


def test_simulation_empty_signals_returns_empty_frame_with_schema() -> None:
    weights, stats = _run_slot_simulation(
        signals_by_ts={},
        all_bars_sorted=_bars(3),
        max_slots=1,
        weight_per_slot=1.0,
        hold_bars=5,
        score_by_ts_sym=None,
        stay_threshold_by_ts_sym=None,
    )
    assert weights.is_empty()
    assert weights.columns == ["timestamp", "symbol", "weight"]
    assert weights.schema["timestamp"] == pl.Datetime("us")
    assert stats["n_entries"] == 0
    assert stats["n_exits_total"] == 0


# -----------------------------------------------------------------------------
# _align_predictions_to_bars：backward-asof 陈旧度筛选
# -----------------------------------------------------------------------------


def test_align_drops_predictions_older_than_freshness_tolerance() -> None:
    """过滤早于 ``pred_freshness_max_min`` 容差的预测。"""
    bar_grid = pl.DataFrame(
        {
            "symbol": ["AAA"] * 3,
            "timestamp": _bars(3),  # 09:30、09:45、10:00
        }
    )
    # 09:30 的预测为新鲜值；09:20 的预测对 09:45 bar 而言超过 14 分钟容差
    preds = pl.DataFrame(
        {
            "symbol": ["AAA", "AAA"],
            "timestamp": [datetime(2024, 1, 2, 9, 30), datetime(2024, 1, 2, 9, 20)],
            "y_score": [0.5, 0.3],
        }
    )
    aligned = _align_predictions_to_bars(
        preds,
        bar_grid,
        pred_freshness_max_min=14,
        score_col="y_score",
        time_col="timestamp",
        asset_col="symbol",
    )
    # 09:30 bar：采用 09:30 预测（陈旧度 0 分钟），值为 0.5
    # 09:45 bar：09:30 预测已陈旧 15 分钟，09:20 预测更早，因此均删除
    # 10:00 bar：同理，所有预测的陈旧度都超过 14 分钟
    aligned_ts = aligned["timestamp"].to_list()
    assert aligned_ts == [datetime(2024, 1, 2, 9, 30)]
    assert aligned["y_score"].to_list() == [0.5]


# -----------------------------------------------------------------------------
# build_persistent_slot_weights_hybrid：高层入口
# -----------------------------------------------------------------------------


@pytest.fixture
def predictions_dense() -> pl.DataFrame:
    """构造 50 日、3 个标的、每日 14 根 bar 的固定 seed score。"""
    rng = np.random.default_rng(7)
    rows = []
    for d in range(50):
        for i in range(14):
            ts = datetime(2024, 1, 2, 9, 30) + timedelta(days=d, minutes=15 * i)
            for sym in ("AAA", "BBB", "CCC"):
                rows.append((ts, sym, float(rng.standard_normal())))
    return pl.DataFrame(rows, schema=["timestamp", "symbol", "y_score"], orient="row").sort(
        "symbol", "timestamp"
    )


def test_build_weights_returns_canonical_schema(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    weights, stats = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.90,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
    )
    assert set(weights.columns) == {"timestamp", "symbol", "weight"}
    assert weights.schema["timestamp"] == pl.Datetime("us")
    # 默认权重为 1/max_slots
    if not weights.is_empty():
        assert (weights["weight"] - 0.5).abs().max() < 1e-9
    assert stats["max_slots"] == 2
    assert stats["direction"] == "long_only"


def test_build_weights_short_only_flips_sign(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    long_w, _ = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
        direction="long_only",
    )
    short_w, _ = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=4,
        direction="short_only",
    )
    assert long_w.shape == short_w.shape
    if not long_w.is_empty():
        # short_only 只执行符号翻转
        merged = long_w.join(short_w, on=["timestamp", "symbol"], suffix="_s")
        assert (merged["weight"] + merged["weight_s"]).abs().max() < 1e-9


def test_build_weights_rejects_long_short_direction(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    with pytest.raises(ValueError, match="long_short is not supported"):
        build_persistent_slot_weights_hybrid(
            predictions_dense,
            prices,
            long_q=0.80,
            lookback_days=10,
            bars_per_day=14,
            max_slots=2,
            hold_bars=4,
            direction="long_short",  # type: ignore[arg-type]
        )


def test_build_weights_rejects_stay_q_at_or_above_long_q(predictions_dense) -> None:
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    with pytest.raises(ValueError, match="must be < long_q"):
        build_persistent_slot_weights_hybrid(
            predictions_dense,
            prices,
            long_q=0.50,
            lookback_days=10,
            bars_per_day=14,
            max_slots=2,
            hold_bars=4,
            exit_signal_q=0.50,
        )


def test_build_weights_with_stay_threshold_runs_clean(predictions_dense) -> None:
    """端到端检查启用信号退出后的 schema 与非退化统计量。"""
    prices = predictions_dense.select(["symbol", "timestamp"]).with_columns(close=pl.lit(100.0))
    _weights, stats = build_persistent_slot_weights_hybrid(
        predictions_dense,
        prices,
        long_q=0.80,
        lookback_days=10,
        bars_per_day=14,
        max_slots=2,
        hold_bars=8,
        exit_signal_q=0.40,
    )
    assert stats["exit_signal_q"] == 0.40
    # 小型合成样本在任一路径下都可能没有入场记录；机制不能崩溃，统计量之间也必须一致。
    assert stats["n_exits_total"] == stats["n_exits_maxhold"] + stats["n_exits_signal"]
