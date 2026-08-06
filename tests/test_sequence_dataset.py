"""测试 ``case_studies/utils/sequence_dataset.py`` 的正确性。

这些测试固定所有深度学习案例依赖的方法契约：第一条验证序列必须预测
``val_start`` 时点的目标；其输入窗口可以向前延伸至训练期。这样处理是合规的，因为
``val_start`` 时已经知道该时点及此前的特征，只有 ``val_start`` 之后的标签被留出。

如果测试失败，说明验证序列存在预热期丢弃问题：每个验证折开头 ``lookback`` 个交易日
被静默删除。该问题会在不利样本期排除条件下高估深度学习策略的 Sharpe，并偏离模型的
实际生产部署方式。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _synthetic_fold_df(
    *,
    n_symbols: int = 3,
    train_start: str = "2020-01-01",
    train_end: str = "2020-12-31",
    val_start: str = "2021-01-01",
    val_end: str = "2021-06-30",
    freq: str = "B",
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Timestamp, pd.Timestamp]:
    """构造包含 N 个标的、覆盖训练期与验证期工作日的合成面板。

    返回 ``(df, train_mask, val_mask, val_start_ts, val_end_ts)``。
    """
    all_dates = pd.date_range(train_start, val_end, freq=freq)
    rows = []
    for i, sym in enumerate([f"S{j}" for j in range(n_symbols)]):
        for dt in all_dates:
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": dt,
                    "feat0": float(i) + dt.toordinal() / 1e6,
                    "feat1": float(i) * 2 + dt.toordinal() / 1e6,
                    "y": float(i) + np.sin(dt.toordinal() / 10.0),
                }
            )
    df = pd.DataFrame(rows)

    ts_start = pd.Timestamp(train_start)
    ts_train_end = pd.Timestamp(train_end)
    ts_val_start = pd.Timestamp(val_start)
    ts_val_end = pd.Timestamp(val_end)

    train_mask = (df["timestamp"] >= ts_start) & (df["timestamp"] <= ts_train_end)
    val_mask = (df["timestamp"] >= ts_val_start) & (df["timestamp"] <= ts_val_end)
    return df, train_mask, val_mask, ts_val_start, ts_val_end


def test_val_sequence_starts_at_val_start():
    """每个标的第一条验证序列的目标时点都应等于 ``val_start``。

    这是核心正确性要求：生产环境到达 ``val_start`` 时，验证期之前的全部特征均已可用，
    模型必须为 ``val_start`` 生成预测。此前的错误实现会丢弃每个验证折开头
    ``lookback`` 行。
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    assert fold_info["val_sequences"] > 0, "No val sequences generated"

    # 对每个标的查找第一条序列的目标时间戳
    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        if len(end_positions) == 0:
            continue
        first_end = end_positions.min()
        first_target_ts = val_store.timestamps[symbol_id][first_end]
        assert pd.Timestamp(first_target_ts) == val_start_ts, (
            f"Symbol {val_store.entities[symbol_id]!r}: first val sequence "
            f"predicts {first_target_ts}, expected {val_start_ts}. "
            f"This indicates the warmup-drop bug — the first {lookback} "
            f"trading days of val are being silently skipped."
        )


def test_val_sequence_count_matches_val_calendar_days():
    """每个标的的验证序列数量应等于验证期记录数。"""
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, val_end_ts = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    expected_per_symbol = int(
        df[(df["timestamp"] >= val_start_ts) & (df["timestamp"] <= val_end_ts)]
        .groupby("symbol")
        .size()
        .iloc[0]
    )
    actual_per_symbol = fold_info["val_sequences"] // val_store.n_symbols
    assert actual_per_symbol == expected_per_symbol, (
        f"Each symbol should have {expected_per_symbol} val sequences "
        f"(one per val trading day); got {actual_per_symbol}. "
        f"Shortfall indicates warmup drop."
    )


def test_val_sequence_targets_never_include_train_period():
    """任何验证序列的目标时间戳都不得早于 ``val_start``。

    训练期尾部记录只用于填充输入特征，其标签不得作为验证目标，否则会造成泄漏。
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, val_start_ts, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, _ = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        val_start=val_start_ts,
    )

    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        for pos in end_positions:
            target_ts = val_store.timestamps[symbol_id][pos]
            assert pd.Timestamp(target_ts) >= val_start_ts, (
                f"Val sequence target {target_ts} predates val_start "
                f"{val_start_ts} — train-tail priming is leaking into "
                f"predictions."
            )


def test_backwards_compatible_without_val_start():
    """省略 ``val_start`` 时，应完整保留旧版行为。

    这样可保证未传入 ``val_start`` 的现有调用方仍得到相同的已知输出；修正路径通过
    ``val_start`` 显式启用。旧路径可能在后续提交中移除。
    """
    from case_studies.utils.sequence_dataset import prepare_fold_sequence_stores

    df, train_mask, val_mask, _, _ = _synthetic_fold_df()
    lookback = 20

    _, val_store, fold_info = prepare_fold_sequence_stores(
        df,
        train_mask=train_mask,
        val_mask=val_mask,
        feature_names=["feat0", "feat1"],
        label_col="y",
        date_col="timestamp",
        entity_col="symbol",
        lookback=lookback,
        # 有意省略 val_start，以检查旧版行为
    )

    # 在旧版模式下，第一条验证序列应位于验证切片的 ``lookback`` 位置；
    # 这里固定的是该已知行为。
    for symbol_id in range(val_store.n_symbols):
        end_positions = val_store.end_idx[val_store.symbol_idx == symbol_id]
        if len(end_positions) == 0:
            continue
        assert int(end_positions.min()) == lookback, (
            "Legacy path should start sequences at position=lookback"
        )
