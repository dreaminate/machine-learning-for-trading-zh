"""以 VWAP 成交的回测需要成交 bar 上的 VWAP；重采样时也必须得到正确的 VWAP。

`load_nasdaq100_bars` 此前只投影了七个交易列，未包含 `vwap`，因此该列虽然存在于磁盘上，却从未传递给调用方。将其加入投影后，才需要考虑重采样的处理方式：此前并不存在错误聚合，因为当时没有可供聚合的列。
"""

from __future__ import annotations

import polars as pl

from data.equities.loader import _TRADE_OHLCV_AGGS


def _window(volumes: list[int], vwaps: list[float | None]) -> pl.DataFrame:
    n = len(volumes)
    return pl.DataFrame(
        {
            "timestamp": pl.datetime_range(
                pl.datetime(2021, 3, 1, 10, 0),
                pl.datetime(2021, 3, 1, 10, 0) + pl.duration(minutes=n - 1),
                "1m",
                eager=True,
            ),
            "symbol": ["AAPL"] * n,
            "open": [10.0] * n,
            "high": [10.0] * n,
            "low": [10.0] * n,
            "close": [10.0] * n,
            "volume": volumes,
            "vwap": vwaps,
        }
    )


def _resample(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.group_by_dynamic("timestamp", every="15m", group_by="symbol").agg(
        _TRADE_OHLCV_AGGS
    )


def test_a_resampled_vwap_is_volume_weighted_not_averaged():
    """在成交量差异足够大的情况下，检验聚合方式原本要保留的区别。"""
    out = _resample(_window([100, 300], [10.0, 12.0]))
    assert out["vwap"][0] == (10.0 * 100 + 12.0 * 300) / 400 == 11.5
    # 看起来合理但实际错误的结果：对同样两分钟的数值求非加权均值。
    assert out["vwap"][0] != (10.0 + 12.0) / 2


def test_a_minute_with_no_trade_contributes_no_weight():
    """`volume` 为 0 时，`vwap` 恰好为空值；空值不能当作零价格处理。

    将其计入会使窗口价格按未发生交易的时长比例向零值偏移，这与忽略该项恰好相反。
    """
    with_gap = _resample(_window([100, 0, 300], [10.0, None, 12.0]))
    without_gap = _resample(_window([100, 300], [10.0, 12.0]))
    assert with_gap["vwap"][0] == without_gap["vwap"][0] == 11.5


def test_a_window_that_never_traded_has_no_vwap():
    """结果应为空值，而非除以零，也不得用替代价格填充。"""
    out = _resample(_window([0, 0], [None, None]))
    assert out["vwap"][0] is None


def test_volume_still_sums_across_a_window_that_did_not_trade():
    """权重排除规则仅适用于 vwap；`volume` 仍使用自身的聚合方式。"""
    out = _resample(_window([100, 0, 300], [10.0, None, 12.0]))
    assert out["volume"][0] == 400
