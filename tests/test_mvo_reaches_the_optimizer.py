"""`compute_mvo_weights` 不得静默退化为等权重。

两项条件决定 `mvo_ledoit_wolf` 行执行的是优化算法还是其自身回退逻辑；在 2026-09-24 之前，二者均无处可见。观测数下限为 `max(top_k, lookback // 2)`，而 `top_k` 表示横截面宽度；若配置规格未提供该值，`_apply_allocation` 会默认使用整个交易总体的大小。这样一来，`sp500_options` 的观测下限为 268，而回看期仅 63 天；`us_equities_panel` 的观测下限为 3,113，而回看期为 126 天。任何窗口都无法达到该下限，因此每次再平衡都会在 MVO 标签下返回等权结果，但注册表行中没有任何标记说明这一点。
"""

import logging

import numpy as np
import polars as pl

from case_studies.utils.allocation import compute_mvo_weights

DAYS = 200
SYMBOLS = [f"S{i:02d}" for i in range(6)]


def _panel(n_days: int = DAYS, symbols: list[str] | None = None) -> pl.DataFrame:
    symbols = symbols or SYMBOLS
    rng = np.random.default_rng(7)
    dates = pl.date_range(
        pl.date(2020, 1, 1), pl.date(2020, 1, 1) + pl.duration(days=n_days - 1), eager=True
    )
    rows = []
    for j, sym in enumerate(symbols):
        price = 100.0 * np.cumprod(1.0 + rng.normal(0.0004 * (j + 1), 0.01, n_days))
        rows.append(pl.DataFrame({"timestamp": dates, "symbol": sym, "close": price}))
    return pl.concat(rows).cast({"timestamp": pl.Datetime("us")})


def _predictions(prices: pl.DataFrame) -> pl.DataFrame:
    rng = np.random.default_rng(11)
    return prices.select("timestamp", "symbol").with_columns(
        y_score=pl.Series(rng.normal(size=prices.height))
    )


def _is_equal_weight(weights: pl.DataFrame) -> pl.DataFrame:
    return weights.group_by("timestamp").agg(
        flat=(pl.col("weight").max() - pl.col("weight").min()).abs() < 1e-12
    )


def test_a_universe_wider_than_the_lookback_still_optimizes():
    """导致 sp500_options 每次再平衡都采用等权重的情况。

    `top_k` 以总体规模传入，远大于回看窗口所能提供的观测数。下限表示观测数，因此不能随调用方声明的横截面宽度增大。
    """
    prices = _panel()
    weights = compute_mvo_weights(
        _predictions(prices), prices, top_k=268, lookback=63, max_weight=1.0
    )
    assert weights.height > 0
    flat = _is_equal_weight(weights)
    assert not flat["flat"].all(), "every rebalance fell back to equal weight"


def test_the_floor_still_refuses_fewer_observations_than_the_cross_section():
    """负向对照，而且必须触发观测数下限，而非上方的门控条件。

    窗口长度足以通过 `height < lookback // 2` 检查，但完整行数仍少于横截面宽度：40 个标的对应 63 天回看期，而窗口行中存在缺口。此时估计涉及的资产数量超过观测数量，这正是设置下限要处理的情况。
    """
    symbols = [f"W{i:02d}" for i in range(40)]
    prices = _panel(n_days=120, symbols=symbols)
    # 在大多数日期中为一个标的制造缺口，因此逐行删除 NaN 后，完整观测数会少于列数。
    gapped = prices.with_columns(
        close=pl.when((pl.col("symbol") == symbols[0]) & (pl.col("timestamp").dt.day() % 3 != 0))
        .then(None)
        .otherwise(pl.col("close"))
    )
    weights = compute_mvo_weights(
        _predictions(gapped), gapped, top_k=40, lookback=63, max_weight=1.0
    )
    flat = _is_equal_weight(weights)
    assert flat["flat"].all(), (
        "40 columns with fewer than 40 complete rows is not an estimable covariance"
    )


def test_a_mostly_degenerate_run_says_so(caplog):
    """配置器退化为自身回退逻辑后，读取结果看起来与正常运行完全相同。"""
    prices = _panel(n_days=20)
    with caplog.at_level(logging.WARNING, logger="case_studies.utils.allocation"):
        compute_mvo_weights(_predictions(prices), prices, top_k=6, lookback=126, max_weight=1.0)
    assert any("returned equal weight on" in r.message for r in caplog.records)


def test_a_healthy_run_is_quiet(caplog):
    """同一控制的另一侧：优化器正常执行时不应发出警告。"""
    prices = _panel()
    with caplog.at_level(logging.WARNING, logger="case_studies.utils.allocation"):
        compute_mvo_weights(_predictions(prices), prices, top_k=6, lookback=63, max_weight=1.0)
    assert not [r for r in caplog.records if "returned equal weight on" in r.message]
