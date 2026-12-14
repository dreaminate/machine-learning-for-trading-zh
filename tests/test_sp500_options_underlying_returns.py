"""测试基于证券身份计算 S&P 500 收益。"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from case_studies.sp500_options._underlying_returns import (
    reconcile_underlying_log_returns,
    validate_reconciled_returns,
)
from data import load_sp500_daily_bars
from data.equities import loader

REPO_ROOT = Path(__file__).parent.parent

TRUE_SPLITS = {
    "FAST": (64.28, 31.34, 2.668525, 5.337051),
    "AAPL": (499.23, 129.04, 8.100549, 32.402197),
    "NVDA": (751.19, 186.12, 1.632315, 6.529261),
}
IDENTITY_CHANGES = {
    "DIS": (132.04, 132.47, 1.193281, 1.0),
    "APA": (19.52, 19.50, 1.216634, 1.0),
    "STX": (101.17, 99.56, 1.769281, 1.0),
    "DD": (83.93, 76.10, 1.508851, 0.736900),
    "ARNC": (16.06, 7.30, 0.538575, 1.0),
    "DLPH": (104.30, 56.50, 1.074981, 1.0),
    "IR": (129.04, 32.80, 1.578133, 1.0),
}


def _event_panel() -> pl.DataFrame:
    rows = []
    for index, (symbol, values) in enumerate({**TRUE_SPLITS, **IDENTITY_CHANGES}.items()):
        previous_close, close, previous_factor, factor = values
        security = 10_000 + index
        rows.extend(
            [
                {
                    "timestamp": date(2020, 1, 2),
                    "symbol": symbol,
                    "sec_id": security,
                    "close": previous_close,
                    "adj_factor": previous_factor,
                },
                {
                    "timestamp": date(2020, 1, 3),
                    "symbol": symbol,
                    "sec_id": security + (symbol in IDENTITY_CHANGES) * 1_000,
                    "close": close,
                    "adj_factor": factor,
                },
            ]
        )
    return pl.DataFrame(rows)


def test_true_splits_stay_continuous_and_identity_changes_are_null() -> None:
    events = reconcile_underlying_log_returns(_event_panel()).filter(
        pl.col("timestamp") == pl.date(2020, 1, 3)
    )
    splits = events.filter(pl.col("symbol").is_in(TRUE_SPLITS))
    boundaries = events.filter(pl.col("symbol").is_in(IDENTITY_CHANGES))

    assert splits["clean_log_return"].null_count() == 0
    assert splits["clean_log_return"].abs().max() < 0.04
    assert boundaries["identity_boundary"].all()
    assert boundaries["clean_log_return"].null_count() == len(IDENTITY_CHANGES)


def test_real_same_security_shocks_are_retained() -> None:
    prices = pl.DataFrame(
        {
            "timestamp": [date(2020, 3, 6), date(2020, 3, 9), date(2019, 8, 8), date(2019, 8, 9)],
            "symbol": ["OXY", "OXY", "DXC", "DXC"],
            "sec_id": [40709, 40709, 35237, 35237],
            "close": [26.86, 12.51, 51.65, 35.91],
            "adj_factor": [1.575002, 1.622729, 2.754422, 2.754422],
        }
    )
    returns = reconcile_underlying_log_returns(prices).filter(
        pl.col("clean_log_return").is_not_null()
    )

    assert returns.filter(pl.col("symbol") == "OXY")["clean_log_return"].item() == pytest.approx(
        -0.734257, abs=1e-6
    )
    assert returns.filter(pl.col("symbol") == "DXC")["clean_log_return"].item() == pytest.approx(
        -0.363474, abs=1e-6
    )


def test_future_and_segment_scale_perturbations_preserve_prior_returns() -> None:
    start = date(2020, 1, 1)
    prices = pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(8)],
            "symbol": ["AAPL"] * 8,
            "sec_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "close": [100.0, 101.0, 25.75, 25.50, 130.0, 131.0, 132.0, 133.0],
            "adj_factor": [1.0, 1.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    baseline = reconcile_underlying_log_returns(prices)
    scaled = reconcile_underlying_log_returns(
        prices.with_columns(
            pl.when(pl.col("sec_id") == 2)
            .then(pl.col("close") * 11)
            .otherwise(pl.col("close"))
            .alias("close"),
        )
    )
    future_perturbed = reconcile_underlying_log_returns(
        prices.with_columns(
            pl.when(pl.col("timestamp") > start + timedelta(days=5))
            .then(pl.col("adj_factor") * 7)
            .otherwise(pl.col("adj_factor"))
            .alias("adj_factor"),
        )
    )
    prefix = pl.col("timestamp") <= start + timedelta(days=5)
    columns = ["timestamp", "symbol", "clean_log_return", "identity_boundary"]

    assert (
        baseline.filter(prefix)
        .select(columns)
        .equals(future_perturbed.filter(prefix).select(columns))
    )
    segment_two = scaled.filter(pl.col("sec_id") == 2)["clean_log_return"].drop_nulls()
    assert np.allclose(
        segment_two,
        baseline.filter(pl.col("sec_id") == 2)["clean_log_return"].drop_nulls(),
    )


def test_fails_loudly_on_invalid_input_or_boundary_return() -> None:
    prices = _event_panel()
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_underlying_log_returns(pl.concat([prices, prices.head(1)]))
    with pytest.raises(ValueError, match="nonpositive"):
        reconcile_underlying_log_returns(prices.with_columns(pl.lit(0.0).alias("adj_factor")))

    reconciled = reconcile_underlying_log_returns(prices).with_columns(
        pl.when(pl.col("identity_boundary"))
        .then(pl.lit(0.01))
        .otherwise(pl.col("clean_log_return"))
        .alias("clean_log_return")
    )
    with pytest.raises(ValueError, match="crosses a security identity"):
        validate_reconciled_returns(reconciled)


def test_a_security_returning_to_its_ticker_is_refused() -> None:
    """边界检查是本模块构造的 frame 中可能失败的部分。

    按 ``(symbol, sec_id)`` 做差分时，只有在每个证券仅持有该 ticker 一次的情况下，换手边界才会置空。当第一个证券重新获得该 ticker，
    它的首个收益会与另一个证券任期开始前自身的最后价格比较，因此该行同时包含收益和边界标记。
    """
    start = date(2020, 1, 1)
    prices = pl.DataFrame(
        {
            "timestamp": [start + timedelta(days=i) for i in range(6)],
            "symbol": ["XYZ"] * 6,
            "sec_id": [1, 1, 2, 2, 1, 1],
            "close": [10.0, 10.5, 50.0, 51.0, 12.0, 12.5],
            "adj_factor": [1.0] * 6,
        }
    )
    with pytest.raises(ValueError, match="crosses a security identity"):
        reconcile_underlying_log_returns(prices)


# 已发布日线数据中每个证券身份发生变化的边界，列出其 ticker 和所在交易时段。该文件受版本控制
# （``data/equities/market/sp500/daily_bars.parquet``，经 AlgoSeek 许可再分发），因此此集合由仓库内容确定，
# 不会因运行测试的机器持有的数据不同而变化。
SHIPPED_IDENTITY_BOUNDARIES = {
    ("AON", date(2020, 4, 2)),
    ("APA", date(2021, 3, 2)),
    ("ARNC", date(2020, 4, 6)),
    ("DD", date(2019, 6, 3)),
    ("DIS", date(2019, 6, 3)),
    ("DLPH", date(2017, 12, 5)),
    ("DOW", date(2019, 4, 2)),
    ("FOX", date(2019, 3, 19)),
    ("FOXA", date(2019, 3, 19)),
    ("FTI", date(2017, 1, 17)),
    ("IR", date(2020, 3, 2)),
    ("STX", date(2021, 5, 19)),
    ("ULTA", date(2017, 1, 30)),
    ("XRX", date(2019, 8, 1)),
    ("ZION", date(2018, 10, 1)),
}


def _shipped_daily_bars(monkeypatch: pytest.MonkeyPatch) -> pl.DataFrame:
    """读取仓库自带的 S&P 500 日线数据，不受 ML4T_DATA_PATH 指向位置影响。

    ``_bundled`` 会优先读取 ``ML4T_DATA_PATH`` 下的副本，而非受版本控制的文件；测试数据夹具使用的是缩减版日线文件——29 个 symbol，
    而正式文件有 638 个。因此，同一断言会因环境不同而测量不同总体：正式文件中有 15 个边界，夹具中只有 1 个；在 ``test-unit`` 中，
    由于本测试过去用于获取 symbol 列表的 straddle 数据集不存在，测试还会被跳过。该不变量属于仓库发布的日线数据，因此本测试应读取这些数据。
    """
    monkeypatch.setattr(loader, "ML4T_DATA_PATH", REPO_ROOT / "data")
    return load_sp500_daily_bars()


def test_real_option_universe_nulls_all_identity_boundaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已发布日线数据中的每个身份变更边界都应置空；真实价格冲击不能被置空。

    本测试测量的不是 straddle universe——它过去只用于提供 symbol 筛选条件，按它筛选会使数量取决于机器环境。列出具体边界而非只统计数量，
    才能说明捕获了哪些重新分配；日线文件新增或删除边界时，也能明确指出差异。
    """
    bars = _shipped_daily_bars(monkeypatch)

    reconciled = reconcile_underlying_log_returns(bars)
    boundaries = reconciled.filter(pl.col("identity_boundary"))
    known_splits = reconciled.filter(
        ((pl.col("symbol") == "FAST") & (pl.col("timestamp") == pl.date(2019, 5, 23)))
        | ((pl.col("symbol") == "AAPL") & (pl.col("timestamp") == pl.date(2020, 8, 31)))
        | ((pl.col("symbol") == "NVDA") & (pl.col("timestamp") == pl.date(2021, 7, 20)))
    )
    real_shocks = reconciled.filter(
        ((pl.col("symbol") == "OXY") & (pl.col("timestamp") == pl.date(2020, 3, 9)))
        | ((pl.col("symbol") == "DXC") & (pl.col("timestamp") == pl.date(2019, 8, 9)))
    )

    assert set(boundaries.select(["symbol", "timestamp"]).rows()) == SHIPPED_IDENTITY_BOUNDARIES
    assert boundaries["clean_log_return"].null_count() == boundaries.height
    assert known_splits["clean_log_return"].null_count() == 0
    assert known_splits["clean_log_return"].abs().max() < 0.04
    assert real_shocks["clean_log_return"].null_count() == 0
    assert real_shocks["clean_log_return"].abs().min() > 0.30
