"""空的 IC series 可能由两种原因造成，处理方式也应不同。

对于有效观测少于 `min_obs` 的日期，以及观测足够但所有预测值或所有收益都并列的日期，`cross_sectional_ic_series` 都会写入 null `ic`。
删除空值会让两种情况都变成空 frame。若实际发生的是第二种却报告第一种，就会让读者去扩宽一个本来已经足够宽的 panel，而真正原因则无人排查。

`90_ic_diagnostic` 中两个 IC 调用点都会进入此函数。它们过去行为不一致：一个会在 series 为空时抛出明确原因，另一个却直接把它传给
`compute_ic_uncertainty`。
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from case_studies.sp500_options._ic_diagnostics import daily_ic

MIN_SYMBOLS = 10


def _panel(n_dates: int, n_symbols: int, *, constant_score: bool = False) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = n_dates * n_symbols
    return pl.DataFrame(
        {
            "timestamp": np.repeat(
                np.array(
                    [np.datetime64("2024-01-01") + np.timedelta64(d, "D") for d in range(n_dates)]
                ),
                n_symbols,
            ),
            "symbol": [f"S{i:02d}" for i in range(n_symbols)] * n_dates,
            "y_score": np.zeros(rows) if constant_score else rng.normal(size=rows),
            "y_true": rng.normal(size=rows),
        }
    )


def _daily_ic(panel: pl.DataFrame) -> pl.DataFrame:
    return daily_ic(
        panel,
        pred_col="y_score",
        ret_col="y_true",
        min_symbols_per_date=MIN_SYMBOLS,
        described_as="the test panel",
    )


def test_a_wide_enough_panel_returns_one_row_per_scored_date() -> None:
    scored = _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS + 2))

    assert scored.height == 6
    assert scored["ic"].null_count() == 0


def test_a_narrow_panel_is_reported_as_breadth() -> None:
    with pytest.raises(RuntimeError, match=r"no date in the validation panel carries 10 names"):
        _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS - 2))


def test_a_wide_panel_with_a_constant_feature_is_not_reported_as_breadth() -> None:
    """本文件要防止的回归。

    每个日期都包含 12 个名称，因此问题不在横截面宽度；该 feature 在每个日期内都是常数，所以秩相关的分母为零。旧提示指出的下限和
    panel symbol 数量都没有问题。
    """
    with pytest.raises(RuntimeError) as raised:
        _daily_ic(_panel(n_dates=6, n_symbols=MIN_SYMBOLS + 2, constant_score=True))

    message = str(raised.value)
    assert "breadth is not the problem" in message
    assert "6 of 6 dates carry 10 names" in message
    assert "no date in the validation panel carries" not in message


def test_a_mixed_panel_scores_the_dates_that_qualify() -> None:
    """多个宽日期中出现一个窄日期时，应丢弃该日期，而非因此报错。"""
    wide = _panel(n_dates=3, n_symbols=MIN_SYMBOLS + 2)
    narrow = _panel(n_dates=1, n_symbols=MIN_SYMBOLS - 2).with_columns(
        pl.col("timestamp") + pl.duration(days=100)
    )

    scored = _daily_ic(pl.concat([wide, narrow]))

    assert scored.height == 3
