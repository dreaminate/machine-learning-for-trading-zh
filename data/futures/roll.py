"""连续期货序列按比例回溯调整所用的换月因子。

连续序列在相邻两行之间从一个合约切换到下一个合约。切换处的回溯调整因子必须比较
同一时刻的两个合约：它们在该时刻的价格比，才反映切换引入的价差。
如果两行在时间上并不相邻，用新合约的首个价格除以旧合约的最后价格，就会混合两个时刻。
若切换跨越周末，因子会吸收整个周末的价格变动，使调整后的序列在持仓者实际获得收益之处显示零收益。

同一时刻的价格对来自同一品种的其他期限：近月合约换月的那个小时，
换入合约通常以次近月合约的身份提供报价。
"""

from __future__ import annotations

import polars as pl

SAME_HOUR_AT_LAST_OLD_BAR = "same_hour_at_last_old_bar"
SAME_HOUR_AT_FIRST_NEW_BAR = "same_hour_at_first_new_bar"
DIFFERENT_TIMES = "different_times"


def roll_factors(hourly: pl.DataFrame) -> pl.DataFrame:
    """对每个 (product, tenor) 序列的每次合约切换返回一行。

    ``hourly`` 保存连续小时 K 线，含 ``product``、``tenor``、``timestamp``、
    ``instrument_id``、``open`` 和 ``close``。
    某行的 ``instrument_id`` 与该序列上一行不同时，即发生切换；
    结果中的 ``timestamp`` 取该行的时间戳，也是 ``ratio`` 的应用边界：此前的 K 线都乘以这个比值。

    比值为同一小时的新合约收盘价除以旧合约收盘价，价格可以取自该品种的任一期限：

    - 若新合约在旧合约于序列中的最后一根 K 线时也有交易，使用该时刻的价格；
      此时跨越切换点的收益属于新合约；
    - 否则，若旧合约在新合约的第一根 K 线时仍有交易，使用该时刻的价格；
      此时跨越切换点的收益属于旧合约；
    - 否则，``hourly`` 中没有同一小时的价格对，比值回退为新合约首个开盘价除以旧合约最后收盘价，
      ``basis`` 设为 ``"different_times"``，``gap_hours`` 表示两个价格之间的时间间隔。
    """
    series = hourly.sort("product", "tenor", "timestamp").with_columns(
        pl.col("instrument_id").shift(1).over("product", "tenor").alias("old_instrument_id"),
        pl.col("timestamp").shift(1).over("product", "tenor").alias("old_timestamp"),
        pl.col("close").shift(1).over("product", "tenor").alias("old_close"),
    )
    switches = series.filter(
        pl.col("old_instrument_id").is_not_null()
        & (pl.col("instrument_id") != pl.col("old_instrument_id"))
    ).select(
        "product",
        "tenor",
        "timestamp",
        "old_timestamp",
        "old_instrument_id",
        pl.col("instrument_id").alias("new_instrument_id"),
        "old_close",
        pl.col("open").alias("new_open"),
        pl.col("close").alias("new_close"),
    )

    quotes = hourly.select("product", "instrument_id", "timestamp", "close").unique(
        ["product", "instrument_id", "timestamp"], keep="first"
    )
    new_at_old = quotes.rename(
        {
            "instrument_id": "new_instrument_id",
            "timestamp": "old_timestamp",
            "close": "new_close_at_old",
        }
    )
    old_at_new = quotes.rename({"instrument_id": "old_instrument_id", "close": "old_close_at_new"})
    switches = switches.join(
        new_at_old, on=["product", "new_instrument_id", "old_timestamp"], how="left"
    ).join(old_at_new, on=["product", "old_instrument_id", "timestamp"], how="left")

    at_old = pl.col("new_close_at_old").is_not_null()
    at_new = pl.col("old_close_at_new").is_not_null()
    return switches.with_columns(
        pl.when(at_old)
        .then(pl.col("new_close_at_old") / pl.col("old_close"))
        .when(at_new)
        .then(pl.col("new_close") / pl.col("old_close_at_new"))
        .otherwise(pl.col("new_open") / pl.col("old_close"))
        .alias("ratio"),
        pl.when(at_old)
        .then(pl.col("old_timestamp"))
        .when(at_new)
        .then(pl.col("timestamp"))
        .otherwise(None)
        .alias("pair_timestamp"),
        pl.when(at_old)
        .then(pl.lit(SAME_HOUR_AT_LAST_OLD_BAR))
        .when(at_new)
        .then(pl.lit(SAME_HOUR_AT_FIRST_NEW_BAR))
        .otherwise(pl.lit(DIFFERENT_TIMES))
        .alias("basis"),
        ((pl.col("timestamp") - pl.col("old_timestamp")).dt.total_minutes() / 60).alias(
            "gap_hours"
        ),
    ).select(
        "product",
        "tenor",
        "timestamp",
        "old_instrument_id",
        "new_instrument_id",
        "pair_timestamp",
        "ratio",
        "basis",
        "gap_hours",
    )
