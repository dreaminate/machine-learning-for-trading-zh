"""遵守证券身份边界的 S&P 500 时点价格。

``load_sp500_daily_bars`` 返回实际收盘价以及累计价格因子 ``adj_factor``。``close * adj_factor``
得到的序列中，拆股、反向拆股或现金股息不再表现为价格变动；``sp500_equity_option_analytics/02_labels``
中的所有标签都基于该序列构建。

交易所将股票代码重新分配给另一只证券时，价格因子会从 1.0 重新开始。因此，跨越这一边界的序列
会出现跳变；这既不是价格变动，也不是当前持有证券的公司行动。两个使用这些 bar 的消费者都需
要这个边界，但需要的形式不同：收益序列可以将边界处留空，回测价格面板则不能。本模块提供这
两种形式，使边界规则只定义一次。
"""

from __future__ import annotations

import polars as pl

PRICE_COLS = ("open", "high", "low", "close")


def validate_reconciled_returns(frame: pl.DataFrame) -> None:
    """若收益跨越证券身份边界，则报错。

    若某行的 ``sec_id`` 与同一股票代码上一行不同，``identity_boundary`` 就会将其标记；而
    ``clean_log_return`` 则在 ``(symbol, sec_id)`` 内计算差分。如果一只证券在另一只证券使用过
    该代码后重新获得此代码，这两项标记就会不一致：重新出现的第一行收益会与它此前最后一行相
    比，中间跨过了另一只证券使用该代码的期间。本函数会拒绝这种情况。
    """
    required = {"sec_id", "clean_log_return", "identity_boundary"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Reconciled returns missing columns: {sorted(missing)}")
    if frame.filter(pl.col("identity_boundary") & pl.col("clean_log_return").is_not_null()).height:
        raise ValueError("A return crosses a security identity boundary")


def _validated(prices: pl.DataFrame) -> pl.DataFrame:
    """检查两种输出形式都依赖的 bar 列，并标记每个证券身份边界。"""
    required = {"timestamp", "symbol", "sec_id", "close", "adj_factor"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Underlying bars missing columns: {sorted(missing)}")
    if prices.select(pl.struct("timestamp", "symbol").is_duplicated().any()).item():
        raise ValueError("Underlying bars contain duplicate timestamp-symbol keys")
    if prices["sec_id"].null_count():
        raise ValueError("Underlying bars contain null sec_id values")
    invalid_levels = prices.filter(
        ((pl.col("close").is_not_null()) & (pl.col("close") <= 0))
        | ((pl.col("adj_factor").is_not_null()) & (pl.col("adj_factor") <= 0))
    )
    if not invalid_levels.is_empty():
        raise ValueError(
            f"Underlying bars contain nonpositive price/factor rows: {invalid_levels.height}"
        )
    return prices.sort(["symbol", "timestamp"]).with_columns(
        (pl.col("close") * pl.col("adj_factor")).alias("adjusted_close"),
        (
            pl.col("sec_id").shift(1).over("symbol").is_not_null()
            & (pl.col("sec_id") != pl.col("sec_id").shift(1).over("symbol"))
        ).alias("identity_boundary"),
    )


def reconcile_underlying_log_returns(prices: pl.DataFrame) -> pl.DataFrame:
    """在稳定的 ``sec_id`` 分段内计算复权日对数收益。"""
    frame = _validated(prices).with_columns(
        pl.col("adjusted_close").log().diff().over(["symbol", "sec_id"]).alias("clean_log_return")
    )
    validate_reconciled_returns(frame)
    return frame


def adjustment_scale(bars: pl.DataFrame) -> pl.DataFrame:
    """返回用于对实际报价进行前复权的 ``(symbol, timestamp)`` 乘数。

    该乘数包含两项调整。``adj_factor`` 用于消除公司行动的影响。然后，将股票代码首个
    ``sec_id`` 分段之后的每个分段重新缩放，使其水平与前一分段的收盘水平衔接。这样，两只证券
    各自的收益仍保留，而代码重新分配时的收益为零，不会出现价格因子从 1.0 重新开始所造成的跳变。
    这与 ``cme_futures`` 对合约展期的处理相同，只是此处用于股票代码重新分配。回测数据源读取
    的是价格水平，因此与 :func:`reconcile_underlying_log_returns` 不同，它无法将边界处的收益
    留空来表示该收益不存在。

    最后，将序列锚定到每个股票代码 **最后一行** 的实际收盘价，使其成为前复权价格，而不是指数。
    这个价格水平不是表面细节：本案例按固定现金预算配置整股仓位；若采用因子自身的价格尺度，
    AAPL 约为 4000，而不是约 130，整数股数的舍入就会造成实质性的配置误差。

    **传入完整的 bar 历史。** 这两项调整都依赖某个股票代码的所有分段，以及哪一行是最后一行。
    因此，根据日期筛选后的数据帧计算出的缩放系数会同时取决于时间窗口和交易时段，导致两个窗
    口对同一天得到不同结果。这不是假设情形：留出集流程会拼接验证集和留出集的数据，以便滚动
    波动率配置器获得预热数据；若缩放系数取决于窗口，拼接处就会产生虚构收益。GE 的差异达到
    8 倍，因为 GE 的 1-for-8 反向拆股发生在留出年份内。
    """
    frame = _validated(bars).with_columns(
        pl.col("identity_boundary").cum_sum().over("symbol").alias("_seg")
    )
    splice = (
        frame.group_by("symbol", "_seg")
        .agg(
            pl.col("adjusted_close").first().alias("_open"),
            pl.col("adjusted_close").last().alias("_close"),
        )
        .sort("symbol", "_seg")
        .with_columns((pl.col("_close").shift(1) / pl.col("_open")).over("symbol").alias("_step"))
    )
    # 空值 `_step` 属于股票代码的首个分段，因为没有前一段可供衔接。其他位置出现空值，表示空收盘价
    # 进入了比值计算；`_validated` 允许此类空值。若填补该值，就会静默跳过这次衔接，并将错误偏移
    # 传播到之后的所有分段，最终只会在 P&L 中显现。
    unspliceable = splice.filter((pl.col("_seg") > 0) & pl.col("_step").is_null())
    if not unspliceable.is_empty():
        raise ValueError(
            "cannot splice a security identity boundary whose adjusted close is null: "
            f"{unspliceable.select('symbol', '_seg').rows()}"
        )
    splice = (
        splice.with_columns(pl.col("_step").fill_null(1.0))
        .with_columns(pl.col("_step").cum_prod().over("symbol").alias("_splice"))
        .select("symbol", "_seg", "_splice")
    )
    return (
        frame.join(splice, on=["symbol", "_seg"], how="inner")
        .with_columns((pl.col("adj_factor") * pl.col("_splice")).alias("price_scale"))
        .with_columns(
            (
                pl.col("price_scale")
                / pl.col("price_scale").last().over("symbol", order_by="timestamp")
            ).alias("price_scale")
        )
        .select("symbol", "timestamp", "price_scale")
    )


def continuous_adjusted_panel(
    prices: pl.DataFrame,
    *,
    scale: pl.DataFrame,
    price_cols: tuple[str, ...] = PRICE_COLS,
    volume_col: str | None = "volume",
) -> pl.DataFrame:
    """将完整历史计算的 :func:`adjustment_scale` 应用于可能只包含其中一个时间窗口的面板。

    将缩放系数作为独立参数传入，才能使结果仅取决于 ``(symbol, timestamp)``：调用方先基于完整
    序列计算一次缩放系数，此后该序列的每个窗口在其包含的所有日期上都会得到一致结果。

    ``volume_col`` 会除以与该行价格相乘的同一因子，因此 ``price * volume`` 保持实际记录的美元
    成交额不变。请注意，股票 **数量** 会随价格水平变化，因此在此面板上按每股费率计算的成本会
    按复权后的股数计费，不能与实盘的每股佣金直接比较。
    """
    columns = [column for column in price_cols if column in prices.columns]
    if "close" not in columns:
        raise ValueError("the adjusted panel requires a close column")
    if "price_scale" in prices.columns:
        raise ValueError("the panel already carries a price_scale column")

    frame = prices.join(scale, on=["symbol", "timestamp"], how="left")
    unscaled = frame.filter(pl.col("price_scale").is_null())
    if not unscaled.is_empty():
        raise ValueError(
            "the adjustment scale does not cover every panel row; it must be resolved "
            f"over the complete bar history. First uncovered: {unscaled.head(3).rows()}"
        )
    volume = (
        [(pl.col(volume_col) / pl.col("price_scale")).alias(volume_col)]
        if _has(frame, volume_col)
        else []
    )
    return frame.with_columns(
        [(pl.col(column) * pl.col("price_scale")).alias(column) for column in columns] + volume
    ).drop("price_scale")


def _has(frame: pl.DataFrame, column: str | None) -> bool:
    return bool(column) and column in frame.columns
