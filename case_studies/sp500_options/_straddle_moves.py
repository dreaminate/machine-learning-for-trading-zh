"""按合约和交易时段跟踪跨式组合自身权利金的绝对变动。"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

CONTRACT = ["symbol", "strike", "expiration"]


def straddle_premium_moves(
    chains: pl.LazyFrame,
    entries: pl.DataFrame,
    *,
    horizons: Sequence[int],
) -> pl.DataFrame:
    """计算跨式组合权利金的绝对相对变动，每个入场一行。

    此处有三种容易出错且不易察觉的构造。报价链保留了每份曾在任一时点进入平值区间的合约的完整生命周期，因此，
    若只按到期天数筛选，就会追踪策略在该日期根本不会入场的合约；所以由调用方提供实际选中的合约作为入场记录，
    报价链仅用于向前追踪这些合约。
    每日面板每个交易时段都会重新选择最接近平值的合约，因此对该面板求差会测量切换到新行权价，而非权利金变动；
    这里改为按 ``(symbol, strike, expiration)`` 配对两条腿，并持续跟踪同一份合约。此外，按行偏移计算的是报价次数而
    非交易时段数，因此若某合约有一天没有报价，就会产生时间错位的变动；后续观测会按由报价链自身交易日构建的时段
    索引连接，遇到缺口时就在该期限结果中留下空值，而不是返回错误数值。

    参数
    ----------
    chains
        保留生命周期的期权报价链，每条腿、每个交易时段和每份合约一行，由
        :func:`data.load_sp500_options_straddles_raw` 以延迟方式返回。
    entries
        实际入场的跨式组合，以 ``symbol``、``strike``、``expiration`` 和 ``timestamp`` 为键。忽略额外列。
    horizons
        用于衡量变动的交易时段偏移量。每个偏移量生成一列 ``h<offset>``。

    返回
    -------
    pl.DataFrame
        每次入场一行，包含 ``symbol``、``strike``、``expiration``、``timestamp``、``premium``，以及每个期限对应的
        一列 ``h<offset>``，其值为 ``|premium(t + offset) / premium(t) - 1|``；若该偏移时点的合约没有双边报价，则为空值。
    """
    # 此索引统计报价链有报价的每个交易时段，而非成功配对的每个时段：若从配对后的数据帧构建索引，某日恰好没有合约
    # 成功配对就会从计数中消失，偏移量便会悄然多向前跨一个交易时段。
    sessions = chains.select("timestamp").unique().collect().sort("timestamp").with_row_index("s")
    chain = (
        chains.filter((pl.col("ask") > pl.col("bid")) & (pl.col("bid") > 0))
        .group_by([*CONTRACT, "timestamp"])
        .agg(
            pl.col("call_put").n_unique().alias("n_legs"),
            ((pl.col("ask") + pl.col("bid")) / 2).sum().alias("premium"),
        )
        .filter(pl.col("n_legs") == 2)
        .collect()
        .join(sessions, "timestamp")
    )

    moves = entries.select([*CONTRACT, "timestamp"]).join(
        chain.select([*CONTRACT, "timestamp", "s", "premium"]), on=[*CONTRACT, "timestamp"]
    )
    for horizon in horizons:
        later = chain.select([*CONTRACT, pl.col("s") - horizon, pl.col("premium").alias("later")])
        moves = (
            moves.join(later, on=[*CONTRACT, "s"], how="left")
            .with_columns((pl.col("later") / pl.col("premium") - 1).abs().alias(f"h{horizon}"))
            .drop("later")
        )
    return moves.drop("s")
