"""`90_ic_diagnostic` 用于衡量各个特征的每日 IC 序列。

此逻辑从 notebook 中提取，使 IC 序列变空的两种情况可以直接测试。这两种情况需要不同的处理方式，
但结果中无法直接看出区别：`cross_sectional_ic_series` 会在两种情况下都为 `ic` 写入空值——一种是某日有效观测
少于 `min_obs`，另一种是某日观测数足够，但所有预测值或所有收益值都相同。删除空值会把这两种情况合并成同一个空数据帧。
"""

from __future__ import annotations

import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series


def daily_ic(
    panel: pl.DataFrame,
    *,
    pred_col: str,
    ret_col: str,
    min_symbols_per_date: int,
    described_as: str,
) -> pl.DataFrame:
    """返回已评分的每日 IC 序列；若为空，则拒绝并指出导致序列为空的两种原因中的哪一种。

    若将未定义的相关性归因于样本广度不足，就会让读者扩大一个本已足够宽的面板，之后面板仍会因无人检查的原因而
    保持错误。`n_obs` 能区分这两种情况，因此此处报告实际发生的原因。
    """
    series = cross_sectional_ic_series(
        panel,
        panel,
        pred_col=pred_col,
        ret_col=ret_col,
        date_col="timestamp",
        entity_col="symbol",
        min_obs=min_symbols_per_date,
    )
    scored = series.drop_nulls("ic")
    if scored.height:
        return scored
    wide_enough = series.filter(pl.col("n_obs") >= min_symbols_per_date).height
    if not wide_enough:
        raise RuntimeError(
            f"no date in the validation panel carries {min_symbols_per_date} names, so "
            f"{described_as} has no daily IC series to average; the panel spans "
            f"{panel['symbol'].n_unique()} names across {series.height} dates in total"
        )
    raise RuntimeError(
        f"{wide_enough} of {series.height} dates carry {min_symbols_per_date} names, so "
        f"breadth is not the problem: the rank correlation for {described_as} is undefined on "
        "every one of them, which is what a feature or a target that is constant within the "
        "date produces"
    )


def lagged_by_sessions(
    panel: pl.DataFrame, column: str, lag: int, *, alias: str, sessions: pl.Series
) -> pl.DataFrame:
    """返回 ``panel``，其中 ``alias`` 保存每个标的在 ``sessions`` 列表上恰好早 ``lag`` 个交易时段的 ``column`` 值。

    ``sessions`` 是市场交易时段列表。数值通过连接该列表上恰好早 ``lag`` 项的日期行获得；若某标的在该时段没有报价，
    则返回空值，而不是该标的最近一次有值的行。期权面板中每个标的的数据都较稀疏，若按行偏移，回溯的交易时段数就会
    未知。
    """
    number = sessions.sort().unique(maintain_order=True).to_frame("timestamp").with_row_index("_n")
    numbered = panel.join(number, on="timestamp", how="left")
    if numbered["_n"].null_count():
        raise ValueError("the panel carries a date that is not on the session list")
    source = numbered.select(
        "symbol", (pl.col("_n") + lag).alias("_n"), pl.col(column).alias(alias)
    )
    return numbered.join(source, on=["symbol", "_n"], how="left", validate="m:1").drop("_n")
