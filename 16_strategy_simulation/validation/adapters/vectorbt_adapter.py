"""用于回测验证的 VectorBT OSS 适配器。

接收预先计算的目标权重，并通过 VectorBT 的 Portfolio.from_orders 使用 size_type='targetpercent' 执行。

VectorBT 按收盘价成交（同柱执行），与 ml4t-backtest 的 SAME_BAR 模式一致。
"""

import pandas as pd
import polars as pl

from validation._library_validation import load_validation_helper
from validation.result import BacktestResult


def run_vectorbt(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float = 1_000_000,
    commission_rate: float = 0.001,
) -> BacktestResult:
    """使用预先计算的目标权重运行 VectorBT OSS。

    VectorBT 按收盘价执行（同柱成交），与 ml4t 的 SAME_BAR 模式一致。

    参数：
        prices：包含 [timestamp, asset, open, high, low, close, volume] 的 Polars DataFrame。
        weights：索引为 DatetimeIndex、列为资产代码、值为权重的 Pandas DataFrame。
        initial_cash：初始资金。
        commission_rate：每笔交易佣金费率，以比例表示。

    返回：
        包含权益曲线、交易记录和指标的 BacktestResult。
    """
    vectorbt_runner = load_validation_helper("vectorbt_runner")
    vbt = vectorbt_runner.load_vectorbt_package("vectorbt")

    close_wide = vectorbt_runner.prices_to_wide(prices)
    close_aligned, weights_aligned = vectorbt_runner.align_weights_to_prices(weights, close_wide)
    portfolio = vectorbt_runner.run_vectorbt_orders(
        vbt=vbt,
        close=close_aligned,
        size=weights_aligned,
        size_type="targetpercent",
        init_cash=initial_cash,
        fees=commission_rate,
        group_by=True,
    )

    equity = vectorbt_runner.get_equity_curve(portfolio)
    trades_df = vectorbt_runner.extract_order_log(portfolio)
    metrics = dict(vectorbt_runner.summarize_order_run(equity, trades_df, initial_cash))

    return BacktestResult(
        framework="vectorbt",
        equity_curve=equity,
        trades=trades_df,
        positions=pd.DataFrame(),
        metrics=metrics,
    )
