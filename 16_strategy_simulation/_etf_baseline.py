"""本章各项经济性诊断共用的 ETF 动量基准。

`01_backtest_first_principles` 从头构建了一个规则固定的 ETF 动量策略，并逐步进行说明。后续诊断 notebook 也需要使用同一策略，但无需重复介绍，因此本模块集中保存投资范围、信号、权重规则、模拟器和指标集合。

此处的模拟器是从 `01_backtest_first_principles` 推导出的版本，采用移植而非重新实现的方式。订单在下一交易时段开盘时定规模；先卖出再买入，以便卖出所得可用于购买；购买规模会按可用现金缩减；权益则按收盘价估值。使用该模拟器运行基准，可复现该 notebook 的数值；这一点由 `tests/test_etf_baseline_parity.py` 断言验证，而非仅在此声称。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import polars as pl
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio

from data import load_etfs, load_macro

ETF_UNIVERSE: list[str] = ["SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD", "VNQ", "DBC"]
DEFAULT_START: str = "2010-01-01"
DEFAULT_END: str = "2024-01-01"
DEFAULT_LOOKBACK: int = 126  # 六个月的交易日
DEFAULT_TOP_N: int = 3
DEFAULT_REGIME_THRESHOLD: float = 0.005  # 10年期减2年期收益率曲线斜率（小数）
DEFAULT_FEES: float = 0.0005  # 每个交易腿5个基点
INITIAL_CASH: float = 100_000.0


@dataclass
class Panel:
    """ETF 投资范围内按日对齐的开盘价、收盘价和10年期减2年期收益率曲线斜率。"""

    prices: pd.DataFrame
    opens: pd.DataFrame
    yc_slope: pd.Series

    @property
    def regime_risk_on(self) -> pd.Series:
        """以0.5%为阈值的风险偏好指标，与 prices.index 对齐。"""
        return (self.yc_slope > DEFAULT_REGIME_THRESHOLD).astype(int)


def load_panel(start: str = DEFAULT_START, end: str = DEFAULT_END) -> Panel:
    """加载 ETF 投资范围内的开盘价、收盘价，以及对齐的收益率曲线斜率。

    两种价格都需要：收盘价用于生成信号和对账户估值；开盘价用于订单成交。由同一个数据框加载可使两者使用共同的日期索引。
    """
    etf_pl = load_etfs().filter(
        pl.col("symbol").is_in(ETF_UNIVERSE)
        & (pl.col("timestamp") >= pl.lit(start).str.to_date())
        & (pl.col("timestamp") <= pl.lit(end).str.to_date())
    )

    def _pivot(field: str) -> pd.DataFrame:
        return (
            etf_pl.pivot(on="symbol", index="timestamp", values=field)
            .sort("timestamp")
            .to_pandas()
            .set_index("timestamp")
        )

    prices = _pivot("close")
    opens = _pivot("open")
    available = [s for s in ETF_UNIVERSE if s in prices.columns]
    prices = prices[available].ffill()
    opens = opens[available].ffill()
    common = prices.dropna().index.intersection(opens.dropna().index)
    prices, opens = prices.loc[common], opens.loc[common]

    macro = load_macro()
    yc_pl = macro.select(
        [pl.col("timestamp"), (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope")]
    ).drop_nulls()
    yc = yc_pl.to_pandas().set_index("timestamp")["slope"]
    yc_aligned = yc.reindex(prices.index, method="ffill")
    return Panel(prices=prices, opens=opens, yc_slope=yc_aligned)


def momentum_score(prices: pd.DataFrame, lookback: int = DEFAULT_LOOKBACK) -> pd.DataFrame:
    """计算六个月累计收益与六个月年化已实现波动率之比。"""
    cum_ret = prices.pct_change(lookback)
    vol = prices.pct_change().rolling(lookback).std() * np.sqrt(252)
    return cum_ret / vol


def monthly_rebalance_dates(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """返回 `prices` 中每个日历月的最后一个交易日，信号在该日生成。"""
    return prices.index[~prices.index.to_period("M").duplicated(keep="last")]


def fill_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """月末信号实际成交的交易时段：每个日历月末之后的下一个交易日。

    此外还包括样本的第一个交易时段，此时账户从现金开始建仓。这是 `01_backtest_first_principles` 使用的再平衡计划；无论目标权重是否变化，计划都会触发：再平衡之间持仓会随价格漂移，因此恢复到固定目标仍然需要交易。
    """
    month_end = ~index.to_period("M").duplicated(keep="last")
    return index[np.r_[True, month_end[:-1]]]


def momentum_weights(
    panel: Panel,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    top_n: int = DEFAULT_TOP_N,
    regime_threshold: float = DEFAULT_REGIME_THRESHOLD,
    defensive: Sequence[tuple[str, float]] = (("AGG", 0.60), ("TLT", 0.40)),
) -> pd.DataFrame:
    """NB01 §16.4 基准：选择风险调整后动量排名前 N 的资产；收益率曲线趋平时转为防御配置。"""
    prices = panel.prices
    regime = (panel.yc_slope > regime_threshold).astype(int)
    rank = momentum_score(prices, lookback).rank(axis=1, ascending=False)

    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebalance_dates = monthly_rebalance_dates(prices)
    first_valid = rank.dropna(how="all").index[0]

    weights.iloc[0, :] = 0.0
    for sym, w in defensive:
        weights.iloc[0, weights.columns.get_loc(sym)] = w

    for d in rebalance_dates:
        weights.loc[d, :] = 0.0
        if d < first_valid or d not in rank.index or regime.loc[d] == 0:
            for sym, w in defensive:
                weights.loc[d, sym] = w
            continue
        ranks = rank.loc[d]
        top = ranks[ranks <= top_n].index.tolist()
        if top:
            w = 1.0 / len(top)
            for sym in top:
                weights.loc[d, sym] = w
    weights = weights.ffill()
    # 将目标权重向后移动一根柱，使月末收盘信号在下一个交易日开盘时*执行*——对于这些月末再平衡日期，也就是次月的第一个交易日（§16.2 规定收盘信号在下一开盘执行；若当根柱成交就会产生前视偏差）。
    weights = weights.shift(1)
    weights.iloc[0, :] = 0.0
    for sym, w in defensive:
        weights.iloc[0, weights.columns.get_loc(sym)] = w
    return weights.ffill()


def equal_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """在整个投资范围内等权配置，并按月再平衡。"""
    n = prices.shape[1]
    return pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)


def inverse_vol_weights(prices: pd.DataFrame, lookback: int = DEFAULT_LOOKBACK) -> pd.DataFrame:
    """在整个投资范围内按过去波动率倒数配置，并按月再平衡。

    与 ``momentum_weights`` 一样，信号在每个月末收盘时读取，返回的权重向后移动一个交易时段，以便在下一个开盘时执行。
    """
    vol = prices.pct_change().rolling(lookback).std() * np.sqrt(252)
    inv_vol = 1.0 / vol.replace(0, np.nan)
    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    rebalance_dates = monthly_rebalance_dates(prices)
    first_valid = inv_vol.dropna(how="all").index[0]
    weights.iloc[0, :] = 1.0 / prices.shape[1]
    for d in rebalance_dates:
        if d < first_valid:
            weights.loc[d, :] = 1.0 / prices.shape[1]
            continue
        row = inv_vol.loc[d]
        s = row.sum()
        weights.loc[d, :] = (row / s).fillna(0.0) if s > 0 else 1.0 / prices.shape[1]
    weights = weights.ffill().shift(1)
    weights.iloc[0, :] = 1.0 / prices.shape[1]
    return weights.ffill()


def static_60_40(prices: pd.DataFrame, equity: str = "SPY", bond: str = "AGG") -> pd.DataFrame:
    """保持固定的股债配置比例，并在每个再平衡时段恢复到目标权重。"""
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    weights[equity] = 0.60
    weights[bond] = 0.40
    return weights


@dataclass
class SimResult:
    equity: pd.Series
    returns: pd.Series
    trades_dollar: pd.Series  # 每个交易时段的交易金额，买卖两腿合计
    holdings_value: pd.DataFrame  # 每根柱上各资产的金额（成交后）


def simulate(
    panel: Panel,
    weights: pd.DataFrame,
    *,
    initial_cash: float = INITIAL_CASH,
    fees: float = DEFAULT_FEES,
    rebalance_dates: pd.DatetimeIndex | None = None,
) -> SimResult:
    """在开盘时执行可下单的目标权重，并按收盘价对账户估值。

    这是从 `01_backtest_first_principles` 推导出的模拟器，关键在于事件发生的顺序。再平衡时段以该时段开盘价计算组合价值；先成交卖单，扣除费用后的收入转为可用现金；如果买入所需现金超过可用金额，就按比例缩减买入规模。权益按收盘价估值。

    `weights` 必须已经可执行：第 *t* 行是账户在第 *t* 个时段开盘时要调整至的目标权重，因此它最迟必须在第 *t-1* 个时段收盘时生成。本模块中的每个权重构造函数都按此格式返回。

    默认再平衡日期为 `fill_dates`：每个月末之后的下一个交易时段，以及样本的第一个交易时段。传入显式索引即可覆盖默认值。
    """
    closes, opens = panel.prices, panel.opens
    index = closes.index
    if rebalance_dates is None:
        rebalance_dates = fill_dates(index)
    scheduled = set(rebalance_dates)

    equity = np.zeros(len(index))
    traded = np.zeros(len(index))
    holdings_value = pd.DataFrame(0.0, index=index, columns=closes.columns)
    holdings = pd.Series(0.0, index=closes.columns)
    cash = initial_cash

    for i, day in enumerate(index):
        if day in scheduled:
            open_px = opens.loc[day]
            open_values = holdings * open_px
            target_values = weights.loc[day] * (cash + open_values.sum())

            sells = (open_values - target_values).clip(lower=0.0)
            holdings -= sells / open_px
            cash += sells.sum() * (1 - fees)

            requested = (target_values - holdings * open_px).clip(lower=0.0)
            required = requested.sum() * (1 + fees)
            scale = min(1.0, cash / required) if required > 0 else 0.0
            buys = requested * scale
            holdings += buys / open_px
            cash -= buys.sum() * (1 + fees)
            traded[i] = float(sells.sum() + buys.sum())

        if cash < -1e-8:
            raise RuntimeError(f"cash went negative on {day:%Y-%m-%d}: {cash}")
        cash = max(cash, 0.0)
        close_values = holdings * closes.loc[day]
        holdings_value.iloc[i, :] = close_values.to_numpy()
        equity[i] = cash + float(close_values.sum())

    equity_series = pd.Series(equity, index=index)
    # 第一个交易时段也有收益：账户在该时段开盘时买入，并在收盘时估值。`pct_change` 无法计算这项收益，因此用初始现金作为基准补入。如果删除该值，收益序列就会比账户本身少一个观测值。
    returns = equity_series.pct_change()
    returns.iloc[0] = equity_series.iloc[0] / initial_cash - 1.0
    return SimResult(
        equity=equity_series,
        returns=returns,
        trades_dollar=pd.Series(traded, index=index),
        holdings_value=holdings_value,
    )


def metrics(result: SimResult, periods_per_year: int = 252) -> dict[str, float]:
    """计算一个模拟账户的增长、风险和风险调整指标。

    Sharpe 和 Sortino 均来自 `ml4t.diagnostic`，`01_backtest_first_principles` 也调用了相同函数，因此三个报告此策略的 notebook 会给出相同统计量。两者的分子都是每期超额收益的均值。此外还会报告复合增长率，但不会用它替换上述指标：算术均值大约比几何均值高出半个方差，因此基于增长率计算的 Sharpe 是另一个更小的数值，只是用了相同的名称。
    """
    returns = result.returns
    equity = result.equity
    total = float(np.prod(1.0 + returns.to_numpy()) - 1.0)
    cagr = float((1 + total) ** (periods_per_year / len(returns)) - 1) if len(returns) else 0.0
    vol = float(returns.std(ddof=1) * np.sqrt(periods_per_year))
    sharpe = float(sharpe_ratio(returns.to_numpy(), periods_per_year=periods_per_year))
    sortino = float(sortino_ratio(returns.to_numpy(), periods_per_year=periods_per_year))
    cum = np.cumprod(1.0 + returns.to_numpy())
    mdd = float(np.min(cum / np.maximum.accumulate(np.r_[1.0, cum])[1:] - 1.0))
    calmar = cagr / abs(mdd) if mdd != 0 else 0.0
    return {
        "total_return": total,
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": mdd,
        "calmar": calmar,
    }


def annualized_turnover(result: SimResult, periods_per_year: int = 252) -> float:
    """每年每单位资金的交易金额，并计入每次再平衡的买卖两腿。"""
    years = len(result.equity) / periods_per_year
    if years <= 0 or result.equity.mean() <= 0:
        return 0.0
    return float(result.trades_dollar.sum() / result.equity.mean() / years)


def break_even_cost_bp(result_zero_cost: SimResult, periods_per_year: int = 252) -> float:
    """能够抵消全部毛增长率的每交易腿成本，以基点表示。

    该值等于增长率除以换手率。它忽略了复利，因此会高于重新模拟策略后使收益真正降至零的成本；`14_cost_sensitivity` 会同时展示两者。
    """
    m = metrics(result_zero_cost, periods_per_year)
    turn = annualized_turnover(result_zero_cost, periods_per_year)
    if turn <= 0:
        return float("inf")
    return float(m["cagr"] / turn * 10_000)


def run_baseline(
    *,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    fees: float = DEFAULT_FEES,
) -> tuple[Panel, pd.DataFrame, SimResult]:
    """便捷函数：加载数据面板、构建 NB01 动量权重并执行模拟。返回这三个结果。"""
    panel = load_panel(start, end)
    weights = momentum_weights(panel)
    result = simulate(panel, weights, fees=fees)
    return panel, weights, result
