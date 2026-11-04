"""所有框架适配器共用的标准化回测结果格式。"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class BacktestResult:
    """任意回测框架返回的标准化结果。"""

    framework: str
    equity_curve: pd.Series  # DatetimeIndex -> 组合价值
    trades: pd.DataFrame  # (timestamp, asset, side, quantity, price, commission)
    positions: pd.DataFrame  # (timestamp, asset, quantity, value) 或为空
    metrics: dict = field(default_factory=dict)

    @property
    def final_value(self) -> float:
        return float(self.equity_curve.iloc[-1])

    @property
    def total_return(self) -> float:
        return float(self.equity_curve.iloc[-1] / self.equity_curve.iloc[0] - 1)

    @property
    def n_trades(self) -> int:
        return len(self.trades)
