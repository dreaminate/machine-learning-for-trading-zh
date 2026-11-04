"""用于回测验证的 ml4t-backtest 适配器。

接收预先计算的目标权重，并通过 ml4t-backtest 的 Engine 和 TargetWeightExecutor 执行，返回标准化的 BacktestResult。

支持多种模式，以匹配不同框架的行为：
- "backtrader"：整数股、下一根柱开盘成交、佣金余量（与 BT 精确匹配）
- "vectorbt"：小数股、当根柱收盘成交（与 VBT 匹配）
- "lean"：使用案例研究成本假设，采用已验证的 LEAN 执行/账户语义
- "default"：库的默认设置（下一根柱开盘成交、小数股）
"""

import math
from datetime import datetime

import numpy as np
import pandas as pd
import polars as pl
from ml4t.backtest import (
    BacktestConfig,
    DataFeed,
    Engine,
    Strategy,
)
from ml4t.backtest.config import (
    CommissionType,
    ExecutionMode,
    ExecutionPrice,
    FillOrdering,
    ShareType,
    SlippageType,
)
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.backtest.types import OrderSide

from validation._library_validation import load_validation_helper
from validation.result import BacktestResult

# 与 Backtrader 适配器采用相同的佣金余量（避免触发保证金拒单）。
COMMISSION_HEADROOM = 0.998


def _forward_fill_prices(prices: pl.DataFrame) -> tuple[pl.DataFrame, set[tuple]]:
    """对缺失的价格柱进行前向填充，使持有头寸按最近已知收盘价估值。

    某些资产（例如 CME 农产品/牲畜期货）在某些节假日不交易，而其他资产仍会交易。如果没有合成价格柱，引擎会在这些日期回退到 entry_price 对头寸估值，从而造成虚假的权益波动。

    VBT 会在内部通过宽格式矩阵处理这种情况（NaN → 前向填充）。这里通过为缺失的 (timestamp, asset) 组合插入前向填充的价格柱来复现这一行为。

    返回：
        (filled_prices, synthetic_bars)，其中 synthetic_bars 是被前向填充的 (timestamp, asset) 元组集合。策略不应在合成价格柱上交易（VBT 会跳过收盘价为 NaN 的资产）。
    """
    all_timestamps = prices.select("timestamp").unique().sort("timestamp")
    all_assets = prices.select("symbol").unique().sort("symbol")

    # 记录原始的 (timestamp, asset) 组合。
    original = set(zip(prices["timestamp"].to_list(), prices["symbol"].to_list(), strict=False))

    # 构造所有 (timestamp, asset) 组合的完整网格。
    grid = all_timestamps.join(all_assets, how="cross")

    # 将已有价格连接到网格上。
    filled = grid.join(prices, on=["timestamp", "symbol"], how="left")

    # 先按时间戳排序，再在每项资产内部进行前向填充。
    filled = filled.sort(["symbol", "timestamp"]).with_columns(
        pl.col("open").forward_fill().over("symbol"),
        pl.col("high").forward_fill().over("symbol"),
        pl.col("low").forward_fill().over("symbol"),
        pl.col("close").forward_fill().over("symbol"),
        pl.col("volume").forward_fill().over("symbol"),
    )

    # 删除仍为空的行（这些行位于该资产首根价格柱之前）。
    filled = filled.drop_nulls("close")

    # 识别合成价格柱。
    synthetic = (
        set(zip(filled["timestamp"].to_list(), filled["symbol"].to_list(), strict=False)) - original
    )

    return filled, synthetic


def _filter_late_assets(
    prices: pl.DataFrame, weights: pd.DataFrame
) -> tuple[pl.DataFrame, pd.DataFrame]:
    """移除价格数据起始日期晚于首个权重日期的资产。

    Backtrader 的 Cerebro 会将所有数据流对齐到最晚的起始日期。加入起始较晚的资产（例如 XLC 从 2018-06-19 才开始有数据）会推迟整个模拟的开始时间。这里先将其筛掉，以便两个引擎使用相同的资产范围。
    """
    weight_start = pd.Timestamp(weights.index[0])
    asset_starts = prices.group_by("symbol").agg(pl.col("timestamp").min().alias("start"))
    late = asset_starts.filter(pl.col("start") > pl.lit(weight_start)).select("symbol")
    late_set = set(late["symbol"].to_list())

    if late_set:
        prices = prices.filter(~pl.col("symbol").is_in(late_set))
        weights = weights[[c for c in weights.columns if c not in late_set]]

    return prices, weights


def _align_prices_to_weight_window(
    prices: pl.DataFrame, weights: pd.DataFrame
) -> tuple[pl.DataFrame, pd.DataFrame]:
    """将模拟限制在目标权重可执行的时间窗口内。

    案例研究预先计算的权重只应在其自身日期范围内交易。若数据流中保留更早或更晚的价格柱，首次再平衡前就会出现收益为零的预热期；更重要的是，这样下一根柱成交可能发生在最后一个目标日期之后。LEAN 会在最后一个目标日期停止，因此 ml4t 一致性路径也必须如此。
    """
    if weights.empty:
        return prices, weights

    start = pd.Timestamp(weights.index.min()).to_pydatetime()
    end = pd.Timestamp(weights.index.max()).to_pydatetime()
    prices = prices.filter(
        (pl.col("timestamp") >= pl.lit(start)) & (pl.col("timestamp") <= pl.lit(end))
    )
    weights = weights.loc[pd.Timestamp(start) : pd.Timestamp(end)]
    return prices, weights


def _quantize_prices_for_lean(prices: pl.DataFrame) -> pl.DataFrame:
    """匹配 LEAN 日频数据精度。

    LEAN 日频 zip 格式以4位小数的定点整数存储 OHLC 值。如果目标仓位接近整数股阈值，而 ml4t 使用原始高精度 parquet 价格、LEAN 使用量化后的价格，目标数量就可能相差一股。
    """
    return prices.with_columns(
        pl.col("open").round(4),
        pl.col("high").round(4),
        pl.col("low").round(4),
        pl.col("close").round(4),
    )


def _install_synthetic_execution_guard(broker, synthetic_bars: set[tuple]) -> None:
    """阻止排队中的订单在合成的前向填充价格柱上成交。

    LEAN 的前向填充行为会在数据面板稀疏的日期使用陈旧价格进行头寸定规模和估值，但市价单仍会等待下一根真实价格柱。若填充 ml4t 数据流时不添加保护，待执行的下一柱订单就会按合成开盘价成交，这过于激进。
    """
    if not synthetic_bars:
        return

    synthetic_by_ts: dict[datetime, set[str]] = {}
    for ts, asset in synthetic_bars:
        synthetic_by_ts.setdefault(ts, set()).add(asset)

    original_process_orders = broker._process_orders
    cache_names = (
        "_current_prices",
        "_current_opens",
        "_current_highs",
        "_current_lows",
        "_current_closes",
        "_current_volumes",
        "_current_bids",
        "_current_asks",
        "_current_mids",
        "_current_bid_sizes",
        "_current_ask_sizes",
        "_current_signals",
    )

    def guarded_process_orders(*, use_open: bool = False):
        current_time = broker._current_time
        synthetic_assets = synthetic_by_ts.get(current_time, set()) if current_time else set()
        if not synthetic_assets:
            return original_process_orders(use_open=use_open)

        removed: dict[str, dict[str, object]] = {}
        for name in cache_names:
            cache = getattr(broker, name)
            removed[name] = {
                asset: cache.pop(asset) for asset in synthetic_assets if asset in cache
            }

        try:
            return original_process_orders(use_open=use_open)
        finally:
            for name, values in removed.items():
                getattr(broker, name).update(values)

    broker._process_orders = guarded_process_orders


class PrecomputedWeightStrategy(Strategy):
    """按时间戳读取预先计算目标权重的策略。"""

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        executor: TargetWeightExecutor,
    ) -> None:
        self.executor = executor
        self._weights = weights

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp in self._weights:
            self.executor.execute(self._weights[timestamp], data, broker)


class VBTSequentialStrategy(Strategy):
    """匹配 VectorBT 顺序处理订单方式的策略。

    VBT 使用 auto_call_seq=False（默认值）、cash_sharing=True、update_value=False 时：
    1. 只计算一次组合价值（交易前快照，即“冻结价值”）。
    2. 按列顺序处理资产（透视后按字母顺序排列）。
    3. 对每项资产计算：target_shares = (weight * frozen_value) / price。
    4. 计算 delta = target_shares - current_position（此前成交可能已更新当前头寸）。
    5. 通过 broker._process_orders() 立即成交——现金和头寸依次更新，但所有目标数量计算使用的 frozen_value 保持不变。
    6. 受现金余额限制：现金不足时，broker 会拒绝或部分成交（reject=True）。
    """

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        column_order: list[str],
        synthetic_bars: set[tuple] | None = None,
    ) -> None:
        self._weights = weights
        self._column_order = column_order
        self._synthetic_bars = synthetic_bars or set()

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]
        frozen_value = broker.get_account_value()

        for asset in self._column_order:
            weight = target_w.get(asset, 0.0)
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            # 跳过合成（前向填充）价格柱——VBT 会跳过收盘价为 NaN 的资产。
            if (timestamp, asset) in self._synthetic_bars:
                continue

            position = broker.get_position(asset)
            current_shares = position.quantity if position else 0.0

            target_shares = (weight * frozen_value) / price
            delta = target_shares - current_shares

            # 匹配 VBT 的 min_size 筛选条件（默认值为1e-8）。
            if abs(delta) < 1e-8:
                continue

            if delta > 0:
                broker.submit_order(asset, delta, OrderSide.BUY)
            else:
                broker.submit_order(asset, abs(delta), OrderSide.SELL)

            broker._process_orders()


class SequentialWeightStrategy(Strategy):
    """匹配 Backtrader 的 order_target_percent 与 COC 行为的策略。

    按排序后的顺序依次处理资产。每笔订单提交后调用 broker._process_orders() 立即成交，因此下一项资产的目标权重会根据更新后的组合价值计算。这匹配 Backtrader 的 cheat-on-close 行为：循环中的每个 order_target_percent 调用都会在下一次调用之前完成成交。

    使用 BT 的精确股数计算方法：target_shares = int(target_value / price)，然后计算 delta = target_shares - current_shares。这样可以避免先计算 delta_value 再除以价格时产生的舍入差异。
    """

    def __init__(
        self,
        weights: dict[datetime, dict[str, float]],
        min_trade_pct: float = 0.0,
    ) -> None:
        self._weights = weights
        self._min_trade_pct = min_trade_pct

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]

        for asset in sorted(target_w.keys()):
            target_pct = target_w[asset]
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            # 精确匹配 BT 的 order_target_percent：
            # 1. target_value = getvalue() * target_pct
            # 2. current_value = getvalue(datas=[data])（即 position.size * close）
            # 3. 若 target > current：size = int((target - current) // price)
            # 4. 若 target < current：size = int((current - target) // price)
            equity = broker.get_account_value()
            target_value = equity * target_pct

            position = broker.get_position(asset)
            current_shares = position.quantity if position else 0
            current_value = current_shares * price

            if target_value > current_value:
                delta_value = target_value - current_value
                size = int(delta_value // price)
                if size == 0:
                    continue
                broker.submit_order(asset, size, OrderSide.BUY)
            elif target_value < current_value:
                delta_value = current_value - target_value
                size = int(delta_value // price)
                if size == 0:
                    continue
                broker.submit_order(asset, size, OrderSide.SELL)
            else:
                continue

            # 立即处理，以匹配 BT 的 COC 顺序成交行为。
            broker._process_orders()


class LeanWeightStrategy(Strategy):
    """匹配 LEAN 案例研究目标权重协议的策略。

    LEAN 在每个再平衡日期根据冻结的交易前账户价值确定仓位，按整数股取整，并为每项活跃资产提交一笔目标订单。订单随后按配置的引擎语义成交，因此循环期间不应更新定规模基准。
    """

    def __init__(self, weights: dict[datetime, dict[str, float]]) -> None:
        self._weights = weights

    @staticmethod
    def _target_quantity(target_weight: float, equity: float, price: float) -> int:
        raw_qty = (target_weight * equity) / price
        if raw_qty >= 0:
            return int(math.floor(raw_qty + 1e-12))
        return -int(math.floor(abs(raw_qty) + 1e-12))

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp not in self._weights:
            return

        target_w = self._weights[timestamp]
        frozen_value = broker.get_account_value()

        active_assets = set(target_w.keys())
        active_assets.update(broker.positions.keys())

        for asset in sorted(active_assets):
            price = data.get(asset, {}).get("close")
            if not price or price <= 0:
                continue

            target_qty = self._target_quantity(target_w.get(asset, 0.0), frozen_value, price)
            position = broker.get_position(asset)
            current_qty = int(position.quantity) if position else 0
            delta = target_qty - current_qty
            if delta == 0:
                continue

            if delta > 0:
                broker.submit_order(asset, delta, OrderSide.BUY)
            else:
                broker.submit_order(asset, abs(delta), OrderSide.SELL)


def _prepare_weights(
    weights: pd.DataFrame,
    mode: str = "default",
    commission_headroom: float = COMMISSION_HEADROOM,
) -> dict[datetime, dict[str, float]]:
    """将权重 DataFrame 转换为 {datetime: {asset: weight}} 字典。

    对于 backtrader/vectorbt 模式：包含所有资产（即使权重为零），以便某资产从目标组合中移除时，策略能将其平仓。

    对于 default 模式：只包含非零权重。
    """
    result: dict[datetime, dict[str, float]] = {}
    scale = commission_headroom if mode == "backtrader" else 1.0
    all_cols = sorted(weights.columns)

    for ts in weights.index:
        ts_dt = ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts
        row = weights.loc[ts]

        if mode in ("backtrader", "vectorbt"):
            # 包含所有资产（零权重表示卖出/平仓目标）。
            w = {col: float(row[col]) * scale for col in all_cols}
            result[ts_dt] = w
        else:
            # 只包含非零权重；不在目标权重中的头寸会单独平仓。
            w = {col: float(row[col]) * scale for col in all_cols if row[col] > 0}
            if any(v > 0 for v in w.values()):
                result[ts_dt] = w

    return result


def run_ml4t(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float = 1_000_000,
    commission_rate: float = 0.001,
    mode: str = "default",
    same_bar: bool = False,
) -> BacktestResult:
    """使用预先计算的目标权重运行 ml4t-backtest。

    参数：
        prices：包含 [timestamp, asset, open, high, low, close, volume] 的 Polars DataFrame。
        weights：索引为 DatetimeIndex、列为资产代码、值为权重的 Pandas DataFrame。
        initial_cash：初始资金。
        commission_rate：每笔交易佣金费率，以比例表示（例如，0.001 = 10个基点）。
        mode：配置模式：
            - "backtrader"：匹配 Backtrader（整数股、下一根柱开盘成交、佣金余量）。
            - "vectorbt"：匹配 VectorBT（小数股、当根柱收盘成交）。
            - "lean"：复用已验证的 LEAN 执行/账户配置。
            - "default"：库的默认配置。
        same_bar：若为 True，则使用当根柱执行（覆盖预设的成交时序）。在 backtrader 模式下将 same_bar 设为 True 时，可匹配 BT 的 cheat-on-close 行为。

    返回：
        包含权益曲线、交易记录和指标的 BacktestResult。
    """
    if mode == "backtrader":
        # 筛除起始较晚的资产（BT 会将所有数据流对齐至最晚的起始日期）。
        prices, weights = _filter_late_assets(prices, weights)
        return _run_backtrader_mode(prices, weights, initial_cash, commission_rate, same_bar)
    elif mode == "vectorbt":
        # VBT 不会筛除起始较晚的资产——它会使用矩阵中的所有列。
        return _run_vectorbt_mode(prices, weights, initial_cash, commission_rate)
    elif mode == "lean":
        prices, weights = _align_prices_to_weight_window(prices, weights)
        prices = _quantize_prices_for_lean(prices)
        return _run_lean_mode(prices, weights, initial_cash, commission_rate)
    else:
        prices, weights = _filter_late_assets(prices, weights)
        return _run_default_mode(prices, weights, initial_cash, commission_rate, same_bar)


def _run_backtrader_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
    same_bar: bool,
) -> BacktestResult:
    """使用与 Backtrader 兼容的配置运行。

    当 same_bar=True（cheat-on-close）时：使用 SequentialWeightStrategy 逐项处理资产并立即成交，匹配 BT 的 COC 行为，即每个 order_target_percent 订单都会在下一个订单之前成交。

    当 same_bar=False（下一根柱成交）时：使用 backtrader 预设配置的 TargetWeightExecutor。订单先排队，再于下一根柱开盘时成交。
    """
    config = BacktestConfig.from_preset("backtrader")
    config.initial_cash = initial_cash
    config.commission_rate = commission_rate
    # BT 默认无滑点；预设配置包含0.1%滑点，因此在此覆盖以匹配 BT。
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0

    # 按佣金余量缩放权重并排序键值（与 BT 适配器保持一致）。
    weight_dict = _prepare_weights(weights, mode="backtrader")

    if same_bar:
        # 匹配 Backtrader 的 cheat-on-close：逐项处理资产。
        # 每笔订单都立即成交，并更新组合价值供下一项资产使用。
        config.execution_price = ExecutionPrice.CLOSE
        config.execution_mode = ExecutionMode.SAME_BAR

        strategy = SequentialWeightStrategy(weight_dict)
    else:
        # 下一根柱成交模式：使用 TargetWeightExecutor（批量处理）。
        # 整数股、零阈值——BT 依靠整数取整（shares==0 → 不下单）筛除小额交易。
        rebalance_config = RebalanceConfig(
            allow_fractional=False,
            min_trade_value=0.0,
            min_weight_change=0.0,
        )
        executor = TargetWeightExecutor(config=rebalance_config)
        strategy = PrecomputedWeightStrategy(weight_dict, executor)

    feed = DataFeed(prices_df=prices)
    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_vectorbt_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
) -> BacktestResult:
    """使用与 VectorBT 兼容的配置运行。

    匹配 VBT 的精确执行模型：
    - 小数股，当根柱收盘价成交。
    - 按列顺序依次处理（VBT 默认 auto_call_seq=False）。
    - 所有目标计算都使用冻结的交易前组合价值。
    - 受现金余额限制的部分成交（reject_on_insufficient_cash=True）。

    VBT 按列顺序（透视后为字母顺序）处理资产，并逐项计算 target_shares = (weight * frozen_value) / price。每次成交后现金和头寸都会更新，但定规模所用的价值始终保持不变。
    """
    # 前向填充缺失价格柱，使头寸估值与 VBT 的前向填充行为一致。
    # 记录合成价格柱，以便策略跳过它们（VBT 会跳过收盘价为 NaN 的资产）。
    # 注意：此处绕过 ml4t-backtest 的一个缺陷：broker._update_time() 会替换而非合并 _current_prices，
    # 导致当前时间戳没有价格柱的资产在 get_account_value() 中回退使用 entry_price 估值。
    prices, synthetic_bars = _forward_fill_prices(prices)

    config = BacktestConfig.from_preset("vectorbt")
    config.initial_cash = initial_cash
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = commission_rate
    # 依次处理：通过 broker._process_orders() 每次成交一笔订单。
    config.fill_ordering = FillOrdering.FIFO
    # 受现金限制：现金不足时 VBT 会部分成交，不会过度配置。
    config.reject_on_insufficient_cash = True
    config.partial_fills_allowed = True

    # 确定 VBT 的列顺序（来自收盘价透视表）。
    vectorbt_runner = load_validation_helper("vectorbt_runner")
    close_wide = vectorbt_runner.prices_to_wide(prices)
    column_order = list(close_wide.columns)

    # 包含所有资产（零权重表示平仓）。
    weight_dict = _prepare_weights(weights, mode="vectorbt")

    strategy = VBTSequentialStrategy(weight_dict, column_order, synthetic_bars)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_default_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
    same_bar: bool,
) -> BacktestResult:
    """使用库的默认设置运行（保持向后兼容）。"""
    config = BacktestConfig(
        initial_cash=initial_cash,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=commission_rate,
        slippage_type=SlippageType.NONE,
        slippage_rate=0.0,
        execution_mode=ExecutionMode.SAME_BAR if same_bar else ExecutionMode.NEXT_BAR,
    )

    rebalance_config = RebalanceConfig(
        allow_fractional=True,
        min_trade_value=1.0,
        min_weight_change=0.0001,
    )

    weight_dict = _prepare_weights(weights, mode="default")

    executor = TargetWeightExecutor(config=rebalance_config)
    strategy = PrecomputedWeightStrategy(weight_dict, executor)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    result = engine.run()

    return _convert_result(result, "ml4t", initial_cash)


def _run_lean_mode(
    prices: pl.DataFrame,
    weights: pd.DataFrame,
    initial_cash: float,
    commission_rate: float,
) -> BacktestResult:
    """使用经过验证的 LEAN 兼容执行/账户配置运行。"""
    prices, synthetic_bars = _forward_fill_prices(prices)

    config = BacktestConfig.from_preset("lean")
    config.initial_cash = initial_cash
    config.commission_type = CommissionType.PERCENTAGE
    config.commission_rate = commission_rate
    config.slippage_type = SlippageType.NONE
    config.slippage_rate = 0.0

    weight_dict = _prepare_weights(weights, mode="vectorbt")
    strategy = LeanWeightStrategy(weight_dict)
    feed = DataFeed(prices_df=prices)

    engine = Engine.from_config(feed, strategy, config)
    _install_synthetic_execution_guard(engine.broker, synthetic_bars)
    result = engine.run()

    return _convert_result(result, "ml4t-lean", initial_cash)


def _convert_result(result, framework: str, initial_cash: float) -> BacktestResult:
    """将 ml4t-backtest 的结果转换为标准化的 BacktestResult。

    交易列表使用成交（单笔订单），而非交易（往返交易）。这与 Backtrader 的惯例一致，即每笔成交在交易日志中单独列出。
    """
    # 将权益曲线转换为 pandas Series。
    eq_dates, eq_values = (
        zip(*result.equity_curve, strict=False) if result.equity_curve else ([], [])
    )
    equity_series = pd.Series(eq_values, index=pd.DatetimeIndex(eq_dates), name="portfolio_value")

    # 为与 BT/VBT 公平比较，使用单笔成交。
    # BT 会将每笔买卖分别记为一笔交易；ml4t 的 "trades" 则表示往返交易。
    # 过滤低于1e-8的成交：VBT 会根据 min_size=1e-8 在内部拒绝它们，但 ml4t 的
    # broker 会将顺序处理产生的浮点误差记录为极小成交。这些记录没有经济影响
    #（数十万笔成交合计金额仍小于 $0.01）。
    trades_data = []
    for f in result.fills:
        qty = abs(f.quantity)
        if qty < 1e-8:
            continue
        trades_data.append(
            {
                "timestamp": f.timestamp,
                "symbol": f.asset,
                "side": f.side.name.lower(),
                "quantity": qty,
                "price": f.price,
                "commission": f.commission,
            }
        )
    trades_df = (
        pd.DataFrame(trades_data)
        if trades_data
        else pd.DataFrame(
            columns=["timestamp", "symbol", "side", "quantity", "price", "commission"]
        )
    )

    return BacktestResult(
        framework=framework,
        equity_curve=equity_series,
        trades=trades_df,
        positions=pd.DataFrame(),
        metrics=result.metrics,
    )
