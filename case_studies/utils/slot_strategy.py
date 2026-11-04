"""用于日内执行的持久槽位信号退出策略。

槽位机制是第 11—19 章所用规范 ``eq_w_topk`` 选取方法的一种在实际操作上合理的变体，面向微观结构案例研究
（nasdaq100），适用于以下情形：

  - 预测以一种频率到达（例如 1 分钟），但执行按更粗的频率再平衡（例如 15 分钟）
  - 各标的的分数分布不同（AAPL 的 0.6 分不等同于 AMZN 的 0.6 分），因此入场按每个标的自身的
    滚动分位数判断，而不是使用横截面排名
  - 章节说明需要一种基于信号的退出方式：分数再次跌破持仓阈值时平仓；``eq_w_topk`` 和
    Ch19 的 ``risk_controls.position`` 都无法表达这种规则

机制：
  1. 通过向后 asof 将预测对齐到价格网格时间戳（仅使用 ``pred_freshness_max_min`` 分钟内最新的预测）。
  2. 按分位数 ``long_q`` 计算每个标的的滚动入场阈值（委托给
     ``signals.per_symbol_rolling_percentile_signal``）。
  3. 若 ``exit_signal_q`` < ``long_q``，则可选地按该分位数计算每个标的的滚动持仓阈值。
  4. 按时间顺序遍历 bars，并维护 ``open_slots: dict[sym -> entry_bar]``。每根 bar 上：
       (a) 关闭持有时间 >= ``hold_bars`` 的槽位（最大持有时间的兜底上限）
       (b) 关闭当前分数 < stay_threshold 的槽位（信号退出）
       (c) 对照入场价，关闭触及 ``take_profit`` / ``stop_loss`` 的槽位
       (d) 按分数降序，从排名靠前的 ``max_slots - len(open_slots)`` 个入场信号中开设槽位
       (e) 为每个当前持有的 (ts, sym) 输出 ``weight_per_slot``

止盈和止损是针对每个槽位入场价计算的退出条件，属于槽位事件驱动持仓周期的内在规则（入场后，
首次触发时退出）。这与 Ch19 的 ``risk_controls.position`` 风险叠加规则不同；后者作用于持续再平衡的
权重序列。沙盒在 nasdaq100 v4 中的发现是：信号退出和止盈各自都能改善样本外表现，但叠加后
没有改善，因此调用方会把它们作为互斥的退出变体进行扫描。

输出 schema ``[timestamp, symbol, weight]`` 会作为 ``weights`` 传给
``backtest_runner._run_engine``。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Literal

import polars as pl

from case_studies.utils.signals import per_symbol_rolling_percentile_signal


def _run_slot_simulation(
    signals_by_ts: dict[datetime, list[tuple[str, float]]],
    all_bars_sorted: list[datetime],
    max_slots: int,
    weight_per_slot: float,
    hold_bars: int,
    *,
    score_by_ts_sym: Mapping[tuple[datetime, str], float] | None,
    stay_threshold_by_ts_sym: Mapping[tuple[datetime, str], float] | None,
    price_by_ts_sym: Mapping[tuple[datetime, str], float] | None = None,
    take_profit: float | None = None,
    stop_loss: float | None = None,
) -> tuple[pl.DataFrame, dict]:
    """纯槽位机制模拟器，支持可选的信号退出和 TP/SL。

    按顺序遍历 ``all_bars_sorted``。返回仅做多的权重数据帧，以及按退出原因统计的 stats 字典。
    每根 bar 的退出优先级为：最大持有时间、信号退出、止盈、止损。TP/SL 将当前 bar 价格与槽位
    入场价比较，需要 ``price_by_ts_sym``；若缺少当前价或入场价，则跳过 TP/SL 退出条件，但槽位
    仍会遵守最大持有时间和信号退出规则。
    """
    if max_slots <= 0:
        raise ValueError(f"max_slots must be positive, got {max_slots}")
    if hold_bars <= 0:
        raise ValueError(f"hold_bars must be positive, got {hold_bars}")
    if not (0 < weight_per_slot <= 1.0):
        raise ValueError(f"weight_per_slot must be in (0, 1], got {weight_per_slot}")
    if stop_loss is not None and stop_loss < 0:
        raise ValueError(f"stop_loss must be positive (sign applied internally), got {stop_loss}")
    if take_profit is not None and take_profit <= 0:
        raise ValueError(f"take_profit must be positive, got {take_profit}")

    score_lookup = score_by_ts_sym or {}
    stay_lookup = stay_threshold_by_ts_sym or {}
    price_lookup = price_by_ts_sym or {}
    use_tp_sl = take_profit is not None or stop_loss is not None

    open_slots: dict[str, dict] = {}  # sym -> {"entry_i", "entry_px"}
    rows: list[dict] = []
    n_entries = 0
    n_exits_maxhold = 0
    n_exits_signal = 0
    n_exits_tp = 0
    n_exits_sl = 0

    for i, ts in enumerate(all_bars_sorted):
        # 1. 释放槽位：先处理最大持有时间，再处理信号退出、止盈，最后处理止损
        to_close: list[tuple[str, str]] = []
        for sym, slot in open_slots.items():
            if i - slot["entry_i"] >= hold_bars:
                to_close.append((sym, "maxhold"))
                continue
            key = (ts, sym)
            current_score = score_lookup.get(key)
            stay_thresh = stay_lookup.get(key)
            if (
                current_score is not None
                and stay_thresh is not None
                and current_score < stay_thresh
            ):
                to_close.append((sym, "signal"))
                continue
            if use_tp_sl and slot["entry_px"] is not None:
                current_px = price_lookup.get(key)
                if current_px is not None and slot["entry_px"] > 0:
                    ret = current_px / slot["entry_px"] - 1.0
                    if take_profit is not None and ret >= take_profit:
                        to_close.append((sym, "tp"))
                        continue
                    if stop_loss is not None and ret <= -stop_loss:
                        to_close.append((sym, "sl"))
                        continue

        for sym, cause in to_close:
            del open_slots[sym]
            if cause == "maxhold":
                n_exits_maxhold += 1
            elif cause == "signal":
                n_exits_signal += 1
            elif cause == "tp":
                n_exits_tp += 1
            else:
                n_exits_sl += 1

        # 2. 建立新仓：按分数降序排序，并受槽位容量限制
        candidates = signals_by_ts.get(ts, [])
        if candidates:
            fresh = [(s, sc) for s, sc in candidates if s not in open_slots]
            fresh.sort(key=lambda x: -x[1])
            capacity = max_slots - len(open_slots)
            for sym, _score in fresh[:capacity]:
                entry_px = price_lookup.get((ts, sym)) if use_tp_sl else None
                open_slots[sym] = {"entry_i": i, "entry_px": entry_px}
                n_entries += 1

        # 3. 输出当前持有标的的权重
        for sym in open_slots:
            rows.append({"timestamp": ts, "symbol": sym, "weight": weight_per_slot})

    stats = {
        "n_entries": n_entries,
        "n_exits_maxhold": n_exits_maxhold,
        "n_exits_signal": n_exits_signal,
        "n_exits_tp": n_exits_tp,
        "n_exits_sl": n_exits_sl,
        "n_exits_total": n_exits_maxhold + n_exits_signal + n_exits_tp + n_exits_sl,
        "max_slots": max_slots,
        "hold_bars": hold_bars,
        "n_bars": len(all_bars_sorted),
    }
    if not rows:
        empty = pl.DataFrame(
            schema={"timestamp": pl.Datetime("us"), "symbol": pl.String, "weight": pl.Float64}
        )
        return empty, stats
    out = pl.DataFrame(rows).with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    return out, stats


def _align_predictions_to_bars(
    predictions: pl.DataFrame,
    bar_grid: pl.DataFrame,
    *,
    pred_freshness_max_min: int | None,
    score_col: str,
    time_col: str,
    asset_col: str,
) -> pl.DataFrame:
    """通过向后 asof，将预测对齐到 (symbol, timestamp) bar 网格。

    ``bar_grid`` 包含再平衡时间表。对于每行 (sym, bar_ts)，选取时间戳 <= bar_ts、且最多滞后
    ``pred_freshness_max_min`` 分钟的最新预测。超过容差的旧预测会被丢弃，留下的行中
    ``y_score`` 为空，随后这些行也会被筛除。

    若 ``pred_freshness_max_min`` 为 None，则 asof 容差不设上限（常见于预测与价格频率相同的情形）。
    """
    bars = bar_grid.select([asset_col, time_col]).sort([asset_col, time_col])
    preds = predictions.select([asset_col, time_col, score_col]).sort([asset_col, time_col])
    tol = f"{pred_freshness_max_min}m" if pred_freshness_max_min is not None else None
    aligned = bars.join_asof(
        preds,
        on=time_col,
        by=asset_col,
        strategy="backward",
        tolerance=tol,
    )
    return aligned.filter(pl.col(score_col).is_not_null()).sort([asset_col, time_col])


def _signals_to_lookup(
    signals_df: pl.DataFrame,
    *,
    score_col: str,
    time_col: str,
    asset_col: str,
) -> dict[datetime, list[tuple[str, float]]]:
    """将 ``per_symbol_rolling_percentile_signal`` 的输出（signal==1 的行）转换为槽位模拟器所用的
    ``dict[ts -> list[(sym, score)]]``。
    """
    fired = signals_df.filter(pl.col("signal") == 1).select([time_col, asset_col, score_col])
    out: dict[datetime, list[tuple[str, float]]] = {}
    for row in fired.iter_rows(named=True):
        ts = row[time_col]
        if ts not in out:
            out[ts] = []
        out[ts].append((row[asset_col], float(row[score_col])))
    return out


def build_persistent_slot_weights_hybrid(
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    *,
    long_q: float,
    lookback_days: int,
    bars_per_day: int,
    max_slots: int,
    hold_bars: int,
    weight_per_slot: float | None = None,
    exit_signal_q: float | None = None,
    take_profit: float | None = None,
    stop_loss: float | None = None,
    pred_freshness_max_min: int | None = None,
    direction: Literal["long_only", "short_only"] = "long_only",
    score_col: str = "y_score",
    time_col: str = "timestamp",
    asset_col: str = "symbol",
    price_col: str = "close",
) -> tuple[pl.DataFrame, dict]:
    """持久槽位信号退出选取方法的库入口。

    流程：
      1. 通过向后 asof 将 ``predictions`` 对齐到 ``prices`` 网格。
      2. 按 ``long_q`` 计算每个标的的滚动入场阈值；当 y_score > threshold 时产生入场信号。
      3. 若设置了 ``exit_signal_q``（低于 ``long_q``），则按该分位数计算每个标的的滚动持仓阈值。
      4. 运行槽位模拟，容量为 ``max_slots``，持有上限为 ``hold_bars``；还可为每个槽位设置
         ``take_profit`` / ``stop_loss`` 退出条件（根据 bar 收盘价相对于槽位入场价的收益计算）。
      5. 应用 ``direction`` 符号；``short_only`` 会翻转权重符号。

    ``take_profit`` / ``stop_loss`` 使用小数表示（0.005 = 0.5%）。触发后会释放槽位；在出现新
    入场信号之前，权重序列不再输出该标的。这是槽位机制原生支持的重新入场语义，无法通过引擎级
    ``risk_controls.position`` 规则作用于稠密目标序列实现。nasdaq100 v4 沙盒的发现是：信号退出
    或止盈单独使用时，样本外表现均有所改善，但两者叠加没有改善；因此每种配置最多传入
    ``exit_signal_q`` / ``take_profit`` 中的一项。

    返回 ``(weights_df, stats_dict)``。``weights_df`` 的 schema 为
    ``[timestamp, symbol, weight]``，与 ``_run_engine`` 的输入相同。

    注意：不支持 long_short；槽位账簿只能持有单一方向，同一标的不能同时占据多头槽位和空头槽位。
    跨资产的多空策略应使用 ``eq_w_topk`` / ``quintile_long_short``。
    """
    if direction not in ("long_only", "short_only"):
        raise ValueError(
            f"slot direction must be 'long_only' or 'short_only', got {direction!r}; "
            "long_short is not supported for the slot mechanism"
        )
    if exit_signal_q is not None and exit_signal_q >= long_q:
        raise ValueError(
            f"exit_signal_q ({exit_signal_q}) must be < long_q ({long_q}) "
            "so the stay threshold sits below the entry threshold"
        )
    if weight_per_slot is None:
        weight_per_slot = 1.0 / max_slots

    aligned = _align_predictions_to_bars(
        predictions,
        prices,
        pred_freshness_max_min=pred_freshness_max_min,
        score_col=score_col,
        time_col=time_col,
        asset_col=asset_col,
    )

    sig_df = per_symbol_rolling_percentile_signal(
        aligned,
        long_q=long_q,
        lookback_days=lookback_days,
        bars_per_day=bars_per_day,
        score_col=score_col,
        time_col=time_col,
        asset_col=asset_col,
        signal_type="long_only",
        stay_q=exit_signal_q,
    )

    signals_by_ts = _signals_to_lookup(
        sig_df,
        score_col=score_col,
        time_col=time_col,
        asset_col=asset_col,
    )

    if exit_signal_q is not None:
        stay_lookup = {
            (r[time_col], r[asset_col]): float(r["stay_thresh"])
            for r in sig_df.filter(pl.col("stay_thresh").is_not_null())
            .select([time_col, asset_col, "stay_thresh"])
            .iter_rows(named=True)
        }
        score_lookup = {
            (r[time_col], r[asset_col]): float(r[score_col])
            for r in aligned.select([time_col, asset_col, score_col]).iter_rows(named=True)
        }
    else:
        stay_lookup = None
        score_lookup = None

    if take_profit is not None or stop_loss is not None:
        price_lookup = {
            (r[time_col], r[asset_col]): float(r[price_col])
            for r in prices.select([time_col, asset_col, price_col])
            .filter(pl.col(price_col).is_not_null())
            .iter_rows(named=True)
        }
    else:
        price_lookup = None

    schedule = sorted(aligned[time_col].unique().to_list())

    weights, stats = _run_slot_simulation(
        signals_by_ts=signals_by_ts,
        all_bars_sorted=schedule,
        max_slots=max_slots,
        weight_per_slot=weight_per_slot,
        hold_bars=hold_bars,
        score_by_ts_sym=score_lookup,
        stay_threshold_by_ts_sym=stay_lookup,
        price_by_ts_sym=price_lookup,
        take_profit=take_profit,
        stop_loss=stop_loss,
    )

    if direction == "short_only" and not weights.is_empty():
        weights = weights.with_columns((-pl.col("weight")).alias("weight"))

    stats["direction"] = direction
    stats["long_q"] = long_q
    stats["exit_signal_q"] = exit_signal_q
    stats["take_profit"] = take_profit
    stats["stop_loss"] = stop_loss
    return weights, stats
