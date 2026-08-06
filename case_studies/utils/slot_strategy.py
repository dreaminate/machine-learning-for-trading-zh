"""用于日内执行的持久 slot 信号退出策略。

slot 机制是第 11 至 19 章规范 ``eq_w_topk`` 选股方法的可执行变体，主要面向
nasdaq100 等市场微观结构案例，适用于以下情况：

  - 预测按较高频率到达，例如 1 分钟；执行则按较低频率再平衡，例如 15 分钟
  - 各证券的分数分布存在异质性。AAPL 的 0.6 分与 AMZN 的 0.6 分不可直接等同，
    因此入场依据逐证券滚动分位数，而不是截面排序
  - 章节需要表达 *signal-based exit*：当分数重新跌破持有阈值时平仓；
    ``eq_w_topk`` 和第 19 章的 ``risk_controls.position`` 都无法表达该机制

机制如下：
  1. 通过 backward asof 将预测对齐到价格网格时间戳，选取
     ``pred_freshness_max_min`` 范围内最新的预测。
  2. 在 ``long_q`` 分位数上计算逐证券滚动入场阈值，具体委托给
     ``signals.per_symbol_rolling_percentile_signal``。
  3. 可选择在 ``exit_signal_q`` 分位数上计算逐证券滚动持有阈值，要求
     ``exit_signal_q`` < ``long_q``。
  4. 按时间顺序遍历 bar，并维护 ``open_slots: dict[sym -> entry_bar]``。
     每根 bar 依次执行：
       (a) 关闭持有时长 >= ``hold_bars`` 的 slot，作为最长持有期后备约束
       (b) 关闭当前分数 < stay_threshold 的 slot，即 signal-exit
       (c) 关闭相对入场价触发 ``take_profit`` 或 ``stop_loss`` 的 slot
       (d) 按分数从高到低，从前 ``max_slots - len(open_slots)`` 个候选中开新 slot
       (e) 为每个当前持有的 (ts, sym) 输出 ``weight_per_slot``

  Take-profit 和 stop-loss 是逐 slot 退出规则，以各 slot 的入场价为基准评估。
  它们属于 slot 机制的事件驱动持有期，即入场后在第一个触发条件出现时退出；
  这与第 19 章作用于连续再平衡权重序列的 ``risk_controls.position`` overlay
  不同。nasdaq100 v4 sandbox 的结果表明，signal-exit 或 take-profit 单独使用
  均能改善 OOS 表现，但叠加后没有改善，因此调用方将二者作为互斥退出变体 sweep。

输出 schema 为 ``[timestamp, symbol, weight]``，可直接作为
``backtest_runner._run_engine`` 的 ``weights`` 输入。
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
    """纯机制 slot 模拟器，可选择启用 signal-exit 和 TP/SL。

    按顺序遍历 ``all_bars_sorted``，返回 long-only 权重 DataFrame 和按退出原因
    计数的统计字典。每根 bar 的退出优先级依次为 max-hold、signal-exit、
    take-profit、stop-loss。TP/SL 将当前 bar 价格与 slot 入场价比较，因此需要
    ``price_by_ts_sym``。若当前价或入场价缺失，则跳过 TP/SL，但该 slot 仍执行
    max-hold 与 signal-exit。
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
        # 1. 关闭 slot：依次检查 max-hold、signal-exit、TP、SL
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

        # 2. 新开仓：按分数降序排列，并受 slot 容量限制
        candidates = signals_by_ts.get(ts, [])
        if candidates:
            fresh = [(s, sc) for s, sc in candidates if s not in open_slots]
            fresh.sort(key=lambda x: -x[1])
            capacity = max_slots - len(open_slots)
            for sym, _score in fresh[:capacity]:
                entry_px = price_lookup.get((ts, sym)) if use_tp_sl else None
                open_slots[sym] = {"entry_i": i, "entry_px": entry_px}
                n_entries += 1

        # 3. 为当前持有证券输出权重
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
    """通过 backward asof 将预测对齐到 (symbol, timestamp) bar 网格。

    ``bar_grid`` 包含再平衡计划。对每个 (sym, bar_ts) 行，读取 timestamp <= bar_ts
    且距当前时间不超过 ``pred_freshness_max_min`` 分钟的最新预测。超过容忍范围的
    旧预测会被丢弃，留下 ``y_score`` 为 null 的行，随后将这些行过滤掉。

    ``pred_freshness_max_min`` 为 None 时，asof 容忍范围不设上限，通常用于预测
    与价格频率一致的情况。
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
    """将 ``per_symbol_rolling_percentile_signal`` 的输出，即 signal==1 的行，
    转为 slot 模拟器使用的 ``dict[ts -> list[(sym, score)]]``。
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
    """持久 slot signal-exit 选择方法的库入口。

    流水线：
      1. 通过 backward-asof 将 ``predictions`` 对齐到 ``prices`` 网格。
      2. 在 ``long_q`` 上计算逐证券滚动入场阈值；y_score > threshold 时产生入场信号。
      3. 若设置 ``exit_signal_q`` 且其小于 ``long_q``，则在该分位数上计算逐证券
         滚动持有阈值。
      4. 运行 slot 模拟，容量为 ``max_slots``，最长持有期为 ``hold_bars``；
         可选逐 slot ``take_profit`` / ``stop_loss`` 退出规则，以 bar 收盘价相对
         slot 入场价的收益评估。
      5. 应用 ``direction`` 符号；``short_only`` 会翻转权重符号。

    ``take_profit`` / ``stop_loss`` 使用小数表示，例如 0.005 等于 0.5%。触发后
    释放 slot，权重序列停止输出该证券，直至出现新的入场信号。这是 slot 原生的
    再入场语义，engine 级 ``risk_controls.position`` 无法在稠密目标序列上表达。
    nasdaq100 v4 sandbox 的结果表明，signal-exit 或 take-profit 单独使用均能改善
    OOS 表现，但叠加后没有改善，因此每项配置至多传入 ``exit_signal_q`` 或
    ``take_profit`` 其中之一。

    返回 ``(weights_df, stats_dict)``。``weights_df`` 的 schema 为
    ``[timestamp, symbol, weight]``，与 ``_run_engine`` 输入一致。

    注意：不支持 long_short。slot 账本本质上是单向的，同一证券不能同时占用 long
    与 short slot。跨资产 long-short 应由 ``eq_w_topk`` 或
    ``quintile_long_short`` 表达。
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
