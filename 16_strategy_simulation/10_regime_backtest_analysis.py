# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="regime-sliced-performance-for-the-section-164-etf-baseline"></a>
#
# # 按市场状态切分第16.4节 ETF 基准的绩效
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 检查固定的 ETF 动量基准在预先设定、基于时点信息的波动率和趋势状态下是否表现不同。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用每日收益开始之前*已经可以观察到*的市场条件标记回测中的每一天，并说明为何根据当天自身收益构造的标签毫无意义。
# - 将一段业绩记录分成四类，分别计算每类中的收益、风险和回撤。
# - 结合计算条件统计量所依据的天数来解读该统计量，并指出哪些切片样本过少，无法可靠估计。
# - 使用一种能够加总的收益变换，精确地将峰谷损失归因到不同市场条件。
#
# **书中对应内容**：第16章第16.6节（诊断经济价值）。
#
# **前置条件**：`01_backtest_first_principles`，本 notebook 在其中构建了此处进行分组分析的策略。
#
# 本文所有分析都只是描述性的：没有留出任何时间段，也没有进行选择。某个状态表现良好，说明的是收益发生的时点，而不是收益产生的原因。

# %% [markdown]
# <a id="1-setup-and-protocol"></a>
#
# ## 1. 设置与约定
#
# 基准使用月末 ETF 收盘价和日终美国国债利差生成目标权重。目标权重向后移至下一个交易日，并在该日开盘时成交。日终权益按收盘价估值。对日期 $t$ 的收益进行诊断时，使用的是在 $t-1$ 日收盘时已知的状态。

# %%
"""对第16.4节 ETF 基准进行基于时点信息的市场状态诊断。"""

import hashlib

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import sharpe_ratio

from data import load_etfs, load_macro
from utils import ML4T_DATA_PATH
from utils.style import COLORS, add_message_title, format_pct_axis, show_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
MOMENTUM_LOOKBACK = 126
VOL_LOOKBACK = 60
TREND_LOOKBACK = 126
TOP_N = 3
YIELD_CURVE_THRESHOLD = 0.005
INITIAL_CASH = 100_000.0
FEE_RATE = 0.0005
PERIODS_PER_YEAR = 252

# %%
ETF_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "AGG", "TLT", "GLD", "VNQ", "DBC"]
DEFENSIVE_MIX = {"AGG": 0.60, "TLT": 0.40}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# 第一组设置完全复现 `01_backtest_first_principles`，并已在其中说明。这里需要介绍的三个回看窗口用于构建市场状态。
#
# **波动率回看窗口。** 计算已实现波动率时纳入的近期历史长度。窗口要足够短，以便在一个市场阶段内作出反应；也要足够长，避免仅凭一周的不利行情就定义状态。该窗口大致相当于一个季度的交易日。
#
# **趋势回看窗口。** 计算指数总收益时采用的窗口。它与策略自身的动量回看窗口等长，因此“趋势向上”指的是策略进行排序时所依据的同一段历史。
#
# **为何使用中位数而非固定水平。** 两种状态都根据相应统计量自身的历史中位数定义，而不是根据预先选定的数值定义。若使用固定波动率阈值，2017年几乎每一天都会落入同一状态，而2020年几乎每一天都会落入另一状态；这样衡量的是年代，而非市场条件。随着历史样本逐步扩展计算出的过去中位数，会将每项统计量与其自身历史比较，不使用任何未来信息。

# %%
print(f"Strategy:     top {TOP_N} of {len(ETF_SYMBOLS)} ETFs on {MOMENTUM_LOOKBACK}-session")
print("              risk-adjusted momentum, rebalanced monthly at the next open")
print(f"Defensive:    {', '.join(f'{w:.0%} {s}' for s, w in DEFENSIVE_MIX.items())}")
print(f"Risk-on when: the 10Y-2Y spread exceeds {YIELD_CURVE_THRESHOLD:.2%}")
print(f"Costs:        {FEE_RATE * 10_000:.0f} bps per dollar traded")
print(f"States:       volatility over {VOL_LOOKBACK} sessions, trend over {TREND_LOOKBACK}")
print(f"Sample:       {START_DATE} to {END_DATE}")

# %% [markdown]
# 之所以选择这十只基金，是因为它们目前仍然存在且持有广泛；这作为教学样本尚可，作为投资样本则不合理：在样本期内清盘的基金不会被纳入，而2010年尚未发行的基金则会被纳入。下面所有图表都描述这十只幸存基金。

# %% [markdown]
# <a id="2-load-and-validate-the-market-panel"></a>
#
# ## 2. 加载并验证市场数据面板
#
# 规范加载器返回以 `symbol` 和 `timestamp` 为键的 Polars 数据。开盘价用于确定成交；收盘价用于确定信号和日终价值。前向填充只将最近一次观测向前延续，完整案例筛选则会剔除尚未同时具备所有基金有效价格的行。

# %%
etf_long = load_etfs(symbols=ETF_SYMBOLS, start_date=START_DATE, end_date=END_DATE)
duplicate_keys = etf_long.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1).height
assert duplicate_keys == 0, f"Found {duplicate_keys} duplicate ETF keys"

open_wide = etf_long.pivot(on="symbol", index="timestamp", values="open").sort("timestamp")
close_wide = etf_long.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
assert all(symbol in open_wide.columns for symbol in ETF_SYMBOLS)
assert all(symbol in close_wide.columns for symbol in ETF_SYMBOLS)

# %%
price_panel = (
    open_wide.select(
        "timestamp",
        *(pl.col(symbol).alias(f"{symbol}_open") for symbol in ETF_SYMBOLS),
    )
    .join(
        close_wide.select(
            "timestamp",
            *(pl.col(symbol).alias(f"{symbol}_close") for symbol in ETF_SYMBOLS),
        ),
        on="timestamp",
        how="inner",
    )
    .with_columns(pl.exclude("timestamp").forward_fill())
    .drop_nulls()
    .sort("timestamp")
)

dates = price_panel["timestamp"].to_list()
open_prices = price_panel.select(f"{symbol}_open" for symbol in ETF_SYMBOLS).to_numpy()
close_prices = price_panel.select(f"{symbol}_close" for symbol in ETF_SYMBOLS).to_numpy()
assert np.isfinite(open_prices).all() and np.isfinite(close_prices).all()
assert (open_prices > 0).all() and (close_prices > 0).all()
print(f"Loaded {len(dates):,} complete daily bars for {len(ETF_SYMBOLS)} ETFs")
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# <a id="3-reproduce-the-fixed-baseline"></a>
#
# ## 3. 复现固定基准
#
# 向后 as-of 连接只会带入日期不晚于各 ETF 日期的美国国债观测值。本地 FRED 文件是当前快照，而不是 ALFRED 历史版本面板，因此日期对齐遵循当时可获得数据的时间顺序，但历史值可能包含后续修订。

# %%
macro_frame = load_macro(start_date=START_DATE, end_date=END_DATE)
fred_path = ML4T_DATA_PATH / "macro" / "fred_macro.parquet"
fred_coverage_end = pl.read_parquet(fred_path, columns=["date"])["date"].max()
fred_hash = hashlib.sha256(fred_path.read_bytes()).hexdigest()[:12]

print(f"FRED snapshot covers observations through {fred_coverage_end}")
print(f"FRED snapshot content hash: sha256:{fred_hash}")

yield_curve = macro_frame.select(
    "timestamp", (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope")
).drop_nulls()

# %% [markdown]
# 下面的行数只能说明，到第一个 ETF 日期时，美国国债序列已经开始发布。向后 as-of 连接会为每个之后的日期匹配某个观测值，因此美联储若有一段时间没有发布数据，最后一条观测就会继续沿用，而不是报告缺失。能够发现这类间隔的指标是各日期所匹配观测值的时间跨度，并将其与结果打印前预先声明的容忍限度进行比较。

# %%
MAX_SLOPE_AGE_DAYS = 4

regime_panel = (
    price_panel.select("timestamp")
    .join_asof(
        yield_curve.sort("timestamp").with_columns(pl.col("timestamp").alias("slope_asof")),
        on="timestamp",
        strategy="backward",
    )
    .drop_nulls()
)
assert regime_panel.height == price_panel.height, (
    "Yield-curve history begins after the ETF panel does"
)

slope_age_days = regime_panel.select(
    (pl.col("timestamp") - pl.col("slope_asof")).dt.total_days()
).to_series()
print(
    f"Yield-curve observation age when read: median {slope_age_days.median():.0f}d, "
    f"max {slope_age_days.max()}d (tolerance {MAX_SLOPE_AGE_DAYS}d)"
)
assert slope_age_days.max() <= MAX_SLOPE_AGE_DAYS, (
    f"Yield curve went {slope_age_days.max()} days without a publication"
)

yield_curve_slope = regime_panel["slope"].to_numpy()
allocation_risk_on = yield_curve_slope > YIELD_CURVE_THRESHOLD

close_frame = price_panel.select(
    "timestamp", *(pl.col(f"{symbol}_close").alias(symbol) for symbol in ETF_SYMBOLS)
)

# %% [markdown]
# 每个分数都使用截至当前日期的收盘价。横截面排序在每个月末独立进行，因此目标选择不会使用全样本估计值。

# %%
momentum_frame = close_frame.select(
    "timestamp",
    *(
        (
            (pl.col(symbol) / pl.col(symbol).shift(MOMENTUM_LOOKBACK) - 1)
            / (
                (pl.col(symbol) / pl.col(symbol).shift(1) - 1).rolling_std(MOMENTUM_LOOKBACK)
                * np.sqrt(PERIODS_PER_YEAR)
            )
        ).alias(symbol)
        for symbol in ETF_SYMBOLS
    ),
)
momentum_scores = momentum_frame.select(ETF_SYMBOLS).to_numpy()
first_valid = int(np.flatnonzero(np.isfinite(momentum_scores).sum(axis=1) >= TOP_N)[0])

month_end_signal = np.zeros(len(dates), dtype=bool)
for index in range(len(dates) - 1):
    month_end_signal[index] = (dates[index].year, dates[index].month) != (
        dates[index + 1].year,
        dates[index + 1].month,
    )
month_end_signal[-1] = True

# %%
defensive_weights = np.zeros(len(ETF_SYMBOLS))
for symbol, weight in DEFENSIVE_MIX.items():
    defensive_weights[ETF_SYMBOLS.index(symbol)] = weight

signal_weights = np.zeros_like(close_prices)
current_target = defensive_weights.copy()
for index in range(len(dates)):
    if month_end_signal[index]:
        current_target = defensive_weights.copy()
        valid = np.flatnonzero(np.isfinite(momentum_scores[index]))
        if index >= first_valid and allocation_risk_on[index] and len(valid) >= TOP_N:
            selected = valid[np.argsort(momentum_scores[index, valid])[-TOP_N:]]
            current_target = np.zeros(len(ETF_SYMBOLS))
            current_target[selected] = 1 / TOP_N
    signal_weights[index] = current_target

execution_weights = np.vstack([defensive_weights, signal_weights[:-1]])
rebalance_at_open = np.r_[True, month_end_signal[:-1]]
assert np.allclose(execution_weights.sum(axis=1), 1.0)

# %% [markdown]
# 模拟器先卖出、再扣除费用，最后根据可用现金调整买入规模。这一事件顺序可以避免因费用导致现金为负、形成未报告的借款。


# %%
def simulate_portfolio(
    opens: np.ndarray,
    closes: np.ndarray,
    target_weights: np.ndarray,
    rebalance_mask: np.ndarray,
    initial_cash: float,
    fee_rate: float,
) -> dict[str, np.ndarray]:
    """模拟仅做多策略在下一开盘时再平衡并按比例收取费用的过程。"""
    holdings = np.zeros(closes.shape[1])
    cash = initial_cash
    equity = np.zeros(len(closes))
    cash_path = np.zeros(len(closes))
    for index in range(len(closes)):
        if rebalance_mask[index]:
            open_values = holdings * opens[index]
            target_values = target_weights[index] * (cash + open_values.sum())
            sells = np.maximum(open_values - target_values, 0.0)
            holdings -= sells / opens[index]
            cash += sells.sum() * (1 - fee_rate)
            requested = np.maximum(target_values - holdings * opens[index], 0.0)
            required = requested.sum() * (1 + fee_rate)
            scale = min(1.0, cash / required) if required > 0 else 0.0
            buys = requested * scale
            holdings += buys / opens[index]
            cash -= buys.sum() * (1 + fee_rate)
        if cash < -1e-8:
            raise RuntimeError(f"Cash constraint violated at bar {index}: {cash}")
        cash = max(cash, 0.0)
        cash_path[index] = cash
        equity[index] = cash + float(holdings @ closes[index])
    return {"equity": equity, "cash": cash_path}


# %%
baseline = simulate_portfolio(
    open_prices,
    close_prices,
    execution_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEE_RATE,
)
baseline_returns = (
    np.diff(np.r_[INITIAL_CASH, baseline["equity"]]) / np.r_[INITIAL_CASH, baseline["equity"]][:-1]
)
assert baseline["cash"].min() >= 0

baseline_total_return = float(np.prod(1 + baseline_returns) - 1)
baseline_cagr = float((1 + baseline_total_return) ** (PERIODS_PER_YEAR / len(dates)) - 1)
baseline_sharpe = float(sharpe_ratio(baseline_returns, periods_per_year=PERIODS_PER_YEAR))
baseline_growth = np.cumprod(1 + baseline_returns)
baseline_max_drawdown = float(
    np.min(baseline_growth / np.maximum.accumulate(np.r_[1.0, baseline_growth])[1:] - 1)
)

print(f"Baseline CAGR:         {baseline_cagr:.2%}")
print(f"Baseline Sharpe:       {baseline_sharpe:.2f}")
print(f"Baseline max drawdown: {baseline_max_drawdown:.1%}")
print(f"Next-open rebalances:  {rebalance_at_open.sum()}")

# %% [markdown]
# <a id="4-build-point-in-time-volatility-and-trend-states"></a>
#
# ## 4. 构建基于时点信息的波动率和趋势状态
#
# 令 $\sigma_t$ 表示过去一段时间的已实现波动率，$\rho_t$ 表示过去一段时间的总收益。两者分别与严格早于 $t$ 的自身观测值扩展中位数进行比较：
#
# $$
# v_t = \mathbf{1}\!\left[\sigma_t \geq \operatorname{median}(\sigma_s:s<t)\right],\qquad
# u_t = \mathbf{1}\!\left[\rho_t > \operatorname{median}(\rho_s:s<t)\right].
# $$
#
# 生成的状态会向后移动一根柱，再与策略收益连接。


# %%
def expanding_past_median(values: np.ndarray) -> np.ndarray:
    """返回每一行之前所有有限观测值的中位数。"""
    result = np.full(len(values), np.nan)
    observed: list[float] = []
    for index, value in enumerate(values):
        if observed:
            result[index] = float(np.median(observed))
        if np.isfinite(value):
            observed.append(float(value))
    return result


# %%
spy_close = close_frame["SPY"].to_numpy()
spy_return = np.r_[np.nan, np.diff(spy_close) / spy_close[:-1]]
realized_vol = pl.Series(spy_return).rolling_std(VOL_LOOKBACK).to_numpy() * np.sqrt(
    PERIODS_PER_YEAR
)
trend_return = np.full(len(spy_close), np.nan)
trend_return[TREND_LOOKBACK:] = spy_close[TREND_LOOKBACK:] / spy_close[:-TREND_LOOKBACK] - 1

past_vol_median = expanding_past_median(realized_vol)
past_trend_median = expanding_past_median(trend_return)
valid_state = np.isfinite(realized_vol) & np.isfinite(trend_return)
valid_state &= np.isfinite(past_vol_median) & np.isfinite(past_trend_median)

raw_vol_state = np.where(realized_vol < past_vol_median, "Low", "High")
raw_trend_state = np.where(trend_return > past_trend_median, "Up", "Down")

# %% [markdown]
# 将两个二元状态映射到本章预先设定的四状态分类中。


# %%
def combine_state(volatility: str, trend: str) -> str:
    """将两个二元诊断状态映射到预先设定的四状态分类中。"""
    return {
        ("Low", "Up"): "Risk-on",
        ("High", "Up"): "Caution",
        ("High", "Down"): "Crisis",
        ("Low", "Down"): "Recovery",
    }[(volatility, trend)]


# %%
raw_regime = np.full(len(dates), "Warmup", dtype=object)
raw_regime[valid_state] = [
    combine_state(volatility, trend)
    for volatility, trend in zip(
        raw_vol_state[valid_state], raw_trend_state[valid_state], strict=True
    )
]
return_regime = np.concatenate((np.array(["Warmup"], dtype=object), raw_regime[:-1]))

# %% [markdown]
# <a id="5-measure-conditional-performance"></a>
#
# ## 5. 衡量条件绩效
#
# 条件 CAGR 将归入某个状态的日期子序列复合后进行年化。条件最大回撤也采用同样的日期子序列，因此它代表的是一条不连续的诊断路径，而非某段连续日历时期。Sharpe 比率以每期平均收益除以每期波动率，再乘以 $\sqrt{252}$ 年化。


# %%
def summarize_returns(values: np.ndarray) -> dict[str, float]:
    """计算条件增长、波动率、Sharpe 比率和路径回撤。"""
    total_return = float(np.prod(1 + values) - 1)
    cagr = float((1 + total_return) ** (PERIODS_PER_YEAR / len(values)) - 1)
    volatility = float(np.std(values, ddof=1) * np.sqrt(PERIODS_PER_YEAR))
    growth = np.cumprod(1 + values)
    running_peak = np.maximum.accumulate(np.r_[1.0, growth])[1:]
    maximum_drawdown = float(np.min(growth / running_peak - 1))
    return {
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": float(sharpe_ratio(values, periods_per_year=PERIODS_PER_YEAR)),
        "maximum_drawdown": maximum_drawdown,
    }


# %%
states = ["Risk-on", "Caution", "Crisis", "Recovery"]
active_mask = return_regime != "Warmup"
active_days = int(active_mask.sum())
rows = []
for state in states:
    state_mask = return_regime == state
    statistics = summarize_returns(baseline_returns[state_mask])
    rows.append(
        {
            "regime": state,
            "days": int(state_mask.sum()),
            "share": float(state_mask.sum() / active_days),
            **statistics,
        }
    )

overall = summarize_returns(baseline_returns[active_mask])
overall_row = {"regime": "All active days", "days": active_days, "share": 1.0, **overall}
regime_summary = pl.DataFrame(rows)
regime_summary_with_total = pl.DataFrame([*rows, overall_row])
regime_summary_with_total

# %% [markdown]
# 最后一行汇总所有活跃日，应将上面四行与这一行对照解读。单独看条件 Sharpe 没有意义：真正有信息的是某个状态的数值与汇总值相差多远，以及它是否基于足够多的天数，使这种差异有据可依。`days` 和 `share` 两列用于判断后一问题；样本最少的状态最应谨慎看待。

# %%
fig, axes = plt.subplots(1, 2)
state_labels = regime_summary["regime"].to_list()
state_colors = [COLORS["blue"], COLORS["amber"], COLORS["negative"], COLORS["positive"]]

axes[0].barh(state_labels, regime_summary["sharpe"], color=state_colors)
axes[0].axvline(overall["sharpe"], color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[0].axvline(0, color=COLORS["neutral"], linewidth=0.8)
axes[0].set_xlabel("Annualized Sharpe ratio")
axes[0].set_ylabel("Volatility and trend state")

axes[1].barh(state_labels, regime_summary["maximum_drawdown"], color=state_colors)
axes[1].axvline(overall["maximum_drawdown"], color=COLORS["neutral"], linestyle="--", linewidth=1)
axes[1].axvline(0, color=COLORS["neutral"], linewidth=0.8)
axes[1].set_xlabel("Drawdown along the state's own path")
axes[1].tick_params(labelleft=False)
format_pct_axis(axes[1], axis="x")

add_message_title(
    axes[0],
    "Sharpe ratio and drawdown by volatility and trend state",
    subtitle="Dashed line is the pooled figure across all active days",
)
show_with_alt(
    fig,
    (
        "Two horizontal bar panels sharing a state axis, one bar per volatility and trend "
        "state, each state in its own colour, with a dashed line marking the pooled figure "
        "across all active days. The left panel is the annualized Sharpe of each state's "
        "days. The right is the drawdown of a path built by compounding only that state's "
        "days in order, so it is the fall a portfolio would have taken holding through those "
        "days alone rather than the fall it lived through between them. The pooled line is "
        "drawn on both so each state can be read against the aggregate it is part of."
    ),
)

# %% [markdown]
# 每个面板中的虚线表示总体汇总值，因此柱状条超出虚线的长度，代表该条件对应的差异。在解读差异之前，先注意两点。
#
# 回撤面板衡量的是一条从未真实发生过的路径。某个状态的日期散布在整个样本中，并不连续，因此只复合这些日期会生成一条没有任何账户实际经历过的模拟权益曲线。用它比较不同状态尚属合理，但不能据此描述投资者的真实经历；第7节将处理这一问题。
#
# 此外，无论柱状条看起来如何，样本占比很低的状态，其所在行的每个数值都有很大的误差范围。先看 `days` 列，再看柱状条。

# %% [markdown]
# <a id="6-are-the-bad-days-worse-in-a-crisis"></a>
#
# ## 6. 危机时期的糟糕交易日是否更差？
#
# 风险价值（Value at Risk）是一个阈值：最差的二十分之一交易日所超过的亏损水平。条件风险价值（Conditional Value at Risk）是这些交易日的平均值；它更有用，因为它描述尾部有多糟，而不只是尾部从哪里开始。
#
# 通常会预期策略在危机日的收益尾部更厚。但这取决于策略当时持有什么资产，而此策略会在收益率曲线趋平时转向债券。这里对所有活跃日汇总样本和 Crisis 切片采用同一估计量，并使用相同的分箱绘制两张直方图，使两者的形状可以比较，而不是分别缩放到各自的范围。

# %%
overall_returns = baseline_returns[active_mask]
crisis_returns = baseline_returns[return_regime == "Crisis"]
overall_var_95 = float(np.quantile(overall_returns, 0.05))
crisis_var_95 = float(np.quantile(crisis_returns, 0.05))
overall_cvar_95 = float(overall_returns[overall_returns <= overall_var_95].mean())
crisis_cvar_95 = float(crisis_returns[crisis_returns <= crisis_var_95].mean())

shared_bins = np.linspace(
    min(overall_returns.min(), crisis_returns.min()),
    max(overall_returns.max(), crisis_returns.max()),
    60,
)

# %%
fig, ax = plt.subplots()
ax.hist(
    overall_returns,
    bins=shared_bins,
    density=True,
    histtype="step",
    linewidth=1.5,
    color=COLORS["neutral"],
    label="All active days",
)
ax.hist(
    crisis_returns,
    bins=shared_bins,
    density=True,
    histtype="step",
    linewidth=1.8,
    color=COLORS["negative"],
    label="Crisis days",
)
ax.axvline(overall_cvar_95, color=COLORS["neutral"], linestyle="--", linewidth=1)
ax.axvline(crisis_cvar_95, color=COLORS["negative"], linestyle="--", linewidth=1)
ax.set_xlabel("Daily strategy return")
ax.set_ylabel("Probability density")
format_pct_axis(ax, axis="x")
ax.legend(frameon=False)
add_message_title(
    ax,
    "Daily return distribution, crisis days against all active days",
    subtitle="Dashed lines mark each sample's 95% conditional value at risk",
)
show_with_alt(
    fig,
    (
        "Two step histograms of daily strategy return on a shared axis, all active days "
        "outlined in navy and crisis days in red, with each sample's 95 percent conditional "
        "value at risk marked by a dashed vertical line in its own colour. Crisis days are a "
        "subset of the active days rather than a disjoint sample, so the red distribution is "
        "drawn from observations the navy one also contains."
    ),
)

# %%
print(f"Crisis days:                 {len(crisis_returns):,}")
print(f"95% CVaR, crisis days:       {crisis_cvar_95:.2%}")
print(f"95% CVaR, all active days:   {overall_cvar_95:.2%}")
print(f"Difference:                  {(crisis_cvar_95 - overall_cvar_95) * 10_000:.0f} bps")

# %% [markdown]
# 两者实际上基本相同，而且方向与本节原本要检验的预期相反：危机状态的尾部略微*浅一些*。这是分析结果，并非测量失败；造成这种情况的是策略规则，而非市场本身。收益率曲线走平时，该规则持有债券；而收益率曲线走平恰好常见于本诊断标记为 Crisis 的条件下。因此，策略最糟糕的交易日大多并非危机日，而是持有股票、状态标签尚未跟上的日期。
#
# 有价值的解读针对的是诊断方法，而不是策略本身。根据市场构建的状态定义并不能说明策略当时持有什么资产；而在不同状态下调整敞口的策略，也未必会在状态标签所指的位置呈现风险。要找出该策略的损失实际累积在哪些时期，切片就必须跟随损失进行；下一节便会这样处理。

# %% [markdown]
# <a id="7-attribute-the-worst-calendar-drawdown"></a>
#
# ## 7. 归因最严重的日历回撤
#
# 复合计算时简单收益无法直接相加，而对数收益可以。因此，按状态对 $\log(1+r_t)$ 求和，就能对峰谷增长比率进行精确、可加的归因。

# %%
running_peak = np.maximum.accumulate(np.r_[1.0, baseline_growth])[1:]
drawdown = baseline_growth / running_peak - 1
trough_index = int(np.argmin(drawdown))
peak_index = int(np.argmax(baseline_growth[: trough_index + 1]))
episode_mask = np.zeros(len(dates), dtype=bool)
episode_mask[peak_index + 1 : trough_index + 1] = True

episode_frame = pl.DataFrame(
    {
        "regime": return_regime[episode_mask],
        "log_return": np.log1p(baseline_returns[episode_mask]),
    }
)
attribution = (
    episode_frame.group_by("regime")
    .agg(pl.len().alias("days"), pl.col("log_return").sum().alias("log_return_contribution"))
    .sort("log_return_contribution")
)
assert np.isclose(
    attribution["log_return_contribution"].sum(),
    np.log(baseline_growth[trough_index] / baseline_growth[peak_index]),
)

# %%
fig, ax = plt.subplots()
colors = [
    COLORS["negative"] if value < 0 else COLORS["positive"]
    for value in attribution["log_return_contribution"]
]
ax.barh(attribution["regime"], attribution["log_return_contribution"], color=colors)
ax.axvline(0, color=COLORS["neutral"], linewidth=0.8)
ax.set_xlabel("Additive log-return contribution")
ax.set_ylabel("Volatility and trend state")
format_pct_axis(ax, axis="x")
add_message_title(
    ax,
    "Contribution to the worst drawdown, by state",
    subtitle=f"Peak {dates[peak_index]} to trough {dates[trough_index]}; contributions sum exactly",
)
show_with_alt(
    fig,
    (
        "Horizontal bar chart of each state's additive contribution to the worst drawdown, in "
        "log return, one bar per state. Log returns are used because they add across "
        "sessions, which is what allows the drawdown to be decomposed by state at all; the "
        "same decomposition in simple returns would not sum to the total."
    ),
)

# %%
print(f"Worst drawdown: {dates[peak_index]} to {dates[trough_index]}, {drawdown[trough_index]:.1%}")
print(f"Sessions in the episode: {int(episode_mask.sum()):,}")

# %% [markdown]
# 由于对数收益具有可加性，每根柱精确表示市场处于相应条件时累积的峰谷损失份额——上面的断言会检查各项是否加总为该阶段自身的对数增长比，确保没有遗漏。柱状条并不能证明该条件导致了损失。其中两种状态比其他状态更常见，因此柱子更长可能只是因为天数更多。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **状态标签必须在其所标记的收益发生前就已可知。** 日期 $t$ 的波动率和趋势数值使用截至 $t-1$ 的收盘价，并分别与自身历史中位数而非全样本中位数比较；生成的标签还会在连接前向后移动一根柱。若缺少其中任何一步，状态都会部分依赖它本应解释的收益，从而产生看似显著、实则毫无意义的结果。
# 2. **解读条件统计量时，务必同时查看样本量。** 将一段业绩记录分成四类，证据也随之分成四份。无论实际表现是否有变化，每个切片的样本越少，最高与最低切片之间的差距就越大。
# 3. **在切片内计算的回撤，并非任何人实际经历过的路径。** 将某状态下分散的日期复合起来，会得到一条没有任何账户经历过的曲线。它可以公平地比较不同状态，却无法准确描述投资者的实际经历。
# 4. **市场条件并不能描述策略敞口。** 收益率曲线走平时会转向债券的规则，很少在股票市场危机日持仓并承受损失；因此这里的危机尾部并不比普通时期更糟。按市场状态切片回答的是“市场何时出现了这种情况”，而不是“该策略何时亏了钱”。
# 5. **用对数收益归因复合损失。** 简单收益不可加，因此按状态将其加总后，无法与被拆解的损失核对。对数收益则可以精确相加，这正是第7节断言得以成立的原因。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 一个样本分成四种状态，每个切片的统计量都是点估计，没有置信区间。本 notebook 展示了天数而不是置信带，因为状态定义中的重叠窗口依赖会使简单的置信区间失效。
# - 样本中的十只基金目前仍然存在，因此这里无法消除幸存者偏差。
# - 所有状态都根据同一指数 SPY 构建。若使用不同的市场条件代理指标，日期标签和每个条件统计值都会改变。
# - 宏观序列使用当前快照，而非当时实际发布的数据记录，因此历史日期使用的利差值可能已经被修订。
#
# **下一步：** `11_sharpe_ratio_inference` 将为本 notebook 作为点估计使用的整体 Sharpe 比率给出区间；`14_cost_sensitivity` 则会在不同费用假设下重新运行该基准。
