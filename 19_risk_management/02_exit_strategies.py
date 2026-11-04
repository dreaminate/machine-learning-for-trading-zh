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
# <a id="exit-strategies-for-risk-management"></a>
#
# # 风险管理的退出策略
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 使用真实 ETF 数据，比较用于保护利润和限制损失的退出策略：固定止损、移动止损、ATR 缩放波动率退出、机器学习退出信号及混合组合。我们衡量止损触发频率、胜率，以及损失控制与可避免频繁交易之间的权衡。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 实现固定止损和移动止损规则
# - 设计按 ATR 缩放的波动率自适应退出规则
# - 根据策略实际 MAE/MFE 走势校准止损
# - 在同一组交易上比较规则型、机器学习驱动型和混合退出策略
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
# - 第19.4节：回撤、路径风险与恢复时间
# - 第19.7节：不产生泄漏的自适应风险控制
#
# <a id="prerequisites"></a>
#
# ## 前置条件
# - 熟悉 OHLCV 价格柱、ATR 和简单分类指标
# - 能够从胜率和反复止损风险的角度解读止损权衡
#
# **配套内容**：机器学习双模型入场/退出架构见
# [`08_ml_exit_signals`](08_ml_exit_signals.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""比较固定止损、移动止损和波动率调整退出规则。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from ml4t.backtest import risk
from ml4t.backtest.analytics import MAEMFEAnalyzer
from ml4t.backtest.types import Trade
from ml4t.diagnostic.config import (
    BarrierAnalysisSettings,
    BarrierColumnSettings,
    BarrierConfig,
)
from ml4t.diagnostic.evaluation import BarrierAnalysis
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SEED = 42
LABEL_HORIZON = 5
SYMBOL = "SPY"
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
N_TRADES = 100
ADVERSE_MOVE_THRESHOLD = -0.02
TEST_FRACTION = 0.30

# %% [markdown]
# 各项设置的作用：
#
# - `SYMBOL`、`START_DATE` 和 `END_DATE` 固定所有退出规则使用的价格序列。时间窗口覆盖2020年回撤阶段，这是止损规则发挥作用或造成损失的关键时期。
# - `LABEL_HORIZON` 指机器学习部分向前查看多少个交易时段，以判断某根价格柱之后是否出现不利变动。它也决定清除窗口：测试边界前会删除相同数量的行，因为每个训练标签都向前读取这么多期，否则会与首个测试特征重叠。
# - `ADVERSE_MOVE_THRESHOLD` 是该预测区间内被视为不利变动的幅度，并定义分类器的正类。阈值越不极端，类别分布越均衡，但信号价值也越低。
# - `TEST_FRACTION` 是按时间顺序留作测试的样本比例。
# - `N_TRADES` 是抽取的入场日期数量，决定所有已报告平均收益的精度：表中标准误差随其平方根增大而缩小，但按当前数量计算，标准误差仍大于策略间的差异。
# - `SEED` 固定入场日期和模型拟合结果，使重复运行能够复现同一组交易。

# %% [markdown]
# <a id="1-data-preparation"></a>
#
# ## 1. 数据准备

# %%
print(f"Loading {SYMBOL} data from canonical source...")
etf_data = load_etfs()

# 筛选 SPY 和日期范围
df = etf_data.filter(
    (pl.col("symbol") == SYMBOL)
    & (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
).sort("timestamp")

print(f"Loaded {len(df):,} daily bars")

# %%
OUTPUT_DIR = get_output_dir(19, "exit_strategies")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="price-and-volatility-features"></a>
#
# ### 价格与波动率特征
#
# 退出规则需要从价格序列中获得三类信息：价格通常每日波动多大，用于按波动率缩放止损；用于机器学习特征的趋势背景；以及其他所有计算所依赖的原始收益。
#
# **平均真实波幅（ATR）**是止损规则使用的波动率指标。它不只计算最高价减最低价，而是在三种距离中取最大值：当日最高价与最低价的区间，以及当日最高价、最低价分别相对昨日收盘价的距离。这样，跨交易时段的跳空会被视为价格变动，而不会完全遗漏。

# %%
df = df.with_columns(
    [
        (pl.col("close").pct_change()).alias("returns"),
        (pl.col("close").pct_change(5)).alias("returns_5d"),
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("close").shift(1)).abs(),
            (pl.col("low") - pl.col("close").shift(1)).abs(),
        )
        .rolling_mean(14)
        .alias("atr_14"),
        pl.col("close").pct_change().rolling_std(20).alias("volatility_20"),
        pl.col("close").rolling_mean(20).alias("sma_20"),
        pl.col("close").rolling_mean(50).alias("sma_50"),
    ]
)

# %% [markdown]
# <a id="relative-strength-index"></a>
#
# ### 相对强弱指数
#
# 最后一项特征是相对强弱指数（RSI），它比较近期上涨幅度的平均值与近期下跌幅度的平均值，并将比值映射到0至100的区间。在机器学习部分，它用于衡量近期交易方向的偏向程度。

# %%
df = df.with_columns(
    [
        pl.when(pl.col("returns") > 0).then(pl.col("returns")).otherwise(0).alias("gain"),
        pl.when(pl.col("returns") < 0).then(-pl.col("returns")).otherwise(0).alias("loss"),
    ]
)

df = df.with_columns(
    [
        pl.col("gain").rolling_mean(14).alias("avg_gain"),
        pl.col("loss").rolling_mean(14).alias("avg_loss"),
    ]
)

df = df.with_columns(
    [
        (100 - 100 / (1 + pl.col("avg_gain") / pl.col("avg_loss"))).alias("rsi_14"),
    ]
)

df = df.drop_nulls()
print(f"After indicators: {len(df):,} bars")

# %% [markdown]
# 一个共用辅助函数确保手工模拟记录交易级退出信息时口径一致。


# %%
def build_exit_result(
    entry_idx: int,
    exit_idx: int,
    entry_price: float,
    exit_price: float,
    exit_type: str,
    extra: dict | None = None,
) -> dict:
    """为模拟部分创建标准退出记录。"""
    result = {
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "return": (exit_price / entry_price) - 1,
        "exit_type": exit_type,
        "holding_days": exit_idx - entry_idx,
    }
    if extra:
        result.update(extra)
    return result


# %% [markdown]
# 共用的 OHLC 判定逻辑明确规定了跳空处理方式和同一价格柱内的触发顺序，适用于所有固定障碍模拟。


# %%
def long_barrier_fill(
    open_price: float,
    high_price: float,
    low_price: float,
    stop_price: float,
    take_profit_price: float,
) -> tuple[float, str] | None:
    """返回单根 OHLC 价格柱上考虑跳空的多头障碍成交结果。"""
    if open_price <= stop_price:
        return open_price, "stop_loss"
    if open_price >= take_profit_price:
        return open_price, "take_profit"

    stop_hit = low_price <= stop_price
    take_profit_hit = high_price >= take_profit_price
    if stop_hit:
        # 日线无法显示最高价和最低价哪个先出现。
        # 两者同时触及时采用保守的止损优先约定。
        return stop_price, "stop_loss"
    if take_profit_hit:
        return take_profit_price, "take_profit"
    return None


# %% [markdown]
# <a id="reading-a-set-of-trade-outcomes"></a>
#
# ### 解读一组交易结果
#
# 下方每项比较都是有限笔交易的均值，且交易收益存在足够大的离散度，因此两种策略看似显著的差异可能纯属偶然。辅助函数同时报告各均值的标准误——样本标准差除以交易笔数的平方根——以便根据各行自身的估计精度解读差异。若差距小于几个标准误，就不能视为有结论的结果。


# %%
def summarize_trades(results: list[dict]) -> dict:
    """返回平均交易收益及其标准误、胜率和交易次数。"""
    returns = np.array([r["return"] for r in results], dtype=float)
    n = len(returns)
    return {
        "n_trades": n,
        "mean_return_pct": returns.mean() * 100,
        "stderr_pct": returns.std(ddof=1) / np.sqrt(n) * 100 if n > 1 else float("nan"),
        "win_rate_pct": float((returns > 0).mean() * 100),
    }


# %% [markdown]
# <a id="2-fixed-take-profit--stop-loss"></a>
#
# ## 2. 固定止盈/止损
#
# 最简单的退出策略：当价格触及固定百分比目标位或止损位时退出。


# %% [markdown]
# 固定止损配置包含两个策略参数：可接受的损失幅度和止盈目标。


# %%
@dataclass
class FixedExitConfig:
    """固定止盈/止损配置。"""

    take_profit_pct: float = 0.05  # 5% 止盈
    stop_loss_pct: float = 0.02  # 2% 止损


# %% [markdown]
# 模拟器将止损和止盈目标视为从入场收盘起就挂出的订单。隔夜跳空在下一次开盘时成交；日内触及障碍价时按该价成交。若同一日线同时触及止损和止盈，则采用保守的“止损优先”约定，处理无法观察的先后顺序。


# %%
def simulate_fixed_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    entry_indices: np.ndarray,
    config: FixedExitConfig,
    max_holding_days: int = 20,
) -> list[dict]:
    """模拟固定止盈和止损退出。"""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        tp_price = entry_price * (1 + config.take_profit_pct)
        sl_price = entry_price * (1 - config.stop_loss_pct)
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = long_barrier_fill(opens[i], highs[i], lows[i], sl_price, tp_price)
            if fill is not None:
                exit_idx = i
                exit_price, exit_type = fill
                break

        results.append(build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type))

    return results


# %% [markdown]
# <a id="entry-dates-chosen-at-random-on-purpose"></a>
#
# ### 有意随机选择入场日期
#
# 下方入场日期从样本中均匀随机抽取，而非由信号生成。这正是该比较所需的控制条件：退出规则的任务是在持仓建立后管理它；若入场本身带有优势，规则可能只是碰巧在有利时点退出，从而显得表现良好。随机入场在两个方向上都没有优势，因此规则间的差异才来自规则本身。

# 但随机入场无法提高比较精度。每条规则都在同一组有限交易上评估，因此表格会报告每个均值的标准误。

# %%
entry_indices = np.sort(np.random.choice(range(50, len(df) - 50), size=N_TRADES, replace=False))

prices = df["close"].to_numpy()
opens = df["open"].to_numpy()
highs = df["high"].to_numpy()
lows = df["low"].to_numpy()
# 将时间戳统一到同一精度：不同单位的两个 datetime64 值可能比较相等但哈希值不同；
# 机器学习部分会将这些时间戳用作字典键。
bar_timestamps = df["timestamp"].to_numpy().astype("datetime64[ns]")

configs = [
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.01),  # 紧止损
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.02),  # 中等止损
    FixedExitConfig(take_profit_pct=0.05, stop_loss_pct=0.03),  # 宽止损
]

results_by_config = {}
for config in configs:
    results = simulate_fixed_exits(prices, opens, highs, lows, entry_indices, config)
    results_by_config[f"SL={config.stop_loss_pct:.0%}"] = results

# %% [markdown]
# 汇总表将止损、止盈和超时退出分开统计，因为收紧止损的影响最清楚地体现在这里。给定价格路径后，退出类型的计数近乎确定：止损越紧，触发越频繁，三列之间便会出现明显且可靠的变化。平均收益则没有同样清晰的规律，因此旁边同时列出其标准误。

# %%
fixed_summary_rows = []
for name, results in results_by_config.items():
    exit_types = [r["exit_type"] for r in results]
    fixed_summary_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "take_profits": exit_types.count("take_profit"),
            "stop_losses": exit_types.count("stop_loss"),
            "timeouts": exit_types.count("timeout"),
        }
    )
fixed_summary_df = pl.DataFrame(fixed_summary_rows).with_columns(pl.exclude("config").round(2))
fixed_summary_df

# %%
# 按止损配置保存交易收益分布，供图19.4的发布脚本使用。
fixed_returns_rows = []
for name, results in results_by_config.items():
    for r in results:
        fixed_returns_rows.append({"config": name, "return_pct": r["return"] * 100})
pl.DataFrame(fixed_returns_rows).write_parquet(OUTPUT_DIR / "fixed_stop_loss_returns.parquet")

# %% [markdown]
# 三个面板均使用基于合并收益一次性确定的分箱。统一分箱边界和坐标轴范围，使分布形状和尾部质量可以比较。

# %%
pooled_fixed_returns = np.concatenate(
    [
        np.asarray([result["return"] * 100 for result in results], dtype=float)
        for results in results_by_config.values()
    ]
)
pooled_range = float(np.ptp(pooled_fixed_returns))
histogram_padding = 0.02 * pooled_range
histogram_start = float(pooled_fixed_returns.min() - histogram_padding)
histogram_end = float(pooled_fixed_returns.max() + histogram_padding)
histogram_size = (histogram_end - histogram_start) / 30

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=list(results_by_config.keys()),
    shared_xaxes=True,
    shared_yaxes=True,
)

# %% [markdown]
# 对齐后的面板反映的是分布差异，而非 Plotly 为各面板自动分箱所引入的变化。

# %%
stop_colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]
for i, ((name, results), color) in enumerate(
    zip(results_by_config.items(), stop_colors, strict=True), 1
):
    returns = [r["return"] * 100 for r in results]
    fig.add_trace(
        go.Histogram(
            x=returns,
            xbins={"start": histogram_start, "end": histogram_end, "size": histogram_size},
            name=name,
            marker_color=color,
        ),
        row=1,
        col=i,
    )
    fig.update_xaxes(
        title_text="Trade return (%)", range=[histogram_start, histogram_end], row=1, col=i
    )
    fig.update_yaxes(title_text="Trades" if i == 1 else None, row=1, col=i)

fig.update_layout(
    title={
        "text": "Stop width reshapes realized trade outcomes"
        "<br><sup>All panels use 30 bins derived from the pooled returns</sup>"
    },
    height=400,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Three histograms of trade returns, one per stop-loss width, on shared axes. The tightest stop produces a tall spike of small losses at its stop level; wider stops spread that mass into a broader distribution with a longer left tail.",
)

# %% [markdown]
# <a id="3-trailing-stop-loss"></a>
#
# ## 3. 移动止损
#
# 移动止损会随价格上涨而上移，在持仓朝有利方向变化时锁定利润。


# %% [markdown]
# 移动止损设置将初始保护水平与相对于最高水位的跟踪距离分开。


# %%
@dataclass
class TrailingStopConfig:
    """移动止损配置。"""

    initial_stop_pct: float = 0.02  # 初始止损距离
    trail_pct: float = 0.015  # 跟踪距离


def trailing_stop_fill(open_price: float, low_price: float, stop_price: float) -> float | None:
    """若触及挂出的移动止损价，则返回考虑跳空的成交结果。"""
    if open_price <= stop_price:
        return open_price
    if low_price <= stop_price:
        return stop_price
    return None


# %% [markdown]
# 移动止损模拟器先应用当日已挂出的止损，再使用当日新高收紧次日止损。这避免了假定日线中的最高价和最低价孰先孰后的未知顺序。


# %%
def simulate_trailing_stops(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    entry_indices: np.ndarray,
    config: TrailingStopConfig,
    max_holding_days: int = 50,
) -> list:
    """模拟随最高水位逐步上移的移动止损。"""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        highest_since_entry = entry_price
        stop_price = entry_price * (1 - config.initial_stop_pct)
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = trailing_stop_fill(opens[i], lows[i], stop_price)
            if fill is not None:
                exit_idx = i
                exit_price = fill
                exit_type = "trailing_stop"
                break

            if highs[i] > highest_since_entry:
                highest_since_entry = highs[i]
                stop_price = max(stop_price, highest_since_entry * (1 - config.trail_pct))

        extra = {"highest_seen": highest_since_entry, "final_stop": stop_price}
        results.append(
            build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type, extra)
        )

    return results


# %%
trailing_configs = [
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.01),  # 紧跟踪
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.02),  # 中等跟踪
    TrailingStopConfig(initial_stop_pct=0.02, trail_pct=0.03),  # 宽跟踪
]

trailing_results = {}
for config in trailing_configs:
    results = simulate_trailing_stops(prices, opens, highs, lows, entry_indices, config)
    trailing_results[f"Trail={config.trail_pct:.0%}"] = results

# 与固定止损比较。
fixed_results = simulate_fixed_exits(
    prices,
    opens,
    highs,
    lows,
    entry_indices,
    FixedExitConfig(take_profit_pct=0.10, stop_loss_pct=0.02),
)

# %% [markdown]
# 价格朝有利方向变动后，移动止损会逐步上移。比较结果展示了较紧和较宽的跟踪距离如何在更快保护利润与留出更多回撤恢复空间之间取舍。

# %%
trailing_rows = []
for name, results in list(trailing_results.items()) + [("Fixed SL/TP (baseline)", fixed_results)]:
    trailing_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "avg_hold_days": float(np.mean([r["holding_days"] for r in results])),
        }
    )
trailing_summary_df = pl.DataFrame(trailing_rows).with_columns(pl.exclude("config").round(2))
trailing_summary_df

# %% [markdown]
# <a id="4-volatility-adjusted-stops-atr-based"></a>
#
# ## 4. 波动率调整止损（基于 ATR）
#
# 基于 ATR 的止损会适应市场波动：在高波动市场使用较宽止损，在平静市场使用较紧止损。


# %% [markdown]
# ATR 配置决定在下行和上行方向分别允许多少个波动率单位。


# %%
@dataclass
class ATRStopConfig:
    """基于 ATR 的止损配置。"""

    atr_multiplier: float = 2.0  # 止损 = 入场价 - N * ATR
    take_profit_multiplier: float = 3.0  # 止盈 = 入场价 + N * ATR


# %% [markdown]
# ATR 退出沿用固定止损的同一障碍判定逻辑，但会根据当前波动率重新缩放两个障碍位。


# %%
def simulate_atr_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    atr: np.ndarray,
    entry_indices: np.ndarray,
    config: ATRStopConfig,
    max_holding_days: int = 30,
) -> list:
    """使用按波动率缩放的障碍位模拟 ATR 退出。"""
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        current_atr = atr[entry_idx]
        stop_price = entry_price - config.atr_multiplier * current_atr
        tp_price = entry_price + config.take_profit_multiplier * current_atr
        exit_idx = window_end
        exit_price = prices[window_end]
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            fill = long_barrier_fill(opens[i], highs[i], lows[i], stop_price, tp_price)
            if fill is not None:
                exit_idx = i
                exit_price, exit_type = fill
                break

        extra = {
            "atr_at_entry": current_atr,
            "stop_distance_pct": (entry_price - stop_price) / entry_price,
        }
        results.append(
            build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type, extra)
        )

    return results


# %%
# 模拟基于 ATR 的退出。
atr = df["atr_14"].to_numpy()

atr_configs = [
    ATRStopConfig(atr_multiplier=1.5, take_profit_multiplier=2.0),  # 紧
    ATRStopConfig(atr_multiplier=2.0, take_profit_multiplier=3.0),  # 中等
    ATRStopConfig(atr_multiplier=3.0, take_profit_multiplier=4.0),  # 宽
]

atr_results = {}
for config in atr_configs:
    results = simulate_atr_exits(prices, opens, highs, lows, atr, entry_indices, config)
    atr_results[f"ATR×{config.atr_multiplier}"] = results

# %% [markdown]
# 实现波动率升高时，ATR 缩放止损会自动放宽；市场平静时则会收紧。止损距离的标准差显示了在同一配置内该规则的自适应程度。

# %%
atr_rows = []
for name, results in atr_results.items():
    stop_distances = [r["stop_distance_pct"] * 100 for r in results]
    atr_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "avg_stop_distance_pct": float(np.mean(stop_distances)),
            "stop_distance_std_pct": float(np.std(stop_distances)),
        }
    )
atr_summary_df = pl.DataFrame(atr_rows).with_columns(pl.exclude("config").round(2))
atr_summary_df

# %%
# 可视化止损距离随波动率的变化。
fig = go.Figure()

for (name, results), color in zip(atr_results.items(), stop_colors, strict=True):
    stop_distances = [r["stop_distance_pct"] * 100 for r in results]
    fig.add_trace(go.Box(y=stop_distances, name=name, marker_color=color, line_color=color))

fig.update_layout(
    title="ATR scaling makes stop distance state-dependent",
    xaxis_title="ATR multiplier",
    yaxis_title="Stop Distance (%)",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Box plots of stop distance in percent, one box per ATR multiplier. Each successive multiplier shifts the whole distribution wider, and the spread between the quartiles widens with it.",
)

# %% [markdown]
# <a id="5-ml-based-exit-signals"></a>
#
# ## 5. 基于机器学习的退出信号
#
# 到目前为止的规则都是对价格作出反应：损失发生后止损才会触发。理论上，模型可以识别此前预示不利变动的条件，从而更早发出信号。本节将检验这一主张。
#
# 分类器对每根价格柱回答一个问题：未来的收盘价跌幅是否超过 `ADVERSE_MOVE_THRESHOLD`，并在接下来的 `LABEL_HORIZON` 个交易时段内发生？其输入为上方构建的技术特征，输出为概率，退出规则则对该概率设置阈值。
#
# 设置中有三点比模型选择更重要，下文会逐一明确处理：按时间顺序划分数据，剔除与测试窗口重叠的训练行，并将每个概率信号延迟到最早可实际交易的时段。

# %%
df_ml = df.with_columns(
    [
        # 目标：未来5日内价格下跌超过2%
        (pl.col("close").shift(-LABEL_HORIZON) / pl.col("close") - 1 < ADVERSE_MOVE_THRESHOLD)
        .cast(pl.Int32)
        .alias("target"),
        # 特征
        pl.col("returns").alias("ret_1d"),
        pl.col("returns_5d").alias("ret_5d"),
        (pl.col("close").pct_change(10)).alias("ret_10d"),
        (pl.col("close").pct_change(20)).alias("ret_20d"),
        pl.col("volatility_20").alias("vol_20d"),
        pl.col("rsi_14").alias("rsi"),
        ((pl.col("close") - pl.col("sma_20")) / pl.col("sma_20")).alias("dist_sma20"),
        ((pl.col("close") - pl.col("sma_50")) / pl.col("sma_50")).alias("dist_sma50"),
        (pl.col("volume") / pl.col("volume").rolling_mean(20)).alias("vol_ratio"),
    ]
).drop_nulls()

# %% [markdown]
# 九个特征包括四种周期的收益、实现波动率、相对强弱指数、价格与两条移动平均线的距离，以及成交量相对于近期均值的比例。`08_ml_exit_signals` 构建了入场和退出双模型架构；此处的模型只预测退出信号。

# %%
FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_20d",
    "rsi",
    "dist_sma20",
    "dist_sma50",
    "vol_ratio",
]

print(f"ML dataset: {len(df_ml):,} samples")
print(f"Target rate: {df_ml['target'].mean() * 100:.1f}% (adverse moves)")

# %% [markdown]
# <a id="split-chronologically-and-purge-the-overlap"></a>
#
# ### 按时间顺序划分，并清除重叠标签
#
# 数据按日期划分，绝不随机切分，因为看过明天数据的模型不能再用明天来评估。但仅此还不够：最后一根训练价格柱的标签需要读取未来若干个交易时段的收盘价，而这些日期可能落入测试期，使训练行携带测试窗口信息。在边界前删除 `LABEL_HORIZON` 行（即清除重叠）后，所有训练结果才会严格早于首个测试特征。

# %%
df_pd = df_ml.to_pandas()
test_start = int(len(df_pd) * (1 - TEST_FRACTION))
train_end = test_start - LABEL_HORIZON

X_train = df_pd[FEATURES].iloc[:train_end]
y_train = df_pd["target"].iloc[:train_end]
X_test = df_pd[FEATURES].iloc[test_start:]
y_test = df_pd["target"].iloc[test_start:]
test_timestamps = df_pd["timestamp"].iloc[test_start:].to_numpy().astype("datetime64[ns]")

print(f"Train: {len(X_train):,} samples, Purged: {LABEL_HORIZON}, Test: {len(X_test):,} samples")

# %%
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=SEED,
)
model.fit(X_train_scaled, y_train)

# 预测值
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba > 0.5).astype(int)
test_auc = roc_auc_score(y_test, y_pred_proba)

# 评估
print("\nModel Performance (Test Set):")
print(f"AUC-ROC: {test_auc:.3f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Hold", "Exit Signal"]))

# %% [markdown]
# 在按时间扩展的训练折上重新计算平均不纯度下降。测试期保持不动；不同训练折上的离散程度显示各特征归因在不同训练样本中的稳定性。

# %%
importance_rows = []
importance_splitter = TimeSeriesSplit(n_splits=5, gap=LABEL_HORIZON)
for fold, (fold_fit_idx, _) in enumerate(importance_splitter.split(X_train), start=1):
    fold_scaler = StandardScaler()
    X_fold_scaled = fold_scaler.fit_transform(X_train.iloc[fold_fit_idx])
    fold_model = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=SEED,
    )
    fold_model.fit(X_fold_scaled, y_train.iloc[fold_fit_idx])
    importance_rows.extend(
        {
            "fold": fold,
            "feature": feature,
            "importance": float(importance),
        }
        for feature, importance in zip(FEATURES, fold_model.feature_importances_, strict=True)
    )

importance_summary = (
    pl.DataFrame(importance_rows)
    .group_by("feature")
    .agg(
        pl.col("importance").mean().alias("mean_importance"),
        pl.col("importance").std().alias("std_importance"),
    )
    .sort("mean_importance")
)

# %%
fig = go.Figure(
    go.Bar(
        x=importance_summary["mean_importance"].to_list(),
        y=importance_summary["feature"].to_list(),
        orientation="h",
        error_x={
            "type": "data",
            "array": importance_summary["std_importance"].to_list(),
            "visible": True,
        },
        marker_color=COLORS["blue"],
    )
)
fig.update_layout(
    title={
        "text": "Exit-signal importance varies across training vintages"
        "<br><sup>Mean decrease in impurity across five expanding chronological folds; "
        "error bars show +/-1 SD</sup>"
    },
    xaxis_title="Mean decrease in impurity",
    yaxis_title="Feature",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Horizontal bars of mean decrease in impurity per feature with error bars across five chronological folds. The bars are of similar length and the error bars are wide relative to the differences between them.",
)


# %% [markdown]
# 退出概率按时间戳而非行号索引。映射会将基于收盘数据计算的概率延迟到下一交易时段开盘。没有样本外执行信号的价格柱不会触发机器学习退出。


# %%
def ml_exit_triggered(
    proba_by_ts: dict,
    idx: int,
    exit_threshold: float,
    bar_timestamps: np.ndarray,
) -> bool:
    """若价格柱包含基于前一收盘计算且超过阈值的退出信号，则返回 True。"""
    proba = proba_by_ts.get(bar_timestamps[idx])
    return proba is not None and proba > exit_threshold


# %% [markdown]
# 机器学习退出模拟器将较高的不利变动概率视为提前退出信号。


# %%
def simulate_ml_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    proba_by_ts: dict,
    entry_indices: np.ndarray,
    bar_timestamps: np.ndarray,
    exit_threshold: float = 0.5,
    max_holding_days: int = 30,
) -> list:
    """
    根据机器学习预测模拟退出。

    若前一收盘时计算的不利变动概率超过阈值，
    则在下一交易时段开盘退出。
    仅模拟测试期内的入场。
    """
    results = []

    for entry_idx in entry_indices:
        window_end = min(entry_idx + max_holding_days, len(prices) - 1)
        entry_price = prices[entry_idx]
        exit_idx = window_end
        exit_type = "timeout"

        for i in range(entry_idx + 1, window_end + 1):
            if ml_exit_triggered(proba_by_ts, i, exit_threshold, bar_timestamps):
                exit_idx = i
                exit_price = opens[i]
                exit_type = "ml_signal"
                break
        else:
            exit_price = prices[exit_idx]

        results.append(build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type))

    return results


# %% [markdown]
# <a id="delay-each-signal-to-the-session-it-could-first-be-traded-on"></a>
#
# ### 将每个信号延迟到最早可交易的时段
#
# 根据今日收盘价计算的概率只能在明日开盘后用于交易，因此在任何模拟读取前，每个概率都会向前延迟一个交易时段。映射按时间戳而非行号建立，因为 `df_ml` 删除了预热期和远期标签行，索引已不再与 `df` 一致；若按位置映射，就会悄悄将信号归到错误日期。

# %%
bar_index_by_timestamp = {timestamp: i for i, timestamp in enumerate(bar_timestamps)}
proba_by_ts = {}
for signal_timestamp, probability in zip(test_timestamps, y_pred_proba, strict=True):
    signal_idx = bar_index_by_timestamp[signal_timestamp]
    if signal_idx + 1 < len(bar_timestamps):
        proba_by_ts[bar_timestamps[signal_idx + 1]] = probability

test_cutoff_ts = min(proba_by_ts)
test_entries = entry_indices[bar_timestamps[entry_indices] >= test_cutoff_ts]

ml_results = {}
for threshold in [0.3, 0.5, 0.7]:
    results = simulate_ml_exits(
        prices, opens, proba_by_ts, test_entries, bar_timestamps, exit_threshold=threshold
    )
    if results:
        ml_results[f"ML (p>{threshold})"] = results

# 基线：不使用机器学习退出（仅按时限退出）
baseline_results = simulate_ml_exits(
    prices,
    opens,
    {},  # 空映射表示没有价格柱会触发机器学习退出
    test_entries,
    bar_timestamps,
    exit_threshold=2.0,  # 永不触发
)

if baseline_results:
    ml_results["No Exit Signal"] = baseline_results

# %% [markdown]
# 概率阈值越低，机器学习规则触发越频繁；阈值越高，则更容易退回到时间退出。阈值是用于权衡覆盖率与信号质量的调节旋钮。

# %%
ml_rows = []
for name, results in ml_results.items():
    exit_types = [r["exit_type"] for r in results]
    ml_rows.append(
        {
            "config": name,
            **summarize_trades(results),
            "ml_exits": exit_types.count("ml_signal"),
            "timeouts": exit_types.count("timeout"),
        }
    )
ml_summary_df = pl.DataFrame(ml_rows).with_columns(pl.exclude("config").round(2))
ml_summary_df

# %% tags=["results"]
display(
    Markdown(
        f"The chronological test AUC is {test_auc:.3f}. Lower thresholds fire on more bars, "
        "while higher thresholds defer more trades to the time exit. These threshold results "
        "are a descriptive sensitivity analysis on one test interval, not a second round of "
        "model selection."
    )
)

# %% [markdown]
# <a id="6-combining-exit-strategies"></a>
#
# ## 6. 组合退出策略
#
# 实际中可组合多种退出信号：
# - 止损以保护下行
# - 止盈以锁定上行收益
# - 移动止损以锁定利润
# - 机器学习信号以识别市场状态

# %% [markdown]
# 混合策略展示了固定止损、移动止损和机器学习退出如何共同决定最终路径。


# %%
@dataclass
class HybridExitConfig:
    """组合退出策略配置。"""

    # 固定止损
    initial_stop_pct: float = 0.02
    take_profit_pct: float = 0.06

    # 移动止损
    enable_trailing: bool = True
    trail_pct: float = 0.015

    # 机器学习
    enable_ml: bool = True
    ml_threshold: float = 0.5


# %% [markdown]
# 模拟器按优先级顺序评估各障碍条件，因此可以将每次退出归因于具体触发项。


# %%
def hybrid_bar_fill(
    open_price: float,
    high_price: float,
    low_price: float,
    stop_price: float,
    take_profit_price: float,
    ml_exit: bool,
    stop_type: str,
) -> tuple[float, str] | None:
    """按照文档规定的优先级，返回第一个可执行的混合退出结果。"""
    if open_price <= stop_price:
        return open_price, stop_type
    if open_price >= take_profit_price:
        return open_price, "take_profit"
    if ml_exit:
        return open_price, "ml_signal"
    if low_price <= stop_price:
        return stop_price, stop_type
    if high_price >= take_profit_price:
        return take_profit_price, "take_profit"
    return None


# %% [markdown]
# 单笔交易辅助函数负责处理事件顺序。将其单独实现后，组合层面的模拟器就能以清晰方式遍历入场时间戳。


# %%
def simulate_one_hybrid_exit(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    proba_by_ts: dict | None,
    entry_idx: int,
    config: HybridExitConfig,
    bar_timestamps: np.ndarray,
    max_holding_days: int,
) -> dict:
    """按照混合事件顺序约定模拟一笔交易。"""
    window_end = min(entry_idx + max_holding_days, len(prices) - 1)
    entry_price = prices[entry_idx]
    highest_since_entry = entry_price
    initial_stop_price = entry_price * (1 - config.initial_stop_pct)
    stop_price = initial_stop_price
    tp_price = entry_price * (1 + config.take_profit_pct)
    exit_idx, exit_price, exit_type = window_end, prices[window_end], "timeout"

    for i in range(entry_idx + 1, window_end + 1):
        ml_exit = (
            config.enable_ml
            and proba_by_ts is not None
            and ml_exit_triggered(proba_by_ts, i, config.ml_threshold, bar_timestamps)
        )
        is_trailing = config.enable_trailing and stop_price > initial_stop_price
        stop_type = "trailing_stop" if is_trailing else "stop_loss"
        fill = hybrid_bar_fill(
            opens[i], highs[i], lows[i], stop_price, tp_price, ml_exit, stop_type
        )
        if fill is not None:
            exit_idx, (exit_price, exit_type) = i, fill
            break
        if config.enable_trailing and highs[i] > highest_since_entry:
            highest_since_entry = highs[i]
            stop_price = max(stop_price, highest_since_entry * (1 - config.trail_pct))

    return build_exit_result(entry_idx, exit_idx, entry_price, exit_price, exit_type)


# %% [markdown]
# 外层模拟器对每个入场应用单笔交易约定，不会额外引入其他时点或成交方式。


# %%
def simulate_hybrid_exits(
    prices: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    proba_by_ts: dict | None,
    entry_indices: np.ndarray,
    config: HybridExitConfig,
    bar_timestamps: np.ndarray,
    max_holding_days: int = 30,
) -> list:
    """模拟组合多种信号的混合退出策略。"""
    results = []
    for entry_idx in entry_indices:
        result = simulate_one_hybrid_exit(
            prices,
            opens,
            highs,
            lows,
            proba_by_ts,
            entry_idx,
            config,
            bar_timestamps,
            max_holding_days,
        )
        results.append(result)

    return results


# %%
# 比较混合策略。
hybrid_configs = {
    "Fixed Only": HybridExitConfig(enable_trailing=False, enable_ml=False),
    "Fixed + Trailing": HybridExitConfig(enable_trailing=True, enable_ml=False),
    "Fixed + ML": HybridExitConfig(enable_trailing=False, enable_ml=True),
    "Full Hybrid": HybridExitConfig(enable_trailing=True, enable_ml=True),
}

hybrid_results = {}
for name, config in hybrid_configs.items():
    results = simulate_hybrid_exits(
        prices,
        opens,
        highs,
        lows,
        proba_by_ts,
        test_entries,
        config=config,
        bar_timestamps=bar_timestamps,
    )
    if results:
        hybrid_results[name] = results

# %%
comparison_data = []
for name, results in hybrid_results.items():
    returns = [r["return"] for r in results]
    exit_types = [r["exit_type"] for r in results]

    stats_row = summarize_trades(results)
    comparison_data.append(
        {
            "Strategy": name,
            "Mean Return": f"{stats_row['mean_return_pct']:+.2f}% ± {stats_row['stderr_pct']:.2f}",
            "Trade Return / SD": f"{np.mean(returns) / np.std(returns):.2f}",
            "Win Rate": f"{stats_row['win_rate_pct']:.1f}%",
            "Stop Losses": exit_types.count("stop_loss"),
            "Trailing Stops": exit_types.count("trailing_stop"),
            "Take Profits": exit_types.count("take_profit"),
            "ML Exits": exit_types.count("ml_signal"),
        }
    )

comparison_df = pl.DataFrame(comparison_data)
comparison_df

# %%
exit_type_colors = {
    "stop_loss": COLORS["negative"],
    "trailing_stop": COLORS["amber"],
    "take_profit": COLORS["positive"],
    "ml_signal": COLORS["blue"],
    "timeout": COLORS["neutral"],
}
exit_labels = {
    "stop_loss": "Stop Loss",
    "trailing_stop": "Trailing Stop",
    "take_profit": "Take Profit",
    "ml_signal": "ML Signal",
    "timeout": "Timeout",
}
exit_order = ["stop_loss", "trailing_stop", "take_profit", "ml_signal", "timeout"]
fig = go.Figure()
for exit_type in exit_order:
    shares = []
    for results in hybrid_results.values():
        exit_types = [result["exit_type"] for result in results]
        shares.append(exit_types.count(exit_type) / len(exit_types))
    fig.add_trace(
        go.Bar(
            x=list(hybrid_results),
            y=shares,
            name=exit_labels[exit_type],
            marker_color=exit_type_colors[exit_type],
        ),
    )

fig.update_layout(
    title="Exit composition shifts as overlays are added",
    xaxis_title="Exit policy",
    yaxis_title="Share of trades",
    yaxis_tickformat=".0%",
    barmode="stack",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Stacked bars of exit-type composition for each policy. Adding the trailing overlay converts most stop-loss and take-profit exits into trailing-stop exits; adding the ML overlay converts timeouts into signal exits.",
)

# %% [markdown]
# <a id="7-ml4t-backtest-risk-rules"></a>
#
# ## 7. ml4t-backtest 风险规则
#
# 上方手工模拟用于讲解退出规则的内部机制。生产环境中应使用 **ml4t.backtest.risk**，这是一个可组合的持仓级退出规则库。
#
# **关键概念：**
# - **PositionRule**：作用于单个持仓的规则基类
# - **RuleChain**：按顺序评估并组合多个规则
# - **AllOf/AnyOf**：以逻辑 AND/OR 方式组合规则
#
# **可用规则：**
# | 规则 | 说明 |
# |------|-------------|
# | `StopLoss` | 持仓亏损达到 N% 时退出 |
# | `TakeProfit` | 持仓盈利达到 N% 时退出 |
# | `TrailingStop` | 按固定百分比跟踪价格 |
# | `TighteningTrailingStop` | 随盈利增加收紧跟踪距离 |
# | `VolatilityStop` | 基于 ATR 的止损 |
# | `VolatilityTrailingStop` | 基于 ATR 的移动止损 |
# | `TimeExit` | 持有 N 根价格柱后退出 |
# | `SignalExit` | 根据外部信号退出 |

# %%
# 示例1：基本 StopLoss / TakeProfit 组合
#
# RuleChain 按顺序评估规则，第一个触发的规则生效

basic_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.02),  # 2% 止损
        risk.TakeProfit(pct=0.05),  # 5% 止盈
        risk.TimeExit(max_bars=20),  # 若均未触发，则持有20根价格柱后退出
    ]
)

print("Basic Exit RuleChain:")
print(f"  Rules: {[type(r).__name__ for r in basic_exit.rules]}")

# %%
# 示例2：移动止损与止盈
#
# 持仓朝有利方向移动时，移动止损会锁定利润

trailing_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.03),  # 初始3%止损（安全网）
        risk.TrailingStop(pct=0.015),  # 在峰值下方1.5%跟踪
        risk.TakeProfit(pct=0.10),  # 获利10%时止盈
        risk.TimeExit(max_bars=50),  # 最多持有50根价格柱
    ]
)

print("\nTrailing Exit RuleChain:")
print(f"  Rules: {[type(r).__name__ for r in trailing_exit.rules]}")

# %%
# 示例3：AllOf / AnyOf 组合
#
# AnyOf：任一条件为真时退出（逻辑或）
# AllOf：所有条件均为真时退出（逻辑与）

# AnyOf 示例：触及止损或止盈目标时退出
any_of_exit = risk.AnyOf(
    rules=[
        risk.StopLoss(pct=0.02),
        risk.TakeProfit(pct=0.05),
    ]
)

# AllOf 示例：仅当持有时间超限且移动止损触发时退出
# （适用于“持有10根价格柱后开始移动止损”的规则）
all_of_exit = risk.AllOf(
    rules=[
        risk.TimeExit(max_bars=10),  # 必须超过10根价格柱
        risk.TrailingStop(pct=0.02),  # 且移动止损已触发
    ]
)

print("\nComposition Patterns:")
print(f"  AnyOf (OR): {[type(r).__name__ for r in any_of_exit.rules]}")
print(f"  AllOf (AND): {[type(r).__name__ for r in all_of_exit.rules]}")

# %%
# 示例4：波动率调整退出规则
#
# VolatilityStop 使用 ATR 自适应设置止损水平

vol_exit = risk.RuleChain(
    rules=[
        risk.VolatilityStop(multiplier=2.0),  # 止损 = 入场价 - 2*ATR
        risk.TakeProfit(pct=0.08),  # 8% 止盈
        risk.TimeExit(max_bars=30),
    ]
)

print("\nVolatility-Adjusted Exit:")
print(f"  Rules: {[type(r).__name__ for r in vol_exit.rules]}")

# %%
# 示例5：TighteningTrailingStop——盈利增加时收紧跟踪止损
#
# 此规则使用一个计划：由 (return_threshold, trail_pct) 元组构成的列表。
# 盈利水平越高，跟踪百分比越低，从而锁定更多收益。

tightening_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=0.03),  # 初始3%止损
        risk.TighteningTrailingStop(
            schedule=[
                (0.00, 0.03),  # 盈利0%时：跟踪距离3%
                (0.05, 0.02),  # 盈利达到5%及以上时：跟踪距离2%
                (0.10, 0.01),  # 盈利达到10%及以上时：跟踪距离1%
            ]
        ),
        risk.TakeProfit(pct=0.15),  # 15% 止盈
    ]
)

print("\nTightening Trailing Stop:")
print(f"  Rules: {[type(r).__name__ for r in tightening_exit.rules]}")

# %% [markdown]
# <a id="evaluating-rules-with-positionstate"></a>
#
# ### 使用 PositionState 评估规则
#
# 上方示例展示了规则的*创建*；现在我们使用具体持仓状态对其进行*评估*。所有规则都接收 `PositionState`，并返回 `PositionAction`，其中包含 `action`、`stop_price` 和 `reason` 字段。
# 上下文数据（ATR、信号）通过 `PositionState.context` 传入。


# %% [markdown]
# 此辅助函数构造最小 `PositionState`，使我们无需运行完整引擎即可逐个测试规则。


# %%
def create_position_state(
    entry_price: float = 100.0,
    current_price: float = 102.0,
    quantity: int = 100,
    high_water_mark: float | None = None,
    bars_held: int = 10,
    context: dict | None = None,
) -> risk.PositionState:
    """创建用于评估规则的 PositionState。"""
    hwm = high_water_mark or max(entry_price, current_price)
    lwm = min(entry_price, current_price)
    return risk.PositionState(
        asset="TEST",
        side="long",
        entry_price=entry_price,
        current_price=current_price,
        quantity=quantity,
        initial_quantity=quantity,
        unrealized_pnl=(current_price - entry_price) * quantity,
        unrealized_return=(current_price - entry_price) / entry_price,
        bars_held=bars_held,
        high_water_mark=hwm,
        low_water_mark=lwm,
        bar_open=current_price - 0.5,
        bar_high=current_price + 1.0,
        bar_low=current_price - 1.0,
        context=context or {},
    )


# %% [markdown]
# 简单的谓词让规则评估示例更易读。


# %%
def should_exit(result) -> bool:
    """检查结果是否表示应执行退出操作。"""
    return result.action != risk.ActionType.HOLD


# %% [markdown]
# 随着 ATR 升高，`VolatilityStop` 会放宽固定止损。因此，同一当前价格在平静状态下可能触发退出，在波动状态下却仍处于风险预算范围内。

# %% [markdown]
# 此处规则采用当前 ATR 模式，因此下方各场景均按照图示 ATR 进行评估。实盘持仓则会使用一个在入场时记录 ATR 的规则实例，使止损距离在整个交易期间保持固定，而非随市场变化伸缩。

# %%
stop_2x = risk.VolatilityStop(multiplier=2.0, atr_key="atr", use_entry_atr=False)

scenarios = [
    ("Low volatility (ATR=1.0)", 1.0, 98.0),
    ("Normal volatility (ATR=2.0)", 2.0, 98.0),
    ("High volatility (ATR=4.0)", 4.0, 98.0),
]
volatility_stop_rows = []
for name, atr_val, current_price in scenarios:
    state = create_position_state(
        entry_price=100.0, current_price=current_price, context={"atr": atr_val}
    )
    result = stop_2x.evaluate(state)
    stop_level = 100.0 - (atr_val * 2.0)
    volatility_stop_rows.append(
        {
            "Scenario": name,
            "ATR": atr_val,
            "Stop Level ($)": stop_level,
            "Current ($)": current_price,
            "Decision": "Exit" if should_exit(result) else "Hold",
        }
    )
pl.DataFrame(volatility_stop_rows)

# %% [markdown]
# `VolatilityTrailingStop` 跟踪最高水位，同时保留按 ATR 缩放的缓冲区间。路径图会显示止损逐步上移以及最终退出的过程。

# %%
trail_rule = risk.VolatilityTrailingStop(multiplier=2.0, atr_key="atr")
entry_price = 100.0
sim_prices = [100, 102, 104, 106, 105, 103, 101, 99]
atr_val = 2.0
hwm = entry_price
trailing_stop_rows = []
for i, price in enumerate(sim_prices):
    hwm = max(hwm, price)
    trail_stop = hwm - (atr_val * 2)
    state = create_position_state(
        entry_price=entry_price,
        current_price=price,
        high_water_mark=hwm,
        context={"atr": atr_val},
    )
    result = trail_rule.evaluate(state)
    trailing_stop_rows.append(
        {
            "Bar": i,
            "Price ($)": price,
            "High-Water Mark ($)": hwm,
            "Trail Stop ($)": trail_stop,
            "Decision": "Exit" if should_exit(result) else "Hold",
        }
    )
pl.DataFrame(trailing_stop_rows)

# %% [markdown]
# `SignalExit` 将带符号的模型信号映射为离散退出决策。对于多头持仓，低于负阈值的信号会触发退出。

# %%
signal_rule = risk.SignalExit(signal_name="exit_signal", threshold=0.3)
signal_exit_rows = []
for signal_value in [0.5, 0.0, -0.2, -0.4, -0.8]:
    state = create_position_state(context={"exit_signal": signal_value})
    result = signal_rule.evaluate(state)
    signal_exit_rows.append(
        {
            "Signal": signal_value,
            "Decision": "Exit" if should_exit(result) else "Hold",
            "Reason": result.reason if should_exit(result) else None,
        }
    )
pl.DataFrame(signal_exit_rows)

# %% [markdown]
# <a id="maemfe-calibrated-exit-rules"></a>
#
# ### 根据 MAE/MFE 校准退出规则
#
# 使用代表性 ATR × 2.0 交易的 SPY 实际路径，设置数据驱动的止损和止盈水平。`MAEMFEAnalyzer` 来自 ml4t-backtest，会根据生成的 `Trade` 对象计算阈值。

# %%
trades_list = []
trades_data = []
for result in atr_results["ATR×2.0"]:
    entry_idx = result["entry_idx"]
    exit_idx = result["exit_idx"]
    entry_price = result["entry_price"]
    exit_price = result["exit_price"]
    # 障碍退出可能发生在退出价格柱后续的最高价或最低价之前。因此，只纳入前一根价格柱的
    # 完整 OHLC，再加入实际观察到的成交价。
    full_bar_end = exit_idx + 1 if result["exit_type"] == "timeout" else exit_idx
    path_lows = lows[entry_idx + 1 : full_bar_end]
    path_highs = highs[entry_idx + 1 : full_bar_end]
    adverse_prices = np.append(path_lows, exit_price)
    favorable_prices = np.append(path_highs, exit_price)
    mae = min(float(adverse_prices.min() / entry_price - 1), 0.0)
    mfe = max(float(favorable_prices.max() / entry_price - 1), 0.0)
    trade = Trade(
        symbol=SYMBOL,
        entry_time=pd.Timestamp(bar_timestamps[entry_idx]).to_pydatetime(),
        exit_time=pd.Timestamp(bar_timestamps[exit_idx]).to_pydatetime(),
        entry_price=entry_price,
        exit_price=exit_price,
        quantity=1,
        pnl=exit_price - entry_price,
        pnl_percent=result["return"],
        bars_held=result["holding_days"],
        mfe=mfe,
        mae=mae,
    )
    trades_list.append(trade)
    trades_data.append({"pnl_pct": result["return"], "mae": abs(mae), "mfe": mfe})

mae_df = pl.DataFrame(trades_data)
print(f"Trades: {len(mae_df)}, Win rate: {(mae_df['pnl_pct'] > 0).mean():.1%}")

# %%
# 计算最优退出水平。
analyzer = MAEMFEAnalyzer(trades_list)
levels = analyzer.optimal_exit_levels(stop_percentile=90, target_percentile=75)
stop_val = levels["stop_loss"]
target_val = levels["take_profit"]

print(f"Edge Ratio: {analyzer.edge_ratio:.2f}")
print(f"90th percentile |MAE| (stop): {abs(stop_val):.2%}")
print(f"75th percentile MFE (target): {target_val:.2%}")

# 组装校准后的退出策略。
calibrated_exit = risk.RuleChain(
    rules=[
        risk.StopLoss(pct=abs(stop_val)),
        risk.TakeProfit(pct=target_val),
        risk.TimeExit(max_bars=30),
    ]
)
print(f"\nCalibrated rules: SL={abs(stop_val):.2%}, TP={target_val:.2%}, max 30 bars")

# %% [markdown]
# 这些阈值只是样本内校准候选值，并非样本外表现结论。策略应在训练区间内确定并固定阈值，然后再用后续交易评估退出规则。

# %% [markdown]
# <a id="integrating-with-ml4t-backtest-engine"></a>
#
# ### 集成到 ml4t-backtest Engine
#
# 通过 `position_rules` 向 Engine 传入退出规则，或在 Strategy.on_data() 中使用：
#
# ```python
# from ml4t.backtest import Engine, Strategy
# from ml4t.backtest.risk import RuleChain, StopLoss, TakeProfit, TimeExit
#
# class MyStrategy(Strategy):
#     def __init__(self):
#         self.exit_rules = RuleChain([
#             StopLoss(pct=STOP_LOSS_PCT),
#             TakeProfit(pct=TAKE_PROFIT_PCT),
#             TimeExit(max_bars=MAX_HOLDING_BARS),
#         ])
#
#     def on_data(self, timestamp, data, context, broker):
#         # 检查现有持仓是否出现退出信号
#         for position in broker.positions.values():
#             state = PositionState(
#                 entry_price=position.avg_price,
#                 current_price=data[position.asset].close,
#                 entry_time=position.entry_time,
#                 current_time=timestamp,
#                 high_since_entry=position.high_water_mark,
#                 bars_held=position.bars_held,
#             )
#             action = self.exit_rules.evaluate(state)
#             if action.should_exit:
#                 broker.close_position(position.asset)
#
#         # 此处编写入场逻辑...
# ```

# %% [markdown]
# <a id="rule-selection-guide"></a>
#
# ### 规则选择指南
#
# | 场景 | 推荐规则 |
# |----------|-------------------|
# | **趋势跟踪** | TrailingStop + TimeExit |
# | **均值回归** | StopLoss + TakeProfit（对称） |
# | **高波动** | VolatilityStop + TighteningTrailingStop |
# | **时间敏感** | StopLoss + TimeExit（较小 max_bars） |
# | **保守型** | AllOf(TimeExit, TrailingStop) - 持有 N 根价格柱后才启动移动止损 |
# | **积极锁利** | TighteningTrailingStop（锁定收益） |

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ### 各方法的适用场景
#
# | 方法 | 适用场景 |
# |----------|----------|
# | **手工模拟（第2–6节）** | 理解机制、自定义逻辑 |
# | **ml4t.backtest.risk（第7节）** | 生产回测、可组合规则 |
#
# 上方手工模拟适用于：
# - 理解退出规则的内部机制
# - 实现内置规则未涵盖的自定义逻辑
# - 使用 numpy 数组快速构建原型
#
# 生产回测建议优先使用 ml4t.backtest.risk，原因如下：
# - 案例研究流程会实际调用库中的实现
# - 可组合的规则链
# - 可集成到 ml4t-backtest Engine
# - 各策略之间的行为一致

# %% [markdown]
# <a id="8-signal-quality-with-barrieranalysis"></a>
#
# ## 8. 使用 BarrierAnalysis 评估信号质量
#
# ml4t-diagnostic 库提供 `BarrierAnalysis`，使用三重障碍结果（触及止盈 TP、触及止损 SL、超时）而非简单收益来评估信号质量。
#
# **为何进行障碍分析？**
# - 原始收益无法区分盈亏是*如何*发生的
# - 障碍结果可显示信号预测的是触及 TP 还是触及 SL
# - 有助于判断强信号是否真的带来更好的障碍结果

# %%
# 将 ATR 退出模拟结果转换为障碍标签。
barrier_data = []
for i, (entry_idx, result) in enumerate(zip(entry_indices, atr_results["ATR×2.0"], strict=False)):
    label_map = {"take_profit": 1, "stop_loss": -1, "timeout": 0}
    barrier_data.append(
        {
            "timestamp": df["timestamp"][int(entry_idx)],
            "symbol": SYMBOL,
            "label": label_map[result["exit_type"]],
            "label_return": result["return"],
            "label_bars": result["holding_days"],
        }
    )

barrier_labels_df = pl.DataFrame(barrier_data)

# %%
# 使用简单动量作为替代信号，以展示障碍分析流程。
signal_data = []
for entry_idx in entry_indices:
    if entry_idx >= 5:
        momentum = (prices[entry_idx] / prices[entry_idx - 5]) - 1
    else:
        momentum = 0.0
    signal_data.append(
        {
            "timestamp": df["timestamp"][int(entry_idx)],
            "symbol": SYMBOL,
            "signal": momentum,
        }
    )

signal_df = pl.DataFrame(signal_data)

# %%
print(f"Barrier labels: {len(barrier_labels_df)} trades")
print(f"Signal data: {len(signal_df)} observations")

# %%
# 运行 BarrierAnalysis。
config = BarrierConfig(
    analysis=BarrierAnalysisSettings(n_quantiles=5),
    columns=BarrierColumnSettings(
        date_col="timestamp",
        asset_col="symbol",
        signal_col="signal",
        label_col="label",
        label_return_col="label_return",
    ),
)

analysis = BarrierAnalysis(
    signal_data=signal_df,
    barrier_labels=barrier_labels_df,
    config=config,
)

# 按信号五分位计算触发率。
hit_rates = analysis.compute_hit_rates()
print("\nHit Rate Analysis by Signal Quintile")
print("=" * 60)
print(hit_rates.summary())

# 按五分位计算盈利因子。
profit_factor = analysis.compute_profit_factor()
print("\nProfit Factor by Signal Quintile")
print("=" * 60)
print(profit_factor.summary())

# %%
# 手动可视化障碍结果（适用于任意样本量）。
barrier_df = barrier_labels_df.to_pandas()
signal_pd = signal_df.to_pandas()
merged = barrier_df.merge(signal_pd, on=["timestamp", "symbol"])

# 创建五分位。
merged["signal_quintile"] = pd.qcut(
    merged["signal"], q=5, labels=["Q1 (Weak)", "Q2", "Q3", "Q4", "Q5 (Strong)"]
)

# 按五分位计算触发率——直接计算统计量。
print("\nBarrier Outcome by Signal Quintile")
print("=" * 60)
for quintile in merged["signal_quintile"].unique():
    subset = merged[merged["signal_quintile"] == quintile]
    n = len(subset)
    if n > 0:
        tp_rate = (subset["label"] == 1).mean() * 100
        sl_rate = (subset["label"] == -1).mean() * 100
        timeout_rate = (subset["label"] == 0).mean() * 100
        print(f"\n{quintile} (n={n}):")
        print(f"  TP Hit:   {tp_rate:.1f}%")
        print(f"  SL Hit:   {sl_rate:.1f}%")
        print(f"  Timeout:  {timeout_rate:.1f}%")

# %%
# 可视化障碍结果。
outcome_summary = (
    merged.groupby(["signal_quintile", "label"], observed=True).size().unstack(fill_value=0)
)
outcome_summary.columns = ["SL Hit", "Timeout", "TP Hit"]
outcome_pct = outcome_summary.div(outcome_summary.sum(axis=1), axis=0) * 100

fig = go.Figure()

for col, color in zip(
    ["TP Hit", "Timeout", "SL Hit"],
    [COLORS["positive"], COLORS["neutral"], COLORS["negative"]],
    strict=True,
):
    fig.add_trace(
        go.Bar(
            x=outcome_pct.index.astype(str),
            y=outcome_pct[col],
            name=col,
            marker_color=color,
        )
    )

fig.update_layout(
    title="Barrier outcomes reveal how signal strength changes exit paths",
    xaxis_title="Signal Quintile",
    yaxis_title="Percentage",
    barmode="stack",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
)
show_plotly_with_alt(
    fig,
    "Stacked bars of barrier outcome share for each signal quintile, split into stop-loss hit, timeout and take-profit hit. The take-profit share grows from the weakest quintile through the fourth and falls back in the strongest.",
)

# %% [markdown]
# **解读 BarrierAnalysis 结果：**
#
# | 模式 | 解读 | 行动 |
# |---------|----------------|--------|
# | Q5 的 TP 率更高 | 强信号有效 | 加大强信号仓位 |
# | Q1 的 SL 率更高 | 弱信号失效 | 避免或降低弱信号仓位 |
# | 五分位间无差异 | 信号无法预测结果 | 改进信号或特征 |
# | 超时率较高 | 退出条件过紧或信号反应太慢 | 调整障碍参数 |
#

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 要点总结
#
# 1. **区分退出规则中可重复的行为与受样本影响的部分。** 给定价格路径后，各规则的触发次数和触发的障碍类型近乎确定；止损宽度变化时，也会呈现清晰且可重复的模式。各规则产生的平均收益基于有限笔交易，其标准误与规则间差异相当。因此，应将退出类型构成视为证据，将收益列视为估计值。
#
# 2. **使用不带优势的入场来测试退出规则。** 退出规则只在持仓建立后发挥作用。若入场由信号产生，信号的时机可能会让退出规则看起来更好或更差，而这些差异与退出规则本身无关。
#
# 3. **根据品种的实际波动幅度缩放止损。** 固定百分比止损在平静月份和剧烈波动月份中代表不同规则，因为相同距离对应的日波幅数量不同。ATR 缩放止损以品种自身的波动单位固定距离，因此无需重新调参即可应用于不同资产和时期。
#
# 4. **明确并说明同一价格柱内的触发顺序约定。** 若日线同时触及止损和止盈，数据并未说明哪一个先发生。假设止盈先成交会人为制造盈利交易。此处所有模拟均假设止损先成交，这一保守约定使结果在相应方向上更可信。
#
# 5. **模型驱动的退出需要比规则驱动退出更严格的时序约定。** 远期标签要求在数据划分边界清除重叠行；概率信号必须延迟到最早可交易的时段；信号与价格柱的映射也必须处理两个数据框行索引不同的问题。若其中任何一步按行号而非时间戳处理，退出日期就会悄悄错位。
#
# 6. **组合规则会继承其中最紧的一条。** 混合策略会在任一组成规则触发时退出，因此增加一项覆盖规则只会缩短交易。其影响会立即体现在退出类型构成上，而收益变化可能被噪声掩盖。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个品种、一个六年窗口和一组随机抽取的入场日期。此处每个平均收益都是附带标准误的估计值，策略间差异相对于标准误并不大。该样本支持对退出类型构成作出判断，但不支持按收益对策略排名。
# - 固定止损、移动止损和 ATR 部分使用所有抽取的入场日期；机器学习和混合策略部分只使用按时间划分后落入测试期的日期。因此，不同章节的表格不可直接比较，只能在各自章节内比较。
# - 假设挂出的订单会在障碍价成交，若跳空则在开盘价成交。模型未计滑点、部分成交或点差；`18_transaction_costs` 表明，对于如此频繁交易的规则，这些因素都很重要。
# - 分类器的样本外 AUC 仅略高于随机水平，因此机器学习退出部分展示的是时序约定，而非值得交易的信号。
# - 波动率止损使用当前 ATR 而非入场时的 ATR，因此场景中的止损距离会在交易期间随市场变化。
#
# **下一步**：[`03_position_sizing_mae_mfe`](03_position_sizing_mae_mfe.ipynb) 将根据交易恢复前价格实际朝不利方向移动的距离校准止损距离，而不是使用一组取整网格值。
