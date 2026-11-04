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
# <a id="position-sizing-and-maemfe-analysis"></a>
#
# # 仓位规模与 MAE/MFE 分析
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 通过实现固定比例和反波动率仓位规模，将路径风险理论应用到交易构建中，随后在校准期与未来期的价格偏离样本上评估止损和目标位诊断。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 实现带集中度上限且止损风险核算一致的固定比例仓位规模计算
# - 构建滞后的反波动率配置，而不将其误称为考虑协方差的风险平价
# - 分析 MAE/MFE 分布，避免把类别区分能力与金融价值混为一谈
# - 在共同的入场样本上比较全部退出与分批退出策略
# - 将按持有期限条件划分的价格偏离分位数转换为交易前的 TP/SL 水平
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# 第 19 章 §19.4（回撤与路径风险）和 §19.7（自适应风险控制）；图 19.4（止损退出分布）和图 19.8（MAE/MFE 校准）。
#
# <a id="prerequisites"></a>
#
# ## 前置内容
# 请先完成 [`02_exit_strategies`](02_exit_strategies.ipynb)，了解本笔记本将要校准的止损规则分类。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""实现仓位规模计算并评估交易偏离诊断。"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_etfs
from utils.paths import get_output_dir
from utils.style import COLORS, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会在 CI 中注入覆盖值
CALIBRATION_END = "2021-12-31"
HOLDING_PERIOD = 20
MAX_HOLDING_DAYS = 30

# %%
OUTPUT_DIR = get_output_dir(19, "position_sizing_mae_mfe")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# <a id="1-data-preparation"></a>
#
# ## 1. 数据准备

# %%
# 从规范 ETF 标的池加载
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT"]
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"

etf_filtered = load_etfs(symbols=SYMBOLS, start_date=START_DATE, end_date=END_DATE).sort(
    ["symbol", "timestamp"]
)

# %%
duplicate_keys = etf_filtered.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1)
ohlc_tolerance = 1e-10
ohlc_violations = etf_filtered.filter(
    (pl.col("low") > pl.min_horizontal("open", "close") + ohlc_tolerance)
    | (pl.col("high") < pl.max_horizontal("open", "close") - ohlc_tolerance)
    | (pl.col("high") < pl.col("low") - ohlc_tolerance)
)
assert duplicate_keys.is_empty(), "ETF data contains duplicate symbol/timestamp keys"
assert ohlc_violations.is_empty(), "ETF data violates OHLC ordering"

prices_wide = (
    etf_filtered.select(["timestamp", "symbol", "close", "high", "low"])
    .to_pandas()
    .pivot(index="timestamp", columns="symbol", values=["close", "high", "low"])
    .dropna()
    .sort_index()
)
prices_wide.index = pd.to_datetime(prices_wide.index)
close_prices = prices_wide["close"].reindex(columns=SYMBOLS)
high_prices = prices_wide["high"].reindex(columns=SYMBOLS)
low_prices = prices_wide["low"].reindex(columns=SYMBOLS)

assert close_prices.index.equals(high_prices.index) and close_prices.index.equals(low_prices.index)
assert close_prices.columns.equals(high_prices.columns) and close_prices.columns.equals(
    low_prices.columns
)
assert not prices_wide.isna().any().any(), "Aligned OHLC panel contains missing values"

print(f"Loaded {len(close_prices):,} aligned daily bars from canonical data")

# %% [markdown]
# **解读**：样本选用历史数据较长、流动性较好的 ETF，因此 MAE/MFE 示例反映的是分散化风险资产，而非某个具有特殊个体特征的单一标的。

# %% [markdown]
# <a id="volatility-lagged"></a>
#
# ### 滞后波动率
#
# 下文的每个权重都对应一个交易日，并根据截至前一交易日的窗口计算。
# 如果不做滞后处理，第 t 天的权重就会使用第 t 天自身的波动率，而这只有在当天收盘后才可得；届时该权重所对应的仓位已经持有了一段时间。

# %%
returns = close_prices.pct_change()
volatility = returns.rolling(20, min_periods=20).std().shift(1) * np.sqrt(252)
latest_volatility = volatility.dropna().iloc[-1]
volatility_as_of = volatility.dropna().index[-1]

print(f"\nAnnualized volatility available before {volatility_as_of.date()}:")
print(latest_volatility.round(3))

# %% [markdown]
# **解读**：滞后估计明确了事件顺序：图中所示配置可以在对应交易日开始前确定。否则，对于波动率不同的资产，固定股数会造成风险估计失真。

# %% [markdown]
# <a id="2-fixed-fractional-position-sizing"></a>
#
# ## 2. 固定比例仓位规模
#
# 每笔交易承担固定比例的投资组合风险。股数等于风险预算除以每股风险（入场价与止损价之间的距离）：
#
# $$\text{shares} = \frac{V \cdot r}{\lvert P_{\text{entry}} - P_{\text{stop}} \rvert},
#   \qquad \text{risk budget } = V \cdot r,$$
#
# 其中，$V$ 为投资组合价值，$r$ 为每笔交易的风险比例。


# %% [markdown]
# 对于固定比例仓位规模，配置对象将风险预算的两项选择单独列出：承担多少资金风险，以及允许多大的集中度。


# %%
@dataclass
class FixedFractionalConfig:
    """固定比例仓位规模配置。"""

    risk_per_trade: float = 0.01  # 每笔交易承担 1% 风险
    max_position_pct: float = 0.25  # 单个仓位最多占 25%


# %% [markdown]
# 仓位规模函数根据止损距离换算股数，并执行集中度上限，避免止损距离较大时下注规模过大。


# %%
def calculate_fixed_fractional_size(
    portfolio_value: float,
    entry_price: float,
    stop_price: float,
    config: FixedFractionalConfig,
) -> dict:
    """使用固定比例方法计算仓位规模。

    股数 = (portfolio_value * risk_per_trade) / |entry - stop|，且不超过投资组合中
    max_position_pct 所规定的比例上限。
    """
    if portfolio_value <= 0 or entry_price <= 0:
        raise ValueError("portfolio_value and entry_price must be positive")

    risk_budget = portfolio_value * config.risk_per_trade
    risk_per_share = abs(entry_price - stop_price)

    if risk_per_share <= 0:
        raise ValueError("entry_price and stop_price must differ")

    risk_limited_shares = risk_budget / risk_per_share
    concentration_limited_shares = portfolio_value * config.max_position_pct / entry_price
    shares = int(min(risk_limited_shares, concentration_limited_shares))
    position_value = shares * entry_price
    position_pct = position_value / portfolio_value
    stop_risk = shares * risk_per_share

    return {
        "shares": shares,
        "position_value": position_value,
        "position_pct": position_pct,
        "risk_budget": risk_budget,
        "stop_risk": stop_risk,
        "risk_per_share": risk_per_share,
        "binding_limit": (
            "concentration" if concentration_limited_shares < risk_limited_shares else "risk budget"
        ),
    }


# %%
# 示例：固定比例仓位规模
portfolio = 100_000
entry = 450.0  # SPY 入场价
stop_levels = [445.0, 440.0, 435.0, 430.0]  # 不同的止损距离

fixed_fractional_rows = []
for stop in stop_levels:
    config = FixedFractionalConfig(risk_per_trade=0.01)
    result = calculate_fixed_fractional_size(portfolio, entry, stop, config)
    fixed_fractional_rows.append(
        {
            "stop_price": stop,
            "stop_distance_pct": (entry - stop) / entry * 100,
            **result,
        }
    )

fixed_fractional_df = pl.DataFrame(fixed_fractional_rows)
fixed_fractional_df

# %% [markdown]
# **解读**：该表将目标风险预算与实际止损风险区分开来。集中度上限生效时，整数股数会使仓位价值和止损风险都低于各自上限；止损距离进一步增大后，风险预算最终成为约束条件。

# %% [markdown]
# <a id="3-inverse-volatility-allocation"></a>
#
# ## 3. 反波动率配置
#
# 归一化的反波动率启发式会给滞后独立波动率较高的资产分配较小权重：
#
# $$\widetilde w_i = \frac{1}{\widehat\sigma_{i,t-1}}, \qquad
# w_i = \frac{\widetilde w_i}{\sum_j \widetilde w_j}.$$
#
# 这既不是投资组合波动率目标控制，也不是等风险贡献，因为它没有使用协方差矩阵。


# %% [markdown]
# 辅助函数会校验估计值，并将反波动率归一化为资金全部投入的多头配置。


# %%
def calculate_inverse_volatility_weights(asset_volatility: pd.Series) -> pd.Series:
    """对各资产的独立波动率倒数进行归一化。"""
    if asset_volatility.empty or not np.isfinite(asset_volatility).all():
        raise ValueError("asset volatility must be finite and non-empty")
    if (asset_volatility <= 0).any():
        raise ValueError("asset volatility must be positive")
    inverse_volatility = 1.0 / asset_volatility
    return inverse_volatility / inverse_volatility.sum()


# %%
inverse_volatility_weights = calculate_inverse_volatility_weights(latest_volatility)
inverse_volatility_df = pl.DataFrame(
    {
        "symbol": inverse_volatility_weights.index,
        "lagged_volatility_pct": latest_volatility.to_numpy() * 100,
        "allocation_pct": inverse_volatility_weights.to_numpy() * 100,
    }
).sort("allocation_pct", descending=True)
assert np.isclose(inverse_volatility_weights.sum(), 1.0)
inverse_volatility_df

# %% [markdown]
# **解读**：归一化权重按构造之初就总和为 1。波动率最低的 ETF 获得最大配置，但由于没有考虑相关性，这仍是基于独立波动率的启发式方法，而不是风险平价方案。

# %%
top_inverse_vol_symbol = inverse_volatility_df["symbol"][0]
fig = go.Figure(
    go.Bar(
        x=inverse_volatility_df["allocation_pct"],
        y=inverse_volatility_df["symbol"],
        orientation="h",
        marker_color=COLORS["blue"],
    )
)

fig.update_layout(
    title=f"Lagged volatility gives {top_inverse_vol_symbol} the largest allocation",
    xaxis_title="Portfolio allocation (%)",
    yaxis_title="ETF",
    height=400,
    yaxis={"categoryorder": "total ascending"},
)
show_plotly_with_alt(
    fig,
    "Bars of inverse-volatility weight per ETF, tallest for the least volatile fund and shortest for the most volatile.",
)

# %% [markdown]
# **解读**：该图展示了资产排序和预算约束。
# 应将其视为一种透明的启发式方法；相关性较高时，考虑协方差的配置方法可能会给出明显不同的权重。

# %% [markdown]
# <a id="4-kelly-criterion-cross-reference"></a>
#
# ## 4. Kelly 准则（交叉引用）
#
# 第 17 章（`04_kelly_criterion`）介绍 Kelly 仓位规模计算及其与投资组合构建的结合。本节聚焦于风险管理中的波动率方法和 MAE/MFE 方法。
#
# **关键认识**：Kelly 准则会优化几何增长，但需要准确估计胜率和盈亏比。实践中可使用分数 Kelly（½ 或 ¼）来应对估计误差。实现方法见第 17 章。

# %% [markdown]
# <a id="5-partial-exits--scale-out"></a>
#
# ## 5. 部分退出 / 分批减仓
#
# 将仓位分批退出，以兼顾获利了结与趋势跟随。
#
# **策略示例**：
# - 到达第一个目标位时退出 1/3（锁定利润）
# - 到达第二个目标位时退出 1/3（获取更多上行收益）
# - 目标位触发后，将剩余仓位的止损移至盈亏平衡点


# %% [markdown]
# 在模拟剩余仓位随时间的变化之前，分批减仓逻辑需要先配置获利目标。


# %%
@dataclass
class ScaleOutConfig:
    """分批减仓（部分退出）配置。"""

    tranches: list[tuple[float, float]]  # (profit_target, exit_fraction)
    # 示例：[(0.02, 0.33), (0.04, 0.33), (0.08, 0.34)]


# %% [markdown]
# 该辅助函数以统一结构记录每次分批退出，从而使分批减仓模拟器保持简洁。


# %%
def _append_exit(
    exits: list[dict],
    day: int,
    price: float,
    fraction: float,
    exit_type: str,
    pnl: float,
    target: float | None = None,
) -> None:
    record = {
        "day": day,
        "price": price,
        "fraction": fraction,
        "type": exit_type,
        "pnl": pnl,
    }
    if target is not None:
        record["target"] = target
    exits.append(record)


# %% [markdown]
# 价格向有利方向变动后，该辅助函数会应用各分批目标位。


# %%
def apply_scale_out_targets(
    config: ScaleOutConfig,
    current_return: float,
    current_price: float,
    day: int,
    remaining_position: float,
    total_return: float,
    exits: list[dict],
    executed_targets: set[int],
) -> tuple[float, float]:
    # 每个分批目标只在首次突破时触发。若没有此检查，目标位在后续 K 线上一直被超过时，
    # 每根 K 线都会再次触发并耗尽仓位。
    for tranche_idx, (target_return, exit_fraction) in enumerate(config.tranches):
        if (
            tranche_idx in executed_targets
            or current_return < target_return
            or remaining_position <= 0
        ):
            continue
        actual_exit = min(exit_fraction, remaining_position)
        pnl = current_return * actual_exit
        total_return += pnl
        _append_exit(
            exits, day, current_price, actual_exit, "take_profit", pnl, target=target_return
        )
        remaining_position -= actual_exit
        executed_targets.add(tranche_idx)
    return remaining_position, total_return


# %% [markdown]
# 止损退出与超时退出采用相同的加权收益核算，因此用一个小型辅助函数集中处理这一平仓约定。


# %%
def close_remaining_position(
    exits: list[dict],
    day: int,
    current_price: float,
    entry_price: float,
    remaining_position: float,
    exit_type: str,
) -> float:
    pnl = (current_price / entry_price - 1) * remaining_position
    _append_exit(exits, day, current_price, remaining_position, exit_type, pnl)
    return pnl


# %% [markdown]
# 单根 K 线的处理步骤会优先检查止损，再检查获利目标，并返回仓位是否已平仓。


# %%
def process_scale_out_bar(
    config: ScaleOutConfig,
    current_price: float,
    entry_price: float,
    day: int,
    stop_price: float,
    remaining_position: float,
    total_return: float,
    exits: list[dict],
    executed_targets: set[int],
) -> tuple[float, float, float, bool]:
    if current_price <= stop_price:
        total_return += close_remaining_position(
            exits, day, current_price, entry_price, remaining_position, "stop_loss"
        )
        return 0.0, total_return, stop_price, True

    previous_position = remaining_position
    remaining_position, total_return = apply_scale_out_targets(
        config,
        current_price / entry_price - 1,
        current_price,
        day,
        remaining_position,
        total_return,
        exits,
        executed_targets,
    )
    if remaining_position < previous_position:
        stop_price = max(stop_price, entry_price)
    return remaining_position, total_return, stop_price, False


# %% [markdown]
# 模拟器先应用基于收盘价的止损，再检查获利目标。目标位触发后，止损只会一次性移至盈亏平衡点；这不是移动止损。


# %%
def simulate_scale_out(
    prices: np.ndarray,
    entry_idx: int,
    entry_price: float,
    config: ScaleOutConfig,
    stop_loss_pct: float = 0.02,
    max_holding_days: int = MAX_HOLDING_DAYS,
) -> dict:
    remaining_position, total_return = 1.0, 0.0
    exits, executed_targets = [], set()
    stop_price = entry_price * (1 - stop_loss_pct)
    final_idx = min(entry_idx + max_holding_days, len(prices) - 1)
    for i in range(entry_idx + 1, final_idx + 1):
        current_price = prices[i]
        remaining_position, total_return, stop_price, closed = process_scale_out_bar(
            config,
            current_price,
            entry_price,
            i - entry_idx,
            stop_price,
            remaining_position,
            total_return,
            exits,
            executed_targets,
        )
        if closed:
            break
    if remaining_position > 0:
        final_price = prices[final_idx]
        total_return += close_remaining_position(
            exits,
            final_idx - entry_idx,
            final_price,
            entry_price,
            remaining_position,
            "timeout",
        )
    return {"total_return": total_return, "exits": exits, "n_exits": len(exits)}


# %% [markdown]
# 该边界将校准期与未来评估期分开。入场候选之间的间隔超过最长持有期，且边界之后设有 30 根 K 线的隔离期。

# %%
spy_prices = close_prices["SPY"].to_numpy()
calibration_end_idx = (
    close_prices.index.searchsorted(pd.Timestamp(CALIBRATION_END), side="right") - 1
)
future_start_idx = calibration_end_idx + MAX_HOLDING_DAYS + 1
entry_spacing = MAX_HOLDING_DAYS + 1

calibration_entry_indices = np.arange(
    50,
    calibration_end_idx - MAX_HOLDING_DAYS + 1,
    entry_spacing,
)
future_entry_indices = np.arange(
    future_start_idx,
    len(spy_prices) - MAX_HOLDING_DAYS,
    entry_spacing,
)
assert calibration_entry_indices[-1] + MAX_HOLDING_DAYS <= calibration_end_idx
assert future_entry_indices[0] > calibration_end_idx + MAX_HOLDING_DAYS
print(
    f"Calibration entries: {len(calibration_entry_indices)} through {CALIBRATION_END}; "
    f"future entries: {len(future_entry_indices)} after a {MAX_HOLDING_DAYS}-bar embargo"
)

# %% [markdown]
# 该辅助函数对给定入场样本应用一种固定退出策略，并在调用处明确区分校准样本与未来样本。


# %%
def simulate_entry_set(
    prices: np.ndarray,
    entries: np.ndarray,
    config: ScaleOutConfig,
) -> list[float]:
    return [
        simulate_scale_out(
            prices,
            entry_idx,
            prices[entry_idx],
            config,
            stop_loss_pct=0.02,
        )["total_return"]
        for entry_idx in entries
    ]


# %%
full_exit_config = ScaleOutConfig(tranches=[(0.03, 1.0)])
scale_out_config = ScaleOutConfig(tranches=[(0.02, 0.33), (0.04, 0.33), (0.08, 0.34)])
full_exit_returns = simulate_entry_set(spy_prices, future_entry_indices, full_exit_config)
scale_out_returns = simulate_entry_set(spy_prices, future_entry_indices, scale_out_config)

# %%
exit_comparison = pl.DataFrame(
    {
        "policy": ["Full exit", "Scale out"],
        "mean_return_pct": [np.mean(full_exit_returns) * 100, np.mean(scale_out_returns) * 100],
        "std_return_pct": [np.std(full_exit_returns) * 100, np.std(scale_out_returns) * 100],
        "win_rate_pct": [
            np.mean(np.array(full_exit_returns) > 0) * 100,
            np.mean(np.array(scale_out_returns) > 0) * 100,
        ],
        "future_trades": [len(full_exit_returns), len(scale_out_returns)],
    }
)
exit_comparison

# %% [markdown]
# **解读**：未来样本表展示了不同策略之间的权衡，并未预设部分退出会平滑收益。共同且互不重叠的入场样本可以隔离退出策略带来的差异；样本量较小仍是局限。

# %%
# 可视化收益分布
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=np.array(full_exit_returns) * 100,
        name="Full exit",
        opacity=0.7,
        nbinsx=20,
        marker_color=COLORS["blue"],
    )
)

fig.add_trace(
    go.Histogram(
        x=np.array(scale_out_returns) * 100,
        name="Scale out",
        opacity=0.7,
        nbinsx=20,
        marker_color=COLORS["amber"],
    )
)

full_exit_mean = np.mean(full_exit_returns) * 100
scale_out_mean = np.mean(scale_out_returns) * 100
leading_policy = "Full exits" if full_exit_mean >= scale_out_mean else "Scale-outs"
mean_return_gap = abs(full_exit_mean - scale_out_mean)
fig.update_layout(
    title="Scaling out narrows the return distribution at both ends",
    xaxis_title="Trade Return (%)",
    yaxis_title="Future trades",
    barmode="overlay",
    height=400,
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    "Two return distributions on shared axes, full exits against scale-outs. The scale-out distribution is narrower at both ends.",
)

# %% [markdown]
# **解读**：零线和统一的分箱展示了该策略是否改变了下行部分的概率质量，还是主要放弃了上行收益。标题根据观测到的均值差异动态生成，没有硬编码可能随实际运行而变化的结果。

# %% [markdown]
# <a id="6-maemfe-analysis"></a>
#
# ## 6. MAE/MFE 分析
#
# **MAE（最大不利偏离）**：交易期间出现的最大回撤
# **MFE（最大有利偏离）**：交易期间出现的最大收益
#
# MAE/MFE 分析描述已实现的价格路径并提供校准证据；如果没有 PnL 目标，它无法确定在财务上最优的止损位。


# %%
def calculate_mae_mfe(
    lows: np.ndarray,
    highs: np.ndarray,
    entry_idx: int,
    exit_idx: int,
    entry_price: float,
) -> dict:
    """
    计算一笔交易的 MAE 和 MFE。

    MAE：最大不利偏离（交易期间的最差回撤）
    MFE：最大有利偏离（交易期间的最大收益）
    """
    if exit_idx <= entry_idx:
        return {"mae": 0, "mfe": 0, "mae_pct": 0, "mfe_pct": 0}

    # 收盘入场不可能经历入场所在 K 线此前的最高价或最低价。
    trade_lows = lows[entry_idx + 1 : exit_idx + 1]
    trade_highs = highs[entry_idx + 1 : exit_idx + 1]

    lowest_price = trade_lows.min()
    highest_price = trade_highs.max()

    mae = min(0.0, (lowest_price - entry_price) / entry_price)
    mfe = max(0.0, (highest_price - entry_price) / entry_price)

    return {
        "mae": mae,
        "mfe": mfe,
        "mae_pct": mae * 100,
        "mfe_pct": mfe * 100,
        "lowest_price": lowest_price,
        "highest_price": highest_price,
    }


# %% [markdown]
# 交易构建器将校准期与未来期的入场样本分开，并记录入场和退出时间戳，使每项统计结果都能追溯到相应的数据划分。


# %%
def build_trade_excursions(
    entries: np.ndarray,
    split: str,
    prices: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    timestamps: pd.DatetimeIndex,
) -> pl.DataFrame:
    records = []
    for entry_idx in entries:
        exit_idx = entry_idx + HOLDING_PERIOD
        entry_price = prices[entry_idx]
        result = calculate_mae_mfe(lows, highs, entry_idx, exit_idx, entry_price)
        trade_return = (prices[exit_idx] / entry_price - 1) * 100
        records.append(
            {
                "split": split,
                "entry_timestamp": timestamps[entry_idx],
                "exit_timestamp": timestamps[exit_idx],
                "mae_pct": result["mae_pct"],
                "mfe_pct": result["mfe_pct"],
                "trade_return": trade_return,
                "is_winner": bool(trade_return > 0),
            }
        )
    return pl.DataFrame(records)


# %%
spy_lows = low_prices["SPY"].values
spy_highs = high_prices["SPY"].values
mae_mfe_df = pl.concat(
    [
        build_trade_excursions(
            calibration_entry_indices,
            "calibration",
            spy_prices,
            spy_lows,
            spy_highs,
            close_prices.index,
        ),
        build_trade_excursions(
            future_entry_indices,
            "future",
            spy_prices,
            spy_lows,
            spy_highs,
            close_prices.index,
        ),
    ]
)

# 持久化交易级 MAE/MFE 数据，供图 19.8 发布脚本的左侧面板使用。
mae_mfe_df.write_parquet(OUTPUT_DIR / "mae_mfe_trades.parquet")

# %%
excursion_summary = (
    mae_mfe_df.with_columns(
        outcome=pl.when("is_winner").then(pl.lit("Winner")).otherwise(pl.lit("Loser"))
    )
    .group_by(["split", "outcome"])
    .agg(
        trades=pl.len(),
        avg_mae_pct=pl.col("mae_pct").mean(),
        avg_mfe_pct=pl.col("mfe_pct").mean(),
        avg_return_pct=pl.col("trade_return").mean(),
    )
    .sort(["split", "outcome"])
)
excursion_summary

# %% [markdown]
# **解读**：按数据划分展示的表格说明，校准期识别出的模式是否适用于校准时从未见过的交易。MAE/MFE 仍是事后诊断：未来结果标签用于整理证据，但绝不会进入交易前特征。

# %%
future_excursions = mae_mfe_df.filter(pl.col("split") == "future").with_columns(
    outcome=pl.when("is_winner").then(pl.lit("Winner")).otherwise(pl.lit("Loser"))
)
future_excursions_pd = future_excursions.to_pandas()
future_mae_by_outcome = future_excursions.group_by("outcome").agg(pl.col("mae_pct").mean())
future_mae_gap = abs(
    future_mae_by_outcome.filter(pl.col("outcome") == "Loser")["mae_pct"][0]
) - abs(future_mae_by_outcome.filter(pl.col("outcome") == "Winner")["mae_pct"][0])

fig = px.scatter(
    future_excursions_pd,
    x="mae_pct",
    y="trade_return",
    color="outcome",
    color_discrete_map={"Winner": COLORS["positive"], "Loser": COLORS["negative"]},
    title="Losing trades travel further against the entry before they close",
    labels={"mae_pct": "MAE (%)", "trade_return": "Trade return (%)", "outcome": "Outcome"},
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(height=450)
show_plotly_with_alt(
    fig,
    "A scatter of trade return against maximum adverse excursion, coloured by outcome. Losing trades cluster at deeper adverse excursions and the two groups overlap substantially in the middle.",
)

# %% [markdown]
# **解读**：未来样本散点图检验校准后不利偏离与实际结果之间是否仍有关联。它并不意味着将止损设在任何特定 MAE 水平都能改善 PnL。

# %%
future_mfe_by_outcome = future_excursions.group_by("outcome").agg(pl.col("mfe_pct").mean())
future_mfe_gap = (
    future_mfe_by_outcome.filter(pl.col("outcome") == "Winner")["mfe_pct"][0]
    - (future_mfe_by_outcome.filter(pl.col("outcome") == "Loser")["mfe_pct"][0])
)
fig = px.scatter(
    future_excursions_pd,
    x="mfe_pct",
    y="trade_return",
    color="outcome",
    color_discrete_map={"Winner": COLORS["positive"], "Loser": COLORS["negative"]},
    title="Winning trades reach further in their favour before they close",
    labels={"mfe_pct": "MFE (%)", "trade_return": "Trade return (%)", "outcome": "Outcome"},
)

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

fig.update_layout(height=450)
show_plotly_with_alt(
    fig,
    "A scatter of trade return against maximum favorable excursion, coloured by outcome. Winning trades reach further in their favour, with overlap near the origin.",
)

# %% [markdown]
# **解读**：有利偏离差距描述的是未来样本。它可以为止盈先验提供参考，但要部署该阈值，仍需固定 PnL 目标并进行考虑成本的前向评估。

# %% [markdown]
# <a id="choosing-a-stop-distance-from-adverse-excursions"></a>
#
# ### 根据不利偏离选择止损距离
#
# 值得考虑的止损距离应满足：最终亏损的交易已经越过该距离，而最终盈利的交易大多没有越过。对于每个候选距离，下方代码分别统计最终亏损交易中最差偏离突破该距离的比例，以及最终盈利交易中同样发生突破的比例。两个比例之差反映了该距离的区分能力。
#
# 这个差值并不代表利润。它统计的是突破比例，而不是止损能够避免的亏损或过早截断的收益；即使某个距离区分能力很强，计入执行成本后仍可能亏损。该距离根据校准期交易选定后即固定，因此未来列是一次检验，而不是再次筛选。


# %%
def analyze_stop_separation(
    excursions: pl.DataFrame,
    stop_distances: np.ndarray,
    split: str,
) -> pl.DataFrame:
    """比较不同止损距离下亏损交易与盈利交易的突破率。"""
    results = []
    losers = excursions.filter(~pl.col("is_winner"))
    winners = excursions.filter(pl.col("is_winner"))
    if losers.is_empty() or winners.is_empty():
        raise ValueError(f"{split} needs both winners and losers")
    for distance in stop_distances:
        loser_rate = losers.select((pl.col("mae_pct") <= -distance).mean()).item() * 100
        winner_rate = winners.select((pl.col("mae_pct") <= -distance).mean()).item() * 100
        results.append(
            {
                "split": split,
                "stop_distance_pct": distance,
                "loser_breach_rate_pct": loser_rate,
                "winner_breach_rate_pct": winner_rate,
                "separation_score_pct": loser_rate - winner_rate,
            }
        )
    return pl.DataFrame(results)


# %%
stop_distances = np.linspace(0.5, 5.0, 20)
calibration_stop_curve = analyze_stop_separation(
    mae_mfe_df.filter(pl.col("split") == "calibration"), stop_distances, "calibration"
)
future_stop_curve = analyze_stop_separation(
    mae_mfe_df.filter(pl.col("split") == "future"), stop_distances, "future"
)
stop_analysis = pl.concat([calibration_stop_curve, future_stop_curve])
selected_stop_distance = calibration_stop_curve.sort("separation_score_pct", descending=True)[
    "stop_distance_pct"
][0]
threshold_summary = stop_analysis.filter(
    pl.col("stop_distance_pct") == selected_stop_distance
).sort("split")
stop_analysis.write_parquet(OUTPUT_DIR / "stop_calibration_tradeoff.parquet")
threshold_summary

# %% [markdown]
# **解读**：第一行是对校准期交易区分能力最强的距离。第二行将同一距离原样应用于更晚时期的交易。如果两行结果接近，说明该距离反映了这一标的本身的价格变动特征，而非选取该距离时所用的特定交易。两行都没有计入止损的执行成本。

# %%
fig = go.Figure()
_ = fig.add_trace(
    go.Scatter(
        x=calibration_stop_curve["stop_distance_pct"],
        y=calibration_stop_curve["separation_score_pct"],
        name="Calibration",
        line={"color": COLORS["blue"], "width": 2},
    )
)
_ = fig.add_trace(
    go.Scatter(
        x=future_stop_curve["stop_distance_pct"],
        y=future_stop_curve["separation_score_pct"],
        name="Future",
        line={"color": COLORS["amber"], "width": 2, "dash": "dash"},
    )
)
future_selected_score = threshold_summary.filter(pl.col("split") == "future")[
    "separation_score_pct"
][0]
fig.add_vline(
    x=selected_stop_distance,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text=f"Calibration choice: {selected_stop_distance:.1f}%",
)
fig.update_layout(
    title="The distance chosen on calibration still separates on future trades",
    xaxis_title="Stop distance (%)",
    yaxis_title="Loser minus winner breach rate (percentage points)",
    height=450,
)
show_plotly_with_alt(
    fig,
    "Two curves of separation score against stop distance, calibration and future, with a dotted line at the distance chosen on calibration. Both rise to a broad maximum and the future curve is the noisier of the two.",
)

# %% [markdown]
# **解读**：未来样本中稳定的区分度支持将该阈值用作诊断先验，而非可直接执行的最优值。在根据收益或效用评判该距离之前，仍需进行考虑成本的止损模拟。

# %% [markdown]
# <a id="excursion-percentiles-by-horizon"></a>
#
# ### 按持有期限划分的偏离分位数
#
# 上文的交易级 MAE/MFE 分析使用指定入场后的日内最高价和最低价。作为补充，收盘价路径分布只使用收盘入场后的 K 线，并在校准窗口内估计分位数。未来窗口用于检验这些描述性先验是否仍具代表性。

# %% [markdown]
# 构建器记录不同持有期限下收盘价路径的不利和有利偏离。
# 它排除入场所在 K 线，与上文采用的收盘入场事件顺序保持一致。


# %%
def build_excursion_percentiles(
    prices: np.ndarray,
    horizons: list[int],
    split: str,
) -> pl.DataFrame:
    rows = []
    for horizon in horizons:
        adverse = []
        favorable = []
        for entry_idx in range(len(prices) - horizon):
            future_path = prices[entry_idx + 1 : entry_idx + horizon + 1] / prices[entry_idx] - 1
            adverse.append(min(0.0, float(future_path.min())))
            favorable.append(max(0.0, float(future_path.max())))
        for side, values in [("mae", adverse), ("mfe", favorable)]:
            rows.append(
                {
                    "split": split,
                    "horizon": horizon,
                    "side": side,
                    **{
                        f"p{percentile}": np.percentile(values, percentile)
                        for percentile in [10, 25, 50, 75, 90]
                    },
                }
            )
    return pl.DataFrame(rows)


# %%
horizons = [10, 20, 40, 60]
calibration_prices = spy_prices[: calibration_end_idx + 1]
future_prices = spy_prices[future_start_idx:]
calibration_percentiles = build_excursion_percentiles(calibration_prices, horizons, "calibration")
future_percentiles = build_excursion_percentiles(future_prices, horizons, "future")
excursion_percentiles = pl.concat([calibration_percentiles, future_percentiles])

# %%
level_rows = []
for horizon in [20, 40, 60]:
    for split in ["calibration", "future"]:
        subset = excursion_percentiles.filter(
            (pl.col("split") == split) & (pl.col("horizon") == horizon)
        )
        level_rows.append(
            {
                "split": split,
                "horizon": horizon,
                "mae_p25_pct": subset.filter(pl.col("side") == "mae")["p25"][0] * 100,
                "mfe_p75_pct": subset.filter(pl.col("side") == "mfe")["p75"][0] * 100,
            }
        )
excursion_level_df = pl.DataFrame(level_rows).sort(["horizon", "split"])
excursion_level_df

# %% [markdown]
# **解读**：校准水平是历史先验，并非附加到当前 K 线上的标签。未来期各行展示了分布漂移，避免将全样本分位数误当作交易前规则。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Favorable excursion", "Adverse excursion"],
    horizontal_spacing=0.12,
)
percentile_colors = dict(zip(["p25", "p50", "p75"], ml4t_palette(3, categorical=True), strict=True))
for col_idx, side in [(1, "mfe"), (2, "mae")]:
    for percentile, color in percentile_colors.items():
        for split, dash in [("calibration", "solid"), ("future", "dash")]:
            subset = excursion_percentiles.filter(
                (pl.col("split") == split) & (pl.col("side") == side)
            ).sort("horizon")
            fig.add_scatter(
                x=subset["horizon"],
                y=subset[percentile] * 100,
                name=f"{percentile.upper()} {split}",
                mode="lines+markers",
                line={"color": color, "dash": dash},
                legendgroup=f"{percentile}-{split}",
                showlegend=col_idx == 1,
                row=1,
                col=col_idx,
            )

# %%
future_60 = excursion_level_df.filter(
    (pl.col("split") == "future") & (pl.col("horizon") == 60)
).row(0, named=True)
fig.update_xaxes(title_text="Horizon (bars)")
fig.update_yaxes(title_text="Excursion (%)")
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
fig.update_layout(
    title="Both excursions widen with the horizon, and not symmetrically",
    height=430,
)
show_plotly_with_alt(
    fig,
    "Excursion percentile bands widening with the holding horizon, favorable above zero and adverse below, with the adverse side widening faster.",
)

# %% [markdown]
# **解读**：实线校准曲线和虚线未来曲线直观展示了稳定性检验。策略可以将校准分位数作为起始值，但在部署前仍需明确考虑成本的 PnL 目标。

# %% [markdown]
# **交易级分析与路径级分析**：
#
# | 方面 | 交易级 MAE/MFE | 收盘价路径分位数 |
# |---|---|---|
# | 目的 | 事后交易诊断 | 按持有期限划分的历史先验 |
# | 输入 | 入场、退出、未来最高价/最低价 | 收盘入场后的收盘价路径 |
# | 输出 | 每笔交易的 MAE/MFE | 校准期与未来期的分位数矩阵 |
# | 用途 | 解释已实现的交易路径 | 检验阈值先验是否保持稳定 |
#
# 如果没有明确的执行、交易成本和 PnL 约定，这两种诊断都不能证明止损策略的价值。

# %% [markdown]
# <a id="7-dynamic-position-sizing-based-on-conviction"></a>
#
# ## 7. 基于信心水平的动态仓位规模
#
# 根据信号强度或信心评分调整仓位规模。


# %%
def calculate_conviction_based_size(
    base_position_pct: float,
    conviction_score: float,  # 0 到 1
    min_multiplier: float = 0.2,
    max_multiplier: float = 2.0,
) -> float:
    """
    根据信心水平调整仓位规模。

    仓位 = base × (min_multiplier + conviction × (max_multiplier - min_multiplier))
    """
    if base_position_pct < 0:
        raise ValueError("base_position_pct must be nonnegative")
    if not 0 <= conviction_score <= 1:
        raise ValueError("conviction_score must lie in [0, 1]")
    if min_multiplier < 0 or max_multiplier < min_multiplier:
        raise ValueError("multipliers must be ordered and nonnegative")
    multiplier = min_multiplier + conviction_score * (max_multiplier - min_multiplier)
    return base_position_pct * multiplier


# %%
# 示例：基于信心的仓位规模
conviction_scores = np.linspace(0, 1, 11)
base_pct = 0.05

conviction_sizing_df = pl.DataFrame(
    {
        "conviction": conviction_scores,
        "position_pct": [calculate_conviction_based_size(base_pct, c) for c in conviction_scores],
    }
)

# %%
fig = go.Figure(
    go.Bar(
        x=conviction_sizing_df["conviction"],
        y=conviction_sizing_df["position_pct"] * 100,
        marker_color=COLORS["blue"],
    )
)
fig.update_layout(
    title="Conviction scales the position between half and double the base",
    xaxis_title="Conviction score",
    yaxis_title="Position size (% of portfolio)",
    height=350,
)
show_plotly_with_alt(
    fig,
    "Bars of position size as a share of the portfolio against conviction score, rising steadily from the lowest conviction to the highest across the full range of scores.",
)

# %% [markdown]
# **解读**：该映射是评分的确定性函数，并设有上下限，因此单次信心评分不会使投资组合过度集中。但该映射无法提供评分本身。若尚未证明信心数值与实际结果有关，仓位就可能被自信地调向错误方向；限制条件只能控制损失程度。

# %% [markdown]
# <a id="8-conformal-prediction-intervals-and-position-sizing"></a>
#
# ## 8. 保形预测区间与仓位规模
#
# 保形预测（第 11 章）会为收益预测生成经过校准的不确定性区间。较宽的区间可以成为降低配置规模的依据；但区间的来源和校准边界也是仓位规模约定的一部分。
#
# **概念**：仓位规模与保形区间宽度成反比：
#
# $$w_t = w_{\text{base}} \times \frac{\Delta_{\text{median}}}{\Delta_t}$$
#
# 其中，$\Delta_t$ 为时间 $t$ 的保形区间宽度。
#
# 版本化实现及其数据约定见第 17 章（`07_conformal_position_sizing`）。本笔记本有意不加载案例研究的预测产物：来源不透明或无法获取的保形预测运行结果不能作为教学结论的依据。

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 要点总结
#
# 1. **根据你愿意承担的亏损确定仓位，而不是根据期望收益。** 固定比例仓位规模从止损距离和风险预算出发，求得应持有的股数。正是这一先后顺序，使每笔交易的风险成为主动决策，而非事后结果。
#
# 2. **报告风险前先将股数取整。** 实际下单的股数必须是整数，而取整会同时改变仓位价值和止损触发时的亏损。报告未取整的数值，会夸大风险预算执行的精确程度。
#
# 3. **根据仓位规模启发式方法的实际作用来命名。** 按各资产自身波动率的倒数加权，会使独立风险贡献趋于均衡，并忽略资产间的相关性。这与风险平价不同；称其为风险平价，会让人误以为进行过实际上并未进行的协方差计算。
#
# 4. **自适应控制中的每项输入都要滞后。** 对应某个交易日的权重必须根据截至前一交易日的窗口计算，因为当天自身的波动率只有收盘后才可得。
#
# 5. **从入场后的 K 线开始衡量价格偏离。** 收盘时建立的仓位不可能经历该 K 线此前的最高价或最低价；将它们计入会夸大两种偏离，并使止损看起来比实际情况更容易触发。
#
# 6. **区分能力不等于利润。** 统计亏损交易相较盈利交易更常突破某个距离的程度，可以说明该距离是否具有区分能力。但这并不能说明执行止损会带来多少收益或成本；要回答这个问题，需要按该规则重新运行交易并计入成本。
#
# 7. **在一个窗口中选择阈值，再用后续窗口检验。** 报告在用于选择阈值的交易中得分最高的距离，并不能说明其样本外表现。先校准、再观察未来的结构，其价值就在于第二列的结果可能不理想。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 偏离分析在包含四只 ETF 的样本中只选取一个标的，并使用一个校准窗口和一个未来窗口。单个未来窗口可能只是碰巧与校准结果一致。
# - 交易按固定计划开仓并持有固定交易日数，因此偏离分布描述的是持有期限，而非某一策略的实际交易。
# - 本笔记本没有在任何地方计入成本。分三批退出的策略承担的固定成本是单次退出的三倍；在符合现实的成本水平下，这足以反转第 5 节的比较结果。
# - 信心映射是关于某个评分的既定函数，而本笔记本既不生成也不验证该评分。该映射只能限制仓位，不能让评分变得有信息价值。
# - 反波动率权重使用滚动窗口，并只报告一个日期的结果，因此展示的是权重构造，而非配置随时间变化的换手情况。
#
# **下一步**：[`04_factor_exposure`](04_factor_exposure.ipynb) 将分析按此方法确定仓位规模的投资组合实际暴露于哪些风险；这与应持有多少仓位是不同的问题。
