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
# # 市场微观结构特征
#
# **第 8 章：特征工程**
# **对应正文**：第 8.2 节 - 价格派生特征（市场微观结构）
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 市场微观结构特征用于捕捉日频 OHLCV 数据无法反映的市场动态，
# 并作为**流动性**、**信息流**和**执行质量**的代理。
#
# ## 学习目标
#
# 1. 计算基于交易的流动性特征，包括 Kyle λ、Amihud、Roll spread
# 2. 理解 order flow imbalance 及其预测信息
# 3. 区分 **flow features** 与 **state features**
# 4. 判断哪些特征属于 alpha，哪些用于可行性或成本估计
#
# ## 特征分类
#
# | 类别 | 特征 | 所需数据 |
# |----------|----------|---------------|
# | **流动性** | Kyle λ、Amihud、Roll | OHLCV bars |
# | **Order Flow** | OFI、trade intensity | Trade 数据 |
# | **Order Book 状态** | Spread、depth | LOB 快照 |
#
# ## 数据使用原则
#
# 使用**真实 NASDAQ ITCH 数据**。缺少 ITCH 数据时，notebook 会明确报错，
# 不会静默替换为合成示例面板。

# %%
"""市场微观结构特征：根据 tick 数据计算流动性与 order flow 特征。"""

from __future__ import annotations

import warnings
from datetime import time

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# ## 1. 加载数据并检查可用性
#
# 微观结构分析需要高频数据。缺少 ITCH 时 loader 会明确报错，
# 不会静默退回合成数据。

# %%
# 加载真实 ITCH trade 数据；数据缺失时 notebook 会直接失败，
# 而不是静默使用合成示例面板。

from data import load_nasdaq_itch

sample = load_nasdaq_itch(message_types=["P"], symbols=["AAPL"])
if len(sample) < 100:
    raise RuntimeError(
        f"Expected NASDAQ ITCH trade data with >=100 rows for AAPL; got {len(sample)}. "
        "Ensure ML4T_DATA_PATH is set and the ITCH dataset is downloaded."
    )
print(f"ITCH data available: {len(sample):,} trade messages loaded")

# %%
trades = load_nasdaq_itch(message_types=["P"], symbols=["AAPL", "MSFT", "TSLA"])

# 将以万分之一美元表示的价格转换为美元
trades = trades.with_columns((pl.col("price") / 10000.0).alias("price"))

# 筛选正常交易时段
trades = trades.filter(
    (pl.col("timestamp").dt.time() >= time(9, 30)) & (pl.col("timestamp").dt.time() < time(16, 0))
).sort(["stock", "timestamp"])

print(f"Loaded {len(trades):,} trades across {trades['stock'].n_unique()} stocks")

# %% [markdown]
# ## 2. 聚合为 Bars
#
# 基于交易的特征使用聚合 bars，而不是逐 tick 计算。
# 常见日内周期为 1 分钟、5 分钟、15 分钟；横截面分析通常使用日频。


# %%
def aggregate_to_bars(
    trades: pl.DataFrame,
    interval: str = "5m",
    stock_col: str = "stock",
    price_col: str = "price",
    volume_col: str = "shares",
) -> pl.DataFrame:
    """将 trades 聚合为 OHLCV bars，并拆分成交量。"""
    bars = (
        trades.sort([stock_col, "timestamp"])
        .group_by_dynamic("timestamp", every=interval, by=stock_col)
        .agg(
            [
                pl.col(price_col).first().alias("open"),
                pl.col(price_col).max().alias("high"),
                pl.col(price_col).min().alias("low"),
                pl.col(price_col).last().alias("close"),
                pl.col(volume_col).sum().alias("volume"),
                pl.len().alias("trade_count"),
            ]
        )
        .sort([stock_col, "timestamp"])
    )

    # 添加收益率与 dollar volume
    return bars.with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over(stock_col) - 1).alias("returns"),
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
        ]
    )


# 创建 5 分钟 bars
bars = aggregate_to_bars(trades, interval="5m")
print(f"Aggregated to {len(bars):,} bars")
print(f"Columns: {bars.columns}")

# 选择一只股票进行可视化
FOCUS_STOCK = "AAPL"
focus_bars = bars.filter(pl.col("stock") == FOCUS_STOCK).drop_nulls(["returns"])
print(f"\n{FOCUS_STOCK}: {len(focus_bars):,} bars")

# %% [markdown]
# ## 3. 基于交易的流动性特征
#
# 这些特征只需要较易获取的 OHLCV bars，
# 用于代理市场流动性和交易成本。
#
# | 特征 | 公式 | 含义 |
# |---------|---------|----------------|
# | Kyle λ | Cov(ΔP, V) / Var(V) | 单位成交量的价格冲击 |
# | Amihud | \|r\| / DollarVol | 非流动性比率 |
# | Roll Spread | 2√(-Cov(ΔP_t, ΔP_{t-1})) | 隐含 bid-ask spread |

# %%
from ml4t.engineer.features.microstructure import (
    amihud_illiquidity,
    kyle_lambda,
    order_flow_imbalance,
    price_impact_ratio,
    realized_spread,
    roll_spread_estimator,
    trade_intensity,
    volume_synchronicity,
)

# 计算全部基于交易的特征
PERIOD = 20

features_df = focus_bars.with_columns(
    [
        # 流动性指标
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
        roll_spread_estimator("close", period=PERIOD).alias("roll_spread"),
        realized_spread("high", "low", "close", period=PERIOD).alias("realized_spread"),
        # 根据 bar 数据计算 order flow 代理
        order_flow_imbalance("volume", "close", use_tick_rule=True).alias("ofi"),
        trade_intensity("volume", period=PERIOD).alias("trade_intensity"),
        price_impact_ratio("returns", "volume", period=PERIOD).alias("price_impact"),
        volume_synchronicity("volume", "returns", period=PERIOD).alias("vol_sync"),
    ]
)

features_df = features_df.drop_nulls(["kyle_lambda", "amihud"])

print("Trade-based features computed:")
features_df.select(["timestamp", "close", "kyle_lambda", "amihud", "roll_spread", "ofi"]).tail(10)

# %% [markdown]
# **结果解读**：Kyle lambda 衡量单位成交量的价格冲击，取值越高表示市场流动性越差。
# Amihud illiquidity 通过 |return|/dollar-volume 衡量相同概念。
# 尽管二者都是非流动性代理，小样本下相关性仍可能较弱甚至为负，
# 因为侧重点不同：Kyle lambda 使用收益-成交量协方差，反映方向性冲击；
# Amihud 使用单位成交金额对应的绝对收益。样本期越长、股票数量越多，
# 两者的横截面一致性通常越高。

# %% [markdown]
# ### 3.1 Kyle Lambda（价格冲击）
#
# Kyle λ 越高，单位成交量引发的价格变动越大，
# 表示市场**流动性较差**且交易冲击较高。
#
# $$\lambda = \frac{\text{Cov}(\Delta P, V)}{\text{Var}(V)}$$

# %%
# 展示 Kyle Lambda
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"{FOCUS_STOCK} Price", "Kyle Lambda (Price Impact)"],
    vertical_spacing=0.1,
)

n = min(len(features_df), 200)  # 最近约 2 天的 5 分钟 bar
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

fig.update_layout(height=500, title=f"Kyle Lambda - {FOCUS_STOCK}")
fig.show()

# %% [markdown]
# ### 3.2 Amihud 非流动性
#
# Amihud ratio 衡量单位成交金额对应的绝对收益；取值越高，流动性越差。
#
# $$\text{Amihud} = \frac{1}{N} \sum_t \frac{|r_t|}{\text{DollarVolume}_t}$$

# %%
# 比较 Amihud 与 Kyle
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Kyle Lambda", "Amihud Illiquidity"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["amihud"].to_list()[-n:],
        name="Amihud",
    ),
    row=2,
    col=1,
)

fig.update_layout(height=500, title="Liquidity Measures Comparison")
fig.show()

# 相关性
corr = features_df.select(pl.corr("kyle_lambda", "amihud")).item()
print(f"Kyle λ / Amihud correlation: {corr:.3f}")

# %% [markdown]
# ## 4. 订单流不平衡（Order Flow Imbalance，OFI）
#
# OFI 衡量买卖不平衡，作为**净 order flow** 的代理。
#
# $$\text{OFI} = \frac{V_{buy} - V_{sell}}{V_{buy} + V_{sell}}$$
#
# **注意**：如果没有交易所提供的买卖方向标签，
# 必须使用 **tick rule** 或 **Lee-Ready algorithm** 估计。

# %%
# 展示 OFI
ofi_colors = ["#1f77b4" if x > 0 else "#ff7f0e" for x in features_df["ofi"].to_list()[-n:]]

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Order Flow Imbalance (Tick Rule)"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)

fig.update_layout(height=500, title=f"Order Flow Imbalance - {FOCUS_STOCK}")
fig.show()

# %% [markdown]
# ## 5. 特征时序：Alpha 与可行性
#
# **关键区别**：部分微观结构特征是 alpha 信号，
# 其他特征则是可行性或成本状态变量。
#
# | 特征 | 类别 | Lag 要求 | 用途 |
# |---------|----------|-----------------|----------|
# | **OFI** | Alpha | 至少滞后 1 个 bar | 预测下一 bar 收益 |
# | **Kyle λ** | 可行性 | 可使用同期值 | 估计执行成本 |
# | **Amihud** | 可行性 | 可使用同期值 | 确定仓位规模 |
# | **Trade Intensity** | 背景 | 可使用同期值 | 识别 regime |
#
# ### Alpha 特征必须滞后
#
# 使用 OFI 或类似 flow feature 作为**预测变量**时，必须执行滞后，
# 以避免前视偏差：
#
# ```python
# # 错误：使用同期 OFI 预测同一 bar 收益
# df["signal"] = df["ofi"]  # 前视！
#
# # 正确：使用滞后 OFI
# df["signal"] = df["ofi"].shift(1)  # 预测下一 bar
# ```

# %%
# 演示 alpha 特征的正确滞后方法
alpha_df = features_df.with_columns(
    [
        # 使用滞后 OFI 作为 alpha 信号
        pl.col("ofi").shift(1).alias("ofi_lag1"),
        # 使用前瞻收益作为目标
        pl.col("returns").shift(-1).alias("fwd_return"),
    ]
)

# 相关性分析
alpha_df = alpha_df.drop_nulls(["ofi_lag1", "fwd_return"])

corr_lagged = alpha_df.select(pl.corr("ofi_lag1", "fwd_return")).item()
corr_contemp = alpha_df.select(pl.corr("ofi", "fwd_return")).item()

print(f"OFI Predictive Content (n={len(alpha_df)} bars):")
print(f"  Lagged OFI vs Forward Return:        {corr_lagged:+.4f}")
print(f"  Contemporaneous OFI vs Same Return:  {corr_contemp:+.4f} (leaky!)")

# %% [markdown]
# **结果解读**：同期相关通常明显高于滞后相关，这一差距是前视偏差的典型表现。
# 使用同一 bar 的 OFI 交易同一 bar 收益，相当于隐含假设已经知道未来。
# 滞后相关才反映现实信号强度。日内数据有限时，每只股票 bars 较少，
# 两种相关都可能有较大噪声；扩大样本可以更清楚地区分。

# %% [markdown]
# ## 6. Flow 与 State：关键区别
#
# > **注意：不要混淆 Flow 与 State**
# >
# > 实务中经常把**flow features**，即窗口内事件，
# > 与**state features**，即时点快照，混为一谈。
#
# | 概念 | 示例 | 正确计算方式 |
# |---------|---------|---------------------|
# | **Flow** | 最近 5 分钟 trades | 统计窗口内事件 |
# | **State** | 当前 bid-ask spread | Order book 状态快照 |
# | **Flow** | Volume imbalance | 汇总买入与卖出成交量 |
# | **State** | 最优 bid 档位的 book depth | 当前 LOB 档位 |
#
# ### 订单簿价差：状态特征
#
# Bid-ask spread 是当前 top of book 的**状态**属性，
# 不能仅根据订单到达形成的 order **flow** 计算，原因如下：
#
# 1. 撤单会移除订单，但不属于到达流
# 2. 成交会从 order book 中移除订单
# 3. Order book 具有记忆性，而 flow 只捕捉新增订单
#
# **正确方法**：重建完整 LOB 状态，见第 3 章。

# %%
# 演示：根据 flow 计算的“spread”不是真实 spread
print("For LOB state reconstruction, see Chapter 3 notebooks.")
print("This notebook focuses on trade-based features (flow only).")

# %% [markdown]
# ## 7. 综合流动性评分
#
# 先对多个流动性指标进行 Z-score 标准化，再求和形成单一评分。
#
# ### 适用范围：描述性综合指标，不是预测信号
#
# 下列 Z-score 使用各指标**全样本**历史的均值和标准差。
# 所得综合指标只是三项非流动性指标在当前样本上的*事后*描述，
# 适合用于面板和后续定性比较。它**不具备防前视安全性**：
# 每日 Z-score 依赖同时使用未来与过去数据计算的全局均值和方差，
# 直接将 `illiquidity_score` 用作回归特征会把未来信息泄漏到训练集。
#
# 防前视安全的构造方法，包括扩展窗口分位数与滚动 Z-score，
# 见 [`06_robustness_sensitivity.py`](06_robustness_sensitivity.ipynb) 第 5 节。
# 该节使用扩展窗口分位数为状态变量设阈值，不泄漏未来取值。
# `case_studies/*/data/features/` 下的各案例特征流水线也会在
# walk-forward folds 内构建生产特征。

# %%
# 对各特征执行 Z-score 标准化；为演示使用全样本
liquidity_features = ["kyle_lambda", "amihud", "roll_spread"]

for feat in liquidity_features:
    mean_val = features_df[feat].mean()
    std_val = features_df[feat].std()
    if std_val is None or std_val == 0:
        std_val = 1.0
    features_df = features_df.with_columns(
        ((pl.col(feat) - mean_val) / std_val).alias(f"{feat}_z")
    )  # 全样本 z-score；生产环境应改用滚动计算

# 综合非流动性评分
features_df = features_df.with_columns(
    (pl.col("kyle_lambda_z") + pl.col("amihud_z") + pl.col("roll_spread_z")).alias(
        "illiquidity_score"
    )
)

# %%
# 面板可视化
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Illiquidity Score", "Order Flow Imbalance", "Trade Intensity"],
    vertical_spacing=0.05,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Price",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["illiquidity_score"].to_list()[-n:],
        name="Illiquidity",
        fill="tozeroy",
        line=dict(color="red"),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["trade_intensity"].to_list()[-n:],
        name="Intensity",
        line=dict(color="purple"),
    ),
    row=4,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color="gray", row=4, col=1)

fig.update_layout(height=700, title=f"Microstructure Dashboard - {FOCUS_STOCK}", showlegend=False)
fig.show()

# %% [markdown]
# ## 8. 跨股票比较
#
# 微观结构特征有助于识别流动性更高、交易成本更低的股票。

# %%
# 为全部股票计算特征
all_features = bars.with_columns(
    [
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
    ]
).drop_nulls(["kyle_lambda", "amihud"])

# 按股票汇总
summary = (
    all_features.group_by("stock")
    .agg(
        [
            pl.col("kyle_lambda").median().alias("kyle_median"),
            pl.col("amihud").median().alias("amihud_median"),
            pl.col("volume").sum().alias("total_volume"),
            pl.len().alias("n_bars"),
        ]
    )
    .sort("kyle_median")
)

print("Liquidity Summary by Stock:")
summary

# %% [markdown]
# **结果解读**：股票之间的流动性差异会影响**仓位规模**。
# 非流动性股票需要更小仓位，以减少市场冲击。Kyle lambda 与 Amihud
# 可能给出不同排名：前者捕捉方向性价格-成交量协方差，
# 后者衡量单位成交金额的绝对收益。组合多个流动性代理比依赖单一指标更稳健。
# 生产环境中，这些特征进入约束仓位规模的可行性 overlay，
# 见 `06_robustness_sensitivity`。

# %% [markdown]
# ## 总结
#
# ### 基于交易的特征（OHLCV）
#
# | 特征 | 库函数 | 用途 |
# |---------|------------------|----------|
# | Kyle λ | `kyle_lambda()` | 估计价格冲击 |
# | Amihud | `amihud_illiquidity()` | 非流动性溢价 |
# | Roll Spread | `roll_spread_estimator()` | 交易成本代理 |
# | OFI | `order_flow_imbalance()` | 短期预测 |
# | Trade Intensity | `trade_intensity()` | 交易活跃度 regime |
#
# ### 关键区别
#
# 1. **Alpha 与可行性**：OFI 是 alpha，必须滞后；Kyle λ 用于可行性，可直接使用
# 2. **Flow 与 State**：Trade arrival 不等于 book state；不要根据 flow 计算“spread”
# 3. **数据要求**：这些特征适用于 bars；LOB 特征需要 tick 数据
#
# ### 与策略整合
#
# - **可行性 overlay**：使用 Kyle λ、Amihud 确定仓位规模并过滤非流动性股票
# - **成本估计**：在交易成本模型中使用 Roll spread、realized spread
# - **Alpha 信号**：使用滞后 OFI、trade intensity 进行短期限预测
#
# ### 后续 Notebooks
#
# - `03_structural_cross_instrument_features`：跨资产、carry、options-implied 特征（第 8.3 节）
# - `04_fundamentals_macro_calendar`：基本面、宏观与日历特征（第 8.4 节）
