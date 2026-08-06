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
# # Kalshi 预测市场：受监管的事件合约
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
#
# ## 本节目的
#
# Kalshi 是美国首个受 CFTC 监管的预测市场，提供与经济、市场和政策事件相关的二元合约。
# 本 notebook 加载真实的 Kalshi OHLCV 数据，并演示如何构造事件概率指标，用于机器学习
# 特征工程和 regime 检测。
#
# ## 学习目标
#
# 完成本节后，你将能够：
# - 理解 Kalshi 的合约结构和隐含概率定价；
# - 加载并探索 Kalshi API 提供的真实 OHLCV 数据；
# - 为机器学习管线构造事件概率指标；
# - 评估预测市场数据能否用于系统化研究。
#
# ## 前后衔接
#
# - **上游**：`data/prediction_markets/download.py`（获取数据）；
# - **下游**：第 8 章事件特征、宏观 regime 指标；
# - **相关内容**：[`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)（基于 crypto 的替代方案）。

# %%
"""基于 Kalshi 受监管二元合约构建事件概率指标。"""

import warnings

warnings.filterwarnings("ignore")

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi
from utils.paths import get_output_dir
from utils.style import COLORS

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数

# %% [markdown]
# ## 1. Kalshi 合约结构
#
# Kalshi 合约是以 \$0 或 \$1 结算的二元事件合约。合约价格表示市场对事件发生概率的估计。
#
# | 特征 | 说明 |
# |------|------|
# | **监管** | 受 CFTC 监管，在美国合法 |
# | **结算** | USD（真实美元） |
# | **持仓限额** | 每份合约 \$25,000 |
# | **交易时间** | 24/7 |
# | **最小价格变动** | \$0.01 |
#
# ### Ticker 格式
#
# `KXFED-27APR-T4.25` 的含义如下：
# - **KXFED**：Federal Funds Rate 系列；
# - **27APR**：2027 年 4 月 FOMC 会议；
# - **T4.25**：阈值。如果利率**高于** 4.25%，合约支付 \$1。
#
# `close` 价格是市场对该次会议利率超过阈值的隐含概率，取值范围为 0–1。

# %% [markdown]
# ## 2. 加载 Kalshi 数据
#
# 本节加载预先通过 Kalshi API 下载的 OHLCV 数据。下载脚本
# `data/prediction_markets/download.py` 会获取配置中的全部经济序列，并以标准 OHLCV
# 格式保存。

# %%
df = load_kalshi()

print(f"Loaded {len(df):,} observations across {df['symbol'].n_unique()} contracts")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

df.group_by("symbol").len().rename({"len": "days"}).sort("symbol")

# %%
df.head(10)

# %% [markdown]
# ## 3. 合约集合
#
# 所有合约均来自 KXFED（Federal Reserve）系列，覆盖未来 FOMC 会议的不同利率阈值。
# 每个阈值代表市场对终端利率的不同预期。

# %%
contracts = (
    df.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").last().alias("latest_prob"),
        pl.col("close").first().alias("initial_prob"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("observations"),
    )
    .sort("symbol")
)
contracts

# %% [markdown]
# ## 4. 概率演化
#
# 随着市场吸收关于美联储政策的新信息，每份合约的隐含概率会随时间变化。阈值越高，
# 概率越低，因为利率超过较高水平的可能性更小。

# %%
# 选择价格变化最大的合约进行可视化
price_range = (
    df.group_by("symbol")
    .agg((pl.col("close").max() - pl.col("close").min()).alias("range"))
    .sort("range", descending=True)
)

# 选取最活跃的 3 份合约
top_contracts = price_range.head(3)["symbol"].to_list()

fig = go.Figure()
palette = [COLORS["blue"], COLORS["amber"], COLORS["slate"]]

for sym, color in zip(top_contracts, palette, strict=False):
    data = df.filter(pl.col("symbol") == sym).sort("timestamp").to_pandas()
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["close"],
            mode="lines",
            name=sym,
            line=dict(color=color, width=2),
        )
    )

fig.update_layout(
    title="Fed Rate Probability Evolution (Kalshi)",
    xaxis_title="Date",
    yaxis_title="Implied Probability",
    yaxis=dict(tickformat=".0%", range=[0, 1.05]),
    template="plotly_white",
    height=400,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)

fig.show()

# %% [markdown]
# 利率阈值接近当前利率的合约价格波动最大。这些是市场确实存在较大不确定性的
# “争夺区间”。远离当前利率的合约接近 0 或 1，价格变动较小。

# %% [markdown]
# ## 5. 多阈值视图
#
# 同时查看同一次会议对应的所有阈值，可以得到市场对各种利率结果的完整概率分布快照。

# %%
# 按会议日期前缀分组
meetings = {}
for sym in df["symbol"].unique().to_list():
    # KXFED-27APR-T4.25 → 27APR
    parts = sym.split("-")
    if len(parts) >= 3:
        meeting = parts[1]
        meetings.setdefault(meeting, []).append(sym)

fig = make_subplots(
    rows=len(meetings),
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"Meeting: {m}" for m in sorted(meetings.keys())],
    vertical_spacing=0.08,
)

for i, (meeting, symbols) in enumerate(sorted(meetings.items()), 1):
    for sym in sorted(symbols):
        data = df.filter(pl.col("symbol") == sym).sort("timestamp").to_pandas()
        threshold = sym.split("-T")[-1] if "-T" in sym else sym
        fig.add_trace(
            go.Scatter(
                x=data["timestamp"],
                y=data["close"],
                mode="lines",
                name=f"T{threshold}",
                showlegend=(i == 1),
            ),
            row=i,
            col=1,
        )
    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=i, col=1)

fig.update_layout(
    height=250 * len(meetings),
    title_text="Rate Threshold Probabilities by Meeting",
    template="plotly_white",
)

fig.show()

# %% [markdown]
# ## 6. 日内价格动态
#
# OHLCV 数据记录日内价格区间。日内最高价与最低价之差反映日内不确定性和信息流。

# %%
# 添加日内区间
df_enriched = df.with_columns(
    (pl.col("high") - pl.col("low")).alias("intraday_range"),
)

# 计算每份合约的平均日内区间
range_stats = (
    df_enriched.group_by("symbol")
    .agg(
        pl.col("intraday_range").mean().alias("avg_range"),
        pl.col("intraday_range").max().alias("max_range"),
        pl.col("volume").mean().alias("avg_volume"),
    )
    .sort("avg_range", descending=True)
)

range_stats

# %% [markdown]
# ## 7. 用于机器学习的事件指标
#
# 将 Kalshi 概率转换为可供机器学习使用的特征。由于 `close` 已经是隐含概率，
# 可以直接由其构造动量、波动率和 regime 指标。

# %%
LOOKBACK = 5
VOL_WINDOW = 10

kalshi_features = df.sort("symbol", "timestamp").with_columns(
    (pl.col("close") - pl.col("close").shift(LOOKBACK).over("symbol")).alias("prob_momentum"),
    pl.col("close").diff().rolling_std(VOL_WINDOW).over("symbol").alias("prob_volatility"),
    pl.when(pl.col("close").rolling_std(VOL_WINDOW).over("symbol") > 0)
    .then(
        (pl.col("close") - pl.col("close").rolling_mean(VOL_WINDOW).over("symbol"))
        / pl.col("close").rolling_std(VOL_WINDOW).over("symbol")
    )
    .otherwise(0.0)
    .alias("prob_zscore"),
    ((pl.col("close") > 0.8) | (pl.col("close") < 0.2)).cast(pl.Int8).alias("high_confidence"),
    (pl.col("high") - pl.col("low")).alias("uncertainty"),
)

print(f"Feature matrix: {kalshi_features.shape}")
kalshi_features.select(
    "timestamp", "symbol", "close", "prob_momentum", "prob_volatility", "high_confidence"
).head(10)

# %%
# 最活跃合约的特征分布
active_sym = top_contracts[0]
active_features = kalshi_features.filter(
    (pl.col("symbol") == active_sym) & pl.col("prob_momentum").is_not_null()
)

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Probability Momentum", "Probability Z-Score"),
)

fig.add_trace(
    go.Histogram(
        x=active_features["prob_momentum"].to_list(),
        nbinsx=30,
        name="Momentum",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Histogram(
        x=active_features["prob_zscore"].to_list(),
        nbinsx=30,
        name="Z-Score",
        marker_color=COLORS["slate"],
    ),
    row=1,
    col=2,
)

fig.update_layout(
    title=f"ML Feature Distributions — {active_sym}",
    height=350,
    showlegend=False,
    template="plotly_white",
)

fig.show()

# %% [markdown]
# ## 8. 数据质量检查

# %%
quality_df = (
    df.group_by("symbol")
    .agg(
        pl.len().alias("observations"),
        pl.col("volume").mean().round(3).alias("avg_volume"),
        (pl.col("close").max() - pl.col("close").min()).round(3).alias("price_range"),
    )
    .sort("price_range", descending=True)
)
quality_df

# %% [markdown]
# 大多数 KXFED 合约的成交量有限，说明 Kalshi 的美联储利率市场仍在发展。价格变化
# 较明显、也就是阈值接近当前利率的合约，最适合用作机器学习特征。

# %% [markdown]
# ## 9. 保存扩充后的数据

# %%
output_dir = get_output_dir(4, "kalshi")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "kalshi_features.parquet"
kalshi_features.write_parquet(output_file)

print(f"Saved {len(kalshi_features)} observations to {output_file}")

# %% [markdown]
# ## 核心要点
#
# 1. **隐含概率等于收盘价**：Kalshi 合约价格直接编码市场对事件发生概率的估计，
#    无需转换；
#
# 2. **阈值结构**：每次会议对应多份合约，可形成利率结果的完整概率分布，
#    信息量高于单一预测；
#
# 3. **特征工程**：概率路径的动量、波动率和 z-score 可为利率敏感策略提供 regime
#    检测信号；
#
# 4. **流动性限制**：经济事件合约仍处于早期阶段，成交量明显低于传统衍生品市场。
#
# **下一节**：参见 [`13_polymarket_prediction_markets`](13_polymarket_prediction_markets.ipynb)，
# 了解流动性更高的 crypto 替代方案及跨平台比较。
