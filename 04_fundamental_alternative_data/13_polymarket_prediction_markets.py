# %% [markdown]
# # Polymarket 预测市场：高流动性加密事件合约
#
# **第 4 章：基本面与另类数据**
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 按成交量计算，Polymarket 是全球最大的预测市场。该平台运行在 Polygon 区块链上，
# 并使用 USDC 结算。本 notebook 从统一数据流水线加载预先下载的 Polymarket OHLCV 数据，
# 再与前一个 notebook 的 Kalshi 数据比较，分析两个平台在流动性、定价和市场结构上的差异。
# 另提供可选的实时 API 演示，供交互式使用；自动运行时默认关闭。
#
# ## 学习目标
#
# 完成本 notebook 后，你应能够：
# - 理解 Polymarket 合约结构与链上运行机制；
# - 加载并分析预先下载的 Polymarket OHLCV 数据；
# - 在重叠市场（例如 Fed 利率决策）上比较 Polymarket 与 Kalshi；
# - 根据预测市场 OHLCV 构造隐含概率指标。
#
# ## 前后关联
#
# - **上游**：`data/prediction_markets/download.py`，执行批量下载；
# - **下游**：第 8 章事件特征、宏观 regime 指标；
# - **相关内容**：[`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)，
#   受 CFTC 监管的替代平台。

# %%
"""比较 Polymarket 加密事件合约与 Kalshi，并构造 ML 特征。"""

import warnings

warnings.filterwarnings("ignore")

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data.prediction_markets.loader import load_kalshi, load_polymarket
from utils.paths import get_output_dir
from utils.style import COLORS

# %% tags=["parameters"]
# 默认配置；CI 中由 Papermill 注入 override
LIVE = False

# %% [markdown]
# ## 1. Polymarket 合约结构
#
# Polymarket 在 Polygon blockchain 上使用 conditional token。每个 market 都有 YES 与 NO
# outcome token，并以 USDC 交易。
#
# | 特征 | 说明 |
# |------|------|
# | **Settlement** | USDC（stablecoin） |
# | **Position Limit** | 无 |
# | **Trading** | 24/7 |
# | **Fee** | Maker rebate、taker fee，约 1% 至 2% |
# | **Minimum Order** | 约 1 美元 |
#
# ### Polymarket 与 Kalshi 对比
#
# | 维度 | Polymarket | Kalshi |
# |------|------------|--------|
# | **Regulation** | 未监管 | CFTC-regulated |
# | **Liquidity** | 较高 | 较低 |
# | **美国用户访问** | 受限 | 可以 |
# | **Settlement** | USDC（crypto） | USD（fiat） |
# | **Position Limit** | 无 | 25,000 美元 |

# %% [markdown]
# ## 2. 加载 Polymarket 数据
#
# 加载由 `data/prediction_markets/download.py` 预先下载的 OHLCV data，使第 4 章 notebook
# 与全书其他部分的统一 data workflow 保持一致。

# %%
df = load_polymarket()

print(f"Loaded {len(df):,} observations across {df['symbol'].n_unique()} markets")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

df.group_by("symbol").len().rename({"len": "days"}).sort("symbol")


# %% [markdown]
# ## 3. 合约池
#
# 下载的数据集包含经过筛选的非政治类 Polymarket 合约日频 OHLCV bar。`close` 表示
# YES 结果的隐含概率。与 Kalshi 比较前，先汇总已下载的合约池。


# %%
# 使用 Polars 原生正则表达式链，而不是 Python UDF，将每份合约映射到本章讨论的四个
# 交易相关类别：monetary_policy、crypto、commodities、geopolitics。推断结果优先于
# loader 提供的粗粒度供应商类别。例如，`economics` 类别下的 Fed 利率合约在此映射为
# monetary_policy，确保下文的跨平台 Fed 比较能够识别。未匹配的合约依次回退到供应商
# 类别和 `other`。
slug = pl.col("symbol").str.to_lowercase().str.replace_all("-", " ")
inferred_category = (
    pl.when(slug.str.contains(r"\b(fed|interest rate|fomc|inflation|cpi|gdp)\b"))
    .then(pl.lit("monetary_policy"))
    .when(slug.str.contains(r"\b(bitcoin|btc|ethereum|eth|crypto|solana)\b"))
    .then(pl.lit("crypto"))
    .when(slug.str.contains(r"\b(crude oil|gold|s&p|nasdaq|spy|stock)\b"))
    .then(pl.lit("commodities"))
    .when(slug.str.contains(r"\b(iran|china|russia|war|ceasefire|ukraine)\b"))
    .then(pl.lit("geopolitics"))
    .otherwise(None)
)

df = df.with_columns(
    pl.coalesce(inferred_category, pl.col("category"), pl.lit("other")).alias("market_category"),
    (pl.col("high") - pl.col("low")).alias("intraday_range"),
    (pl.col("close") - 0.5).abs().alias("conviction"),
    ((pl.col("close") > 0.8) | (pl.col("close") < 0.2)).cast(pl.Int8).alias("high_confidence"),
)

contracts = (
    df.group_by(["symbol", "market_category"])
    .agg(
        pl.col("close").first().alias("initial_prob"),
        pl.col("close").last().alias("latest_prob"),
        pl.col("volume").sum().alias("total_volume"),
        pl.col("intraday_range").mean().alias("avg_intraday_range"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("observations"),
    )
    .sort("total_volume", descending=True)
)
contracts

# %% [markdown]
# 统一下载流程只处理经过筛选、具有有效历史的非政治类合约。与运行时查询 Polymarket
# 实时市场相比，这种方式更适合可复现的 Notebook 执行。

# %% [markdown]
# ## 4. 市场分类
#
# 按宽口径事件类别比较已下载的 Polymarket 市场。

# %%
category_stats = (
    contracts.group_by("market_category")
    .agg(
        pl.len().alias("n_markets"),
        pl.col("total_volume").sum().alias("total_volume"),
        pl.col("avg_intraday_range").mean().alias("avg_intraday_range"),
        pl.col("latest_prob").mean().alias("avg_latest_prob"),
    )
    .sort("total_volume", descending=True)
)
category_stats

# %% [markdown]
# ## 5. 隐含概率分布
#
# 收盘价表示市场对事件发生概率的隐含估计。这里可视化已下载合约池中各合约的最新概率。

# %%
valid_prices = contracts.filter(pl.col("latest_prob").is_not_null())

fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=valid_prices["latest_prob"].to_list(),
        nbinsx=20,
        marker_color=COLORS["blue"],
        opacity=0.8,
    )
)

fig.update_layout(
    title=dict(
        text="Distribution of Latest Implied Probabilities (Downloaded Polymarket Markets)",
        y=0.95,
    ),
    xaxis_title="Latest Implied Probability",
    yaxis_title="Number of Contracts",
    xaxis=dict(tickformat=".0%", range=[0, 1.05]),
    template="plotly_white",
    height=450,
    margin=dict(t=90, b=60, l=60, r=40),
)

fig.show()

# %% [markdown]
# 概率接近 0 或 1 的合约反映接近共识的结果。位于 0.2 至 0.8 之间的合约仍有较大
# 不确定性，此时预测市场信号对特征工程
# 通常也最有价值。

# %% [markdown]
# ## 6. 成交量与日内区间
#
# 当前快照中，每个市场只有 1 至 2 根日频 bar，因此各合约的总成交量基本不变；按 bar
# 求和得到的代理值集中在很窄区间，对应散点图会退化为垂直条带。为避免提供误导性图形，
# 这里改用表格报告相同信息：在各类别内按平均日内区间排序合约。扩大下载窗口、增加每个
# 市场的 bar 数后，散点图才会恢复常见的成交量与波动率离散关系。

# %%
category_colors = {
    "monetary_policy": COLORS["amber"],
    "crypto": COLORS["slate"],
    "commodities": COLORS["blue"],
    "geopolitics": COLORS.get("rose", "#e11d48"),
    "other": "#94a3b8",
}

contracts.select(
    "symbol",
    "market_category",
    "total_volume",
    "avg_intraday_range",
).sort("avg_intraday_range", descending=True).head(10)

# %% [markdown]
# 高成交量、高日内区间合约的概率会对新信息产生显著反应，适合作为事件特征或跨平台
# 比较的候选对象。

# %% [markdown]
# ## 7. 概率演化
#
# 使用已下载的 OHLCV 数据，检查最活跃合约的概率如何随时间演化。

# %%
# 选择快照内概率变动最大的三份合约，即 `|latest_prob-initial_prob|` 最大者。若按
# `total_volume` 选择，可能选中两根 bar 都在 0 或 1 附近横盘的合约，导致图表几乎为空。
movers = (
    contracts.with_columns(
        (pl.col("latest_prob") - pl.col("initial_prob")).abs().alias("abs_move"),
    )
    .filter(pl.col("latest_prob").is_not_null() & pl.col("initial_prob").is_not_null())
    .sort("abs_move", descending=True)
    .head(3)
)
top_contracts = movers["symbol"].to_list()

fig = go.Figure()
palette = [COLORS["blue"], COLORS["amber"], COLORS["slate"]]

for sym, color in zip(top_contracts, palette, strict=False):
    data = df.filter(pl.col("symbol") == sym).sort("timestamp").to_pandas()
    label = sym[:50] + "..." if len(sym) > 50 else sym
    fig.add_trace(
        go.Scatter(
            x=data["timestamp"],
            y=data["close"],
            mode="lines+markers",
            name=label,
            line=dict(color=color, width=2),
        )
    )

fig.update_layout(
    title=dict(
        text="Probability Evolution for Top-Mover Polymarket Contracts",
        y=0.97,
    ),
    xaxis_title="Date",
    yaxis_title="Implied Probability",
    yaxis=dict(tickformat=".0%", range=[0, 1.05]),
    template="plotly_white",
    height=500,
    margin=dict(t=160, b=60, l=60, r=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
)

fig.show()

# %% [markdown]
# 教材内置快照覆盖 24 小时，每份合约只有 1 至 2 根日频 bar，因此轨迹接近水平。下载器
# 默认配置用于可复现的 smoke test，而不是长期历史研究。可通过
# `--max-markets-per-category` 与 `--search-results-per-query` 扩大窗口，取得多周历史。
# 信息量最高的合约应同时满足：概率有显著变动，且在部分样本期内未停留在 0 或 1 的
# 无信息端点。

# %% [markdown]
# ## 8. 可选的实时市场发现演示
#
# Notebook 主流程应使用统一下载的数据。交互式探索时，可通过 Papermill 或 Notebook
# 将 `LIVE=True`，检查当前 Polymarket 市场池，不影响常规测试运行。

# %%
live_snapshot = None

if LIVE:
    from ml4t.data.providers.polymarket import PolymarketProvider

    provider = PolymarketProvider()
    live_markets = provider.list_markets(active=True, closed=False, limit=200)
    provider.close()

    live_snapshot = pl.DataFrame(
        {
            "slug": [m.get("slug", "") for m in live_markets],
            "question": [m.get("question", "")[:80] for m in live_markets],
            "volume": [float(m.get("volume", 0)) for m in live_markets],
            "liquidity": [float(m.get("liquidity", 0)) for m in live_markets],
        }
    ).sort("volume", descending=True)

    print(f"LIVE=True: fetched {len(live_snapshot)} active Polymarket markets")
else:
    print("LIVE=False: skipping live Polymarket API demo")

live_snapshot.head(10) if live_snapshot is not None else None

# %% [markdown]
# ## 9. Fed 利率市场：跨平台比较
#
# Polymarket 与 Kalshi 均提供美联储利率决议的二元合约，适合进行跨平台比较。这里从
# 本地加载 Kalshi OHLCV 数据，见 Notebook 13，并与已下载的 Polymarket 货币政策合约
# 比较。

# %%
kalshi_df = load_kalshi()

print(f"Kalshi: {len(kalshi_df):,} observations, {kalshi_df['symbol'].n_unique()} contracts")
print(f"Date range: {kalshi_df['timestamp'].min()} to {kalshi_df['timestamp'].max()}")

# %%
fed_markets = contracts.filter(pl.col("market_category") == "monetary_policy")

print(f"Polymarket Fed/Macro markets: {len(fed_markets)}")

fed_markets.select("symbol", "latest_prob", "total_volume", "avg_intraday_range")

# %% [markdown]
# ## 10. Kalshi 利率阈值概率
#
# Kalshi 为每次 FOMC 会议提供多份阈值合约，例如利率高于 4.00%、4.25%、4.50%。这些
# 合约共同构成利率结果的概率分布。这里并排展示 Kalshi 最新价格与已下载的 Polymarket
# 货币政策概率。

# %%
kalshi_latest = (
    kalshi_df.sort("timestamp")
    .group_by("symbol")
    .agg(
        pl.col("close").last().alias("kalshi_prob"),
        pl.col("volume").sum().alias("kalshi_volume"),
        pl.col("timestamp").max().alias("last_date"),
    )
    .sort("symbol")
)
kalshi_latest

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Kalshi: KXFED Thresholds",
        "Polymarket: Monetary Policy",
    ),
    horizontal_spacing=0.18,
)

kalshi_data = kalshi_latest.to_pandas()
labels = [s.split("-T")[-1] if "-T" in s else s for s in kalshi_data["symbol"]]

fig.add_trace(
    go.Bar(
        x=labels,
        y=kalshi_data["kalshi_prob"],
        marker_color=COLORS["blue"],
        name="Kalshi",
    ),
    row=1,
    col=1,
)

if not fed_markets.is_empty():
    fed_data = fed_markets.filter(pl.col("latest_prob").is_not_null()).to_pandas()
    fed_labels = [s[:35] + "..." if len(s) > 35 else s for s in fed_data["symbol"]]

    fig.add_trace(
        go.Bar(
            x=fed_labels,
            y=fed_data["latest_prob"],
            marker_color=COLORS["amber"],
            name="Polymarket",
        ),
        row=1,
        col=2,
    )

# %%
fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=1, col=1)
fig.update_yaxes(tickformat=".0%", range=[0, 1.05], row=1, col=2)
fig.update_xaxes(tickangle=45, row=1, col=1)
fig.update_xaxes(tickangle=45, row=1, col=2)

fig.update_layout(
    title=dict(text="Fed Rate Markets: Kalshi vs Polymarket", y=0.98),
    height=600,
    template="plotly_white",
    showlegend=True,
    legend=dict(orientation="h", yanchor="top", y=-0.35, xanchor="center", x=0.5),
    margin=dict(t=110, b=180, l=60, r=40),
)
# 下移 subplot title，为 plot area 顶部 legend 留出空间
for ann in fig.layout.annotations:
    ann.update(y=1.05)

fig.show()

# %% [markdown]
# Kalshi 的阈值结构，即利率高于 X%，能更完整地展示利率结果的概率分布。Polymarket
# 倾向于将同一底层事件拆为独立的是/否问题。两者编码的信息相近，但合约设计不同。

# %% [markdown]
# ## 11. 成交量比较
#
# 两个数据集都提供按各自平台口径定义的成交量字段。绝对单位不能直接比较，但相对活跃度
# 仍可用于识别各平台内最重要的合约。

# %% [markdown]
# Polymarket 的 `volume` 表示每根 bar 的 USDC 名义成交额；Kalshi 则报告日度合约成交
# 数量。两者不能直接比较。下表应按列阅读，用于各平台内部的合约排序，不能解释为跨平台
# 成交量比率。

# %%
pl.DataFrame(
    {
        "provider": ["Polymarket (Fed)", "Kalshi (all KXFED)"],
        "volume": [
            fed_markets["total_volume"].sum(),
            kalshi_df["volume"].sum(),
        ],
        "unit": ["USDC notional (sum of bars)", "contracts (daily OHLCV sum)"],
    }
)

# %%
fed_markets.select("symbol", "total_volume", "avg_intraday_range").sort(
    "total_volume", descending=True
)

# %% [markdown]
# 在各平台内部，最活跃的合约往往信息量最高，因为它们聚合更多观点，对新信息的价格响应
# 也更清晰。

# %% [markdown]
# ## 12. 用于 ML 的事件指标
#
# 已下载的 OHLCV 数据可用于构造简单事件特征：隐含概率、conviction、日内区间和
# high-confidence 标记。

# %%
features = df.select(
    [
        "timestamp",
        "symbol",
        pl.col("market_category").alias("category"),
        "open",
        "high",
        "low",
        "close",
        "volume",
        "intraday_range",
        "conviction",
        "high_confidence",
    ]
)

print(f"Feature matrix: {features.shape}")

features.select(
    "timestamp",
    "symbol",
    "close",
    "conviction",
    "high_confidence",
    "intraday_range",
    "category",
).head(15)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Conviction by Category", "Intraday Range"),
    horizontal_spacing=0.15,
)

for cat in ["monetary_policy", "crypto", "commodities", "geopolitics"]:
    subset = features.filter(pl.col("category") == cat)
    if subset.is_empty():
        continue
    color = category_colors.get(cat, "#94a3b8")

    fig.add_trace(
        go.Box(
            y=subset["conviction"].to_list(),
            name=cat.replace("_", " ").title(),
            marker_color=color,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Box(
            y=subset["intraday_range"].to_list(),
            name=cat.replace("_", " ").title(),
            marker_color=color,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.update_yaxes(title_text="Conviction (|p - 0.5|)", row=1, col=1)
fig.update_yaxes(title_text="Intraday Range", tickformat=".1%", row=1, col=2)

fig.update_layout(
    title=dict(text="ML Feature Distributions by Market Category", y=0.98),
    height=550,
    template="plotly_white",
    legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="center", x=0.5),
    margin=dict(t=100, b=130, l=60, r=40),
)
for ann in fig.layout.annotations:
    ann.update(y=1.05)

fig.show()

# %% [markdown]
# 货币政策市场通常具有较高 conviction，价格接近 0 或 1，因为 FOMC 结果往往已被充分
# 预期。加密资产与商品市场的离散程度更高，提供更多由 ML 驱动的信号机会。

# %% [markdown]
# ## 13. 数据质量评估

# %%
quality = (
    features.group_by("category")
    .agg(
        pl.len().alias("n_markets"),
        pl.col("volume").mean().alias("avg_volume"),
        pl.col("intraday_range").mean().alias("avg_intraday_range"),
        pl.col("conviction").mean().alias("avg_conviction"),
        pl.col("high_confidence").mean().alias("pct_high_confidence"),
    )
    .sort("avg_volume", descending=True)
)
quality

# %% [markdown]
# ## 14. 保存增强数据

# %%
output_dir = get_output_dir(4, "polymarket")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "polymarket_features.parquet"
features.write_parquet(output_file)

print(f"Saved {len(features)} Polymarket feature rows to {output_file}")

# %% [markdown]
# ## 核心结论
#
# 1. **统一 data path**：本 notebook 默认使用共享的
#    `data/prediction_markets/download.py` pipeline，与全书整体 workflow 一致；
#
# 2. **已下载 OHLCV 足以支持建模**：notebook 运行时无需调用 live API，即可取得 probability
#    level、conviction 与 intraday range；
#
# 3. **保留可选 live demo**：需要交互式 market discovery、关注当前 Polymarket snapshot 时，
#    可设置 `LIVE=True`；
#
# 4. **两个平台具有互补性**：Kalshi 提供更丰富的 threshold structure，Polymarket 则提供
#    范围更广的 crypto-native event universe。结合两者可获得更完整视角。
#
# **上一节**：参见
# [`12_kalshi_prediction_markets`](12_kalshi_prediction_markets.ipynb)，使用预先下载的
# Kalshi data 分析 OHLCV time series。
