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
# # 链上基本面：将 DeFi TVL 作为另类数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应小节**：另类数据评估见 4.4 节
#
# ## 研究目的
#
# 数字资产具有传统市场难以达到的透明度：所有交易均公开且可核验。这种“彻底透明”使
# 研究者能够分析协议指标与生态健康状况。本 Notebook 展示如何获取并分析 **DeFi 总锁仓
# 价值（Total Value Locked，TVL）**，将其作为链上基本面指标。
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 理解 TVL 作为 DeFi 协议基本面指标的含义；
# - 从免费且无需 API 密钥的 DeFi Llama 加载真实 TVL 数据；
# - 通过 ml4t-data 的 CoinGecko 数据源加载 ETH 价格；
# - 计算供交易策略使用的链上特征；
# - 分析 TVL 与加密资产收益率的关系。
#
# ## 数据源（均免费）
#
# | 数据源 | 指标 | API |
# |--------|------|-----|
# | **DeFi Llama** | 按区块链、协议、类别划分的 TVL | `api.llama.fi/` |
# | **CoinGecko** | 通过 ml4t-data 获取 ETH/BTC 价格 | `CoinGeckoProvider` |
#
# ## 前后关联
#
# - **上游**：免费公开 API，无需付费数据；
# - **下游**：第 8 章加密资产特征、第 12 章加密资产模型；
# - **相关内容**：`07_macro_data_alignment.py`，传统宏观数据对齐；
# - **评估**：`11_defi_tvl_evaluation.py`，另类数据尽职调查。
#
# ## 核心概念
#
# - **TVL（Total Value Locked）**：存入 DeFi 协议的资产；
# - **区块链 TVL**：锁定在某条区块链上的总价值，例如 Ethereum、Solana；
# - **协议 TVL**：锁定在特定协议中的价值，例如 Aave、Uniswap；
# - **TVL/市值**：加密资产生态的估值比率。

# %%
"""获取并分析 DeFi TVL，将其作为加密资产交易信号的链上基本面数据。"""

import warnings

warnings.filterwarnings("ignore")

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_coingecko_ohlcv, load_defillama_chain_tvl

print("On-Chain Fundamentals: DeFi TVL Analysis")


# %% tags=["parameters"]
# 默认配置；CI 中由 Papermill 注入覆盖参数

# %% [markdown]
# ---
#
# ## 第 1 节：理解 DeFi TVL
#
# **总锁仓价值（TVL）**衡量存入去中心化金融协议的加密资产总价值，可用于观察：
#
# - **生态健康状况**：TVL 越高，表示投入的资本越多，生态越强；
# - **协议采用率**：TVL 增长通常表示用户增加或资本流入；
# - **收益机会**：TVL 经常与流动性挖矿活动相关；
# - **风险偏好**：TVL 回撤往往早于更广泛的加密资产价格调整。
#
# ### TVL 对交易研究的意义：待检验假设
#
# 下表是常见的初始叙事；第 7、8 节将在合并后的样本区间内逐项做实证检验。
#
# | 模式 | 常见解读 |
# |------|----------|
# | TVL 增速 > ETH 增速 | 资本流入；DeFi 情绪偏多 |
# | TVL 下降 + ETH 稳定 | 风险偏好下降；资本退出 DeFi |
# | TVL 激增 | 出现新的收益机会或协议上线 |
# | TVL 暴跌 | 漏洞攻击、清算或市场恐慌 |

# %% [markdown]
# ---
#
# ## 第 2 节：从 DeFi Llama 加载 DeFi TVL
#
# TVL 快照由仓库统一的下载器获取，并将 DeFi Llama 数据缓存为 Parquet。数据落盘后，
# 本 Notebook 可完全离线运行：
#
# ```bash
# python data/crypto/onchain/download.py --dataset defillama
# ```
#
# 若文件缺失，加载器会抛出 `DataNotFoundError` 并给出准确命令，不会隐式访问网络或使用
# 合成数据作为替代。若某条区块链的数据尚未落盘，读者可以直接按提示执行命令。

# %%
total_tvl = load_defillama_chain_tvl("total").with_columns(
    (pl.col("tvl_usd") / 1e9).alias("tvl_bn")
)
print(f"Total TVL data: {total_tvl.shape}")
print(f"Date range: {total_tvl['timestamp'].min()} → {total_tvl['timestamp'].max()}")
total_tvl.tail(5)

# %%
# 分区块链 TVL；默认使用 Ethereum、Solana、BSC、Arbitrum
chains = ["Ethereum", "Solana", "BSC", "Arbitrum"]
chain_tvls = []
for chain in chains:
    df = load_defillama_chain_tvl(chain).rename({"tvl_usd": f"tvl_{chain.lower()}"})
    chain_tvls.append(df)
    print(f"  {chain}: {len(df):,} observations")

chain_data = chain_tvls[0]
for df in chain_tvls[1:]:
    chain_data = chain_data.join(df, on="timestamp", how="full", coalesce=True)
chain_data = chain_data.sort("timestamp").fill_null(0)
print(f"\nChain TVL data: {chain_data.shape}")
chain_data.tail(5)

# %% [markdown]
# ---
#
# ## 第 3 节：通过 CoinGecko 加载 ETH 价格
#
# 使用 `ml4t-data` 的 CoinGeckoProvider 获取口径一致的价格数据。

# %%
# ETH 价格来自同一个统一下载器
# (python data/crypto/onchain/download.py --dataset coingecko).
# 免费层只覆盖最近 365 日；重新运行下载器可刷新数据。若需要更长历史，应改用提供付费层
# 的数据服务商。
eth_prices = load_coingecko_ohlcv("ethereum")
print(f"ETH prices: {eth_prices.shape}")
print(f"Window: {eth_prices['timestamp'].min()} → {eth_prices['timestamp'].max()}")

# %% [markdown]
# ---
#
# ## 第 4 节：合并 TVL 与价格数据
#
# 合并数据的区间受 CoinGecko 免费层最近 365 日限制。TVL 序列本身始于 2017 年；若改用
# 付费价格数据源，或 `02_crypto_perps_funding` 中加载的更长 Binance/Kraken 历史，即可将
# 分析扩展到完整 TVL 历史。

# %%
combined = (
    total_tvl.join(
        eth_prices.rename({"price_usd": "eth_price", "volume_usd": "eth_volume"}),
        on="timestamp",
        how="inner",
    )
    .join(
        chain_data.with_columns(pl.col("timestamp").cast(pl.Date)),
        on="timestamp",
        how="left",
    )
    .fill_null(strategy="forward")
)

print(f"Combined dataset: {combined.shape}, columns: {combined.columns}")
combined.tail(5)

# %% [markdown]
# ---
#
# ## 第 5 节：可视化 TVL 与 ETH 价格的关系

# %%
# 绘制 TVL 与 ETH 价格
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=("Total DeFi TVL", "ETH Price"),
    row_heights=[0.5, 0.5],
)

fig.add_trace(
    go.Scatter(x=combined["timestamp"], y=combined["tvl_bn"], name="TVL ($B)", fill="tozeroy"),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=combined["timestamp"],
        y=combined["eth_price"],
        name="ETH Price",
        line=dict(color="#ff7f0e"),
    ),
    row=2,
    col=1,
)

fig.update_layout(title="DeFi TVL vs ETH Price", height=600, showlegend=True)
fig.update_yaxes(title_text="TVL (Billions USD)", row=1, col=1)
fig.update_yaxes(title_text="ETH Price (USD)", row=2, col=1)
fig.show()

# %%
chain_cols = [
    c for c in combined.columns if c.startswith("tvl_") and c not in {"tvl_bn", "tvl_usd"}
]
recent = combined.filter(pl.col("timestamp") > pl.col("timestamp").max() - pl.duration(days=30))
chain_totals = {col.replace("tvl_", "").title(): recent[col].mean() / 1e9 for col in chain_cols}

fig = go.Figure(
    data=[
        go.Pie(
            labels=list(chain_totals.keys()),
            values=list(chain_totals.values()),
            hole=0.4,
        )
    ]
)
fig.update_layout(title="Ethereum Dominates DeFi TVL — Trailing 30-Day Average")
fig.show()

# %% [markdown]
# ---
#
# ## 第 6 节：构造链上交易特征


# %%
def create_tvl_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 TVL 动量、估值与市场状态特征。"""
    return df.with_columns(
        pl.col("tvl_bn").pct_change(7).alias("tvl_growth_7d"),
        pl.col("tvl_bn").pct_change(30).alias("tvl_growth_30d"),
        pl.col("tvl_bn").pct_change(90).alias("tvl_growth_90d"),
        pl.col("tvl_bn").rolling_mean(7).alias("tvl_ma7"),
        pl.col("tvl_bn").rolling_mean(30).alias("tvl_ma30"),
        (
            (pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(90))
            / pl.col("tvl_bn").rolling_std(90)
        ).alias("tvl_zscore"),
        pl.col("eth_price").pct_change(7).alias("eth_return_7d"),
        pl.col("eth_price").pct_change(30).alias("eth_return_30d"),
    ).with_columns(
        (pl.col("tvl_bn") / pl.col("eth_price")).alias("tvl_price_ratio"),
        (pl.col("tvl_growth_30d") - pl.col("eth_return_30d")).alias("tvl_eth_spread"),
        pl.when(pl.col("tvl_zscore") > 1.0)
        .then(pl.lit("expansion"))
        .when(pl.col("tvl_zscore") < -1.0)
        .then(pl.lit("contraction"))
        .otherwise(pl.lit("neutral"))
        .alias("tvl_regime"),
    )


features = create_tvl_features(combined)
print(f"Features created: {len(features.columns)} columns")

features.select(
    "timestamp",
    "tvl_bn",
    "eth_price",
    "tvl_growth_30d",
    "eth_return_30d",
    "tvl_eth_spread",
    "tvl_regime",
).tail(10)

# %% [markdown]
# ---
#
# ## 第 7 节：分析 TVL 交易信号
#
# 检验 TVL 动量能否预测未来 ETH 收益率。

# %%
# 计算远期收益率
analysis = features.with_columns(
    [
        pl.col("eth_return_30d").shift(-30).alias("fwd_eth_return_30d"),
        pl.col("eth_return_7d").shift(-7).alias("fwd_eth_return_7d"),
    ]
).filter(pl.col("fwd_eth_return_30d").is_not_null())

# 市场状态分析
regime_returns = (
    analysis.filter(pl.col("tvl_regime").is_not_null())
    .group_by("tvl_regime")
    .agg(
        pl.col("fwd_eth_return_30d").mean().alias("avg_fwd_return"),
        pl.col("fwd_eth_return_30d").std().alias("std_fwd_return"),
        pl.len().alias("n_obs"),
        (pl.col("fwd_eth_return_30d") > 0).mean().alias("win_rate"),
    )
    .sort("avg_fwd_return", descending=True)
)

regime_returns

# %%
# 可视化各市场状态的收益率
fig = go.Figure(
    data=[
        go.Bar(
            x=regime_returns["tvl_regime"],
            y=regime_returns["avg_fwd_return"],
            text=[f"{r:.1%}" if r is not None else "N/A" for r in regime_returns["avg_fwd_return"]],
            textposition="auto",
            marker_color=["#2ca02c", "#7f7f7f", "#d62728"],
        )
    ]
)

fig.update_layout(
    title="Forward ETH Returns Reverse the Naive Bullish-Expansion Story",
    xaxis_title="TVL Regime (90-day z-score)",
    yaxis_title="Average Forward 30-Day Return",
    yaxis_tickformat=".1%",
    height=400,
)
fig.show()

# %% [markdown]
# 实证市场状态排序与第 1 节的朴素叙事相反。在本地最近一年样本中，**expansion** 状态，
# 即 TVL 高于 90 日均值一个标准差以上时，未来 30 日 ETH 平均收益率最差；**neutral**
# 区间表现最好。该结果可从两方面理解：
#
# 1. **TVL 均值回归**：z-score 高于 +1 表示 TVL 已处于偏高位置，相比继续上行，更可能
#    回归均值，并拖累远期收益率；
# 2. **样本窗口依赖**：CoinGecko 免费层窗口只覆盖一个 365 日区间，其中同时包含 TVL
#    峰值与回撤。只有接入付费数据源并扩展历史后，才能判断该模式是否构成稳定信号。
#
# 因此，第 1 节“TVL 增长 → 看多”的定性表格只是待检验假设，不是已验证结论。下一个单元
# 的 IC 分析将量化这一关系的线性形式。

# %%
ic = (
    analysis.filter(
        pl.col("tvl_growth_30d").is_not_null() & pl.col("fwd_eth_return_30d").is_not_null()
    )
    .select(pl.corr("tvl_growth_30d", "fwd_eth_return_30d"))
    .item()
)
band = "moderate" if abs(ic) > 0.1 else "weak" if abs(ic) > 0.05 else "negligible"
print(f"IC(TVL growth → forward 30d ETH return) = {ic:+.3f}  ({band} linear signal)")

# %% [markdown]
# ---
#
# ## 第 8 节：汇总统计
#
# 汇总合并样本区间内 TVL 的水平、离散程度与近期动态，并报告最新读数。

# %%
features.select(
    pl.col("tvl_bn").min().round(1).alias("tvl_min_bn"),
    pl.col("tvl_bn").max().round(1).alias("tvl_max_bn"),
    pl.col("tvl_bn").mean().round(1).alias("tvl_mean_bn"),
    pl.col("tvl_bn").std().round(1).alias("tvl_std_bn"),
    (pl.col("tvl_growth_30d").mean() * 100).round(2).alias("avg_30d_growth_pct"),
    (pl.col("tvl_eth_spread").mean() * 100).round(2).alias("avg_tvl_eth_spread_pct"),
)

# %%
features.tail(1).select(
    "timestamp",
    pl.col("tvl_bn").round(1).alias("tvl_bn"),
    pl.col("eth_price").round(0).alias("eth_price"),
    "tvl_regime",
)

# %% [markdown]
# ---
#
# ## 核心结论
#
# 1. **DeFi Llama 免费提供多年 TVL 面板**：总序列从 2017-09-27 延续至当前日期；各区块链
#    的覆盖从其上线时开始，例如 Solana 与 Arbitrum 为 2021 年，BSC 为 2020 年；
# 2. **价格数据源是约束分析区间的主要因素**：CoinGecko 免费层将历史限制在 365 日，合并
#    后的面板因此只有最近一年。更长期研究需要付费数据源或交易所 OHLCV 历史；
# 3. **按最近 30 日各区块链 TVL 份额计算，Ethereum 仍占主导**，其余份额由 Solana、BSC
#    与 Arbitrum 分配；
# 4. **在当前样本区间内，朴素的“扩张 = 看多”叙事与实证结果相反**：+1σ TVL 状态的未来
#    30 日 ETH 收益率最差；TVL 增长与远期收益率的线性 IC 较小且为正。第 1 节的市场状态表
#    应视为假设模板，而不是已验证规则；
# 5. **TVL 应进入特征集，而不应直接充当结论**：它只是一个跨资产信号。得出交易结论前，
#    应与价格动量、资金费率与宏观特征结合。
#
# ## 后续学习
#
# - `11_defi_tvl_evaluation.py`：按照第 4 章另类数据框架，对 TVL 信号做正式的 alpha、衰减
#   与成本评估；
# - 第 8 章：加密资产特征工程，包括链上综合得分；
# - 第 12 章：将 TVL 特征输入梯度提升模型，构建加密资产交易模型。
