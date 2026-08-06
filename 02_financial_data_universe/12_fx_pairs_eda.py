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
# # 外汇货币对探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
# 分析外汇案例研究使用的 OANDA 20 货币对、4 小时频数据。外汇是 OTC 市场，没有集中成交
# 记录，因此报价与成交量都依赖具体交易场所。本 notebook 检查数据覆盖、报价惯例、OHLC
# 完整性，以及后续章节使用的 4 小时频到日频聚合。
#
# ## 学习目标
# - 读取并检查 20 个货币对的 4 小时 OHLC 与指示性成交量面板。
# - 区分直接报价、间接报价与交叉货币对。
# - 将外汇成交量理解为 OANDA 场内指标，而不是全市场权威成交记录。
# - 将 4 小时 bar 按 UTC 日历日聚合为日频，并检查缺口模式。
#
# ## 对应章节
# 第 2 章 §2.2“各资产类别的市场数据版图”中的外汇部分。基于该数据的外汇案例研究位于
# `case_studies/fx_pairs/`。
#
# ## 前置条件
# - `ML4T_DATA_PATH` 下已有 OANDA 4 小时外汇 Parquet 文件。
# - 可使用 loader `data.load_fx_pairs`。

# %%
"""外汇货币对：OANDA 货币对数据的探索性分析。"""

import polars as pl

from data import load_fx_pairs
from utils.data_quality import check_ohlc_invariants, per_asset_stats

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
# 本 notebook 通过标准 `load_fx_pairs()` API 分析完整的 12 货币对集合，没有需要暴露的
# `MAX_SYMBOLS` 或 `START_DATE` 参数。

# %% [markdown]
# ## 1. 读取并检查数据

# %%
fx_4h = load_fx_pairs(frequency="4h")

print("=== FX Dataset ===")
print(f"Shape: {fx_4h.shape}")
print(f"Columns: {fx_4h.columns}")
print(f"Date range: {fx_4h['timestamp'].min()} to {fx_4h['timestamp'].max()}")

# %% [markdown]
# ### 成交量说明
#
# **注意**：外汇是 OTC 市场。这里的成交量是 OANDA 提供的指示性估计，并非交易所权威数据，
# 不能按照股票市场集中成交量的含义解释。

# %%
fx_4h.head()

# %%
# 可用货币对
pairs = fx_4h["symbol"].unique().sort().to_list()
print(f"\nCurrency pairs ({len(pairs)}):")
for pair in pairs:
    print(f"  {pair}")

# %% [markdown]
# ### 代码标准化
#
# 原始数据使用下划线格式 `EUR_USD`，本数据集的标准格式是连接后的 `EURUSD`。转换方法如下：

# %%
# 标准化代码：EUR_USD → EURUSD。原始文件使用下划线，后续关联统一使用连接格式。
fx = fx_4h.with_columns(pl.col("symbol").str.replace("_", "").alias("symbol"))

print("Symbol normalization example:")
print("  Raw format: EUR_USD, USD_JPY, GBP_USD")
print("  Canonical:  EURUSD, USDJPY, GBPUSD")
print(f"\nNormalized pairs: {fx['symbol'].unique().sort().to_list()[:6]} ...")

# %% [markdown]
# ## 2. 数据覆盖概览

# %%
# 使用标准化代码按货币对汇总统计量
pairs = fx["symbol"].unique().sort().to_list()

pair_stats = per_asset_stats(
    fx,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

pair_stats.sort("avg_volume", descending=True)

# %% [markdown]
# ## 3. 报价惯例
#
# 外汇货币对遵循**基础货币/报价货币**惯例：
#
# | 货币对 | 含义 | 美元强弱方向 |
# |------|----------------|--------------|
# | EUR/USD = 1.10 | 1 欧元可兑换 1.10 美元 | 下跌表示美元走强 |
# | USD/JPY = 150 | 1 美元可兑换 150 日元 | 上涨表示美元走强 |
# | EUR/GBP = 0.86 | 1 欧元可兑换 0.86 英镑 | 交叉汇率，不含美元 |
#
# 构造方向一致的“美元指数”时，必须对 EUR/USD 与 GBP/USD 等直接报价取倒数。

# %%
# 使用标准代码划分报价方式
QUOTE_CONVENTIONS = {
    "EURUSD": ("Direct", "USD per EUR", "invert for USD strength"),
    "GBPUSD": ("Direct", "USD per GBP", "invert for USD strength"),
    "AUDUSD": ("Direct", "USD per AUD", "invert for USD strength"),
    "NZDUSD": ("Direct", "USD per NZD", "invert for USD strength"),
    "USDJPY": ("Indirect", "JPY per USD", "direct USD strength"),
    "USDCHF": ("Indirect", "CHF per USD", "direct USD strength"),
    "USDCAD": ("Indirect", "CAD per USD", "direct USD strength"),
    "EURGBP": ("Cross", "GBP per EUR", "no USD"),
    "EURJPY": ("Cross", "JPY per EUR", "no USD"),
}

quote_conventions = pl.DataFrame(
    [
        {"symbol": p, "convention": c, "meaning": m, "usd_strength": n}
        for p, (c, m, n) in QUOTE_CONVENTIONS.items()
        if p in pairs
    ]
)
quote_conventions

# %% [markdown]
# ## 4. 数据质量

# %%
# 检查 OHLC 不变量
invariants = check_ohlc_invariants(fx)
invariants

# %%
# 检查周末缺口；外汇每周交易五天，因此预期会出现此类缺口
eurusd = fx.filter(pl.col("symbol") == "EURUSD").sort("timestamp")

eurusd_gaps = eurusd.with_columns(
    pl.col("timestamp").diff().dt.total_hours().alias("hours_since_prev")
)

large_gaps = eurusd_gaps.filter(pl.col("hours_since_prev") > 24)
print(f"\nGaps > 24 hours (EURUSD): {len(large_gaps)} (should be weekends only)")

# %% [markdown]
# ## 5. 日频聚合
#
# 将 4 小时 bar 聚合为日频，以便与其他数据集保持一致。
#
# **说明**：这里以 UTC 午夜划分日期。实务中的外汇日频 bar 通常按交易时段截止点定义，
# 常见规则是纽约时间下午 5 点。生产环境应与券商约定对齐；本例按日历日聚合只用于探索。

# %%
# 日频聚合；使用 `group_by_dynamic` 前必须排序
fx_daily = (
    fx.sort("symbol", "timestamp")
    .group_by_dynamic("timestamp", every="1d", group_by="symbol")
    .agg(
        [
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        ]
    )
)

print(f"Daily aggregation (UTC boundaries) — shape: {fx_daily.shape}")
fx_daily.filter(pl.col("symbol") == "EURUSD").tail(5)

# %% [markdown]
# ## 要点
#
# 以下结果概括了外汇案例研究使用的 OANDA 4 小时频面板。
#
# ### 定量结果
# - **面板规模**：20 个货币对共 478,640 条 4 小时观测，覆盖 2011-01-02 至 2025-12-31；
#   每个货币对约有 23,920 至 23,945 个 4 小时 bar。
# - **流动性分层（按 OANDA 指示性成交量）**：GBPAUD、GBPJPY、EURCAD、GBPCHF 和 CHFJPY
#   排在前列，每 4 小时约 1.8 万至 2.8 万；NZDUSD、EURCHF、EURGBP、AUDUSD、USDCHF
#   位于末端，约 5,000 至 7,000。该排名只反映 *OANDA 场内* 情况。EURUSD、USDJPY 在
#   全球银行间市场的流动性最大，但单一零售交易场所无法完整反映这一点。
# - **OHLC 完整性**：100% 的 4 小时 bar 满足六项不变量，包括 high ≥ low/open/close、
#   low ≤ open/close、volume ≥ 0。
# - **交易时段缺口**：EURUSD 有 747 个相邻 bar 间隔超过 24 小时，与 14 年间约 770 次
#   周末休市相符，验证了每周五天、全天交易的日历结构。
# - **日频聚合**：按 UTC 边界聚合后，完整面板共有 94,642 行，约等于 4,732 个交易日
#   × 20 个货币对。
#
# ### 实务含义
# - **成交量**：只能作为该场所不同货币对之间的相对流动性指标，不能视为银行间市场
#   集中成交记录。
# - **报价取倒数**：构造美元强弱综合指标时，EUR/USD、GBP/USD、AUD/USD、NZD/USD
#   等直接报价必须取倒数；以美元为基础货币的货币对和交叉盘无需取倒数。
# - **日频时段约定**：按 UTC 日历日聚合便于与股票和加密资产面板关联，但它*不是*可交易
#   时段边界。下游 `case_studies/fx_pairs/` 已按券商规则使用纽约时间下午 5 点截止。
#
# **下一步**：`13_data_quality_framework` 将对本面板和前述数据集执行跨资产数据质量检查。
