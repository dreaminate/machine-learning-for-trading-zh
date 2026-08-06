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
# # ETF 探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：分析来自 Yahoo Finance 的 100 只候选 ETF，确认其类别覆盖、历史长度与
# 数据质量，为 ETF 轮动案例研究建立数据基础。
#
# **学习目标**：
#
# - 通过 `data.load_etfs` 读取 ETF 面板并检查标准 schema。
# - 计算每只 ETF 的数据覆盖期，识别历史较短的产品。
# - 检查完整面板的 OHLC 不变量与缺失率。
# - 比较不同资产类别的流动性和价格区间。
#
# **对应章节**：§2.2“各资产类别的市场数据版图”中的 ETP 部分。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；ETF Parquet 数据已存放在
# `ML4T_DATA_PATH/etfs/market/`。若数据缺失，执行 `python data/etfs/market/download.py`。

# %%
"""ETF：多资产 ETF 池的探索性数据分析。"""

import polars as pl
from ml4t.data.etfs import ETFDataManager

from data import load_etfs
from utils.data_quality import check_ohlc_invariants, per_asset_stats
from utils.paths import REPO_ROOT

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部 ETF

# %% [markdown]
# ## 1. 读取并检查数据
#
# ETF 池存储在一个 Parquet 文件中，其中包含跨多个资产类别的 50 只 ETF 日频 OHLCV 数据。

# %%
etfs = load_etfs()

print("=== ETF Dataset ===")
print(f"Shape: {etfs.shape}")
print(f"Columns: {etfs.columns}")

# %%
# Schema 概览
print("\nSchema:")
for col, dtype in etfs.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# ### 复权价格
#
# Yahoo Finance 返回已经处理拆股和分红的 OHLC。`close` 即复权收盘价，因此可以直接
# 计算收益率，不需要单独的 `adj_close` 列。

# %% [markdown]
# ## 2. 数据覆盖概览

# %%
# ETF 代码去重
symbols = etfs["symbol"].unique().sort().to_list()
print("=== Coverage ===")
print(f"Number of ETFs: {len(symbols)}")
print(f"\nSymbols: {', '.join(symbols)}")

# %%
# 整体日期范围
date_range = etfs.select(
    [
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.col("timestamp").n_unique().alias("unique_dates"),
    ]
)

print(f"\nDate range: {date_range['start'][0]} to {date_range['end'][0]}")
print(f"Trading days: {date_range['unique_dates'][0]}")

# %%
symbol_stats = per_asset_stats(
    etfs,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

full_start = date_range["start"][0]
full_end = date_range["end"][0]

partial = symbol_stats.filter(
    (pl.col("start").cast(pl.Date) != pl.lit(full_start).cast(pl.Date))
    | (pl.col("end").cast(pl.Date) != pl.lit(full_end).cast(pl.Date))
)

print(f"Symbols with full coverage: {len(symbol_stats) - len(partial)}")
print(f"Symbols with partial coverage: {len(partial)}")

# %% [markdown]
# 多数 ETF 在数据集起点 2006 年之前已经上市，但仍有相当一部分产品成立较晚。下表中，
# 首次观测日期晚于 2006-01-03 的 ETF 即属于后者。

# %%
partial.select(["symbol", "start", "end", "rows"]).sort("start")

# %% [markdown]
# ## 3. ETF 分类
#
# 六个类别覆盖轮动案例研究所需的主要资产类别，共计 50 只 ETF。完整候选池包含 100 只，
# 其余 50 只留待第 6 章构建交易股票池时筛选。

# %%
ETF_CATEGORIES = {
    "US Equity Broad": ["SPY", "QQQ", "IWM", "DIA", "VTI", "MDY", "IJR"],
    "US Sectors": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "VNQ", "IYR"],
    "International": [
        "EFA",
        "EEM",
        "VEA",
        "VWO",
        "EWJ",
        "EWG",
        "FXI",
        "EWZ",
        "EWY",
        "EWC",
        "EWA",
        "ACWI",
    ],
    "Fixed Income": ["AGG", "BND", "TLT", "IEF", "SHY", "LQD", "HYG", "TIP", "EMB", "MUB"],
    "Commodities": ["GLD", "SLV", "USO", "UNG", "DBC", "GSG"],
    "Specialty": ["IBB", "SMH", "KRE", "OIH"],
}

print("=== ETF Categories ===")
for category, tickers in ETF_CATEGORIES.items():
    available = [t for t in tickers if t in symbols]
    print(f"  {category}: {len(available)}/{len(tickers)} ETFs")

# %% [markdown]
# ## 4. 数据质量

# %%
# 检查缺失值
null_counts = etfs.null_count()
total_nulls = null_counts.sum_horizontal()[0]
print("=== Data Quality ===")
print(f"Total null values: {total_nulls}")

# %%
# 检查成交量为零的交易日
zero_volume = etfs.filter(pl.col("volume") == 0)
print(f"Zero volume rows: {len(zero_volume)} ({100 * len(zero_volume) / len(etfs):.2f}%)")

# %%
# 检查 OHLC 不变量
invariants = check_ohlc_invariants(etfs)
print("\nOHLC Invariants:")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# 统计违反不变量的行数
violations = etfs.filter(
    (pl.col("high") < pl.col("low"))
    | (pl.col("high") < pl.col("open"))
    | (pl.col("high") < pl.col("close"))
)
print(f"\nTotal OHLC violations: {len(violations)}")

# %% [markdown]
# 违反项出现在复权后的 `high < close` 或 `low > close`。原因是已存储复权 OHLC 的浮点与
# 舍入精度：四个价格字段虽然使用相同累计复权比例，但各字段的细微舍入误差可能破坏原始
# 行情满足的严格不变量。这类行约占 0.1%，对收益率和特征计算没有实质影响；但在计算
# 日内价格区间统计量时需要留意。

# %% [markdown]
# ## 5. 成交量与流动性分布
#
# 成交量分布可以帮助识别交易中的流动性约束。

# %%
# 按 ETF 计算日均成交量
volume_stats = (
    etfs.group_by("symbol")
    .agg(
        [
            pl.col("volume").mean().alias("avg_volume"),
            pl.col("volume").median().alias("median_volume"),
            pl.col("volume").std().alias("volume_std"),
        ]
    )
    .sort("avg_volume", descending=True)
)

print("=== Volume Distribution (Top 10 Most Liquid) ===")
volume_stats.head(10)

# %%
# 按类别汇总成交量
print("\n=== Average Daily Volume by Category ===")
for category, tickers in ETF_CATEGORIES.items():
    category_vol = (
        etfs.filter(pl.col("symbol").is_in(tickers)).select(pl.col("volume").mean()).item()
    )
    if category_vol is not None:
        print(f"  {category}: {category_vol:,.0f} shares/day")

# %% [markdown]
# ## 6. 价格分布
#
# ETF 池中的价格水平跨度较大。

# %%
# 最近一个交易日的价格水平
latest = etfs.filter(pl.col("timestamp") == etfs["timestamp"].max())
price_dist = latest.select(
    [
        pl.col("close").min().alias("min_price"),
        pl.col("close").max().alias("max_price"),
        pl.col("close").median().alias("median_price"),
        pl.col("close").mean().alias("mean_price"),
    ]
)

print("=== Price Distribution (Latest Date) ===")
price_dist

# %%
# 各类别价格区间
print("=== Price Range by Category ===")
for category, tickers in ETF_CATEGORIES.items():
    category_prices = latest.filter(pl.col("symbol").is_in(tickers))
    min_p = category_prices["close"].min()
    max_p = category_prices["close"].max()
    print(f"  {category}: ${min_p:.2f} - ${max_p:.2f}")

# %% [markdown]
# ## 7. 按代码读取，或通过 ml4t-data 读取
#
# `load_etfs(symbols=[...])` 可按代码筛选面板子集；`ETFDataManager` 是配置驱动的入口，
# 供 `data/etfs/market/` 中的生产下载与刷新流程使用。

# %%
spy = load_etfs(symbols=["SPY"])
print(f"SPY via loader: {spy.shape}")

# %%
config_path = REPO_ROOT / "data" / "etfs" / "market" / "config.yaml"
etf_mgr = ETFDataManager.from_config(str(config_path))
configured = sum(len(group["symbols"]) for group in etf_mgr.config.tickers.values())
print(f"ETFDataManager loaded from {config_path}")
print(f"  Provider:           {etf_mgr.config.provider}")
print(f"  Date range:         {etf_mgr.config.start} to {etf_mgr.config.end}")
print(f"  Configured symbols: {configured} across {len(etf_mgr.config.tickers)} categories")

# %% [markdown]
# ## 要点
#
# 1. **价格已复权**：Yahoo Finance 返回已经处理拆股与分红的 OHLC，`close` 即复权收盘价，
#    计算收益率时无需再次复权。
# 2. **数据覆盖**：100 只 ETF 的日频历史覆盖 2006-01-03 至 2025-12-31，共 5,031 个交易日。
#    其中 59 只覆盖完整区间，另有 41 只因产品成立较晚而从中途开始。
# 3. **类别划分**：六个类别，即美国宽基股票、美国行业、国际市场、固定收益、商品和特色主题，
#    覆盖 100 只 ETF 中的 50 只，并构成轮动案例研究的候选集；另外 50 只留待第 6 章进行
#    股票池构建。
# 4. **数据总体整洁**：没有缺失值；共有 473 行违反 OHLC 不变量，即 `high < close` 或
#    `low > close`，约占 0.1%，对收益率和特征计算没有实质影响。
# 5. **流动性差异明显**：SPY 日均成交量为 1.26 亿股，商品类别平均为 550 万股，相差 23 倍。
#    后续章节建立交易成本模型时必须考虑这一差异。
#
# ### 后续内容
#
# - **§2.6 / `13_data_quality_framework`**：对七个数据集执行系统化数据质量检查。
# - **§2.7 / `15_survivorship_bias_detection`**：分析股票面板中的生存者偏差和选择偏差，
#   并与这里的 ETF 池对照。
# - **第 6 章**：从 100 只候选 ETF 中筛选出轮动案例研究实际使用的交易股票池。
