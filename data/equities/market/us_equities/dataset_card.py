# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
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
# <a id="us-equities-dataset"></a>
#
# # 美国股票数据集
#
# NASDAQ Data Link（原 Quandl Wiki Prices）提供的美国股票历史数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | NASDAQ Data Link |
# | **资产类别** | 美国股票 |
# | **频率** | 日频 |
# | **标的** | 3,199 个 |
# | **覆盖区间** | 1962-2018 |
# | **数据大小** | 约 662 MB |
# | **API 密钥** | `QUANDL_API_KEY`，免费 |
# | **加载器** | `load_us_equities()` |
#
# **说明**：这是截至 2018 年的**冻结数据集**，无法更新。

# %%
"""美国股票数据的下载、探索与更新流程。"""

import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 美国股票数据是 NASDAQ Data Link（原 Quandl Wiki Prices）提供的**冻结数据集**，
# 不使用本地配置文件，按原始版本直接下载。
#
# <a id="dataset-characteristics"></a>
#
# ### 数据集特征
#
# - **无生存者偏差**：包含已退市公司；
# - **覆盖区间**：1962-01-02 至 2018-03-27，数据已冻结；
# - **复权价格**：已对拆股和分红调整；
# - **数据质量**：部分低流动性股票存在日期缺口。

# %%
print("=== US Equities Configuration ===")
print("Provider: NASDAQ Data Link (Wiki Prices)")
print("Coverage: 1962-01-02 to 2018-03-27 (FROZEN)")
print("Symbols: ~3,199 US companies")
print("Frequency: Daily OHLCV")
print("\nThis dataset is not updateable - frozen at March 2018.")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# NASDAQ Data Link 需要免费 API 密钥。
#
# <a id="getting-an-api-key"></a>
#
# ### 获取 API 密钥
#
# 1. 打开 [NASDAQ Data Link](https://data.nasdaq.com/sign-up)；
# 2. 创建免费账户；
# 3. 进入 **Account Settings** -> **API Key**；
# 4. 将密钥写入仓库根目录的 `.env` 文件：
#
# ```bash
# QUANDL_API_KEY=your-api-key-here
# ```
#
# **说明**：环境变量可使用旧名称 `QUANDL_API_KEY` 或新名称
# `NASDAQ_DATA_LINK_API_KEY`，两者均受支持。

# %%
# 检查 API 密钥是否已配置
api_key = os.getenv("QUANDL_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")
if api_key:
    print(f"API Key: {api_key[:8]}... (configured)")
else:
    print("WARNING: No API key found in environment")
    print("Get free key at: https://data.nasdaq.com/sign-up")
    print("Add to .env file: QUANDL_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 该数据只需下载一次；数据集已冻结，不会继续更新。


# %%
def download_us_equities(dry_run: bool = False, force: bool = False):
    """从 NASDAQ Data Link 下载美国股票数据集。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
    """
    from ml4t.data.providers.wiki_prices import WikiPricesProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("QUANDL_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")
    if not api_key and not dry_run:
        raise ValueError(
            "No API key found. Set QUANDL_API_KEY environment variable.\n"
            "Get free key at: https://data.nasdaq.com/sign-up"
        )

    output_dir = ML4T_DATA_PATH / "equities" / "market" / "us_equities"
    output_path = output_dir / "us_equities.parquet"

    print("=== US Equities Download ===")
    print("Dataset: Quandl WIKI Prices")
    print("Coverage: 1962-01-02 to 2018-03-27 (frozen)")
    print("Symbols: ~3,199 US companies")
    print("Estimated size: ~650 MB")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        print("  - Full Wiki Prices dataset")
        print("  - One-time download (frozen dataset)")
        return

    # 检查已有数据
    if output_path.exists() and not force:
        import polars as pl

        existing = pl.read_parquet(output_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nDownloading... (this may take several minutes)\n")

    downloaded_path = WikiPricesProvider.download(
        output_path=output_dir,
        api_key=api_key,
    )

    # 按需重命名为标准文件名
    if downloaded_path.name != "us_equities.parquet":
        final_path = output_dir / "us_equities.parquet"
        downloaded_path.rename(final_path)
        downloaded_path = final_path

    # 输出统计信息
    provider = WikiPricesProvider(parquet_path=downloaded_path)
    stats = provider.get_dataset_stats()

    print("\n=== Complete ===")
    print(f"Total rows: {stats['total_rows']:,}")
    print(f"Symbols: {stats['total_symbols']}")
    print(f"Date range: {stats['date_range'][0]} to {stats['date_range'][1]}")
    print(f"File size: {stats['file_size_mb']:.1f} MB")
    print(f"Saved to: {downloaded_path}")


# %% [markdown]
# <a id="download-one-time"></a>
#
# ### 下载（仅一次）

# %%
# 取消下一行注释即可下载
# download_us_equities()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_us_equities(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_us_equities

# 加载全部美国股票数据
df = load_us_equities()

print(f"Shape: {df.shape}")
print(f"Symbols: {df['symbol'].n_unique()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
df.schema

# %%
# 预览
df.head(10)

# %% [markdown]
# <a id="coverage-by-year"></a>
#
# ### 逐年覆盖范围

# %%
# 逐年活跃标的数量
yearly = (
    df.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.len().alias("n_observations"),
    )
    .sort("year")
)
print("Coverage by year (last 20):")
yearly.tail(20)

# %% [markdown]
# <a id="top-symbols-by-volume"></a>
#
# ### 按成交量排序的主要标的

# %%
# 按日均成交量排名的主要标的
top_volume = (
    df.group_by("symbol")
    .agg(
        pl.col("volume").mean().alias("avg_volume"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_days"),
    )
    .sort("avg_volume", descending=True)
)
top_volume.head(20)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

profile_path = ML4T_DATA_PATH / "equities" / "market" / "us_equities" / "us_equities_profile.json"
profile = load_profile(profile_path)

if profile is None:
    print(f"No profile at {display_path(profile_path)}")
    print(
        "Profiles are written next to the data by whatever builds the dataset, through\n"
        "ml4t.data.storage.data_profile. There is no separate profile-generating script,\n"
        "and nothing in this notebook writes one."
    )
else:
    print("=== US Equities Profile ===")
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按标的和日期区间筛选：

# %%
# 指定标的
tech_stocks = load_us_equities(symbols=["AAPL", "MSFT", "GOOGL"])
print(f"Tech stocks: {tech_stocks.shape}")

# %%
# 日期区间
recent = load_us_equities(start_date="2015-01-01")
print(f"2015 onwards: {recent.shape}")

# %%
# 组合筛选
filtered = load_us_equities(
    symbols=["AAPL", "MSFT", "AMZN", "GOOGL", "FB"], start_date="2010-01-01", end_date="2018-12-31"
)
print(f"5 tech stocks, 2010-2018: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### NASDAQ Data Link
# - [NASDAQ Data Link](https://data.nasdaq.com/)
# - [Wiki Prices 文档](https://data.nasdaq.com/databases/WIKIP)
# - [API 文档](https://docs.data.nasdaq.com/)
#
# <a id="dataset-columns"></a>
#
# ### 数据字段
#
# | 字段 | 说明 |
# |--------|-------------|
# | `date` | 交易日期 |
# | `symbol` | 股票代码 |
# | `open` | 复权开盘价 |
# | `high` | 复权最高价 |
# | `low` | 复权最低价 |
# | `close` | 复权收盘价 |
# | `volume` | 成交量 |
# | `adj_open` | 经拆股/分红调整的开盘价 |
# | `adj_high` | 经拆股/分红调整的最高价 |
# | `adj_low` | 经拆股/分红调整的最低价 |
# | `adj_close` | 经拆股/分红调整的收盘价 |
# | `adj_volume` | 复权成交量 |
# | `ex_dividend` | 除息金额 |
# | `split_ratio` | 股票拆分比例 |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **无生存者偏差**：包含已退市公司；
# - **复权价格**：已对拆股和分红调整；
# - **覆盖缺口**：部分低流动性股票缺少若干交易日；
# - **结束日期**：2018 年 3 月 27 日，数据集已冻结。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# **该数据集无法更新。**
#
# Quandl 停止免费维护后，Wiki Prices 数据集于 2018 年 3 月冻结，无法延伸到
# 2018-03-27 之后。
#
# <a id="alternatives-for-recent-data"></a>
#
# ### 近期数据替代来源
#
# 如需 2018 年后的美国股票数据，可考虑：
#
# | 数据提供方 | 覆盖区间 | 费用 |
# |----------|----------|------|
# | AlgoSeek | 2017-2021 | 随本仓库提供 |
# | Yahoo Finance | 当前 | 免费 |
# | Polygon.io | 当前 | 付费 |
# | Tiingo | 当前 | 免费增值模式 |
#
# AlgoSeek S&P 500 日频 K 线包含 638 个标的、覆盖 2017-2021 年，随仓库提供，位于
# `data/equities/market/sp500/daily_bars.parquet`，可用 `load_sp500_daily_bars()` 加载。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 标的 | 3,199 家美国公司 |
# | 频率 | 日频 OHLCV |
# | 覆盖区间 | 1962-2018，已冻结 |
# | 数据提供方 | NASDAQ Data Link，免费 API 密钥 |
# | 加载器 | `load_us_equities(symbols, start_date, end_date)` |
#
# **主要用途**：历史回测，以及使用 2019 年前数据训练 ML 模型。
# **限制**：数据集已冻结，截至 2018 年 3 月。
