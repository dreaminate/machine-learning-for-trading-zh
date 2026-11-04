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
# <a id="etf-universe-dataset"></a>
#
# # ETF 标的池数据集
#
# 该数据集覆盖 9 个类别、共 100 只分散化 ETF，适用于动量策略与跨资产策略研究。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | Yahoo Finance |
# | **资产类别** | 多资产（权益、固定收益、商品、货币） |
# | **频率** | 日频 |
# | **标的** | 100 只 ETF |
# | **覆盖区间** | 2006-2025 |
# | **数据大小** | 约 16 MB |
# | **API 密钥** | 无需，免费 |
# | **加载器** | `load_etfs()` |

# %%
"""ETF 标的池的数据下载、探索与更新流程。"""

import json
from pathlib import Path

import polars as pl
import yaml

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# ETF 标的池在 `config.yaml` 中定义。这里列出的是**候选池**；第 6 章在策略定义
# 阶段根据流动性、历史长度和相关性聚类进一步筛选。

# %%
# 加载并显示配置
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
etf_config = config["etfs"]

print("=== ETF Configuration ===")
print(f"Provider: {etf_config['provider']}")
print(f"Date range: {etf_config['start']} to {etf_config['end']}")
print(f"Frequency: {etf_config['frequency']}")
print(f"\nCategories ({len(etf_config['tickers'])}):")
for category, info in etf_config["tickers"].items():
    symbols = info["symbols"]
    print(f"  {category}: {len(symbols)} ETFs")

total_etfs = sum(len(info["symbols"]) for info in etf_config["tickers"].values())
print(f"\nTotal: {total_etfs} ETFs")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# **无需 API 密钥。** Yahoo Finance 数据免费且公开可访问。
#
# `ml4t-data` 库会自动处理请求限流，避免被 Yahoo Finance 阻止访问。

# %%
print("Yahoo Finance requires no API key - data is publicly available.")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载过程使用 `ml4t-data` 库，自动处理：
# - 请求限流，每批请求间隔 1 秒；
# - 请求失败后的重试；
# - 输出一致的数据结构。
#
# **说明**：首次下载 100 只 ETF 约需 2-3 分钟。


# %%
def download_etf_data(dry_run: bool = False, force: bool = False, symbols: list[str] | None = None):
    """从 Yahoo Finance 下载 ETF 数据。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
        symbols: 指定待下载标的；默认下载配置中的全部标的。
    """
    from ml4t.data.providers import YahooFinanceProvider

    from utils import ML4T_DATA_PATH

    # 加载配置
    config = yaml.safe_load(config_path.read_text())
    etf_config = config["etfs"]

    # 展平标的列表
    if symbols is None:
        symbols = []
        for category_info in etf_config["tickers"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "etfs" / "market"
    output_path = output_dir / "etf_universe.parquet"

    print("=== ETF Download ===")
    print(f"Symbols: {len(symbols)}")
    print(f"Date range: {etf_config['start']} to {etf_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for i, symbol in enumerate(symbols, 1):
            print(f"  {i:3}. {symbol}")
        return

    # 检查已有数据
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        existing_symbols = set(existing["symbol"].unique().to_list())
        missing = [s for s in symbols if s not in existing_symbols]
        if not missing:
            print(f"\nAll {len(symbols)} ETFs already downloaded.")
            print("Use force=True to re-download.")
            return existing
        print(f"Found {len(existing_symbols)} existing, downloading {len(missing)} missing...")
        symbols = missing

    # 初始化数据提供方并下载
    provider = YahooFinanceProvider()
    print(f"\nDownloading {len(symbols)} ETFs...")

    etf_data = provider.fetch_batch_ohlcv(
        symbols=symbols,
        start=etf_config["start"],
        end=etf_config["end"],
        frequency="daily",
        chunk_size=50,
        delay_seconds=1.0,
    )

    # 按需与已有数据合并
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        etf_data = pl.concat([existing, etf_data])

    # 保存数据
    output_dir.mkdir(parents=True, exist_ok=True)
    etf_data.write_parquet(output_path)

    print("\n=== Complete ===")
    print(f"Total rows: {len(etf_data):,}")
    print(f"Symbols: {etf_data['symbol'].n_unique()}")
    print(f"Date range: {etf_data['timestamp'].min()} to {etf_data['timestamp'].max()}")
    print(f"Saved to: {output_path}")

    return etf_data


# %% [markdown]
# <a id="download-all-etfs"></a>
#
# ### 下载全部 ETF

# %%
# 取消下一行注释即可下载全部 ETF 数据
# download_etf_data()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）
#
# 只查看待下载内容，不实际下载：

# %%
download_etf_data(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_etfs

# 加载全部 ETF 数据
df = load_etfs()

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
# <a id="coverage-by-symbol"></a>
#
# ### 逐标的覆盖范围

# %%
# 按标的汇总覆盖范围与基础统计量
coverage = (
    df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("volume").mean().alias("avg_daily_volume"),
    )
    .sort("avg_daily_volume", descending=True)
)
coverage.head(20)

# %% [markdown]
# <a id="category-summary"></a>
#
# ### 类别汇总

# %%
# 根据配置构建类别映射
category_map = {}
for category, info in etf_config["tickers"].items():
    for symbol in info["symbols"]:
        category_map[symbol] = category

df_with_cat = df.with_columns(pl.col("symbol").replace(category_map).alias("category"))

category_summary = (
    df_with_cat.group_by("category")
    .agg(
        pl.col("symbol").n_unique().alias("n_symbols"),
        pl.col("timestamp").min().alias("earliest"),
        pl.col("timestamp").max().alias("latest"),
        pl.col("volume").mean().alias("avg_volume"),
    )
    .sort("n_symbols", descending=True)
)
category_summary

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况记录数据集结构、统计量与质量指标，并与数据文件存放在同一位置。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "etfs" / "market" / "etf_universe_profile.json"
profile = load_profile(profile_path)

if profile is None:
    print(f"No profile at {profile_path}")
    print(
        "Profiles are written next to the data by whatever builds the dataset - the\n"
        "download script in this directory, or the ml4t-data loader it drives - through\n"
        "ml4t.data.storage.data_profile. There is no separate profile-generating script,\n"
        "and nothing in this notebook writes one."
    )
else:
    print("=== ETF Universe Profile ===")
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
spy_qqq = load_etfs(symbols=["SPY", "QQQ"])
print(f"SPY + QQQ only: {spy_qqq.shape}")

# %%
# 日期区间
recent = load_etfs(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合筛选
filtered = load_etfs(
    symbols=["SPY", "QQQ", "IWM", "TLT", "GLD"], start_date="2020-01-01", end_date="2023-12-31"
)
print(f"5 ETFs, 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### Yahoo Finance
# - [Yahoo Finance API（非官方）](https://python-yahoofinance.readthedocs.io/)
# - 请求限流：约每小时 2,000 次请求，由 ml4t-data 处理。
#
# <a id="etf-categories"></a>
#
# ### ETF 类别
#
# | 类别 | 数量 | 说明 |
# |----------|-------|-------------|
# | `us_equity_broad` | 10 | 大盘、中盘、小盘与等权重 |
# | `us_equity_style` | 10 | 价值、成长、动量与股息 |
# | `us_sectors` | 13 | SPDR 行业 ETF 与房地产 |
# | `international_developed` | 18 | EAFE、欧洲、日本及单一国家 ETF |
# | `emerging_markets` | 11 | 新兴市场宽基及中国、巴西、印度等国家 ETF |
# | `fixed_income` | 15 | 国债、公司债、高收益债与 TIPS |
# | `commodities` | 9 | 黄金、白银、原油及宽基商品 |
# | `specialty` | 10 | 生物科技、半导体、区域银行等主题 |
# | `currency` | 4 | USD、EUR、JPY、GBP 货币 ETF |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
# - 成交量表示 ETF 的实际成交量；
# - 复权收盘价已考虑分红与拆股；
# - 部分 ETF 历史较短，可查看覆盖统计中的 `first_date`。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 重新运行下载即可更新到最新数据：
#
# ```python
# # 更新到最新可用数据
# download_etf_data()
#
# # 强制重新下载全部数据
# download_etf_data(force=True)
# ```
#
# **提示**：重新下载前先更新 `config.yaml` 中的 `end` 日期，以延长数据覆盖区间。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 标的 | 9 个类别中的 100 只 ETF |
# | 频率 | 日频 |
# | 覆盖区间 | 2006-2025 |
# | 数据提供方 | Yahoo Finance，免费 |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_etfs(symbols, start_date, end_date)` |
# | 数据概况 | `$ML4T_DATA_PATH/etfs/market/etf_universe_profile.json` |
#
# **说明**：这里是**候选池**。第 6 章根据流动性、历史长度与相关性聚类筛选至
# 约 80 只 ETF。
