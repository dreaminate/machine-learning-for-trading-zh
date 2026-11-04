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
# <a id="fx-pairs-dataset"></a>
#
# # 外汇货币对数据集
#
# G10 主要货币对及交叉盘的外汇 OHLCV 数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | OANDA |
# | **资产类别** | 外汇 |
# | **频率** | 日频、4 小时频 |
# | **标的** | 20 个外汇货币对 |
# | **覆盖区间** | 2011-2025 |
# | **数据大小** | 约 17 MB |
# | **API 密钥** | `OANDA_API_KEY`，免费 |
# | **加载器** | `load_fx_pairs()` |

# %%
"""外汇货币对数据的下载、探索与更新流程。"""

import os
from pathlib import Path

import polars as pl
import yaml
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 外汇数据配置定义待下载货币对、日期区间和可用频率，全部参数保存在 `config.yaml`。

# %%
# 加载并显示配置
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())

print("=== FX Configuration ===")
print(f"Provider: {config['fx']['provider']}")
print(f"Date range: {config['fx']['start']} to {config['fx']['end']}")
print(f"Frequencies: {config['fx']['frequencies']}")
print("\nPairs by category:")
for category, info in config["fx"]["pairs"].items():
    pairs = info["pairs"]
    print(f"  {category.capitalize()} ({len(pairs)}): {', '.join(pairs)}")

total_pairs = sum(len(info["pairs"]) for info in config["fx"]["pairs"].values())
print(f"\nTotal: {total_pairs} pairs")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# OANDA 免费提供历史外汇数据 API。
#
# <a id="getting-an-oanda-api-key"></a>
#
# ### 获取 OANDA API 密钥
#
# 1. 在 [OANDA](https://www.oanda.com/) 创建免费模拟账户；
# 2. 在账户设置中进入 **Manage API Access**；
# 3. 生成新的 API 令牌；
# 4. 将令牌写入仓库根目录的 `.env` 文件：
#
# ```bash
# OANDA_API_KEY=your-api-key-here
# ```
#
# 密钥通常采用 `xxxxxxxx-yyyyyyyy` 格式，由连字符分隔为两部分。

# %%
# 检查 API 密钥是否已配置
api_key = os.getenv("OANDA_API_KEY")
if api_key:
    # 显示密钥前 8 个字符用于核对
    print(f"OANDA_API_KEY: {api_key[:8]}... (configured)")
else:
    print("WARNING: OANDA_API_KEY not set in environment")
    print("Add to .env file: OANDA_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载过程使用 `ml4t-data` 库，自动处理：
# - 请求限流，OANDA 允许每秒 100 次请求；
# - 数据校验；
# - 输出一致的数据结构。
#
# **说明**：首次下载每种频率约需 30 秒，每种频率包含 20 个货币对。


# %%
def download_fx_data(frequency: str = "4h", dry_run: bool = False):
    """从 OANDA 下载外汇数据。

    参数：
        frequency: ``"daily"`` 或 ``"4h"``。
        dry_run: 为 True 时只显示待下载内容，不执行下载。
    """
    from ml4t.data.providers.oanda import OandaProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("OANDA_API_KEY")
    if not api_key:
        raise ValueError("OANDA_API_KEY not set. See API Key Setup section.")

    # 加载配置
    config = yaml.safe_load(config_path.read_text())
    fx_config = config["fx"]

    # 展平货币对列表
    pairs = []
    for category_info in fx_config["pairs"].values():
        pairs.extend(category_info["pairs"])

    output_dir = ML4T_DATA_PATH / "fx" / "market"
    output_path = output_dir / f"{frequency}.parquet"

    print(f"=== FX Download ({frequency}) ===")
    print(f"Pairs: {len(pairs)}")
    print(f"Date range: {fx_config['start']} to {fx_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for pair in pairs:
            print(f"  {pair}")
        return

    # 初始化数据提供方
    provider = OandaProvider(api_key=api_key)

    # 逐个下载货币对
    all_data = []
    print(f"\nDownloading {len(pairs)} pairs...")
    for pair in pairs:
        print(f"  {pair}...", end=" ", flush=True)
        try:
            # OANDA 使用带下划线的格式，例如 EUR_USD
            oanda_pair = f"{pair[:3]}_{pair[3:]}"
            df = provider.fetch_ohlcv(oanda_pair, fx_config["start"], fx_config["end"], frequency)
            all_data.append(df)
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            print(f"ERROR: {e}")

    if not all_data:
        raise RuntimeError("No data downloaded!")

    # 合并并保存
    output_dir.mkdir(parents=True, exist_ok=True)
    combined = pl.concat(all_data)
    combined.write_parquet(output_path)

    print("\n=== Complete ===")
    print(f"Total rows: {len(combined):,}")
    print(f"Pairs: {combined['symbol'].n_unique()}")
    print(f"Date range: {combined['timestamp'].min()} to {combined['timestamp'].max()}")
    print(f"Saved to: {output_path}")

    return combined


# %% [markdown]
# <a id="download-daily-data"></a>
#
# ### 下载日频数据

# %%
# 取消下一行注释即可下载日频数据
# download_fx_data(frequency="daily")

# %% [markdown]
# <a id="download-4-hourly-data"></a>
#
# ### 下载 4 小时频数据

# %%
# 取消下一行注释即可下载 4 小时频数据
# download_fx_data(frequency="4h")

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）
#
# 只查看待下载内容，不实际下载：

# %%
download_fx_data(frequency="4h", dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_fx_pairs

# 加载 4 小时频数据，默认行为
df = load_fx_pairs()

print(f"Shape: {df.shape}")
print(f"Pairs: {df['symbol'].n_unique()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
df.schema

# %%
# 预览
df.head(10)

# %%
# 可用货币对
print("Available pairs:")
for i, pair in enumerate(sorted(df["symbol"].unique().to_list()), 1):
    print(f"  {i:2}. {pair}")

# %% [markdown]
# <a id="coverage-by-pair"></a>
#
# ### 逐货币对覆盖范围

# %%
# 按货币对汇总覆盖范围与基础统计量
coverage = (
    df.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("close").mean().alias("avg_price"),
    )
    .sort("symbol")
)
coverage

# %% [markdown]
# <a id="volatility-analysis"></a>
#
# ### 波动率分析

# %%
# 按货币对计算年化波动率
fx_vol = (
    df.with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
    .group_by("symbol")
    .agg(
        (pl.col("returns").std() * (252 * 6) ** 0.5).alias("annual_vol"),  # 4 小时频每日 6 根 K 线
    )
    .sort("annual_vol", descending=True)
)
fx_vol

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况记录数据集结构、统计量与质量指标，并与数据文件存放在同一位置。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

profile_path = ML4T_DATA_PATH / "fx" / "market" / "4h_profile.json"
profile = load_profile(profile_path)

if profile is None:
    print(f"No profile at {display_path(profile_path)}")
    print(
        "Profiles are written next to the data by whatever builds the dataset, through\n"
        "ml4t.data.storage.data_profile. There is no separate profile-generating script,\n"
        "and nothing in this notebook writes one."
    )
else:
    print("=== FX 4h Profile ===")
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按频率、货币对与日期区间筛选：

# %%
# 日频数据
daily = load_fx_pairs(frequency="daily")
print(f"Daily data: {daily.shape}")

# %%
# 指定货币对
majors = load_fx_pairs(pairs=["EUR_USD", "GBP_USD", "USD_JPY"])
print(f"Majors only: {majors.shape}")

# %%
# 日期区间
recent = load_fx_pairs(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合筛选
filtered = load_fx_pairs(
    frequency="daily", pairs=["EUR_USD", "GBP_USD"], start_date="2020-01-01", end_date="2023-12-31"
)
print(f"EUR/GBP daily 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### OANDA API
# - [OANDA REST API 文档](https://developer.oanda.com/rest-live-v20/introduction/)
# - [品种列表](https://developer.oanda.com/rest-live-v20/pricing-ep/)
#
# <a id="fx-market-conventions"></a>
#
# ### 外汇市场惯例
# - 货币对按 BASE/QUOTE 报价，例如 EUR/USD 表示每美元对应的欧元数量；
# - 主要货币对包含 USD，交叉盘不包含 USD；
# - 标准手为 100,000 单位基础货币。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
# - OANDA 提供中间价，即买卖报价均值；
# - 成交量表示 OANDA 内部成交量，不代表全球外汇成交量；
# - 周末缺口属于正常现象，外汇市场从美东时间周五 17:00 休市至周日 17:00。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 重新运行下载即可更新到最新数据：
#
# ```python
# # 更新到最新可用数据
# download_fx_data(frequency="4h")
# download_fx_data(frequency="daily")
# ```
#
# 当配置中的 end 日期晚于已有数据时，`ml4t-data` 库会自动执行增量更新。
#
# **提示**：重新下载前先更新 `config.yaml` 中的 `end` 日期，以延长数据覆盖区间。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 货币对 | 20 个，其中 4 个主要货币对、3 个商品货币对、13 个交叉盘 |
# | 频率 | 日频、4 小时频 |
# | 覆盖区间 | 2011-2025 |
# | 数据提供方 | OANDA，免费 API 密钥 |
# | 配置 | `config.yaml` |
# | 加载函数 | `load_fx_pairs(frequency, pairs, start_date, end_date)` |
# | 数据概况 | `$ML4T_DATA_PATH/fx/market/{frequency}_profile.json` |
