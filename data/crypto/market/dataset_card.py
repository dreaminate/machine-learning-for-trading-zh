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
# <a id="crypto-premium-index-dataset"></a>
#
# # 加密资产溢价指数数据集
#
# 用于资金费率套利策略的永续期货 OHLCV 与溢价指数数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | Binance Public API |
# | **资产类别** | 加密资产 |
# | **频率** | OHLCV 为 1 小时频，溢价指数为 8 小时频 |
# | **标的** | 20 个永续期货合约 |
# | **覆盖区间** | 2020-2025 |
# | **数据大小** | 约 70 MB |
# | **API 密钥** | 无需，免费 |
# | **加载器** | `load_crypto_perps()`、`load_crypto_premium()` |

# %%
"""加密资产溢价指数数据的下载、探索与更新流程。"""

from pathlib import Path

import polars as pl
import yaml

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 加密资产标的池在 `config.yaml` 中定义，按市场类别分为主要加密货币、DeFi 代币和 Layer 1 区块链。

# %%
# 加载并显示配置
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
crypto_config = config["crypto"]

print("=== Crypto Configuration ===")
print(f"Provider: {crypto_config['provider']}")
print(f"Market: {crypto_config['market']}")
print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
print(f"Premium interval: {crypto_config['interval']}")
print("\nCategories:")
for category, info in crypto_config["symbols"].items():
    symbols = info["symbols"]
    print(f"  {category}: {len(symbols)} tokens - {info['description']}")
    print(f"    {', '.join(symbols[:5])}{'...' if len(symbols) > 5 else ''}")

total_symbols = sum(len(info["symbols"]) for info in crypto_config["symbols"].values())
print(f"\nTotal: {total_symbols} symbols")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# **无需 API 密钥。** Binance Public API 通过 data.binance.vision 免费提供历史数据。
#
# `ml4t-data` 库会自动处理请求限流。

# %%
print("Binance Public API requires no API key - data is freely available.")
print("Source: data.binance.vision")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载过程使用 `ml4t-data` 库，自动处理：
# - 请求限流；
# - 数据校验；
# - 输出一致的数据结构。
#
# 提供两类数据：
# - **OHLCV**（1 小时频）：永续期货价格与成交量；
# - **溢价指数**（8 小时频）：永续期货与现货价格之间的基差。


# %%
def download_crypto_ohlcv(
    dry_run: bool = False, force: bool = False, symbols: list[str] | None = None
):
    """从 Binance 下载加密资产永续期货 OHLCV。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
        symbols: 指定待下载标的；默认下载配置中的全部标的。
    """
    from utils import ML4T_DATA_PATH

    # 加载配置
    config = yaml.safe_load(config_path.read_text())
    crypto_config = config["crypto"]

    # 展平标的列表
    if symbols is None:
        symbols = []
        for category_info in crypto_config["symbols"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "crypto" / "market"
    output_path = output_dir / "perps_1h.parquet"

    print("=== Crypto OHLCV Download ===")
    print(f"Symbols: {len(symbols)}")
    print("Frequency: 1h")
    print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}")
        return

    # 检查已有数据
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return existing

    # 初始化数据提供方
    from ml4t.data.providers import BinancePublicProvider

    provider = BinancePublicProvider(market="spot")

    # 逐个下载标的
    all_data = []
    print(f"\nDownloading {len(symbols)} symbols...")
    for symbol in symbols:
        print(f"  {symbol}...", end=" ", flush=True)
        try:
            df = provider.fetch_ohlcv(
                symbol=symbol,
                start=crypto_config["start"],
                end=crypto_config["end"],
                frequency="hourly",
            )
            df = df.with_columns(pl.lit(symbol).alias("symbol"))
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
    print(f"Symbols: {combined['symbol'].n_unique()}")
    print(f"Saved to: {output_path}")

    return combined


def download_crypto_premium(
    dry_run: bool = False, force: bool = False, symbols: list[str] | None = None
):
    """从 Binance 下载加密资产溢价指数。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
        symbols: 指定待下载标的；默认下载配置中的全部标的。
    """
    from utils import ML4T_DATA_PATH

    # 加载配置
    config = yaml.safe_load(config_path.read_text())
    crypto_config = config["crypto"]

    # 展平标的列表
    if symbols is None:
        symbols = []
        for category_info in crypto_config["symbols"].values():
            symbols.extend(category_info["symbols"])

    output_dir = ML4T_DATA_PATH / "crypto" / "market"
    output_path = output_dir / "premium_index_8h.parquet"

    print("=== Crypto Premium Index Download ===")
    print(f"Symbols: {len(symbols)}")
    print("Frequency: 8h (funding rate interval)")
    print(f"Date range: {crypto_config['start']} to {crypto_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for symbol in symbols:
            print(f"  {symbol}")
        return

    # 检查已有数据
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return existing

    # 初始化数据提供方；溢价指数使用期货市场接口
    from ml4t.data.providers import BinancePublicProvider

    provider = BinancePublicProvider(market="futures")

    print(f"\nDownloading premium index for {len(symbols)} symbols...")
    premium_data = provider.fetch_premium_index_multi(
        symbols=symbols,
        start=crypto_config["start"],
        end=crypto_config["end"],
        interval="8h",
    )

    # 保存数据
    output_dir.mkdir(parents=True, exist_ok=True)
    premium_data.write_parquet(output_path)

    print("\n=== Complete ===")
    print(f"Total rows: {len(premium_data):,}")
    print(f"Symbols: {premium_data['symbol'].n_unique()}")
    print(f"Saved to: {output_path}")

    return premium_data


# %% [markdown]
# <a id="download-ohlcv-data"></a>
#
# ### 下载 OHLCV 数据

# %%
# 取消下一行注释即可下载 OHLCV 数据
# download_crypto_ohlcv()

# %% [markdown]
# <a id="download-premium-index"></a>
#
# ### 下载溢价指数

# %%
# 取消下一行注释即可下载溢价指数
# download_crypto_premium()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_crypto_ohlcv(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_crypto_perps, load_crypto_premium

# %% [markdown]
# <a id="perpetual-futures-ohlcv"></a>
#
# ### 永续期货 OHLCV

# %%
# 加载 1 小时频 OHLCV 数据
perps = load_crypto_perps()

print(f"Shape: {perps.shape}")
print(f"Symbols: {perps['symbol'].n_unique()}")
print(f"Date range: {perps['timestamp'].min()} to {perps['timestamp'].max()}")
print(f"Memory: {perps.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
perps.schema

# %%
# 预览
perps.head(10)

# %%
# 逐标的成交量，以美元名义金额表示
volume_by_symbol = (
    perps.group_by("symbol")
    .agg(
        (pl.col("volume") * pl.col("close")).sum().alias("total_volume_usd"),
        pl.len().alias("n_observations"),
        pl.col("timestamp").min().alias("first_date"),
        pl.col("timestamp").max().alias("last_date"),
    )
    .sort("total_volume_usd", descending=True)
)
volume_by_symbol

# %% [markdown]
# <a id="premium-index"></a>
#
# ### 溢价指数

# %%
# 加载 8 小时频溢价指数数据
premium = load_crypto_premium()

print(f"Shape: {premium.shape}")
print(f"Symbols: {premium['symbol'].n_unique()}")
print(f"Date range: {premium['timestamp'].min()} to {premium['timestamp'].max()}")
print(f"Memory: {premium.estimated_size('mb'):.1f} MB")

# %%
# 预览
premium.head(10)

# %%
# 逐标的溢价统计；溢价指数反映永续期货与现货之间的基差
premium_stats = (
    premium.group_by("symbol")
    .agg(
        pl.col("premium_index_close").mean().alias("mean_premium"),
        pl.col("premium_index_close").std().alias("std_premium"),
        pl.col("premium_index_close").min().alias("min_premium"),
        pl.col("premium_index_close").max().alias("max_premium"),
    )
    .sort("mean_premium", descending=True)
)
premium_stats

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况记录数据集结构、统计量与质量指标。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH
from utils.paths import display_path

for dataset, filename in [
    ("OHLCV", "perps_1h_profile.json"),
    ("Premium", "premium_index_8h_profile.json"),
]:
    profile_path = ML4T_DATA_PATH / "crypto" / "market" / filename
    profile = load_profile(profile_path)
    if profile is None:
        print(f"No profile at {display_path(profile_path)}")
        print(
            "Profiles are written next to the data by whatever builds the dataset, through\n"
            "ml4t.data.storage.data_profile. There is no separate profile-generating\n"
            "script, and nothing in this notebook writes one.\n"
        )
    else:
        print(f"=== Crypto {dataset} Profile ===")
        print(f"Written by {profile.source}")
        print(profile.summary())
        print()

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按标的与日期区间筛选：

# %%
# 指定标的
btc_eth = load_crypto_perps(symbols=["BTCUSDT", "ETHUSDT"])
print(f"BTC + ETH only: {btc_eth.shape}")

# %%
# 日期区间
recent = load_crypto_premium(start_date="2024-01-01")
print(f"Premium 2024+: {recent.shape}")

# %%
# 组合筛选
filtered = load_crypto_perps(
    symbols=["BTCUSDT", "ETHUSDT", "SOLUSDT"], start_date="2023-01-01", end_date="2023-12-31"
)
print(f"3 symbols, 2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# <a id="binance-public-api"></a>
#
# ### Binance 公共 API
# - [Binance Public Data](https://data.binance.vision/)
# - [API 文档](https://binance-docs.github.io/apidocs/spot/en/)
#
# <a id="premium-index-1"></a>
#
# ### 溢价指数
#
# 溢价指数衡量永续期货价格与现货价格之间的基差：
#
# $$\text{Premium} = \frac{P_{perp} - P_{spot}}{P_{spot}}$$
#
# 主要性质：
# - **正溢价**：永续期货相对现货溢价，反映看涨情绪；
# - **负溢价**：永续期货相对现货折价，反映看跌情绪；
# - **资金费率**：由溢价派生，每 8 小时结算一次。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
# - 成交量仅代表 Binance 交易所成交量；
# - BTC、ETH 与主要山寨币的数据始于 2020 年 1 月，共 6 年历史；
# - APT、SUI、INJ、ARB、OP 等较新代币 从 2022-2023 年各自挂牌日开始；
# - MATICUSDT 于 2024 年 9 月更名为 POLUSDT，原合约数据截至该时点；
# - 8 小时间隔与资金费率结算时点对齐，即 UTC 00:00、08:00、16:00。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 重新运行下载即可更新到最新数据：
#
# ```python
# # 更新 OHLCV 数据
# download_crypto_ohlcv()
#
# # 更新溢价指数
# download_crypto_premium()
#
# # 强制重新下载全部数据
# download_crypto_ohlcv(force=True)
# download_crypto_premium(force=True)
# ```
#
# **提示**：重新下载前先更新 `config.yaml` 中的 `end` 日期。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 标的 | 20 个永续期货合约，包括主要币种、DeFi 与 L1 |
# | 频率 | OHLCV 为 1 小时频，溢价指数为 8 小时频 |
# | 覆盖区间 | 2020-2025；BTC/ETH 为 6 年 |
# | 数据提供方 | Binance Public，免费 |
# | 配置 | `config.yaml` |
# | 加载器 | `load_crypto_perps()`、`load_crypto_premium()` |
#
# **使用场景**：利用溢价均值回归开展资金费率套利。
