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
# <a id="cme-futures-dataset"></a>
#
# # CME 期货数据集
#
# 通过 Databento 获取的 CME Group 连续期货合约数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | Databento |
# | **资产类别** | 期货（股指、利率、能源、金属、外汇、农产品） |
# | **频率** | 小时频、由其派生的日频 |
# | **品种** | 30 个核心品种 + 6 个扩展品种 |
# | **覆盖区间** | 2011-2025 |
# | **数据大小** | 约 500 MB |
# | **API 密钥** | `DATABENTO_API_KEY`，**付费** |
# | **加载器** | `load_cme_futures()` |
#
# **警告**：Databento 是付费数据提供方，下载前必须先估算费用。

# %%
"""CME 期货数据的下载、探索与更新流程。"""

import json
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
# 期货标的池在 `config.yaml` 中定义，包含 30 个核心品种，覆盖股指、美国国债、
# 能源、金属、外汇与农产品。

# %%
# 加载并显示配置
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())

print("=== CME Futures Configuration ===")
print(f"Dataset: {config['dataset']}")
print(f"Schema: {config['schema']}")
print(f"Roll type: {config['roll_type']} (volume-based)")
print(f"Tenors: {config['tenors']} (front, second, third month)")
print(f"Date range: {config['default_start']} to {config['default_end']}")
print("\nProduct categories:")

# 按类别统计品种数量
categories = {}
for product, info in config["products"].items():
    cat = info.get("category", "unknown")
    categories[cat] = categories.get(cat, 0) + 1

for cat, count in sorted(categories.items()):
    print(f"  {cat}: {count} products")

print(f"\nTotal core products: {len(config['products'])}")
print(f"Extension products: {len(config.get('extension_products', {}))}")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# **Databento 是付费数据提供方。**新账户可获得 125 美元免费额度。
#
# <a id="getting-a-databento-api-key"></a>
#
# ### 获取 Databento API 密钥
#
# 1. 在 [Databento](https://databento.com/signup) 注册，可获 125 美元免费额度；
# 2. 在控制面板中进入 **API Keys**；
# 3. 创建新的 API 密钥；
# 4. 将密钥写入仓库根目录的 `.env` 文件：
#
# ```bash
# DATABENTO_API_KEY=db-your-api-key-here
# ```
#
# <a id="cost-reference"></a>
#
# ### 费用参考
#
# | 数据类型 | 费用估算 |
# |-----------|---------------|
# | 小时频 OHLCV | 每品种每年约 0.50-1.00 美元 |
# | 日频 OHLCV | 每品种每年约 0.05-0.10 美元 |
# | 30 个品种 x 15 年全量数据 | 约 75-100 美元 |
#
# **下载前务必先估算费用。**

# %%
# 检查 API 密钥是否已配置
api_key = os.getenv("DATABENTO_API_KEY")
if api_key:
    # 显示部分密钥用于核对
    print(f"DATABENTO_API_KEY: {api_key[:8]}... (configured)")
else:
    print("WARNING: DATABENTO_API_KEY not set in environment")
    print("Sign up at: https://databento.com/signup ($125 free credit)")
    print("Add to .env file: DATABENTO_API_KEY=db-your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# **重要**：下载前必须先估算费用。
#
# 下载流程：
# - 按品种/年份使用 Hive 分区，便于高效更新；
# - 每个品种通过一次 API 调用下载完整日期区间，以降低费用；
# - 纵向堆叠保存 V0、V1、V2 期限，即近月、第二近月与第三近月合约。


# %%
def estimate_futures_cost(products: list[str] | None = None) -> float:
    """估算从 Databento 下载数据的费用。

    参数：
        products: 指定待估算品种；默认使用配置中的全部品种。

    返回：
        以美元计的费用估算。
    """
    import databento as db

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    # 加载配置
    config = yaml.safe_load(config_path.read_text())

    if products is None:
        products = list(config["products"].keys())

    client = db.Historical()
    total_cost = 0.0

    print("=== Cost Estimation ===")
    print(f"Products: {len(products)}")
    print(f"Tenors: {config['tenors']}")
    print(f"Date range: {config['default_start']} to {config['default_end']}")
    print()

    for product in products:
        product_info = config["products"].get(product, {})
        start = product_info.get("start", config["default_start"])

        # 构建连续合约代码
        symbols = [f"{product}.{config['roll_type']}.{pos}" for pos in config["tenors"]]

        try:
            cost = client.metadata.get_cost(
                dataset=config["dataset"],
                symbols=symbols,
                schema=config["schema"],
                start=start,
                end=config["default_end"],
                stype_in="continuous",
            )
            total_cost += cost
            print(f"  {product}: ${cost:.2f}")
        except Exception as e:
            print(f"  {product}: ERROR - {e}")

    print(f"\n{'=' * 40}")
    print(f"TOTAL ESTIMATED COST: ${total_cost:.2f}")
    print(f"{'=' * 40}")

    return total_cost


def download_futures_data(
    products: list[str] | None = None,
    dry_run: bool = True,  # 为避免误产生费用，默认只预览
    force: bool = False,
):
    """从 Databento 下载 CME 期货数据。

    参数：
        products: 指定待下载品种；默认使用配置中的全部品种。
        dry_run: 为 True 时只显示待下载内容，不执行下载；默认 True。
        force: 为 True 时即使数据已存在也重新下载。
    """
    import databento as db

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("DATABENTO_API_KEY")
    if not api_key:
        raise ValueError("DATABENTO_API_KEY not set. See API Key Setup section.")

    # 加载配置
    config = yaml.safe_load(config_path.read_text())

    if products is None:
        products = list(config["products"].keys())

    output_dir = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly"

    print("=== CME Futures Download ===")
    print(f"Products: {len(products)}")
    print(f"Tenors: {config['tenors']}")
    print(f"Date range: {config['default_start']} to {config['default_end']}")
    print(f"Output: {output_dir}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for product in products:
            product_info = config["products"].get(product, {})
            start = product_info.get("start", config["default_start"])
            print(f"  {product}: {start} to {config['default_end']}")
        print("\nRun estimate_futures_cost() to see cost estimate.")
        print("Set dry_run=False to actually download.")
        return

    # 初始化客户端
    client = db.Historical()
    total_rows = 0

    print(f"\nDownloading {len(products)} products...")
    for product in products:
        product_info = config["products"].get(product, {})
        start = product_info.get("start", config["default_start"])

        # 检查已有数据
        product_dir = output_dir / f"product={product}"
        if product_dir.exists() and not force:
            existing_years = list(product_dir.glob("year=*/data.parquet"))
            if existing_years:
                print(
                    f"  {product}: Already exists ({len(existing_years)} years). Use force=True to re-download."
                )
                continue

        # 构建连续合约代码
        symbols = [f"{product}.{config['roll_type']}.{pos}" for pos in config["tenors"]]

        print(f"  {product}...", end=" ", flush=True)
        try:
            data = client.timeseries.get_range(
                dataset=config["dataset"],
                symbols=symbols,
                schema=config["schema"],
                start=start,
                end=config["default_end"],
                stype_in="continuous",
            )

            df = data.to_df()
            if len(df) == 0:
                print("WARNING (no data)")
                continue

            # 转换为 Polars 并补充元数据
            df_pl = pl.from_pandas(df.reset_index())
            df_pl = df_pl.with_columns(pl.lit(product).alias("product"))

            # 从合约代码提取期限，例如 ES.v.0 转为 0
            if "symbol" in df_pl.columns:
                df_pl = df_pl.with_columns(
                    pl.col("symbol")
                    .str.extract(rf"\.{config['roll_type']}\.(\d+)$", 1)
                    .cast(pl.Int8)
                    .alias("tenor")
                )

            # 按年份分区
            df_pl = df_pl.with_columns(pl.col("ts_event").dt.year().alias("year"))

            for year in df_pl["year"].unique().sort().to_list():
                year_data = df_pl.filter(pl.col("year") == year)
                year_dir = output_dir / f"product={product}" / f"year={year}"
                year_dir.mkdir(parents=True, exist_ok=True)
                year_data.sort(["ts_event", "symbol"]).write_parquet(year_dir / "data.parquet")

            total_rows += len(df_pl)
            print(f"OK ({len(df_pl):,} rows)")

        except Exception as e:
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    print(f"Total rows: {total_rows:,}")
    print(f"Output: {output_dir}")


# %% [markdown]
# <a id="estimate-cost-always-do-this-first"></a>
#
# ### 估算费用（必须先执行）

# %%
# 取消下一行注释即可估算全部品种费用
# estimate_futures_cost()

# 估算指定品种费用
# estimate_futures_cost(products=["ES", "NQ", "CL", "GC"])

# %% [markdown]
# <a id="download-data"></a>
#
# ### 下载数据
#
# **警告**：实际下载会消耗 Databento 额度。

# %%
# 默认试运行，只显示待下载内容
download_futures_data(dry_run=True)

# %%
# 核对费用估算后，取消下一行注释执行实际下载
# download_futures_data(dry_run=False)

# 仅下载指定品种
# download_futures_data(products=["ES", "NQ"], dry_run=False)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_cme_futures

# 加载日频连续合约，默认行为
df = load_cme_futures(frequency="daily")

print(f"Shape: {df.shape}")
print(f"Products: {df['product'].n_unique()}")
print(f"Date range: {df['session_date'].min()} to {df['session_date'].max()}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
df.schema

# %%
# 预览
df.head(10)

# %% [markdown]
# <a id="coverage-by-product"></a>
#
# ### 逐品种覆盖范围

# %%
# 按品种汇总覆盖范围与基础统计量
coverage = (
    df.group_by("product")
    .agg(
        pl.col("session_date").min().alias("first_date"),
        pl.col("session_date").max().alias("last_date"),
        pl.len().alias("n_bars"),
        pl.col("volume").mean().alias("avg_volume"),
    )
    .sort("avg_volume", descending=True)
)
coverage

# %% [markdown]
# <a id="hourly-data"></a>
#
# ### 小时频数据

# %%
# 加载指定品种的小时频数据
hourly = load_cme_futures(frequency="hourly", products=["ES", "NQ"])
print(f"Hourly ES/NQ: {hourly.shape}")
print(f"Date range: {hourly['timestamp'].min()} to {hourly['timestamp'].max()}")

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况
#
# 数据概况记录数据集结构、统计量与质量指标。

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "futures" / "market" / "continuous" / "hourly" / "_profile.json"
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
    print("=== Futures Profile ===")
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按频率、品种、期限与日期区间筛选：

# %%
# 日频数据，默认行为
daily = load_cme_futures(frequency="daily")
print(f"Daily data: {daily.shape}")

# %%
# 指定品种
equities = load_cme_futures(products=["ES", "NQ", "YM", "RTY"])
print(f"Equity indices only: {equities.shape}")

# %%
# 指定期限，仅近月合约
front_month = load_cme_futures(tenors=[0])
print(f"Front month only: {front_month.shape}")

# %%
# 日期区间
recent = load_cme_futures(start_date="2024-01-01")
print(f"2024 onwards: {recent.shape}")

# %%
# 组合筛选
filtered = load_cme_futures(
    frequency="daily",
    products=["ES", "CL", "GC"],
    tenors=[0],
    start_date="2020-01-01",
    end_date="2023-12-31",
)
print(f"ES/CL/GC front month 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### Databento
# - [Databento 文档](https://databento.com/docs/)
# - [CME Globex 数据集](https://databento.com/docs/datasets/cme)
# - [连续合约](https://databento.com/docs/schemas/continuous)
#
# <a id="continuous-contract-construction"></a>
#
# ### 连续合约构造
#
# 数据采用**基于成交量的换月规则**，合约代码使用 `.v.` 后缀：
# - 当前一交易日的成交量显示下一合约超过当前合约时执行换月；
# - 该规则符合可交易性，因为今日开盘时已经知道昨日成交量。
#
# 可用期限：
# - **V0**：近月合约，距离到期最近；
# - **V1**：第二近月合约；
# - **V2**：第三近月合约。
#
# <a id="product-categories"></a>
#
# ### 品种类别
#
# | 类别 | 品种 | 说明 |
# |----------|----------|-------------|
# | 股指 | ES, NQ, YM, RTY | S&P 500、NASDAQ-100、Dow、Russell 2000 |
# | 美国国债 | ZN, ZB, ZF, ZT | 10 年、30 年、5 年、2 年期国债 |
# | 能源 | CL, NG, HO, RB | 原油、天然气、取暖油、汽油 |
# | 金属 | GC, SI, HG, PL | 黄金、白银、铜、铂金 |
# | 外汇 | 6E, 6J, 6B, 6A, 6C, 6S | EUR、JPY、GBP、AUD、CAD、CHF |
# | 农产品 | ZC, ZS, ZW, ZM, ZL | 玉米、大豆、小麦、豆粕、豆油 |
# | 畜牧 | LE, HE, GF | 活牛、瘦肉猪、育肥牛 |

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 更新到最新数据：
#
# ```python
# # 先估算费用
# estimate_futures_cost()
#
# # 下载更新；会重新下载完整历史
# download_futures_data(dry_run=False)
#
# # 强制重新下载指定品种
# download_futures_data(products=["ES", "NQ"], force=True, dry_run=False)
# ```
#
# **说明**：Databento 下载会替换完整历史，不支持增量更新。应统筹安排更新，以尽量降低费用。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 品种 | 30 个核心品种 + 6 个扩展品种 |
# | 频率 | 原始小时频、派生日频 |
# | 覆盖区间 | 2011-2025 |
# | 数据提供方 | Databento，**付费**，新账户有 125 美元免费额度 |
# | 配置 | `config.yaml` |
# | 加载器 | `load_cme_futures(frequency, products, tenors, start_date, end_date)` |
#
# **必须执行**：下载前先运行 `estimate_futures_cost()`。
