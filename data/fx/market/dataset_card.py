# %% [markdown]
# # FX 货币对数据集
#
# G10 主要货币对及交叉盘的外汇 OHLCV 数据。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | OANDA |
# | **资产类别** | 外汇 |
# | **频率** | 日频、4 小时频 |
# | **标的** | 20 个 FX 货币对 |
# | **覆盖区间** | 2011-2025 |
# | **数据大小** | 约 17 MB |
# | **API Key** | `OANDA_API_KEY`，免费 |
# | **加载器** | `load_fx_pairs()` |

# %%
"""FX 货币对数据的下载、探索与更新流程。"""

import json
import os
from pathlib import Path

import polars as pl
import yaml
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# %% [markdown]
# ## 1. 配置
#
# FX 数据配置定义待下载货币对、日期区间和可用频率，全部参数保存在 `config.yaml`。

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
# ## 2. API Key 配置
#
# OANDA 免费提供历史 FX 数据 API。
#
# ### 获取 OANDA API Key
#
# 1. 在 [OANDA](https://www.oanda.com/) 创建免费 practice account；
# 2. 在账户设置中进入 **Manage API Access**；
# 3. 生成新的 API token；
# 4. 将 token 写入仓库根目录的 `.env` 文件：
#
# ```bash
# OANDA_API_KEY=your-api-key-here
# ```
#
# key 通常采用 `xxxxxxxx-yyyyyyyy` 格式，由连字符分隔为两部分。

# %%
# 检查 API key 是否已配置
api_key = os.getenv("OANDA_API_KEY")
if api_key:
    # 显示 key 前 8 个字符用于核对
    print(f"OANDA_API_KEY: {api_key[:8]}... (configured)")
else:
    print("WARNING: OANDA_API_KEY not set in environment")
    print("Add to .env file: OANDA_API_KEY=your-key-here")

# %% [markdown]
# ## 3. 下载数据
#
# 下载过程使用 `ml4t-data` 库，自动处理：
# - rate limit，OANDA 允许每秒 100 次请求；
# - 数据校验；
# - 统一 schema 输出。
#
# **说明**：首次下载每种频率约需 30 秒，每种频率包含 20 个货币对。


# %%
def download_fx_data(frequency: str = "4h", dry_run: bool = False):
    """从 OANDA 下载 FX 数据。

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
# ### 下载日频数据

# %%
# 取消下一行注释即可下载日频数据
# download_fx_data(frequency="daily")

# %% [markdown]
# ### 下载 4 小时频数据

# %%
# 取消下一行注释即可下载 4 小时频数据
# download_fx_data(frequency="4h")

# %% [markdown]
# ### Dry Run（预览）
#
# 只查看待下载内容，不实际下载：

# %%
download_fx_data(frequency="4h", dry_run=True)

# %% [markdown]
# ## 4. 加载与探索
#
# 下载完成后，全书统一使用以下 loader：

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
# ### 波动率分析

# %%
# 按货币对计算年化波动率
fx_vol = (
    df.with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
    .group_by("symbol")
    .agg(
        (pl.col("returns").std() * (252 * 6) ** 0.5).alias("annual_vol"),  # 4 小时频每日 6 根 bar
    )
    .sort("annual_vol", descending=True)
)
fx_vol

# %% [markdown]
# ## 5. 数据 Profile
#
# Profile 记录数据集结构、统计量与质量指标，并与数据文件存放在同一位置。

# %%
from utils import ML4T_DATA_PATH

# 检查已有 profile
profile_path = ML4T_DATA_PATH / "fx" / "market" / "4h_profile.json"

if profile_path.exists():
    profile = json.loads(profile_path.read_text())
    print("=== FX 4h Profile ===")
    rows = profile.get("total_rows", profile.get("rows"))
    cols_field = profile.get("columns")
    n_cols = profile.get(
        "total_columns",
        len(cols_field) if isinstance(cols_field, list) else cols_field,
    )
    print(f"Rows: {rows:,}" if rows is not None else "Rows: unknown")
    print(f"Columns: {n_cols}")
    if isinstance(cols_field, list):
        print("\nSchema:")
        for c in cols_field:
            print(f"  {c['name']}: {c['dtype']}")
        ts = next((c for c in cols_field if c.get("name") == "timestamp"), None)
        if ts:
            print(f"\nDate range: {ts['min']}")
            print(f"         to {ts['max']}")
else:
    print(f"Profile not found at {profile_path}")
    print("Generate with: python generate_profiles.py --dataset fx_pairs_4h")

# %% [markdown]
# ### 生成或刷新 Profile
#
# 下载新数据后，可用以下命令重新生成 profile：
#
# ```bash
# python generate_profiles.py --dataset fx_pairs_4h --force
# python generate_profiles.py --dataset fx_pairs_daily --force
# ```

# %% [markdown]
# ## 6. Loader 选项
#
# loader 支持按频率、货币对与日期区间筛选：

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
# ## 7. 参考资料
#
# ### OANDA API
# - [OANDA REST API Documentation](https://developer.oanda.com/rest-live-v20/introduction/)
# - [Instrument List](https://developer.oanda.com/rest-live-v20/pricing-ep/)
#
# ### FX 市场惯例
# - 货币对按 BASE/QUOTE 报价，例如 EUR/USD 表示每单位欧元对应的美元数量；
# - 主要货币对包含 USD，交叉盘不包含 USD；
# - 标准手为 100,000 单位基础货币。
#
# ### 数据质量说明
# - OANDA 提供 mid price，即 bid/ask 均值；
# - volume 表示 OANDA 内部成交量，不代表全球 FX 成交量；
# - 周末缺口属于正常现象，FX 市场从美东时间周五 17:00 休市至周日 17:00。

# %% [markdown]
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
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 货币对 | 20 个，包括 4 个主要货币对、3 个商品货币对、13 个交叉盘 |
# | 频率 | 日频、4 小时频 |
# | 覆盖区间 | 2011-2025 |
# | 数据提供方 | OANDA，免费 API key |
# | 配置 | `config.yaml` |
# | 加载器 | `load_fx_pairs(frequency, pairs, start_date, end_date)` |
# | Profile | `$ML4T_DATA_PATH/fx/{frequency}_profile.json` |
