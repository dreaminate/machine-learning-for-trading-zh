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
# <a id="fred-macro-indicators-dataset"></a>
#
# # FRED 宏观指标数据集
#
# 用于市场状态筛选的美国国债收益率与经济指标。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | FRED（Federal Reserve） |
# | **资产类别** | 宏观/经济 |
# | **频率** | 国债日频、经济指标月频 |
# | **序列** | 17 项以上指标 |
# | **覆盖区间** | 2000-2025 |
# | **数据大小** | 约 5 MB |
# | **API 密钥** | `FRED_API_KEY`，免费 |
# | **加载器** | `load_macro()` |

# %%
"""FRED 宏观指标的数据下载、探索与更新流程。"""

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
# 宏观序列在 `config.yaml` 中定义，主要用途是使用国债收益率筛选市场状态，
# 即根据收益率曲线斜率区分 risk-on/risk-off。

# %%
# 加载并显示配置
config_path = Path("config.yaml")
config = yaml.safe_load(config_path.read_text())
macro_config = config["macro"]

print("=== Macro Configuration ===")
print(f"Provider: {macro_config['provider']}")
print(f"Date range: {macro_config['start']} to {macro_config['end']}")
print("\nSeries groups:")
for group_name, info in macro_config["series"].items():
    if isinstance(info, dict) and "symbols" in info:
        symbols = info["symbols"]
        print(f"  {group_name}: {info.get('description', '')}")
        for s in symbols:
            print(f"    - {s}")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# FRED 需要免费 API 密钥。
#
# <a id="getting-a-fred-api-key"></a>
#
# ### 获取 FRED API 密钥
#
# 1. 打开 [FRED API 密钥注册页](https://fredaccount.stlouisfed.org/login/secure/)；
# 2. 创建免费账户或登录；
# 3. 进入 **API Keys** 并创建新密钥；
# 4. 将密钥写入仓库根目录的 `.env` 文件：
#
# ```bash
# FRED_API_KEY=your-32-character-api-key
# ```
#
# FRED 免费使用，请求限额较宽松，为每分钟 120 次。

# %%
# 检查 API 密钥是否已配置
api_key = os.getenv("FRED_API_KEY")
if api_key:
    print(f"FRED_API_KEY: {api_key[:8]}... (configured)")
else:
    print("WARNING: FRED_API_KEY not set in environment")
    print("Get free key at: https://fredaccount.stlouisfed.org/login/secure/")
    print("Add to .env file: FRED_API_KEY=your-key-here")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# 下载流程获取多条经济序列，并对齐到日频日历。各序列原始频率可能为日频、周频、
# 月频或季频。

# %%
# 主要宏观指标及其原始频率
FRED_SERIES = {
    # 日频序列
    "DFF": ("Fed Funds Rate", "daily"),
    "DGS10": ("10-Year Treasury", "daily"),
    "DGS2": ("2-Year Treasury", "daily"),
    "DGS5": ("5-Year Treasury", "daily"),
    "DGS30": ("30-Year Treasury", "daily"),
    "T10Y2Y": ("10Y-2Y Spread", "daily"),
    "VIXCLS": ("VIX Volatility Index", "daily"),
    # 周频序列
    "ICSA": ("Initial Jobless Claims", "weekly"),
    # 月频序列
    "CPIAUCSL": ("CPI All Urban Consumers", "monthly"),
    "UNRATE": ("Unemployment Rate", "monthly"),
    "PAYEMS": ("Non-Farm Payrolls", "monthly"),
    "INDPRO": ("Industrial Production", "monthly"),
    # 季频序列
    "GDP": ("Gross Domestic Product", "quarterly"),
}


def download_macro_data(
    dry_run: bool = False, force: bool = False, series: list[str] | None = None
):
    """从 FRED 下载宏观数据。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
        series: 指定待下载序列；默认下载 FRED_SERIES 中的全部序列。
    """
    from ml4t.data.providers import FREDProvider

    from utils import ML4T_DATA_PATH

    api_key = os.getenv("FRED_API_KEY")
    if not api_key and not dry_run:
        raise ValueError("FRED_API_KEY not set. See API Key Setup section.")

    # 从配置加载日期区间。路径相对当前脚本解析，不依赖 cwd；在 papermill/notebook
    # 执行中 __file__ 未定义时，回退到 cwd。
    try:
        here = Path(__file__).parent
    except NameError:
        here = Path.cwd()
    config = yaml.safe_load((here / "config.yaml").read_text())
    macro_config = config["macro"]

    if series is None:
        series_to_download = FRED_SERIES
    else:
        series_to_download = {s: FRED_SERIES[s] for s in series if s in FRED_SERIES}

    output_dir = ML4T_DATA_PATH / "macro"
    output_path = output_dir / "fred_macro.parquet"

    print("=== Macro Download ===")
    print(f"Series: {len(series_to_download)}")
    print(f"Date range: {macro_config['start']} to {macro_config['end']}")
    print(f"Output: {output_path}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for series_id, (name, freq) in series_to_download.items():
            print(f"  {series_id:12s} ({freq:9s}) {name}")
        return

    # 检查已有数据
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return existing

    # 初始化数据提供方
    provider = FREDProvider(api_key=api_key)

    # 逐条下载序列
    all_series = []
    print(f"\nDownloading {len(series_to_download)} series...")
    for series_id, (name, frequency) in series_to_download.items():
        print(f"  {series_id}...", end=" ", flush=True)
        try:
            df = provider.fetch_ohlcv(
                series_id,
                start=macro_config["start"],
                end=macro_config["end"],
                frequency=frequency,
            )
            # 将 close 重命名为 series_id
            series_df = df.select(
                [
                    pl.col("timestamp").cast(pl.Date).alias("date"),
                    pl.col("close").alias(series_id.lower()),
                ]
            )
            all_series.append(series_df)
            print(f"OK ({len(df):,} obs)")
        except Exception as e:
            print(f"ERROR: {e}")

    provider.close()

    if not all_series:
        raise RuntimeError("No series downloaded!")

    # 创建日频日期区间以便对齐
    from datetime import datetime

    dates = pl.date_range(
        datetime.strptime(macro_config["start"], "%Y-%m-%d"),
        datetime.strptime(macro_config["end"], "%Y-%m-%d"),
        eager=True,
    )
    result = pl.DataFrame({"date": dates})

    # 连接全部序列并向前填充
    for series_df in all_series:
        series_col = [c for c in series_df.columns if c != "date"][0]
        result = result.join(series_df, on="date", how="left")
        result = result.with_columns(pl.col(series_col).forward_fill())

    # 保存数据
    output_dir.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output_path)

    print("\n=== Complete ===")
    print(f"Total rows: {len(result):,}")
    print(f"Columns: {len(result.columns)}")
    print(f"Saved to: {output_path}")

    return result


# %% [markdown]
# <a id="download-all-series"></a>
#
# ### 下载全部序列

# %%
# 取消下一行注释即可下载全部宏观数据
# download_macro_data()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_macro_data(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_macro

# 加载全部宏观数据
df = load_macro()

print(f"Shape: {df.shape}")
print(f"Columns: {df.columns}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
df.schema

# %%
# 预览
df.head(10)

# %% [markdown]
# <a id="treasury-yield-statistics"></a>
#
# ### 美国国债收益率统计

# %%
# 美国国债收益率汇总
yield_cols = [c for c in df.columns if c.startswith("dgs")]
if yield_cols:
    print("Treasury Yield Summary:")
    for col in yield_cols:
        series = df[col].drop_nulls()
        print(
            f"  {col.upper()}: mean={series.mean():.2f}%, min={series.min():.2f}%, max={series.max():.2f}%"
        )

# %% [markdown]
# <a id="yield-curve-slope"></a>
#
# ### 收益率曲线斜率

# %%
# 收益率曲线斜率（10Y - 2Y）
if all(c in df.columns for c in ["dgs10", "dgs2"]):
    df_with_slope = df.with_columns((pl.col("dgs10") - pl.col("dgs2")).alias("yield_curve_slope"))

    slope = df_with_slope["yield_curve_slope"].drop_nulls()
    print("\nYield Curve Slope (10Y - 2Y):")
    print(f"  Mean: {slope.mean():.2f}%")
    print(f"  Current: {slope[-1]:.2f}%")
    print(f"  % Inverted (< 0): {(slope < 0).sum() / len(slope) * 100:.1f}%")

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = ML4T_DATA_PATH / "macro" / "fred_macro_profile.json"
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
    print("=== Macro Profile ===")
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按序列和日期区间筛选：

# %%
# 指定序列
yields_only = load_macro(series=["DGS2", "DGS10", "DGS30"])
print(f"Treasury yields only: {yields_only.shape}")

# %%
# 日期区间
recent = load_macro(start_date="2020-01-01")
print(f"2020 onwards: {recent.shape}")

# %%
# 组合筛选
filtered = load_macro(
    series=["DGS10", "DGS2", "VIXCLS"], start_date="2020-01-01", end_date="2023-12-31"
)
print(f"Yields + VIX, 2020-2023: {filtered.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# ### FRED API
# - [FRED API 文档](https://fred.stlouisfed.org/docs/api/)
# - [申请 API 密钥](https://fredaccount.stlouisfed.org/login/secure/)
# - 请求限额：每分钟 120 次，较为宽松。
#
# <a id="regime-filtering"></a>
#
# ### 市场状态筛选
#
# 收益率曲线斜率常用于识别市场状态：
#
# | 斜率区间 | 状态 | 含义 |
# |-------------|--------|----------------|
# | > 0.5% | Risk-on | 正常经济扩张 |
# | 0%-0.5% | 谨慎 | 经济周期后段 |
# | < 0% | Risk-off | 收益率曲线倒挂，衰退信号 |
#
# 第 6 章策略据此对信号进行条件权重调整。
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
# - 国债收益率为日频，不含周末与节假日；
# - 经济序列通过向前填充对齐到日频；
# - VIX 使用收盘值，不是日内最高值。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 更新到最新数据：
#
# ```python
# # 更新全部序列
# download_macro_data()
#
# # 强制重新下载全部数据
# download_macro_data(force=True)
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
# | 序列 | 13 项以上，包括国债收益率与经济指标 |
# | 频率 | 日频，由各原始频率对齐 |
# | 覆盖区间 | 2000-2025 |
# | 数据提供方 | FRED，免费 API 密钥 |
# | 配置 | `config.yaml` |
# | 加载器 | `load_macro(series, start_date, end_date)` |
#
# **主要用途**：使用收益率曲线斜率对策略信号进行市场状态筛选。
