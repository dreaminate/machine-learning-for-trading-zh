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
# <a id="academic-factor-data-dataset"></a>
#
# # 学术因子数据集
#
# Fama-French 与 AQR 因子收益，用于基准比较与风险调整。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | Ken French Library、AQR |
# | **资产类别** | 因子收益 |
# | **频率** | 月频，也提供日频 |
# | **因子** | FF3、FF5、Momentum、QMJ、BAB |
# | **覆盖区间** | FF 为 1926 年至今；AQR 视数据集而定 |
# | **数据大小** | 约 5 MB |
# | **API 密钥** | 无需，免费 |
# | **加载器** | `load_ff_factors()`、`load_aqr_factors()` |

# %%
"""学术因子数据的下载、探索与更新流程。"""

from pathlib import Path

import polars as pl

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 学术因子数据由**数据提供方定义**，不使用本地配置文件。各提供方分别维护因子定义
# 与数据格式。

# %%
print("=== Academic Factor Configuration ===")
print("\nFama-French (Ken French Library):")
print("  - FF3: Mkt-RF, SMB, HML")
print("  - FF5: FF3 + RMW, CMA")
print("  - Momentum: MOM")
print("  - Coverage: 1926-present")
print("\nAQR Research:")
print("  - QMJ: Quality Minus Junk")
print("  - BAB: Betting Against Beta")
print("  - VME: Value Minus Everything")
print("  - HML Devil: Industry-adjusted value")
print("  - Coverage: varies by factor")

# %% [markdown]
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# **无需 API 密钥。** Ken French Library 与 AQR 均提供免费公开访问。

# %%
print("Ken French Library: Free, no API key required")
print("  URL: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html")
print("\nAQR Research: Free, no API key required")
print("  URL: https://www.aqr.com/Insights/Datasets")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# `ml4t-data` 库负责下载并缓存因子数据。


# %%
def download_ff_factors(
    datasets: list[str] | None = None, frequency: str = "monthly", dry_run: bool = False
):
    """下载 Fama-French 因子数据。

    参数：
        datasets: 指定待下载数据集；默认下载核心因子。
        frequency: ``"monthly"`` 或 ``"daily"``。
        dry_run: 为 True 时只显示待下载内容。
    """
    from ml4t.data.providers.fama_french import FamaFrenchProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "factors" / "fama-french"

    # 默认核心数据集
    if datasets is None:
        datasets = ["ff3", "ff5", "mom"]

    print("=== Fama-French Download ===")
    print(f"Datasets: {datasets}")
    print(f"Frequency: {frequency}")
    print(f"Output: {output_dir}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for ds in datasets:
            print(f"  - {ds}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = FamaFrenchProvider(cache_path=output_dir, use_cache=True)

    print(f"\nDownloading {len(datasets)} datasets...")
    for dataset in datasets:
        print(f"  {dataset}...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset, frequency=frequency)
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    print(f"Data saved to: {output_dir}")


def download_aqr_factors(datasets: list[str] | None = None, dry_run: bool = False):
    """下载 AQR 因子数据。

    参数：
        datasets: 指定待下载数据集；默认下载核心因子。
        dry_run: 为 True 时只显示待下载内容。
    """
    from ml4t.data.providers.aqr import AQRProvider

    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "factors" / "aqr"

    # 默认核心数据集
    if datasets is None:
        datasets = ["qmj", "bab"]

    print("=== AQR Download ===")
    print(f"Datasets: {datasets}")
    print(f"Output: {output_dir}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        for ds in datasets:
            print(f"  - {ds}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    provider = AQRProvider(cache_path=output_dir)

    print(f"\nDownloading {len(datasets)} datasets...")
    for dataset in datasets:
        print(f"  {dataset}...", end=" ", flush=True)
        try:
            df = provider.fetch(dataset)
            print(f"OK ({len(df):,} rows)")
        except Exception as e:
            print(f"ERROR: {e}")

    print("\n=== Complete ===")
    print(f"Data saved to: {output_dir}")


# %% [markdown]
# <a id="download-fama-french-factors"></a>
#
# ### 下载 Fama-French 因子

# %%
# 取消下一行注释即可下载
# download_ff_factors()

# %% [markdown]
# <a id="download-aqr-factors"></a>
#
# ### 下载 AQR 因子

# %%
# 取消下一行注释即可下载
# download_aqr_factors()

# %% [markdown]
# <a id="dry-run-preview"></a>
#
# ### 试运行（预览）

# %%
download_ff_factors(dry_run=True)

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

# %%
from data import load_aqr_factors, load_ff_factors

# %% [markdown]
# <a id="fama-french-factors"></a>
#
# ### Fama-French 因子

# %%
# 加载 Fama-French 因子
ff = load_ff_factors()

print(f"Shape: {ff.shape}")
print(f"Columns: {ff.columns}")
print(f"Date range: {ff['timestamp'].min()} to {ff['timestamp'].max()}")
print(f"Memory: {ff.estimated_size('mb'):.1f} MB")

# %%
# 预览
ff.tail(10)

# %%
# 因子统计量，按年化口径
factor_cols = [c for c in ff.columns if c not in ["timestamp", "date"]]
print("Factor Annualized Statistics (%):")
for col in factor_cols[:6]:
    series = ff[col].drop_nulls()
    mean_annual = series.mean() * 12  # 从月频转换为年频
    vol_annual = series.std() * (12**0.5)
    sharpe = mean_annual / vol_annual if vol_annual > 0 else 0
    print(f"  {col:8s}: mean={mean_annual:6.2f}, vol={vol_annual:6.2f}, SR={sharpe:.2f}")

# %% [markdown]
# <a id="aqr-factors"></a>
#
# ### AQR 因子

# %%
# 加载 AQR 因子
aqr = load_aqr_factors()

print(f"Shape: {aqr.shape}")
print(f"Columns: {aqr.columns}")
print(f"Date range: {aqr['timestamp'].min()} to {aqr['timestamp'].max()}")

# %%
# 预览
aqr.tail(10)

# %% [markdown]
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import get_profile_path, load_profile

from utils import ML4T_DATA_PATH

for provider, subdir in [("Fama-French", "fama-french"), ("AQR", "aqr")]:
    profile_path = get_profile_path(ML4T_DATA_PATH / "factors" / subdir)
    profile = load_profile(profile_path)
    if profile is None:
        rel = profile_path.relative_to(ML4T_DATA_PATH)
        print(f"No {provider} profile at $ML4T_DATA_PATH/{rel}")
    else:
        print(f"=== {provider} Profile ===")
        print(f"Written by {profile.source}")
        print(profile.summary())

print(
    "\nff_download.py and aqr_download.py unzip the providers' own CSV releases and do\n"
    "not go through ml4t.data.storage.data_profile, so neither carries a profile today.\n"
    "Nothing in this notebook writes one either."
)

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持按频率与日期区间筛选：

# %%
# 日频数据
ff_daily = load_ff_factors(frequency="daily")
print(f"FF daily: {ff_daily.shape}")

# %%
# 日期区间
recent_ff = load_ff_factors(start_date="2020-01-01")
print(f"FF 2020+: {recent_ff.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# <a id="fama-french-factors-1"></a>
#
# ### Fama-French 因子
#
# Ken French Data Library 提供以下因子：
#
# | 因子 | 说明 |
# |--------|-------------|
# | Mkt-RF | 市场超额收益 |
# | SMB | Small Minus Big，规模因子 |
# | HML | High Minus Low，价值因子 |
# | RMW | Robust Minus Weak，盈利能力因子 |
# | CMA | Conservative Minus Aggressive，投资因子 |
# | Mom | Momentum，过去 12-1 个月收益 |
#
# [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
#
# <a id="aqr-factors-1"></a>
#
# ### AQR 因子
#
# AQR Capital 提供的另类因子：
#
# | 因子 | 说明 |
# |--------|-------------|
# | QMJ | Quality Minus Junk，综合盈利、成长与安全性 |
# | BAB | Betting Against Beta，低 beta 溢价 |
# | VME | Value Minus Everything，另类价值因子 |
# | HML Devil | 经行业调整的价值因子 |
#
# [AQR Datasets](https://www.aqr.com/Insights/Datasets)

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# 更新到最新数据：
#
# ```python
# # 更新 Fama-French 因子
# download_ff_factors()
#
# # 更新 AQR 因子
# download_aqr_factors()
# ```
#
# 因子数据通常按月更新。

# %% [markdown]
# <a id="summary"></a>
#
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 数据提供方 | Ken French、AQR |
# | 频率 | 月频、日频 |
# | 覆盖区间 | FF 为 1926 年至今；AQR 视数据集而定 |
# | API 密钥 | 无需，免费 |
# | 加载器 | `load_ff_factors()`、`load_aqr_factors()` |
#
# **主要用途**：风险归因、alpha 度量与因子投资研究。
