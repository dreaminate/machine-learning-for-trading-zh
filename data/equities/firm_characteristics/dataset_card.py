# %% [markdown]
# # 公司特征数据集
#
# 用于机器学习资产定价研究的匿名化公司特征学术数据集。
#
# | 属性 | 取值 |
# |----------|-------|
# | **数据提供方** | GitHub（Chen, Pelger, Zhu 2020） |
# | **资产类别** | 美国股票，已匿名化 |
# | **频率** | 月频 |
# | **公司** | 已匿名化 |
# | **覆盖区间** | 1967-2016 |
# | **数据大小** | 约 258 MB |
# | **API Key** | 无需，免费 |
# | **加载器** | `load_firm_characteristics()` |
#
# **说明**：这是**静态学术数据集**，公司已匿名化，无法追加更新。

# %%
"""公司特征数据的下载、探索与更新流程。"""

import json
import os
import sys
import zipfile
from pathlib import Path

import polars as pl

# %% [markdown]
# ## 1. 配置
#
# 这是 Chen、Pelger 与 Zhu（2020）论文《Deep Learning in Asset Pricing》发布的
# **静态学术数据集**，无需本地配置文件。
#
# ### 数据集特征
#
# - **94 项公司特征**：会计比率、技术指标等；
# - **公司匿名化**：不提供股票标识，以降低针对个股的数据挖掘；
# - **预设时间切分**：Train 为 1967-1989 年，Test 为 2000-2016 年；
# - **间隔期**：排除 1990-1999 年，以防止前视偏差。

# %%
print("=== Firm Characteristics Configuration ===")
print("Provider: GitHub (Chen, Pelger, Zhu 2020)")
print("Paper: 'Deep Learning in Asset Pricing'")
print("Coverage: 1967-1989 (train), 2000-2016 (test)")
print("Features: 94 firm characteristics")
print("Frequency: Monthly")
print("\nThis is a static academic dataset. Firms are anonymized.")

# %% [markdown]
# ## 2. API Key 配置
#
# **无需 API key。**该数据集可从 GitHub 免费获取。

# %%
print("No API key required - data is hosted on GitHub.")
print("Source: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing")

# %% [markdown]
# ## 3. 下载数据
#
# GitHub 仓库通过 Google Drive 托管数据，可使用 `gdown` 自动下载，也可手动下载。

# %%
# 数据压缩包的 Google Drive file ID
GDRIVE_FILE_ID = "1nYHpJ2lNm-qDX5iq18-HaL1H6z7lPGVi"
GITHUB_REPO = "https://github.com/jasonzy121/Deep_Learning_Asset_Pricing"


def download_firm_characteristics(dry_run: bool = False, force: bool = False, convert: bool = True):
    """下载 Chen-Pelger-Zhu 公司特征数据集。

    参数：
        dry_run: 为 True 时只显示待下载内容，不执行下载。
        force: 为 True 时即使数据已存在也重新下载。
        convert: 为 True 时在下载后将 CSV 转换为 parquet。
    """
    from utils import ML4T_DATA_PATH

    output_dir = ML4T_DATA_PATH / "academic"
    dl_dir = output_dir / "dl_asset_pricing"
    parquet_path = output_dir / "firm_characteristics_all.parquet"

    print("=== Firm Characteristics Download ===")
    print("Dataset: Chen-Pelger-Zhu (2020)")
    print("Coverage: 1967-1989 (train), 2000-2016 (test)")
    print("Features: 94 firm characteristics + returns")
    print("Estimated size: ~1.5 GB (archive), ~258 MB (parquet)")
    print(f"Output: {output_dir}")

    if dry_run:
        print("\n[DRY RUN] Would download:")
        print("  - data.zip from Google Drive (~1.5 GB)")
        print(f"  - Extract to: {dl_dir}")
        print(f"  - Convert to parquet: {parquet_path}")
        print("\nManual download:")
        print(f"  1. Go to: {GITHUB_REPO}")
        print("  2. Download data.zip from Google Drive link")
        print(f"  3. Extract to: {dl_dir}")
        return

    # 检查已有数据
    if parquet_path.exists() and not force:
        existing = pl.read_parquet(parquet_path)
        print(f"\nData already exists ({len(existing):,} rows).")
        print("Use force=True to re-download.")
        return

    # 尝试使用 gdown 自动下载
    try:
        import gdown
    except ImportError:
        print("\nWARNING: gdown not installed for automatic download")
        print("Install with: pip install gdown")
        print("\nManual download instructions:")
        print(f"  1. Go to: {GITHUB_REPO}")
        print("  2. Download data.zip from Google Drive link")
        print(f"  3. Extract to: {dl_dir}")
        print("  4. Run: download_firm_characteristics(convert=True)")
        return

    dl_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dl_dir / "data.zip"

    print("\nDownloading from Google Drive...")
    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
    gdown.download(url, str(zip_path), quiet=False)

    if not zip_path.exists():
        print("ERROR: Download failed")
        return

    print("\nExtracting archive...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dl_dir)

    # 清理压缩包
    zip_path.unlink()

    print("Download complete!")

    # 转换为 parquet
    if convert:
        _convert_to_parquet(output_dir)


def _convert_to_parquet(output_dir: Path):
    """将 RetChar.csv 转换为带 train/test split 的 parquet。"""
    dl_dir = output_dir / "dl_asset_pricing"
    retchar_path = dl_dir / "RetChar.csv"

    if not retchar_path.exists():
        # 尝试嵌套目录路径
        nested_path = dl_dir / "data" / "RetChar.csv"
        if nested_path.exists():
            retchar_path = nested_path
        else:
            print(f"ERROR: RetChar.csv not found at {retchar_path}")
            return

    print("\nConverting to parquet format...")

    # 读取 CSV
    df = pl.read_csv(retchar_path)
    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    # 日期以 YYYYMMDD 整数格式保存
    df = df.with_columns(
        pl.col("Date").cast(pl.Utf8).str.to_date("%Y%m%d").alias("date"),
        pl.col("Date").cast(pl.Utf8).str.slice(0, 4).cast(pl.Int32).alias("year"),
    )

    # 若 permno 使用其他名称，则统一重命名
    if "Permno" in df.columns:
        df = df.rename({"Permno": "permno"})
    if "RET" in df.columns:
        df = df.rename({"RET": "ret"})

    # 按论文设定创建 splits
    train_df = df.filter(pl.col("year") < 1990)
    test_df = df.filter(pl.col("year") >= 2000)

    # 删除辅助字段
    train_df = train_df.drop(["Date", "year"])
    test_df = test_df.drop(["Date", "year"])
    all_df = df.drop(["Date", "year"])

    # 保存 parquet 文件
    output_dir.mkdir(parents=True, exist_ok=True)

    all_df.write_parquet(output_dir / "firm_characteristics_all.parquet")
    train_df.write_parquet(output_dir / "firm_characteristics_train.parquet")
    test_df.write_parquet(output_dir / "firm_characteristics_test.parquet")

    print("  Created:")
    print(f"    firm_characteristics_all.parquet: {len(all_df):,} rows")
    print(f"    firm_characteristics_train.parquet: {len(train_df):,} rows (1967-1989)")
    print(f"    firm_characteristics_test.parquet: {len(test_df):,} rows (2000-2016)")


# %% [markdown]
# ### 下载

# %%
# 取消下一行注释即可下载
# download_firm_characteristics()

# %% [markdown]
# ### Dry Run（预览）

# %%
download_firm_characteristics(dry_run=True)

# %% [markdown]
# ## 4. 加载与探索
#
# 下载完成后，全书统一使用以下 loader：

# %%
from data import load_firm_characteristics

# 加载完整数据集
df = load_firm_characteristics()

print(f"Shape: {df.shape}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# 统计特征数量，不含 timestamp、symbol、ret
feature_cols = [c for c in df.columns if c not in ["timestamp", "symbol", "ret"]]
print(f"Features: {len(feature_cols)}")
print(f"Memory: {df.estimated_size('mb'):.1f} MB")

# %%
# 数据结构（Schema）
df.schema

# %%
# 预览
df.head(10)

# %% [markdown]
# ### 特征概览

# %%
# 特征统计量
feature_cols = [c for c in df.columns if c not in ["timestamp", "symbol", "split", "ret"]]
print(f"Number of features: {len(feature_cols)}")
print("\nFeature names (first 20):")
for col in feature_cols[:20]:
    print(f"  {col}")
if len(feature_cols) > 20:
    print(f"  ... and {len(feature_cols) - 20} more")

# %% [markdown]
# ### Train/Test Split 覆盖范围

# %%
# 逐年覆盖范围
yearly = (
    df.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(
        pl.len().alias("n_observations"),
    )
    .sort("year")
)
print("Yearly coverage:")
yearly

# %% [markdown]
# ## 5. 数据 Profile

# %%
from utils import ML4T_DATA_PATH

# 检查已有 profile
profile_path = ML4T_DATA_PATH / "academic" / "firm_characteristics_profile.json"

if profile_path.exists():
    profile = json.loads(profile_path.read_text())
    print("=== Firm Characteristics Profile ===")
    print(f"Rows: {profile['rows']:,}")
    print(f"Columns: {profile['columns']}")
    print(f"Memory: {profile['memory_mb']:.1f} MB")
else:
    print(f"Profile not found at {profile_path}")
    print("Generate with: python generate_profiles.py --dataset firm_characteristics")

# %% [markdown]
# ## 6. Loader 选项
#
# loader 支持加载完整数据集或预先定义的 splits：

# %%
# 加载 train split（1967-1989）
train = load_firm_characteristics(split="train")
print(f"Train: {train.shape}, {train['timestamp'].min()} to {train['timestamp'].max()}")

# %%
# 加载 test split（2000-2016）
test = load_firm_characteristics(split="test")
print(f"Test: {test.shape}, {test['timestamp'].min()} to {test['timestamp'].max()}")

# %%
# 加载完整数据集，默认行为
full = load_firm_characteristics()
print(f"Full: {full.shape}")

# %% [markdown]
# ## 7. 参考资料
#
# ### 数据来源
#
# - **论文**：Chen, Pelger, Zhu（2020），《Deep Learning in Asset Pricing》；
# - **GitHub**: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
# - **发表期刊**：Management Science，2024。
#
# ### 数据字段
#
# | 字段 | 说明 |
# |--------|-------------|
# | `date` | 月末日期 |
# | `permno` | 匿名化公司标识 |
# | `ret` | 股票月度收益率 |
# | `me` | 市值 |
# | `bm` | 账面市值比 |
# | `mom12m` | 12 个月动量 |
# | `...（共 94 项）` | 其他公司特征 |
#
# ### 训练集与测试集划分
#
# | 数据划分 | 区间 | 用途 |
# |-------|--------|---------|
# | 训练集（Train） | 1967-1989 | 模型训练 |
# | 间隔期（Gap） | 1990-1999 | 排除，防止前视偏差 |
# | 测试集（Test） | 2000-2016 | 样本外评估 |
#
# ### 数据质量说明
#
# - **公司匿名化**：不提供股票标识，以降低数据挖掘；
# - **横截面排序**：特征经过 rank transform；
# - **缺失值**：部分特征存在缺口；
# - **生存者偏差**：数据包含已退市公司。

# %% [markdown]
# ## 8. 更新数据
#
# **该数据集无法更新。**
#
# 这是随研究论文发布的静态学术数据，无法延伸到原始发表区间之后，即 2016 年以后。
#
# ### 相关资源
#
# 如需更近期的公司特征数据，可参考：
#
# | 资源 | 覆盖区间 | 获取方式 |
# |----------|----------|--------|
# | WRDS/CRSP | 1926 至今 | 订阅 |
# | Open Source Asset Pricing | 视数据而定 | 免费 |
# | Ken French Library | 1926 至今 | 免费，仅因子数据 |

# %% [markdown]
# ## 小结
#
# | 项目 | 取值 |
# |------|-------|
# | 特征 | 94 项公司特征 |
# | 频率 | 月频 |
# | 覆盖区间 | 1967-2016，其中 1990-1999 为间隔期 |
# | 数据提供方 | GitHub（Chen, Pelger, Zhu 2020） |
# | 加载器 | `load_firm_characteristics(split=None)` |
#
# **主要用途**：第 10-15 章的深度学习资产定价研究。
# **限制**：公司已匿名化，静态数据截至 2016 年。
