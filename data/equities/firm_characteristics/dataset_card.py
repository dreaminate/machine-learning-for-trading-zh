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
# <a id="firm-characteristics-dataset"></a>
#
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
# | **API 密钥** | 无需，免费 |
# | **加载器** | `load_firm_characteristics()` |
#
# **说明**：这是**静态学术数据集**，公司已匿名化，无法追加更新。

# %%
"""公司特征数据的下载、探索与更新流程。"""

import polars as pl

# %% [markdown]
# <a id="1-configuration"></a>
#
# ## 1. 配置
#
# 这是 Chen、Pelger 与 Zhu（2020）论文《Deep Learning in Asset Pricing》发布的
# **静态学术数据集**，无需本地配置文件。
#
# <a id="dataset-characteristics"></a>
#
# ### 数据集特征
#
# - **94 项公司特征**：会计比率、技术指标等；
# - **公司匿名化**：不提供股票标识，以防止数据挖掘；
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
# <a id="2-api-key-setup"></a>
#
# ## 2. API 密钥配置
#
# **无需 API 密钥。** 该数据集可从 GitHub 免费获取。

# %%
print("No API key required - data is hosted on GitHub.")
print("Source: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing")

# %% [markdown]
# <a id="3-download-data"></a>
#
# ## 3. 下载数据
#
# `data/equities/firm_characteristics/download.py` 是唯一生成 `load_firm_characteristics()` 所读数据的途径。
# 它从论文仓库链接的 Google Drive 文件夹获取档案，然后将已发布的 `char/*.npz` 张量，
# 而非 `RetChar.csv`，转换为 `equities/firm_characteristics/firm_characteristics_{train,valid,test,all}.parquet`。
#
# 张量保留了公司身份。每个数据块都有固定的匿名公司轴，轴上位置在块内持续一致，
# 因此转换器能够生成 `symbol` 列；CSV 丢失了该轴，只能生成加载函数会拒绝的 `permno`。
# 由于档案没有发布数据块之间的映射，数据划分偏移量使三个块的标识命名空间互不重叠。
#
# ```bash
# uv run python data/equities/firm_characteristics/download.py           # 获取并转换
# uv run python data/equities/firm_characteristics/download.py --check   # 检查已有内容
# uv run python data/equities/firm_characteristics/download.py --convert # 转换已有档案
# ```
#
# 此卡片过去还自带另一套下载器，从 `RetChar.csv` 生成
# `firm_characteristics_{all,train,test}.parquet` 并写入 `academic/` 目录。
# 没有代码读取该目录，加载函数也拒绝那种数据结构，因此无论读者通过何种途径生成这些文件，都无法被使用。

# %%
from utils import ML4T_DATA_PATH
from utils.paths import display_path

parquet_dir = ML4T_DATA_PATH / "equities" / "firm_characteristics"
present = sorted(path.name for path in parquet_dir.glob("firm_characteristics_*.parquet"))

print("=== Firm Characteristics Download ===")
print("Downloader: data/equities/firm_characteristics/download.py")
print(f"Writes to:  {display_path(parquet_dir)}")
print(f"Present:    {present or 'nothing yet - run the downloader'}")

# %% [markdown]
# <a id="4-load-and-explore"></a>
#
# ## 4. 加载与探索
#
# 下载完成后，可在全书使用以下加载函数：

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
# <a id="feature-overview"></a>
#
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
# <a id="traintest-split-coverage"></a>
#
# ### 训练集/测试集划分的覆盖范围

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
# <a id="5-data-profile"></a>
#
# ## 5. 数据概况

# %%
from ml4t.data.storage.data_profile import load_profile

from utils import ML4T_DATA_PATH

profile_path = (
    ML4T_DATA_PATH / "equities" / "firm_characteristics" / "firm_characteristics_all_profile.json"
)
profile = load_profile(profile_path)

if profile is None:
    print(f"No profile at {display_path(profile_path)}")
    print(
        "The downloader above writes it, next to the data, through\n"
        "ml4t.data.storage.data_profile. Re-run it to produce one; there is no separate\n"
        "profile-generating script."
    )
else:
    print("=== Firm Characteristics Profile ===")
    print(f"Written by {profile.source}")
    print(profile.summary())

# %% [markdown]
# <a id="6-loader-options"></a>
#
# ## 6. 加载函数选项
#
# 加载函数支持加载完整数据集或预先定义的数据划分：

# %%
# 加载训练集（1967-1989）
train = load_firm_characteristics(split="train")
print(f"Train: {train.shape}, {train['timestamp'].min()} to {train['timestamp'].max()}")

# %%
# 加载测试集（2000-2016）
test = load_firm_characteristics(split="test")
print(f"Test: {test.shape}, {test['timestamp'].min()} to {test['timestamp'].max()}")

# %%
# 加载完整数据集，默认行为
full = load_firm_characteristics()
print(f"Full: {full.shape}")

# %% [markdown]
# <a id="7-documentation"></a>
#
# ## 7. 参考资料
#
# <a id="source"></a>
#
# ### 数据来源
#
# - **论文**：Chen, Pelger, Zhu（2020），《Deep Learning in Asset Pricing》；
# - **GitHub**: https://github.com/jasonzy121/Deep_Learning_Asset_Pricing
# - **发表期刊**：Management Science，2024。
#
# <a id="dataset-columns"></a>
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
# | `...（共 94 项）` | 各类公司特征 |
#
# <a id="traintest-split"></a>
#
# ### 训练集与测试集划分
#
# | 数据划分 | 区间 | 用途 |
# |-------|--------|---------|
# | 训练集（Train） | 1967-1989 | 模型训练 |
# | 间隔期（Gap） | 1990-1999 | 排除，防止前视偏差 |
# | 测试集（Test） | 2000-2016 | 样本外评估 |
#
# <a id="data-quality-notes"></a>
#
# ### 数据质量说明
#
# - **公司匿名化**：不提供股票标识，以防止数据挖掘；
# - **横截面排序**：特征经过秩变换；
# - **缺失值**：部分特征存在缺口；
# - **生存者偏差**：数据包含已退市公司。

# %% [markdown]
# <a id="8-updating-data"></a>
#
# ## 8. 更新数据
#
# **该数据集无法更新。**
#
# 这是随研究论文发布的静态学术数据，无法延伸到原始发表区间之后，即 2016 年以后。
#
# <a id="related-resources"></a>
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
# <a id="summary"></a>
#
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
