# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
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
# # 美国股票探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# **研究目的**：分析 Wiki Prices 美国股票 OHLCV 历史数据，确认其中包含已停止交易的
# 股票，从而判断该数据能否用于避免生存者偏差的回测。
#
# **学习目标**：
#
# - 通过 `data.load_us_equities` 读取股票面板并检查标准 schema。
# - 区分原始价格列与经过拆股、分红调整的价格列。
# - 计算在数据集结束日期之前停止交易的股票占比。
# - 检查完整面板的 OHLC 不变量与缺失率。
#
# **对应章节**：§2.2“各资产类别的市场数据版图”中的股票部分。
#
# **前置条件**：`data` 包已加入 `PYTHONPATH`；Wiki Prices 的 Parquet 数据已存放在
# `ML4T_DATA_PATH/equities/market/us_equities/`。若数据缺失，执行
# `python data/equities/market/us_equities/download.py`。

# %%
"""美国股票：Wiki Prices 数据集的探索性分析。"""

import polars as pl

from data import load_us_equities
from utils.data_quality import check_ohlc_invariants

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
MAX_SYMBOLS = 0  # 0 表示全部股票

# %% [markdown]
# ## 1. 读取并检查数据

# %%
wiki = load_us_equities()

print("=== Wiki Prices Dataset ===")
print(f"Shape: {wiki.shape}")
print(f"Columns: {wiki.columns}")

# %%
# Schema 概览
print("\nSchema:")
for col, dtype in wiki.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# ### 复权价格与原始价格
#
# **注意**：数据集同时包含原始价格和复权价格。
#
# | 列类型 | 示例 | 用途 |
# |-------------|----------|----------|
# | 原始值 | `open`, `high`, `low`, `close`, `volume` | 按实际成交价格进行历史分析 |
# | 复权值 | `adj_open`, `adj_high`, `adj_low`, `adj_close`, `adj_volume` | **回测**，已处理拆股与分红 |
#
# 计算收益率和进行策略回测时，应始终使用 `adj_*` 列。

# %% [markdown]
# ## 2. 数据覆盖概览

# %%
# 整体覆盖情况
print("=== Coverage ===")
print(f"Unique tickers: {wiki['symbol'].n_unique():,}")
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
print(f"Total rows: {len(wiki):,}")

# %%
# 按股票汇总统计量
stock_stats = wiki.group_by("symbol").agg(
    [
        pl.len().alias("days"),
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.col("adj_close").mean().alias("avg_price"),
    ]
)

# %% [markdown]
# 各股票的覆盖期分布，包括交易日数量和平均复权价格。

# %%
stock_stats.select(["days", "avg_price"]).describe()

# %% [markdown]
# ## 3. 生存者偏差分析
#
# 该数据集的重要特点是保留了在样本结束前停止交易的股票。这是避免生存者偏差的必要条件。
#
# **说明**：标记为“样本结束前已停止交易”的股票包括两类：
# - 因破产、并购等原因实际退市的公司；
# - 在本数据集中覆盖不完整的股票。
#
# 这些股票仍保留在样本中，从而降低生存者偏差。

# %%
dataset_end = wiki.select(pl.col("timestamp").max()).item()

# 识别在数据集结束日期前停止交易的股票
stock_stats = stock_stats.with_columns((pl.col("end") < dataset_end).alias("inactive_before_end"))

n_active = stock_stats.filter(~pl.col("inactive_before_end")).height
n_inactive = stock_stats.filter(pl.col("inactive_before_end")).height
total = n_active + n_inactive
inactive_pct = n_inactive / total * 100

print("=== Survivorship Analysis ===")
print(f"Dataset end: {dataset_end}")
print(f"Active at dataset end: {n_active:,} ({n_active / total * 100:.1f}%)")
print(f"Inactive before end: {n_inactive:,} ({inactive_pct:.1f}%)")
print(f"\nThis {inactive_pct:.0f}% inactive rate helps mitigate survivorship bias in backtests.")

# %% [markdown]
# ## 4. 数据质量

# %%
# 检查各列缺失值
null_counts = wiki.null_count()
total_nulls = null_counts.sum_horizontal()[0]
print("=== Data Quality ===")
print(f"Total null values: {total_nulls:,}")

# 仅展示存在缺失值的列
for col in null_counts.columns:
    val = null_counts[col][0]
    if val > 0:
        print(f"  {col}: {val:,} ({val / len(wiki) * 100:.4f}%)")

print(f"\nNull rate: {total_nulls / (len(wiki) * len(wiki.columns)) * 100:.4f}%")

# %%
# 检查复权价格的 OHLC 不变量
invariants = check_ohlc_invariants(
    wiki,
    open_col="adj_open",
    high_col="adj_high",
    low_col="adj_low",
    close_col="adj_close",
    volume_col="adj_volume",
)

print("\nOHLC Invariants (adjusted prices):")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %% [markdown]
# ## 5. 单只股票示例

# %%
# 以 AAPL 为例
aapl = wiki.filter(pl.col("symbol") == "AAPL").sort("timestamp")

print("=== AAPL Example ===")
print(f"Trading days: {len(aapl):,}")
print(f"Date range: {aapl['timestamp'].min()} to {aapl['timestamp'].max()}")

# %% [markdown]
# AAPL 最近五个交易日的复权行情。

# %%
aapl.select(["timestamp", "adj_open", "adj_high", "adj_low", "adj_close", "adj_volume"]).tail(5)

# %% [markdown]
# ## 要点
#
# 1. **降低生存者偏差**：24% 的股票在数据集结束前已经停止交易。正是由于保留了这些股票，
#    该面板才适合用于尽量无偏的历史回测。
# 2. **计算收益率时始终使用复权价格**：`adj_*` 列已吸收拆股和分红影响；若分析需要实际
#    成交价位，仍可使用原始的 `open/high/low/close/volume` 列。
# 3. **历史长、横截面广**：共覆盖 3,199 只股票，单只股票最长约 56 年，即 14,155 个交易日，
#    跨越多种市场状态。
# 4. **面板较为整洁**：全部数值的缺失率为 0.0006%，六项复权 OHLC 不变量在所有行上成立。
#
# **下一步**：`02_corporate_actions` 将检验生成 `adj_*` 列所使用的复权因子。
# **对应章节**：§2.2 股票部分。
