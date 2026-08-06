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
# # 加密永续合约探索性数据分析
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 分析 Binance Futures 的 19 个永续合约小时频 OHLCV 数据，以及反映永续合约与现货基差的
# 8 小时 Premium Index。在第 6 章开始策略研究前，先明确数据形状、单位、覆盖范围与
# OHLC 完整性。
#
# ## 学习目标
#
# - 使用标准 loader 读取小时频 OHLCV 和 8 小时 Premium Index。
# - 明确 Premium Index 的单位：以小数存储，显示百分比时乘以 100。
# - 量化 OHLCV 与 Premium 数据跨频率关联后的覆盖率。
# - 检查 OHLC 不变量与时间戳缺口。
#
# ## 对应章节
#
# 第 2 章 §2.2“各资产类别的市场数据版图”中的数字资产部分。
#
# ## 前置知识与数据
#
# - 熟悉股票日频 OHLCV 数据，见 `01_us_equities_eda`。
# - `$ML4T_DATA_PATH/crypto/` 中已有 Binance Futures OHLCV 与 Premium Parquet。
# - 方法分析将在 `11_crypto_premium_analysis` 中继续；案例研究流程位于
#   `case_studies/crypto_perps_funding/`。

# %%
"""加密永续合约 EDA：小时频 OHLCV 与 Premium Index 分析。"""

import polars as pl

from data import load_crypto_perps, load_crypto_premium
from utils.data_quality import check_ohlc_invariants, per_asset_stats

# %% tags=["parameters"]
MAX_SYMBOLS = 0  # 0 表示全部合约

# %% [markdown]
# ## 1. 读取并检查 OHLCV
#
# Binance Futures 19 种加密资产的小时频 OHLCV。市场全年无休，每年约 8,760 小时，
# 而股票市场通常只有 252 个交易日。

# %%
ohlcv = load_crypto_perps(frequency="1h")

print("=== OHLCV Dataset ===")
print(f"Shape: {ohlcv.shape}")
print(f"Columns: {ohlcv.columns}")

# %%
# Schema 概览
print("\nSchema:")
for col, dtype in ohlcv.schema.items():
    print(f"  {col}: {dtype}")

# %% [markdown]
# ## 2. 数据覆盖概览

# %%
# 合约代码与日期范围
symbols = ohlcv["symbol"].unique().sort().to_list()
print("=== Coverage ===")
print(f"Number of symbols: {len(symbols)}")
print(f"\nSymbols: {', '.join(symbols)}")

# %%
# 整体日期范围
date_range = ohlcv.select(
    [
        pl.col("timestamp").min().alias("start"),
        pl.col("timestamp").max().alias("end"),
        pl.col("timestamp").n_unique().alias("unique_hours"),
    ]
)

print(f"\nDate range: {date_range['start'][0]} to {date_range['end'][0]}")
print(f"Unique hours: {date_range['unique_hours'][0]:,}")

# %%
# 按合约汇总统计量
symbol_stats = per_asset_stats(
    ohlcv,
    time_col="timestamp",
    asset_col="symbol",
    price_col="close",
    volume_col="volume",
)

print("\nSymbol Statistics (top 5 by volume):")
symbol_stats.sort("avg_volume", descending=True).head(5)

# %% [markdown]
# ## 3. Premium Index 数据
#
# Premium Index 衡量永续合约与现货价格之间的基差：
#
# **Premium =（永续合约价格 - 现货价格）/ 现货价格**
#
# - Premium 为正：合约价格高于现货，通常反映偏多情绪；
# - Premium 为负：合约价格低于现货，通常反映偏空情绪。
#
# ### 单位
#
# Premium 以**小数**存储，例如 0.001 = 0.1%。显示为百分比时必须乘以 100。

# %%
premium = load_crypto_premium(frequency="8h")
print("=== Premium Dataset ===")
print(f"Shape: {premium.shape}")
print(f"Columns: {premium.columns}")

# %%
# Premium 范围；原始值是小数，不是百分数
premium_range = premium.select(
    [
        pl.col("premium_index_close").min().alias("min"),
        pl.col("premium_index_close").max().alias("max"),
        pl.col("premium_index_close").mean().alias("mean"),
        pl.col("premium_index_close").std().alias("std"),
    ]
)

print("\nPremium Range (decimals):")
print(f"  Mean: {premium_range['mean'][0]:.6f} ({premium_range['mean'][0] * 100:.4f}%)")
print(f"  Std:  {premium_range['std'][0]:.6f} ({premium_range['std'][0] * 100:.4f}%)")
print(f"  Min:  {premium_range['min'][0]:.6f} ({premium_range['min'][0] * 100:.4f}%)")
print(f"  Max:  {premium_range['max'][0]:.6f} ({premium_range['max'][0] * 100:.4f}%)")

# %% [markdown]
# ## 4. 数据质量

# %%
# 检查 OHLC 不变量
invariants = check_ohlc_invariants(ohlcv)
print("=== OHLC Invariants ===")
for row in invariants.iter_rows(named=True):
    status = "[OK]" if row["valid_pct"] >= 99.99 else "[WARN]"
    print(f"  {status} {row['check']}: {row['valid_pct']:.2f}%")

# %%
# 检查缺失值
ohlcv_nulls = ohlcv.null_count().sum_horizontal()[0]
premium_nulls = premium.null_count().sum_horizontal()[0]
print(f"\nNull values: OHLCV={ohlcv_nulls}, Premium={premium_nulls}")

# %%
# 检查超过 1 小时的缺口，以 BTC 为代表
btc = ohlcv.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")
btc_gaps = btc.with_columns(pl.col("timestamp").diff().dt.total_hours().alias("hours_diff")).filter(
    pl.col("hours_diff") > 1
)

print(f"\nGaps > 1 hour in BTC: {len(btc_gaps)}")
if len(btc_gaps) > 0:
    print("(Small gaps expected during exchange maintenance)")

# %% [markdown]
# ## 5. 关联 OHLCV 与 Premium
#
# 使用 left join 保留全部 OHLCV 行，并识别 Premium 覆盖缺口。

# %%
# 使用 left join 识别缺失的 Premium 数据
combined = ohlcv.join(premium, on=["timestamp", "symbol"], how="left")

# 覆盖率分析
total_rows = len(combined)
missing_premium = combined.filter(pl.col("premium_index_close").is_null()).height
coverage_pct = (total_rows - missing_premium) / total_rows * 100

print("=== Join Coverage ===")
print(f"OHLCV rows: {len(ohlcv):,}")
print(f"Premium rows: {len(premium):,}")
print(f"Combined rows: {total_rows:,}")
print(f"Missing premium: {missing_premium:,} ({100 - coverage_pct:.2f}%)")
print(f"Coverage: {coverage_pct:.2f}%")

# %%
# Premium 缺失主要集中在哪些合约？
missing_by_symbol = (
    combined.filter(pl.col("premium_index_close").is_null())
    .group_by("symbol")
    .len()
    .sort("len", descending=True)
)
print("Missing premium by symbol (top 5):")
missing_by_symbol.head(5)

# %% [markdown]
# ## 要点
#
# 1. **全年无休交易**：加密市场连续运行。2020-01-01 至 2025-12-31 六个完整年度共有
#    52,608 个不同小时，历史最长的合约每年约 8,760 个小时。
# 2. **合约池**：19 个永续合约共 866,484 个 OHLCV bar。各合约上市日期不同，覆盖期并不一致。
# 3. **Premium 单位**：以小数存储，0.001 = 0.1%；在图表或文字中显示百分比时始终乘以 100。
# 4. **频率不匹配**：OHLCV 为小时频，Premium 为 8 小时频。因此按设计进行 left join 后，
#    Premium 在小时网格上的覆盖率约为 12.4%。
# 5. **数据整洁**：该快照中全部记录均满足 OHLC 不变量；BTC 没有超过 1 小时的缺口。
#
# ## 后续内容
#
# - `11_crypto_premium_analysis`：Premium 动态、基差季节性，以及与 8 小时资金费率周期对齐。
# - 第 8 章：Premium 信号特征工程，见
#   `case_studies/crypto_perps_funding/03_financial_features.py`。
# - 第 16 章：资金费率套利案例回测。
