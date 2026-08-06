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

# %%
"""ml4t 库生态：第 7-12 章使用的统一数据、特征与诊断库。"""

# %% [markdown]
# # ml4t 库生态
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.1 节 - 数据预处理与编码
#
# ## 目的
#
# 本 notebook 介绍第 7-12 章使用的 **ml4t 库生态**：
# data loader（`ml4t-data`）、特征计算（`ml4t-engineer`）
# 和评估工具（`ml4t-diagnostic`）。
#
# ## 学习目标
#
# 1. 使用统一的 `ml4t-data` loader 加载数据集
# 2. 通过 `ml4t-engineer` registry 查找并计算特征
# 3. 使用列表、字典或 YAML 配置特征，保证结果可复现
# 4. 将库特征与手工实现进行验证
# 5. 理解何时应使用库、何时适合手工实现
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**，不使用合成数据。
#
# ## 前置知识
#
# - `01_data_quality_diagnostics`：给出本 notebook 使用的 ETF 数据结构
# - Polars 基础用法：`with_columns`、`over`、`lazy`

# %%
from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import polars as pl
from IPython.display import display
from ml4t.engineer import compute_features
from ml4t.engineer.core.registry import get_registry

from data import load_etfs

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
# 生产环境默认值；Papermill 在 CI 中注入覆盖参数
SPY_START_DATE = "2015-01-01"

# %% [markdown]
# ## 1. ml4t-data：统一 Data Loader
#
# `data` 模块为第 2 章介绍的 7 个数据集提供统一接口。
# 每个 loader 都返回字段名标准化的 Polars DataFrame。

# %%
etfs = load_etfs()
print(f"ETF universe: {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
print(f"Columns: {etfs.columns}")
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %%
# 演示只使用 SPY
spy = etfs.filter(
    (pl.col("symbol") == "SPY")
    & (pl.col("timestamp") >= datetime.fromisoformat(SPY_START_DATE).date())
).sort("timestamp")

print(f"SPY: {len(spy):,} rows from {spy['timestamp'].min()} to {spy['timestamp'].max()}")

# %% [markdown]
# ## 2. ml4t-engineer：特征注册表
#
# `ml4t-engineer` 提供 120 多个预构建特征，命名规则一致，
# 并与参考实现进行验证；适用时使用 TA-Lib。每个特征还带有自描述元数据。

# %%
registry = get_registry()
all_features = registry.list_all()

# 按类别查看特征
categories = {}
for name in all_features:
    metadata = registry.get(name)
    categories.setdefault(metadata.category, []).append(name)

print(f"Total features available: {len(all_features)}\n")
print("Features by category:")
for cat, feats in sorted(categories.items()):
    examples = ", ".join(feats[:4])
    suffix = ", ..." if len(feats) > 4 else ""
    print(f"  {cat:20s}: {len(feats):3d}  ({examples}{suffix})")

# %% [markdown]
# ### 2.1 特征元数据
#
# 每条 registry 记录都包含公式、默认参数、输入要求和说明，
# 无需阅读源代码即可检索和理解特征。

# %%
for feature_name in ["rsi", "atr", "garman_klass_volatility"]:
    meta = registry.get(feature_name)
    print(f"\n{'=' * 50}")
    print(f"Feature:     {meta.name}")
    print(f"Category:    {meta.category}")
    print(f"Description: {meta.description}")
    print(f"Formula:     {meta.formula}")
    print(f"Parameters:  {meta.parameters}")
    print(f"Input type:  {meta.input_type}")

# %% [markdown]
# ## 3. 配置驱动的特征计算
#
# `compute_features()` 支持三种输入格式，从最简单到最适合复现依次为：
#
# 1. **名称列表**：使用默认参数
# 2. **字典列表**：为每个特征指定自定义参数
# 3. **YAML 配置**：保存流水线配置

# %% [markdown]
# ### 3.1 简单特征列表

# %%
result = compute_features(spy, ["rsi", "sma", "ema", "atr"])

new_cols = [c for c in result.columns if c not in spy.columns]
print(f"Computed {len(new_cols)} features: {new_cols}")
display(result.select(["timestamp", "close"] + new_cols).tail(5))

# %% [markdown]
# ### 3.2 带参数特征

# %%
parameterized = [
    {"name": "rsi", "params": {"period": 10}},
    {"name": "rsi", "params": {"period": 21}},
    {"name": "sma", "params": {"period": 20}},
    {"name": "sma", "params": {"period": 50}},
    {"name": "bollinger_bands", "params": {"period": 20, "std_dev": 2.0}},
]

result = compute_features(spy, parameterized)

new_cols = [c for c in result.columns if c not in spy.columns]
print(f"Parameterized features ({len(new_cols)} columns):")
for col in new_cols:
    print(f"  {col}")

# %% [markdown]
# ### 3.3 YAML 配置（生产环境）
#
# 为保证不同 notebook 和案例研究之间可复现，应将特征配置保存在 YAML 中：
#
# ```yaml
# features:
#   - name: rsi
#     params:
#       period: 14
#
#   - name: macd
#     params:
#       fast: 12
#       slow: 26
#       signal: 9
#
#   - name: atr
#     params:
#       period: 14
# ```
#
# 加载方式：`compute_features(df, config_path="features.yaml")`

# %% [markdown]
# ## 4. 验证：库实现与手工实现
#
# 库采用与 TA-Lib 一致的 Wilder 平滑，直接实现则可能使用 EWM span。
# 下面比较二者，说明具体差异。


# %%
def manual_rsi(df: pl.DataFrame, period: int = 14) -> pl.DataFrame:
    """使用 EWM span 手工计算 RSI，不采用 Wilder 平滑。"""
    return (
        df.with_columns(pl.col("close").diff().alias("delta"))
        .with_columns(
            pl.when(pl.col("delta") > 0).then(pl.col("delta")).otherwise(0).alias("gain"),
            pl.when(pl.col("delta") < 0).then(-pl.col("delta")).otherwise(0).alias("loss"),
        )
        .with_columns(
            pl.col("gain").ewm_mean(span=period, adjust=False).alias("avg_gain"),
            pl.col("loss").ewm_mean(span=period, adjust=False).alias("avg_loss"),
        )
        .with_columns(
            (100 - 100 / (1 + pl.col("avg_gain") / pl.col("avg_loss"))).alias("rsi_manual"),
        )
    )


manual_result = manual_rsi(spy.select(["timestamp", "close"]))
library_result = compute_features(spy, [{"name": "rsi", "params": {"period": 14}}])

comparison = manual_result.join(
    library_result.select(["timestamp", "rsi"]),
    on="timestamp",
    how="inner",
).select(["timestamp", "rsi_manual", "rsi"])

print("RSI comparison (manual EWM vs library Wilder's):")
display(comparison.filter(pl.col("rsi").is_not_null()).tail(10))

# 两个字段都可能因预热窗口在开头产生 NaN/null；Polars 中 NaN 与 null 不同，
# 取均值前需要同时处理。
diff = comparison.filter(
    pl.col("rsi").is_not_null()
    & pl.col("rsi").is_not_nan()
    & pl.col("rsi_manual").is_not_null()
    & pl.col("rsi_manual").is_not_nan()
).with_columns((pl.col("rsi") - pl.col("rsi_manual")).abs().alias("abs_diff"))
print(f"Mean absolute difference: {diff['abs_diff'].mean():.4f}")
print("Differences are due to smoothing method (EWM span vs Wilder's).")

# %% [markdown]
# ### 何时使用库，何时手工实现
#
# | 使用 ml4t-engineer | 手工实现 |
# |---|---|
# | 标准指标（RSI、MACD、ATR） | 自定义 alpha 因子 |
# | 生产流水线 | 教学演示 |
# | 与 TA-Lib 交叉验证 | 非标准变体 |

# %% [markdown]
# ## 5. 特征工程中的主要 Polars 模式
#
# 以下三种模式出现在绝大多数特征工程代码中。
# `09_pandas_polars_benchmark` notebook 提供完整性能比较。

# %% [markdown]
# ### 5.1 通过 `.over()` 实现 GroupBy + Rolling
#
# Polars 的 `.over()` 是窗口函数语法，支持并行执行，
# 通常明显快于 pandas 的 `groupby().transform()`。

# %%
multi_symbol = etfs.filter(pl.col("symbol").is_in(["SPY", "QQQ", "IWM"])).sort(
    ["symbol", "timestamp"]
)

features = multi_symbol.with_columns(
    pl.col("close").pct_change().over("symbol").alias("ret_1d"),
    (pl.col("close").pct_change().rolling_std(21).over("symbol") * np.sqrt(252)).alias("vol_21d"),
    pl.col("close").rolling_mean(21).over("symbol").alias("sma_21"),
)

print("Window function features:")
display(features.select(["symbol", "timestamp", "close", "ret_1d", "vol_21d"]).tail(10))

# %% [markdown]
# **关键模式**：在一次 `with_columns()` 调用中完成全部转换，以便并行执行；
# 不要串联多个独立调用。

# %% [markdown]
# ### 5.2 ASOF Join（Point-in-Time 匹配）
#
# ASOF join 按最近时间戳匹配，主要用于：
# - Trade-quote 匹配
# - 基本面数据对齐：公告日期对齐交易日期
# - 宏观数据对齐：发布日期对齐交易日期

# %%
trades = spy.select(["timestamp", "close"]).rename({"close": "trade_price"}).head(1000)

quotes = (
    spy.select(["timestamp", "close"])
    .rename({"close": "quote_price"})
    .with_columns(pl.col("timestamp").cast(pl.Date))
    .head(1000)
)

matched = trades.sort("timestamp").join_asof(
    quotes.sort("timestamp"),
    on="timestamp",
    strategy="backward",
)

print("ASOF join result (most recent quote for each trade):")
display(matched.head(5))

# %% [markdown]
# **要求**：两个 DataFrame 均按 join key 排序；
# 使用 `strategy="backward"` 保证 point-in-time 安全。

# %% [markdown]
# ### 5.3 Lazy Evaluation（大文件处理）
#
# 对大文件，`scan_parquet()` 会把过滤操作下推到存储层。
# 这里先通过 loader 获取数据，再使用 `LazyFrame` 演示 lazy API 模式。

# %%
# 使用内存数据演示 lazy API 模式
# 生产环境应对实际文件使用 pl.scan_parquet
spy_lazy = (
    load_etfs(symbols=["SPY"], start_date="2020-01-01")
    .lazy()
    .select(["timestamp", "close", "volume"])
    .with_columns(pl.col("close").pct_change().alias("returns"))
)

result = spy_lazy.collect()
print(f"Lazy query: {len(result):,} rows")
print(f"\nQuery plan:\n{spy_lazy.explain()}")

# %% [markdown]
# ## 要点
#
# 1. **ml4t-data** 为 7 个数据集提供统一 loader
# 2. **ml4t-engineer** 通过 registry API 提供 120 多个已验证特征
# 3. **配置驱动**计算支持列表、字典和 YAML，保证可复现
# 4. **生产环境使用库**，教学和自定义因子可采用手工实现
# 5. **Polars 模式**：`.over()`、ASOF join 与 lazy scan 构成流水线基础
#
# **下一步**：第 8 章 notebooks 先手工构建特征、解释经济含义，
# 再在案例流水线中使用 registry。
