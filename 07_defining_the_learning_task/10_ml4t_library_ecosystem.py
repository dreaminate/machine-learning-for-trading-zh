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
"""ml4t 库生态：第 7—12 章使用的统一数据、特征和诊断库。"""

# %% [markdown]
# <a id="the-ml4t-library-ecosystem"></a>
#
# # ml4t 库生态
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.1 节 - 数据预处理与编码
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 介绍第 7-12 章使用的 **ml4t 库生态**：
# 数据加载器（`ml4t-data`）、特征计算（`ml4t-engineer`）
# 和评估工具（`ml4t-diagnostic`）。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 使用统一的 `ml4t-data` 加载器读取数据集
# 2. 通过 `ml4t-engineer` 注册表发现并计算特征
# 3. 使用列表、字典或 YAML 配置特征，以保证结果可复现
# 4. 将库中的特征与手工实现进行验证
# 5. 使用 `ml4t-diagnostic` 预览特征评估（完整介绍见 `05_signal_evaluation`）
# 6. 理解何时使用库、何时手工编写代码
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**，不使用合成数据。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `01_data_quality_diagnostics`：介绍本 notebook 所用 ETF 数据集的结构。
# - Polars 基础操作：`with_columns`、`over`、`lazy`。

# %%
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl
from IPython.display import display
from ml4t.diagnostic.signal import analyze_signal
from ml4t.engineer import compute_features
from ml4t.engineer.core.registry import get_registry

from data import load_etfs

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 注入覆盖值
SPY_START_DATE = "2015-01-01"

# %% [markdown]
# <a id="ml4t-data-unified-data-loaders"></a>
#
# ## ml4t-data：统一数据加载器
#
# `data` 模块为第 2 章介绍的 7 个数据集提供统一接口。
# 每个加载器都会返回列名标准化的 Polars DataFrame。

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
# <a id="ml4t-engineer-feature-registry"></a>
#
# ## ml4t-engineer：特征注册表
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
# <a id="feature-metadata"></a>
#
# ### 特征元数据
#
# 注册表中的每个条目都包含默认参数、输入要求和描述；若某个特征存在标准闭式公式，也会提供该公式。此类公式约占整个特征目录的四分之一：动量和价格变换通常有闭式公式，而基于估计量的波动率和微观结构特征通常没有。这样，无需阅读源代码也能查找特征。

# %%
for feature_name in ["rsi", "atr", "garman_klass_volatility"]:
    meta = registry.get(feature_name)
    print(f"\n{'=' * 50}")
    print(f"Feature:     {meta.name}")
    print(f"Category:    {meta.category}")
    print(f"Description: {meta.description}")
    print(f"Formula:     {meta.formula or '(not recorded)'}")
    print(f"Parameters:  {meta.parameters}")
    print(f"Input type:  {meta.input_type}")

# %% [markdown]
# <a id="config-driven-feature-computation"></a>
#
# ## 配置驱动的特征计算
#
# `compute_features()` 支持三种输入格式，从最简单到最便于复现依次为：
#
# 1. **特征名称列表** - 使用默认参数
# 2. **字典列表** - 为每个特征设置自定义参数
# 3. **YAML 配置** - 为流水线保存配置

# %% [markdown]
# <a id="simple-feature-list"></a>
#
# ### 简单特征列表

# %%
result = compute_features(spy, ["rsi", "sma", "ema", "atr"])

new_cols = [c for c in result.columns if c not in spy.columns]
print(f"Computed {len(new_cols)} features: {new_cols}")
display(result.select(["timestamp", "close"] + new_cols).tail(5))

# %% [markdown]
# <a id="parameterized-features"></a>
#
# ### 参数化特征
#
# 字典列表可以为每个特征设置明确的参数。每次调用中，每个特征名称只对应一个输出列，因此单次调用中的每个特征只能使用一组参数。若要计算*同一*指标的多个期限（常见的多时间框架设置），应针对每组参数分别调用一次 `compute_features`，并在连接前为列名添加后缀。

# %% [markdown]
# 下面的每个条目都指定一个特征及其参数。按照 TA-Lib 的做法，布林带的上、下偏差分别设置，因此上下轨与移动平均线的距离不必相同。

# %%
parameterized = [
    {"name": "rsi", "params": {"period": 10}},
    {"name": "atr", "params": {"period": 20}},
    {"name": "bollinger_bands", "params": {"period": 20, "nbdevup": 2.0, "nbdevdn": 2.0}},
]

result = compute_features(spy, parameterized)

new_cols = [c for c in result.columns if c not in spy.columns]
print(f"Parameterized features ({len(new_cols)} columns): {', '.join(new_cols)}")

# %%
# 同一指标的多个期限：每个周期调用一次，添加列名后缀，再连接。
rsi_multi = spy.select(["timestamp"])
for period in (10, 21, 63):
    horizon = compute_features(spy, [{"name": "rsi", "params": {"period": period}}])
    rsi_multi = rsi_multi.join(
        horizon.select(["timestamp", pl.col("rsi").alias(f"rsi_{period}")]),
        on="timestamp",
    )

rsi_cols = [c for c in rsi_multi.columns if c != "timestamp"]
print(f"Multi-horizon RSI columns: {rsi_cols}")
display(rsi_multi.tail(5))

# %% [markdown]
# <a id="yaml-configuration-production"></a>
#
# ### YAML 配置（生产环境）
#
# 为了让不同 notebook 和案例研究之间的结果可复现，应将特征配置保存在 YAML 文件中：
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
# <a id="validation-library-vs-manual"></a>
#
# ## 验证：库实现与手动实现
#
# 库采用与 TA-Lib 一致的 Wilder 平滑，而较朴素的手动实现可能使用 EWM span。
# 下面进行比较，以了解二者的差异。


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
# <a id="when-to-use-the-library-vs-manual-code"></a>
#
# ### 何时使用库，何时手动编写代码
#
# | 使用 ml4t-engineer | 手工实现 |
# |---|---|
# | 标准指标（RSI、MACD、ATR） | 自定义 alpha 因子 |
# | 生产流水线 | 教学演示 |
# | 与 TA-Lib 交叉验证 | 非标准变体 |

# %% [markdown]
# <a id="ml4t-diagnostic-feature-evaluation-preview"></a>
#
# ## ml4t-diagnostic：特征评估（预览）
#
# 第三个库 `ml4t-diagnostic` 将流程闭合起来：计算特征后，`analyze_signal()` 会衡量该特征能否在横截面上预测前瞻收益，并报告信息系数（因子与前瞻收益之间的秩相关系数）、t 统计量和分位数收益差。这里通过一次调用，在完整 ETF 面板上展示从 `ml4t-engineer` 到 `ml4t-diagnostic` 的衔接。`05_signal_evaluation` notebook 将进一步讲解完整流程，包括 ICIR、分位数单调性、换手率和半衰期。

# %%
# 在整个 ETF 横截面上计算一个动量因子，然后进行评估。
panel = etfs.sort(["symbol", "timestamp"])
factor = (
    panel.group_by("symbol", maintain_order=True)
    .map_groups(lambda g: compute_features(g, [{"name": "mom", "params": {"period": 21}}]))
    .select(["timestamp", "symbol", pl.col("mom").alias("factor")])
    .drop_nulls()
)
prices = panel.select(["timestamp", "symbol", pl.col("close").alias("price")])

signal = analyze_signal(
    factor,
    prices,
    periods=(1, 5, 21),
    quantiles=5,
    date_col="timestamp",
    asset_col="symbol",
    price_col="price",
    factor_col="factor",
)

print(f"Evaluated on {signal.n_assets} assets over {signal.n_dates:,} dates")
for horizon in ("1D", "5D", "21D"):
    print(
        f"  {horizon:>3s}  IC={signal.ic[horizon]:+.4f}  "
        f"t-stat={signal.ic_t_stat[horizon]:+.2f}  "
        f"quantile spread={signal.spread[horizon]:+.4f}"
    )

# %% [markdown]
# 这个 ETF 资产池中的 21 日动量因子，其横截面 IC 接近于零，t 统计量也未达到通常的显著性标准。单个原始指标很少能独立预测收益；第 8 至第 12 章中的特征工程和基于模型的组合方法，才会把原始特征转化为可用信号。这里重点在于接口：`ml4t-engineer` 生成因子，`ml4t-diagnostic` 对其评分，中间无需编写衔接代码。

# %% [markdown]
# <a id="key-polars-patterns-for-feature-engineering"></a>
#
# ## 特征工程中的关键 Polars 模式
#
# 本书中的大多数特征工程代码都使用这三种模式。

# %% [markdown]
# <a id="groupby--rolling-via-over"></a>
#
# ### 使用 `.over()` 进行分组滚动计算
#
# Polars 的 `.over()` 表达式是窗口函数语法，支持并行执行，速度也明显快于 pandas 的 `groupby().transform()`。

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
# **关键模式**：将所有变换放在同一次 `with_columns()` 调用中，以便并行执行；不要拆成多次调用。

# %% [markdown]
# <a id="asof-joins-point-in-time-matching"></a>
#
# ### ASOF 连接（时点匹配）
#
# ASOF 连接会按最接近的时间戳进行匹配。它对以下场景至关重要：
# - 成交与报价匹配
# - 基本面数据对齐（公告日期与交易日期）
# - 宏观数据对齐（发布日期与交易日期）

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
# **要求**：两个 DataFrame 均按连接键排序；使用 `strategy="backward"` 确保时点正确。

# %% [markdown]
# <a id="lazy-evaluation-large-file-processing"></a>
#
# ### 惰性求值（大文件处理）
#
# 对于大文件，`scan_parquet()` 会将过滤条件下推到存储层。这里先通过加载器获取数据，再使用 `LazyFrame` 演示惰性 API 模式。

# %%
# 在生产环境中，这里会直接对文件调用 pl.scan_parquet。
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
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **ml4t-data** 为全部 7 个数据集提供统一加载器。
# 2. **ml4t-engineer** 通过注册表 API 提供 120 多个经过验证的特征。
# 3. 配置驱动的计算（列表、字典、YAML）可保证结果可复现。
# 4. **ml4t-diagnostic** 通过 `analyze_signal` 根据前瞻收益评估特征；`05_signal_evaluation` notebook 会介绍完整流程。
# 5. 生产环境使用库，教学演示和自定义因子则手动编写代码。
# 6. `.over()`、ASOF 连接和惰性扫描等 **Polars 模式**支撑这些流水线。
#
# **下一步**：第 8 章的 notebooks 会先手动构建特征并解释其经济含义，
# 再在案例研究流水线中使用注册表。
