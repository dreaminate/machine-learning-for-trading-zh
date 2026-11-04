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
# <a id="data-quality-diagnostics"></a>
#
# # 数据质量诊断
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
# 本 notebook 对所有 ML4T 数据集开展一套**标准化诊断**。这里只做评估，不执行清洗。输出的“健康报告”会指出哪些数据集需要主动预处理，
# 哪些数据集的状况已经良好。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 为金融面板数据构建可复用的诊断函数
# 2. 理解常见数据质量问题：缺失、重复、异常值和时间缺口
# 3. 识别会影响机器学习流程设计的数据集特性
# 4. 建立系统化的数据验证框架
#
# <a id="book-reference"></a>
#
# ## 书籍参考
#
# 第 7.1 节强调：**数据质量决定模型质量**。本 notebook 在任何特征工程之前，
# 通过具体诊断把这一原则落实为可执行检查。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - 熟悉 7 个 ML4T 数据集及其数据加载器（`data` 模块）
# - 掌握 Polars 基础用法（`pl.DataFrame`、`group_by`、`with_columns`）
# - 无需先运行其他 notebook；本 notebook 是该流程的入口
#
# <a id="data-contract"></a>
#
# ## 数据契约
#
# - **输入**：由数据加载器提供的原始数据集（ETF、US Equities、Crypto 等）
# - **输出**：诊断报告和质量评估，不修改输入数据

# %%
"""数据质量诊断：巡检全部 ML4T 数据集。"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from typing import Any, Literal

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display

from data import (
    load_cme_futures,
    load_crypto_perps,
    load_crypto_premium,
    load_etfs,
    load_firm_characteristics,
    load_fx_pairs,
    load_us_equities,
)
from utils.style import COLORS, show_plotly_with_alt  # 启用 ml4t 的 Plotly 绘图模板


def quiet_ml4t_logging() -> None:
    """避免 ml4t.diagnostic 的 INFO 级日志出现在输出单元格中。

    其各模块都会创建 `DiagnosticLogger`，在各自的叶子 logger 上设置 INFO 级别，并添加自己的 stderr 处理器。因此，在 `ml4t` 父 logger 上设置
    级别无法传递到这些叶子。叶子 logger 在模块导入时才会创建，所以要在下方导入两个 ml4t 模块后再次调用本函数，而不能只在这里调用一次。
    """
    for name, logger in logging.root.manager.loggerDict.items():
        if name.startswith("ml4t") and isinstance(logger, logging.Logger):
            logger.setLevel(logging.WARNING)


quiet_ml4t_logging()

# %% tags=["parameters"]
# 生产环境默认值
ETF_START_DATE = "2015-01-01"
US_EQUITIES_START_DATE = "1970-01-01"
CRYPTO_START_DATE = "2021-01-01T00:00:00+00:00"
CME_FUTURES_START_DATE = "2015-01-01"
FX_START_DATE = "2015-01-01T00:00:00+00:00"
FIRM_CHARACTERISTICS_START_DATE = "1990-01-01"


# %% [markdown]
# <a id="diagnostic-function-library"></a>
#
# ## 诊断函数库
#
# 以下函数设计为可跨数据集、跨章节**复用**，并采用统一接口：
# 输入 DataFrame，返回诊断结果。

# %% [markdown]
# <a id="index-integrity-check"></a>
#
# ### 索引完整性检查
#
# 检查时间索引的数据类型、单调性和唯一性。对于面板数据，还会检查 (date, symbol) 组合是否唯一。
#
# 单调性检查按每个标的的行到达顺序读取数据。若在检查时间是否有序之前，先按标的和时间对数据框排序，那么所有输入都会返回 True，包括行顺序
# 本来有误的数据框。一个永远不会失败的检查，正是本 notebook 要找出的缺陷，而且这种错误很容易在这里不慎提交。


# %%
def check_index_integrity(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str | None = "symbol",
) -> dict[str, Any]:
    """检查索引完整性：数据类型、单调性和唯一性。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列名称；单资产数据传入 None

    返回：
        包含诊断结果的字典
    """
    results = {
        "time_col": time_col,
        "symbol_col": symbol_col,
        "n_rows": len(df),
        "checks": {},
    }

    # 检查时间列的数据类型
    time_dtype = df[time_col].dtype
    results["time_dtype"] = str(time_dtype)
    results["checks"]["valid_time_dtype"] = time_dtype in [pl.Date, pl.Datetime]

    # 检查时间列是否存在空值
    null_times = df[time_col].is_null().sum()
    results["null_times"] = null_times
    results["checks"]["no_null_times"] = null_times == 0

    if symbol_col and symbol_col in df.columns:
        # 面板数据：检查 (date, symbol) 组合是否唯一
        n_unique = df.select([time_col, symbol_col]).unique().height
        results["unique_pairs"] = n_unique
        results["checks"]["unique_date_symbol"] = n_unique == len(df)

    # `maintain_order=True` 保留每组行的到达顺序，这样比较才可能发现问题。
        mono_check = df.group_by(symbol_col, maintain_order=True).agg(
            is_mono=(pl.col(time_col) == pl.col(time_col).sort()).all()
        )
        all_mono = mono_check["is_mono"].all()
        results["checks"]["monotonic_per_symbol"] = all_mono

        # 标的统计
        n_symbols = df[symbol_col].n_unique()
        results["n_symbols"] = n_symbols
    else:
        # 单资产数据：检查全局时间单调性
        is_sorted = (df[time_col] == df[time_col].sort()).all()
        results["checks"]["monotonic"] = is_sorted

        # 检查唯一性
        n_unique = df[time_col].n_unique()
        results["unique_times"] = n_unique
        results["checks"]["unique_times"] = n_unique == len(df)

    # 日期范围
    results["date_min"] = str(df[time_col].min())
    results["date_max"] = str(df[time_col].max())

    # 汇总通过/失败状态
    results["passed"] = all(results["checks"].values())

    return results


# %% [markdown]
# <a id="duplicate-detection"></a>
#
# ### 重复检测
#
# 查找完全重复记录（整行一致）和近似重复记录（索引相同、取值不同）。


# %%
def check_duplicates(
    df: pl.DataFrame,
    key_cols: list[str],
    value_cols: list[str] | None = None,
) -> dict[str, Any]:
    """检测完全重复记录和近似重复记录。

    参数：
        df：输入 DataFrame
        key_cols：定义唯一性的字段，例如 ['timestamp', 'symbol']
        value_cols：用于判断近似重复记录取值差异的字段

    返回：
        包含重复数量和示例的字典
    """
    results = {"key_cols": key_cols, "n_rows": len(df)}

    # 完全重复：所有字段均一致
    n_exact = len(df) - df.unique().height
    results["exact_duplicates"] = n_exact

    # 键重复：键相同，其他字段可能不同
    key_counts = df.group_by(key_cols).len()
    dupes = key_counts.filter(pl.col("len") > 1)
    n_key_dupes = dupes["len"].sum() - len(dupes) if len(dupes) > 0 else 0
    results["key_duplicates"] = n_key_dupes

    # 如果存在重复键且指定了取值字段，继续检查近似重复记录
    if n_key_dupes > 0 and value_cols:
        # 近似重复：键相同、取值不同
        dupe_keys = dupes.select(key_cols)
        dupe_rows = df.join(dupe_keys, on=key_cols, how="inner")

        # 按键分组，检查各取值字段是否发生变化
        near_dupes = dupe_rows.group_by(key_cols).agg(
            [pl.col(c).n_unique().alias(f"{c}_nunique") for c in value_cols]
        )
        # 统计至少一个取值字段存在多个唯一值的记录数
        vary_cols = [f"{c}_nunique" for c in value_cols]
        has_variation = near_dupes.select([(pl.col(c) > 1) for c in vary_cols]).select(
            pl.any_horizontal(pl.all())
        )

        n_near = has_variation.sum().item() if len(has_variation) > 0 else 0
        results["near_duplicates"] = n_near

        # 重复记录样本
        if n_key_dupes > 0 and len(dupe_rows) > 0:
            results["sample_duplicates"] = dupe_rows.head(5).to_dicts()
    else:
        results["near_duplicates"] = 0

    results["passed"] = n_exact == 0 and n_key_dupes == 0

    return results


# %% [markdown]
# <a id="coverage-report"></a>
#
# ### 覆盖率报告
#
# 分别按字段、资产和时间区间分析缺失模式。


# %%
def coverage_report(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str | None = "symbol",
    value_cols: list[str] | None = None,
) -> dict[str, Any]:
    """生成覆盖率报告：按字段、资产和时间统计缺失情况。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列名称；单资产数据传入 None
        value_cols：需要检查缺失情况的字段；默认使用数值字段

    返回：
        包含覆盖率统计的字典
    """
    results = {"n_rows": len(df), "n_cols": len(df.columns)}

    # 未指定字段时，默认检查全部数值字段
    if value_cols is None:
        value_cols = [
            c
            for c in df.columns
            if df[c].dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64]
            and c not in [time_col, symbol_col]
        ]

    results["checked_cols"] = value_cols

    # 按字段统计缺失率
    col_missing = {}
    for col in value_cols:
        n_null = df[col].is_null().sum()
        pct_null = 100.0 * n_null / len(df) if len(df) > 0 else 0
        col_missing[col] = {"n_null": n_null, "pct_null": round(pct_null, 2)}

    results["by_column"] = col_missing

    # 缺失最严重的字段
    sorted_cols = sorted(col_missing.items(), key=lambda x: x[1]["pct_null"], reverse=True)
    results["worst_columns"] = sorted_cols[:5]

    # 面板数据按资产统计缺失率
    if symbol_col and symbol_col in df.columns:
        # 对每个标的统计至少包含一个缺失值的记录数
        symbol_missing = df.group_by(symbol_col).agg(
            [
                pl.len().alias("n_rows"),
                *[pl.col(c).is_null().sum().alias(f"{c}_null") for c in value_cols[:5]],
            ]
        )
        results["n_symbols"] = df[symbol_col].n_unique()

        # 找出缺失数据最多的标的
        null_cols = [f"{c}_null" for c in value_cols[:5]]
        if null_cols:
            symbol_missing = symbol_missing.with_columns(
                total_null=pl.sum_horizontal(null_cols)
            ).sort("total_null", descending=True)
            results["worst_symbols"] = symbol_missing.head(5).to_dicts()

    # 按时间区间统计缺失率
    time_missing = df.group_by(time_col).agg(
        [pl.col(c).is_null().sum().alias(f"{c}_null") for c in value_cols[:3]]
    )
    if value_cols:
        null_col = f"{value_cols[0]}_null"
        worst_dates = time_missing.sort(null_col, descending=True).head(5)
        results["worst_dates"] = worst_dates.to_dicts()

    # 总体覆盖率
    total_cells = len(df) * len(value_cols)
    total_missing = sum(v["n_null"] for v in col_missing.values())
    results["overall_coverage_pct"] = (
        round(100 * (1 - total_missing / total_cells), 2) if total_cells > 0 else 100
    )

    return results


# %% [markdown]
# <a id="coverage-heatmap"></a>
#
# ### 覆盖率热力图
#
# 可视化面板数据在时间 × 资产维度上的数据可用性。
#
# 底层 pivot 只会为*存在数据*的月份生成一行，因此若整个面板某个月都缺失——例如供应商中断或数据导入缺口——该月不会以全零行出现在矩阵里。
# 因而，从矩阵统计“所有资产都缺失的月份”会因构造方式而始终为零。先将索引重建到连续月份范围，统计才有可能检出这类月份。


# %%
def coverage_heatmap(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str = "symbol",
    value_col: str = "close",
    title: str = "Data Coverage Heatmap",
    max_symbols: int = 50,
    order_by: Literal["symbol", "first_observation"] = "first_observation",
) -> tuple[go.Figure, np.ndarray]:
    """创建时间 × 资产覆盖率热力图。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列名称
        value_col：用于检查数据是否存在的列
        title：图表标题
        max_symbols：为保证可读性而展示的最大标的数
        order_by：x 轴列的顺序。按字母排序会让进入日期随机散布，因此无幸存者偏差的面板会呈现没有明显结构的参差天际线。按首次观测时间排序，
            才会让同一数据形成真正的上市阶梯。

    返回：
        图表及其绘制的数据存在性矩阵（月 × 资产），供 notebook 量化该模式，而不只是陈述它。
    """
    # 按月聚合，降低数据规模
    coverage_df = (
        df.with_columns(period=pl.col(time_col).dt.truncate("1mo"))
        .group_by(["period", symbol_col])
        .agg(has_data=(pl.col(value_col).is_not_null().sum() > 0).cast(pl.Int8))
    )

    # 列顺序
    if order_by == "first_observation":
        symbols = (
            coverage_df.filter(pl.col("has_data") == 1)
            .group_by(symbol_col)
            .agg(first_seen=pl.col("period").min())
            .sort(["first_seen", symbol_col])[symbol_col]
            .to_list()
        )
    else:
        symbols = coverage_df[symbol_col].unique().sort().to_list()

    if len(symbols) > max_symbols:
        # 沿当前顺序均匀抽样，使稀疏后的坐标轴保留原有形状
        symbols = symbols[:: len(symbols) // max_symbols][:max_symbols]
        coverage_df = coverage_df.filter(pl.col(symbol_col).is_in(symbols))

    pivot_df = coverage_df.pivot(
        values="has_data",
        index="period",
        on=symbol_col,
    ).sort("period")

    # 在任何代码读取矩阵之前，先重建到连续月份范围。
    if len(pivot_df):
        full_months = pl.DataFrame(
            {
                "period": pl.datetime_range(
                    pivot_df["period"].min(),
                    pivot_df["period"].max(),
                    interval="1mo",
                    eager=True,
                ).cast(pivot_df["period"].dtype)
            }
        )
        pivot_df = full_months.join(pivot_df, on="period", how="left").fill_null(0).sort("period")

    # Pivot 按首次出现顺序生成列，该顺序不一定等于 `symbols`。
    # 必须显式选择列，否则 x 轴标签所写的资产会与其下方的列不一致。
    symbols = [s for s in symbols if s in pivot_df.columns]
    periods = pivot_df["period"].to_list()
    period_labels = [str(p)[:7] for p in periods]  # YYYY-MM 格式
    matrix = pivot_df.select(symbols).to_numpy()

    # 绘制热力图：有数据的区间填充为蓝色，缺失时段保持白色，因此上市/退市阶梯表示“哪些时段有数据”，而不是相反。
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=symbols,
            y=period_labels,
            colorscale=[[0, "white"], [1, COLORS["blue"]]],
            showscale=False,
            hovertemplate="Symbol: %{x}<br>Period: %{y}<br>Has data: %{z}<extra></extra>",
        )
    )

    # 限制像素高度，使数十年月度面板显示为易读的块状图，而不是难以使用的长条（588 个月 × 15px 会超过 8000px）。
    fig.update_layout(
        title=title,
        xaxis_title="Symbol",
        yaxis_title="Period",
        height=min(800, max(400, len(periods) * 15)),
        width=min(900, max(600, len(symbols) * 15)),
    )

    return fig, matrix


# %% [markdown]
# <a id="distribution-summary"></a>
#
# ### 分布摘要
#
# 计算描述性统计，并标记极端值。


# %%
def distribution_summary(
    df: pl.DataFrame,
    fields: list[str],
    extreme_threshold: float = 5.0,
) -> pl.DataFrame:
    """计算分布统计，并标记极端值。

    参数：
        df：输入 DataFrame
        fields：需要汇总的字段
        extreme_threshold：标记极端值所用的 Z-score 阈值

    返回：
        包含描述性统计的 DataFrame
    """
    stats_list = []

    for field in fields:
        if field not in df.columns:
            continue

        col = df[field].drop_nulls()
        if len(col) == 0:
            continue

        # 基础统计量
        stats = {
            "field": field,
            "count": len(col),
            "null_pct": round(100 * df[field].is_null().sum() / len(df), 2),
            "mean": round(col.mean(), 6),
            "std": round(col.std(), 6),
            "min": round(col.min(), 6),
            "q25": round(col.quantile(0.25), 6),
            "median": round(col.median(), 6),
            "q75": round(col.quantile(0.75), 6),
            "max": round(col.max(), 6),
        }

        # 偏度与峰度；使用 numpy 提高稳健性
        arr = col.to_numpy()
        if len(arr) > 2 and np.std(arr) > 0:
            stats["skew"] = round(float(np.mean(((arr - np.mean(arr)) / np.std(arr)) ** 3)), 4)
            stats["kurtosis"] = round(
                float(np.mean(((arr - np.mean(arr)) / np.std(arr)) ** 4) - 3), 4
            )
        else:
            stats["skew"] = 0.0
            stats["kurtosis"] = 0.0

        # 极端值数量
        if stats["std"] > 0:
            z_scores = np.abs((arr - np.mean(arr)) / np.std(arr))
            n_extreme = int(np.sum(z_scores > extreme_threshold))
            stats["n_extreme"] = n_extreme
            stats["pct_extreme"] = round(100 * n_extreme / len(arr), 4)
        else:
            stats["n_extreme"] = 0
            stats["pct_extreme"] = 0.0

        stats_list.append(stats)

    return pl.DataFrame(stats_list)


# %% [markdown]
# <a id="outlier-flags"></a>
#
# ### 异常值标记
#
# 检测违反取值域约束的记录，以及单根 K 线反转形成的尖峰异常。


# %%
def outlier_flags(
    df: pl.DataFrame,
    price_cols: list[str] | None = None,
    volume_col: str | None = "volume",
    return_col: str | None = None,
    max_return_threshold: float = 2.0,
    high_spike_ratio: float = 1.5,
    low_spike_ratio: float = 0.5,
) -> dict[str, Any]:
    """标记取值域违规和尖峰异常。

    参数：
        df：输入 DataFrame
        price_cols：用于检查取值域违规的价格字段
        volume_col：用于检查负值的成交量字段
        return_col：用于检查极端尖峰的收益率字段
        max_return_threshold：可接受的最大收益率，以前一价格的比例表示
        high_spike_ratio：K 线的 high 超过 close 的该倍数时，标记该记录
        low_spike_ratio：K 线的 low 低于 close 的该倍数时，标记该记录

    返回：
        包含异常值数量和示例的字典
    """
    results = {"n_rows": len(df), "flags": {}}

    # 检查负价格
    if price_cols:
        for col in price_cols:
            if col in df.columns:
                n_negative = (df[col] < 0).sum()
                n_zero = (df[col] == 0).sum()
                results["flags"][f"{col}_negative"] = n_negative
                results["flags"][f"{col}_zero"] = n_zero

    # 检查负成交量
    if volume_col and volume_col in df.columns:
        n_neg_vol = (df[volume_col] < 0).sum()
        results["flags"]["negative_volume"] = n_neg_vol

    # 检查不合理收益率
    if return_col and return_col in df.columns:
        impossible = df[return_col].abs() > max_return_threshold
        n_impossible = impossible.sum()
        results["flags"]["impossible_returns"] = n_impossible

        if n_impossible > 0:
            examples = df.filter(impossible).head(5)
            results["impossible_return_examples"] = examples.to_dicts()

    # 解析 high/low/close 字段名，以便也覆盖滚动复权面板（adj_*）：每根 K 线的 OHLC 字段共用一个复权因子，因此下方比率不受复权影响，同一阈值
    # 可用于原始和复权面板。
    def _resolve(*names: str) -> str | None:
        return next((n for n in names if n in df.columns), None)

    hi_col = _resolve("high", "adj_high")
    lo_col = _resolve("low", "adj_low")
    cl_col = _resolve("close", "adj_close")
    if hi_col and lo_col and cl_col:
        high_spike = df[hi_col] > df[cl_col] * high_spike_ratio
        low_spike = df[lo_col] < df[cl_col] * low_spike_ratio
        n_spikes = (high_spike | low_spike).sum()
        results["flags"]["price_spikes"] = n_spikes

    # 汇总全部异常标记
    results["total_flags"] = sum(results["flags"].values())
    results["passed"] = results["total_flags"] == 0

    return results


# %% [markdown]
# <a id="dataset-registry"></a>
#
# ## 数据集注册表
#
# 集中维护数据集名称、数据加载函数与元数据的映射关系。


# %%
def load_dataset_safely(loader_func, *args, **kwargs):
    """尝试加载数据集；不可用时输出说明并返回 None。"""
    try:
        return loader_func(*args, **kwargs)
    except Exception as e:
        error_type = type(e).__name__
        print(f"  WARNING: Could not load: {error_type}")
        return None


# 定义数据集注册表
DATASET_REGISTRY = {
    "etfs": {
        "loader": load_etfs,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "daily",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "100 ETFs from Yahoo Finance",
    },
    "us_equities": {
        "loader": load_us_equities,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "daily",
        "price_cols": ["open", "high", "low", "close", "adj_close"],
        "volume_col": "volume",
        "description": "3,199 US equities (1962-2018)",
    },
    "crypto_perps": {
        "loader": lambda: load_crypto_perps(frequency="8h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "8h",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "Crypto perpetuals from Binance",
    },
    "crypto_premium": {
        "loader": lambda: load_crypto_premium(frequency="8h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "8h",
        "price_cols": [
            "premium_index_open",
            "premium_index_high",
            "premium_index_low",
            "premium_index_close",
        ],
        "volume_col": None,
        "description": "Crypto premium index from Binance",
    },
    "cme_futures": {
        "loader": lambda: load_cme_futures(tenors=[0]),
        "time_col": "session_date",
        "symbol_col": "product",
        "freq": "daily",
# 诊断针对复权序列运行（下游使用的规范序列）；每行 OHLC 共用一个 cum_ratio，因此完整性检查不受复权影响。
        "price_cols": ["adj_open", "adj_high", "adj_low", "adj_close"],
        "volume_col": "volume",
        "description": "CME futures (front month)",
    },
    "fx_pairs": {
        "loader": lambda: load_fx_pairs(frequency="4h"),
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "4h",
        "price_cols": ["open", "high", "low", "close"],
        "volume_col": "volume",
        "description": "FX pairs from OANDA",
    },
    "firm_characteristics": {
        "loader": load_firm_characteristics,
        "time_col": "timestamp",
        "symbol_col": "symbol",
        "freq": "monthly",
        "price_cols": [],
        "volume_col": None,
        "description": "Chen-Pelger-Zhu firm characteristics",
    },
}

# %% [markdown]
# <a id="per-dataset-diagnostics"></a>
#
# ## 按数据集诊断
#
# 对每个可用数据集运行全部诊断，并保存结果供汇总面板使用。

# %%
diagnostic_results = {}


# %%
def ensure_symbol_alias(df: pl.DataFrame) -> pl.DataFrame:
    """必要时以 symbol 字段名暴露规范资产标识。"""
    if "asset" in df.columns and "symbol" not in df.columns:
        return df.with_columns(pl.col("asset").alias("symbol"))
    return df


# %%
def filter_from_start(df: pl.DataFrame, time_col: str, start_value: str) -> pl.DataFrame:
    """应用起始日期过滤，同时兼容时区和时间单位差异。"""
    start_date = datetime.fromisoformat(start_value).date()
    dtype = df.schema[time_col]
    if dtype == pl.Date:
        return df.filter(pl.col(time_col) >= pl.lit(start_date).cast(pl.Date))
    return df.filter(pl.col(time_col).dt.date() >= pl.lit(start_date).cast(pl.Date))


# %% [markdown]
# <a id="etf-universe"></a>
#
# ### ETF 股票池
#
# Yahoo Finance 数据覆盖 9 个资产类别的 100 只 ETF。主要需要关注：
# 公司行动和证券代码变更造成的复权伪影。

# %%
etfs = load_dataset_safely(DATASET_REGISTRY["etfs"]["loader"])

if etfs is not None:
    config = DATASET_REGISTRY["etfs"]
    tcol = config["time_col"]
    etfs = ensure_symbol_alias(etfs)
    etfs = filter_from_start(etfs, tcol, ETF_START_DATE)

    print(f"Loaded {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
    print(f"Date range: {etfs[tcol].min()} to {etfs[tcol].max()}")

# %%
if etfs is not None:
    # 索引完整性与重复记录
    idx_check = check_index_integrity(etfs, config["time_col"], config["symbol_col"])
    dupe_check = check_duplicates(
        etfs,
        key_cols=[config["time_col"], config["symbol_col"]],
        value_cols=config["price_cols"],
    )
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(
        f"Duplicates:      {'PASSED' if dupe_check['passed'] else 'FAILED'} "
        f"(exact: {dupe_check['exact_duplicates']}, key: {dupe_check['key_duplicates']})"
    )

# %%
if etfs is not None:
    # 覆盖率与异常值标记
    cov_report = coverage_report(
        etfs,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"] + [config["volume_col"]],
    )
    outliers = outlier_flags(
        etfs,
        price_cols=config["price_cols"],
        volume_col=config["volume_col"],
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")
    print(f"Outliers: {'PASSED' if outliers['passed'] else 'FLAGGED'}")
    for flag, count in outliers["flags"].items():
        if count > 0:
            print(f"  {flag}: {count}")

# %%
if etfs is not None:
    # 分布统计摘要
    dist_summary = distribution_summary(etfs, config["price_cols"][:3])
    display(dist_summary)

    diagnostic_results["etfs"] = {
        "index": idx_check,
        "duplicates": dupe_check,
        "coverage": cov_report,
        "outliers": outliers,
    }

# %% [markdown]
# ETF 数据通过索引完整性与重复记录检查，OHLCV 字段覆盖率接近完整。
# 异常值标记更可能来自 Yahoo Finance 的复权伪影，例如拆股比例被应用到历史 K 线，
# 而不是真实价格异常。

# %% [markdown]
# <a id="us-equities"></a>
#
# ### 美国股票
#
# 这是本次诊断中时间跨度最长的面板，也是唯一不受幸存者偏差影响的数据集。主要需要关注低价股、拆股和退市事件。加载的数据从
# `US_EQUITIES_START_DATE` 开始，而不是从供应商最早提供数据的年份开始。

# %%
us_equities = load_dataset_safely(DATASET_REGISTRY["us_equities"]["loader"])

if us_equities is not None:
    config = DATASET_REGISTRY["us_equities"]
    us_equities = ensure_symbol_alias(us_equities)
    us_equities = filter_from_start(us_equities, "timestamp", US_EQUITIES_START_DATE)

    print(f"Loaded {len(us_equities):,} rows, {us_equities['symbol'].n_unique()} symbols")
    print(f"Date range: {us_equities['timestamp'].min()} to {us_equities['timestamp'].max()}")

# %%
if us_equities is not None:
    # 索引完整性
    idx_check = check_index_integrity(us_equities, config["time_col"], config["symbol_col"])
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")

    # 重复与覆盖率检查（与其他面板使用同一套检查；这是规模最大的、也最需要完整检查的数据集）。
    dupe_check = check_duplicates(
        us_equities,
        key_cols=[config["time_col"], config["symbol_col"]],
        value_cols=config["price_cols"],
    )
    cov_report = coverage_report(
        us_equities,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"] + [config["volume_col"]],
    )
    print(
        f"Duplicates:      {'PASSED' if dupe_check['passed'] else 'FAILED'} "
        f"(exact: {dupe_check['exact_duplicates']}, key: {dupe_check['key_duplicates']})"
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")

    # 低价股与极端收益
    penny = us_equities.filter(pl.col("close") < 1)
    us_equities_ret = us_equities.sort(["symbol", "timestamp"]).with_columns(
        returns=pl.col("close").pct_change().over("symbol")
    )
    extreme_ret = us_equities_ret.filter(pl.col("returns").abs() > 1.0)
    print(
        f"Penny stocks (close < $1): {len(penny):,} rows ({100 * len(penny) / len(us_equities):.1f}%)"
    )
    print(f"Extreme returns (>100%):   {len(extreme_ret):,} rows")

# %% [markdown]
# <a id="a-one-sided-filter-and-the-column-that-shows-it"></a>
#
# ### 单边过滤条件，以及揭示这一点的字段
#
# 容易把“极端收益”直接理解成“公司行动”，然后不再追问。该数据集提供 `split_ratio` 字段，因此无需猜测；检查这个字段后，结论会反过来。
#
# 原始收益率的下界为 $-1$，因为价格不可能低于零。因此，看似对称的 $|r| > 1$ 过滤条件**只会筛出上涨**。反向拆股会提高价格，很容易越过
# 该阈值；正向拆股会降低价格，无论拆股比例多大，收益率都不会达到 $-1$，所以它从机制上就无法被该过滤条件捕捉，并非偶然漏掉。

# %%
if us_equities is not None:
    splits = us_equities_ret.filter(
        (pl.col("split_ratio") != 1) & pl.col("split_ratio").is_not_null()
    )
    forward = splits.filter(pl.col("split_ratio") > 1)
    reverse = splits.filter(pl.col("split_ratio") < 1)

    print(f"Rows flagged by |return| > 1.0:  {len(extreme_ret):,}")
    print(f"  smallest flagged return:      {extreme_ret['returns'].min():+.4f}")
    print(
        f"  that are a split day:         {splits.filter(pl.col('returns').abs() > 1.0).height:,}"
    )
    print(f"\nRows with split_ratio != 1:      {len(splits):,}")
    print(
        f"  forward splits (ratio > 1):   {len(forward):,}, "
        f"median same-day return {forward['returns'].median():+.4f}, "
        f"caught by the filter: {forward.filter(pl.col('returns').abs() > 1.0).height:,}"
    )
    print(
        f"  reverse splits (ratio < 1):   {len(reverse):,}, "
        f"median same-day return {reverse['returns'].median():+.4f}, "
        f"caught by the filter: {reverse.filter(pl.col('returns').abs() > 1.0).height:,}"
    )

# %% [markdown]
# 最小的异常收益率仍为正数，这一个数就说明了全部情况：没有任何一行因下跌而被标记。该过滤条件捕捉到了多数反向拆股，却几乎没有捕捉到
# 正向拆股，尽管这里的正向拆股大约是反向拆股的八倍。
#
# 因此，“极端收益意味着公司行动”是错误的推断方向。大多数被标记的行并非拆股，而绝大多数拆股也没有被标记。一般性的教训是：**如果数据集有
# 直接记录某事件的字段，就应从该字段检测事件，而不是通过其他指标的阈值推断**；此外，在假设规则是双边的之前，应先检查被设阈值指标的取值范围。

# %%
if us_equities is not None:
    # 异常值标记
    outliers = outlier_flags(
        us_equities,
        price_cols=["open", "high", "low", "close"],
        volume_col="volume",
    )
    print(f"Outliers: {'PASSED' if outliers['passed'] else 'FLAGGED'}")
    for flag, count in outliers["flags"].items():
        if count > 0:
            print(f"  {flag}: {count}")

    diagnostic_results["us_equities"] = {
        "index": idx_check,
        "duplicates": dupe_check,
        "coverage": cov_report,
        "outliers": outliers,
        "penny_stocks": len(penny),
        "extreme_returns": len(extreme_ret),
        "extreme_return_min": extreme_ret["returns"].min(),
    }

# %% [markdown]
# US Equities 是最需要主动清洗的数据集。应过滤低价股，避免微观结构噪声主导横截面模型；收益率阈值标记出的行则需要调查，而不是删除：上文已
# 说明它们并非表面看起来的公司行动。完整清洗流程见 `02_preprocessing_pipeline`。

# %% [markdown]
# <a id="coverage-heatmap-us-equities"></a>
#
# ### 覆盖率热力图：US Equities
#
# 可视化数据在时间和资产维度上的可用情况。着色单元表示该月有数据，白色表示缺失。**资产按首次出现月份从左到右排列**，这使模式清晰可见：若按
# 字母顺序排列，同一面板会像参差不齐的天际线，看不出明显结构，因为股票代码的拼写无法说明该资产何时上市。

# %%
if us_equities is not None:
    fig, matrix_for_summary = coverage_heatmap(
        us_equities,
        time_col="timestamp",
        symbol_col="symbol",
        value_col="close",
        title="US equities monthly coverage by asset, ordered by first month",
        max_symbols=50,
    )
    fig.update_layout(
        xaxis_title="Asset (sampled)",
        yaxis_title="Month",
    )
    show_plotly_with_alt(
        fig,
        alt=(
            "Monthly coverage grid for a sample of US equities, months running up the "
            "vertical axis and assets ordered left to right by the month each first "
            "traded. Filled cells mark months in which the asset has data. The boundary "
            "between filled and empty is a staircase rising to the right, so each column "
            "begins later than the one to its left. Notches along the top edge mark "
            "assets whose data stops before the panel ends. No row is empty across its "
            "full width."
        ),
    )

# %% [markdown]
# 从图中可以读出两点。向右上升的**阶梯**表示上市历史：每列从对应资产首次交易的月份开始；由于列按该月份排序，起始日期呈阶梯状而非散乱
# 分布。**顶部边缘断裂**表示退市：某列在当前时间之前就结束，说明资产已离开面板，但仍保留在数据中。这就是无幸存者偏差的含义，也因此资产池
# 必须按每个决策日期重建，而不能直接使用当前指数成分。
#
# 图中没有出现的内容同样重要，不过两种缺失中只有一种能由该图报告。图中**没有整行白色区域**：月份轴是根据面板自身范围建立的连续区间，
# 因此若某个月所有资产都没有交易，就会显示一整行空白；但图中没有这样的行——没有供应商中断或交易所停市被记录在这个面板中。
#
# 这些列无法回答另一个对应问题。symbol 轴由*出现在数据中的资产*组成，因此若某个资产始终缺失，它不会显示为白色列，而是根本不会成为一列。
# 因而，“没有资产完全缺失”不是这张图能够得出的结论；要检查这一点，需要一个独立定义的预期资产池来比较，而本 notebook 并没有该资产池。下方
# 单元只统计在这里能够统计的内容。
#
# 资产暂时没有数据、随后又重新出现的内部缺口确实存在，但很少见。缺失主要取决于各资产何时进入和离开面板，因此第 7.1 节讨论的策略应聚焦于
# 构建资产池，而不是填补缺失值。

# %%
# 量化热力图展示的内容，使上方解读可以核验
if us_equities is not None:
    _m = np.nan_to_num(matrix_for_summary.astype(float), nan=0.0)
    _interior = 0
    for _j in range(_m.shape[1]):
        _idx = np.flatnonzero(_m[:, _j] == 1)
        if len(_idx):
            _interior += int((_m[_idx[0] : _idx[-1] + 1, _j] == 0).sum())
    print(f"Sampled panel: {_m.shape[0]} months x {_m.shape[1]} assets")
    # 月份轴是连续区间，因此该计数确实可能大于零；symbol 轴是观察到的资产池，因此无法在此表示“某资产每个月都缺失”，也就不会故意把它报告为
    # 确定的零。
    print(f"  Months missing for every asset:       {int((_m.sum(axis=1) == 0).sum())}")
    print(
        f"  Assets listing after the first month: {int(sum(1 for j in range(_m.shape[1]) if _m[0, j] == 0))}"
    )
    print(
        f"  Assets ending before the last month:  {int(sum(1 for j in range(_m.shape[1]) if _m[-1, j] == 0))}"
    )
    print(f"  Interior gaps (absent, then back):    {_interior} cells")

# %% [markdown]
# <a id="crypto-perpetuals"></a>
#
# ### 加密永续合约
#
# 市场全年无休交易，资金费率每 8 小时结算一次。K 线应严格对齐
# UTC 00:00、08:00 和 16:00。

# %%
crypto_perps = load_dataset_safely(DATASET_REGISTRY["crypto_perps"]["loader"])

if crypto_perps is not None:
    config = DATASET_REGISTRY["crypto_perps"]
    crypto_perps = ensure_symbol_alias(crypto_perps)
    crypto_perps = filter_from_start(crypto_perps, "timestamp", CRYPTO_START_DATE)

    print(f"Loaded {len(crypto_perps):,} rows, {crypto_perps['symbol'].n_unique()} symbols")

    idx_check = check_index_integrity(crypto_perps, config["time_col"], config["symbol_col"])
    cov_report = coverage_report(
        crypto_perps,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"],
    )
    hours = crypto_perps["timestamp"].dt.hour()
    aligned = hours.is_in([0, 8, 16]).all()

    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")
    print(f"8-hour alignment: {'PASSED' if aligned else 'FAILED'}")

    diagnostic_results["crypto_perps"] = {
        "index": idx_check,
        "coverage": cov_report,
        "aligned_8h": aligned,
    }

# %% [markdown]
# <a id="crypto-premium-index"></a>
#
# ### 加密资产溢价指数
#
# 该溢价指数用于资金费率套利策略，频率与永续合约相同，均为 8 小时；
# 数值表示现货与期货之间的基差。

# %%
crypto_premium = load_dataset_safely(DATASET_REGISTRY["crypto_premium"]["loader"])

if crypto_premium is not None:
    config = DATASET_REGISTRY["crypto_premium"]
    crypto_premium = ensure_symbol_alias(crypto_premium)
    crypto_premium = filter_from_start(crypto_premium, "timestamp", CRYPTO_START_DATE)

    print(f"Loaded {len(crypto_premium):,} rows, {crypto_premium['symbol'].n_unique()} symbols")

    idx_check = check_index_integrity(crypto_premium, config["time_col"], config["symbol_col"])
    dist = distribution_summary(crypto_premium, config["price_cols"])
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    display(dist)

    diagnostic_results["crypto_premium"] = {"index": idx_check}

# %% [markdown]
# 两个 crypto 数据集均通过完整性检查。由于市场全年无休，不存在周末缺口；
# 但面板期间发生的退市事件，即币种被交易所移除，可能导致覆盖率突然下降。

# %% [markdown]
# <a id="cme-futures"></a>
#
# ### CME 期货
#
# 日频 K 线与交易时段对齐，并在不同合约月份之间保持换月连续性。

# %%
cme_futures = load_dataset_safely(DATASET_REGISTRY["cme_futures"]["loader"])

if cme_futures is not None:
    config = DATASET_REGISTRY["cme_futures"]
    cme_futures = filter_from_start(cme_futures, "session_date", CME_FUTURES_START_DATE)

    products = cme_futures["product"].unique().sort().to_list()
    print(f"Loaded {len(cme_futures):,} rows, {len(products)} products")
    print(f"Products: {', '.join(products)}")

    idx_check = check_index_integrity(cme_futures, config["time_col"], config["symbol_col"])
    cov_by_product = (
        cme_futures.group_by("product")
        .agg(
            pl.len().alias("n_rows"),
            pl.col("adj_close").is_null().sum().alias("n_null_close"),
        )
        .sort("product")
    )
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    display(cov_by_product)

    diagnostic_results["cme_futures"] = {"index": idx_check, "n_products": len(products)}

# %% [markdown]
# <a id="fx-pairs"></a>
#
# ### 外汇货币对
#
# 4 小时 K 线在周末出现缺口是正常情况：市场于周五 17:00 EST 收盘，并在周日 17:00 EST 重开。根据夏令时不同，重开时间对应 21:00 至
# 22:00 UTC，因此周日重开时刻及之后的 K 线属于正常市场数据，而非异常值。周六 K 线，以及周日较早时段的 K 线，才落在交易周之外，值得过滤。

# %%
fx_pairs = load_dataset_safely(DATASET_REGISTRY["fx_pairs"]["loader"])

if fx_pairs is not None:
    config = DATASET_REGISTRY["fx_pairs"]
    fx_pairs = ensure_symbol_alias(fx_pairs)
    fx_pairs = filter_from_start(fx_pairs, "timestamp", FX_START_DATE)

    print(f"Loaded {len(fx_pairs):,} rows, {fx_pairs['symbol'].n_unique()} pairs")

    idx_check = check_index_integrity(fx_pairs, config["time_col"], config["symbol_col"])
# Polars 的 dt.weekday() 遵循 ISO：周一=1、……、周六=6、周日=7。
    FX_REOPEN_HOUR_UTC = 21
    fx_pairs_with_weekday = fx_pairs.with_columns(
        weekday=pl.col("timestamp").dt.weekday(),
        hour=pl.col("timestamp").dt.hour(),
    )
    weekend_data = fx_pairs_with_weekday.filter(pl.col("weekday").is_in([6, 7]))
    reopen_bars = weekend_data.filter(
        (pl.col("weekday") == 7) & (pl.col("hour") >= FX_REOPEN_HOUR_UTC)
    )
    anomalous_weekend = weekend_data.filter(
        (pl.col("weekday") == 6) | (pl.col("hour") < FX_REOPEN_HOUR_UTC)
    )
    cov_report = coverage_report(
        fx_pairs,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"],
    )

    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(
        f"Weekend bars: {len(weekend_data)} "
        f"({len(reopen_bars)} Sunday reopen, expected; "
        f"{len(anomalous_weekend)} anomalous)"
    )
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")

    diagnostic_results["fx_pairs"] = {
        "index": idx_check,
        "coverage": cov_report,
        "weekend_data": len(weekend_data),
        "reopen_bars": len(reopen_bars),
        "anomalous_weekend": len(anomalous_weekend),
    }

# %% [markdown]
# FX 市场从周日 17:00 EST 重开后持续交易至周五收盘，因此周日 21:00 UTC 及之后的 K 线属于预期市场数据。周六 K 线和周日白天的 K 线不在
# 交易周内，才是真正需要过滤的异常值。

# %% [markdown]
# <a id="firm-characteristics"></a>
#
# ### 公司特征
#
# Chen-Pelger-Zhu 学术月度面板包含 46 个预先计算的特征（另有 `ret`、`timestamp` 和 `split` 指示列）。上游已经按论文的数据可用性规则筛选：
# 不符合规则的行会在发布面板前删除，因此各列本身较为完整；但与原始 CRSP–Compustat 连接结果相比，面板覆盖的*公司-月份*大幅减少。

# %%
firm_char = load_dataset_safely(DATASET_REGISTRY["firm_characteristics"]["loader"])

if firm_char is not None:
    config = DATASET_REGISTRY["firm_characteristics"]
    firm_char = filter_from_start(firm_char, "timestamp", FIRM_CHARACTERISTICS_START_DATE)

    n_dates = firm_char["timestamp"].n_unique()
    print(f"Loaded {len(firm_char):,} rows, {n_dates} months, {len(firm_char.columns)} columns")

    idx_check = check_index_integrity(firm_char, config["time_col"], config["symbol_col"])
    print(f"Index integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(f"  {idx_check['n_symbols']:,} firms, {idx_check['unique_pairs']:,} unique firm-months")

    # 切片前按字母顺序排列字段，保证结果可复现
    char_cols = sorted(c for c in firm_char.columns if c not in ["timestamp", "split", "ret"])[:10]
    cov_report = coverage_report(firm_char, config["time_col"], None, char_cols)
    print(f"Coverage (sample of 10 chars): {cov_report['overall_coverage_pct']}%")
    for col, stats in cov_report["worst_columns"][:5]:
        print(f"  {col}: {stats['pct_null']:.1f}% null")

    diagnostic_results["firm_characteristics"] = {
        "index": idx_check,
        "coverage": cov_report,
        "n_characteristics": len(char_cols),
    }

# %% [markdown]
# 抽样特征的列级覆盖完整，因为上游筛选只保留特征向量有效的公司-月份。该筛选的代价体现在行数上：许多小市值公司月份被完全排除。第 7.1 节
# 所说的“因已观察到的覆盖规则而缺失”正是这种情况。下游 notebook 不应尝试重建已删除的行，而应将该面板视为作者在数据源端应用其覆盖规则后的结果。

# %% [markdown]
# <a id="summary-dashboard"></a>
#
# ## 汇总面板
#
# 对全部数据集进行横向比较。


# %%
def rag_status(
    passed: bool | None, warning_threshold: float | None = None, value: float | None = None
) -> str:
    """将通过/失败结果转换为 RAG 状态。"""
    if passed is None:
        return "N/A"
    if passed:
        if warning_threshold is not None and value is not None and value < warning_threshold:
            return "WARN"
        return "OK"
    return "FAIL"


# %%
summary_rows = []

for name, results in diagnostic_results.items():
    row = {"Dataset": name}

    if "index" in results:
        row["Index"] = rag_status(results["index"]["passed"])
    else:
        row["Index"] = "N/A"

    if "duplicates" in results:
        row["Duplicates"] = rag_status(results["duplicates"]["passed"])
    else:
        row["Duplicates"] = "N/A"

    if "coverage" in results:
        cov_pct = results["coverage"]["overall_coverage_pct"]
        passed = cov_pct >= 95
        row["Coverage"] = f"{rag_status(passed, 99, cov_pct)} ({cov_pct}%)"
    else:
        row["Coverage"] = "N/A"

    if "outliers" in results:
        row["Outliers"] = rag_status(results["outliers"]["passed"])
    else:
        row["Outliers"] = "N/A"

    summary_rows.append(row)

summary_df = pl.DataFrame(summary_rows)
summary_df

# %% [markdown]
# 所有数据集均通过索引完整性检查。ETF、加密货币、期货和外汇等市场数据
# 覆盖率较高。Firm Characteristics 的抽样字段覆盖完整，但较少使用的特征会更稀疏。
# US Equities 存在价格尖峰等异常标记，`02_preprocessing_pipeline`
# 将通过取值域过滤和尖峰检测进行处理。

# %% [markdown]
# <a id="normality-testing"></a>
#
# ## 正态性检验
#
# **Jarque-Bera 检验**联合检验偏度和峰度是否符合正态分布。由于金融收益率通常具有厚尾和非对称分布，检验结果几乎总是拒绝正态性假设。

# %%
from ml4t.diagnostic.evaluation.distribution.tests import jarque_bera_test

quiet_ml4t_logging()

if "etfs" in diagnostic_results:
    etfs_returns = (
        etfs.sort(["symbol", "timestamp"])
        .with_columns(pl.col("close").pct_change().over("symbol").alias("returns"))
        .filter(pl.col("returns").is_not_null() & pl.col("returns").is_finite())
    )

    spy_returns = etfs_returns.filter(pl.col("symbol") == "SPY")["returns"].to_numpy()
    jb_result = jarque_bera_test(spy_returns)

    print("Jarque-Bera Normality Test (SPY Daily Returns)")
    print(f"  Statistic:       {jb_result.statistic:.1f}")
    print(f"  P-value:         {jb_result.p_value:.2e}")
    print(f"  Skewness:        {jb_result.skewness:.3f}")
    print(f"  Excess Kurtosis: {jb_result.excess_kurtosis:.3f}")
    print(f"  Normal:          {jb_result.is_normal}")

# %% [markdown]
# SPY 日收益率强烈拒绝正态性假设（$p \approx 0$），这主要由超额峰度（厚尾）导致。这说明对金融收益率而言，稳健缩放和缩尾处理比标准 z 分数
# 标准化更合适。缩尾处理的实践见 `02_preprocessing_pipeline`。

# %% [markdown]
# <a id="stationarity-quick-check"></a>
#
# ### 平稳性快速检查
#
# 价格水平通常非平稳并带有趋势，收益率则通常平稳。
# 因此，ML 特征和标签应优先使用收益率而不是价格水平。
# 第 9 章将正式介绍平稳性检验。

# %%
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from statsmodels.tools.sm_exceptions import InterpolationWarning

warnings.filterwarnings(
    "ignore",
    category=InterpolationWarning,
    module=r"ml4t\.diagnostic\.evaluation\.stationarity\.kpss_test",
)
quiet_ml4t_logging()

if "etfs" in diagnostic_results:
    spy_prices = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")["close"].to_numpy()

    price_stat = analyze_stationarity(spy_prices)
    return_stat = analyze_stationarity(spy_returns)

    print(f"SPY Prices  - Consensus: {price_stat.consensus}")
    print(f"SPY Returns - Consensus: {return_stat.consensus}")

# %% [markdown]
# 价格序列含单位根，而收益率序列不含。这正是通常向模型输入收益率（或差分）而非价格水平的依据。第 9 章将介绍正式的时间序列分析，包括 ADF、
# KPSS 和 Phillips-Perron 检验。
#
# KPSS 的 p 值来自查找表；若统计量落在表格范围之外，程序会返回最接近的表列边界，而不是插值得出的值。上方单元会对本模块屏蔽由此产生的
# `InterpolationWarning`：综合判定取决于统计量落在临界值的哪一侧，而非 p 值的小数点后第四位，因此这种截断不会改变此处读取的结论。

# %% [markdown]
# <a id="key-findings"></a>
#
# ## 关键发现
#
# 根据诊断结果，数据集可分为两组：
#
# **可直接使用**（无需结构性清洗）：
# - **ETFs**：OHLCV 字段覆盖完整；异常标记反映 Yahoo 的复权伪影。
# - **Crypto perpetuals and premium**：覆盖完整，时间戳按 8 小时周期对齐。
# - **CME futures**：所有产品的 K 线均与交易时段对齐，收盘价无空值。
# - **Firm Characteristics**：按设计具有完整的列级覆盖；下游模型继承源论文的覆盖规则。
#
# **需要主动预处理**（见 `02_preprocessing_pipeline`）：
# 1. **US Equities**：过滤低价股、处理极端收益，并复核价格尖峰。收益率阈值标记出的行都是*上涨*，因此公司行动应从 `split_ratio` 字段识别，
#    而不是根据收益率幅度推断；拆股分析见上文 **US Equities** 小节。
# 2. **FX Pairs**：几乎所有周末时间戳都是周日重开时刻或之后的 K 线，应保留在面板中。只有周六 K 线和周日白天的 K 线才是异常值；在第 7.2 节
#    现货与远期分析之前，应过滤这些记录。
#
# 上述两组有意只作定性描述。下方单元会根据保存的诊断结果计算具体数量，因此数值会随运行变化，而不会固化在文字中。

# %% tags=["results"]
us_diag = diagnostic_results.get("us_equities")
if us_diag is not None:
    penny_pct = 100 * us_diag["penny_stocks"] / us_diag["index"]["n_rows"]
    spike_bars = us_diag["outliers"]["flags"].get("price_spikes", 0)
    print("US equities")
    print(f"  rows below $1:              {us_diag['penny_stocks']:>10,}  ({penny_pct:.1f}%)")
    print(f"  rows with |return| > 1:     {us_diag['extreme_returns']:>10,}")
    print(f"  smallest such return:       {us_diag['extreme_return_min']:>+10.4f}")
    print(f"  price-spike bars:           {spike_bars:>10,}")

fx_diag = diagnostic_results.get("fx_pairs")
if fx_diag is not None:
    print("\nFX pairs")
    print(f"  weekend timestamps:         {fx_diag['weekend_data']:>10,}")
    print(f"  Sunday reopen, expected:    {fx_diag['reopen_bars']:>10,}")
    print(f"  Saturday or Sunday daytime: {fx_diag['anomalous_weekend']:>10,}")

# %% [markdown]
# 下一本 notebook 将应用这些清洗步骤，并展示如何在预处理时考虑拆股，以避免信息泄漏。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **索引完整性**至关重要：时间单调性和唯一性都必须通过检查，而且检查本身必须能够失败；若先排序再检查，任何输入都会返回 True。
# 2. **列覆盖不等于面板覆盖**：即使整行缺失，数据集仍可能显示各列完整，因为空值计数只能看到实际存在的行。
# 3. **取值域违规**（价格或成交量为负）表明存在数据质量问题。
# 4. **从记录事件的字段检测事件**：`split_ratio` 可直接识别拆股；而 `|return| > 1` 阈值本身是单边的，会漏掉几乎所有正向拆股。
# 5. **日历对齐**对外汇（周末）和加密货币（24/7）很重要。
#
# **下一步**：阅读 `02_preprocessing_pipeline`，学习数据清洗与考虑拆股的预处理。
# **正文**：第 7.1 节解释数据质量为什么会决定模型质量。
