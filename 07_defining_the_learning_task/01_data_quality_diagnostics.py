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
# # 数据质量诊断
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.1 节 - 数据预处理与编码
#
# ## 目的
#
# 本 notebook 对全部 ML4T 数据集执行一套**标准化诊断巡检**。
# 此处只评估、不清洗。输出结果相当于一份数据健康报告，用于判断哪些数据集
# 需要主动预处理，哪些数据集可以直接进入后续流程。
#
# ## 学习目标
#
# 1. 为金融面板数据构建可复用的诊断函数
# 2. 理解常见数据质量问题：缺失、重复、异常值和时间缺口
# 3. 识别会影响 ML pipeline 设计的数据集特性
# 4. 建立系统化的数据验证框架
#
# ## 对应正文
#
# 第 7.1 节强调：**数据质量决定模型质量**。本 notebook 在任何特征工程之前，
# 通过具体诊断把这一原则落实为可执行检查。
#
# ## 前置知识
#
# - 熟悉 7 个 ML4T 数据集及其 loader（`data` 模块）
# - 掌握 Polars 基础用法（`pl.DataFrame`、`group_by`、`with_columns`）
# - 无需先运行其他 notebook；本 notebook 是该流程的入口
#
# ## 数据契约
#
# - **输入**：由 data loader 提供的原始数据集（ETF、US Equities、Crypto 等）
# - **输出**：诊断报告和质量评估，不修改输入数据

# %%
"""数据质量诊断：巡检全部 ML4T 数据集。"""

from __future__ import annotations

import logging
import warnings
from datetime import datetime
from typing import Any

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

warnings.filterwarnings("ignore")
# 抑制 ml4t.diagnostic 中冗长的 INFO 日志，使输出单元聚焦于诊断结果。
logging.disable(logging.INFO)

# %%
# %% tags=["parameters"]
# 生产环境默认值
ETF_START_DATE = "2015-01-01"
US_EQUITIES_START_DATE = "1970-01-01"
CRYPTO_START_DATE = "2021-01-01T00:00:00+00:00"
CME_FUTURES_START_DATE = "2015-01-01"
FX_START_DATE = "2015-01-01T00:00:00+00:00"
FIRM_CHARACTERISTICS_START_DATE = "1990-01-01"


# %% [markdown]
# ## 1. 诊断函数库
#
# 以下函数设计为可跨数据集、跨章节**复用**，并采用统一接口：
# 输入 DataFrame，返回诊断结果。

# %% [markdown]
# ### 1.1 索引完整性检查
#
# 检查时间索引的数据类型、单调性和唯一性。
# 对面板数据，还要检查 `(date, symbol)` 组合是否唯一。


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
        # 面板数据：检查 `(date, symbol)` 组合是否唯一
        n_unique = df.select([time_col, symbol_col]).unique().height
        results["unique_pairs"] = n_unique
        results["checks"]["unique_date_symbol"] = n_unique == len(df)

        # 检查每个标的内部的时间单调性
        sorted_df = df.sort([symbol_col, time_col])
        mono_check = sorted_df.group_by(symbol_col).agg(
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
# ### 1.2 重复记录检测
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
        key_cols：定义唯一性的字段，例如 `['timestamp', 'symbol']`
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
# ### 1.3 覆盖率报告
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
# ### 1.4 覆盖率热力图
#
# 展示面板数据在时间与资产两个维度上的可得性。


# %%
def coverage_heatmap(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str = "symbol",
    value_col: str = "close",
    title: str = "Data Coverage Heatmap",
    max_symbols: int = 50,
) -> go.Figure:
    """绘制时间 × 资产覆盖率热力图。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列名称
        value_col：用于判断数据是否存在的字段
        title：图表标题
        max_symbols：最多展示的标的数量，避免图表过密

    返回：
        Plotly 图表对象
    """
    # 按月聚合，降低数据规模
    coverage_df = (
        df.with_columns(period=pl.col(time_col).dt.truncate("1mo"))
        .group_by(["period", symbol_col])
        .agg(has_data=(pl.col(value_col).is_not_null().sum() > 0).cast(pl.Int8))
    )

    # 转换为矩阵
    symbols = coverage_df[symbol_col].unique().sort().to_list()
    if len(symbols) > max_symbols:
        # 抽样展示标的，保证图表可读性
        symbols = symbols[:: len(symbols) // max_symbols][:max_symbols]
        coverage_df = coverage_df.filter(pl.col(symbol_col).is_in(symbols))

    pivot_df = coverage_df.pivot(
        values="has_data",
        index="period",
        on=symbol_col,
    ).sort("period")

    # 提取矩阵
    periods = pivot_df["period"].to_list()
    period_labels = [str(p)[:7] for p in periods]  # YYYY-MM 格式
    matrix = pivot_df.drop("period").to_numpy()

    # 绘制热力图
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=symbols,
            y=period_labels,
            colorscale=[[0, "#2166ac"], [1, "#f7f7f7"]],  # 蓝色表示缺失，白色表示有数据
            showscale=False,
            hovertemplate="Symbol: %{x}<br>Period: %{y}<br>Has data: %{z}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Symbol",
        yaxis_title="Period",
        height=max(400, len(periods) * 15),
        width=max(600, len(symbols) * 15),
    )

    return fig


# %% [markdown]
# ### 1.5 分布统计摘要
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
# ### 1.6 异常值标记
#
# 检测违反取值域约束的记录，以及单 bar 反转形成的尖峰异常。


# %%
def outlier_flags(
    df: pl.DataFrame,
    price_cols: list[str] | None = None,
    volume_col: str | None = "volume",
    return_col: str | None = None,
    max_return_threshold: float = 2.0,
) -> dict[str, Any]:
    """标记取值域违规和尖峰异常。

    参数：
        df：输入 DataFrame
        price_cols：需要检查取值域的价格字段
        volume_col：需要检查负值的成交量字段
        return_col：需要检查极端跳变的收益率字段
        max_return_threshold：合理收益率上限，例如 2.0 表示 200%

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

    # 尖峰检测：单 bar 反转
    # 尖峰指价格剧烈变动后立即反转，例如 OHLC 中 H > 2*C 或 L < C/2
    if all(c in df.columns for c in ["open", "high", "low", "close"]):
        # 检测最高价比收盘价高出 50% 以上的 bars
        high_spike = df["high"] > df["close"] * 1.5
        low_spike = df["low"] < df["close"] * 0.5
        n_spikes = (high_spike | low_spike).sum()
        results["flags"]["price_spikes"] = n_spikes

    # 汇总全部异常标记
    results["total_flags"] = sum(results["flags"].values())
    results["passed"] = results["total_flags"] == 0

    return results


# %% [markdown]
# ### 1.7 日历缺口检查
#
# 将实际交易日期与预期日历进行比较。


# %%
def calendar_gap_check(
    df: pl.DataFrame,
    time_col: str = "timestamp",
    symbol_col: str | None = "symbol",
    expected_freq: str = "1d",
    exclude_weekends: bool = True,
) -> dict[str, Any]:
    """检查时间序列中不符合预期的缺口。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列；提供时按标的分别检查缺口
        expected_freq：预期频率，如 `'1d'`、`'1h'`、`'8h'`
        exclude_weekends：为 True 时，将周末缺口视为正常，适用于日频数据

    返回：
        包含缺口分析结果的字典
    """
    results = {"expected_freq": expected_freq, "gaps": []}

    if symbol_col and symbol_col in df.columns:
        # 按标的分析缺口
        symbols = df[symbol_col].unique().to_list()
        gap_counts = []

        for sym in symbols[:20]:  # 为控制运行时间，最多检查 20 个标的
            sym_df = df.filter(pl.col(symbol_col) == sym).sort(time_col)
            gaps = _find_gaps(sym_df, time_col, expected_freq, exclude_weekends)
            gap_counts.append({"symbol": sym, "n_gaps": len(gaps)})

        results["gap_counts"] = gap_counts
        total_gaps = sum(g["n_gaps"] for g in gap_counts)
        results["total_gaps"] = total_gaps
    else:
        # 单条时间序列
        sorted_df = df.sort(time_col)
        gaps = _find_gaps(sorted_df, time_col, expected_freq, exclude_weekends)
        results["gaps"] = gaps[:10]  # 前 10 个缺口
        results["total_gaps"] = len(gaps)

    results["passed"] = results["total_gaps"] == 0

    return results


# %% [markdown]
# #### 缺口检测辅助函数
# 在已排序序列中识别相邻时间戳之间不符合预期的缺口。


# %%
def _find_gaps(
    df: pl.DataFrame,
    time_col: str,
    expected_freq: str,
    exclude_weekends: bool,
) -> list[dict]:
    """查找已排序时间序列中的缺口。"""
    gaps = []

    times = df[time_col].to_list()
    if len(times) < 2:
        return gaps

    # 解析预期频率
    freq_map = {"1d": 1, "1h": 1 / 24, "4h": 4 / 24, "8h": 8 / 24}
    expected_days = freq_map.get(expected_freq, 1)

    for i in range(1, len(times)):
        prev = times[i - 1]
        curr = times[i]

        if hasattr(prev, "timestamp"):
            delta_days = (curr - prev).total_seconds() / 86400
        else:
            delta_days = (curr - prev).days

        # 调整周末造成的间隔
        if exclude_weekends and expected_freq == "1d":
            if hasattr(prev, "weekday"):
                weekday = prev.weekday()
            else:
                weekday = prev.day_of_week().to_physical()
            if weekday == 4:  # 周五
                expected_days = 3
            else:
                expected_days = 1

        if delta_days > expected_days * 1.5:  # 允许 50% 容差
            gaps.append(
                {
                    "from": str(prev),
                    "to": str(curr),
                    "gap_days": round(delta_days, 2),
                }
            )

    return gaps


# %% [markdown]
# ## 2. 数据集注册表
#
# 集中维护数据集名称、loader 函数与元数据的映射关系。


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
        "price_cols": ["open", "high", "low", "close"],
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
        "symbol_col": None,
        "freq": "monthly",
        "price_cols": [],
        "volume_col": None,
        "description": "Chen-Pelger-Zhu firm characteristics",
    },
}

# %% [markdown]
# ## 3. 分数据集诊断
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
# ### 3.1 ETF 标的池
#
# Yahoo Finance 数据覆盖 9 个资产类别的 100 只 ETF。主要需要关注：
# 公司行动和 ticker 变更造成的复权伪影。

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
# 异常值标记更可能来自 Yahoo Finance 的复权伪影，例如拆股比例被应用到历史 bars，
# 而不是真实价格异常。

# %% [markdown]
# ### 3.2 美国股票
#
# 这是历史最长的数据集，包含 56 年且不受幸存者偏差影响的面板。
# 主要需要关注 penny stocks、股票拆分和退市事件。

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

    # Penny stocks 与极端收益率
    penny = us_equities.filter(pl.col("close") < 1)
    us_equities_ret = us_equities.sort(["symbol", "timestamp"]).with_columns(
        returns=pl.col("close").pct_change().over("symbol")
    )
    extreme_ret = us_equities_ret.filter(pl.col("returns").abs() > 1.0)
    print(
        f"Penny stocks (close < $1): {len(penny):,} rows ({100 * len(penny) / len(us_equities):.1f}%)"
    )
    print(f"Extreme returns (>100%):   {len(extreme_ret):,} rows")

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
        "outliers": outliers,
        "penny_stocks": len(penny),
        "extreme_returns": len(extreme_ret),
    }

# %% [markdown]
# US Equities 是最需要主动清洗的数据集。应过滤价格低于 1 美元的 penny stocks，
# 避免微观结构噪声主导横截面模型。日收益率超过 100% 的记录通常来自股票拆分
# 或数据错误，需要逐项调查。完整清洗流程见 `02_preprocessing_pipeline`。

# %% [markdown]
# ### US Equities 覆盖率热力图
#
# 在时间与资产两个维度展示数据可得性。边缘处的阶梯形态分别反映
# 新上市（左下）和退市（右上）。

# %%
if us_equities is not None:
    fig = coverage_heatmap(
        us_equities,
        time_col="timestamp",
        symbol_col="symbol",
        value_col="close",
        title="US Equities: Monthly Data Coverage",
        max_symbols=50,
    )
    fig.update_layout(
        xaxis_title="Asset (sampled)",
        yaxis_title="Month",
    )
    fig.show()

# %% [markdown]
# 对角线式覆盖形态体现该面板不受幸存者偏差影响：资产随上市进入数据集，
# 随退市退出。竖向缺失带对应交易所休市或数据供应商缺口。
# 这些覆盖形态为第 7.1 节讨论的缺失数据处理策略提供依据。

# %% [markdown]
# ### 3.3 加密货币永续合约
#
# 市场全年无休交易，funding 每 8 小时结算一次。Bars 应严格对齐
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
# ### 3.4 加密货币溢价指数
#
# 该 premium index 用于 funding 套利策略，频率与永续合约相同，均为 8 小时；
# 数值表示现货与期货之间的 basis。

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
# ### 3.5 CME 期货
#
# 日频 bars 与交易时段对齐，并在不同合约月份之间保持换月连续性。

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
            pl.col("close").is_null().sum().alias("n_null_close"),
        )
        .sort("product")
    )
    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    display(cov_by_product)

    diagnostic_results["cme_futures"] = {"index": idx_check, "n_products": len(products)}

# %% [markdown]
# ### 3.6 外汇货币对
#
# 4 小时 bars，周末缺口属于正常现象：市场在 EST 周五 17:00 收盘，
# 周日 17:00 重新开盘。

# %%
fx_pairs = load_dataset_safely(DATASET_REGISTRY["fx_pairs"]["loader"])

if fx_pairs is not None:
    config = DATASET_REGISTRY["fx_pairs"]
    fx_pairs = ensure_symbol_alias(fx_pairs)
    fx_pairs = filter_from_start(fx_pairs, "timestamp", FX_START_DATE)

    print(f"Loaded {len(fx_pairs):,} rows, {fx_pairs['symbol'].n_unique()} pairs")

    idx_check = check_index_integrity(fx_pairs, config["time_col"], config["symbol_col"])
    fx_pairs_with_weekday = fx_pairs.with_columns(weekday=pl.col("timestamp").dt.weekday())
    weekend_data = fx_pairs_with_weekday.filter(pl.col("weekday").is_in([5, 6]))
    cov_report = coverage_report(
        fx_pairs,
        config["time_col"],
        config["symbol_col"],
        config["price_cols"],
    )

    print(f"Index Integrity: {'PASSED' if idx_check['passed'] else 'FAILED'}")
    print(f"Weekend data points: {len(weekend_data)} (expected: 0 or near 0)")
    print(f"Coverage: {cov_report['overall_coverage_pct']}%")

    diagnostic_results["fx_pairs"] = {
        "index": idx_check,
        "coverage": cov_report,
        "weekend_data": len(weekend_data),
    }

# %% [markdown]
# FX 数据不应包含周末观测。周末数据通常意味着时区未对齐，
# 或来自流动性稀薄的节假日时段成交，应予过滤。

# %% [markdown]
# ### 3.7 公司特征
#
# Chen-Pelger-Zhu 学术月度面板包含 46 个预计算特征，以及 `ret`、`timestamp`
# 和 `split` 指示变量。覆盖规则已在上游处理：不符合原论文数据可得性规则的记录
# 会在面板发布前被剔除。因此字段本身较为稠密，但与原始 CRSP-Compustat
# 合并结果相比，*公司-月份*样本范围明显缩小。

# %%
firm_char = load_dataset_safely(DATASET_REGISTRY["firm_characteristics"]["loader"])

if firm_char is not None:
    config = DATASET_REGISTRY["firm_characteristics"]
    firm_char = filter_from_start(firm_char, "timestamp", FIRM_CHARACTERISTICS_START_DATE)

    n_dates = firm_char["timestamp"].n_unique()
    print(f"Loaded {len(firm_char):,} rows, {n_dates} months, {len(firm_char.columns)} columns")

    idx_check = {"passed": True, "note": "No symbol column (cross-sectional dataset)"}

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
# 抽样的 10 个特征在字段层面均达到 100% 覆盖率，因为上游过滤只保留特征向量
# 有效的公司-月份记录。代价体现在行数：大量小市值公司-月份样本被整体排除。
# 第 7.1 节所说的“因既定覆盖规则而缺失”正是这种情况。后续 notebooks
# 不应尝试重建已删除记录，而应把该面板视为原作者已在数据源端应用覆盖规则的结果。

# %% [markdown]
# ## 4. 汇总面板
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
# 所有数据集均通过索引完整性检查。ETF、crypto、futures 和 FX 等市场数据
# 覆盖率较高。Firm characteristics 的抽样字段覆盖完整，但较少使用的特征会更稀疏。
# US Equities 存在价格尖峰等异常标记，`02_preprocessing_pipeline`
# 将通过取值域过滤和尖峰检测进行处理。

# %% [markdown]
# ## 5. 正态性检验
#
# **Jarque-Bera test** 联合检验偏度和峰度是否符合正态分布。
# 由于金融收益通常具有厚尾和非对称特征，检验几乎总会拒绝正态性假设。

# %%
from ml4t.diagnostic.evaluation.distribution.tests import jarque_bera_test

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
# SPY 日收益率显著拒绝正态性（$p \approx 0$），主要原因是超额峰度，即厚尾。
# 因此，金融收益更适合使用 robust scaling 和 winsorization，
# 而不是标准 Z-score。Winsorization 实例见 `02_preprocessing_pipeline`。

# %% [markdown]
# ### 5.1 平稳性快速检查
#
# 价格水平通常非平稳并带有趋势，收益率则通常平稳。
# 因此，ML 特征和标签应优先使用收益率而不是价格水平。
# 第 9 章将正式介绍平稳性检验。

# %%
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity

if "etfs" in diagnostic_results:
    spy_prices = etfs.filter(pl.col("symbol") == "SPY").sort("timestamp")["close"].to_numpy()

    price_stat = analyze_stationarity(spy_prices)
    return_stat = analyze_stationarity(spy_returns)

    print(f"SPY Prices  - Consensus: {price_stat.consensus}")
    print(f"SPY Returns - Consensus: {return_stat.consensus}")

# %% [markdown]
# 检验结果符合预期：价格非平稳并存在单位根，收益率平稳。
# 这支持将收益率或差分而非水平值作为模型输入的标准做法。
# 第 9 章将介绍 ADF、KPSS 和 Phillips-Perron 等正式时间序列检验。

# %% [markdown]
# ## 6. 主要结论
#
# 根据诊断结果，数据集可分为两组：
#
# **可直接使用**（无需结构性清洗）：
# - **ETF**：OHLCV 覆盖完整；异常标记来自 Yahoo 复权伪影
# - **Crypto perpetuals 与 premium**：覆盖完整，时间戳按 8 小时对齐
# - **CME futures**：30 个品种的 bars 均与交易时段对齐，收盘价无空值
# - **Firm Characteristics**：字段覆盖按构造即为完整；后续模型继承原论文的覆盖规则
#
# **需要主动预处理**（见 `02_preprocessing_pipeline`）：
# 1. **US Equities**：过滤 penny stocks（1.4% 的记录低于 1 美元），处理极端收益
#    （837 条记录日涨跌超过 100%），并处理 2,739 个价格尖峰 bars
# 2. **FX Pairs**：第 7.2 节开展 spot-vs-forward 分析前，
#    需要过滤 57,178 个周末时间戳
#
# 下一个 notebook 将执行这些清洗步骤，并演示如何使用 split-aware preprocessing
# 防止信息泄漏。

# %% [markdown]
# ## 要点
#
# 1. **索引完整性**是基础要求：必须满足时间单调性和唯一性
# 2. **覆盖率因数据集而异**：firm characteristics 天然稀疏，OHLCV 则应完整
# 3. **违反取值域**，如负价格或负成交量，通常意味着数据质量问题
# 4. US equities 中的**极端收益**往往对应拆股、退市等公司行动
# 5. **日历对齐**对 FX 的周末处理和 crypto 的全年无休交易都很重要
#
# **下一步**：阅读 `02_preprocessing_pipeline`，学习数据清洗与 split-aware preprocessing。
# **正文**：第 7.1 节解释数据质量为什么会决定模型质量。
