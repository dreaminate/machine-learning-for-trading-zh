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
# <a id="preprocessing-pipeline"></a>
#
# # 预处理流水线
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
# 本 notebook 对需要清洗的数据集执行**实操式清洗**，并演示
# **考虑数据切分的预处理**机制。核心教学对象是用于防止前视偏差的
# `SplitAwarePreprocessor` 类。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 应用取值域过滤、尖峰检测和缩尾处理
# 2. 理解为什么预处理参数只能在训练数据上拟合
# 3. 实现可复用的 `SplitAwarePreprocessor` 类
# 4. 清洗 US Equities 和 ETF 数据集，并保留审计轨迹
# 5. 对不同频率的数据集执行跨数据集对齐
#
# <a id="book-reference"></a>
#
# ## 书籍参考
#
# 第 7.1 节强调：**预处理选择会影响模型有效性**。
# 使用全量数据拟合标准化器或编码器会引入前视偏差。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `01_data_quality_diagnostics`：该 notebook 建立基准覆盖率和异常值数量，为本 notebook 的各项清洗步骤提供依据。
# - 熟悉防止数据泄漏的数据切分（第 6 章 §6.3）。
# - 熟悉 Polars 表达式和 Jupytext percent 格式的 notebook。
#
# <a id="data-contract"></a>
#
# ## 数据契约
#
# - **输入**：由数据加载器提供的原始数据集
# - **输出**：内存中的清洗后 DataFrame，仅作教学演示，不持久化

# %%
"""预处理流水线：采用考虑数据切分的方式清洗数据集。"""

from __future__ import annotations

import pickle
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from IPython.display import display
from ml4t.engineer.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder

from data import (
    load_crypto_perps,
    load_crypto_premium,
    load_etfs,
    load_firm_characteristics,
    load_us_equities,
)
from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
# 生产环境默认值
SEED = 42
US_EQUITIES_START_DATE = "1970-01-01"
ETF_START_DATE = "2015-01-01"
CRYPTO_START_DATE = "2021-01-01T00:00:00+00:00"
FIRM_CHARACTERISTICS_START_DATE = "1990-01-01"

# %%
set_global_seeds(SEED)


# %%
def ensure_symbol_alias(df: pl.DataFrame) -> pl.DataFrame:
    """必要时以 symbol 字段名暴露规范资产标识。"""
    if "asset" in df.columns and "symbol" not in df.columns:
        return df.with_columns(pl.col("asset").alias("symbol"))
    return df


# %%
def filter_from_start(df: pl.DataFrame, time_col: str, start_value: str) -> pl.DataFrame:
    """应用起始日期过滤，同时兼容时区与时间单位差异。"""
    start_date = datetime.fromisoformat(start_value).date()
    dtype = df.schema[time_col]
    if dtype == pl.Date:
        return df.filter(pl.col(time_col) >= pl.lit(start_date).cast(pl.Date))
    return df.filter(pl.col(time_col).dt.date() >= pl.lit(start_date).cast(pl.Date))


# %% [markdown]
# <a id="preprocessing-utilities"></a>
#
# ## 预处理工具
#
# 以下函数封装常见数据清洗操作，可在其他场景复用。


# %% [markdown]
# <a id="remove-duplicates"></a>
#
# ### 删除重复记录
#
# 按可配置策略处理完全重复记录和近似重复记录。


# %%
def remove_duplicates(
    df: pl.DataFrame,
    key_cols: list[str],
    strategy: Literal["keep_first", "keep_last", "drop_all"] = "keep_last",
) -> tuple[pl.DataFrame, int]:
    """根据键字段删除重复记录。

    参数：
        df：输入 DataFrame
        key_cols：定义唯一性的字段
        strategy：重复记录处理方式
            - keep_first：保留首条记录
            - keep_last：保留末条记录
            - drop_all：删除全部重复记录

    返回：
        清洗后 DataFrame 与删除行数构成的元组
    """
    original_len = len(df)

    if strategy == "keep_first":
        result = df.unique(subset=key_cols, keep="first")
    elif strategy == "keep_last":
        result = df.unique(subset=key_cols, keep="last")
    else:  # drop_all
        # 统计出现次数，仅保留唯一记录
        counts = df.group_by(key_cols).len()
        unique_keys = counts.filter(pl.col("len") == 1).drop("len")
        result = df.join(unique_keys, on=key_cols, how="inner")

    n_removed = original_len - len(result)
    return result, n_removed


# %% [markdown]
# <a id="fill-expected-gaps"></a>
#
# ### 填补预期缺口
#
# 区分周末、休市日等预期缺口与异常缺口。


# %%
def fill_expected_gaps(
    df: pl.DataFrame,
    time_col: str,
    symbol_col: str | None,
    method: Literal["ffill", "interpolate", "flag_only"] = "flag_only",
    max_gap_days: int = 5,
) -> pl.DataFrame:
    """处理时间序列数据中的缺口。

    参数：
        df：输入 DataFrame
        time_col：时间列名称
        symbol_col：标的列；单资产数据传入 None
        method：缺口处理方式
            - ffill：前向填充
            - interpolate：线性插值
            - flag_only：只增加标记字段，不填充
        max_gap_days：允许填充的最大缺口天数；更长缺口只做标记

    返回：
        处理缺口后的 DataFrame
    """
    # 增加缺口标记字段
    if symbol_col and symbol_col in df.columns:
        result = df.sort([symbol_col, time_col]).with_columns(
            prev_date=pl.col(time_col).shift(1).over(symbol_col),
        )
    else:
        result = df.sort(time_col).with_columns(
            prev_date=pl.col(time_col).shift(1),
        )

    # 计算缺口天数
    result = result.with_columns(gap_days=(pl.col(time_col) - pl.col("prev_date")).dt.total_days())

    # 标记异常缺口；日频数据计入周末后，间隔大于 1 天时触发
    result = result.with_columns(
        is_gap=(pl.col("gap_days") > max_gap_days) & pl.col("prev_date").is_not_null()
    )

    # 删除临时字段
    result = result.drop(["prev_date", "gap_days"])

    return result


# %% [markdown]
# <a id="apply-domain-filters"></a>
#
# ### 应用取值域过滤
#
# 删除包含不合理取值的记录，例如负价格、零成交量等。


# %%
def apply_domain_filters(
    df: pl.DataFrame,
    rules: dict[str, Callable[[pl.Expr], pl.Expr]],
) -> tuple[pl.DataFrame, dict[str, int]]:
    """应用取值域验证规则并过滤无效记录。

    参数：
        df：输入 DataFrame
        rules：{rule_name: filter_expression} 字典；
               对需要保留的记录，表达式应返回 True

    返回：
        过滤后的 DataFrame 与各规则删除行数构成的元组

    示例：
        >>> rules = {
        ...     "positive_close": lambda c: pl.col("close") > 0,
        ...     "non_negative_volume": lambda c: pl.col("volume") >= 0,
        ... }
        >>> clean_df, removed = apply_domain_filters(df, rules)
    """
    removed_counts = {}
    result = df

    for rule_name, filter_fn in rules.items():
        pre_len = len(result)
        result = result.filter(filter_fn(None))
        removed_counts[rule_name] = pre_len - len(result)

    return result, removed_counts


# %% [markdown]
# <a id="spike-filter"></a>
#
# ### 尖峰过滤
#
# 检测并标记单根 K 线价格反转，这类记录可能是数据错误。


# %%
def spike_filter(
    df: pl.DataFrame,
    price_col: str = "close",
    threshold: float = 0.5,
    symbol_col: str | None = "symbol",
    time_col: str = "timestamp",
    action: Literal["flag", "remove", "replace"] = "flag",
) -> pl.DataFrame:
    """检测并处理价格尖峰，即单根 K 线反转。

    尖峰定义如下：
    - 收益率大于阈值，例如上涨 50%
    - 下一期收益率小于 -threshold/(1+threshold)，即价格反转

    参数：
        df：输入 DataFrame
        price_col：需要检查的价格字段
        threshold：判定为尖峰的最低收益率
        symbol_col：面板数据中的标的字段
        time_col：用于排序的时间字段
        action：尖峰处理方式
            - flag：增加 is_spike 字段
            - remove：删除尖峰记录
            - replace：使用插值结果替换尖峰值

    返回：
        处理尖峰后的 DataFrame
    """
    # 计算收益率
    if symbol_col and symbol_col in df.columns:
        result = df.sort([symbol_col, time_col]).with_columns(
            ret=pl.col(price_col).pct_change().over(symbol_col),
            ret_next=pl.col(price_col).pct_change().shift(-1).over(symbol_col),
        )
    else:
        result = df.sort(time_col).with_columns(
            ret=pl.col(price_col).pct_change(),
            ret_next=pl.col(price_col).pct_change().shift(-1),
        )

    # 检测剧烈变动后立即反转形成的尖峰
    reversion_threshold = -threshold / (1 + threshold)
    result = result.with_columns(
        is_spike=((pl.col("ret") > threshold) & (pl.col("ret_next") < reversion_threshold))
        | ((pl.col("ret") < -threshold / (1 + threshold)) & (pl.col("ret_next") > threshold))
    )

    if action == "remove":
        result = result.filter(~pl.col("is_spike"))
    elif action == "replace":
        # 使用前后两个价格的几何平均值替换
        if symbol_col and symbol_col in df.columns:
            result = result.with_columns(
                pl.when(pl.col("is_spike"))
                .then(
                    (
                        pl.col(price_col).shift(1).over(symbol_col)
                        * pl.col(price_col).shift(-1).over(symbol_col)
                    ).sqrt()
                )
                .otherwise(pl.col(price_col))
                .alias(price_col)
            )
        else:
            result = result.with_columns(
                pl.when(pl.col("is_spike"))
                .then((pl.col(price_col).shift(1) * pl.col(price_col).shift(-1)).sqrt())
                .otherwise(pl.col(price_col))
                .alias(price_col)
            )

    # 删除临时字段
    result = result.drop(["ret", "ret_next"])

    return result


# %% [markdown]
# <a id="winsorize-panel"></a>
#
# ### 面板缩尾处理
#
# 在保持面板结构的前提下，按分位数阈值截尾极端值。


# %%
def winsorize_panel(
    df: pl.DataFrame,
    fields: list[str],
    limits: tuple[float, float] = (0.01, 0.99),
    by_period: bool = True,
    period_col: str = "timestamp",
) -> pl.DataFrame:
    """按分位数边界对极端值执行缩尾处理。

    参数：
        df：输入 DataFrame
        fields：需要截尾的字段
        limits：(lower_percentile, upper_percentile) 边界
        by_period：为 True 时，按时间区间计算横截面边界
        period_col：横截面缩尾处理使用的分组字段

    返回：
        完成缩尾处理的 DataFrame
    """
    result = df

    for col_name in fields:
        if col_name not in df.columns:
            continue

        if by_period:
    # 按日期执行横截面缩尾处理
            bounds = df.group_by(period_col).agg(
                [
                    pl.col(col_name).quantile(limits[0]).alias("lower"),
                    pl.col(col_name).quantile(limits[1]).alias("upper"),
                ]
            )
            result = result.join(bounds, on=period_col, how="left")
            result = result.with_columns(
                pl.when(pl.col(col_name) < pl.col("lower"))
                .then(pl.col("lower"))
                .when(pl.col(col_name) > pl.col("upper"))
                .then(pl.col("upper"))
                .otherwise(pl.col(col_name))
                .alias(col_name)
            ).drop(["lower", "upper"])
        else:
    # 全局缩尾处理
            lower = df[col_name].quantile(limits[0])
            upper = df[col_name].quantile(limits[1])
            result = result.with_columns(pl.col(col_name).clip(lower, upper))

    return result


# %% [markdown]
# ## SplitAwarePreprocessor
#
# 这是本 notebook 的核心教学对象：预处理类**只在训练数据上学习参数**，
# 再将参数应用于验证集或测试集。
#
# 由此可防止以下环节产生前视偏差：
# - 缩放：均值和标准差只用训练集计算
# - 缺失值插补：中位数或众数只用训练集计算
# - 类别编码：词表只用训练集构建


# %%
@dataclass
class SplitAwarePreprocessor:
    """只在训练数据上拟合，以防止前视偏差的预处理器。

    核心原则：预处理使用的任何统计量，包括均值、标准差、中位数和
    编码器词表，都只能根据训练数据计算。

    示例：
        >>> preprocessor = SplitAwarePreprocessor(
        ...     scale_cols=["returns", "volume"],
        ...     winsorize_cols=["returns"],
        ... )
        >>> preprocessor.fit(train_df)
        >>> train_processed = preprocessor.transform(train_df)
        >>> test_processed = preprocessor.transform(test_df)
    """

    # 配置
    scale_cols: list[str] = field(default_factory=list)
    winsorize_cols: list[str] = field(default_factory=list)
    winsorize_limits: tuple[float, float] = (0.01, 0.99)
    impute_cols: list[str] = field(default_factory=list)
    impute_strategy: Literal["median", "mean", "zero"] = "median"
    rank_cols: list[str] = field(default_factory=list)

    # 学习得到的参数，由 fit 设置
    _fitted: bool = field(default=False, init=False)
    _scale_params: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _winsorize_params: dict[str, dict[str, float]] = field(default_factory=dict, init=False)
    _impute_params: dict[str, float] = field(default_factory=dict, init=False)

    def fit(self, train_df: pl.DataFrame) -> SplitAwarePreprocessor:
        """根据训练数据学习预处理参数。

        参数：
            train_df：训练 DataFrame

        返回：
            当前对象，便于链式调用
        """
        # 学习缩放参数
        for col in self.scale_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                self._scale_params[col] = {
                    "mean": float(col_data.mean()),
                    "std": float(col_data.std()),
                }

        # 学习缩尾边界
        for col in self.winsorize_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                self._winsorize_params[col] = {
                    "lower": float(col_data.quantile(self.winsorize_limits[0])),
                    "upper": float(col_data.quantile(self.winsorize_limits[1])),
                }

        # 学习缺失值插补所需的取值
        for col in self.impute_cols:
            if col in train_df.columns:
                col_data = train_df[col].drop_nulls()
                if self.impute_strategy == "median":
                    self._impute_params[col] = float(col_data.median())
                elif self.impute_strategy == "mean":
                    self._impute_params[col] = float(col_data.mean())
                else:
                    self._impute_params[col] = 0.0

        self._fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """将已学习的预处理参数应用于任意 DataFrame。

        参数：
            df：待转换的 DataFrame

        返回：
            转换后的 DataFrame
        """
        if not self._fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")

        result = df

        # 应用缺失值插补
        for col, fill_value in self._impute_params.items():
            if col in result.columns:
                result = result.with_columns(pl.col(col).fill_null(fill_value))

        # 应用缩尾处理
        for col, bounds in self._winsorize_params.items():
            if col in result.columns:
                result = result.with_columns(pl.col(col).clip(bounds["lower"], bounds["upper"]))

        # 应用缩放
        for col, params in self._scale_params.items():
            if col in result.columns and params["std"] > 0:
                result = result.with_columns(
                    ((pl.col(col) - params["mean"]) / params["std"]).alias(col)
                )

        # 应用横截面排序；该步骤无需拟合
        for col in self.rank_cols:
            if col in result.columns and "timestamp" in result.columns:
                result = result.with_columns(
                    pl.col(col).rank().over("timestamp").alias(f"{col}_rank")
                )

        return result

    def fit_transform(self, train_df: pl.DataFrame) -> pl.DataFrame:
        """在一个步骤内完成拟合与转换。"""
        return self.fit(train_df).transform(train_df)

    def save(self, path: Path) -> None:
        """将已拟合的预处理器保存到磁盘。"""
        if not self._fitted:
            raise ValueError("Cannot save unfitted preprocessor.")
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> SplitAwarePreprocessor:
        """从磁盘加载已拟合的预处理器。"""
        with open(path, "rb") as f:
            return pickle.load(f)


# %% [markdown]
# <a id="us-equities-deep-clean"></a>
#
# ## US Equities 深度清洗
#
# 这是本 notebook 中最复杂的数据集，每个清洗步骤都能去除一些数据。我们依次执行四步：低价股过滤、取值域校验、移除极端收益和尖峰检测。

# %%
us_equities = None
try:
    us_equities = ensure_symbol_alias(load_us_equities())
    us_equities = filter_from_start(us_equities, "timestamp", US_EQUITIES_START_DATE)
    print(f"Loaded {len(us_equities):,} rows, {us_equities['symbol'].n_unique()} symbols")
except Exception as e:
    print(f"Could not load US Equities: {type(e).__name__}")

# %% [markdown]
# <a id="step-1-remove-penny-stocks"></a>
#
# ### 步骤 1：删除低价股
#
# 价格低于 1 美元的股票会引入足以主导横截面模型的微观结构噪声，
# 因此应在流程早期过滤。

# %%
if us_equities is not None:
    original_rows = len(us_equities)
    cleaned = us_equities.filter(pl.col("close") >= 1.0)
    penny_removed = original_rows - len(cleaned)
    print(
        f"Penny stocks removed: {penny_removed:,} rows ({100 * penny_removed / original_rows:.1f}%)"
    )

# %% [markdown]
# <a id="step-2-domain-filters"></a>
#
# ### 步骤 2：取值域过滤
#
# 删除违反基本约束的记录，例如负价格、负成交量，以及 high < low 等
# OHLC 内部不一致情况。

# %%
if us_equities is not None:
    domain_rules = {
        "positive_prices": lambda _: (
            (pl.col("open") > 0)
            & (pl.col("high") > 0)
            & (pl.col("low") > 0)
            & (pl.col("close") > 0)
        ),
        "non_negative_volume": lambda _: pl.col("volume") >= 0,
        "ohlc_consistency": lambda _: (
            (pl.col("low") <= pl.col("open"))
            & (pl.col("low") <= pl.col("close"))
            & (pl.col("high") >= pl.col("open"))
            & (pl.col("high") >= pl.col("close"))
        ),
    }
    cleaned, removed_counts = apply_domain_filters(cleaned, domain_rules)
    for rule, count in removed_counts.items():
        if count > 0:
            print(f"{rule}: removed {count:,} rows")

# %% [markdown]
# <a id="step-3-implausibly-large-one-day-moves"></a>
#
# ### 步骤 3：处理极不合理的单日变动
#
# 原始收益率的下界为 $-1$，因此若对 $|r|$ 设置大于 1 的阈值，条件只会在上涨时触发。`01_data_quality_diagnostics` 在同一面板上展示了这一点：
# 该规则能捕捉多数反向拆股，却几乎捕捉不到正向拆股，而正向拆股在此处占绝大多数。
#
# 应分别看待两个方向，因为它们在这里并不对称。本步骤移除的多数行*确实*是拆股日——单元会直接根据 `split_ratio` 打印数量——因此该规则对
# 被移除事件的识别相当准确。但它无法检测拆股，因为会将价格除以某个系数的拆股永远无法越过阈值。无法用作检测器的过滤规则仍可能有用；此处
# 只是在拟合任何标准化器之前移除不合理的大幅上涨。对于任何不低于 1 的阈值，被移除的最小收益率都不可能为负；而这里的阈值远高于 1。

# %%
MAX_ABS_DAILY_RETURN = 2.0

if us_equities is not None:
    cleaned = cleaned.sort(["symbol", "timestamp"]).with_columns(
        returns=pl.col("close").pct_change().over("symbol")
    )
    extreme_returns = cleaned.filter(pl.col("returns").abs() > MAX_ABS_DAILY_RETURN)
    on_a_split_day = extreme_returns.filter(
        (pl.col("split_ratio") != 1) & pl.col("split_ratio").is_not_null()
    ).height
    smallest_removed = extreme_returns["returns"].min()
    print(f"Rows with |return| > {MAX_ABS_DAILY_RETURN}: {len(extreme_returns):,}")
    print(f"  that split_ratio records as a split: {on_a_split_day:,}")
    if smallest_removed is None:
        print("  smallest return removed:             none, the filter removed nothing")
    else:
        print(f"  smallest return removed:             {smallest_removed:+.4f}")
    cleaned = cleaned.filter(
        pl.col("returns").is_null() | (pl.col("returns").abs() <= MAX_ABS_DAILY_RETURN)
    )

# %% [markdown]
# <a id="step-4-spike-detection"></a>
#
# ### 步骤 4：尖峰检测
#
# 单根 K 线反转，即价格剧烈变动后立即回归，更可能是数据错误，
# 而不是真实价格变化。

# %%
if us_equities is not None:
    cleaned = spike_filter(cleaned, "close", threshold=0.5, action="flag")
    n_spikes = cleaned["is_spike"].sum()
    print(f"Flagged spikes: {n_spikes}")
    print(f"\nFinal: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    print(f"Retention: {100 * len(cleaned) / original_rows:.1f}%")
    us_equities_cleaned = cleaned

# %% [markdown]
# <a id="winsorization-effect"></a>
#
# ### 缩尾处理的影响
#
# 在保存结果前，先观察缩尾处理如何压缩收益分布尾部，
# 为第 7.1 节关于稳健缩放的讨论提供直观依据。

# %%
if us_equities is not None:
    raw_returns = us_equities_cleaned["returns"].drop_nulls().to_numpy()
    winsorized = winsorize_panel(
        us_equities_cleaned.filter(pl.col("returns").is_not_null()),
        fields=["returns"],
        limits=(0.01, 0.99),
        by_period=False,
    )["returns"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    bin_edges = np.linspace(-0.15, 0.15, 201)
    axes[0].hist(raw_returns, bins=bin_edges, alpha=0.8)
    axes[0].set_title("Raw Returns")
    axes[0].set_xlabel("Daily Return")
    axes[0].set_ylabel("Count")

    axes[1].hist(winsorized, bins=bin_edges, alpha=0.8)
    axes[1].set_title("Winsorized Returns (1st/99th)")
    axes[1].set_xlabel("Daily Return")

    fig.suptitle("US equities daily returns, raw and winsorized at the 1st/99th")
    show_with_alt(
        fig,
        alt=(
            "Two histograms of daily returns side by side on identical bins and a shared "
            "count axis, raw on the left and winsorized at the 1st and 99th percentiles "
            "on the right. Both are sharply peaked at zero with a very tall narrow spike "
            "exactly at zero. The left panel's thin tails run out to the edges of the "
            "range; in the right panel they stop, and a narrow spike stands at each "
            "clipping bound where that tail mass has been piled up. The central bulk is "
            "indistinguishable between the two."
        ),
    )

# %% [markdown]
# 分布主体保持不变，变化的是远端尾部；这些尾部并非通过丢弃样本来处理：缩尾会把超出第 1 或第 99 百分位的每一行重新赋为对应的分位数。因此，
# 左图中的细尾在右图中变成了边界处的窄峰。厚尾形状在边界*以内*保留，边界以外则消失，并由两个点质量取代。这正是该方法的权衡：基于截尾序列
# 拟合的标准化器不再受少数极端交易日牵引，但代价是序列无法再反映这些交易日究竟有多极端。
#
# 两个面板在零点处也都有一个高峰，对应收盘价完全没有变化的交易日。这是原始面板本身的特征，不是缩尾处理造成的。

# %% [markdown]
# <a id="cleaned-us-equities-summary"></a>
#
# ### US Equities 清洗结果摘要
#
# 该清洗流程仅用于教学演示；下游案例研究 notebook 会通过各自的数据加载器和特征工程执行清洗。

# %%
if us_equities is not None:
    save_cols = [
        c for c in us_equities_cleaned.columns if c not in ["returns", "is_spike", "is_gap"]
    ]
    cleaned = us_equities_cleaned.select(save_cols)
    print(f"Cleaned US Equities: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    print(f"Date range: {cleaned['timestamp'].min()} to {cleaned['timestamp'].max()}")


# %% [markdown]
# <a id="etf-universe-cleanup"></a>
#
# ## ETF Universe 清洗
#
# Yahoo Finance 数据有几类特定问题：拆股与分配造成的复权伪影、代码变更，以及偶发的数据缺口。

# %%
etfs = None
try:
    etfs = ensure_symbol_alias(load_etfs())
    if "timestamp" in etfs.columns:
        etfs = etfs.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
    etfs = filter_from_start(etfs, "timestamp", ETF_START_DATE)
    print(f"Loaded {len(etfs):,} rows, {etfs['symbol'].n_unique()} symbols")
except Exception as e:
    print(f"Could not load ETFs: {type(e).__name__}")

# %%
if etfs is not None:
    original_rows = len(etfs)

    # 检测与常见拆股比例相符的隔夜跳变
    etfs_sorted = etfs.sort(["symbol", "timestamp"]).with_columns(
        overnight_return=(pl.col("open") / pl.col("close").shift(1).over("symbol") - 1)
    )
    split_ratios = [0.5, 0.333, 0.25, 2.0, 3.0, 4.0]
    tolerance = 0.01
    potential_issues = etfs_sorted.filter(
        pl.any_horizontal(
            [(pl.col("overnight_return") - (ratio - 1)).abs() < tolerance for ratio in split_ratios]
        )
    )
    print(f"Adjustment artifacts: {len(potential_issues)} potential split-like jumps")

    # 取值域过滤
    domain_rules = {
        "positive_prices": lambda _: pl.col("close") > 0,
        "non_negative_volume": lambda _: pl.col("volume") >= 0,
    }
    etfs_cleaned, removed_counts = apply_domain_filters(etfs_sorted, domain_rules)
    for rule, count in removed_counts.items():
        if count > 0:
            print(f"{rule}: removed {count:,} rows")

    # 缺口检查
    etfs_cleaned = fill_expected_gaps(
        etfs_cleaned, "timestamp", "symbol", method="flag_only", max_gap_days=5
    )
    n_gaps = etfs_cleaned["is_gap"].sum()
    print(f"Unexpected gaps (>5 days): {n_gaps}")
    print(
        f"Final: {len(etfs_cleaned):,} rows ({100 * len(etfs_cleaned) / original_rows:.1f}% retained)"
    )

    etfs_cleaned = etfs_cleaned.drop(["overnight_return"])

# %%
if etfs is not None:
    save_cols = [c for c in etfs_cleaned.columns if c not in ["is_gap"]]
    cleaned = etfs_cleaned.select(save_cols)
    print(f"Cleaned ETFs: {len(cleaned):,} rows, {cleaned['symbol'].n_unique()} symbols")
    print(f"Date range: {cleaned['timestamp'].min()} to {cleaned['timestamp'].max()}")

# %% [markdown]
# ETF 数据清洗比 US Equities 更轻量，因为资产池已筛选为 100 只流动性较好的 ETF。
# 主要问题是 Yahoo Finance 复权伪影，以及休市日或代码变更前后的偶发缺口。


# %% [markdown]
# <a id="cross-dataset-alignment-demo"></a>
#
# ## 跨数据集对齐示例
#
# 合并不同频率的数据集时，例如日频股票与月频特征，或 8 小时加密货币 K 线，必须保持时点正确性。


# %% [markdown]
# <a id="crypto-spot-and-perps-alignment"></a>
#
# ### 加密货币现货与永续合约对齐
#
# 对齐 8 小时 K 线以计算基差：溢价指数反映现货与永续期货之间的资金费率差。

# %%
crypto_perps = None
crypto_premium = None

try:
    crypto_perps = ensure_symbol_alias(load_crypto_perps(frequency="8h"))
    crypto_premium = ensure_symbol_alias(load_crypto_premium(frequency="8h"))
    crypto_perps = filter_from_start(crypto_perps, "timestamp", CRYPTO_START_DATE)
    crypto_premium = filter_from_start(crypto_premium, "timestamp", CRYPTO_START_DATE)
    print(f"Perps: {len(crypto_perps):,} rows | Premium: {len(crypto_premium):,} rows")
except Exception as e:
    print(f"Could not load crypto data: {type(e).__name__}")

# %%
if crypto_perps is not None and crypto_premium is not None:
    aligned = crypto_perps.join(
        crypto_premium.select(
            ["timestamp", "symbol", pl.col("premium_index_close").alias("premium")]
        ),
        on=["timestamp", "symbol"],
        how="inner",
    )
    aligned = aligned.with_columns(basis=pl.col("premium") * 100)

    print(f"Aligned: {len(aligned):,} rows, {aligned['symbol'].n_unique()} symbols")
    display(aligned.select("basis").describe())

# %% [markdown]
# 内连接只保留两个数据集均有观测的时间戳。basis 使用 premium × 100，将原始溢价指数转换为百分点，便于阅读。

# %% [markdown]
# <a id="equity-and-firm-characteristics-as-of-join"></a>
#
# ### 股票与公司特征的时点连接
#
# 月频特征必须按照信息可得时点合并到日频价格：
# 每条日频观测只能取得当时最新的月度快照。

# %%
firm_char = None
try:
    firm_char = load_firm_characteristics()
    firm_char = firm_char.filter(
        pl.col("timestamp") >= datetime.fromisoformat(FIRM_CHARACTERISTICS_START_DATE)
    )
    print(f"Firm chars: {len(firm_char):,} rows, {len(firm_char.columns)} columns")
except Exception as e:
    print(f"Could not load firm characteristics: {type(e).__name__}")

# %%
if firm_char is not None:
    char_cols = sorted(c for c in firm_char.columns if c not in ["timestamp", "split", "ret"])[:5]
    split_counts = firm_char.group_by("split").agg(pl.len().alias("n_obs")).sort("split")
    display(split_counts)
    print(f"Sample characteristics: {char_cols}")
    print(f"Date range: {firm_char['timestamp'].min()} to {firm_char['timestamp'].max()}")

# %% [markdown]
# 月频特征的时点连接方式如下：
#
# ```python
# daily_df.with_columns(month=pl.col('timestamp').dt.truncate('1mo'))
# daily_df.join(monthly_chars, left_on=['permno', 'month'], right_on=['permno', 'timestamp'])
# ```
#
# 这样可以确保每条日频观测只使用当时可得的信息，
# 防止未来发布的特征更新造成前视偏差。


# %% [markdown]
# <a id="categorical-encoding-demo"></a>
#
# ## 类别编码示例
#
# 第 7.1 节讨论独热编码、序数编码和哈希编码等类别编码方法。
# 核心约束是：**编码器只能在训练数据上拟合**，并应妥善处理测试集中
# 未出现过的类别。

# %%
# 创建含类别字段的样本数据；开头已统一设置 NumPy 随机数生成器的种子
n_samples = 500
sectors = ["Technology", "Finance", "Healthcare", "Energy", "Consumer"]
train_sectors = np.random.choice(sectors, size=n_samples)
test_sectors = np.random.choice(sectors + ["Utilities"], size=100)  # 未见类别

cat_train = pl.DataFrame({"sector": train_sectors, "returns": np.random.randn(n_samples) * 0.02})
cat_test = pl.DataFrame({"sector": test_sectors, "returns": np.random.randn(100) * 0.02})

print(f"Train sectors: {sorted(str(s) for s in set(train_sectors))}")
print(f"Test sectors:  {sorted(str(s) for s in set(test_sectors))}")

# %%
# 只在训练数据上拟合编码器
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoder.fit(cat_train.select("sector").to_pandas())

# 转换两个数据切分
train_encoded = encoder.transform(cat_train.select("sector").to_pandas())
test_encoded = encoder.transform(cat_test.select("sector").to_pandas())

print(f"Encoded columns: {encoder.get_feature_names_out().tolist()}")
print(f"Train shape: {train_encoded.shape}")
print(f"Test shape:  {test_encoded.shape}")

# %%
# 演示如何处理训练数据中未出现的 Utilities 类别
utilities_mask = cat_test["sector"] == "Utilities"
n_utilities = utilities_mask.sum()
utilities_encoded = test_encoded[utilities_mask.to_numpy()]
print(f"\nUnseen 'Utilities' rows: {n_utilities}")
print(f"Encoding (all zeros): {utilities_encoded[0] if n_utilities > 0 else 'N/A'}")

# %% [markdown]
# `handle_unknown="ignore"` 会把未知类别映射为全零向量。对考虑数据切分的编码
# 而言，这是正确行为：模型会把训练时未见类别表示为中性向量，
# 而不是报错或在无提示情况下错误编码。


# %% [markdown]
# <a id="split-aware-preprocessing-demo"></a>
#
# ## 考虑数据切分的预处理示例
#
# 核心原则是：**预处理参数只能从训练数据中学习**。
# 在全量数据上拟合，会把未来信息泄漏到训练数据的表示中。


# %% [markdown]
# <a id="correct-approach-fit-on-train-only"></a>
#
# ### 正确做法：只在训练集上拟合

# %%
n_train, n_test = 1000, 200

sample_data = pl.DataFrame(
    {
        "timestamp": pl.date_range(datetime(2020, 1, 1), datetime(2023, 12, 31), eager=True)[
            : n_train + n_test
        ],
        "returns": np.random.randn(n_train + n_test) * 0.02,
        "volume": np.random.exponential(1e6, n_train + n_test),
    }
)

# 加入依赖市场状态的极端值；将 3 月设为高波动期
sample_data = sample_data.with_columns(
    returns=pl.when(pl.col("timestamp").dt.month() == 3)
    .then(pl.col("returns") * 3)
    .otherwise(pl.col("returns"))
)

train_df = sample_data.head(n_train)
test_df = sample_data.tail(n_test)
print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

# %%
preprocessor = SplitAwarePreprocessor(
    scale_cols=["returns"],
    winsorize_cols=["returns"],
    winsorize_limits=(0.01, 0.99),
)
preprocessor.fit(train_df)

train_processed = preprocessor.transform(train_df)
test_processed = preprocessor.transform(test_df)

print("Learned from training data:")
print(f"  Mean: {preprocessor._scale_params['returns']['mean']:.6f}")
print(f"  Std:  {preprocessor._scale_params['returns']['std']:.6f}")
print(
    f"  Winsorize: [{preprocessor._winsorize_params['returns']['lower']:.4f}, "
    f"{preprocessor._winsorize_params['returns']['upper']:.4f}]"
)
print(
    f"\nTrain processed: mean={train_processed['returns'].mean():.4f}, "
    f"std={train_processed['returns'].std():.4f}"
)
print(
    f"Test processed:  mean={test_processed['returns'].mean():.4f}, "
    f"std={test_processed['returns'].std():.4f}"
)

# %% [markdown]
# 测试集的均值和标准差不等于 0 和 1，是因为标准化器使用训练期参数。
# 这是正确行为：测试集代表尚未观察到的未来数据，其统计特征可能不同。


# %% [markdown]
# <a id="wrong-approach-fit-on-full-data-leakage-demo"></a>
#
# ### 错误做法：在全量数据上拟合（泄漏示例）
#
# 如果把测试集也包含在内、用全量数据拟合，会发生什么？下方预处理器与正确做法的配置完全相同：缩尾阈值相同，缩放字段相同。因此两者唯一
# 的差别是拟合数据，比较结果也只能反映这一处数据泄漏的影响。

# %%
full_data = pl.concat([train_df, test_df])
leaky_preprocessor = SplitAwarePreprocessor(
    scale_cols=["returns"],
    winsorize_cols=["returns"],
    winsorize_limits=(0.01, 0.99),
)
leaky_preprocessor.fit(full_data)  # 缺陷：包含未来数据！

correct_mean = preprocessor._scale_params["returns"]["mean"]
leaky_mean = leaky_preprocessor._scale_params["returns"]["mean"]
correct_std = preprocessor._scale_params["returns"]["std"]
leaky_std = leaky_preprocessor._scale_params["returns"]["std"]

print(
    f"Correct mean: {correct_mean:.6f} | Leaky mean: {leaky_mean:.6f} | Diff: {abs(correct_mean - leaky_mean):.6f}"
)
print(
    f"Correct std:  {correct_std:.6f} | Leaky std:  {leaky_std:.6f} | Diff: {abs(correct_std - leaky_std):.6f}"
)

# 使用发生泄漏的参数转换测试集，以便比较
leaky_test_processed = leaky_preprocessor.transform(test_df)

# %% [markdown]
# 在该合成示例中，参数差异看起来很小。但当特征达到几十个、测试观测达到数千条时，
# 未来信息泄漏的累积影响可能显著抬高表观表现。更根本的问题是，
# 这种做法破坏了赋予评估以意义的训练集/测试集边界。

# %% [markdown]
# <a id="leakage-comparison-figure"></a>
#
# ### 泄漏对比图
#
# 可视化两种缩放方法产生的不同测试集分布。两个面板共用相同的分箱和坐标轴，因此二者之间唯一可能不同的是拟合数据，而不是分箱方式。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True, sharey=True)

correct_vals = test_processed["returns"].to_numpy()
leaky_vals = leaky_test_processed["returns"].to_numpy()

bin_edges = np.linspace(
    min(correct_vals.min(), leaky_vals.min()),
    max(correct_vals.max(), leaky_vals.max()),
    51,
)

axes[0].hist(correct_vals, bins=bin_edges, alpha=0.8)
axes[0].axvline(
    correct_vals.mean(),
    color="C1",
    linestyle="--",
    linewidth=2,
    label=f"Mean={correct_vals.mean():.3f}",
)
axes[0].set_title("Correct: Train-Only Fit")
axes[0].set_xlabel("Scaled Return")
axes[0].set_ylabel("Count")
axes[0].legend()

axes[1].hist(leaky_vals, bins=bin_edges, alpha=0.8)
axes[1].axvline(
    leaky_vals.mean(),
    color="C1",
    linestyle="--",
    linewidth=2,
    label=f"Mean={leaky_vals.mean():.3f}",
)
axes[1].set_title("Leaky: Full-Data Fit")
axes[1].set_xlabel("Scaled Return")
axes[1].legend()

fig.suptitle("Scaled test returns under a train-only and a full-data scaler fit")
show_with_alt(
    fig,
    alt=(
        "Two histograms of the scaled test returns on identical bins and shared axes, the "
        "train-only fit on the left and the full-data fit on the right, each with a dashed "
        "vertical line at its own mean and that mean in the legend. The two distributions "
        "have the same overall spread and the two mean lines both sit just above zero, "
        "close enough that the shift is visible only by reading the legend."
    ),
)

# %% [markdown]
# 其他条件保持一致（两个面板都经过缩尾处理，分箱和坐标轴完全相同），均值线的小幅偏移就是泄漏的直接表现：用未来数据拟合缩放参数会推动
# 测试集分布发生偏移。此处效应不大，但在实际应用中，特征很多时，这种系统性偏差会累积，并可能显著抬高 Sharpe 比率和 IC 估计。


# %% [markdown]
# <a id="walk-forward-refit-demo"></a>
#
# ### 滚动前推重新拟合示例
#
# 在第 6 章介绍的滚动前推评估中，预处理器必须在**每一折边界重新拟合**，
# 且只能使用截至该时点可得的数据。随着数据分布演化，参数也会随时间漂移。

# %%
# 简单的三折滚动前推循环
fold_size = len(sample_data) // 4
folds = [
    (sample_data[:fold_size], sample_data[fold_size : 2 * fold_size]),
    (sample_data[: 2 * fold_size], sample_data[2 * fold_size : 3 * fold_size]),
    (sample_data[: 3 * fold_size], sample_data[3 * fold_size :]),
]

fold_rows = []
for i, (fold_train, fold_test) in enumerate(folds, 1):
    fold_pp = SplitAwarePreprocessor(
        scale_cols=["returns"],
        winsorize_cols=["returns"],
        winsorize_limits=(0.01, 0.99),
    )
    fold_pp.fit(fold_train)
    params = fold_pp._scale_params["returns"]
    wparams = fold_pp._winsorize_params["returns"]
    fold_rows.append(
        {
            "fold": i,
            "n_train": len(fold_train),
            "n_test": len(fold_test),
            "mean": round(params["mean"], 6),
            "std": round(params["std"], 6),
            "winsor_lo": round(wparams["lower"], 4),
            "winsor_hi": round(wparams["upper"], 4),
        }
    )

fold_summary = pl.DataFrame(fold_rows)
fold_summary

# %% [markdown]
# 随着扩展训练窗口纳入新的时期，各折的参数会发生变化。由于合成数据按构造平稳，此处变化较小；在真实市场中，市场状态切换会令均值、方差和
# 尾部边界出现更大波动。滚动前推协议确保每个测试折只使用此前数据估计的参数，因此无论漂移幅度大小，都能正确处理。


# %% [markdown]
# <a id="preprocessor-serialization-demo"></a>
#
# ### 预处理器序列化示例
#
# 演示保存与加载的往返过程。为简化示例，此处使用 `pickle`；
# 生产系统应优先使用 `ml4t-engineer` 的序列化实现。

# %%
with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp:
    preprocessor.save(tmp.name)
    loaded_preprocessor = SplitAwarePreprocessor.load(tmp.name)
    print(f"Round-trip OK: fitted={loaded_preprocessor._fitted}")
    print(f"  Scale params: {loaded_preprocessor._scale_params}")


# %% [markdown]
# <a id="production-alternative-ml4t-engineer"></a>
#
# ### 生产环境替代方案：ml4t-engineer
#
# 上述手工实现的 `SplitAwarePreprocessor` 用于讲解原理。
# 实际应用应使用经过测试的库版本；它保持与数据切分一致的语义，
# 并提供更好的性能和序列化支持。

# %%
# 将不做缩尾处理、仅执行缩放的手工实现与库版本比较
manual_scale_only = SplitAwarePreprocessor(scale_cols=["returns"])
manual_scale_only.fit(train_df)
manual_test_scaled = manual_scale_only.transform(test_df)

lib_scaler = StandardScaler(columns=["returns"])
train_lib = lib_scaler.fit_transform(train_df)
test_lib = lib_scaler.transform(test_df)

print(
    f"Library scaler (train): mean={train_lib['returns'].mean():.4f}, std={train_lib['returns'].std():.4f}"
)
print(
    f"Library scaler (test):  mean={test_lib['returns'].mean():.4f}, std={test_lib['returns'].std():.4f}"
)

manual_test_mean = manual_test_scaled["returns"].mean()
lib_test_mean = test_lib["returns"].mean()
print(f"\nManual vs library difference: {abs(manual_test_mean - lib_test_mean):.6f}")

# %% [markdown]
# 不做缩尾处理的手工标准化器与库实现的结果一致。
# 细微差异来自标准差计算的实现细节，即样本标准差与总体标准差的区别。

# %% [markdown]
# <a id="final-verification"></a>
#
# ## 最终验证
#
# 对内存中的清洗结果进行快速质量检查，不持久化数据。

# %%
for name, df in [("US Equities", us_equities_cleaned), ("ETFs", etfs_cleaned)]:
    if df is not None:
        null_close = df["close"].is_null().sum()
        neg_close = (df["close"] < 0).sum()
        print(
            f"{name}: {len(df):,} rows, {df['symbol'].n_unique()} symbols, "
            f"null_close={null_close}, neg_close={neg_close}"
        )

# %% [markdown]
# 两个已清洗的数据集均通过基本质量检查，不再有空价格或负价格。本 notebook 展示清洗方法；下游案例研究 notebook 会通过各自的数据加载器执行清洗。


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **预处理必须遵循数据切分边界**：只能用训练数据拟合参数。
# 2. **取值域过滤能发现明显错误**：例如负价格和不可能的 OHLC 关系。
# 3. **尖峰检测能识别数据伪影**：单根 K 线反转往往意味着错误。
# 4. **缩尾处理可控制异常值**：但上下界必须由训练数据确定。
# 5. **类别编码**必须能处理测试时未见的类别。
# 6. **滚动前推重新拟合**能够捕捉不同市场状态下的参数漂移。
# 7. **跨数据集对齐需谨慎**：对不同频率的数据使用时点连接。
#
# **下一步**：阅读 `05_signal_evaluation`，学习基于 IC 的信号质量评估。
# **正文**：第 7.1 节解释预处理选择为什么会影响模型有效性。
