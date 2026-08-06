# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# # 文本特征信号评估
#
# **第 10 章：文本特征工程**
# **对应小节**：实务流程与 Alpha 因子设计见第 10.5 节
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
# 本 notebook 使用标准因子诊断方法，评估
# [`07_news_return_signals`](07_news_return_signals.ipynb) 生成的**文本 Alpha 信号**：
# - 日频截面信息系数，即 Spearman 秩相关
# - 用于衡量稳健性的 ICIR 与 t-stat
# - 五分位与多空（Q5-Q1）价差分析
#
# ## 数据契约
# - **输入**：notebook 07 生成的 `output/fnspid/news_features.parquet`
#   - 包含已对齐的未来收益率：fwd_ret_1d、fwd_ret_5d、fwd_ret_20d
#   - 无需额外价格数据，也无需重新计算标签
# - **输出**：`output/text_evaluation/text_signal_summary.parquet`
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - 使用标准因子分析评估 NLP Alpha 信号
# - 计算文本信号的日频 IC、ICIR 与 t-stat
# - 分析五分位价差与多空收益
# - 判断文本因子的预测能力
#
# ## 前置内容
# - 本章第 10.5 节：Alpha 因子评估，包括 IC、ICIR 与五分位价差
# - `07_news_return_signals.py` 生成的 `news_features.parquet`
#
# ## 相关 Notebooks
# - `07_news_return_signals.py`：生成本节评估的文本特征
# - `09_filing_text_signals.py`：对 10-Q 申报信号进行同类 IC 分析
#
# ## 待评估信号
# | 信号 | 含义 | 预期影响 |
# |------|------|----------|
# | weighted_surprise | 新闻意外 × 情绪方向 | 正向，包含方向信息 |
# | sentiment_mean | 日均情绪 | 正向，看涨 → 正收益 |
# | sentiment_momentum | 相对于基准的情绪变化 | 正向，情绪改善 |
# | coverage_count | 文章频率 | 方向不明确，注意力效应 |

# %%
"""文本特征信号评估：评估由 NLP 得到的 Alpha 信号。"""

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
SEED = 42
MIN_ASSETS_PER_DAY = 5

# %%
# 可复现性：set_global_seeds 覆盖 Python random、NumPy 与 Torch
set_global_seeds(SEED)


@dataclass(frozen=True)
class EvalConfig:
    """文本信号评估配置。"""

    horizons: tuple[int, ...] = (1, 5, 20)
    min_assets_per_day: int = 20
    quantiles: int = 5


# 使用标准工具获取路径
TEXT_INPUT_DIR = get_output_dir(8, "fnspid")
OUTPUT_DIR = get_output_dir(8, "text_evaluation")
CONFIG = EvalConfig(min_assets_per_day=MIN_ASSETS_PER_DAY)

# %% [markdown]
# ## 1. 加载 Notebook 07 生成的文本特征
#
# Notebook 07 生成的完整数据集包括：
# - 文本信号，如 weighted_surprise、sentiment_mean
# - 已计算的未来收益率：fwd_ret_1d、fwd_ret_5d、fwd_ret_20d
# - 正确的前视偏差处理，即信号相对于收益率滞后 1 日
#
# 本节不重新计算标签，而是直接使用 notebook 07 的数据契约。

# %%
# 加载文本特征
text_features_path = TEXT_INPUT_DIR / "news_features.parquet"

if not text_features_path.exists():
    raise FileNotFoundError(
        f"Missing input: {text_features_path}\n\n"
        "Run notebook 07 first to generate this dataset:\n"
        "  python 08_text_feature_engineering/code/07_news_return_signals.py"
    )

text_features = pl.read_parquet(text_features_path)

if len(text_features) == 0:
    raise ValueError(
        f"Empty dataset: {text_features_path}\nNotebook 07 ran but produced no usable rows."
    )

print(f"Loaded {len(text_features):,} observations")
print(f"Columns: {text_features.columns}")


# %%
# 标准化 notebook 07 的 schema


def normalize_schema(df: pl.DataFrame) -> pl.DataFrame:
    """
    将 notebook 07 生成的 schema 标准化为规范评估 schema。

    规范要求：
    - symbol：str，实体标识
    - timestamp：pl.Date，可交易日期
    - 未来收益率：fwd_ret_1d、fwd_ret_5d、fwd_ret_20d
    """
    # 将实体列标准化为 symbol
    if "symbol" not in df.columns:
        for alt in ("ticker", "asset"):
            if alt in df.columns:
                df = df.rename({alt: "symbol"})
                break
        else:
            raise ValueError("Missing entity column. Expected 'symbol', 'ticker', or 'asset'.")

    # 将时间列标准化为 timestamp
    if "timestamp" not in df.columns:
        for alt in ("date", "trade_date"):
            if alt in df.columns:
                df = df.rename({alt: "timestamp"})
                break
        else:
            raise ValueError("Missing time column. Expected 'timestamp', 'date', or 'trade_date'.")

    # 如有需要，解析日期字符串
    if df["timestamp"].dtype == pl.Utf8:
        df = df.with_columns(pl.col("timestamp").str.to_date().alias("timestamp"))

    # 确认未来收益率列存在
    required_return_cols = {"fwd_ret_1d", "fwd_ret_5d", "fwd_ret_20d"}
    missing = required_return_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing forward return columns: {sorted(missing)}")

    return df


text_features = normalize_schema(text_features)
print(f"Date range: {text_features['timestamp'].min()} to {text_features['timestamp'].max()}")
print(f"Unique assets: {text_features['symbol'].n_unique()}")
text_features.head(10)

# %% [markdown]
# ## 2. 定义信号评估函数
#
# 计算以下指标：
# - **日频 IC**：信号与未来收益率之间的截面 Spearman 相关
# - **ICIR**：IC 均值 / IC 标准差，衡量信号一致性
# - **t-stat**：平均 IC 的统计显著性
# - **五分位收益率**：各信号五分位的平均收益率
# - **多空价差**：Q5-Q1 收益率

# %%
# 信号评估工具

TEXT_SIGNALS = [
    "weighted_surprise",
    "sentiment_mean",
    "sentiment_momentum",
    "coverage_count",
]

AVAILABLE_SIGNALS = [c for c in TEXT_SIGNALS if c in text_features.columns]
if not AVAILABLE_SIGNALS:
    raise ValueError(
        f"No expected signals found. Expected one of: {TEXT_SIGNALS}. Have: {text_features.columns}"
    )

print(f"Signals to evaluate: {AVAILABLE_SIGNALS}")

RET_COL_BY_HORIZON = {1: "fwd_ret_1d", 5: "fwd_ret_5d", 20: "fwd_ret_20d"}

# %% [markdown]
# ### 日期分组工具
# 按日期迭代截面，供 IC 计算使用。


# %%
def iter_date_groups(df: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """逐个返回日期分组，供截面计算使用。"""
    for _, g in df.partition_by("timestamp", as_dict=True).items():
        yield g


# %% [markdown]
# ### 日频信息系数
# 计算信号与未来收益率之间的日频截面 Spearman IC。


# %%
def daily_ic(
    df: pl.DataFrame,
    signal_col: str,
    ret_col: str,
    min_assets: int,
) -> pl.DataFrame:
    """计算信号与未来收益率之间的日频截面 Spearman IC。"""
    records: list[dict[str, object]] = []
    for g in iter_date_groups(df.select(["timestamp", signal_col, ret_col]).drop_nulls()):
        if len(g) < min_assets:
            continue
        ic, _ = spearmanr(g[signal_col].to_numpy(), g[ret_col].to_numpy())
        if np.isnan(ic):
            continue
        records.append({"timestamp": g["timestamp"][0], "ic": float(ic)})
    return pl.DataFrame(records).sort("timestamp")


# %% [markdown]
# ### IC 汇总统计
# 根据日频 IC 序列计算均值、标准差、ICIR 与 t-stat。


# %%
def summarize_ic(ic_df: pl.DataFrame) -> dict[str, float]:
    """汇总 IC 序列的均值、标准差、ICIR 与 t-stat。"""
    if len(ic_df) == 0:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "t_stat": np.nan, "n": 0}
    values = ic_df["ic"].to_numpy()
    ic_mean = float(np.mean(values))
    ic_std = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
    icir = float(ic_mean / ic_std) if ic_std and ic_std > 0 else np.nan
    t_stat = float(ic_mean / (ic_std / np.sqrt(len(values)))) if ic_std and ic_std > 0 else np.nan
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir, "t_stat": t_stat, "n": len(values)}


# %% [markdown]
# ### 五分位多空收益
# 计算信号的日频多空收益，即最高分位减最低分位。


# %%
def quintile_long_short(
    df: pl.DataFrame,
    signal_col: str,
    ret_col: str,
    quantiles: int,
    min_assets: int,
) -> pl.DataFrame:
    """计算信号的日频多空收益，即最高分位减最低分位。"""
    d = df.select(["timestamp", "symbol", signal_col, ret_col]).drop_nulls()

    # 日期内排名，再使用排名百分位分箱
    d = d.with_columns(
        (
            (pl.col(signal_col).rank(method="average").over("timestamp") - 1)
            / (pl.len().over("timestamp") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    )

    # 分位索引 1..Q
    d = d.with_columns(
        ((pl.col("rank_pct") * quantiles).floor().clip(0, quantiles - 1) + 1)
        .cast(pl.Int64)
        .alias("q")
    )

    # 过滤截面资产数不足的日期
    d = d.join(
        d.group_by("timestamp")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= min_assets)
        .select(["timestamp"]),
        on="timestamp",
        how="inner",
    )

    qrets = d.group_by(["timestamp", "q"]).agg(pl.col(ret_col).mean().alias("q_ret"))
    wide = qrets.pivot(index="timestamp", on="q", values="q_ret").sort("timestamp")

    top = str(quantiles)
    bottom = "1"
    if top not in wide.columns or bottom not in wide.columns:
        return pl.DataFrame({"timestamp": [], "ls_ret": []})

    return wide.with_columns((pl.col(top) - pl.col(bottom)).alias("ls_ret")).select(
        ["timestamp", "ls_ret"]
    )


# %% [markdown]
# ## 3. 根据未来收益率评估信号

# %%
# 对全部信号与持有期运行评估
summary_rows: list[dict[str, object]] = []
daily_ic_rows: list[pl.DataFrame] = []
daily_ls_rows: list[pl.DataFrame] = []

for signal in AVAILABLE_SIGNALS:
    for h in CONFIG.horizons:
        ret_col = RET_COL_BY_HORIZON[h]
        ic_df = daily_ic(text_features, signal, ret_col, CONFIG.min_assets_per_day)
        ic_summary = summarize_ic(ic_df)
        summary_rows.append(
            {
                "signal": signal,
                "horizon_days": h,
                **ic_summary,
            }
        )
        daily_ic_rows.append(
            ic_df.with_columns(pl.lit(signal).alias("signal"), pl.lit(h).alias("horizon_days"))
        )

        ls_df = quintile_long_short(
            text_features, signal, ret_col, CONFIG.quantiles, CONFIG.min_assets_per_day
        )
        daily_ls_rows.append(
            ls_df.with_columns(pl.lit(signal).alias("signal"), pl.lit(h).alias("horizon_days"))
        )

summary_df = pl.DataFrame(summary_rows).sort(["horizon_days", "icir"], descending=[False, True])

print("\n" + "=" * 80)
print("TEXT SIGNAL EVALUATION SUMMARY")
print("=" * 80)
print(summary_df)

# %% [markdown]
# ## 4. 可视化：IC 与多空分析

# %%
# 核心信号 weighted_surprise 在 1 日持有期上的 IC 时间序列
key_signal = "weighted_surprise"
key_horizon = 1

if key_signal in AVAILABLE_SIGNALS:
    ic_df = daily_ic(
        text_features, key_signal, RET_COL_BY_HORIZON[key_horizon], CONFIG.min_assets_per_day
    )

    if len(ic_df) > 10:
        ic_vals = ic_df["ic"].to_numpy()
        ic_mean = np.mean(ic_vals)
        ic_std = np.std(ic_vals, ddof=1)

        fig, axes = plt.subplots(1, 2, figsize=(14, 4))

        # IC 时间序列
        axes[0].plot(range(len(ic_df)), ic_vals, alpha=0.7, linewidth=0.5)
        axes[0].axhline(0, color="black", linestyle="-", linewidth=0.5)
        axes[0].axhline(ic_mean, color="red", linestyle="--", label=f"Mean IC: {ic_mean:.4f}")
        axes[0].fill_between(
            range(len(ic_df)),
            ic_mean - ic_std,
            ic_mean + ic_std,
            alpha=0.2,
            color="red",
            label="±1 std",
        )
        axes[0].set_xlabel("Trading Day")
        axes[0].set_ylabel("Information Coefficient")
        axes[0].set_title(f"Daily Cross-Sectional IC ({key_signal}, {key_horizon}d)")
        axes[0].legend()

        # IC 直方图
        axes[1].hist(ic_vals, bins=50, edgecolor="black", alpha=0.7)
        axes[1].axvline(0, color="black", linestyle="-", linewidth=0.5)
        axes[1].axvline(ic_mean, color="red", linestyle="--", label=f"Mean: {ic_mean:.4f}")
        axes[1].set_xlabel("Information Coefficient")
        axes[1].set_ylabel("Frequency")
        axes[1].set_title("IC Distribution")
        axes[1].legend()

        plt.suptitle(f"Text Signal IC Analysis: {key_signal}")
        plt.tight_layout()
        plt.show()

# %%
# 核心信号的五分位收益率
if key_signal in AVAILABLE_SIGNALS:
    # 计算五分位收益率
    d = text_features.select(
        ["timestamp", "symbol", key_signal, RET_COL_BY_HORIZON[key_horizon]]
    ).drop_nulls()

    # 排名并分配五分位
    d = d.with_columns(
        (
            (pl.col(key_signal).rank(method="average").over("timestamp") - 1)
            / (pl.len().over("timestamp") - 1).clip(lower_bound=1)
        ).alias("rank_pct")
    ).with_columns(
        pl.when(pl.col("rank_pct") < 0.2)
        .then(pl.lit("Q1"))
        .when(pl.col("rank_pct") < 0.4)
        .then(pl.lit("Q2"))
        .when(pl.col("rank_pct") < 0.6)
        .then(pl.lit("Q3"))
        .when(pl.col("rank_pct") < 0.8)
        .then(pl.lit("Q4"))
        .otherwise(pl.lit("Q5"))
        .alias("quintile")
    )

    # 各五分位平均收益率
    quintile_returns = (
        d.group_by("quintile")
        .agg(
            [
                pl.col(RET_COL_BY_HORIZON[key_horizon]).mean().alias("mean_ret"),
                pl.len().alias("n_obs"),
            ]
        )
        .sort("quintile")
    )

    print(f"\nQuintile Returns ({key_signal}, {key_horizon}d forward return):")
    print(quintile_returns)

# %%
# 绘制五分位收益率
if key_signal in AVAILABLE_SIGNALS:
    fig, ax = plt.subplots(figsize=(8, 5))

    quintiles = quintile_returns["quintile"].to_list()
    returns_bps = [r * 10000 for r in quintile_returns["mean_ret"].to_list()]

    # 使用连续蓝色梯度编码有序五分位，同时兼容灰度显示
    quintile_colors = ["#cfe2f3", "#9fc5e8", "#6fa8dc", "#3d85c6", "#0b5394"]
    bars = ax.bar(quintiles, returns_bps, color=quintile_colors)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
    ax.set_xlabel(f"{key_signal} Quintile (Q1=Low, Q5=High)")
    ax.set_ylabel(f"Average {key_horizon}-Day Forward Return (bps)")
    ax.set_title(f"Quintile Returns: {key_signal}")

    # 添加数值标签
    for bar, val in zip(bars, returns_bps, strict=False):
        ax.annotate(
            f"{val:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3 if val >= 0 else -10),
            textcoords="offset points",
            ha="center",
            fontsize=10,
        )

    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 5. 保存结果

# %%
# 创建输出目录
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 保存摘要
summary_path = OUTPUT_DIR / "text_signal_summary.parquet"
summary_df.write_parquet(summary_path)
print(f"Saved summary to: {summary_path}")

# 保存日频 IC 序列
if daily_ic_rows:
    daily_ic_df = pl.concat(daily_ic_rows, how="vertical_relaxed")
    daily_ic_path = OUTPUT_DIR / "daily_ic.parquet"
    daily_ic_df.write_parquet(daily_ic_path)
    print(f"Saved daily IC to: {daily_ic_path}")

# 保存日频多空序列
if daily_ls_rows:
    daily_ls_df = pl.concat(daily_ls_rows, how="vertical_relaxed")
    daily_ls_path = OUTPUT_DIR / "daily_long_short.parquet"
    daily_ls_df.write_parquet(daily_ls_path)
    print(f"Saved daily long-short to: {daily_ls_path}")

# %% [markdown]
# ## 要点
#
# ### 本评估集上的实测信号表现
# 1. 四个文本信号的 1 日截面 ICIR 均在零附近 ±0.005 内：weighted_surprise 0.004、
#    sentiment_mean 0.004、sentiment_momentum -0.0005、coverage_count -0.004，
#    约 1,260 个日期。1 日持有期上，各信号 t-stat 均位于 [-0.2, +0.2]。本节演示了
#    构造方法，但这些量级不支持任何信号排名结论；在该样本上，四个信号在统计上都无法
#    与零区分。
# 2. `weighted_surprise` 按 1 日未来收益率进行的五分位排序并不单调，且 Q5 < Q1：
#    Q1 0.000998、Q2 0.000417、Q3 0.000604、Q4 0.000786、Q5 0.000221。
#    预测看涨的 Q5 收益低于预测看跌的 Q1，因此 NB07 中的看涨/看跌表述**未得到确认**。
# 3. 本节 ICIR 绝对值比 NB07 要点 4 使用的 ICIR > 0.5 稳健性阈值低一个数量级以上。
#    在 2009-2017 年、50 个 ticker 的 FNSPID 子集上，本 notebook 没有证明四个信号中
#    任何一个具有可交易性。
#
# ### 评估方法
# - 直接使用 notebook 07 的数据集，不重新计算标签
# - 未来收益率已经通过正确滞后对齐到可交易日期
# - 日频截面 IC 避免时间自相关问题
#
# ### 局限
# 1. **覆盖偏差**：Notebook 07 剔除了低覆盖 ticker，见其要点
# 2. **数据稀疏**：不同股票与时期的新闻覆盖不均匀
# 3. **衰减**：文本信号的预测期可能短于动量信号
#
# ### 下一步
# - 第 12 章：在文本特征与价格特征的组合上训练机器学习模型
# - 第 17 章：回测加入文本特征的策略

# %%
# 保存运行元数据，供可复现性验证
run_metadata = {
    "horizons": list(CONFIG.horizons),
    "min_assets_per_day": CONFIG.min_assets_per_day,
    "quantiles": CONFIG.quantiles,
    "signals_evaluated": AVAILABLE_SIGNALS,
    "n_observations": len(text_features),
    "n_assets": text_features["symbol"].n_unique(),
    "date_range": {
        "min": str(text_features["timestamp"].min()),
        "max": str(text_features["timestamp"].max()),
    },
    "input_file": str(text_features_path),
}

metadata_path = OUTPUT_DIR / "run_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(run_metadata, f, indent=2)
print(f"Run metadata saved to: {metadata_path}")

print("\nText feature evaluation complete")
