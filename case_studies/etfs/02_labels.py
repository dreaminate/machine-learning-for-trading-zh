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
# # ETF：标签工程
#
# 本 notebook 为 ETF 案例研究构建标签。标签对应的经济假设是：在多资产 ETF
# 投资范围内，风险调整后的动量能否预测未来收益？
#
# ## 学习目标
#
# - 计算 21 日（主要期限）与 5 日（对照期限）的回归标签
# - 构建用于相对排序预测的截面五分位数标签
# - 计算五分位数前，按 point-in-time 原则筛选当时可交易的 ETF
# - 从类别平衡和原始动量基线 IC 两方面评估标签质量
# - 根据 `setup.yaml` 生成 walk-forward CV 配置
#
# ## 教材对应内容
#
# 第 7 章第 7.2 节（标签工程）
#
# ## 前置条件
#
# - 已运行 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)，并生成 `eligibility.csv`
# - 可通过 `load_etfs()` 获取 ETF 数据

# %%
"""ETF 案例研究：标签工程。"""

import warnings

import numpy as np
import polars as pl

from data import load_etfs
from utils.modeling import get_cv_config
from utils.paths import get_case_study_dir

warnings.filterwarnings("ignore")

CASE_DIR = get_case_study_dir("etfs")
LABELS_DIR = CASE_DIR / "labels"


def as_float(value: object | None) -> float | None:
    """将 Polars 标量输出转为普通 float，便于汇总展示。"""
    if value is None:
        return None
    return float(str(value))


# %%
# 生产环境默认值：CI 运行时由 Papermill 注入覆盖参数。

# %% [markdown]
# ## 1. 加载数据
#
# 加载 ETF 价格和 point-in-time 可交易资格。资格表确保每个决策日的五分位数标签
# 只基于当时可交易的 ETF 计算，避免人为扩大早期年份的截面宽度。

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)

# 加载 `01_feasibility_analysis.py` 生成的资格表。
eligibility = pl.read_csv(CASE_DIR / "eligibility.csv")

n_assets = prices["symbol"].n_unique()
date_range = f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
print(f"ETF Universe: {n_assets} assets, {len(prices):,} rows")
print(f"Date range: {date_range}")
print(f"Eligibility: {len(eligibility):,} (asset, year) pairs")

# %% [markdown]
# **说明**：`load_etfs()` 返回的 `close` 列已对拆股和分红进行复权。
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已通过核对 SPY 在 2006 年的价格水平验证这一点。

# %% [markdown]
# ## 2. 标签函数
#
# 这里定义两类标签：
#
# 1. **回归标签**（`fwd_ret_Nd`）：未来 $N$ 个交易日的简单收益率。
#    按月取样时，各标签窗口不重叠，可以降低目标变量的序列相关性。
#
# 2. **五分位数分类标签**（`fwd_quintile_Nd`）：前瞻收益率的截面五分位数。
#    每个日期都按 ETF 相对于同类标的的收益排序，并且只使用当时具备交易资格的 ETF，
#    从而保证分位数边界具有实际意义。


# %%
def create_regression_labels(df: pl.DataFrame, horizon: int = 21) -> pl.DataFrame:
    """创建用于回归任务的前瞻收益率标签。

    使用向前移动 `horizon` 个交易日的收盘价计算 close-to-close 收益率。
    """
    return df.with_columns(
        (pl.col("close").shift(-horizon).over("symbol") / pl.col("close") - 1).alias(
            f"fwd_ret_{horizon}d"
        )
    )


# %% [markdown]
# ## 3. 生成标签
#
# 计算两个期限的回归标签：
# - `fwd_ret_21d`：主要回归标签，与月度调仓频率对应
# - `fwd_ret_5d`：对照回归标签，用于检验周度预测期限

# %%
labels_df = prices.sort(["symbol", "timestamp"])

# 生成两个期限的回归标签。
labels_df = create_regression_labels(labels_df, horizon=21)
labels_df = create_regression_labels(labels_df, horizon=5)
print("Created regression labels: fwd_ret_21d, fwd_ret_5d")

# %% [markdown]
# ## 4. 标签分布汇总

# %%
# 21 日回归标签
ret21 = labels_df.select("fwd_ret_21d").drop_nulls()
print(f"Regression (fwd_ret_21d): {len(ret21):,} samples")
print(f"  Mean: {ret21['fwd_ret_21d'].mean():.4f}, Std: {ret21['fwd_ret_21d'].std():.4f}")

# 5 日回归标签
ret5 = labels_df.select("fwd_ret_5d").drop_nulls()
print(f"\nRegression (fwd_ret_5d): {len(ret5):,} samples")
print(f"  Mean: {ret5['fwd_ret_5d'].mean():.4f}, Std: {ret5['fwd_ret_5d'].std():.4f}")

# %% [markdown]
# ### 标签自相关
#
# 对 21 日期限的日频标签而言，相邻标签有 20 个交易日的窗口重叠，因此会产生较强的
# 机械性自相关。这会影响 IC 推断（需要 HAC 调整）以及 purge gap 的设定。

# %%
spy_labels = labels_df.filter(pl.col("symbol") == "SPY").sort("timestamp")
spy_ret21 = spy_labels["fwd_ret_21d"].drop_nulls().to_numpy()

acf_lags = [1, 5, 21]
print("Label autocorrelation (SPY fwd_ret_21d):")
for lag in acf_lags:
    if len(spy_ret21) > lag:
        acf_val = np.corrcoef(spy_ret21[lag:], spy_ret21[:-lag])[0, 1]
        print(f"  Lag {lag:2d}: {acf_val:.3f}")

# %% [markdown]
# ## 5. 基线 IC：原始动量与标签
#
# 在特征工程之前，先建立信号质量基线。原始 126 日动量相对于各期限标签的 IC，
# 是后续工程化特征需要超越的基准。

# %%
# 计算原始 126 日动量，作为基线信号。
baseline_df = labels_df.with_columns(
    (pl.col("close") / pl.col("close").shift(126).over("symbol") - 1).alias("raw_mom_126d")
).drop_nulls(subset=["raw_mom_126d", "fwd_ret_21d"])


# IC 等于信号与标签之间的秩相关系数。
def compute_ic_by_date(df: pl.DataFrame, signal_col: str, label_col: str) -> pl.DataFrame:
    """计算每个日期的截面秩 IC。"""
    # 在每个日期内分别对信号和标签排序。
    ranked = df.with_columns(
        pl.col(signal_col).rank().over("timestamp").alias("_signal_rank"),
        pl.col(label_col).rank().over("timestamp").alias("_label_rank"),
    )

    # 秩之间的 Pearson 相关系数等于 Spearman IC。
    ic_by_date = (
        ranked.group_by("timestamp")
        .agg(
            pl.corr("_signal_rank", "_label_rank").alias("ic"),
            pl.len().alias("n"),
        )
        .filter(pl.col("n") >= 20)  # 保留具有足够截面宽度的日期，以提高 IC 可靠性。
        .sort("timestamp")
    )
    return ic_by_date


ic_21d = compute_ic_by_date(baseline_df, "raw_mom_126d", "fwd_ret_21d")

# 同时计算 5 日标签对应的 IC。
baseline_5d = labels_df.with_columns(
    (pl.col("close") / pl.col("close").shift(126).over("symbol") - 1).alias("raw_mom_126d")
).drop_nulls(subset=["raw_mom_126d", "fwd_ret_5d"])
ic_5d = compute_ic_by_date(baseline_5d, "raw_mom_126d", "fwd_ret_5d")

ic_21d_mean = as_float(ic_21d["ic"].mean()) if len(ic_21d) > 0 else None
ic_5d_mean = as_float(ic_5d["ic"].mean()) if len(ic_5d) > 0 else None


def _fmt_ic(mean, ic_series):
    if mean is None or len(ic_series) == 0:
        return "N/A (insufficient cross-section)"
    t = mean / (ic_series.std() / np.sqrt(len(ic_series)))
    return f"mean={mean:.4f}, t-stat={t:.2f}"


print("Baseline IC (raw 126d momentum):")
print(f"  vs fwd_ret_21d: {_fmt_ic(ic_21d_mean, ic_21d['ic'])}")
print(f"  vs fwd_ret_5d:  {_fmt_ic(ic_5d_mean, ic_5d['ic'])}")

# %% [markdown]
# **结果解读**：基线 IC 给出了后续特征工程的合理预期。126 日动量相对于月度收益的
# IC 区间与跨资产动量文献（Moskowitz、Ooi 与 Pedersen，2012）基本一致。
# 5 日标签 IC 用于判断：在换手成本更高的情况下，周度调仓能否提高信号捕获能力。

# %% [markdown]
# ## 6. 保存研究产物
#
# 输出文件：
# - `labels/fwd_ret_21d.parquet`：主要回归标签
# - `labels/fwd_ret_5d.parquet`：对照期限回归标签
# - `cv_config.json`：walk-forward CV 配置

# %%
labels_out = labels_df
label_keys = ["timestamp", "symbol"]

LABELS_DIR.mkdir(parents=True, exist_ok=True)

# 保存回归标签。
labels_out.select(label_keys + ["fwd_ret_21d"]).drop_nulls().write_parquet(
    LABELS_DIR / "fwd_ret_21d.parquet"
)
labels_out.select(label_keys + ["fwd_ret_5d"]).drop_nulls().write_parquet(
    LABELS_DIR / "fwd_ret_5d.parquet"
)
print("Saved labels/fwd_ret_21d.parquet, labels/fwd_ret_5d.parquet")

# 保存 CV 配置。
cv_config = get_cv_config("etfs")
cv_config.to_json(CASE_DIR / "config" / "cv_config.json")
print(f"Saved cv_config.json (n_splits={cv_config.n_splits})")
# %% [markdown]
# ## 7. 汇总结果

# %%
# %% [markdown]
# ## 主要结论
#
# 1. **两个回归期限**（21 日为主、5 日为对照）支持期限敏感性分析。如果 5 日 IC
#    更高，说明即使交易成本上升，周度调仓仍可能改善信号捕获效果。
# 2. 原始 126 日动量的**基线 IC**为第 8 章特征设定了比较基准。
# 3. 根据 `setup.yaml` 保存的 **CV 配置**确保后续章节使用完全相同的
#    walk-forward 划分。
#
# **下一步**：`03_financial_features.py` 将构建工程化特征，并基于这些标签进行评估。
