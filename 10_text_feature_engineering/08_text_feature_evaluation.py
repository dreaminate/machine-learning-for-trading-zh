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

# %% [markdown] tags=[]
# <a id="does-any-of-this-predict-anything"></a>
#
# # 这些特征中有任何一项具备预测能力吗？
#
# **第 10 章：文本特征工程**
# **书中对应内容**：第 10.5 节
#
# **Docker 镜像**：`ml4t`
#
# <a id="what-this-notebook-is-for"></a>
#
# ## 本 Notebook 的用途
#
# `07_news_return_signals` 从新闻文本中构造了四种信号。本 Notebook 使用因子通常采用的诊断方法，检验它们
# 是否能够预测收益：日频截面信息系数、信息系数相对于自身波动的比率，以及按信号分组后的收益。
#
# 值得将两个容易混为一谈的问题分开。特征构造是否正确——包括时间对齐、滞后和资产池——属于 `07` 的工作，
# 此处不再重新检验。本 Notebook 要回答的是构造出的信号是否包含信息，结果是否定的。这是一个有效结果，而非
# 练习失败；顺序很重要：先构造，再评估，最后决策，而不是因为已经构造了信号就认定它有用。
#
# <a id="what-it-reads-and-writes"></a>
#
# ## 输入与输出
#
# 读取 Notebook 07 生成的 `10_text_feature_engineering/output/fnspid/news_features.parquet`；文件中已包含
# 对齐到可交易日期、并经过滞后处理的未来收益。因此，此处不会重新计算标签，也不会引入特征 Notebook 中没有的
# 前视偏差。输出包括信号摘要、日频 IC 序列和日频多空收益序列。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 计算日频截面信息系数，并说明其 t 统计量以日期而非单个观测值为计数单位的原因。
# - 根据研究流程所用的阈值解读信息比率，并识别一组数值是否过于接近、无法进行排序。
# - 将信号分组前先检查并列值，并说明并列值如何影响各组样本量及极端组之间的比较。
# - 报告无效信号时，准确说明衡量了什么、依据哪些数据进行衡量。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 先阅读本章第 10.5 节。
# - 准备好由 `07_news_return_signals.py` 生成的 `news_features.parquet`。
#
# <a id="related-notebooks"></a>
#
# ## 相关 Notebook
#
# - `07_news_return_signals.py`：构造本 Notebook 要评估的特征。
# - `09_filing_text_signals.py`：对 10-Q 申报文件信号应用相同的诊断方法。
#
# <a id="signals-evaluated"></a>
#
# ## 待评估信号
# | 信号 | 含义 | 预期影响 |
# |------|------|----------|
# | weighted_surprise | 新闻意外 × 情绪方向 | 正向，包含方向信息 |
# | sentiment_mean | 日均情绪 | 正向，看涨 → 正收益 |
# | sentiment_momentum | 相对于基准的情绪变化 | 正向，情绪改善 |
# | coverage_count | 文章频率 | 方向不明确，注意力效应 |

# %% tags=[]
"""将 Notebook 07 生成的新闻衍生信号作为 Alpha 因子进行评估。"""

import json
from collections.abc import Iterator
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import spearmanr

from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, show_with_alt

# %% tags=["parameters"]
SEED = 42
MIN_ASSETS_PER_DAY = 5

# %% tags=[]
# 可复现性：`set_global_seeds` 会设置 Python random、NumPy 和 Torch 的随机种子。
set_global_seeds(SEED)


@dataclass(frozen=True)
class EvalConfig:
    """文本信号评估配置。"""

    horizons: tuple[int, ...] = (1, 5, 20)
    min_assets_per_day: int = 5
    quantiles: int = 5


# 使用标准路径工具定义路径
TEXT_INPUT_DIR = get_output_dir(10, "fnspid")
OUTPUT_DIR = get_output_dir(10, "text_evaluation")
CONFIG = EvalConfig(min_assets_per_day=MIN_ASSETS_PER_DAY)

# %% [markdown] tags=[]
# <a id="1-load-text-features-from-notebook-07"></a>
#
# ## 1. 从 Notebook 07 加载文本特征
#
# Notebook 07 生成的完整数据集包括：
# - 文本信号，如 weighted_surprise、sentiment_mean
# - 已计算的未来收益率：fwd_ret_1d、fwd_ret_5d、fwd_ret_20d
# - 正确的前视偏差处理，即信号相对于收益率滞后 1 日
#
# 本节不重新计算标签，而是直接使用 notebook 07 的数据契约。

# %% tags=[]
# 加载文本衍生特征
text_features_path = TEXT_INPUT_DIR / "news_features.parquet"

if not text_features_path.exists():
    raise FileNotFoundError(
        f"Missing input: {text_features_path}\n\n"
        "Run notebook 07 first to generate this dataset:\n"
        "  uv run python 10_text_feature_engineering/07_news_return_signals.py"
    )

text_features = pl.read_parquet(text_features_path)

if len(text_features) == 0:
    raise ValueError(
        f"Empty dataset: {text_features_path}\nNotebook 07 ran but produced no usable rows."
    )

print(f"Loaded {len(text_features):,} observations")
print(f"Columns: {text_features.columns}")


# %% tags=[]
# 将 Notebook 07 的数据结构标准化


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

# %% [markdown] tags=[]
# <a id="2-define-signal-evaluation-functions"></a>
#
# ## 2. 定义信号评估函数
#
# 计算以下指标：
# - **日频 IC**：信号与未来收益率之间的截面 Spearman 相关
# - **ICIR**：IC 均值 / IC 标准差，衡量信号一致性
# - **t-stat**：平均 IC 的统计显著性
# - **五分位收益率**：各信号五分位的平均收益率
# - **多空价差**：Q5-Q1 收益率

# %% tags=[]
# Signal evaluation utilities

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
# `CONFIG.horizons` 与此字典独立声明；下方评估循环会对其中每个期限 h 读取 `RET_COL_BY_HORIZON[h]`。如果只在
# 配置中增加期限，却没有在此处增加对应列，几格之后就会触发 KeyError。
missing_horizons = [h for h in CONFIG.horizons if h not in RET_COL_BY_HORIZON]
if missing_horizons:
    raise ValueError(
        f"No forward-return column for horizon(s) {missing_horizons}. "
        f"CONFIG.horizons={CONFIG.horizons}, columns declared for {sorted(RET_COL_BY_HORIZON)}."
    )

# %% [markdown] tags=[]
# <a id="date-grouping-utility"></a>
#
# ### 按日期分组的辅助函数
# 遍历各日期的横截面数据，以便计算 IC。


# %% tags=[]
def iter_date_groups(df: pl.DataFrame) -> Iterator[pl.DataFrame]:
    """逐个返回日期分组，供截面计算使用。"""
    for _, g in df.partition_by("timestamp", as_dict=True).items():
        yield g


# %% [markdown] tags=[]
# <a id="daily-information-coefficient"></a>
#
# ### 日频信息系数
# 计算信号与未来收益之间的日频截面 Spearman IC。


# %% tags=[]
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
        # 如果某日信号在整个横截面上只有一个取值，就无法计算秩相关。提前检查等同于事后删除 NaN，并避免 scipy
#        对已处理的情况发出警告。
        if g[signal_col].n_unique() < 2 or g[ret_col].n_unique() < 2:
            continue
        ic, _ = spearmanr(g[signal_col].to_numpy(), g[ret_col].to_numpy())
        if np.isnan(ic):
            continue
        records.append({"timestamp": g["timestamp"][0], "ic": float(ic)})
    return pl.DataFrame(records).sort("timestamp")


# %% [markdown] tags=[]
# <a id="ic-summary-statistics"></a>
#
# ### IC 汇总统计
# 根据日频 IC 序列计算均值、标准差、ICIR 和 t 统计量。


# %% tags=[]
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


# %% [markdown] tags=[]
# <a id="quintile-long-short-returns"></a>
#
# ### 五分位多空收益
# 计算信号的日频多空收益，即最高五分位减去最低五分位。


# %% tags=[]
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


# %% [markdown] tags=[]
# <a id="3-evaluate-signals-against-forward-returns"></a>
#
# ## 3. 使用未来收益评估信号

# %% tags=[]
# 对所有信号和预测期限进行评估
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

# %% [markdown] tags=[]
# <a id="4-visualization-ic-and-long-short-analysis"></a>
#
# ## 4. 可视化：IC 和多空分析

# %% tags=[]
# 绘制核心信号（weighted_surprise，1 日期限）的 IC 时间序列
KEY_SIGNAL = "weighted_surprise"
KEY_HORIZON = 1
# 下方三张图和五分位表都会使用此常量索引 `RET_COL_BY_HORIZON`。该常量在此声明，收益列则在 Notebook 顶部
# 声明；只有此处能确保二者保持一致。
assert KEY_HORIZON in RET_COL_BY_HORIZON, (
    f"KEY_HORIZON={KEY_HORIZON} has no forward-return column; "
    f"declared horizons are {sorted(RET_COL_BY_HORIZON)}"
)

if KEY_SIGNAL in AVAILABLE_SIGNALS:
    ic_df = daily_ic(
        text_features, KEY_SIGNAL, RET_COL_BY_HORIZON[KEY_HORIZON], CONFIG.min_assets_per_day
    )

    if len(ic_df) > 10:
        ic_vals = ic_df["ic"].to_numpy()
        ic_mean = np.mean(ic_vals)
        ic_std = np.std(ic_vals, ddof=1)

        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

        axes[0].plot(ic_df["timestamp"], ic_vals, alpha=0.8, linewidth=0.5, color=COLORS["blue"])
        axes[0].axhline(0, color=COLORS["neutral"], linewidth=0.5)
        axes[0].axhline(ic_mean, color=COLORS["amber"], linestyle="--", label="Mean")
        axes[0].fill_between(
            ic_df["timestamp"],
            ic_mean - ic_std,
            ic_mean + ic_std,
            alpha=0.2,
            color=COLORS["amber"],
            label="Mean plus and minus one standard deviation",
        )
        axes[0].set_xlabel("Session")
        axes[0].set_ylabel("Information coefficient")
        axes[0].set_title(f"Daily cross-sectional IC, {KEY_SIGNAL} at {KEY_HORIZON} day")
        axes[0].legend(fontsize=6)

        axes[1].hist(ic_vals, bins=50, color=COLORS["blue"])
        axes[1].axvline(0, color=COLORS["neutral"], linewidth=0.5)
        axes[1].axvline(ic_mean, color=COLORS["amber"], linestyle="--", label="Mean")
        axes[1].set_xlabel("Information coefficient")
        axes[1].set_ylabel("Sessions")
        axes[1].set_title("Distribution of the same daily values")
        axes[1].legend(fontsize=6)

        show_with_alt(
            fig,
            "Two panels. The left plots one information coefficient per session across the "
            "sample, a dense band swinging between roughly plus and minus three quarters with "
            "no trend and no quiet or turbulent stretches, around a dashed mean line that sits "
            "on top of the zero line at this scale. The right is a histogram of the same "
            "values: a single broad hump spanning nearly the full range from minus one to "
            "plus one, centered close to zero, with its dashed mean line indistinguishable "
            "from the zero line.",
        )

# %% tags=[]
# 计算核心信号的五分位收益
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    # 计算五分位收益
    d = text_features.select(
        ["timestamp", "symbol", KEY_SIGNAL, RET_COL_BY_HORIZON[KEY_HORIZON]]
    ).drop_nulls()

    # 排名并分配五分位
    d = d.with_columns(
        (
            (pl.col(KEY_SIGNAL).rank(method="average").over("timestamp") - 1)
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
                pl.col(RET_COL_BY_HORIZON[KEY_HORIZON]).mean().alias("mean_ret"),
                pl.len().alias("n_obs"),
            ]
        )
        .sort("quintile")
    )

    print(f"Forward return by {KEY_SIGNAL} bucket, {KEY_HORIZON}-day horizon:")
    print(quintile_returns)

# %% [markdown] tags=[]
# <a id="why-the-buckets-are-not-the-same-size"></a>
#
# ### 各分位组的样本量为何不同
#
# 按固定排名百分位切分出的五组本应包含大致相同数量的样本，但此处并非如此。造成这种情况的原因有两个，解读
# 方式也不同：
#
# - **并列值。** `rank(method="average")` 会为所有取值相同的观测分配相同排名，因此并列的一组观测会落在同一
#   百分位，并整体进入同一分位组。`weighted_surprise` 是意外程度乘以情绪的*符号*，因此情绪恰好为零时，
#   该值也为零；离散的意外度量本身也会产生重复取值。
# - **横截面过小。** 某日只有少数股票有新闻覆盖，根本无法划分为五个等规模组；而舍入误差在这些日期上会
#   以相同方式累积。
#
# 下方诊断会按日期分别报告两种原因，因为排名也是按日期计算；将所有日期的计数合并会回答另一个问题。无论哪种
# 原因占主导，对图表的影响都相同：首尾两组并非信号最低和最高的五分之一；比较它们，实际上是在比较规模和
# 构成不同的群体。

# %% [markdown] tags=[]
# 两种原因都存在，其中横截面规模过小的问题更严重。典型日期只有个位数的股票，根本无法切成五组，而且大多数
# 日期至少还有一组并列值。这不是代码缺陷，而是新闻覆盖衍生信号的特点：任何一天，资产池中只有少数股票会被
# 新闻报道。因此，五分位排序并不适合此处；应关注日频信息系数，它只需要在日期内对股票排序，不要求各组规模相等。

# %% tags=[]
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    per_date = (
        d.group_by("timestamp")
        .agg(
            [
                pl.len().alias("n"),
                pl.col(KEY_SIGNAL).n_unique().alias("distinct"),
            ]
        )
        .with_columns((1 - pl.col("distinct") / pl.col("n")).alias("tied_share"))
    )

    print(f"Dates evaluated: {len(per_date):,}")
    print(
        "Cross-section size per date: "
        f"min {per_date['n'].min()}, median {per_date['n'].median():.0f}, "
        f"max {per_date['n'].max()}"
    )
    print(
        "Share of a date's observations that share a value with another: "
        f"median {per_date['tied_share'].median():.1%}, max {per_date['tied_share'].max():.1%}"
    )
    print(f"Dates with at least one tie: {(per_date['tied_share'] > 0).mean():.1%}")
    print(
        "Bucket sizes: "
        + str(
            dict(
                zip(
                    quintile_returns["quintile"].to_list(),
                    quintile_returns["n_obs"].to_list(),
                    strict=True,
                )
            )
        )
    )

# %% tags=[]
# Plot quintile returns
if KEY_SIGNAL in AVAILABLE_SIGNALS:
    fig, ax = plt.subplots(figsize=FIGSIZE["single"])

    quintiles = quintile_returns["quintile"].to_list()
    returns_bps = [r * 10000 for r in quintile_returns["mean_ret"].to_list()]
    counts = quintile_returns["n_obs"].to_list()

    # 使用顺序渐变色表示分组顺序，颜色最深的组对应最高信号值；无需查看坐标轴文字，读者也能看出排序方向。
    quintile_colors = [
        COLORS["silver_muted"],
        COLORS["recede"],
        COLORS["slate"],
        COLORS["blue_light"],
        COLORS["blue"],
    ]
    bars = ax.bar(quintiles, returns_bps, color=quintile_colors)
    ax.axhline(0, color=COLORS["neutral"], linewidth=0.5)
    ax.set_xlabel(f"{KEY_SIGNAL} bucket, lowest signal at the left")
    ax.set_ylabel(f"Mean {KEY_HORIZON}-day forward return, basis points")
    ax.set_title(f"Forward return by {KEY_SIGNAL} bucket")

    for bar, val, count in zip(bars, returns_bps, counts, strict=True):
        ax.annotate(
            f"{val:.1f}\nn={count:,}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3 if val >= 0 else -14),
            textcoords="offset points",
            ha="center",
            fontsize=6,
        )

    show_with_alt(
        fig,
        "Five bars, one per signal bucket, ordered from the lowest signal values on the left "
        "to the highest on the right, each labeled with its mean forward return in basis "
        "points and the number of observations behind it. The heights do not rise or fall "
        "across the buckets: the tallest bar is the leftmost and the shortest is the "
        "rightmost, with the middle three between them in no order. The observation counts "
        "differ from one another by more than a factor of two.",
    )

# %% [markdown] tags=[]
# <a id="5-save-results"></a>
#
# ## 5. 保存结果

# %% tags=[]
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

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **本样本中的四种信号都无法与零区分。** 所有测试期限下的信息比率都接近零，t 统计量也远低于任何能据此
#    对信号排序的阈值。本 Notebook 展示的是特征构造和评估方法，并没有找到有效信号；若对这些小数值进行排序，
#    报告的只会是噪声。
# 2. **五分位排序并未证实信号构造时预期的方向。** 构造中被视为看涨的分组，收益并不高于看跌分组；各分组间
#    的模式也不呈现任何方向上的单调变化。
# 3. **解读分位排序之前，先检查各组样本量。** 当取值重复或某日资产数不足以分成五组时，等百分位切分不会产生
#    等规模分组；新闻覆盖衍生信号中这两种情况都很常见。分组规模不等时，首尾组并非信号最低和最高的五分之一，
#    对比的是规模和构成不同的群体。
# 4. **按日期计算系数，再对这些系数取均值。** 这样观测单位就是日期，跨日期汇总时持续存在的横截面偏差就不会
#    像预测能力一样显现。此方法并不能解决标准误问题。此处 t 统计量使用未调整的标准误 `std / sqrt(n)`，而
#    五日和二十日期限上相邻日期的收益窗口存在重叠，因此系数具有序列相关性，置信区间会比应有范围更窄。本
#    Notebook 的信号都远未达到阈值，因此这一点不会改变当前结论；若某个信号接近阈值，则需要先使用 Newey-West
#    方法或区块自助法，再报告其 t 统计量。
# 5. **负面结果也是结果，本评估正是为此而做。** 生成这些特征的流水线运行正常，但它们在此处没有可测量的优势。
#    正确顺序是先构造，再评估，最后决策；不能因为构造完成就为决策寻找理由。
#
# <a id="how-this-evaluation-is-set-up"></a>
#
# ### 本次评估的设置
#
# 特征直接来自 `07_news_return_signals`，此处不会重新计算标签。未来收益已按可交易日期对齐并应用滞后，因此
# 本 Notebook 不会引入特征 Notebook 中不存在的前视偏差。
#
# <a id="the-scope-these-numbers-have"></a>
#
# ### 这些数值的适用范围
#
# 此处仅使用一个样本期间内的一部分股票，而新闻覆盖在时间和股票之间都不均匀。`07_news_return_signals` 会
# 在本 Notebook 加载数据前删除低覆盖股票，因此此处的资产池已经以新闻覆盖为条件——这本身就是一种选择。此处
# 未评估文本信号在更长期限、更广资产池中，或与价格特征结合时是否有效；这些问题属于第 12 章的内容。

# %% tags=[]
# 保存运行元数据，以便复现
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
