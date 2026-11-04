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
# <a id="signal-evaluation-ic-quantiles-and-spreads"></a>
#
# # 信号评估：IC、分位数组合与价差
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.3 节 - 以特征和标签评估开展候选筛选
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 使用信息系数（IC）分析、分位数组合收益和价差指标，
# 演示**单因子评估**。核心问题是：“该因子是否具有横截面预测力，
# 其有效预测期限是多少？”
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算横截面 IC，并理解其时间序列性质
# 2. 解读 IC、ICIR 以及经 HAC 调整的显著性
# 3. 分析分位数组收益、价差以及分位数组收益序列的单调性
# 4. 比较不同期限，并正确注意收益重叠问题
# 5. 衡量换手率和信号半衰期
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用案例研究存储中的**真实 ETF 数据**，
# 本 notebook 不使用合成数据。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `02_preprocessing_pipeline`：了解与数据切分相匹配的预处理概念，这些概念是**按折评估**中 IC 评估的基础。
# - `03_label_methods`：提供用作 `y_true` 的前瞻收益标签。
# - 熟悉秩相关（Spearman）和滚动前推交叉验证。

# %%
"""信号评估：IC 分析、五分位组合价差与 alpha 信号分类诊断。"""

from __future__ import annotations

import json

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.binary_metrics import (
    binary_classification_report,
    wilson_score_interval,
)
from ml4t.diagnostic.metrics import cross_sectional_ic, pooled_ic
from ml4t.diagnostic.signal import analyze_signal
from plotly.subplots import make_subplots
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from data import load_etfs
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 时会激活 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
# 根据章节目录解析，而非根据工作目录解析：运行器会将 cwd 设为章节目录，
# 因此使用仓库相对路径的字面量会让出版图表文件多写入一层目录，
# 而书籍图表流水线仍会读取目标路径中的旧副本。
OUTPUT_DIR = get_chapter_dir(7) / "output"
START_DATE = "2006-01-01"
MAX_SYMBOLS = 0
N_PERMUTATIONS = 1000
DECAY_HORIZONS = (1, 2, 3, 5, 7, 10, 15, 21, 42)
N_SPLITS = 8

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="data-contract"></a>
#
# ## 数据契约
#
# 信号分析需要两个符合指定数据结构的 DataFrame：
#
# **因子面板**：
# - `timestamp`：决策日期
# - `symbol`：资产标识
# - `factor` 或其他信号字段：因子取值
#
# **价格面板**：
# - `timestamp`：与因子面板一致
# - `symbol`：与因子面板一致
# - `close` 或 `price`：收盘价
#
# `ml4t-diagnostic` 使用 ASOF 连接对齐两个面板，
# 并在各决策时点计算前瞻收益。

# %%
# 加载真实 ETF 数据
etfs = load_etfs()
print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %% [markdown]
# <a id="preparing-factor-and-price-panels"></a>
#
# ## 准备因子面板和价格面板
#
# 这里计算一个简单的动量因子，即 21 日收益率，
# 并将数据整理为 `analyze_signal()` 所需格式。

# %% [markdown]
# 下方因子是 21 日收益率，仅用作教学示例。生产环境中的因子来自第 8 章的特征处理流程。

# %%
if START_DATE != "2006-01-01":
    etfs = etfs.filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
if MAX_SYMBOLS > 0:
    keep = sorted(etfs["symbol"].unique().to_list())[:MAX_SYMBOLS]
    etfs = etfs.filter(pl.col("symbol").is_in(keep))

# 按资产计算 21 日动量
factor_df = (
    etfs.sort(["symbol", "timestamp"])
    .with_columns(
        [(pl.col("close") / pl.col("close").shift(21).over("symbol") - 1).alias("factor")]
    )
    .filter(pl.col("factor").is_not_null())
    .select(["timestamp", "symbol", "factor"])
)

# 价格面板
prices_df = etfs.select(["timestamp", "symbol", "close"]).rename({"close": "price"})

print(f"Factor panel: {factor_df.shape}")
print(f"Price panel: {prices_df.shape}")
print("Factor summary:")
display(factor_df.select("factor").describe())

# %%
# 计算前瞻收益，供下方按折评估和二元分类部分复用。
eval_df = (
    factor_df.join(prices_df, on=["timestamp", "symbol"], how="inner")
    .sort(["symbol", "timestamp"])
    .with_columns(
        fwd_21d=(pl.col("price").shift(-21).over("symbol") / pl.col("price") - 1),
    )
    .filter(pl.col("fwd_21d").is_not_null())
)
print(f"\nEvaluation panel: {eval_df.shape} (factor + 21D forward returns)")

# %% [markdown]
# <a id="correctness-screens"></a>
#
# ### 正确性检查
#
# 评估预测能力之前，先确认因子符合既定流程、可以使用。章节中的*正确性检查*部分规定了四项检查；
# 这里演示覆盖率和陈旧性检查。使用基本面或第三方数据时（第 8—10 章），时点/滞后期一致性和掩码对齐至关重要；
# 对于根据价格计算的动量信号，这两项自然满足。

# %% [markdown]
# **覆盖率**指因子值非空的（日期，资产）对所占比例，并分别报告整体值和逐日期数值。

# %%
all_pairs = prices_df.select("timestamp", "symbol").unique()
factor_pairs = factor_df.select("timestamp", "symbol").unique()
coverage = len(factor_pairs) / len(all_pairs)

# 逐日覆盖率：有因子值的资产数 / 资产总数
daily_coverage = (
    all_pairs.join(factor_df, on=["timestamp", "symbol"], how="left")
    .group_by("timestamp")
    .agg(
        total=pl.len(),
        has_factor=pl.col("factor").is_not_null().sum(),
    )
    .with_columns(coverage=(pl.col("has_factor") / pl.col("total")))
    .sort("timestamp")
)

print("=== Correctness Screen: Coverage ===\n")
print(f"Overall coverage: {coverage:.1%}")
print(
    f"Per-date coverage - min: {daily_coverage['coverage'].min():.1%}, "
    f"median: {daily_coverage['coverage'].median():.1%}, "
    f"max: {daily_coverage['coverage'].max():.1%}"
)
print("\nNote: Coverage < 100% is expected - momentum requires 21 days of history,")
print("so new listings lack factor values during their first 21 trading days.")

# %% [markdown]
# **陈旧性**用于检查因子是否按定义所要求的频率更新。根据价格计算的动量信号应在每个交易时段都产生新值，
# 因此，如果变化率明显低于 1，问题更可能出在数据缺口，而非信号本身。

# %%
staleness = (
    factor_df.sort(["symbol", "timestamp"])
    .with_columns(
        factor_change=(pl.col("factor") != pl.col("factor").shift(1).over("symbol")).cast(pl.Int32)
    )
    .group_by("symbol")
    .agg(
        n_obs=pl.len(),
        n_changes=pl.col("factor_change").sum(),
    )
    .with_columns(change_rate=(pl.col("n_changes") / pl.col("n_obs")))
)

median_change_rate = staleness["change_rate"].median()
min_change_rate = staleness["change_rate"].min()

print("\n=== Correctness Screen: Staleness ===\n")
print(f"Median daily change rate: {median_change_rate:.1%}")
print(f"Min change rate (worst asset): {min_change_rate:.1%}")
if median_change_rate > 0.9:
    print("[PASS] Factor updates daily as expected for a price-derived signal.")
else:
    print("[WARNING] Some assets show stale factor values - investigate data gaps.")

# %% [markdown]
# <a id="information-coefficient-ic-analysis"></a>
#
# ## 信息系数（IC）分析
#
# IC 衡量信号与前瞻收益之间的**横截面**秩相关：
#
# $$IC_t = \text{Spearman}(\text{signal}_{t}, \text{return}_{t \to t+h})$$
#
# 相关系数在每个时点 $t$ 的资产横截面上计算。

# %%
# 运行信号分析
PERIODS = (1, 5, 21)  # 前瞻收益期限（天）
QUANTILES = 5  # 五分位组分析

result = analyze_signal(
    factor_df,
    prices_df,
    periods=PERIODS,
    quantiles=QUANTILES,
    ic_method="spearman",  # 秩相关，对离群值较稳健
    date_col="timestamp",
    asset_col="symbol",
)

print("Signal analysis complete")
print(f"Assets: {result.n_assets}, Dates: {result.n_dates}")

# %%
# 各预测期限的信息系数
ic_rows = []
for period in PERIODS:
    period_key = f"{period}D"
    ic_mean = result.ic.get(period_key, float("nan"))
    icir = result.ic_ir.get(period_key, float("nan"))
    t_stat = result.ic_t_stat.get(period_key, float("nan"))
    p_value = result.ic_p_value.get(period_key, float("nan"))
    sig = "***" if p_value < 0.01 else "**" if p_value < 0.05 else "*" if p_value < 0.10 else ""
    ic_rows.append(
        {
            "horizon": period_key,
            "mean_ic": round(ic_mean, 4),
            "icir": round(icir, 3),
            "t_stat": round(t_stat, 2),
            "p_value": round(p_value, 4),
            "sig": sig,
        }
    )

ic_summary = pl.DataFrame(ic_rows)
ic_summary

# %% [markdown]
# <a id="two-ic-conventions-pooled-vs-cross-sectional"></a>
#
# ### 两种 IC 口径：汇总与横截面
#
# 库同时提供两种口径；对排序策略而言，二者的区别非常重要：
#
# - **`pooled_ic`**：对**所有（日期，资产）**观测计算一个全局 Spearman 相关系数。它把*哪些日期表现较好*与*同一天内哪些资产排序正确*
#   混为一谈，并且会受到收益时间序列均值变化的影响。
# - **`cross_sectional_ic`**：先逐日期计算 Spearman 相关系数，再对日期取平均。它只衡量多空策略能够变现的每日排序能力，
#   并基于逐日期序列给出 ICIR、t 统计量和 p 值。
#
# 第 14 章统一采用横截面口径。同一数据上的两种结果可能相差很大：根据收益的市场状态结构，汇总口径可能高估或低估相关强度。

# %%
# 从 eval_df 构建 21 日期限的 `(date, symbol, y_pred, y_true)` 数据框
ic_frame = eval_df.select(
    [
        pl.col("timestamp").alias("date"),
        pl.col("symbol"),
        pl.col("factor").alias("y_pred"),
        pl.col("fwd_21d").alias("y_true"),
    ]
).drop_nulls()

ic_pooled = pooled_ic(ic_frame["y_pred"], ic_frame["y_true"], method="spearman")
ic_xs = cross_sectional_ic(
    ic_frame,
    ic_frame,
    pred_col="y_pred",
    ret_col="y_true",
    date_col="date",
    entity_col="symbol",
    method="spearman",
    min_obs=5,
)

print(f"pooled_ic           : {ic_pooled:.4f}  (one global Spearman)")
print(
    f"cross_sectional_ic  : {ic_xs['ic_mean']:.4f}  "
    f"(mean of {ic_xs['n_periods']} daily Spearmans; "
    f"t={ic_xs['ic_t']:.2f}, p={ic_xs['p_value']:.4f})"
)

# %% [markdown]
# <a id="interpreting-an-ic-magnitude"></a>
#
# ### 如何解读 IC 幅度
#
# 解读平均 IC 时，合适的参照不是醒目的均值本身，而是该均值的标准误。标准误由每日 IC 序列中的期数 $T$ 和该序列的离散程度决定：
#
# $$\text{SE}(\bar{\text{IC}}) \approx \frac{\sigma_{\text{IC}}}{\sqrt{T}}$$
#
# 因此，同一个点估计值所代表的证据会随 $\sigma_{\text{IC}}$ 和 $T$ 而大不相同。下方单元固定 $\bar{\text{IC}}$，
# 分别采用三组样本量和离散程度计算置信区间，读者可以核对并重新运行这些计算。

# %% tags=["results"]
IC_SCENARIO_MEAN = 0.02  # 固定醒目的 IC 均值，比较三种情形
IC_SCENARIOS = (
    ("ten years, tight daily IC", 2_500, 0.05),
    ("ten years, wide daily IC", 2_500, 0.30),
    ("one year, wide daily IC", 250, 0.30),
)
Z_95 = 1.96

print(f"Mean IC held at {IC_SCENARIO_MEAN} in every row; only T and sigma move.\n")
print(f"{'scenario':<28}{'T':>7}{'sigma':>8}{'SE':>9}{'95% CI':>20}")
print("-" * 72)
for label, T, sigma in IC_SCENARIOS:
    se = sigma / np.sqrt(T)
    lo, hi = IC_SCENARIO_MEAN - Z_95 * se, IC_SCENARIO_MEAN + Z_95 * se
    print(f"{label:<28}{T:>7,}{sigma:>8.2f}{se:>9.4f}{f'[{lo:+.3f}, {hi:+.3f}]':>20}")

# %% [markdown]
# 同一个醒目的数值在第一行明显大于零；在第二行虽大于零，却无法说明信号尾部表现；在第三行则与零无法区分。因此，报告日均 IC 时，
# 必须同时给出置信区间（或 $t$ 统计量），最好也报告每日序列的离散程度。
#
# **ICIR** $= \bar{\text{IC}} / \sigma_{\text{IC}}$ 是信号层面与信息比率相对应的指标：当每日 IC 序列不存在自相关时，
# $t \approx \text{ICIR} \times \sqrt{T}$；在更现实的相关情形下，则使用经 HAC 调整的 $t$ 统计量。
#
# 接下来打印的区间来自股票因子研究文献中、针对多年期每日再平衡横截面研究的典型量级。它们是上方标准误计算的起点，不能单独解读；
# 这些数值放在明确声明的表格中，因此下方代码可以使用与正文相同的数值进行评价。

# %% tags=["results"]
IC_BANDS = (
    (
        0.02,
        "at or below the daily-IC noise floor on multi-year samples; the SE alone often spans it",
    ),
    (0.04, "detectable on 5-to-10-year samples at the dispersions seen in published studies"),
    (
        0.06,
        "comparable to documented equity-factor effects such as momentum or short-term reversal",
    ),
    (
        0.10,
        "above most factor-zoo benchmarks; the question is whether it survives expanding-window evaluation",
    ),
    (
        float("inf"),
        "outside the published academic range; the prior is leakage or label corruption until ruled out",
    ),
)


def ic_band(ic: float) -> str:
    """返回绝对平均 IC 所属的文献区间。"""
    for upper, description in IC_BANDS:
        if abs(ic) < upper:
            return description
    return IC_BANDS[-1][1]


print("Reference bands for |mean IC| (equity-factor literature):")
lower = 0.0
for upper, description in IC_BANDS:
    edge = "and above" if upper == float("inf") else f"to {upper:.2f}"
    print(f"  {lower:.2f} {edge:<12} {description}")
    lower = upper

print(f"\nThis factor's 21-day mean IC: {result.ic.get('21D', float('nan')):.4f}")
print(f"  falls in: {ic_band(result.ic.get('21D', float('nan')))}")

# %% [markdown]
# 每日 IC 序列以较低不透明度绘制在两条滚动均值之后。以当前样本量来看，原始序列形成了一条实心带，单独看不出可读的结构；
# 可用于判断的是平滑后的水平是否偏离零，而两个窗口则可以检验在更长的平均区间下，这种偏离是否仍然存在。

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Daily IC, 21-day horizon", "Distribution of daily IC"]
)

# 获取 21 日 IC 序列
ic_21d = result.ic_series.get("21D", [])
if ic_21d:
    # 原始序列仅作背景：5,000 个相互重叠的日度观测绘制后会形成一条实心带。
    fig.add_trace(
        go.Scatter(
            y=ic_21d,
            mode="lines",
            name="Daily IC",
            line=dict(color=COLORS["neutral"], width=0.4),
            opacity=0.25,
        ),
        row=1,
        col=1,
    )

    ic_series = pl.Series(ic_21d)
    for window, color, width in ((63, COLORS["amber"], 1.5), (252, COLORS["blue"], 2.0)):
        fig.add_trace(
            go.Scatter(
                y=ic_series.rolling_mean(window_size=window).to_list(),
                mode="lines",
                name=f"{window}-day mean",
                line=dict(color=color, width=width),
            ),
            row=1,
            col=1,
        )

    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1)

    # 分布
    fig.add_trace(
        go.Histogram(x=ic_21d, nbinsx=30, name="IC Distribution", marker_color=COLORS["blue"]),
        row=1,
        col=2,
    )

    mean_ic = np.mean(ic_21d)
    fig.add_vline(x=mean_ic, line_dash="dash", line_color=COLORS["negative"], row=1, col=2)

fig.update_xaxes(title_text="Trading day (index, chronological)", row=1, col=1)
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
fig.update_layout(
    height=350, showlegend=True, title_text="Daily cross-sectional IC of the momentum factor"
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel plots the daily cross-sectional IC against a "
        "chronological index of roughly five thousand trading days. The raw series is a "
        "faint grey band filling the range from about minus 0.9 to plus 0.9 with no "
        "visible trend, and two rolling means are drawn over it. The shorter amber mean "
        "swings within roughly a fifth of a correlation unit either side of zero; the "
        "longer navy mean is flatter still and stays inside about half that. Neither "
        "settles at a level away from zero anywhere in the sample. The right panel is a "
        "histogram of the same "
        "daily values: a broad, roughly symmetric bell centred on zero and running out to "
        "about plus and minus 0.8, with a dashed red line marking the mean sitting "
        "essentially on the zero gridline."
    ),
)

# %% [markdown]
# <a id="publication-figure-artifact"></a>
#
# ### 出版图表中间产物
#
# 书中的 IC 时间序列图读取紧凑 NumPy 中间产物，
# 因此修改图表格式时无需重新加载 ETF 面板或计算日度横截面 IC。

# %% [markdown]
# 下方的日期-IC 对按原生时间戳排序，而不是按时间戳的字符串形式排序。只有补零的 ISO 格式字符串才能保证字典序排序正确；
# 使用其他格式时，字典序排序会在不报错的情况下改变序列顺序。

# %%
ic_pairs: list[tuple[object, float]] = []
for date_df in eval_df.partition_by("timestamp"):
    if len(date_df) < 20:
        continue
    corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
    if not np.isnan(corr):
        ic_pairs.append((date_df["timestamp"][0], float(corr)))

ic_pairs.sort(key=lambda t: t[0])
ic_dates_for_figure = [str(ts) for ts, _ in ic_pairs]
ic_values_arr = np.array([v for _, v in ic_pairs])

rolling_window = 63
rolling_ic_for_figure = np.full_like(ic_values_arr, np.nan)
for i in range(rolling_window, len(ic_values_arr)):
    rolling_ic_for_figure[i] = np.mean(ic_values_arr[i - rolling_window : i])

min_train = int(len(ic_dates_for_figure) * 0.3)
test_size = 252
fold_boundaries_for_figure = ic_dates_for_figure[min_train::test_size]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
figure_7_3_artifact = OUTPUT_DIR / "figure_7_3_ic_time_series_with_folds.npz"
np.savez(
    figure_7_3_artifact,
    ic_dates=np.array(ic_dates_for_figure),
    ic_values=ic_values_arr,
    rolling_ic=rolling_ic_for_figure,
    fold_boundaries=np.array(fold_boundaries_for_figure),
)
print(f"Wrote publication figure artifact: {figure_7_3_artifact}")

# %% [markdown]
# <a id="quantile-analysis"></a>
#
# ## 分位数分析
#
# 按信号分位组检查收益，以评估**单调性**，即信号越高是否收益越高，
# 以及最高与最低分位组之间的收益差。

# %%
# 分位数组合收益
print("\n=== Mean Returns by Quantile ===\n")

for period in PERIODS:
    period_key = f"{period}D"
    quantile_rets = result.quantile_returns.get(period_key, {})

    if quantile_rets:
        print(f"{period_key} Forward Returns:")
        for quantile in sorted(quantile_rets.keys()):
            ret = quantile_rets[quantile]
            bar = "█" * int(abs(ret) * 500)  # 简易文本条形图
            sign = "+" if ret >= 0 else ""
            print(f"  Q{quantile}: {sign}{ret:.4%} {bar}")
        print()

# %%
# 展示分位数组合收益
fig = make_subplots(
    rows=1,
    cols=len(PERIODS),
    subplot_titles=[f"{p}D Forward Returns" for p in PERIODS],
    horizontal_spacing=0.12,
)

for i, period in enumerate(PERIODS, 1):
    period_key = f"{period}D"
    period_returns = result.quantile_returns.get(period_key, {})

    if period_returns:
        quantiles = [f"Q{q}" for q in sorted(period_returns.keys())]
        returns = [period_returns[q] for q in sorted(period_returns.keys())]

        fig.add_trace(
            go.Bar(
                x=quantiles,
                y=returns,
                name=period_key,
                showlegend=False,
                marker_color=[COLORS["amber"] if v < 0 else COLORS["blue"] for v in returns],
            ),
            row=1,
            col=i,
        )

for i in range(1, len(PERIODS) + 1):
    fig.update_xaxes(title_text="Quantile", row=1, col=i)
    fig.update_yaxes(tickformat=".2%", row=1, col=i)
# 共享 y 轴标题只放在第一个面板上，避免轴标题与相邻面板的柱形重叠；每个面板仍保留自己的（逐期限）刻度范围。
fig.update_yaxes(title_text="Mean forward return", row=1, col=1)
fig.update_layout(title="Mean forward return by signal quantile, three horizons", height=350)
show_plotly_with_alt(
    fig,
    alt=(
        "Three bar panels, one per forward-return horizon, each showing the mean forward "
        "return of the five signal quantiles from Q1 to Q5. Every bar in every panel is "
        "positive, so all five quantiles earned money over the sample. The ordering does "
        "not follow the signal: in the one-day panel Q1 is the tallest bar and Q4 the "
        "shortest; in the five-day panel the bars fall from Q1 to Q4 and tick up at Q5; in "
        "the twenty-one-day panel the five bars are nearly level with Q5 the lowest. "
        "Each panel carries its own vertical scale, so the heights are comparable within a "
        "panel and not across panels."
    ),
)

# %% [markdown]
# 三个面板中的柱形都没有随分位数上升；在最短期限下，它们反而下降——信号最低分位组收益最高。若按直觉构造多空组合，就会做空表现更好的那一端。
# 下方的价差和单调性数值会对此进行量化，首先应关注其符号。

# %%
# 价差与单调性分析
spread_rows = []
for period in PERIODS:
    period_key = f"{period}D"
    spread = result.spread.get(period_key, float("nan"))
    t_stat = result.spread_t_stat.get(period_key, float("nan"))
    mono = result.monotonicity.get(period_key, float("nan"))
    spread_rows.append(
        {
            "horizon": period_key,
            "spread_pct": round(spread * 100, 4),
            "t_stat": round(t_stat, 2),
            "monotonicity_rho": round(mono, 3),
        }
    )

spread_summary = pl.DataFrame(spread_rows)
spread_summary

# %% [markdown]
# <a id="monotonicity-interpretation"></a>
#
# ### 单调性解读
#
# `analyze_signal` 将单调性报告为**分位数排名与各组平均收益之间的 Spearman 秩相关系数**，取值范围为 $-1$ 到 $+1$：$+1$ 表示
# 分位数组收益序列完全递增，$-1$ 表示完全递减，$0$ 表示完全没有秩相关。该指标是相关系数，而不是百分比，因此下方也按相关系数报告。
#
# 这与下文按折部分计算的统计量不同；后者是*相邻分位数组收益上升的比例*，取值范围为 $0$ 到 $1$。二者以不同方式回答同一个问题，
# 但量纲不同；同时出现时会分别标明名称。
#
# 下方区间评价排序的**强度**，因此解读的是绝对值。符号是另一项独立信息，而且在这里更重要：排序很强但方向错误的信号不是弱信号，而是反向信号，
# 二者要求采取相反的操作。区间保存在明确声明的表格中，确保代码应用的判断标准与正文一致。

# %% tags=["results"]
MONOTONICITY_BANDS = (
    (0.60, "weak ordering; consider a non-linear model"),
    (0.80, "moderate ordering; may work as a long-short book"),
    (1.01, "strong, consistent ordering"),
)


def monotonicity_band(value: float) -> str:
    """返回单调性 ρ 的幅度所属的强度区间。"""
    for upper, description in MONOTONICITY_BANDS:
        if abs(value) < upper:
            return description
    return MONOTONICITY_BANDS[-1][1]


lower = 0.0
print("Reference bands for |rho| (ordering strength; the sign is read separately):")
for upper, description in MONOTONICITY_BANDS:
    print(f"  {lower:.2f} to {min(upper, 1.0):.2f}  {description}")
    lower = upper

print()
for period in PERIODS:
    mono = result.monotonicity.get(f"{period}D", float("nan"))
    direction = "as signalled" if mono > 0 else "inverted" if mono < 0 else "flat"
    print(f"  {period}D: {mono:+.2f}  {direction}, {monotonicity_band(mono)}")

# %% [markdown]
# <a id="horizon-comparison"></a>
#
# ## 期限比较
#
# 比较不同前瞻收益期限下的 IC，以识别信号的适宜持有期。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean IC by horizon", "ICIR by horizon"])

horizons = list(PERIODS)
ics = [result.ic.get(f"{h}D", float("nan")) for h in horizons]
icirs = [result.ic_ir.get(f"{h}D", float("nan")) for h in horizons]

# IC 图（色盲友好配色：蓝色/琥珀色）
fig.add_trace(
    go.Bar(
        x=[f"{h}D" for h in horizons],
        y=ics,
        name="Mean IC",
        marker_color=[COLORS["blue"] if v > 0 else COLORS["amber"] for v in ics],
    ),
    row=1,
    col=1,
)

# ICIR 图
icir_colors = [
    COLORS["blue"] if v > 0.5 else COLORS["slate"] if v > 0 else COLORS["amber"] for v in icirs
]
fig.add_trace(
    go.Bar(x=[f"{h}D" for h in horizons], y=icirs, name="ICIR", marker_color=icir_colors),
    row=1,
    col=2,
)

fig.add_hline(y=0.5, line_dash="dash", line_color=COLORS["neutral"], row=1, col=2)

fig.update_xaxes(title_text="Horizon", row=1, col=1)
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.update_xaxes(title_text="Horizon", row=1, col=2)
fig.update_yaxes(title_text="ICIR", row=1, col=2)
fig.update_layout(
    height=350, showlegend=False, title_text="Mean IC and ICIR across the three evaluated horizons"
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two bar panels over the same three horizons, one day, five days and twenty-one "
        "days. The left panel plots mean IC: the one-day and five-day bars hang below "
        "zero in amber, the five-day the longer of the two, and the twenty-one-day bar "
        "rises just above zero in navy. The whole vertical range spans less than one "
        "hundredth of a correlation unit. The right panel plots ICIR on an axis whose top "
        "is a dashed reference line; all three bars are so close to zero that they read as "
        "a flat line along the baseline, nowhere near that reference."
    ),
)

# %% [markdown]
# 应结合两个面板解读。左侧面板的柱形随期限改变符号，容易让人讲出“反转逐渐转为动量”的故事；右侧面板表明，左图整体都处于噪声范围内，
# 因为接近零的 ICIR 意味着每日 IC 序列的标准差比均值大几个数量级。以当前数值大小来看，这种符号模式并不是一项发现。

# %% [markdown]
# <a id="overlapping-returns-warning"></a>
#
# ### 前瞻收益重叠提示
#
# 比较不同期限的 IC 时，需要注意：**期限越长，前瞻收益的重叠越严重**，
# 从而在 IC 序列中引入自相关。
#
# 例如，相邻日期的 21 日前瞻收益有 20 天重叠。这意味着：
#
# 1. 期限越长，**IC 序列的自相关越强**
# 2. 未做 HAC 调整时，**标准误会被低估**
# 3. **跨期限比较 IC 必须谨慎**：长期限 IC 更高可能只是标签重叠造成，
#    并不代表预测力更强
#
# **建议做法**：使用 `analyze_signal` 提供的 HAC 调整 t 统计量，
# 并审慎对待随期限单调上升的 IC。

# %% [markdown]
# <a id="ic-decay-analysis"></a>
#
# ### IC 衰减分析
#
# IC 衰减决定最佳再平衡频率：若信号的 IC 在一周内减半，就不应持有一个月。我们在更细的期限网格上计算 IC，以估计信号的有效期限。
#
# 仅当半峰值交点出现在峰值**之后**时，才绘制下方的半峰值标记。若从最短期限开始搜索，只要曲线整体上升，标记就会落在第一个网格点上；
# 这与衰减恰好相反，却会让读者误以为信号正在衰减。如果在整个网格范围内 IC 都没有回落（即峰值位于最长的期限），则完全不绘制标记。

# %%
# 在更细的期限网格上计算 IC（一次调用即可批量处理所有期限）
decay_horizons = DECAY_HORIZONS

decay_result = analyze_signal(
    factor_df,
    prices_df,
    periods=decay_horizons,
    quantiles=3,
    ic_method="spearman",
    date_col="timestamp",
    asset_col="symbol",
)
decay_ics = [decay_result.ic.get(f"{h}D", float("nan")) for h in decay_horizons]

# %%
# 绘制 IC 衰减曲线
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=decay_horizons,
        y=decay_ics,
        mode="lines+markers",
        name="Mean IC",
        line=dict(width=2),
    )
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])

# 从峰值之后开始搜索交点；详见此图上方的说明。
peak_idx = int(np.argmax(decay_ics))
peak_ic = decay_ics[peak_idx]
half_ic = peak_ic / 2
crossing = None
if peak_ic > 0:
    for i in range(peak_idx + 1, len(decay_ics)):
        if decay_ics[i] < half_ic:
            crossing = decay_horizons[i]
            break
if crossing is not None:
    fig.add_vline(
        x=crossing,
        line_dash="dot",
        line_color=COLORS["negative"],
        annotation_text=f"IC below half its peak by day {crossing}",
    )

fig.update_layout(
    title="Mean IC against forward-return horizon",
    xaxis_title="Forward return horizon (days)",
    yaxis_title="Mean IC (Spearman)",
    height=350,
)
show_plotly_with_alt(
    fig,
    alt=(
        "A line with markers showing mean IC against forward-return horizon over a grid "
        "running from one to forty-two days. The whole vertical range spans less than "
        "one hundredth of a correlation unit. The line starts negative at the shortest "
        "horizons, reaches its lowest point around five days, climbs through the dashed "
        "zero line between ten and fifteen days, dips slightly at twenty-one and ends at "
        "its highest point at forty-two days. There is no peak followed by decay: the "
        "profile is still rising where the grid stops."
    ),
)

# %% [markdown]
# **解读**：期限-IC 曲线可用于选择再平衡频率——若信号清晰衰减，就应在 IC 达峰值附近再平衡，并在其减弱前停止持有。但这个因子*没有*显示出这种衰减。
# 上方打印的各期限 IC 都只在零附近相差几个千分点，没有一个在统计上显著异于零；而且曲线在网格中最长的期限仍在上升，并未从峰值回落。
# 半峰值标记只在峰值*之后*存在交点时绘制，因此这条曲线上没有可标记的位置；若把标记放在第一个期限，就会把衰减方向描述反了。准确的解读是：
# 在这个资产池中，该因子没有可利用的横截面期限结构。

# %% [markdown]
# <a id="turnover-analysis"></a>
#
# ## 换手率分析
#
# 换手率过高会通过交易成本侵蚀收益。即使 IC 较高，
# 换手率过大的信号在扣除成本后也可能无法盈利。

# %%
# 换手率指标
print("\n=== Turnover Analysis ===\n")

if result.turnover:
    print("Mean Turnover by Period:")
    for period_key, turnover in result.turnover.items():
        print(f"  {period_key}: {turnover:.1%}")
else:
    print("Turnover: Not computed")

if result.autocorrelation:
    print(
        f"\nSignal Autocorrelation (lag 1-5): {[f'{ac:.3f}' for ac in result.autocorrelation[:5]]}"
    )
else:
    print("\nAutocorrelation: Not computed")

if result.half_life:
    print(f"\nSignal Half-Life: {result.half_life:.1f} periods")

    # 结果解读
    if result.half_life < 5:
        print("  Interpretation: Fast decay - requires frequent rebalancing")
    elif result.half_life < 20:
        print("  Interpretation: Moderate decay - weekly rebalancing appropriate")
    else:
        print("  Interpretation: Slow decay - monthly rebalancing sufficient")

# %% [markdown]
# <a id="turnover-and-costs"></a>
#
# ### 换手率与成本
#
# 一个简单的成本调整 IC（Grinold 近似）为：
#
# $$IC_{net} \approx IC - \frac{c \times \text{turnover}}{E[r]}$$
#
# 其中 $c$ 是一轮完整交易的交易成本，$E[r]$ 是预期收益。对大多数股票策略而言，每月或更频繁地将整个组合换仓，会显著侵蚀 alpha。

# %% [markdown]
# <a id="break-even-cost-analysis"></a>
#
# ### 盈亏平衡成本分析
#
# 可行性检查需要回答：**该信号能否覆盖交易成本？**
#
# 这里比较预期价差（最高与最低分位组的收益差）与实现该价差所需的成本。
# 如果双边成本超过预期收益优势，则该信号在当前再平衡频率下不具备可交易性。

# %%
# 盈亏平衡成本分析
print("\n=== Break-Even Cost Analysis ===\n")

    # 获取 21 日价差和换手率
spread_21d = result.spread.get("21D", float("nan"))
turnover_21d = result.turnover.get("21D", 0.5) if result.turnover else 0.5  # 默认为 50%

    # 定义成本假设；对美股采用保守估计
    # 假设应与交易配置中的成本模型一致
COST_ASSUMPTIONS = {
    "spread_bps": 10,  # 半价差，单位为基点
    "commission_bps": 5,  # 单边佣金
    "market_impact_bps": 10,  # 预期市场冲击
}

round_trip_cost = (
    2 * COST_ASSUMPTIONS["spread_bps"]
    + 2 * COST_ASSUMPTIONS["commission_bps"]
    + 2 * COST_ASSUMPTIONS["market_impact_bps"]
) / 10000  # 转为小数

print("Cost Assumptions (per leg):")
print(f"  Spread:        {COST_ASSUMPTIONS['spread_bps']} bps")
print(f"  Commission:    {COST_ASSUMPTIONS['commission_bps']} bps")
print(f"  Market impact: {COST_ASSUMPTIONS['market_impact_bps']} bps")
print(f"  Round-trip:    {round_trip_cost * 10000:.0f} bps ({round_trip_cost:.2%})")

# %%
# 计算成本调整后的价差
expected_turnover_per_period = turnover_21d * 2  # 多空两端
cost_drag = round_trip_cost * expected_turnover_per_period

cost_adjusted_spread = spread_21d - cost_drag

print("\n21D Signal Analysis:")
print(f"  Raw spread:            {spread_21d:.2%}")
print(f"  Expected turnover:     {expected_turnover_per_period:.0%}")
print(f"  Cost drag per period:  {cost_drag:.2%}")
print(f"  Cost-adjusted spread:  {cost_adjusted_spread:.2%}")

# 计算盈亏平衡成本
if spread_21d > 0:
    break_even_cost = spread_21d / expected_turnover_per_period
    print(f"  Break-even cost:       {break_even_cost * 10000:.0f} bps")

    if cost_adjusted_spread > 0:
        print("\n[PASS] Signal survives cost assumptions")
    else:
        print("\n[WARNING] Signal does not survive cost assumptions at this turnover")
        print("   Consider: longer horizon, lower turnover, or reduced position sizing")
else:
    print("\n[WARNING] Negative spread - signal direction may be inverted")

# %% [markdown]
# <a id="feasibility-guidelines"></a>
#
# ### 可行性检查指引
#
# 章节的*初步可行性检查*部分规定了三项信号可行性检查：
#
# 1. **换手率代理指标**：衡量 top-k 集合的进入和退出比例，见上文
# 2. **盈亏平衡成本检查**：将价差与保守成本估计比较
# 3. **容量提示**：按流动性分组重新计算 IC，第 8 章处理
#
# **注意**：按流动性分组分析需要平均成交量、买卖价差等真实市场微观结构数据，
# 当前示例因子不具备这些信息。第 8 章将使用真实案例数据演示该检查。

# %% [markdown]
# <a id="fold-aware-evaluation"></a>
#
# ## 按数据折评估
#
# **注意**：上述 IC 将所有日期合并为一个统计量，但真实交易策略必须通过滚动前推验证，
# 在**样本外**数据上评估。本节演示逐折计算 IC。
#
# <a id="why-folds-matter"></a>
#
# ### 为什么必须逐折评估
#
# 全局 IC 可能产生误导，原因包括：
# 1. **依赖市场状态**：部分时期 IC 很高，其他时期可能为零
# 2. **前视污染**：在全量数据上调参会泄漏未来信息
# 3. **过拟合识别**：各折的 IC 一致，才说明信号较稳健
#
# 正文要求**逐折**计算 IC，并报告折级统计量的分布，
# 而不能只报告汇总均值。

# %% [markdown]
# 下方的切分采用扩展窗口：使用切分点之前的所有数据训练，再对之后的时段进行测试。


# %%
def create_walk_forward_splits(
    dates: list, n_splits: int = 5, min_train_pct: float = 0.2, test_periods: int = 63
) -> list[tuple[list, list]]:
    """创建滚动前推交叉验证切分。

    参数：
        dates：已排序的唯一日期
        n_splits：测试折的数量
        min_train_pct：训练数据占全量数据的最低比例
        test_periods：每个测试折包含的期数

    返回：
        `(train_dates, test_dates)` 元组列表
    """
    n_dates = len(dates)
    min_train = int(n_dates * min_train_pct)

    splits = []
    for i in range(n_splits):
        # 测试窗口
        test_start = min_train + i * test_periods
        test_end = min(test_start + test_periods, n_dates)

        if test_start >= n_dates:
            break

        train_dates = dates[:test_start]
        test_dates = dates[test_start:test_end]

        if len(test_dates) > 0:
            splits.append((train_dates, test_dates))

    return splits


# %%
# 为当前数据创建数据切分
unique_dates = sorted(factor_df["timestamp"].unique().to_list())
n_splits = N_SPLITS
test_periods = 63  # 每折约 3 个月

splits = create_walk_forward_splits(
    unique_dates, n_splits=n_splits, min_train_pct=0.3, test_periods=test_periods
)

print(f"Created {len(splits)} walk-forward splits")
print("\nSplit structure:")
for i, (train_dates, test_dates) in enumerate(splits):
    print(f"  Fold {i + 1}: Train {len(train_dates)} days, Test {len(test_dates)} days")
    print(f"           Train: {train_dates[0]} to {train_dates[-1]}")
    print(f"           Test:  {test_dates[0]} to {test_dates[-1]}")

# %% [markdown]
# <a id="compute-per-fold-ic"></a>
#
# ### 逐折计算 IC
#
# 每折的 IC 只在**测试期**计算。这与实盘评估一致：
# 只有在作出预测之后，才能观察未来收益。

# %%
# 按折切分 eval_df；前瞻收益已在上方统一计算。
fold_results = []
evaluated_dates: list = []  # 测试窗口中的全部日期，用于计算同口径 IC

for fold_idx, (train_dates, test_dates) in enumerate(splits):
    test_data = eval_df.filter(pl.col("timestamp").is_in(test_dates))

    if len(test_data) < 100:
        continue

    # 逐日计算横截面 IC，再取均值
    ic_per_date = []
    for date_df in test_data.partition_by("timestamp"):
        if len(date_df) < 10:  # 资产数量过少时，相关系数缺乏解释力
            continue
        corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
        if not np.isnan(corr):
            ic_per_date.append(corr)

    if not ic_per_date:
        continue

    fold_ic = np.mean(ic_per_date)

    # 计算分位数组价差和相邻组排序正确的比例（这不是 analyze_signal 报告的 Spearman ρ；参见上方“单调性解读”）。
    test_with_q = test_data.with_columns(
        quantile=pl.col("factor")
        .rank()
        .over("timestamp")
        .qcut(5, labels=[str(i) for i in range(1, 6)])
        .over("timestamp")
    )
    q_rets = test_with_q.group_by("quantile").agg(pl.col("fwd_21d").mean()).sort("quantile")
    q_vals = q_rets["fwd_21d"].to_list()
    fold_spread = q_vals[-1] - q_vals[0] if len(q_vals) >= 2 else float("nan")
    # 单调性：相邻分位组顺序正确的比例
    if len(q_vals) >= 2:
        diffs = [q_vals[i + 1] - q_vals[i] for i in range(len(q_vals) - 1)]
        fold_step_frac = sum(1 for d in diffs if d > 0) / len(diffs)
    else:
        fold_step_frac = float("nan")

    evaluated_dates.extend(test_dates)
    fold_results.append(
        {
            "fold": fold_idx + 1,
            "test_start": str(test_dates[0]),
            "test_end": str(test_dates[-1]),
            "n_obs": len(test_data),
            "ic": fold_ic,
            "spread": fold_spread,
            "up_step_fraction": fold_step_frac,
        }
    )

# %%
fold_df = pl.DataFrame(fold_results)
print("\n=== Per-Fold IC Results (21D horizon) ===\n")
print(fold_df)

# %%
# 汇总折级统计量
fold_ic_mean = fold_df["ic"].mean()
fold_ic_std = fold_df["ic"].std()
fold_ic_min = fold_df["ic"].min()
fold_ic_max = fold_df["ic"].max()
pct_positive = (fold_df["ic"] > 0).mean() * 100

print("\n=== Fold-Level Summary ===")
print(f"Mean IC:       {fold_ic_mean:.4f}")
print(f"Std IC:        {fold_ic_std:.4f}")
print(f"IC Range:      [{fold_ic_min:.4f}, {fold_ic_max:.4f}]")
print(f"% Folds > 0:   {pct_positive:.0f}%")
print(f"Fold ICIR:     {fold_ic_mean / fold_ic_std:.3f}" if fold_ic_std > 0 else "N/A")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["IC by test fold", "Distribution of fold IC"],
    horizontal_spacing=0.15,
)

# 将测试折的起始日期用作横轴标签，以展示时间背景
fold_labels = [r["test_start"][:7] for r in fold_results]  # 日期标签格式：YYYY-MM

# 使用色盲友好配色：正值为蓝色，负值为琥珀色
fig.add_trace(
    go.Bar(
        x=fold_labels,
        y=[r["ic"] for r in fold_results],
        marker_color=[COLORS["blue"] if r["ic"] > 0 else COLORS["amber"] for r in fold_results],
        name="Fold IC",
    ),
    row=1,
    col=1,
)

# 添加全局均值线
fig.add_hline(
    y=fold_ic_mean,
    line_dash="dash",
    line_color=COLORS["blue"],
    line_width=1.5,
    annotation_text=f"Mean={fold_ic_mean:.3f}",
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=1)

# IC 取值直方图
fig.add_trace(
    go.Histogram(x=[r["ic"] for r in fold_results], nbinsx=10, marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_vline(x=0, line_dash="dot", line_color=COLORS["neutral"], row=1, col=2)
fig.add_vline(x=fold_ic_mean, line_dash="dash", line_color=COLORS["blue"], row=1, col=2)

fig.update_xaxes(title_text="Test Fold Start", row=1, col=1)
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)

fig.update_layout(
    height=400,
    showlegend=False,
    font=dict(size=12),
    title_text="Out-of-sample IC across the walk-forward test folds",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels covering the eight walk-forward test folds, whose start dates run "
        "from early 2012 to late 2013. The left panel is a bar per fold: seven bars stand "
        "above zero in navy and one amber bar hangs below it, the negative fold being much "
        "the shortest of the eight. A dashed line marks the fold mean, well above zero, "
        "and a dotted line marks zero itself. The right panel is a histogram of those "
        "eight values, sparse by construction, with most of the mass just above zero and a "
        "single isolated bar far to the right."
    ),
)

# %% [markdown]
# <a id="interpretation-full-sample-vs-fold-level-ic"></a>
#
# ### 结果解读：全样本 IC 与折级 IC
#
# 最直接的做法，是将全样本 IC 与折级均值进行比较，并把差异归为汇总效应——这些折是样本外的，因此差距看起来像是乐观的全样本数值合理收缩后的结果。
#
# 只有当两个统计量覆盖**相同日期**时，这种解读才成立。我们的统计并非如此。全样本 IC 对面板中的每个日期取平均；折级均值只对测试窗口中的日期取平均。
# 使用上方设定的 `min_train_pct` 和折数后，这些窗口只覆盖样本前部连续的几百个日期——下方打印结果会给出具体跨度和占比。两个数值描述的是不同时期，
# 因此差异既不能归因于汇总，也不能归因于泄漏；从结构上说，各折的 IC 只使用各自测试期的日期，不可能产生这种泄漏。
#
# 解决办法是计算第三个数值：使用相同的横截面 IC，但只保留各折实际评估的日期。这样就能将差距拆成两个部分，分别解释：
#
# | 比较对象 | 分离出的影响 |
# |------------|----------|
# | 折日期范围内的 IC 与全样本 IC | **时期效应**：该窗口是否缺乏代表性？ |
# | 折级均值与折日期范围内的 IC | **汇总效应**：对各折取平均是否会造成变化？ |

# %%
# 同口径统计量：使用相同的逐日期 Spearman 计算方式，仅限各折覆盖日期
fold_window = eval_df.filter(pl.col("timestamp").is_in(evaluated_dates))
fold_window_ics = []
for date_df in fold_window.partition_by("timestamp"):
    if len(date_df) < 10:
        continue
    corr, _ = spearmanr(date_df["factor"].to_numpy(), date_df["fwd_21d"].to_numpy())
    if not np.isnan(corr):
        fold_window_ics.append(corr)
fold_window_ic = float(np.mean(fold_window_ics))

full_sample_ic = result.ic.get("21D", float("nan"))
n_all_dates = eval_df["timestamp"].n_unique()
n_fold_dates = len(fold_window_ics)

print("\n=== Like-for-Like IC Comparison (21D) ===")
print(f"Full-sample cross-sectional IC ({n_all_dates:,} dates): {full_sample_ic:>8.4f}")
print(f"Same statistic, fold dates only ({n_fold_dates:,} dates): {fold_window_ic:>8.4f}")
print(f"Fold-level mean IC              ({n_fold_dates:,} dates): {fold_ic_mean:>8.4f}")
print("\n--- Decomposition of the full-sample vs fold-level gap ---")
print(
    f"Period effect      (fold-date IC - full-sample IC): {fold_window_ic - full_sample_ic:>8.4f}"
)
print(f"Aggregation effect (fold mean    - fold-date IC):   {fold_ic_mean - fold_window_ic:>8.4f}")

fold_span = f"{min(evaluated_dates)} to {max(evaluated_dates)}"
coverage_pct = 100 * n_fold_dates / n_all_dates
print(f"\nFolds evaluate {fold_span} - {coverage_pct:.0f}% of the panel's dates.")
if abs(fold_window_ic - full_sample_ic) > abs(fold_ic_mean - fold_window_ic):
    print("[READ] The gap is a period effect: this window is not the average window.")
    print("       It says nothing about overfitting, and nothing about leakage.")
else:
    print("[READ] The gap survives on identical dates, so it is an aggregation effect.")

# %% [markdown]
# <a id="within-time-permutation-test"></a>
#
# ### 时点内置换检验
#
# 章节建议使用**时点内置换检验**作为原假设分布基准：在保留数据结构的同时打乱特征与标签的配对，再检查仅凭随机机会有多大概率重现观测到的 IC。
# 有两个细节决定检验结果是否有意义。
#
# **原假设分布必须覆盖与观测统计量相同的日期。** 若使用面板中的所有日期构造原假设分布，它描述的是约 5,000 个日期的均值分布；而我们的
# 观测统计量是约 500 个日期的均值。较大样本的均值离散程度在机制上更小，因此这种原假设分布会窄约 $\sqrt{5000/500} \approx 3$ 倍，
# 几乎会拒绝任何结果。因此，我们只对各折覆盖的日期进行置换。
#
# **原假设分布还必须保留时间依赖性。** 若在每个日期分别独立打乱资产，就等于假设逐日期 IC 相互独立，因此原假设均值的标准误会按
# $\sigma/\sqrt{n_{\text{dates}}}$ 缩小。我们的标签是每日采样的 21 日前瞻收益：相邻日期共享 21 天中的 20 天收益，因此收益和逐日期 IC 都有很强的自相关，
# 真实标准误也大得多。若在各日期内独立打乱，标准误会被低估约一个数量级。
#
# 修正方法是使用**分块置换**。每 21 个交易时段（即标签期限）抽取一次资产重标记，并在整个块内固定该标记。在块内，每种资产的收益路径保持不变，
# 因此观测 IC 所继承的自相关也会保留在原假设分布中；不同块之间的重标记则相互独立。这样构造的原假设分布才能回答正确的问题：
# *在这组数据具有当前持续性的情况下，一个随机分配在该窗口中得到如此好排序的概率有多大？*

# %%
# 分块置换：每个 BLOCK_SESSIONS 区间使用一次资产重标记，仅限各折覆盖日期
rng = np.random.default_rng(SEED)
n_permutations = N_PERMUTATIONS
BLOCK_SESSIONS = 21  # 标签期限；区块至少应与重叠区间等长

perm_df = fold_window.sort(["timestamp", "symbol"])
dates_arr = perm_df["timestamp"].to_numpy()
factors_arr = perm_df["factor"].to_numpy()
returns_arr = perm_df["fwd_21d"].to_numpy()
symbol_codes = perm_df["symbol"].cast(pl.Categorical).to_physical().to_numpy()
n_symbols = int(symbol_codes.max()) + 1
unique_dates_perm = np.unique(dates_arr)

# 按日期对行分组；每个日期内的行已经按 symbol 排序
date_groups = [np.where(dates_arr == d)[0] for d in unique_dates_perm]
date_groups = [idx for idx in date_groups if len(idx) >= 10]

# 重标记不会改变排名，因此预先计算两侧排名即可
factor_ranks_by_group = [rankdata(factors_arr[idx]) for idx in date_groups]
return_ranks_by_group = [rankdata(returns_arr[idx]) for idx in date_groups]
symbols_by_group = [symbol_codes[idx] for idx in date_groups]

# %%
permuted_ics = []
for _ in range(n_permutations):
    ic_per_date = []
    block_keys = None
    for i, f_ranks in enumerate(factor_ranks_by_group):
        # 只有跨越区块边界时才重新标记
        if i % BLOCK_SESSIONS == 0:
            block_keys = rng.permutation(n_symbols)
        # 整个区块使用同一键向量，因此区块内资产到资产的映射保持一致
        order = np.argsort(block_keys[symbols_by_group[i]], kind="stable")
        r_ranks = return_ranks_by_group[i][order]
        corr = np.corrcoef(f_ranks, r_ranks)[0, 1]
        if not np.isnan(corr):
            ic_per_date.append(corr)
    if ic_per_date:
        permuted_ics.append(np.mean(ic_per_date))

permuted_ics = np.array(permuted_ics)
# 现在观测统计量与原假设分布在相同日期上使用相同估计量
observed_ic_mean = fold_window_ic

# (r + 1) / (B + 1)：置换检验的 p 值不可能恰好为零，因为观测到的分配本身也是原假设下的一种排列
n_at_least = int(np.sum(permuted_ics >= observed_ic_mean))
p_value_perm = (n_at_least + 1) / (len(permuted_ics) + 1)

print("=== Within-Time Block Permutation Test ===\n")
print(
    f"Dates: {len(factor_ranks_by_group):,} (fold windows only, block = {BLOCK_SESSIONS} sessions)"
)
print(f"Observed mean IC: {observed_ic_mean:.4f}")
print(f"Permutation null - mean: {permuted_ics.mean():.4f}, std: {permuted_ics.std():.4f}")
print(f"Permutation p-value (one-sided): {p_value_perm:.4f}")
print(f"Permutations: {n_permutations} (finest resolvable p = {1 / (n_permutations + 1):.4f})")

# %%
# 比较置换分布与观测 IC
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=permuted_ics,
        nbinsx=30,
        name="Permuted IC",
        marker_color=COLORS["slate"],
        opacity=0.8,
    )
)
fig.add_vline(
    x=observed_ic_mean,
    line_dash="solid",
    line_color=COLORS["negative"],
    line_width=2,
    annotation_text=f"Observed IC={observed_ic_mean:.4f}",
)
fig.update_layout(
    title="Block-permutation null for mean IC, against the observed value",
    xaxis_title="Mean IC (block-permuted, fold dates only)",
    yaxis_title="Count",
    height=350,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the block-permutation null for mean IC over the fold dates, drawn "
        "in slate. It is a symmetric bell centred on zero, running out to roughly plus and "
        "minus 0.045. A solid red vertical line marks the observed mean IC, standing well "
        "clear of the right-hand edge of the null with no permuted value anywhere near it."
    ),
)

# %% [markdown]
# 分块原假设分布更可信这一主张可以检验：将同一置换的块长设为一个交易时段，这恰好等同于在每个日期内独立打乱；然后在相同日期上比较两种原假设分布的宽度。

# %% tags=["results"]
naive_ics = []
for _ in range(n_permutations):
    ic_per_date = []
    for i, f_ranks in enumerate(factor_ranks_by_group):
        keys = rng.permutation(n_symbols)  # 每个日期都重新进行一次资产重标记
        order = np.argsort(keys[symbols_by_group[i]], kind="stable")
        corr = np.corrcoef(f_ranks, return_ranks_by_group[i][order])[0, 1]
        if not np.isnan(corr):
            ic_per_date.append(corr)
    if ic_per_date:
        naive_ics.append(np.mean(ic_per_date))
naive_ics = np.array(naive_ics)

naive_p = (int(np.sum(naive_ics >= observed_ic_mean)) + 1) / (len(naive_ics) + 1)
print("=== Null width: independent within-date shuffle vs block permutation ===\n")
print(f"  independent shuffle  std {naive_ics.std():.4f}   one-sided p {naive_p:.4f}")
print(
    f"  block of {BLOCK_SESSIONS} sessions  std {permuted_ics.std():.4f}   one-sided p {p_value_perm:.4f}"
)
print(f"\n  ratio of null widths: {permuted_ics.std() / naive_ics.std():.1f}x, on identical dates")

# %% [markdown]
# **解读**：在各折覆盖的窗口内，观测 IC 位于所有分块置换结果之外，因此该因子在*这些折覆盖的年份里*对 ETF 的排序优于随机机会。
# 这是该检验唯一支持的主张，且有必要准确说明原因。
#
# 应将其与**信息系数（IC）分析**一节中的全样本 IC 对照：后者与零无法区分，HAC $t$ 远小于 1。这并不是对同一指标的相反解读，而是对两个不同窗口的解读，
# 正如上方分解所示：全样本和折级数值之间的差距完全来自时期效应，汇总效应则近似为零。该因子在各折覆盖的两年内有效，但在整个面板上并不有效。
# 各折说明的是那几年的情况，而不是该信号整体的表现。
#
# 有两点经验也适用于其他因子：
#
# - **窗口偏袒信号是常见结果，不值得惊讶。** 上方设定的 `min_train_pct` 和折数只评估面板前部，完全没有评估最后十年；分解结果中会打印覆盖比例。
#   若一个折方案让大部分样本都未参与评估，就不能据此对整个样本作出结论。
# - **原假设分布的依赖性必须与数据一致。** 上方的比较对此进行了量化：在相同日期上逐日独立打乱资产，得到的原假设分布比按标签期限分块的结果窄数倍。
#   这里两种原假设检验都拒绝了观测值；在当前置换次数下，两个 p 值都处于下限，因此区分二者的不是 p 值，而是分布宽度。若原假设分布被低估这么多，
#   对 IC 接近显著性边界而非远在边界之外的因子来说，结论可能会从拒绝变成不拒绝；多数候选因子恰好落在这个范围。
#
# 其余证据指向相反结论，分位数分析已经表明这一点：全样本五分位价差在每个期限下都为**负值**，单调性也在每个期限下为负；短期限下负向排序尤其强，
# 几乎完全递增的序列被反向排列。最低五分位的收益高于最高五分位。在这个面板中，横截面 21 日 ETF 动量是一个**反转**信号。
# 单个有利窗口无法推翻这一结论；它反而说明折方案很容易将信号整体表现掩盖起来。

# %% [markdown]
# <a id="factor-scorecard-output"></a>
#
# ## 导出因子评分卡
#
# 导出供后续流程使用的结构化摘要，包括全局和折级统计量。

# %%
# 构建包含折级统计量的因子评分卡
scorecard = {
    "factor_name": "momentum_21d",
    "n_assets": result.n_assets,
    "n_dates": result.n_dates,
    "horizons": {},
}

for period in PERIODS:
    period_key = f"{period}D"
    scorecard["horizons"][period_key] = {
        "ic_mean": round(result.ic.get(period_key, float("nan")), 4),
        "ic_std": round(np.std(result.ic_series.get(period_key, [])), 4)
        if result.ic_series.get(period_key)
        else None,
        "icir": round(result.ic_ir.get(period_key, float("nan")), 3),
        "t_stat": round(result.ic_t_stat.get(period_key, float("nan")), 2),
        "p_value": round(result.ic_p_value.get(period_key, float("nan")), 4),
        "spread": round(result.spread.get(period_key, float("nan")), 4),
        "monotonicity": round(result.monotonicity.get(period_key, float("nan")), 3),
    }

# 添加折级统计量，仅使用 21 日期限
if fold_results:
    scorecard["fold_evaluation"] = {
        "n_folds": len(fold_results),
        "ic_mean": round(fold_ic_mean, 4),
        "ic_std": round(fold_ic_std, 4),
        "ic_min": round(fold_ic_min, 4),
        "ic_max": round(fold_ic_max, 4),
        "pct_positive_folds": round(pct_positive, 1),
        "fold_icir": round(fold_ic_mean / fold_ic_std, 3) if fold_ic_std > 0 else None,
    }

if result.turnover:
    scorecard["turnover"] = {k: round(v, 3) for k, v in result.turnover.items()}
if result.half_life:
    scorecard["half_life_periods"] = round(result.half_life, 1)

# 展示评分卡
print("\n=== Factor Scorecard ===\n")
print(json.dumps(scorecard, indent=2))

# %% [markdown]
# <a id="binary-label-evaluation"></a>
#
# ## 二元标签评估
#
# 当标签为二元类型，例如正收益与负收益时，应使用分类指标而不是 IC 评估。
# 此时特征作为区分正类与负类的**评分**。
#
# **主要指标：**
# - **ROC AUC**：ROC 曲线下面积，不依赖阈值的排序指标
# - **PR AUC**：查准率-查全率曲线下面积，更适合类别不平衡数据
# - **混淆矩阵**：在指定阈值下统计 TP、FP、TN、FN

# %%
# 正类对应 return > 0，负类对应 return <= 0。
binary_df = eval_df.with_columns(
    pl.when(pl.col("fwd_21d") > 0).then(1).otherwise(0).alias("binary_label")
)

# 使用因子作为评分；取值越高，越倾向预测为正类
y_true = binary_df["binary_label"].to_numpy()
y_score = binary_df["factor"].to_numpy()

# 处理 NaN；sklearn 可直接接受原生 int32/float64 数据类型。
mask = ~(np.isnan(y_true) | np.isnan(y_score))
y_true = y_true[mask]
y_score = y_score[mask]

print(f"Binary evaluation: {len(y_true):,} samples")
print(f"Class balance: {y_true.mean():.1%} positive")

# %% [markdown]
# 下方的 ROC 和查准率-查全率曲线是手工构造的，没有使用 sklearn 的曲线辅助函数。原因是代码注释中记录的环境问题：在本项目固定的版本下，
# 库函数路径会失败。手工计算结果是确定的，且与库实现的差异远小于图表的分辨率。

# %%
roc_auc = roc_auc_score(y_true, y_score)

# 在 econml 强制使用的 sklearn 版本下，_binary_clf_curve 会在该数组出现某些依赖状态的连续取值时抛出 IndexError；
# 具体触发条件尚未查明。
_order = np.argsort(-y_score, kind="mergesort")
# 提升为 int64，防止 np.cumsum 在 46.6 万个样本上发生 int32 溢出。
_yt_sorted = y_true[_order].astype(np.int64)
_score_sorted = y_score[_order]
_n_pos = int(_yt_sorted.sum())
_n_neg = len(_yt_sorted) - _n_pos
_tps_cum = np.cumsum(_yt_sorted)
_fps_cum = np.cumsum(1 - _yt_sorted)
fpr = np.concatenate([[0.0], _fps_cum / _n_neg])
tpr = np.concatenate([[0.0], _tps_cum / _n_pos])
# 阈值通过相同的 _order 索引与 fpr/tpr 对齐；不再重新排序。
# 与 sklearn 不同，这里不会合并并列值；对于 46.6 万个唯一或近乎唯一的浮点得分，
# AUC 差异小于 1e-6。
roc_thresholds = np.concatenate([[np.inf], _score_sorted])

# 查准率-查全率曲线：手工扫描省略 sklearn 末尾的 `(precision=1, recall=0)`
# 哨兵点；在 46.6 万个点上，梯形积分的 AUC 差异小于 1e-6。
_pred_pos = np.arange(1, len(_yt_sorted) + 1)
precision = _tps_cum / _pred_pos
recall = _tps_cum / _n_pos
pr_auc = auc(recall, precision)

print("\nThreshold-Free Metrics:")
print(f"  ROC AUC: {roc_auc:.3f}")
print(f"  PR AUC:  {pr_auc:.3f}")

# 结果解读
if roc_auc > 0.55:
    print("  Interpretation: AUC above 0.55 - score ranks positives above negatives")
elif roc_auc > 0.52:
    print(
        "  Interpretation: AUC in (0.52, 0.55] - small ranking signal; tradeability not evaluated here"
    )
else:
    print("  Interpretation: AUC at or near 0.5 - score does not separate the two classes")

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["ROC curve", "Precision-recall curve"])

# ROC 曲线
fig.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"ROC (AUC={roc_auc:.3f})",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random",
        line=dict(dash="dash", color=COLORS["neutral"]),
    ),
    row=1,
    col=1,
)

# PR 曲线
fig.add_trace(
    go.Scatter(
        x=recall,
        y=precision,
        mode="lines",
        name=f"PR (AUC={pr_auc:.3f})",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=2,
)
baseline_precision = y_true.mean()
fig.add_hline(
    y=baseline_precision,
    line_dash="dash",
    line_color=COLORS["neutral"],
    row=1,
    col=2,
    annotation_text=f"Prevalence={baseline_precision:.1%}",
    annotation_position="bottom right",
)

fig.update_xaxes(title_text="False Positive Rate", row=1, col=1)
fig.update_yaxes(title_text="True Positive Rate", row=1, col=1)
fig.update_xaxes(title_text="Recall", row=1, col=2)
fig.update_yaxes(title_text="Precision", row=1, col=2)

fig.update_layout(
    height=400,
    showlegend=True,
    font=dict(size=12),
    title_text="Threshold-free separation of positive from negative forward returns",
)
show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel plots the ROC curve against the dashed random-guess "
        "diagonal; the two are indistinguishable, the solid curve tracing the diagonal "
        "from corner to corner, and the legend reports its area. The right panel plots "
        "precision against recall: the curve is flat across the whole recall range and "
        "sits on the dashed prevalence line, which the annotation labels with the base "
        "rate. Neither panel shows the score separating the classes."
    ),
)

# %%
# 中位数阈值下的混淆矩阵
threshold = np.median(y_score)
y_pred = (y_score >= threshold).astype(int)

cm = confusion_matrix(y_true, y_pred)
tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix (threshold = median):")
print(f"  True Positives:  {tp:,}")
print(f"  False Positives: {fp:,}")
print(f"  True Negatives:  {tn:,}")
print(f"  False Negatives: {fn:,}")

precision_at_thresh = tp / (tp + fp) if (tp + fp) > 0 else 0
recall_at_thresh = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = (
    2 * precision_at_thresh * recall_at_thresh / (precision_at_thresh + recall_at_thresh)
    if (precision_at_thresh + recall_at_thresh) > 0
    else 0
)

print(f"\nAt threshold = {threshold:.4f}:")
print(f"  Precision: {precision_at_thresh:.1%}")
print(f"  Recall:    {recall_at_thresh:.1%}")
print(f"  F1 Score:  {f1:.3f}")

# %% [markdown]
# <a id="library-binary-metrics"></a>
#
# ### 库提供的二元分类指标
#
# 查准率和查全率的点估计存在噪声。`ml4t-diagnostic` 提供
# `binary_classification_report()`，一次调用即可得到 Wilson 置信区间和统计检验。

# %%
# 为库函数创建 Polars Series；函数要求 0/1 整数序列
signals_pl = pl.Series("signal", y_pred)
labels_pl = pl.Series("label", y_true)

report = binary_classification_report(signals_pl, labels_pl, confidence=0.95)

print("=== ml4t-diagnostic Binary Classification Report ===\n")
print(
    f"Precision:  {report.precision:.3f}  CI: [{report.precision_ci[0]:.3f}, {report.precision_ci[1]:.3f}]"
)
print(
    f"Recall:     {report.recall:.3f}  CI: [{report.recall_ci[0]:.3f}, {report.recall_ci[1]:.3f}]"
)
print(f"F1 Score:   {report.f1_score:.3f}")
print(f"Lift:       {report.lift:.2f}x")
print(f"Coverage:   {report.coverage:.1%}")
print(f"\nBinomial p-value: {report.binomial_pvalue:.4f}")
print(f"Z-test (vs base rate): z={report.z_test_stat:.2f}, p={report.z_test_pvalue:.4f}")

# %%
# 计算指定指标的 Wilson 评分区间
prec_ci = wilson_score_interval(tp, tp + fp, confidence=0.95)
recall_ci = wilson_score_interval(tp, tp + fn, confidence=0.95)

print("\nWilson Score Intervals (95%):")
print(f"  Precision: [{prec_ci[0]:.3f}, {prec_ci[1]:.3f}]")
print(f"  Recall:    [{recall_ci[0]:.3f}, {recall_ci[1]:.3f}]")
print("\nWilson intervals are more accurate than normal approximation CIs,")
print("especially when proportions are near 0 or 1.")

# %% [markdown]
# <a id="binary-evaluation-guidelines"></a>
#
# ### 二元分类评估指引
#
# | 指标 | 衡量内容 | 交易含义 |
# |--------|------------------|------------------------|
# | **ROC AUC** | 排序质量 | 与无技能对角线比较，并给出置信区间 |
# | **PR AUC** | 不同查全率下的查准率 | 正类样本稀少时使用 |
# | **查准率** | 被预测为正类的样本中预测正确的比例 | 影响是否入场 |
# | **查全率** | 实际正类中被识别出的比例 | 影响机会成本 |
#
# **阈值选择**取决于交易目标：
# - 查准率高、查全率低：交易次数较少，胜率较高
# - 查全率高、查准率低：捕捉更多机会，但胜率较低
# - 最优阈值取决于成本和容量约束

# %% [markdown]
# <a id="fold-aware-binary-evaluation"></a>
#
# ### 按折评估二元分类
#
# 与 IC 相同，应逐折计算 ROC AUC，评估样本外分类表现。

# %%
# 逐折计算 ROC AUC
fold_auc_results = []

for fold_idx, (train_dates, test_dates) in enumerate(splits):
    # 筛选测试期
    test_binary = binary_df.filter(pl.col("timestamp").is_in(test_dates))

    if len(test_binary) < 50:
        continue

    # 提取数组
    y_true_fold = test_binary["binary_label"].to_numpy()
    y_score_fold = test_binary["factor"].to_numpy()

    # 处理 NaN
    mask = ~(np.isnan(y_true_fold) | np.isnan(y_score_fold))
    y_true_fold = y_true_fold[mask]
    y_score_fold = y_score_fold[mask]

    if len(np.unique(y_true_fold)) < 2:  # 必须同时包含两个类别
        continue

    try:
        fold_auc = roc_auc_score(y_true_fold, y_score_fold)
        fold_auc_results.append(
            {
                "fold": fold_idx + 1,
                "n_samples": len(y_true_fold),
                "base_rate": y_true_fold.mean(),
                "roc_auc": fold_auc,
            }
        )
    except ValueError:
        pass  # 无法计算 ROC 时跳过

if fold_auc_results:
    fold_auc_df = pl.DataFrame(fold_auc_results)
    print("Per-Fold ROC AUC")
    display(fold_auc_df)

    # 汇总结果
    auc_mean = np.mean([r["roc_auc"] for r in fold_auc_results])
    auc_std = np.std([r["roc_auc"] for r in fold_auc_results])
    print(f"Fold-level AUC: {auc_mean:.3f} ± {auc_std:.3f}")
    print(f"Global AUC:     {roc_auc:.3f}")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="key-metrics-for-signal-evaluation"></a>
#
# ### 信号评估的主要指标
#
# | 指标 | 衡量内容 | 解读方法 |
# |--------|------------------|----------------|
# | **IC** | 横截面预测能力 | 与其标准误比较；文献区间见*如何解读 IC 的大小*一节 |
# | **ICIR** | 风险调整后的 IC（均值/标准差） | 与 IC 一并查看；ICIR 接近零表示均值位于每日离散范围内 |
# | **折级 ICIR** | 各测试折之间的 IC 稳定性 | 同时说明各折实际覆盖的日期 |
# | **价差** | 最高与最低分位组之间的收益差 | 先看符号，再结合成本看幅度 |
# | **单调性** | 分位数排名与平均收益之间的 Spearman ρ | 先看符号，再将幅度与*单调性解读*一节的区间比较 |
# | **换手率** | 信号稳定性 | 与上方计算的盈亏平衡成本比较 |
# | **半衰期** | 信号衰减速度 | 仅当期限曲线确实呈衰减时使用 |
#
# <a id="fold-aware-evaluation-critical"></a>
#
# ### 按折评估（关键要求）
#
# 始终使用滚动前推验证，**逐折**计算指标：
#
# 1. 创建扩展窗口或滚动窗口切分。
# 2. 在每个测试折上计算 IC（或 AUC）。
# 3. 报告折级指标的**分布**，而不只是汇总值。
# 4. 解读汇总值与折级数值的差距之前，只在折覆盖的日期上重新计算汇总统计量。本 notebook 的分解结果表明，全部差距都来自时期效应：各折覆盖了面板前部
#    一段表现较好的时期，与汇总或过拟合无关。两个统计量若覆盖不同日期，其差距不能作为两者中任何一种效应的证据。
#
# <a id="api-reference"></a>
#
# ### API 参考
#
# ```python
# from ml4t.diagnostic.signal import analyze_signal
#
# result = analyze_signal(
#     factor_df,                # timestamp, symbol, factor
#     prices_df,                # timestamp, symbol, price
#     periods=(1, 5, 21),       # 前瞻收益期限
#     quantiles=5,              # 分位组数量
#     ic_method="spearman",     # 秩相关
# )
#
# # 访问结果
# result.ic              # 各期限的平均 IC
# result.ic_ir           # 各期限的 ICIR
# result.quantile_returns # 各分位组收益
# result.spread          # 最高与最低分位组收益差
# result.monotonicity    # 分位数排名与平均收益的 Spearman ρ，范围为 [-1, 1]
# result.turnover        # 信号换手率
# result.summary()       # 人类可读的摘要
# ```
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`06_ic_inference`](06_ic_inference.ipynb)：使用 HAC 调整与分块自助法进行 IC 推断
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：评估大量因子时进行 FDR 控制
