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
# # 信号评估：IC、分位数组合与 Spread
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.3 节 - 以特征和标签评估开展候选筛选
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 本 notebook 使用 Information Coefficient（IC）分析、分位数组合收益和 spread 指标，
# 演示**单因子评估**。核心问题是：“该因子是否具有横截面预测力，
# 其有效预测期限是多少？”
#
# ## 学习目标
#
# 1. 计算横截面 IC，并理解 IC 序列的时间序列性质
# 2. 解读 IC、ICIR 和经 HAC 调整的显著性
# 3. 分析分位数组合收益、spread 与单调性
# 4. 在正确处理标签重叠的前提下比较不同预测期限
# 5. 衡量 turnover 和信号 half-life
#
# ## 数据使用原则
#
# 所有示例均使用案例研究存储中的**真实 ETF 数据**，
# 本 notebook 不使用合成数据。
#
# ## 前置知识
#
# - `02_preprocessing_pipeline`：介绍 split-aware preprocessing，
#   是第 7 节按 fold 评估 IC 的基础
# - `03_label_methods`：提供作为 `y_true` 的前瞻收益标签
# - 熟悉 Spearman 秩相关与 walk-forward CV

# %%
"""Alpha 信号评估：IC 分析、五分位 spread 与分类诊断。"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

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
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
OUTPUT_DIR = Path("07_defining_the_learning_task/output")
START_DATE = "2006-01-01"
MAX_SYMBOLS = 0
N_PERMUTATIONS = 200
DECAY_HORIZONS = (1, 2, 3, 5, 7, 10, 15, 21, 42)
N_SPLITS = 8

# %%
set_global_seeds(SEED)


# %% [markdown]
# ## 1. 数据契约
#
# 信号分析需要两个符合指定 schema 的 DataFrame：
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
# `ml4t-diagnostic` 使用 ASOF join 对齐两个面板，
# 并在各决策时点计算前瞻收益。

# %%
# 加载真实 ETF 数据
etfs = load_etfs()
print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %% [markdown]
# ## 2. 准备因子面板与价格面板
#
# 这里计算一个简单的动量因子，即 21 日收益率，
# 并将数据整理为 `analyze_signal()` 所需格式。

# %%
# 计算动量因子，即 21 日收益率
# 此处只作教学示例；生产因子来自第 8 章特征流水线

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
# 预先计算前瞻收益，供第 7 节按 fold 评估和第 9 节二元评估复用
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
# ## 2.1 正确性筛查
#
# 评估预测力之前，先确认因子在既定协议下可以使用。第 7.3 节规定四项检查，
# 此处演示覆盖率和陈旧性检查。对于基本面或第三方数据，第 8-10 章将重点处理
# timing/lag 一致性与 mask 对齐；对由价格直接计算的动量信号，
# 这两项条件自然满足。

# %%
# 覆盖率：因子值非空的 `(date, asset)` 组合占比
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
    f"Per-date coverage — min: {daily_coverage['coverage'].min():.1%}, "
    f"median: {daily_coverage['coverage'].median():.1%}, "
    f"max: {daily_coverage['coverage'].max():.1%}"
)
print("\nNote: Coverage < 100% is expected — momentum requires 21 days of history,")
print("so new listings lack factor values during their first 21 trading days.")

# %%
# 陈旧性：检查因子是否按适当频率更新
# 21 日动量信号应每天变化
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
    print("[WARNING] Some assets show stale factor values — investigate data gaps.")

# %% [markdown]
# ## 3. Information Coefficient（IC）分析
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
# 各预测期限的 Information Coefficient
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
# ### 两种 IC 口径：Pooled 与 Cross-Sectional
#
# 库同时提供两种口径；对排序策略而言，二者的区别非常重要：
#
# - **`pooled_ic`**：在**全部 `(date, asset)` 观测**上计算一个全局 Spearman 相关。
#   它会混合“哪些日期表现好”与“同一天内哪些资产排序正确”，
#   并对收益率时间序列均值变化较为敏感。
# - **`cross_sectional_ic`**：逐日计算 Spearman，再对日期取均值。
#   它只衡量多空策略可变现的日度排序能力，并基于逐日序列给出
#   IC IR、t-stat 和 p-value。
#
# 第 14 章统一采用横截面口径。对同一数据，两种口径可能给出明显不同的结果；
# pooled IC 会根据收益率的 regime 结构放大或压低相关幅度。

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
# ### 如何解读 IC 幅度
#
# 解读平均 IC 时，不能只看点估计，而应以均值的标准误为基础。
# 标准误取决于日度 IC 序列的期数 $T$ 和序列离散程度：
#
# $$\text{SE}(\bar{\text{IC}}) \approx \frac{\sigma_{\text{IC}}}{\sqrt{T}}$$
#
# 在不同的 $\sigma_{\text{IC}}$ 和 $T$ 下，同样的点估计
# $\bar{\text{IC}} = 0.02$ 代表的证据强度完全不同：
#
# - 当 $T \approx 2{,}500$，即约 10 年日度 IC，且
#   $\sigma_{\text{IC}} = 0.05$ 时，$\text{SE} = 0.001$，95% CI 为
#   $[0.018, 0.022]$，明显高于零。
# - 保持相同 $T$，若 $\sigma_{\text{IC}} = 0.30$，则 $\text{SE} = 0.006$，
#   CI 为 $[0.008, 0.032]$。区间仍高于零，但宽度较大，
#   中心值无法充分反映信号的尾部行为。
# - 当 $T \approx 250$ 且 $\sigma_{\text{IC}} = 0.30$ 时，
#   $\text{SE} = 0.019$，CI 为 $[-0.017, 0.057]$，无法与零区分。
#
# 因此，报告日均 IC 时必须同时给出 CI 或 $t$-statistic，
# 最好再报告日度序列的离散程度。**ICIR**
# $= \bar{\text{IC}} / \sigma_{\text{IC}}$ 相当于信号层面的 information ratio。
# 当日度 IC 无序列相关时，$t \approx \text{ICIR} \times \sqrt{T}$；
# 现实中存在相关性时，应使用 HAC 调整后的 $t$。下表区间来自股票因子文献中
# 多年、日频再平衡的横截面研究，只能作为上述标准误计算的起点，
# 不能单独作为结论。
#
# | $\bar{\text{IC}}$ | 在给定 $T$ 和 $\sigma_{\text{IC}}$ 下的典型解释 |
# |---|---|
# | < 0.02 | 在多年样本中接近日度 IC 噪声下限；标准误本身往往覆盖这一范围。 |
# | 0.02-0.04 | 在已发表研究常见离散程度下，使用 5-10 年样本可以识别；净 P&L 还要另行考虑成本。 |
# | 0.04-0.06 | 与已有股票因子效应相当，如月度动量和短期反转。 |
# | 0.06-0.10 | 高于多数 factor zoo 基准；需要检验该幅度能否在扩展窗口评估中保持。 |
# | > 0.10 | 超出已发表学术研究的常见范围；在排除前，应优先怀疑数据泄漏或标签污染。 |

# %%
# 展示 IC 时间序列
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["IC Time Series (21D)", "IC Distribution (21D)"]
)

# 获取 21 日 IC 序列
ic_21d = result.ic_series.get("21D", [])
if ic_21d:
    # 时间序列
    fig.add_trace(
        go.Scatter(
            y=ic_21d, mode="lines", name="Daily IC", line=dict(color="#1f77b4"), opacity=0.7
        ),
        row=1,
        col=1,
    )

    # 滚动均值
    window = 21
    ic_series = pl.Series(ic_21d)
    rolling_ic = ic_series.rolling_mean(window_size=window).to_list()
    fig.add_trace(
        go.Scatter(
            y=rolling_ic,
            mode="lines",
            name=f"{window}D Rolling Mean",
            line=dict(color="#ff7f0e", width=2),
        ),
        row=1,
        col=1,
    )

    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=1)

    # 分布
    fig.add_trace(
        go.Histogram(x=ic_21d, nbinsx=30, name="IC Distribution", marker_color="#2ca02c"),
        row=1,
        col=2,
    )

    mean_ic = np.mean(ic_21d)
    fig.add_vline(x=mean_ic, line_dash="dash", line_color="red", row=1, col=2)

fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)
fig.update_layout(height=350, template="plotly_white", showlegend=True)
fig.show()

# %% [markdown]
# ### 出版图表中间产物
#
# 书中的 IC 时间序列图读取紧凑 NumPy 中间产物，
# 因此修改图表格式时无需重新加载 ETF 面板或计算日度横截面 IC。

# %%
# 收集 `(native timestamp, IC)` 组合，并按实际时间戳数据类型排序，
# 而不是按字符串排序。只有补零的 ISO 日期字符串才能保证字典序正确；
# 其他格式可能在无提示情况下改变序列顺序。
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
# ## 4. 分位数组合分析
#
# 按信号分位组检查收益，以评估**单调性**，即信号越高是否收益越高，
# 以及 **spread**，即最高与最低分位组之间的收益差。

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
    rows=1, cols=len(PERIODS), subplot_titles=[f"{p}D Forward Returns" for p in PERIODS]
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
                marker_color=["#f97316" if v < 0 else "#2166ac" for v in returns],
            ),
            row=1,
            col=i,
        )

for i in range(1, len(PERIODS) + 1):
    fig.update_xaxes(title_text="Quantile", row=1, col=i)
    fig.update_yaxes(title_text="Mean Forward Return", row=1, col=i)
fig.update_layout(title="Mean Returns by Signal Quantile", template="plotly_white", height=350)
fig.show()

# %%
# Spread 与单调性分析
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
            "monotonicity_pct": round(mono * 100, 1),
        }
    )

spread_summary = pl.DataFrame(spread_rows)
spread_summary

# %% [markdown]
# ### 单调性解读
#
# 单调性衡量收益在各分位组之间上升或下降的一致程度。
# 100% 的完全单调性表示每个分位组收益都高于前一组。
#
# | 单调性 | 解释 |
# |--------------|----------------|
# | > 80% | 信号较强且一致 |
# | 60%-80% | 中等，可能适合多空组合 |
# | < 60% | 较弱，可考虑非线性模型 |

# %% [markdown]
# ## 5. 预测期限比较
#
# 比较不同前瞻收益期限下的 IC，以识别信号的适宜持有期。

# %%
# 展示各期限 IC
fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean IC by Horizon", "ICIR by Horizon"])

horizons = list(PERIODS)
ics = [result.ic.get(f"{h}D", float("nan")) for h in horizons]
icirs = [result.ic_ir.get(f"{h}D", float("nan")) for h in horizons]

# IC 图，使用色觉友好配色
fig.add_trace(
    go.Bar(
        x=[f"{h}D" for h in horizons],
        y=ics,
        name="Mean IC",
        marker_color=["#2166ac" if v > 0 else "#f97316" for v in ics],
    ),
    row=1,
    col=1,
)

# ICIR 图
icir_colors = ["#2166ac" if v > 0.5 else "#9ecae1" if v > 0 else "#f97316" for v in icirs]
fig.add_trace(
    go.Bar(x=[f"{h}D" for h in horizons], y=icirs, name="ICIR", marker_color=icir_colors),
    row=1,
    col=2,
)

fig.add_hline(y=0.5, line_dash="dash", line_color="gray", row=1, col=2)

fig.update_xaxes(title_text="Horizon", row=1, col=1)
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.update_xaxes(title_text="Horizon", row=1, col=2)
fig.update_yaxes(title_text="ICIR", row=1, col=2)
fig.update_layout(height=350, template="plotly_white", showlegend=False)
fig.show()

# %% [markdown]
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
# **建议做法**：使用 `analyze_signal` 提供的 HAC 调整 t-statistic，
# 并审慎对待随期限单调上升的 IC。

# %% [markdown]
# ### 5.1 IC 衰减分析
#
# IC 衰减决定适宜的再平衡频率。Half-life 为 5 天的信号不应持有 21 天。
# 这里在更细的期限网格上计算 IC，以估计信号的有效期。

# %%
# 在更细的期限网格上计算 IC；一次调用批量处理全部期限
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
fig.add_hline(y=0, line_dash="dash", line_color="gray")

# 首次低于峰值一半的期限只作为诊断参考。
# 如果 IC 并非单调衰减而是反转符号，这在短期限反转信号中很常见，
# 应把交点称为“IC 低于半峰值”，而不是“half-life”，
# 以免误示信号平滑衰减。
peak_ic = max(decay_ics)
half_ic = peak_ic / 2
for i, ic in enumerate(decay_ics):
    if ic < half_ic and peak_ic > 0:
        crossing = decay_horizons[i]
        fig.add_vline(
            x=crossing,
            line_dash="dot",
            line_color="red",
            annotation_text=f"IC < ½·peak by day {crossing}",
        )
        break

fig.update_layout(
    title="IC Decay Across Horizons",
    xaxis_title="Forward Return Horizon (days)",
    yaxis_title="Mean IC (Spearman)",
    height=350,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# **结果解读**：IC 衰减曲线反映信号预测力随期限延长而减弱的速度。
# 再平衡频率应与 IC 达到峰值或开始明显衰减的期限相匹配。

# %% [markdown]
# ## 6. Turnover 分析
#
# 高 turnover 会通过交易成本侵蚀收益。即使 IC 较高，
# turnover 过大的信号在扣除成本后也可能无法盈利。

# %%
# Turnover 指标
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
# ### Turnover 与成本
#
# 一个简单的成本调整 IC（Grinold 近似）为：
#
# $$IC_{net} \approx IC - \frac{c \times \text{turnover}}{E[r]}$$
#
# 其中，$c$ 为双边交易成本，$E[r]$ 为预期收益。
# 对多数股票策略，月 turnover 超过 100% 会显著侵蚀 alpha。

# %% [markdown]
# ### 盈亏平衡成本分析
#
# 可行性检查需要回答：**该信号能否覆盖交易成本？**
#
# 这里比较预期 spread，即最高与最低分位组收益差，与实现该 spread 所需的成本。
# 如果双边成本超过预期 edge，则该信号在当前再平衡频率下不具备可交易性。

# %%
# 盈亏平衡成本分析
print("\n=== Break-Even Cost Analysis ===\n")

# 获取 21 日 spread 与 turnover
spread_21d = result.spread.get("21D", float("nan"))
turnover_21d = result.turnover.get("21D", 0.5) if result.turnover else 0.5  # 默认为 50%

# 定义成本假设；对 US equities 采用保守估计
# 假设应与 trading setup 中的成本模型一致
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
# 计算成本调整后的 spread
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
# ### 可行性检查指引
#
# 第 7.3 节给出三项信号可行性检查：
#
# 1. **Turnover proxy**：衡量 top-k 集合的进入和退出比例，见上文
# 2. **盈亏平衡成本检查**：将 spread 与保守成本估计比较
# 3. **容量提示**：按流动性分组重新计算 IC，第 8 章处理
#
# **注意**：按流动性分组分析需要平均成交量、bid-ask spread 等真实市场微观结构数据，
# 当前示例因子不具备这些信息。第 8 章将使用真实案例数据演示该检查。

# %% [markdown]
# ## 7. 按 Fold 评估
#
# **注意**：上述 IC 将全部日期合并为一个统计量，但真实交易策略必须通过
# walk-forward validation 在**样本外**数据上评估。本节演示按 fold 计算 IC。
#
# ### 为什么必须按 Fold 评估
#
# 全局 IC 可能产生误导，原因包括：
# 1. **依赖 regime**：部分时期 IC 很高，其他时期可能为零
# 2. **前视污染**：在全量数据上调参会泄漏未来信息
# 3. **过拟合识别**：各 fold 的 IC 一致，才说明信号较稳健
#
# 正文要求**逐 fold**计算 IC，并报告 fold-level 统计量的分布，
# 而不能只报告 pooled mean。

# %%
# 定义 walk-forward splits
# 使用扩展窗口：在切分点前全部数据上训练，在下一个时期测试


def create_walk_forward_splits(
    dates: list, n_splits: int = 5, min_train_pct: float = 0.2, test_periods: int = 63
) -> list[tuple[list, list]]:
    """创建 walk-forward 交叉验证 splits。

    参数：
        dates：已排序的唯一日期
        n_splits：测试 folds 数量
        min_train_pct：训练数据占全量数据的最低比例
        test_periods：每个测试 fold 包含的期数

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
# 为当前数据创建 splits
unique_dates = sorted(factor_df["timestamp"].unique().to_list())
n_splits = N_SPLITS
test_periods = 63  # 每个 fold 约 3 个月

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
# ### 逐 Fold 计算 IC
#
# 每个 fold 的 IC 只在**测试期**计算。这与实盘评估一致：
# 只有在作出预测之后，才能观察未来收益。

# %%
# 按 fold 切分 eval_df；前瞻收益已在第 2 节计算
fold_results = []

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

    # 分位数组合 spread 与单调性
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
        fold_mono = sum(1 for d in diffs if d > 0) / len(diffs)
    else:
        fold_mono = float("nan")

    fold_results.append(
        {
            "fold": fold_idx + 1,
            "test_start": str(test_dates[0]),
            "test_end": str(test_dates[-1]),
            "n_obs": len(test_data),
            "ic": fold_ic,
            "spread": fold_spread,
            "monotonicity": fold_mono,
        }
    )

# %%
fold_df = pl.DataFrame(fold_results)
print("\n=== Per-Fold IC Results (21D horizon) ===\n")
print(fold_df)

# %%
# 汇总 fold-level 统计量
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
# 展示 fold-level IC 分布；图表适合打印，并标注 fold 日期
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["Per-Fold IC (21D Horizon)", "Fold IC Distribution"],
    horizontal_spacing=0.15,
)

# 使用各 fold 测试起始日期作为 x 轴标签，保留时间背景
fold_labels = [r["test_start"][:7] for r in fold_results]  # YYYY-MM 格式

# 色觉友好配色：蓝色表示正值，橙色表示负值
fig.add_trace(
    go.Bar(
        x=fold_labels,
        y=[r["ic"] for r in fold_results],
        marker_color=["#2166ac" if r["ic"] > 0 else "#f97316" for r in fold_results],
        name="Fold IC",
    ),
    row=1,
    col=1,
)

# 添加全局均值线
fig.add_hline(
    y=fold_ic_mean,
    line_dash="dash",
    line_color="#2166ac",
    line_width=1.5,
    annotation_text=f"Mean={fold_ic_mean:.3f}",
    row=1,
    col=1,
)
fig.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=1)

# IC 取值直方图
fig.add_trace(
    go.Histogram(x=[r["ic"] for r in fold_results], nbinsx=10, marker_color="#2166ac"),
    row=1,
    col=2,
)
fig.add_vline(x=0, line_dash="dot", line_color="gray", row=1, col=2)
fig.add_vline(x=fold_ic_mean, line_dash="dash", line_color="#2166ac", row=1, col=2)

fig.update_xaxes(title_text="Test Fold Start", row=1, col=1)
fig.update_yaxes(title_text="IC (Spearman)", row=1, col=1)
fig.update_xaxes(title_text="IC", row=1, col=2)
fig.update_yaxes(title_text="Count", row=1, col=2)

fig.update_layout(
    height=400,
    template="plotly_white",
    showlegend=False,
    font=dict(size=12),
)
fig.show()

# %% [markdown]
# ### 结果解读：Full-Sample IC 与 Fold-Level IC
#
# 下表两类结果均为横截面均值，即逐日计算 Spearman 后取平均；
# 区别只在于日期来自全样本，还是互不重叠的样本外 folds：
#
# | 方法 | IC | 解读 |
# |----------|-----|----------------|
# | Full-sample cross-sectional | 全部日期的逐日 IC 均值 | 使用全部时期，结果偏乐观 |
# | Fold-level mean | 各 OOS fold 逐日 IC 均值的平均 | 更接近实际表现估计 |
# | Fold-level std | 各 fold 之间的变动 | 衡量稳定性 |
#
# **风险信号**：
# - Fold IC 波动很大，即标准差高：信号依赖 regime
# - 多个 folds 的 IC ≤ 0：信号不可靠
# - Full-sample IC 远高于 fold mean：可能存在过拟合

# %%
# 比较 full-sample 与 fold-level 结果；二者均为横截面均值
full_sample_ic = result.ic.get("21D", float("nan"))

print("\n=== Full-Sample vs Fold-Level Comparison ===")
print(f"Full-sample cross-sectional IC: {full_sample_ic:.4f}")
print(f"Fold-level mean IC:             {fold_ic_mean:.4f}")
print(f"Difference:                     {full_sample_ic - fold_ic_mean:.4f}")

if abs(full_sample_ic - fold_ic_mean) > 0.01:
    print("\n[WARNING] Significant difference between full-sample and fold-level IC.")
    print("   This may indicate regime effects or data leakage.")
else:
    print("\n[PASS] Full-sample and fold-level IC are consistent.")

# %% [markdown]
# ## 7.1 时间截面内置换检验
#
# 第 7.3 节建议使用**时间截面内置换检验**作为零分布基准：
# 在每个横截面内打乱资产与标签的对应关系，破坏特征-标签配对，
# 同时保留横截面依赖。如果观测 IC 超过置换分布，说明特征确实把正确资产排在前面，
# 而不是随机排序任意资产。

# %%
# 置换检验：逐日打乱标签，并重新计算 IC
# 预先计算分组索引以执行向量化置换，避免缓慢的逐日 Python 循环
rng = np.random.default_rng(SEED)
n_permutations = N_PERMUTATIONS

dates_arr = eval_df["timestamp"].to_numpy()
factors_arr = eval_df["factor"].to_numpy()
returns_arr = eval_df["fwd_21d"].to_numpy()
unique_dates_perm = np.unique(dates_arr)

# 一次性构建日期分组索引，避免重复 masking
date_groups = []
for d in unique_dates_perm:
    idx = np.where(dates_arr == d)[0]
    if len(idx) >= 10:
        date_groups.append(idx)

# 预先计算逐日因子排名；不同置换中该排名不变
factor_ranks_by_group = [rankdata(factors_arr[idx]) for idx in date_groups]

# %%
permuted_ics = []
for _ in range(n_permutations):
    # 在每个日期内打乱收益率，并计算秩相关
    ic_per_date = []
    for i, idx in enumerate(date_groups):
        shuffled = rng.permutation(returns_arr[idx])
        # Spearman 等于排名的 Pearson 相关
        r_ranks = rankdata(shuffled)
        f_ranks = factor_ranks_by_group[i]
        n = len(f_ranks)
        corr = np.corrcoef(f_ranks, r_ranks)[0, 1]
        if not np.isnan(corr):
            ic_per_date.append(corr)
    if ic_per_date:
        permuted_ics.append(np.mean(ic_per_date))

permuted_ics = np.array(permuted_ics)
observed_ic_mean = fold_ic_mean  # 使用 fold 均值作为观测统计量

# p-value：置换 IC 大于等于观测值的比例
p_value_perm = np.mean(permuted_ics >= observed_ic_mean)

print("=== Within-Time Permutation Test ===\n")
print(f"Observed mean IC: {observed_ic_mean:.4f}")
print(f"Permutation null — mean: {permuted_ics.mean():.4f}, std: {permuted_ics.std():.4f}")
print(f"Permutation p-value (one-sided): {p_value_perm:.4f}")
print(f"Permutations: {n_permutations}")

# %%
# 比较置换分布与观测 IC
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=permuted_ics,
        nbinsx=30,
        name="Permuted IC",
        marker_color="#9ecae1",
        opacity=0.8,
    )
)
fig.add_vline(
    x=observed_ic_mean,
    line_dash="solid",
    line_color="#d62728",
    line_width=2,
    annotation_text=f"Observed IC={observed_ic_mean:.4f}",
)
fig.update_layout(
    title="Within-Time Permutation Test",
    xaxis_title="Mean IC (permuted)",
    yaxis_title="Count",
    height=350,
    template="plotly_white",
    showlegend=False,
)
fig.show()

# %% [markdown]
# **结果解读**：置换检验考察观测 IC 是否可能来自横截面内随机分配标签。
# 接近零的 p-value 表明，该特征在各决策时点确实能够正确排序资产，
# 信号并非横截面依赖造成的伪影。

# %% [markdown]
# ## 8. 因子评分卡输出
#
# 导出供后续流程使用的结构化摘要，包括全局与 fold-level 统计量。

# %%
# 构建包含 fold-level 统计量的因子评分卡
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

# 添加 fold-level 统计量，仅使用 21 日期限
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
# ## 9. 二元标签评估
#
# 当标签为二元类型，例如正收益与负收益时，应使用分类指标而不是 IC 评估。
# 此时特征作为区分正类与负类的**评分**。
#
# **主要指标：**
# - **ROC AUC**：ROC 曲线下面积，不依赖阈值的排序指标
# - **PR AUC**：Precision-Recall 曲线下面积，更适合类别不平衡数据
# - **Confusion matrix**：在指定阈值下统计 TP、FP、TN、FN

# %%
# 根据前瞻收益创建二元标签，复用第 2 节的 eval_df
# 正类表示收益率 > 0，负类表示收益率 <= 0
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

# %%
# 对完整 46.6 万行评分数组手工执行 argsort+cumsum 扫描。
# 这样可避开 sklearn 1.6.1 的 `_binary_clf_curve`：在 econml 0.16 将
# sklearn 固定为 <1.7 时，该函数在部分状态相关运行中会触发 IndexError。
# 底层故障模式尚未确定；手工路径逐位确定，且在当前数据规模下
# 比 sklearn 的 bisect 式实现更快。
roc_auc = roc_auc_score(y_true, y_score)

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
# 阈值通过同一个 `_order` 索引与 fpr/tpr 对齐，无需重新排序。
# 与 sklearn 不同，此处不合并 ties；在 46.6 万个唯一或近似唯一的浮点评分上，
# AUC 差异小于 1e-6。
roc_thresholds = np.concatenate([[np.inf], _score_sorted])

# Precision-Recall：手工扫描省略 sklearn 末尾的 `(precision=1, recall=0)`
# sentinel；在 46.6 万个点上，梯形法 AUC 差异小于 1e-6。
_pred_pos = np.arange(1, len(_yt_sorted) + 1)
precision = _tps_cum / _pred_pos
recall = _tps_cum / _n_pos
pr_auc = auc(recall, precision)

print("\nThreshold-Free Metrics:")
print(f"  ROC AUC: {roc_auc:.3f}")
print(f"  PR AUC:  {pr_auc:.3f}")

# 结果解读
if roc_auc > 0.55:
    print("  Interpretation: AUC above 0.55 — score ranks positives above negatives")
elif roc_auc > 0.52:
    print(
        "  Interpretation: AUC in (0.52, 0.55] — small ranking signal; tradeability not evaluated here"
    )
else:
    print("  Interpretation: AUC at or near 0.5 — score does not separate the two classes")

# %%
# 展示 ROC 与 PR 曲线；图表适合打印，并使用色觉友好配色
fig = make_subplots(rows=1, cols=2, subplot_titles=["ROC Curve", "Precision-Recall Curve"])

# ROC 曲线
fig.add_trace(
    go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name=f"ROC (AUC={roc_auc:.3f})",
        line=dict(color="#2166ac", width=2),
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
        line=dict(dash="dash", color="gray"),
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
        line=dict(color="#2166ac", width=2),
    ),
    row=1,
    col=2,
)
baseline_precision = y_true.mean()
fig.add_hline(
    y=baseline_precision,
    line_dash="dash",
    line_color="gray",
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
    template="plotly_white",
    showlegend=True,
    font=dict(size=12),
)
fig.show()

# %%
# 中位数阈值下的 confusion matrix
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
# ### 9.1 库实现的二元分类指标
#
# Precision/recall 的点估计存在噪声。`ml4t-diagnostic` 提供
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
# 指定指标的 Wilson score 区间
prec_ci = wilson_score_interval(tp, tp + fp, confidence=0.95)
recall_ci = wilson_score_interval(tp, tp + fn, confidence=0.95)

print("\nWilson Score Intervals (95%):")
print(f"  Precision: [{prec_ci[0]:.3f}, {prec_ci[1]:.3f}]")
print(f"  Recall:    [{recall_ci[0]:.3f}, {recall_ci[1]:.3f}]")
print("\nWilson intervals are more accurate than normal approximation CIs,")
print("especially when proportions are near 0 or 1.")

# %% [markdown]
# ### 二元分类评估指引
#
# | 指标 | 衡量内容 | 交易含义 |
# |--------|------------------|------------------------|
# | **ROC AUC** | 排序质量 | > 0.55 表明存在信号 |
# | **PR AUC** | 不同 recall 水平下的 precision | 正类较少时使用 |
# | **Precision** | 预测为正类的样本中实际为正类的比例 | 影响交易入场质量 |
# | **Recall** | 实际正类中被识别出来的比例 | 影响机会成本 |
#
# **阈值选择**取决于交易目标：
# - 高 precision、低 recall：交易次数较少，胜率较高
# - 高 recall、低 precision：捕捉更多机会，但胜率较低
# - 最优阈值取决于成本和容量约束

# %% [markdown]
# ### 按 Fold 评估二元分类
#
# 与 IC 相同，应逐 fold 计算 ROC AUC，评估样本外分类表现。

# %%
# 逐 fold 计算 ROC AUC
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
# ## 总结
#
# ### 信号评估的主要指标
#
# | 指标 | 衡量内容 | 参考范围 |
# |--------|------------------|------------|
# | **IC** | 横截面预测力 | > 0.03 较弱，> 0.05 较好 |
# | **ICIR** | 风险调整后 IC，即均值/标准差 | > 0.5 |
# | **Fold ICIR** | IC 在 OOS folds 间的稳定性 | > 0.3 |
# | **Spread** | 最高与最低分位组收益差 | 取决于成本 |
# | **Monotonicity** | 分位组排序的一致性 | > 80% |
# | **Turnover** | 信号稳定性 | 日频信号每期 < 50% |
# | **Half-life** | 信号衰减速度 | 应与再平衡频率匹配 |
#
# ### 按 Fold 评估（关键要求）
#
# 必须使用 walk-forward validation **逐 fold**计算指标：
# 1. 创建扩展窗口或滚动窗口 splits
# 2. 在每个测试 fold 上计算 IC 或 AUC
# 3. 报告 fold-level 指标的**分布**，而不只是 pooled value
# 4. 检查 global IC 是否约等于 fold-level mean IC；差异很大可能意味着过拟合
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
# result.ic              # 各期限平均 IC
# result.ic_ir           # 各期限 ICIR
# result.quantile_returns # 各分位组收益
# result.spread          # 最高与最低分位组 spread
# result.monotonicity    # 分位组排序
# result.turnover        # 信号 turnover
# result.summary()       # 可读摘要
# ```
#
# ### 后续 Notebooks
#
# - [`06_ic_inference`](06_ic_inference.ipynb)：使用 HAC 调整与 block bootstrap 进行 IC 推断
# - [`07_multiple_testing`](07_multiple_testing.ipynb)：评估大量因子时进行 FDR 控制
