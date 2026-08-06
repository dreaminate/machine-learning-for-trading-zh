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
# # 特征筛选中的机制合理性检查
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.5 节 - 从相关到因果
#
# ## 目的
#
# 本 notebook 为特征评估实现一组**轻量级证伪检验**。
# 这些检验用于补充第 7.3 节基于相关性的 IC 分析，检查特征与结果之间的关联
# 是否与提出的机制*一致*。
#
# **注意**：这些检查不能识别因果效应。它们是由机制推理指导的稳健性诊断，
# 每次只检验一组特征-结果关系，无法识别多变量混杂。
# 正式因果识别将在第 15 章介绍。
#
# 首先执行**特征 × 期限扫描**，扩展
# [`07_multiple_testing`](07_multiple_testing.ipynb) 的 ETF 结果；在该结果中，
# 5 日期限没有任何特征通过 BH-FDR。扫描发现，lookback 较长的动量特征
# （126 日以上）在月度期限具有显著横截面信息，这与既有学术结论一致
# （Jegadeesh 与 Titman，1993；Asness 等，2013）。随后从扫描结果中选择两个特征，
# 应用三项诊断检查：
#
# - **12-1 Momentum**（跳过最近一个月的 12 个月收益）：通过初步筛选，
#   但需要结合诊断条件使用。它包含真实横截面信息，在 lag 0 最强，
#   不预测 Treasury 收益，但效果集中于低波动 regime。
# - **Short-term reversal**（1 日收益取负）：未通过筛选。
#   21 日期限不存在显著 IC，这与微观结构效应无法转化为月度预测力的判断一致。
#
# ## 学习目标
#
# 1. 执行多特征、多期限 IC 扫描，定位信号所在区域
# 2. 使用 DAG 术语陈述假设机制，包括 confounder、mediator 和 collider
# 3. 实现 timing placebo：平移特征并检查 IC half-life
# 4. 执行 shared-driver 检查：不相关结果不应出现效应
# 5. 评估 regime 异质性：检查不同 VIX regime 下的 IC 稳定性
# 6. 将结果解释为筛选决策：proceed、revise 或 stop
#
# ## 对应正文
#
# 第 7.5 节在 `etfs` universe 上，使用 21 日前瞻收益标签，
# 对两个特征执行三项核心检查。本 notebook 生成正文示例引用的
# 特征扫描热力图和双特征诊断结果。
#
# **前置知识**：[`05_signal_evaluation`](05_signal_evaluation.ipynb) 与
# [`06_ic_inference`](06_ic_inference.ipynb) 介绍 IC 分析；
# [`07_multiple_testing`](07_multiple_testing.ipynb) 说明为什么需要扩展预测期限。

# %%
"""用于特征筛选的机制合理性检查。"""

from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")


# %% tags=["parameters"]
SEED = 42
START_DATE = "2010-01-01"
N_PERMUTATIONS = 200
OUTPUT_DIR = Path("07_defining_the_learning_task/output")

# %%
set_global_seeds(SEED)


# %% [markdown]
# ## 1. 动机：为什么扩展搜索范围？
#
# [`07_multiple_testing`](07_multiple_testing.ipynb) 的多重检验扫描发现，
# 在 ETF 5 日期限下，13 个短 lookback 特征中没有一个通过 BH-FDR 校正。
# 可能有两种解释：特征确实没有信息，或对包含 100 个资产的 universe 而言，
# 5 日期限太短，无法表现横截面预测力。跨资产动量在月度及更长期限已有充分证据
# （Asness、Moskowitz 与 Pedersen，2013），但在周频基本不存在。
#
# 为区分两种解释，这里对 10 个特征和 3 个期限（5 日、21 日、63 日）执行扫描。
# 扫描用于判断哪些特征-期限组合包含信号，并从中选择两个特征
# 进行后续机制合理性检查。

# %% [markdown]
# ## 2. 加载数据
#
# 使用完整 ETF universe，其中约有 92 个非债券资产，并从 FRED 宏观数据加载 VIX，
# 用于按 regime 分组。分析 universe 排除 Treasury ETF，
# 但保留 IEF 作为 shared-driver 对照。

# %%
etfs = load_etfs()

END_DATE = date(2024, 1, 1)

etfs = etfs.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).sort(["symbol", "timestamp"])

print(f"ETF universe: {etfs['symbol'].n_unique()} symbols, {len(etfs):,} rows")
print(f"Date range: {etfs['timestamp'].min()} to {etfs['timestamp'].max()}")

# %%
# 加载 VIX，用于按 regime 分组
vix_raw = load_macro(series=["vixcls"])
vix = vix_raw.filter(
    (pl.col("timestamp") >= date.fromisoformat(START_DATE)) & (pl.col("timestamp") < END_DATE)
).drop_nulls(subset=["vixcls"])

print(f"VIX: {len(vix):,} observations")
print(f"VIX range: {vix['vixcls'].min():.1f} to {vix['vixcls'].max():.1f}")

# %%
# 计算 Treasury 21 日前瞻收益，作为 shared-driver 对照
TREASURY_SYMBOL = "IEF"  # 7-10 年期美国国债 ETF
LABEL_HORIZON = 21  # 天

treasury_fwd = (
    etfs.filter(pl.col("symbol") == TREASURY_SYMBOL)
    .sort("timestamp")
    .with_columns(
        (pl.col("close").shift(-LABEL_HORIZON) / pl.col("close")).log().alias("treasury_fwd_return")
    )
    .select(["timestamp", "treasury_fwd_return"])
    .drop_nulls()
)

# %% [markdown]
# ### 计算特征与标签
#
# 计算 10 个特征，覆盖 momentum、reversal、trend 和 volatility 四个家族，
# 并计算 5 日、21 日和 63 日三个期限的前瞻收益。所有特征只使用时点 $t$
# 已可得数据，不存在前视。12-1 momentum 遵循学术惯例，跳过最近一个月，
# 以避免短期反转污染。

# %%
# 从分析 universe 中排除 Treasury/Bond ETF
TREASURY_SYMBOLS = ["IEF", "TLT", "SHY", "AGG", "BND", "TIP", "GOVT", "BNDX", "VGSH"]

analysis = (
    etfs.filter(~pl.col("symbol").is_in(TREASURY_SYMBOLS))
    .with_columns(
        # 用于计算波动率的日收益率
        pl.col("close").pct_change().over("symbol").alias("daily_ret"),
    )
    .with_columns(
        # ── 动量特征 ──
        (pl.col("close") / pl.col("close").shift(21).over("symbol")).log().alias("mom_21d"),
        (pl.col("close") / pl.col("close").shift(63).over("symbol")).log().alias("mom_63d"),
        (pl.col("close") / pl.col("close").shift(126).over("symbol")).log().alias("mom_126d"),
        (pl.col("close") / pl.col("close").shift(252).over("symbol")).log().alias("mom_252d"),
        # 12-1：跳过最近一个月，采用 Jegadeesh-Titman 惯例
        (pl.col("close").shift(21).over("symbol") / pl.col("close").shift(252).over("symbol"))
        .log()
        .alias("mom_12_1"),
        # 过去 126 日年化波动率
        (pl.col("daily_ret").rolling_std(126).over("symbol") * np.sqrt(252)).alias("vol_126d"),
        # ── 反转特征 ──
        (pl.col("close").shift(1).over("symbol") / pl.col("close")).log().alias("rev_1d"),
        (pl.col("close").shift(5).over("symbol") / pl.col("close")).log().alias("rev_5d"),
        # ── 趋势 ──
        (
            (pl.col("close") - pl.col("close").rolling_mean(200).over("symbol"))
            / pl.col("close").rolling_mean(200).over("symbol")
        ).alias("dist_200ma"),
        # ── 波动率 ──
        (
            pl.col("daily_ret").rolling_std(20).over("symbol")
            / pl.col("daily_ret").rolling_std(60).over("symbol")
        ).alias("rvol_ratio"),
        # ── 前瞻收益（标签）──
        (pl.col("close").shift(-5).over("symbol") / pl.col("close")).log().alias("fwd_5d"),
        (pl.col("close").shift(-21).over("symbol") / pl.col("close")).log().alias("fwd_21d"),
        (pl.col("close").shift(-63).over("symbol") / pl.col("close")).log().alias("fwd_63d"),
    )
)

# %%
# 风险调整特征与标签别名；依赖上一步计算的 vol_126d
analysis = analysis.with_columns(
    (pl.col("mom_126d") / pl.col("vol_126d")).alias("adj_mom_126d"),
    pl.col("fwd_21d").alias("forward_return"),
)

# %%
# 合并 VIX，用于按 regime 分组
analysis = analysis.join(vix, on="timestamp", how="left").drop_nulls(subset=["vixcls"])

# 合并 Treasury 前瞻收益，用于 shared-driver 检查
analysis = analysis.join(treasury_fwd, on="timestamp", how="left").drop_nulls(
    subset=["treasury_fwd_return"]
)

n_symbols = analysis["symbol"].n_unique()
n_dates = analysis["timestamp"].n_unique()
print(f"Analysis panel: {len(analysis):,} rows, {n_symbols} symbols, {n_dates:,} dates")
if n_dates > 0:
    print(f"Cross-section size: ~{len(analysis) // n_dates} assets per date")
else:
    print("Cross-section size: N/A (no dates after join)")

# %% [markdown]
# ## 3. 横截面 IC 函数
#
# 在每个日期上计算各特征与前瞻收益之间的 Spearman 秩相关，
# 得到 IC 时间序列。该框架与第 7.3 节一致。


# %%
def compute_cross_sectional_ic(
    df: pl.DataFrame, feature_col: str, outcome_col: str, min_obs: int = 20
) -> tuple[float, float, list[float]]:
    """在每个时间戳计算横截面 IC（Spearman）。

    返回：`(mean_ic, t_stat, ic_series)`
    """
    groups = df.select("timestamp", feature_col, outcome_col).partition_by(
        "timestamp", as_dict=True
    )

    ic_values = []
    for _key, group in groups.items():
        if len(group) < min_obs:
            continue
        feature = group[feature_col].to_numpy()
        outcome = group[outcome_col].to_numpy()
        if np.std(feature) < 1e-10 or np.std(outcome) < 1e-10:
            continue
        ic, _ = stats.spearmanr(feature, outcome)
        if not np.isnan(ic):
            ic_values.append(ic)

    if not ic_values:
        return np.nan, np.nan, []

    ic_array = np.array(ic_values)
    mean_ic = np.mean(ic_array)
    std_ic = np.std(ic_array, ddof=1)
    t_stat = mean_ic / (std_ic / np.sqrt(len(ic_array))) if std_ic > 0 else np.nan

    return mean_ic, t_stat, ic_values


# %% [markdown]
# ## 4. 特征 × 期限扫描
#
# 使用 HAC 调整推断，对 10 个特征和 3 个前瞻收益期限（5 日、21 日、63 日）
# 执行扫描。热力图显示出清晰形态：lookback 较长的动量特征（126 日以上）
# 包含显著横截面信息，而短期特征在各期限上基本都是噪声。

# %%
SCAN_FEATURES = [
    ("mom_21d", "21d Momentum"),
    ("mom_63d", "63d Momentum"),
    ("mom_126d", "126d Momentum"),
    ("mom_252d", "252d Momentum"),
    ("mom_12_1", "12-1 Momentum"),
    ("adj_mom_126d", "Risk-Adj. Mom."),
    ("rev_1d", "1d Reversal"),
    ("rev_5d", "5d Reversal"),
    ("dist_200ma", "Dist. 200d MA"),
    ("rvol_ratio", "Vol Ratio 20/60"),
]

SCAN_HORIZONS = [("fwd_5d", "5d"), ("fwd_21d", "21d"), ("fwd_63d", "63d")]

# %%
# 执行扫描：为每个特征 × 期限组合计算 IC 与 HAC t-stat
scan_rows = []
for feat_col, feat_label in SCAN_FEATURES:
    for hz_col, hz_label in SCAN_HORIZONS:
        sub = analysis.drop_nulls(subset=[feat_col, hz_col])
        _, _, ic_series = compute_cross_sectional_ic(sub, feat_col, hz_col)
        if len(ic_series) < 50:
            scan_rows.append(
                {"feature": feat_label, "horizon": hz_label, "ic": np.nan, "t_hac": np.nan}
            )
            continue
        hac = compute_ic_hac_stats(ic_series)
        scan_rows.append(
            {
                "feature": feat_label,
                "horizon": hz_label,
                "ic": round(hac["mean_ic"], 4),
                "t_hac": round(hac["t_stat"], 2),
            }
        )

scan_df = pl.DataFrame(scan_rows)

# %%
# 热力图：各特征 × 期限组合的 HAC t-statistic
feat_labels = [f[1] for f in SCAN_FEATURES]
hz_labels = [h[1] for h in SCAN_HORIZONS]

# 构建热力图矩阵
z_matrix = []
text_matrix = []
for feat_label in feat_labels:
    row_z = []
    row_text = []
    for hz_label in hz_labels:
        match = scan_df.filter((pl.col("feature") == feat_label) & (pl.col("horizon") == hz_label))
        t_val = match["t_hac"][0] if len(match) > 0 else np.nan
        ic_val = match["ic"][0] if len(match) > 0 else np.nan
        row_z.append(t_val if not np.isnan(t_val) else 0)
        sig = "*" if abs(t_val) > 2 else ""
        row_text.append(f"IC={ic_val:.3f}<br>t={t_val:.1f}{sig}" if not np.isnan(t_val) else "—")
    z_matrix.append(row_z)
    text_matrix.append(row_text)

# %%
fig = go.Figure(
    data=go.Heatmap(
        z=z_matrix,
        x=hz_labels,
        y=feat_labels,
        text=text_matrix,
        texttemplate="%{text}",
        textfont={"size": 11},
        colorscale="RdBu",
        zmid=0,
        zmin=-5,
        zmax=5,
        colorbar=dict(title="HAC t-stat"),
    )
)
fig.update_layout(
    title="Feature × Horizon IC Scan (HAC t-statistics)",
    xaxis_title="Forward Return Horizon",
    yaxis_title="Feature",
    height=450,
    width=600,
    yaxis=dict(autorange="reversed"),
)
fig.show()

# %% [markdown]
# **扫描结果：**
#
# 1. **5 日期限**：252 日动量（$t = 3.4$）、12-1 动量（$t = 3.7$）和
#    1 日反转（$t = 3.0$）达到 HAC $|t| > 2$，共 3/10 个特征。
#    两个动量项在各期限上持续存在；反转只在短期限有效，
#    后续机制检查将其判定为不稳定。
# 2. **21 日期限**：同两个动量特征仍然显著，12-1 为 $t = 3.5$，
#    252 日动量为 $t = 3.0$。更短的 21 日、63 日动量和全部非动量特征仍是噪声。
# 3. **63 日期限**：信号增强。126 日、252 日、12-1 动量以及距 200 日均线的距离
#    均达到显著性；风险调整动量接近显著。
# 4. **短期特征**：5 日反转和波动率比在任何期限都没有信号。
#    1 日反转只在 5 日期限显著（$t = 3.0$），随后未通过机制检查。
#    在当前数据上，微观结构反转效应无法转化为稳定横截面预测力。
#
# 该形态与跨资产动量的既有结论一致：该效应需要 6-12 个月的长 lookback，
# 并在月度及更长期限表现出来。

# %% [markdown]
# ### 选择特征进行深入诊断
#
# 选择两个特征进行机制合理性检查，以展示不同筛选结果：
#
# - **12-1 Momentum**（21 日 IC = 0.053，HAC $t$ = 3.5）：扫描中最强的信号。
#   按 Jegadeesh-Titman 惯例跳过最近一个月，将动量与短期反转分离。
#   需要判断：它能否通过机制检查，还是由 confounder 驱动？
# - **1-day Reversal**（21 日 IC = 0.001，HAC $t$ = 0.4；5 日期限原始
#   $t = 3.0$，到 21 日消失，并在不同 VIX regime 下翻转符号）：
#   这是接近零、由 regime 驱动的基准。预期机制检查返回 STOP，
#   说明即使短期限原始 t-stat 看似显著，框架仍会拒绝不稳定信号。

# %%
# 用于深入诊断的特征
FEATURES = {
    "mom_12_1": "12-1 Momentum",
    "rev_1d": "1-day Reversal",
}

# %% [markdown]
# ## 5. 机制假设
#
# 运行诊断前，先陈述各特征的假设因果机制，为后续结果解读提供结构。
#
# ### 特征 A：12-1 Momentum
#
# 12-1 动量信号，即 $t-252$ 到 $t-21$ 的收益，通常归因于行为性反应不足：
# 投资者吸收信息较慢，因此过去赢家会继续跑赢。另一种解释是，
# 动量只是 risk-on/risk-off regime 的代理，并未编码及时的横截面信息。
#
# ```
#        波动率 Regime（VIX）
#             /        \
#            v          v
#     12-1 Momentum -->?  前瞻收益
# ```
#
# ### 特征 B：1-day Reversal
#
# 该特征为 1 日收益取负。假设机制是由微观结构驱动的均值回归：
# 暂时性价格偏离会在数日内反转。到 21 日期限时，
# 该机制应不再具有预测力，因为效应衰减太快。
#
# ```
#       微观结构摩擦
#             |
#             v
#       1 日收益  -->?  21 日前瞻收益
# ```

# %% [markdown]
# ### 为什么执行这些检查？
#
# 这些检查只需几分钟，而完整模型流水线需要跨越多个章节。
# 其主要价值是**尽早识别无效特征**，例如 reversal 正确得到 STOP；
# 同时生成**与决策直接相关的诊断**，例如动量的 regime 集中性
# 会影响第 12 章之后的建模选择。
#
# **REVISE 是正常结果，不代表失败。** 在有效市场中，横截面 IC 通常较小，
# 约为 0.03-0.05；HAC 调整显著性也较保守。很少有单一特征能完全通过
# 三项二变量检查。比筛选标签更重要的是诊断信息：特征*在哪里*、*何时*有效。

# %% [markdown]
# ## 6. 基准 IC（HAC 调整）
#
# 报告两个特征在 21 日期限下经 HAC 调整的 IC，
# 作为后续诊断检查所检验的基准。

# %%
baseline = {}
for feat_col, feat_label in FEATURES.items():
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    ic, t, series = compute_cross_sectional_ic(sub, feat_col, "forward_return")
    hac = compute_ic_hac_stats(series) if series else {"t_stat": np.nan, "p_value": np.nan}
    baseline[feat_col] = {"ic": ic, "t": t, "series": series, "hac": hac}

print(
    pl.DataFrame(
        {
            "feature": list(FEATURES.values()),
            "mean_ic": [f"{baseline[f]['ic']:.4f}" for f in FEATURES],
            "t_naive": [f"{baseline[f]['t']:.2f}" for f in FEATURES],
            "t_hac": [f"{baseline[f]['hac']['t_stat']:.2f}" for f in FEATURES],
            "p_hac": [f"{baseline[f]['hac']['p_value']:.4f}" for f in FEATURES],
        }
    )
)

# %% [markdown]
# 12-1 momentum 的 IC = 0.053（HAC $t$ = 3.5，$p < 0.001$），
# 是统计显著的横截面信号。Reversal IC 无法与零区分（HAC $t$ = 0.2）。
# 动量的直接 t-stat 更高，是因为忽略了 IC 序列自相关；
# HAC 校正更保守，但结果仍显著。

# %% [markdown]
# ## 7. 可复用诊断函数
#
# 将各项证伪检验提取为可复用函数，以便系统地对两个特征应用相同检查。


# %%
def run_timing_placebo(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    lags: list[int] | None = None,
) -> tuple[pl.DataFrame, str, str]:
    """按递增 lag 将特征向后平移，并重新计算 IC。

    在每个 lag 上使用 HAC 调整推断。报告 IC half-life 作为诊断，
    而不使用固定衰减阈值。

    返回：`(lag_results_df, result_label, interpretation_msg)`
    """
    if lags is None:
        lags = [0, 5, 21, 42, 63, 126, 252]

    lag_rows = []
    for lag in lags:
        col_name = f"{feature_col}_lag{lag}"
        lagged = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias(col_name)
        ).drop_nulls(subset=[col_name])
        ic, _, ic_series = compute_cross_sectional_ic(lagged, col_name, outcome_col)
        hac = compute_ic_hac_stats(ic_series) if ic_series else {"t_stat": np.nan}
        lag_rows.append({"lag": lag, "ic": ic, "t_hac": hac["t_stat"]})

    lag_df = pl.DataFrame(lag_rows)

    # IC half-life：|IC| 首次降至 lag 0 时 |IC| 的 50% 所对应的最小 lag
    ic_0 = lag_df.filter(pl.col("lag") == 0)["ic"][0]
    half_target = abs(ic_0) * 0.5
    half_life = None
    ics = lag_df["ic"].to_list()
    lag_vals = lag_df["lag"].to_list()
    for i in range(1, len(lag_vals)):
        if abs(ics[i]) <= half_target and abs(ics[i - 1]) > half_target:
            frac = (abs(ics[i - 1]) - half_target) / (abs(ics[i - 1]) - abs(ics[i]))
            half_life = lag_vals[i - 1] + frac * (lag_vals[i] - lag_vals[i - 1])
            break

    # 评估 lag 0 的 IC 是否同时具有 HAC 显著性和有意义的衰减
    t_0 = lag_df.filter(pl.col("lag") == 0)["t_hac"][0]
    sig_0 = abs(t_0) > 2.0 if not np.isnan(t_0) else False

    # 检查较远 lag（>= 42 日，明显超过常见 lookback）上 IC 是否上升
    # 只有增幅明显时才标记；相邻 lag 的噪声不计入
    distant = [(lag_vals[i], abs(ics[i])) for i in range(1, len(ics)) if lag_vals[i] >= 42]
    ic_increases = any(abs_ic > abs(ic_0) * 1.5 for _, abs_ic in distant)

    if sig_0 and half_life is not None:
        result = "PASS"
        msg = f"IC half-life ≈ {half_life:.0f}d (HAC t₀={t_0:.1f})"
    elif not sig_0 and abs(ic_0) < 0.005:
        result = "STOP"
        msg = f"No timely signal (IC₀={ic_0:.4f}, HAC t₀={t_0:.1f})"
    elif ic_increases:
        result = "STOP"
        msg = f"IC increases at distant lags (HAC t₀={t_0:.1f})"
    elif half_life is not None:
        result = "CAUTION"
        msg = (
            f"IC decays (half-life ≈ {half_life:.0f}d) but marginal significance (HAC t₀={t_0:.1f})"
        )
    else:
        ic_range = [abs(ic) for ic in ics]
        result = "CAUTION"
        msg = (
            f"IC persists without clear decay; |IC| range "
            f"[{min(ic_range):.4f}, {max(ic_range):.4f}] (HAC t₀={t_0:.1f})"
        )

    return lag_df, result, msg


# %% [markdown]
# ### Shared-Driver 检查
# 检验共同外生因素 Treasury 收益或置换对照，
# 是否能够解释观测到的特征-结果相关性。


# %%
def run_shared_driver_check(
    df: pl.DataFrame,
    feature_col: str,
    baseline_ic: float,
    n_permutations: int = 200,
    seed: int = 42,
) -> tuple[dict, str]:
    """执行 shared-driver（Treasury）检查与置换对照。

    Treasury 检查采用带 HAC 推断的横截面均值方法：
    在每个日期计算特征横截面均值，再将日度特征均值序列与 Treasury 前瞻收益相关。
    这样可以避免逐资产时间序列回归，并生成适合 HAC 调整的单一 IC 序列。

    返回：`(metrics_dict, result_label)`
    """
    # Shared-driver 检查：特征横截面均值与 Treasury 前瞻收益
    daily_mean_feat = (
        df.group_by("timestamp")
        .agg(pl.col(feature_col).mean().alias("mean_feature"))
        .sort("timestamp")
    )
    tsy_series = (
        df.select("timestamp", "treasury_fwd_return").unique(subset=["timestamp"]).sort("timestamp")
    )
    shared = daily_mean_feat.join(tsy_series, on="timestamp", how="inner").drop_nulls()

    # 计算滚动秩相关，形成用于 HAC 的 IC 序列
    # 63 日窗口近似一个季度；相邻窗口共享 62/63 的数据，
    # 因而有效样本量远小于窗口数量。对结果序列执行 HAC 调整可部分处理该问题，
    # 但仍应谨慎解读临界 t-stat。
    feat_arr = shared["mean_feature"].to_numpy()
    tsy_arr = shared["treasury_fwd_return"].to_numpy()
    WINDOW = 63
    tsy_ic_series = []
    for i in range(WINDOW, len(feat_arr)):
        f_w = feat_arr[i - WINDOW : i]
        t_w = tsy_arr[i - WINDOW : i]
        if np.std(f_w) > 1e-10 and np.std(t_w) > 1e-10:
            rho, _ = stats.spearmanr(f_w, t_w)
            if not np.isnan(rho):
                tsy_ic_series.append(rho)

    if tsy_ic_series:
        hac_tsy = compute_ic_hac_stats(tsy_ic_series)
        ic_tsy = hac_tsy["mean_ic"]
        t_tsy = hac_tsy["t_stat"]
    else:
        ic_tsy, t_tsy = np.nan, np.nan
    tsy_pass = abs(t_tsy) < 2.0 if not np.isnan(t_tsy) else True

    # 置换对照：横截面打乱
    rng = np.random.default_rng(seed)
    null_ics = []
    for _ in range(n_permutations):
        shuffled = df.with_columns(
            pl.col("forward_return")
            .shuffle(seed=rng.integers(0, 2**31))
            .over("timestamp")
            .alias("shuffled_return")
        )
        ic_perm, _, _ = compute_cross_sectional_ic(shuffled, feature_col, "shuffled_return")
        null_ics.append(ic_perm)

    null_ics = np.array(null_ics)
    perm_p = np.mean(np.abs(null_ics) >= abs(baseline_ic))
    perm_pass = perm_p < 0.05

    metrics = {
        "ic_treasury": ic_tsy,
        "t_treasury": t_tsy,
        "tsy_pass": tsy_pass,
        "perm_p": perm_p,
        "perm_pass": perm_pass,
        "n_rolling_windows": len(tsy_ic_series),
        "n_permutations": n_permutations,
    }

    if tsy_pass and perm_pass:
        result = "PASS"
    elif not tsy_pass and not perm_pass:
        result = "STOP"
    else:
        result = "CAUTION"

    return metrics, result


# %% [markdown]
# ### Regime 异质性
# 按 VIX regime 分组，检验信号有效性是否随市场状态变化。


# %%
def run_regime_heterogeneity(
    df: pl.DataFrame,
    feature_col: str,
    outcome_col: str = "forward_return",
    vix_low: float = 15,
    vix_high: float = 22,
) -> tuple[list[dict], str, str]:
    """按 VIX regime 分组并评估 IC 异质性。

    这是异质性诊断，不是混杂检验。它检查特征-结果关联是否随市场状态变化，
    但不能区分混杂与真实 effect modification。

    在各分区使用 HAC 调整推断。决策逻辑如下：
    - PASS：IC 符号不变，幅度变化小于 2 倍
    - CAUTION：符号稳定但幅度变化超过 2 倍；或符号翻转，
      但反向分区不显著（HAC |t| < 2）
    - STOP：符号翻转且反向分区显著，同时无条件 IC ≈ 0

    返回：`(regime_results, result_label, interpretation_msg)`
    """
    partitions = [
        ("Low VIX", df.filter(pl.col("vixcls") < vix_low)),
        ("Mid VIX", df.filter((pl.col("vixcls") >= vix_low) & (pl.col("vixcls") <= vix_high))),
        ("High VIX", df.filter(pl.col("vixcls") > vix_high)),
    ]

    # 使用 HAC 计算无条件 IC
    ic_unc, _, ic_series_unc = compute_cross_sectional_ic(df, feature_col, outcome_col)
    hac_unc = compute_ic_hac_stats(ic_series_unc) if ic_series_unc else {"t_stat": np.nan}
    unc_sign = np.sign(ic_unc) if ic_unc != 0 else 0
    unc_sig = abs(hac_unc["t_stat"]) > 2.0 if not np.isnan(hac_unc["t_stat"]) else False

    regime_results = []
    for name, partition_df in partitions:
        ic, _, ic_series = compute_cross_sectional_ic(partition_df, feature_col, outcome_col)
        hac = compute_ic_hac_stats(ic_series) if ic_series else {"t_stat": np.nan}
        regime_results.append(
            {"regime": name, "ic": ic, "t_hac": hac["t_stat"], "n": len(partition_df)}
        )

    # 结合 HAC 显著性评估符号稳定性
    valid = [r for r in regime_results if not np.isnan(r["ic"])]
    has_significant_opposite = False
    has_nonsig_opposite = False

    for r in valid:
        if r["ic"] != 0 and np.sign(r["ic"]) != unc_sign:
            if not np.isnan(r["t_hac"]) and abs(r["t_hac"]) > 2.0:
                has_significant_opposite = True
            else:
                has_nonsig_opposite = True

    signs = [np.sign(r["ic"]) for r in valid if r["ic"] != 0]
    all_same_sign = len(set(signs)) <= 1 if signs else False

    if all_same_sign:
        ic_vals = [abs(r["ic"]) for r in valid if r["ic"] != 0]
        magnitude_ratio = (
            max(ic_vals) / min(ic_vals) if ic_vals and min(ic_vals) > 1e-6 else float("inf")
        )
        if magnitude_ratio < 2.0:
            result = "PASS"
            msg = "IC maintains sign and magnitude across VIX regimes"
        else:
            result = "CAUTION"
            msg = f"IC sign stable but magnitude varies {magnitude_ratio:.1f}x"
    elif has_significant_opposite and not unc_sig:
        result = "STOP"
        msg = "IC flips sign (HAC sig.) and unconditional IC ≈ 0 — aggregation artifact"
    elif has_significant_opposite and unc_sig:
        result = "CAUTION"
        msg = "IC flips sign (HAC sig.) but unconditional IC is itself significant"
    else:
        result = "CAUTION"
        msg = "IC changes sign in one regime but not significantly (HAC)"

    return regime_results, result, msg


# %% [markdown]
# ## 8. 对两个特征运行全部检查
#
# 对 12-1 momentum 和 1-day reversal 分别应用各项合理性检查，
# 并汇总结果形成对比评分卡。全部 t-statistic 均使用 Newey-West（HAC）标准误，
# 以计入重叠 IC 序列的序列依赖。

# %% [markdown]
# ### 8.1 时序安慰剂检验（Timing Placebo）
#
# 对 lookback 为 $L$ 的滚动窗口特征，平移 $\Delta$ 后的版本与原特征
# 大约共享 $(L - \Delta)/L$ 的输入，因此 IC 持续性存在机械下限。
# 所以应把 IC-lag 形态作为**诊断**，观察信息老化时 IC 如何变化，
# 而不应用固定衰减阈值。应更重视超出 lookback 窗口的 lag。
#
# 对 lookback 约 231 个交易日的 12-1 momentum，将 lag 网格延伸至 252 日，
# 使最远 lag 完全超出 lookback 窗口。

# %%
timing = {}

# 12-1 Momentum：针对约 231 日长 lookback 使用扩展 lag 网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["mom_12_1", "forward_return"]),
    "mom_12_1",
    lags=[0, 5, 21, 42, 63, 126, 252],
)
timing["mom_12_1"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['mom_12_1']}: {result} — {msg}")

# 1-day Reversal：针对 1 日短 lookback 使用细粒度网格
lag_df, result, msg = run_timing_placebo(
    analysis.drop_nulls(subset=["rev_1d", "forward_return"]),
    "rev_1d",
    lags=[0, 1, 2, 5, 10, 21],
)
timing["rev_1d"] = {"lag_df": lag_df, "result": result, "msg": msg}
print(f"{FEATURES['rev_1d']}: {result} — {msg}")

# %%
# 并列展示 timing placebo 结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    lag_df = timing[feat_col]["lag_df"]
    fig.add_trace(
        go.Bar(
            x=[f"+{lag}d" for lag in lag_df["lag"].to_list()],
            y=lag_df["ic"].to_list(),
            marker_color="#2166ac",
            showlegend=False,
        ),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

fig.update_layout(height=350, title="Timing Placebo: IC Decay with Feature Staleness")
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.update_xaxes(title_text="Feature Lag", row=1, col=1)
fig.update_xaxes(title_text="Feature Lag", row=1, col=2)
fig.show()

# %% [markdown]
# 12-1 momentum IC 在 lag 0 最强（IC = 0.053），随后逐渐衰减，
# 到 lag 252 日约为 0.034。这种持续性部分来自机械重叠：lookback 为 231 日时，
# 平移特征与原特征共享大部分输入。关键诊断是 IC 在 lag 0 达到峰值，
# 说明最新版本信息最强；即使完全陈旧的 lag 252 日版本已经超出 lookback，
# 仍保留部分预测力。Reversal IC 在所有 lag 上都接近零，没有可供衰减的及时信息。

# %% [markdown]
# ### 8.2 Shared-Driver 检查
#
# 检验各特征横截面均值是否预测 Treasury（IEF）21 日前瞻收益。
# 对 12-1 momentum，通过 risk-on/risk-off 动态与 Treasury 同步是合理可能性，
# 因此非零 Treasury IC 只会提示 shared-driver 风险，
# 而不能严格证伪机制。

# %%
n_perms = N_PERMUTATIONS

nc = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return", "treasury_fwd_return"])
    metrics, result = run_shared_driver_check(
        sub, feat_col, baseline[feat_col]["ic"], n_permutations=n_perms
    )
    nc[feat_col] = {"metrics": metrics, "result": result}
    m = metrics
    print(
        f"{FEATURES[feat_col]}: {result}\n"
        f"  Treasury IC={m['ic_treasury']:.4f} (HAC t={m['t_treasury']:.2f}), "
        f"Perm p={m['perm_p']:.3f}"
    )

# %% [markdown]
# 12-1 momentum 通过两项检查：其横截面均值不能显著预测 Treasury 收益
# （HAC $t$ = 0.2），且 IC 明显高于置换零分布（$p < 0.001$）。
# Reversal 的 Treasury IC 也接近零，但置换检验不拒绝零假设（$p$ = 0.38），
# 其无条件 IC 无法与打乱后的噪声区分。

# %% [markdown]
# ### 8.3 Regime 异质性（VIX Regimes）
#
# 只有当反向符号分区满足 HAC $|t| > 2$，**并且**无条件 IC 本身不显著时，
# 符号翻转才标记为 STOP。在检验力较低的子样本中，符号相反的小 IC
# 可能只是噪声，而不是真实异质性。这里预先规定这一判定标准。

# %%
# 使用三分位数切分。改用中位数或四分位数时，定性结果相近；
# 关键诊断是符号稳定性，而不是精确边界。
VIX_LOW_THRESHOLD = 15
VIX_HIGH_THRESHOLD = 22

cond = {}
for feat_col in FEATURES:
    sub = analysis.drop_nulls(subset=[feat_col, "forward_return"])
    regime_results, result, msg = run_regime_heterogeneity(
        sub, feat_col, vix_low=VIX_LOW_THRESHOLD, vix_high=VIX_HIGH_THRESHOLD
    )
    cond[feat_col] = {"regimes": regime_results, "result": result, "msg": msg}
    print(f"\n{FEATURES[feat_col]}: {result} — {msg}")
    for r in regime_results:
        print(f"  {r['regime']:10s}: IC={r['ic']:+.4f} (HAC t={r['t_hac']:+.2f}, n={r['n']:,})")

# %%
# 并列展示条件分组结果
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=["(a) 12-1 Momentum", "(b) 1-day Reversal"],
    shared_yaxes=True,
)

for i, feat_col in enumerate(FEATURES):
    regimes = cond[feat_col]["regimes"]
    ic_unc = baseline[feat_col]["ic"]
    x_labels = [r["regime"] for r in regimes] + ["Unconditional"]
    y_values = [r["ic"] for r in regimes] + [ic_unc]
    colors = ["#2166ac"] * len(regimes) + ["#f97316"]

    fig.add_trace(
        go.Bar(x=x_labels, y=y_values, marker_color=colors, showlegend=False),
        row=1,
        col=i + 1,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=i + 1)

fig.update_layout(height=350, title="Regime Heterogeneity: IC by VIX Regime")
fig.update_yaxes(title_text="Mean IC", row=1, col=1)
fig.show()

# %% [markdown]
# ### 出版图表中间产物
#
# 书中的评分卡图读取紧凑中间产物，因此修改格式时无需重新执行
# ETF/VIX 数据准备或置换检验。

# %%
FIGURE_7_10_LAGS = [0, 1, 5, 21, 63, 126, 252]
FIGURE_7_10_FEATURES = {"mom_12_1": "12-1 Momentum", "rev_1d": "1-day Reversal"}


def _figure_7_10_timing(df: pl.DataFrame, feature_col: str) -> np.ndarray:
    # shift().over("symbol") 对顺序敏感；先在各 symbol 内按时间排序，
    # 确保 lagged value 与正确的历史记录对齐
    df = df.sort(["symbol", "timestamp"])
    lag_ics = []
    for lag in FIGURE_7_10_LAGS:
        shifted = df.with_columns(
            pl.col(feature_col).shift(lag).over("symbol").alias("_shifted")
        ).drop_nulls(subset=["_shifted", "forward_return"])
        lag_ics.append(compute_cross_sectional_ic(shifted, "_shifted", "forward_return")[0])
    return np.array(lag_ics)


def _figure_7_10_regime(df: pl.DataFrame, feature_col: str) -> np.ndarray:
    regimes = [
        df.filter(pl.col("vixcls") < VIX_LOW_THRESHOLD),
        df.filter(
            (pl.col("vixcls") >= VIX_LOW_THRESHOLD) & (pl.col("vixcls") <= VIX_HIGH_THRESHOLD)
        ),
        df.filter(pl.col("vixcls") > VIX_HIGH_THRESHOLD),
    ]
    return np.array(
        [compute_cross_sectional_ic(regime, feature_col, "forward_return")[0] for regime in regimes]
    )


def _figure_7_10_permutation(
    df: pl.DataFrame, feature_col: str, baseline_ic: float
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(SEED)
    perm_ics = []
    for _ in range(N_PERMUTATIONS):
        shuffled = df.with_columns(
            pl.col(feature_col)
            .shuffle(seed=rng.integers(0, 2**31))
            .over("timestamp")
            .alias("_shuf")
        )
        perm_ics.append(compute_cross_sectional_ic(shuffled, "_shuf", "forward_return")[0])
    perm_ics_arr = np.array(perm_ics)
    perm_p = float(np.mean(np.abs(perm_ics_arr) >= abs(baseline_ic)))
    return perm_ics_arr, perm_p


def write_figure_7_10_artifact() -> Path:
    artifact_data: dict[str, np.ndarray | float] = {"common_lags": np.array(FIGURE_7_10_LAGS)}
    for feature_col in FIGURE_7_10_FEATURES:
        sub = analysis.drop_nulls(subset=[feature_col, "forward_return", "vixcls"])
        baseline_ic = compute_cross_sectional_ic(sub, feature_col, "forward_return")[0]
        perm_ics, perm_p = _figure_7_10_permutation(sub, feature_col, baseline_ic)
        artifact_data[f"baseline__{feature_col}"] = baseline_ic
        artifact_data[f"timing__{feature_col}"] = _figure_7_10_timing(sub, feature_col)
        artifact_data[f"regime__{feature_col}"] = _figure_7_10_regime(sub, feature_col)
        artifact_data[f"perm__{feature_col}"] = perm_ics
        artifact_data[f"perm_p__{feature_col}"] = perm_p

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT_DIR / "figure_7_10_inputs.npz"
    np.savez(artifact, **artifact_data)
    return artifact


figure_7_10_artifact = write_figure_7_10_artifact()
print(f"Wrote publication figure artifact: {figure_7_10_artifact}")

# %% [markdown]
# 12-1 momentum 在全部 VIX regime 下均保持正 IC，但幅度相差约 5 倍：
# 低 VIX 时最强（IC = 0.086，HAC $t$ = 3.9），高 VIX 时衰减
# （IC = 0.017，$t$ = 0.6）。这与已有充分记录的 momentum crash 现象一致：
# 动量策略在高波动环境下受损（Daniel 与 Moskowitz，2016）。
# 各 regime 符号保持稳定，因此结论为 CAUTION，即幅度变化，而不是 STOP。
#
# Reversal 出现显著符号翻转：低 VIX 时 IC 为负（HAC $t$ = -2.6），
# 高 VIX 时 IC 为正（HAC $t$ = 2.5），使无条件 IC 接近零。
# 这是典型聚合伪影：特征在不同波动率状态下编码相反信息，因此结论为 STOP。
#
# **注意**：该检查不能区分混杂与真实 effect modification。
# IC 随 regime 变化的特征可能受到混杂，也可能存在状态相关机制。
# 第 15 章将使用多变量敏感性分析区分两种情况。

# %% [markdown]
# ## 9. Collider Bias：合成示例
#
# 该模拟放在三项主要检查之后，因为用途不同：它用于说明第 2 节的 DAG 概念，
# 而不是诊断某个特定特征。希望先巩固 DAG 术语的读者可以提前阅读本节。
#
# 正文将 **collider bias** 定义为：对特征和标签的共同*结果*进行条件化，
# 会在二者之间制造虚假关联。下面用简短模拟具体说明。
#
# **设定**：Momentum（$X$）与前瞻收益（$Y$）相互独立。Fund flows（$Z$）
# 同时由二者决定：$Z = \beta_1 X + \beta_2 Y + \varepsilon$。
# 因为 $Z$ 是 collider，对其条件化会打开 $X$ 与 $Y$ 之间的路径。

# %%
# Collider bias 模拟
rng_collider = np.random.default_rng(123)
n_obs = 5000

# X（momentum）与 Y（前瞻收益）相互独立
X = rng_collider.standard_normal(n_obs)
Y = rng_collider.standard_normal(n_obs)

# Z（fund flows）是二者的共同结果
Z = 0.5 * X + 0.5 * Y + rng_collider.standard_normal(n_obs) * 0.5

# 无条件相关应约等于 0
rho_uncond, _ = stats.spearmanr(X, Y)

# 条件 Z > 中位数，即选择高资金流基金：产生虚假相关
high_Z = np.median(Z) < Z
rho_cond, _ = stats.spearmanr(X[high_Z], Y[high_Z])

print(
    pl.DataFrame(
        {
            "condition": ["Unconditional", "Conditional on Z > median"],
            "spearman_rho": [f"{rho_uncond:.4f}", f"{rho_cond:.4f}"],
            "interpretation": [
                "X and Y are independent (as generated)",
                "Spurious negative correlation — collider bias",
            ],
        }
    )
)

# %% [markdown]
# 对高 fund flows 这一 collider 条件化，会在 momentum 与收益之间引入负相关：
# 在高资金流基金中，强动量对应较弱收益，反之亦然。这是条件化造成的伪影，
# 不是真实效应。实务上，不要对同时由特征和标签*导致*的变量进行条件化。

# %% [markdown]
# ## 10. 合理性评分卡
#
# 汇总结果形成双特征评分卡，与第 7.3 节的 proceed / revise / stop 框架一致。

# %%
# 为两个特征构建评分卡
scorecard_rows = []
for feat_col, feat_label in FEATURES.items():
    nc_m = nc[feat_col]["metrics"]
    cond_regimes = cond[feat_col]["regimes"]
    t_lag = timing[feat_col]["lag_df"]
    ic_0 = t_lag.filter(pl.col("lag") == 0)["ic"][0]

    # IC 衰减：找到网格中的最后一个 lag，并计算衰减百分比
    last_lag = t_lag["lag"].max()
    ic_last = t_lag.filter(pl.col("lag") == last_lag)["ic"][0]
    decay = ((ic_0 - ic_last) / abs(ic_0) * 100) if ic_0 != 0 else 0

    scorecard_rows.append(
        {
            "feature": feat_label,
            "timing": timing[feat_col]["result"],
            "timing_detail": f"IC decay {decay:.0f}% at {last_lag}d",
            "shared_driver": nc[feat_col]["result"],
            "sd_detail": f"Tsy HAC t={nc_m['t_treasury']:.1f}, perm p={nc_m['perm_p']:.3f}",
            "regime": cond[feat_col]["result"],
            "regime_detail": ", ".join(f"{r['regime']}: {r['ic']:+.4f}" for r in cond_regimes),
        }
    )

scorecard = pl.DataFrame(scorecard_rows)
print(f"Label: 21-day forward return | Universe: ETFs | N={len(analysis):,}")
display(scorecard.select("feature", "timing", "shared_driver", "regime"))

# %%
# 筛选决策
for feat_col, feat_label in FEATURES.items():
    results = [timing[feat_col]["result"], nc[feat_col]["result"], cond[feat_col]["result"]]
    n_pass = sum(r == "PASS" for r in results)
    n_stop = sum(r == "STOP" for r in results)

    if n_stop > 0:
        decision = "STOP"
    elif n_pass == 3:
        decision = "PROCEED"
    else:
        decision = "REVISE"

    print(f"{feat_label}: {decision} ({n_pass}/3 passed, checks={results})")

# %% [markdown]
# **结果解读**：12-1 momentum 得到 REVISE 或 PROCEED。它包含及时横截面信息
# （timing check），且不预测无关的 Treasury 收益（shared-driver check）。
# Regime 异质性检查发现效应在高 VIX 市场中衰减，
# 这一结果会影响规则设计，并为后续章节按 regime 建模提供依据。
#
# 1-day reversal 得到 STOP：21 日期限没有信号，没有任何 regime 驱动显著 IC，
# 且其 IC 无法与置换零分布区分。框架正确拒绝了无效信号。
#
# 对比结果说明了筛选价值：没有这些检查，研究者可能在错误期限上
# 花费大量时间建模 reversal。第 4 节扫描和本节机制检查，
# 将研究精力重新引向具有真实横截面预测力的特征。

# %% [markdown]
# ## 11. Event-Time Alignment（仅讲解概念）
#
# 第 7.5 节的第四项检查要求使用事件特征，例如 earnings surprise、FOMC announcement。
# Momentum 和 reversal 都不是事件驱动，因此本节不适用。
# 第 8 章将用基本面特征演示 event-time alignment，
# 第 9 章则用 regime transition 演示。
#
# 核心概念是：对由事件驱动的特征，IC 应集中在机制预测会产生效应的窗口。
# 风险信号包括：
# - IC 在事件*之前*达到峰值，可能是提前反应或泄漏
# - 事件前后 IC 对称，可能是 confounder，而不是因果时序

# %% [markdown]
# ## 要点
#
# 1. **特征 lookback 必须与标签期限匹配**：第 4 节扫描表明，长 lookback 动量特征
#    （126 日以上）在月度期限包含显著横截面信息，1 日、5 日等短期特征多为噪声。
#    5 日期限有 3/10 个显著特征：252 日与 12-1 动量，以及随后被机制检查判定为
#    regime-driven 的 1 日反转；21 日期限的 12-1 动量达到 HAC $t = 3.5$。
#    期限选择属于建模决策，会改变哪些特征看起来有信息。
#
# 2. **先陈述机制**：检验前画出假设 DAG，并识别潜在 confounder、mediator 和 collider。
#
# 3. **Timing placebo 是诊断，不是硬门槛**。报告 IC half-life 时要注意，
#    滚动窗口特征会因输入重叠产生机械 IC 持续性。应重点观察超出 lookback 窗口后的衰减。
#    12-1 momentum IC 在 lag 0 最强，并逐渐由 0.053 衰减到 lag 252 日的 0.034；
#    reversal 本身没有可供衰减的信号。
#
# 4. **Shared-driver 检查**用于判断特征是否预测了本不应预测的结果。
#    本例使用 Treasury 前瞻收益作经济对照，使用置换作统计对照。
#    对照结果的选择取决于特征：动量可能通过 risk-on/risk-off 动态与 Treasury 同步，
#    因此这是一项 shared-driver 诊断，而不是严格证伪。
#
# 5. **Regime 异质性**揭示 IC 是否随市场状态变化，但无法区分混杂与真实 effect modification。
#    Momentum IC 在高 VIX 市场衰减，幅度相差 5 倍，与 momentum crash 现象一致，
#    但在各 regime 下符号不变。Reversal 出现显著符号翻转，
#    是相反符号的 regime IC 相互抵消、令无条件 IC 接近零的聚合伪影。
#
# 6. **没有任何特征必然通过全部检查**。筛选框架给出 STOP（放弃）、
#    REVISE（继续调查）或 PROCEED（继续推进）等分层决策。
#    12-1 momentum 得到 REVISE 而不是 PROCEED，这是现实结果，
#    并推动后续章节采用 regime-aware modeling。Reversal 得到 STOP，
#    研究资源因而从无信息特征转移。
#
# 7. **二变量局限**：这些检查每次只检验一个特征。特征工程中最危险的 confounder
#    往往是模型中的*其他特征*。对通过初筛的特征，第 15 章将使用 partial IC、
#    double/debiased ML 等方法执行多变量敏感性分析。
#
# **下一步**：第 8 章使用基本面特征应用 event-time alignment。
# 第 15 章介绍正式因果推断工具，包括 identification、DML 和 sensitivity analysis。
