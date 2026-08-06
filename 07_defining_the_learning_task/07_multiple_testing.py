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
# # 多重检验与选择偏差
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.4 节 - 搜索记账与多重检验
#
# ## 目的
#
# 本 notebook 处理 **factor zoo 问题**：测试大量信号时，即使单项推断方法正确，
# “最佳”结果仍会被选择偏差抬高。内容包括 FDR 控制和考虑复杂度的校正方法。
#
# ## 学习目标
#
# 1. 理解为什么选择最佳 IC 会抬高估计
# 2. 使用 Benjamini-Hochberg FDR 控制发现结果
# 3. 对相关因子使用 Rademacher complexity（RAS）
# 4. 建立实用流程：HAC p-value → BH → discoveries
#
# ## Factor Zoo 问题
#
# Harvey、Liu 和 Zhu（2016）记录了截至 2015 年发表的 300 多个因子。
# 在 5% 显著性水平下，预期误发现数量为 300 × 0.05 = 15。
#
# 他们建议新因子发现使用 **t > 3.0**，而不是 2.0。
#
# ## 前置知识
#
# - `06_ic_inference`：提供逐因子的 HAC 推断；其 p-value 用于本 notebook 的
#   BH、Holm 和 Rademacher 校正
# - 熟悉 family-wise error rate（FWER）、false discovery rate（FDR），
#   以及选择作用下 Sharpe ratio 的分布

# %%
"""多重检验：用于策略评估的 Bonferroni、FDR 与 Deflated Sharpe 校正。"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import (
    benjamini_hochberg_fdr,
    compute_min_trl,
    compute_pbo,
    deflated_sharpe_ratio,
    holm_bonferroni,
    min_trl_fwer,
    multiple_testing_summary,
    rademacher_complexity,
    ras_ic_adjustment,
)
from ml4t.diagnostic.metrics import compute_ic_hac_stats, pooled_ic
from plotly.subplots import make_subplots
from scipy import stats

from data import load_etfs
from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
SEED = 42
OUTPUT_DIR = Path("07_defining_the_learning_task/output")
N_FACTORS = 100
N_PERIODS = 252
N_ASSETS = 50
N_FIGURE_SIMS = 200
N_RAD_SIMS = 5000
N_FACTORS_ZOO = 300
N_TRUE_ZOO = 15
N_PERIODS_ZOO = 1260
N_ASSETS_ZOO = 100
ETF_START_DATE = "2010-01-01"
N_RAD_ETF = 5000
N_STRATEGIES_DSR = 50
N_DAYS_DSR = 756
N_STRAT_PBO = 20
N_COMBOS_PBO = 50

# %%
set_global_seeds(SEED)


# %% [markdown]
# ## 1. 选择偏差问题
#
# 测试 N 个因子并选择最佳结果时：
# - **观测 IC**：max(IC₁, IC₂, ..., ICₙ)
# - **真实 IC**：往往低得多
#
# 在全部因子均为噪声的零假设下，最大值的期望约为：
#
# $$E[\max IC] \approx \sqrt{2 \ln N} \times \sigma_{IC}$$
#
# 这就是偶然情况下预期出现的最佳结果，即选择偏差。

# %%
# 使用合成因子模拟选择偏差
rng = np.random.default_rng(42)

n_factors = N_FACTORS
n_periods = N_PERIODS
n_assets = N_ASSETS

# 生成因子；全部为噪声，不具备真实预测力
factor_signals = rng.standard_normal((n_periods, n_assets, n_factors))
forward_returns = rng.standard_normal((n_periods, n_assets)) * 0.02

# 计算各因子的 IC
observed_ics = []
ic_series_all = []

for f in range(n_factors):
    ics = []
    for t in range(n_periods):
        ic = pooled_ic(factor_signals[t, :, f], forward_returns[t, :], method="spearman")
        ics.append(ic)

    ic_series_all.append(ics)
    observed_ics.append(np.mean(ics))

observed_ics = np.array(observed_ics)
ic_series_all = np.array(ic_series_all)

# %%
# 按 IC 选择“最佳”因子
best_idx = np.argmax(observed_ics)
best_ic = observed_ics[best_idx]

# 零假设下预期最大值：sqrt(2 * ln(N)) * std(IC)
# 注意：使用观测 IC 标准差估计 sigma_IC
ic_std = np.std(observed_ics)
expected_max_null = np.sqrt(2 * np.log(n_factors)) * ic_std

print(
    pl.DataFrame(
        {
            "metric": [
                "Factors tested",
                "Sample (days)",
                "True IC",
                "IC mean",
                "IC std",
                "IC max (selected)",
                "IC min",
                "E[max] under null",
            ],
            "value": [
                f"{n_factors}",
                f"{n_periods}",
                "0.0000",
                f"{np.mean(observed_ics):.4f}",
                f"{ic_std:.4f}",
                f"{best_ic:.4f}",
                f"{np.min(observed_ics):.4f}",
                f"{expected_max_null:.4f}",
            ],
        }
    )
)

# %%
# 展示选择偏差
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=observed_ics,
        nbinsx=25,
        name="Factor ICs",
        marker_color="#1f77b4",
        opacity=0.7,
    )
)

fig.add_vline(
    x=best_ic,
    line_dash="dash",
    line_color="#f97316",
    annotation_text=f"Selected: {best_ic:.4f}",
)

fig.add_vline(
    x=0,
    line_dash="dot",
    line_color="gray",
    annotation_text="True IC = 0",
)

fig.update_layout(
    title="Factor IC Distribution (All Noise Factors)",
    xaxis_title="Mean IC",
    yaxis_title="Count",
    template="plotly_white",
    height=350,
)

fig.show()

# %% [markdown]
# ### 出版图表中间产物
#
# 本节书中图表读取紧凑 NumPy 中间产物，因此修改格式时无需重新运行零假设模拟。

# %%


def _vectorized_rank_ic(signals_3d: np.ndarray, returns_2d: np.ndarray) -> np.ndarray:
    sig_ranks = stats.rankdata(signals_3d, axis=1)
    ret_ranks = stats.rankdata(returns_2d, axis=1)
    sig_ranks -= sig_ranks.mean(axis=1, keepdims=True)
    ret_ranks -= ret_ranks.mean(axis=1, keepdims=True)
    numer = (sig_ranks * ret_ranks[:, :, np.newaxis]).sum(axis=1)
    denom_sig = np.sqrt((sig_ranks**2).sum(axis=1))
    denom_ret = np.sqrt((ret_ranks**2).sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(numer / (denom_sig * denom_ret), nan=0.0).mean(axis=0)


def _vectorized_ic_with_pvals(
    signals_3d: np.ndarray, returns_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    sig_ranks = stats.rankdata(signals_3d, axis=1)
    ret_ranks = stats.rankdata(returns_2d, axis=1)
    sig_ranks -= sig_ranks.mean(axis=1, keepdims=True)
    ret_ranks -= ret_ranks.mean(axis=1, keepdims=True)
    numer = (sig_ranks * ret_ranks[:, :, np.newaxis]).sum(axis=1)
    denom_sig = np.sqrt((sig_ranks**2).sum(axis=1))
    denom_ret = np.sqrt((ret_ranks**2).sum(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        ics = np.nan_to_num(numer / (denom_sig * denom_ret), nan=0.0)
    mean_ics = ics.mean(axis=0)
    se_ics = ics.std(axis=0) / np.sqrt(ics.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stats = np.nan_to_num(mean_ics / se_ics, nan=0.0)
    p_values_figure = 2 * (1 - stats.norm.cdf(np.abs(t_stats)))
    return mean_ics, p_values_figure


def write_figure_7_6_artifact() -> Path:
    figure_rng = np.random.default_rng(SEED)
    figure_signals = figure_rng.standard_normal((N_PERIODS, N_ASSETS, N_FACTORS))
    figure_returns = figure_rng.standard_normal((N_PERIODS, N_ASSETS)) * 0.02
    figure_observed_ics = _vectorized_rank_ic(figure_signals, figure_returns)
    figure_best_ic = np.max(figure_observed_ics)
    figure_expected_max = np.sqrt(2 * np.log(N_FACTORS)) * np.std(figure_observed_ics)

    best_ics = np.empty(N_FIGURE_SIMS)
    n_naive_reject = np.empty(N_FIGURE_SIMS, dtype=int)
    n_bh_reject = np.empty(N_FIGURE_SIMS, dtype=int)
    bh_threshold = np.arange(1, N_FACTORS + 1) / N_FACTORS * 0.05

    for sim in range(N_FIGURE_SIMS):
        sim_signals = figure_rng.standard_normal((N_PERIODS, N_ASSETS, N_FACTORS))
        sim_returns = figure_rng.standard_normal((N_PERIODS, N_ASSETS)) * 0.02
        sim_ics, sim_pvals = _vectorized_ic_with_pvals(sim_signals, sim_returns)
        best_ics[sim] = np.max(sim_ics)
        n_naive_reject[sim] = int(np.sum(sim_pvals < 0.05))
        sorted_p = np.sort(sim_pvals)
        reject_idx = np.where(sorted_p <= bh_threshold)[0]
        n_bh_reject[sim] = int(reject_idx[-1] + 1) if len(reject_idx) else 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    artifact = OUTPUT_DIR / "figure_7_6_multiple_testing.npz"
    np.savez(
        artifact,
        observed_ics=figure_observed_ics,
        best_ic=figure_best_ic,
        expected_max=figure_expected_max,
        best_ics=best_ics,
        n_naive_reject=n_naive_reject,
        n_bh_reject=n_bh_reject,
        n_factors=N_FACTORS,
        n_sims=N_FIGURE_SIMS,
    )
    return artifact


figure_7_6_artifact = write_figure_7_6_artifact()
print(f"Wrote publication figure artifact: {figure_7_6_artifact}")

# %% [markdown]
# ## 2. Benjamini-Hochberg FDR 控制
#
# **False Discovery Rate（FDR）**控制全部拒绝结果中误发现的期望占比：
#
# $$FDR = E\left[\frac{\text{False Positives}}{\text{All Discoveries}}\right]$$
#
# BH 流程如下：
# 1. 排序 p-value：p₍₁₎ ≤ p₍₂₎ ≤ ... ≤ p₍ₙ₎
# 2. 找到满足 p₍ₖ₎ ≤ (k/n) × α 的最大 k
# 3. 拒绝第 1、2、...、k 个假设

# %%
# 计算各因子经 HAC 调整的 p-value
# 注意：必须使用 HAC p-value，而不是直接计算的 t-stat
p_values = []
for f in range(n_factors):
    hac_stats = compute_ic_hac_stats(ic_series_all[f])
    p_values.append(hac_stats["p_value"])

p_values = np.array(p_values)

# 应用 Benjamini-Hochberg
bh_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)

# 统计发现数量
naive_significant = np.sum(p_values < 0.05)
bh_significant = np.sum(bh_result["rejected"])

print(
    pl.DataFrame(
        {
            "method": ["Naive (p < 0.05)", "BH-FDR (alpha=0.05)"],
            "discoveries": [naive_significant, bh_significant],
            "expected_fp": [int(n_factors * 0.05), 0],
        }
    )
)

# %%
# 展示 BH 流程
fig = make_subplots(rows=1, cols=2, subplot_titles=["P-Value Distribution", "BH Procedure"])

# P-value 直方图；零假设下应近似均匀分布
fig.add_trace(
    go.Histogram(
        x=p_values,
        nbinsx=20,
        name="P-values",
        marker_color="#1f77b4",
    ),
    row=1,
    col=1,
)

fig.add_vline(x=0.05, line_dash="dash", line_color="#f97316", row=1, col=1)

# BH 流程可视化
sorted_idx = np.argsort(p_values)
sorted_p = p_values[sorted_idx]
ranks = np.arange(1, n_factors + 1)
bh_threshold = (ranks / n_factors) * 0.05

fig.add_trace(
    go.Scatter(
        x=ranks,
        y=sorted_p,
        mode="markers",
        name="Sorted p-values",
        marker=dict(size=5, color="#1f77b4"),
    ),
    row=1,
    col=2,
)

fig.add_trace(
    go.Scatter(
        x=ranks,
        y=bh_threshold,
        mode="lines",
        name="BH threshold",
        line=dict(dash="dash", color="#f97316"),
    ),
    row=1,
    col=2,
)

fig.update_layout(height=350, template="plotly_white")
fig.update_xaxes(title_text="P-Value", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_xaxes(title_text="Rank", row=1, col=2)
fig.update_yaxes(title_text="P-Value", row=1, col=2)

fig.show()

# %% [markdown]
# ### 2.1 Holm-Bonferroni FWER 控制
#
# BH 控制 **FDR**，即拒绝结果中误发现的期望占比。
# Holm-Bonferroni 控制 **FWER**，即出现*任意一次*误发现的概率。
#
# 当一次 false positive 都不可接受时，应使用 FWER；
# 例如部署会承担真实资本风险的新策略。

# %%
# 对同一组 p-value 应用 Holm-Bonferroni
holm_result = holm_bonferroni(p_values, alpha=0.05)
holm_significant = np.sum(holm_result["rejected"])

print(
    pl.DataFrame(
        {
            "method": ["Naive (p < 0.05)", "BH-FDR (alpha=0.05)", "Holm-Bonferroni (alpha=0.05)"],
            "discoveries": [naive_significant, bh_significant, holm_significant],
            "controls": ["Nothing", "FDR", "FWER"],
            "guarantee": [
                "None",
                "E[FP/discoveries] <= alpha",
                "P(any FP) <= alpha",
            ],
        }
    )
)

# %% [markdown]
# ## 3. Rademacher 复杂度（RAS）
#
# 当因子相互相关时，Rademacher complexity 比独立假设给出更紧的边界。
# RAS（Rademacher Anti-Serum）调整会计入假设类的实际复杂度。
#
# 同一因子的 100 个相关变体，其有效搜索复杂度低于 100 个相互独立的因子。

# %%
# 计算 Rademacher complexity
ic_matrix = ic_series_all.T  # 形状：(T, N)
ic_matrix_norm = (ic_matrix - np.mean(ic_matrix, axis=0)) / np.std(ic_matrix, axis=0, ddof=1)

n_rad_sims = N_RAD_SIMS
R_hat = rademacher_complexity(ic_matrix_norm, n_simulations=n_rad_sims, random_state=42)

# Massart bound，即独立因子情况下的理论最大值
massart_bound = np.sqrt(2 * np.log(n_factors) / n_periods)

print(
    pl.DataFrame(
        {
            "metric": ["Empirical R-hat", "Massart bound", "Ratio"],
            "value": [f"{R_hat:.4f}", f"{massart_bound:.4f}", f"{R_hat / massart_bound:.1%}"],
        }
    )
)

# %% [markdown]
# 比率接近 100% 表示因子近似独立，应施加完整多重检验惩罚。
# 比率明显低于 100% 表示候选因子存在相关性，
# 有效假设数量低于名义数量。

# %%
# 应用 RAS 调整
adjusted_ics = ras_ic_adjustment(
    observed_ic=observed_ics,
    complexity=R_hat,
    n_samples=n_periods,
    delta=0.05,
    kappa=0.5,
)

# 比较结果
n_significant_raw = np.sum(np.abs(observed_ics) > 0.01)
n_significant_ras = np.sum(np.abs(adjusted_ics) > 0.01)

print(
    pl.DataFrame(
        {
            "metric": [
                "|IC| > 0.01 before RAS",
                "|IC| > 0.01 after RAS",
                "Best observed IC",
                "Best adjusted IC",
                "Shrinkage",
            ],
            "value": [
                f"{n_significant_raw}/{n_factors}",
                f"{n_significant_ras}/{n_factors}",
                f"{best_ic:.4f}",
                f"{adjusted_ics[best_idx]:.4f}",
                f"{(best_ic - adjusted_ics[best_idx]) / best_ic:.0%}",
            ],
        }
    )
)

# %% [markdown]
# ## 4. Harvey 等（2016）的阈值
#
# 根据 300 多个已发表因子形成的 factor zoo，Harvey 等建议
# 新因子发现采用更严格阈值：
#
# | 场景 | 阈值 | 理由 |
# |---------|-----------|-----------|
# | 传统标准 | t > 2.0 | 单次检验，5% 显著性水平 |
# | 现代标准 | t > 3.0 | 计入约 300 个既有因子 |
# | 严格标准 | t > 3.5 | 用于发表新因子发现 |

# %%
# 模拟 factor zoo 场景
n_factors_zoo = N_FACTORS_ZOO
n_true = N_TRUE_ZOO
n_periods_zoo = N_PERIODS_ZOO
n_assets_zoo = N_ASSETS_ZOO

true_ic = 0.03

print(
    f"Factor zoo: {n_factors_zoo} factors ({n_true} true, IC={true_ic}), "
    f"{n_periods_zoo} days ({n_periods_zoo // 252} years), {n_assets_zoo} assets"
)

# %%
# 生成因子信号与收益率
rng_zoo = np.random.default_rng(123)
factor_signals_zoo = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo, n_factors_zoo))

# 收益率 = 基础噪声 + 仅来自真实因子的贡献
base_returns = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo)) * 0.02
true_signal = factor_signals_zoo[:, :, :n_true].sum(axis=2) * true_ic * 0.01
forward_returns_zoo = base_returns + true_signal

# 计算 IC 与 HAC p-value
zoo_results = []
is_true_factor = np.array([f < n_true for f in range(n_factors_zoo)])

for f in range(n_factors_zoo):
    ics = []
    for t in range(n_periods_zoo):
        ic = pooled_ic(factor_signals_zoo[t, :, f], forward_returns_zoo[t, :], method="spearman")
        ics.append(ic)

    hac = compute_ic_hac_stats(ics)

    zoo_results.append(
        {
            "factor": f"Factor_{f + 1:03d}",
            "mean_ic": np.mean(ics),
            "t_stat_hac": hac["t_stat"],
            "p_value_hac": hac["p_value"],
            "is_true": f < n_true,
        }
    )

zoo_df = pl.DataFrame(zoo_results)

# %%
# 应用不同阈值
alpha = 0.05

# 直接阈值：t > 2.0
naive_sig = zoo_df.filter(pl.col("t_stat_hac").abs() > 2.0)
naive_tp = naive_sig.filter(pl.col("is_true")).height
naive_fp = naive_sig.filter(~pl.col("is_true")).height

# Harvey 阈值：t > 3.0
harvey_sig = zoo_df.filter(pl.col("t_stat_hac").abs() > 3.0)
harvey_tp = harvey_sig.filter(pl.col("is_true")).height
harvey_fp = harvey_sig.filter(~pl.col("is_true")).height

# BH-FDR
p_values_zoo = zoo_df["p_value_hac"].to_numpy()
bh_zoo = benjamini_hochberg_fdr(p_values_zoo, alpha=0.05, return_details=True)
bh_significant = bh_zoo["rejected"]
bh_tp = np.sum(bh_significant & is_true_factor)
bh_fp = np.sum(bh_significant & ~is_true_factor)

# Holm-Bonferroni（FWER 控制）
holm_zoo = holm_bonferroni(p_values_zoo, alpha=0.05)
holm_significant_zoo = np.array(holm_zoo["rejected"])
holm_tp = np.sum(holm_significant_zoo & is_true_factor)
holm_fp = np.sum(holm_significant_zoo & ~is_true_factor)


def _fdr(fp, total):
    """按 false positives / total discoveries 计算已实现误发现率。"""
    return round(fp / total, 3) if total > 0 else 0.0


methods_data = [
    ("Naive (t > 2.0)", naive_sig.height, naive_tp, naive_fp),
    ("Harvey (t > 3.0)", harvey_sig.height, harvey_tp, harvey_fp),
    ("BH-FDR (alpha=0.05)", int(np.sum(bh_significant)), bh_tp, bh_fp),
    ("Holm-Bonf (alpha=0.05)", int(np.sum(holm_significant_zoo)), holm_tp, holm_fp),
]

print(
    pl.DataFrame(
        {
            "method": [m[0] for m in methods_data],
            "discoveries": [m[1] for m in methods_data],
            "true_pos": [m[2] for m in methods_data],
            "false_pos": [m[3] for m in methods_data],
            "realized_fdr": [_fdr(m[3], m[1]) for m in methods_data],
            "power": [round(m[2] / n_true, 3) for m in methods_data],
        }
    )
)

# %%
# 展示 factor zoo 结果
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["t-Statistic Distribution", "Method Comparison"]
)

# t-stat 分布
t_stats = zoo_df["t_stat_hac"].to_numpy()
true_mask = is_true_factor

fig.add_trace(
    go.Histogram(
        x=t_stats[~true_mask],
        name="Noise factors",
        marker_color="gray",
        opacity=0.6,
        nbinsx=30,
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Histogram(
        x=t_stats[true_mask],
        name="True factors",
        marker_color="#2166ac",
        opacity=0.8,
        nbinsx=15,
    ),
    row=1,
    col=1,
)

# 带标注的阈值线
for thresh, label, color in [(2.0, "t=2.0", "#f97316"), (3.0, "t=3.0", "#2166ac")]:
    for sign in [1, -1]:
        fig.add_vline(x=sign * thresh, line_dash="dash", line_color=color, row=1, col=1)
    fig.add_annotation(
        x=thresh,
        y=1,
        yref="paper",
        text=label,
        showarrow=False,
        font=dict(size=10, color=color),
        xanchor="left",
        yanchor="top",
        xshift=3,
        row=1,
        col=1,
    )

# 方法比较；使用色觉友好的蓝色与橙色
methods = ["Naive (t>2)", "Harvey (t>3)", "BH-FDR", "Holm-Bonf"]
tp_counts = [naive_tp, harvey_tp, bh_tp, holm_tp]
fp_counts = [naive_fp, harvey_fp, bh_fp, holm_fp]

fig.add_trace(
    go.Bar(x=methods, y=tp_counts, name="True Positives", marker_color="#2166ac"),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(x=methods, y=fp_counts, name="False Positives", marker_color="#f97316"),
    row=1,
    col=2,
)

fig.add_hline(
    y=n_true,
    line_dash="dot",
    line_color="gray",
    row=1,
    col=2,
    annotation_text=f"N true = {n_true}",
    annotation_position="top left",
)

fig.update_layout(height=400, template="plotly_white", barmode="stack")
fig.update_xaxes(title_text="t-Statistic (HAC)", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=2)

fig.show()

# %% [markdown]
# ## 5. 实用流程
#
# 评估大量因子时，建议采用以下流程：
#
# 1. 为每个因子**计算 HAC 调整后的 p-value**
# 2. **应用 BH-FDR** 控制误发现率
# 3. 报告发现结果时同时给出**调整后 p-value**
# 4. 因子相互相关时考虑使用 **RAS**，例如同一参数的多个变体

# %%
# 构建发现结果表
discovery_df = zoo_df.with_columns(
    [
        pl.Series("bh_rejected", bh_zoo["rejected"]),
        pl.Series("adjusted_p", bh_zoo["adjusted_p_values"]),
    ]
)

# 筛选发现结果
discoveries = discovery_df.filter(pl.col("bh_rejected")).sort("mean_ic", descending=True)

print(f"BH-FDR discoveries: {discoveries.height}/{n_factors_zoo} factors")

if discoveries.height > 0:
    print(
        discoveries.select(
            ["factor", "mean_ic", "t_stat_hac", "p_value_hac", "adjusted_p", "is_true"]
        )
    )
else:
    print("No discoveries at α=0.05")
    print("\nTop 5 candidates by IC:")
    print(
        discovery_df.sort("mean_ic", descending=True)
        .head(5)
        .select(["factor", "mean_ic", "t_stat_hac", "p_value_hac", "adjusted_p", "is_true"])
    )

# %% [markdown]
# ## 5.1 探索阶段与确认阶段
#
# 第 7.4 节建议把评估分为两个阶段：
#
# 1. **探索**：在前一部分数据上筛查全部候选，
#    根据 fold 稳定性而不是峰值表现决定晋级
# 2. **确认**：只在留出数据上重新评估晋级候选，比较集合已经缩小
#
# 确认阶段的搜索集合仅包含晋级候选，因此可以更有效地控制 FDR。

# %%
# 将 zoo 数据划分为前 80% 的探索集和后 20% 的确认集
n_explore = int(n_periods_zoo * 0.8)

explore_signals = factor_signals_zoo[:n_explore]
explore_returns = forward_returns_zoo[:n_explore]
confirm_signals = factor_signals_zoo[n_explore:]
confirm_returns = forward_returns_zoo[n_explore:]

# 探索阶段：为全部因子计算 IC 与 HAC p-value
explore_p_values = np.zeros(n_factors_zoo)
explore_ics = np.zeros(n_factors_zoo)

for f in range(n_factors_zoo):
    ics = [
        pooled_ic(explore_signals[t, :, f], explore_returns[t, :], method="spearman")
        for t in range(n_explore)
    ]
    hac = compute_ic_hac_stats(ics)
    explore_p_values[f] = hac["p_value"]
    explore_ics[f] = np.mean(ics)

# 在完整搜索集合上对探索结果应用 BH
explore_bh = benjamini_hochberg_fdr(explore_p_values, alpha=0.10, return_details=True)
promoted_idx = np.where(explore_bh["rejected"])[0]

# %%
# 确认阶段：只重新评估晋级候选
if len(promoted_idx) > 0:
    confirm_p_values = np.zeros(len(promoted_idx))
    confirm_ics = np.zeros(len(promoted_idx))

    for i, f in enumerate(promoted_idx):
        ics = [
            pooled_ic(confirm_signals[t, :, f], confirm_returns[t, :], method="spearman")
            for t in range(len(confirm_returns))
        ]
        hac = compute_ic_hac_stats(ics)
        confirm_p_values[i] = hac["p_value"]
        confirm_ics[i] = np.mean(ics)

    # 在缩小后的搜索集合上对确认结果应用 BH
    confirm_bh = benjamini_hochberg_fdr(confirm_p_values, alpha=0.05, return_details=True)
    confirmed_mask = confirm_bh["rejected"]
    confirmed_idx = promoted_idx[confirmed_mask]

    # 统计各阶段的 true/false positives
    explore_tp = np.sum(is_true_factor[promoted_idx])
    explore_fp = len(promoted_idx) - explore_tp
    confirm_tp = np.sum(is_true_factor[confirmed_idx])
    confirm_fp = len(confirmed_idx) - confirm_tp

    results = pl.DataFrame(
        {
            "stage": ["Exploration (all factors)", "Confirmation (promoted only)"],
            "search_set": [n_factors_zoo, len(promoted_idx)],
            "discoveries": [len(promoted_idx), len(confirmed_idx)],
            "true_positives": [int(explore_tp), int(confirm_tp)],
            "false_positives": [int(explore_fp), int(confirm_fp)],
            "realized_fdr": [
                round(explore_fp / len(promoted_idx), 3),
                round(confirm_fp / len(confirmed_idx), 3) if len(confirmed_idx) > 0 else 0.0,
            ],
        }
    )
    print(results)
else:
    print("No candidates promoted from exploration pass")

# %% [markdown]
# 确认阶段只处理晋级候选，搜索集合更小，因此 BH 校正不必过度收紧。
# 同时，留出数据可以避免重复使用数据导致探索阶段发现率被抬高。
# 这套两阶段流程落实了第 7.4 节“分离探索与确认”的原则。

# %% [markdown]
# ### 5.2 应用示例：ETF 特征搜索
#
# 上述合成模拟使用已知 ground truth 验证校正方法。下面将相同流程应用于
# ETF universe 的真实特征，数据与 notebooks 05、06 和 08 相同。
#
# 一共计算 13 个候选特征，包括 6 个 lookback 的动量、3 个期限的反转、
# realized volatility 和成交量比率，并使用 HAC 推断检验各自 IC 显著性。
# 对 13 项同时检验执行 BH-FDR 校正后，还有多少特征可以保留？

# %%
# 加载 ETF 数据并计算候选特征
etfs_real = load_etfs()
etf_start = datetime.strptime(ETF_START_DATE, "%Y-%m-%d")
etf_end = datetime(2024, 1, 1)

TREASURY_SYMS = ["IEF", "TLT", "SHY", "AGG", "BND", "TIP", "GOVT", "BNDX", "VGSH"]

panel = (
    etfs_real.filter(
        (pl.col("timestamp") >= etf_start)
        & (pl.col("timestamp") < etf_end)
        & ~pl.col("symbol").is_in(TREASURY_SYMS)
    )
    .sort(["symbol", "timestamp"])
    .with_columns(
        (pl.col("close").shift(-5).over("symbol") / pl.col("close")).log().alias("fwd_5d"),
        pl.col("close").pct_change().shift(1).over("symbol").alias("ret_lag1"),
    )
    .with_columns(
        *[
            (pl.col("close") / pl.col("close").shift(lb).over("symbol") - 1).alias(f"mom_{lb}d")
            for lb in [5, 10, 20, 40, 60, 120]
        ],
        (-pl.col("ret_lag1")).alias("rev_1d"),
        (-pl.col("ret_lag1").rolling_mean(3).over("symbol")).alias("rev_3d"),
        (-pl.col("ret_lag1").rolling_mean(5).over("symbol")).alias("rev_5d"),
        (pl.col("ret_lag1").rolling_std(10).over("symbol") * np.sqrt(252)).alias("rvol_10d"),
        (pl.col("ret_lag1").rolling_std(20).over("symbol") * np.sqrt(252)).alias("rvol_20d"),
        (
            pl.col("volume").rolling_mean(5).over("symbol")
            / pl.col("volume").rolling_mean(20).over("symbol")
        ).alias("vratio_5_20"),
        (
            pl.col("volume").rolling_mean(20).over("symbol")
            / pl.col("volume").rolling_mean(60).over("symbol")
        ).alias("vratio_20_60"),
    )
)

# %%
FEAT_COLS = {
    "mom_5d": "Momentum 5d",
    "mom_10d": "Momentum 10d",
    "mom_20d": "Momentum 20d",
    "mom_40d": "Momentum 40d",
    "mom_60d": "Momentum 60d",
    "mom_120d": "Momentum 120d",
    "rev_1d": "Reversal 1d",
    "rev_3d": "Reversal 3d",
    "rev_5d": "Reversal 5d",
    "rvol_10d": "RVol 10d",
    "rvol_20d": "RVol 20d",
    "vratio_5_20": "Vol Ratio 5/20",
    "vratio_20_60": "Vol Ratio 20/60",
}

panel = panel.drop_nulls(subset=["fwd_5d"] + list(FEAT_COLS.keys()))

print(
    f"ETF panel: {len(panel):,} rows, {panel['symbol'].n_unique()} symbols, "
    f"{panel['timestamp'].n_unique():,} dates"
)
print(f"Candidate features: {len(FEAT_COLS)}")

# %%
# 对每个特征计算横截面 IC，并执行 HAC 推断
groups = panel.partition_by("timestamp", as_dict=True)

etf_test_results = []
all_ic_series = []

for col, name in FEAT_COLS.items():
    ics = []
    for _key, grp in groups.items():
        if len(grp) < 20:
            continue
        f, y = grp[col].to_numpy(), grp["fwd_5d"].to_numpy()
        if np.std(f) < 1e-10 or np.std(y) < 1e-10:
            continue
        rho, _ = stats.spearmanr(f, y)
        if not np.isnan(rho):
            ics.append(rho)

    hac = compute_ic_hac_stats(ics)
    etf_test_results.append(
        {"feature": name, "ic": hac["mean_ic"], "t_hac": hac["t_stat"], "p_hac": hac["p_value"]}
    )
    all_ic_series.append(ics)

# %%
# 应用 BH-FDR、Holm-Bonferroni 与 Rademacher 分析
etf_p = np.array([r["p_hac"] for r in etf_test_results])
etf_bh = benjamini_hochberg_fdr(etf_p, alpha=0.05, return_details=True)
etf_holm = holm_bonferroni(etf_p, alpha=0.05)

# 在相关 IC 矩阵上计算 Rademacher complexity
min_len = min(len(s) for s in all_ic_series) if all_ic_series else 0
if min_len > 1:
    ic_mat = np.column_stack([s[:min_len] for s in all_ic_series])
    ic_z = (ic_mat - ic_mat.mean(axis=0)) / (ic_mat.std(axis=0, ddof=1) + 1e-10)
    n_rad_etf = N_RAD_ETF
    R_etf = rademacher_complexity(ic_z, n_simulations=n_rad_etf, random_state=42)
    massart_etf = np.sqrt(2 * np.log(len(FEAT_COLS)) / min_len)
else:
    print("Warning: Insufficient data for Rademacher complexity (min_len=0), skipping")
    R_etf = float("nan")
    massart_etf = float("nan")

etf_results_df = pl.DataFrame(
    {
        "feature": [r["feature"] for r in etf_test_results],
        "IC": [round(r["ic"], 4) for r in etf_test_results],
        "HAC_t": [round(r["t_hac"], 2) for r in etf_test_results],
        "p_HAC": [round(r["p_hac"], 4) for r in etf_test_results],
        "BH": list(etf_bh["rejected"]),
        "Holm": list(etf_holm["rejected"]),
    }
).sort("p_HAC")
display(etf_results_df)

n_naive_etf = int(np.sum(etf_p < 0.05))
n_bh_etf = int(np.sum(etf_bh["rejected"]))
n_holm_etf = int(np.sum(etf_holm["rejected"]))

print(f"\nNaive (p < 0.05): {n_naive_etf}/{len(FEAT_COLS)}")
print(f"BH-FDR (alpha=0.05):  {n_bh_etf}/{len(FEAT_COLS)}")
print(f"Holm-Bonf (alpha=0.05): {n_holm_etf}/{len(FEAT_COLS)}")
print(
    f"\nRademacher: R_hat={R_etf:.4f}, Massart={massart_etf:.4f}, ratio={R_etf / massart_etf:.0%}"
)

# %%
# 各特征 IC，按 BH-FDR 显著性着色
sort_idx = np.argsort(etf_p)
sorted_names = [etf_test_results[i]["feature"] for i in sort_idx]
sorted_ics = [etf_test_results[i]["ic"] for i in sort_idx]
sorted_bh = [bool(etf_bh["rejected"][i]) for i in sort_idx]
colors_etf = ["#2166ac" if b else "lightgray" for b in sorted_bh]

fig = go.Figure(
    go.Bar(
        y=sorted_names,
        x=sorted_ics,
        orientation="h",
        marker_color=colors_etf,
    )
)
fig.add_vline(x=0, line_dash="dash", line_color="gray")
fig.update_layout(
    title="ETF Feature IC — no feature survives BH-FDR at alpha=0.05",
    xaxis_title="Mean IC (HAC)",
    height=400,
    template="plotly_white",
)
fig.show()

# %% [markdown]
# Rademacher ratio 明显低于 100%，反映多个动量变体之间高度相关；
# 测试 6 个 lookback 并不等于 6 次独立试验。
# 即使有效惩罚较轻，经过 HAC 推断和 BH-FDR 校正后，
# 多数特征仍无法保留。
#
# 当前扫描包含 13 个相互相关的动量、反转、波动率和成交量特征；
# 执行 HAC 推断后，没有特征在 $\alpha = 0.05$ 下通过 BH-FDR。
# 单变量的二元 IC 筛查只是其中一道过滤。第 11-12 章将在多变量场景下评估相同特征，
# 届时关注的是特征对拟合模型的条件贡献，而不是单一特征显著性。
# 本节校正确保进入后续流程的特征不是纯粹因选择偏差而晋级。

# %% [markdown]
# ## 6. 输出：发现结果报告
#
# 下列 JSON 结构可作为生产日志模板。报告同时记录搜索集合规模、校正方法、
# 各方法发现数量与 Rademacher 分析，使结果自包含并可审计。

# %%
# 构建结构化输出：基础报告包含直接阈值与 Harvey 阈值
discovery_report = {
    "n_factors_tested": n_factors_zoo,
    "n_true_factors": n_true,
    "sample_periods": n_periods_zoo,
    "methods": {
        "naive_t2": {
            "threshold": "t > 2.0",
            "discoveries": int(naive_sig.height),
            "true_positives": int(naive_tp),
            "false_positives": int(naive_fp),
            "fdr": round(naive_fp / naive_sig.height, 3) if naive_sig.height > 0 else 0,
            "power": round(naive_tp / n_true, 3),
        },
        "harvey_t3": {
            "threshold": "t > 3.0",
            "discoveries": int(harvey_sig.height),
            "true_positives": int(harvey_tp),
            "false_positives": int(harvey_fp),
            "fdr": round(harvey_fp / harvey_sig.height, 3) if harvey_sig.height > 0 else 0,
            "power": round(harvey_tp / n_true, 3),
        },
    },
}

# %%
# 添加 FDR、Holm-Bonferroni 与 Rademacher 分析
discovery_report["methods"]["bh_fdr"] = {
    "alpha": 0.05,
    "discoveries": int(np.sum(bh_significant)),
    "true_positives": int(bh_tp),
    "false_positives": int(bh_fp),
    "fdr": round(bh_fp / np.sum(bh_significant), 3) if np.sum(bh_significant) > 0 else 0,
    "power": round(bh_tp / n_true, 3),
}
discovery_report["methods"]["holm_bonferroni"] = {
    "alpha": 0.05,
    "discoveries": int(np.sum(holm_significant_zoo)),
    "true_positives": int(holm_tp),
    "false_positives": int(holm_fp),
    "fdr": round(holm_fp / np.sum(holm_significant_zoo), 3)
    if np.sum(holm_significant_zoo) > 0
    else 0,
    "power": round(holm_tp / n_true, 3),
}
discovery_report["rademacher_analysis"] = {
    "empirical_complexity": round(float(R_hat), 4),
    "massart_bound": round(float(massart_bound), 4),
    "complexity_ratio": round(float(R_hat / massart_bound), 3),
}

# %%
print(json.dumps(discovery_report, indent=2))

# %% [markdown]
# ## 7. 膨胀校正 Sharpe Ratio（Deflated Sharpe Ratio，DSR）
#
# 当评估结果是策略 Sharpe ratio 而不是因子 IC 时，**Deflated Sharpe Ratio**
# （Bailey 与 López de Prado，2014）用于校正多策略测试中的选择偏差。
#
# DSR 回答的问题是：“测试 N 个策略并选择 Sharpe 最高者后，
# 该 Sharpe 确实为正的概率是多少？”
#
# $$DSR = P\left[\hat{SR} > E\left[\max_{k \in K} SR_k\right] \mid H_0\right]$$

# %%
# 模拟噪声策略收益序列
rng_dsr = np.random.default_rng(99)
n_strategies = N_STRATEGIES_DSR
n_days = N_DAYS_DSR

strategy_returns = [rng_dsr.standard_normal(n_days) * 0.01 for _ in range(n_strategies)]

# 对全部策略应用 DSR；选择最佳策略并执行调整
dsr_result = deflated_sharpe_ratio(strategy_returns, frequency="daily")

print(
    pl.DataFrame(
        {
            "metric": [
                "Strategies tested",
                "Sample (days)",
                "Best Sharpe (ann.)",
                "E[max] under null",
                "Deflated Sharpe",
                "DSR probability",
                "Significant (95%)",
            ],
            "value": [
                f"{n_strategies}",
                f"{n_days}",
                f"{dsr_result.sharpe_ratio_annualized:.2f}",
                f"{dsr_result.expected_max_sharpe:.2f}",
                f"{dsr_result.deflated_sharpe:.2f}",
                f"{dsr_result.probability:.1%}",
                f"{dsr_result.is_significant}",
            ],
        }
    )
)

# %% [markdown]
# DSR 可以识别纯噪声策略中最高 Sharpe 被选择作用抬高。
# `expected_max_sharpe` 衡量即使所有策略都没有预测力，
# 最佳策略*看起来*会有多好。

# %% [markdown]
# ## 8. 回测过拟合概率（PBO）
#
# PBO（Bailey 等，2017）估计样本内最佳策略在样本外表现最差的概率。
# **PBO > 0.5 表明可能存在严重过拟合。**
#
# 该方法使用 combinatorial purged cross-validation（CPCV）：把数据划分为 S 组，
# 一半作为样本内，其余作为样本外，并遍历全部 $\binom{S}{S/2}$ 种组合。
#
# 第 16 章将介绍包含 CPCV 切分的完整实现。这里使用预先计算的 IS/OOS 表现
# 演示 `compute_pbo()`。

# %%
# 模拟各策略的 IS/OOS 表现
rng_pbo = np.random.default_rng(77)
n_strat_pbo = N_STRAT_PBO
n_combos = N_COMBOS_PBO

# 零假设下，IS/OOS 均为独立噪声
is_performance = rng_pbo.standard_normal((n_combos, n_strat_pbo))
oos_performance = rng_pbo.standard_normal((n_combos, n_strat_pbo))

# 为一个策略加入轻微 IS 优势，模拟过拟合
is_performance[:, 0] += 1.5  # 样本内表现看似很好

pbo_result = compute_pbo(is_performance, oos_performance)

print(
    pl.DataFrame(
        {
            "metric": [
                "Strategies",
                "IS/OOS combinations",
                "PBO",
                "IS-best median OOS rank",
                "Degradation (mean +/- std)",
            ],
            "value": [
                f"{n_strat_pbo}",
                f"{n_combos}",
                f"{pbo_result.pbo:.1%}",
                f"{pbo_result.is_best_rank_oos_median:.1f} / {n_strat_pbo}",
                f"{pbo_result.degradation_mean:.2f} +/- {pbo_result.degradation_std:.2f}",
            ],
        }
    )
)

# %% [markdown]
# PBO 是 DSR 的重要补充。DSR 关注 Sharpe 膨胀，
# PBO 则直接衡量样本内最佳配置是否在样本外*退化*。
# 使用实际 CPCV 回测 splits 计算 PBO 的方法见第 16 章。

# %% [markdown]
# ## 9. 最短 Track Record 长度（MinTRL）
#
# Track record 需要多长，Sharpe ratio 才值得信任？
# `compute_min_trl()` 给出达到统计显著性所需的最少观测数，并针对
# 收益率非正态性质进行调整，包括偏度、峰度和自相关。
# `min_trl_fwer()` 还会根据测试策略数量进行调整。

# %%
# MinTRL 表：改变 Sharpe 与策略数量
sharpes = [0.5, 1.0, 1.5, 2.0]
n_trials_list = [1, 10, 100]

rows = []
for sr in sharpes:
    row = {"sharpe": sr}
    for n in n_trials_list:
        if n == 1:
            result = compute_min_trl(
                observed_sharpe=sr / np.sqrt(252),
                target_sharpe=0.0,
                frequency="daily",
            )
        else:
            result = min_trl_fwer(
                observed_sharpe=sr / np.sqrt(252),
                n_trials=n,
                variance_trials=0.0,
                target_sharpe=0.0,
                frequency="daily",
            )
        years = result.min_trl_years
        row[f"N={n}"] = "inf" if years == float("inf") else f"{years:.1f}y"
    rows.append(row)

mintrl_df = pl.DataFrame(rows)
display(mintrl_df)

# %% [markdown]
# **结果解读**：Sharpe 为 1.0 的策略约需 2.7 年日频数据才能达到显著性。
# 当 `variance_trials=0` 时，FWER 校正退化为单次检验，全部 N 列相同。
# 实际上，当策略 Sharpe ratio 存在差异，即 `variance_trials > 0` 时，
# N 越大，所需 track record 越长，因为偶然情况下预期最佳 Sharpe 会随 N 增长。
#
# 这与 NB06 的 IC track record 规划一致：IC 和 Sharpe 所需记录
# 都比实务中通常假设的更长。

# %% [markdown]
# ## 10. 生产环境的一次调用替代方案
#
# `multiple_testing_summary()` 将手工 HAC → BH/Holm 流程封装为一次调用。
# 计算完逐因子检验结果后即可使用。

# %%
# 根据 zoo 模拟中预先计算的 HAC 统计量构建检验结果
test_results = [
    {
        "name": r["factor"],
        "p_value": r["p_value_hac"],
        "t_stat": r["t_stat_hac"],
    }
    for r in zoo_results
]

summary_bh = multiple_testing_summary(test_results, method="benjamini_hochberg", alpha=0.05)

summary_df = pl.DataFrame(
    {
        "metric": [
            "Tests",
            "Significant (uncorrected)",
            "Significant (BH-FDR)",
            "Correction method",
        ],
        "value": [
            str(summary_bh["n_tests"]),
            str(summary_bh["n_significant_uncorrected"]),
            str(summary_bh["n_significant_corrected"]),
            summary_bh["correction_method"],
        ],
    }
)
display(summary_df)

# %% [markdown]
# ## 总结
#
# ### 核心概念
#
# | 概念 | 含义 |
# |---------|-------------|
# | **选择偏差（Selection Bias）** | 测试大量因子时，最佳 IC/Sharpe 被抬高 |
# | **BH-FDR** | 控制误发现的期望占比 |
# | **Holm-Bonferroni** | 控制出现*任意*误发现的概率，即 FWER |
# | **Rademacher 复杂度** | 为相关假设提供更紧的边界 |
# | **膨胀校正 Sharpe Ratio（DSR）** | 校正从 N 个策略中选择最佳 Sharpe 的偏差 |
# | **PBO** | IS 最佳配置在 OOS 中严重退化的概率；第 16 章详述 |
# | **MinTRL** | Sharpe 达到显著性所需的最短 track record |
# | **Harvey Threshold** | 已发表文献中新因子发现采用 t > 3.0 |
#
# ### 方法选择
#
# | 场景 | 工具 |
# |-----------|------|
# | 筛查大量因子（IC） | BH-FDR 或 Holm-Bonferroni |
# | 相关因子变体 | Rademacher（RAS）调整 |
# | 选择最佳策略（Sharpe） | Deflated Sharpe Ratio |
# | 验证回测结果 | PBO + DSR |
# | 规划数据收集 | MinTRL |
#
# ### 后续 Notebook
#
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验
# - 第 8 章 notebooks：因子正交性与稳健性分析
# - 第 16 章：使用 CPCV 回测 splits 完整计算 PBO
