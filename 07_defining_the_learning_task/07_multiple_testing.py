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

# %% [markdown] tags=[]
# <a id="multiple-testing-and-selection-bias"></a>
#
# # 多重检验与选择偏差
#
# **Docker 镜像**：`ml4t`
#
# **第 7 章：定义学习任务**
# **对应正文**：第 7.4 节 - 搜索记账与多重检验
#
# <a id="purpose"></a>
#
# ## 目的
#
# 本 notebook 处理**因子动物园问题**：测试大量信号时，即使单项推断方法正确，
# “最佳”结果仍会因选择偏差而被抬高。内容包括 FDR 控制和考虑复杂度的校正方法。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解为什么选择最高 IC 会抬高估计值
# 2. 应用 Benjamini-Hochberg FDR 控制误发现
# 3. 使用 Rademacher 复杂度（RAS）处理相关因子
# 4. 构建实用流程：HAC p 值 → BH → 发现结果
#
# <a id="the-factor-zoo-problem"></a>
#
# ## 因子动物园问题
#
# Harvey、Liu 和 Zhu（2016）统计了截至 2015 年学术文献中发表的数百个因子。在常规显著性水平下检验如此多的候选因子，
# 即使这些因子没有一个真实有效，*预期*也会出现两位数的误发现数量——计算方法是候选因子数乘以显著性水平，
# 本 notebook 后文会根据这里采用的参数打印该结果。
#
# 他们建议使用严格得多的 t 统计量阈值来宣布发现新因子；其建议阈值会在下方的**Harvey 等人（2016）阈值**一节打印。
#
# <a id="prerequisites"></a>
#
# ## 前置知识
#
# - `06_ic_inference`：提供逐因子的 HAC 推断，其 p 值用于这里的 BH/Holm/Rademacher 校正。
# - 熟悉家族错误率（FWER）、错误发现率（FDR），以及经过选择后的 Sharpe 比率分布。

# %% tags=[]
"""多重检验：用于策略评估的 Bonferroni、FDR 和去膨胀 Sharpe 校正。"""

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
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 时会激活 ml4t 的 Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42
# 根据章节目录解析，而非根据当前工作目录：运行器会将 cwd 设为章节目录，
# 因此仓库相对路径的字面量会把出版图表文件写到多一层目录中，
# 书籍图表流水线仍会读取目标路径中的旧文件。
OUTPUT_DIR = get_chapter_dir(7) / "output"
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
ETF_LABEL_HORIZON = 5  # 同时决定前瞻收益期限和 HAC 滞后截断长度
# 合成面板的各期独立抽样，因此标签不会重叠。
# 明确声明单期标签，避免让库自行推断。
NON_OVERLAPPING = 1
N_RAD_ETF = 5000
N_STRATEGIES_DSR = 50
N_DAYS_DSR = 756
N_STRAT_PBO = 20
N_COMBOS_PBO = 50

# %% tags=[]
set_global_seeds(SEED)


# %% [markdown] tags=[]
# <a id="the-selection-bias-problem"></a>
#
# ## 选择偏差问题
#
# 测试 N 个因子并保留得分最高的一个时：
# - **观测 IC**：max(IC₁, IC₂, ..., ICₙ)
# - **真实 IC**：通常要低得多
#
# 在全部因子均为噪声的零假设下，最大值的期望约为：
#
# $$E[\max IC] \approx \sqrt{2 \ln N} \times \sigma_{IC}$$
#
# 这就是偶然情况下预期出现的最佳结果，即选择偏差。

# %% tags=[]
# 使用合成因子模拟选择偏差问题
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

# %% tags=[]
# 按 IC 选出的“最佳”因子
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

# %% tags=[]
# 可视化选择偏差
fig = go.Figure()

fig.add_trace(
    go.Histogram(
        x=observed_ics,
        nbinsx=25,
        name="Factor ICs",
        marker_color=COLORS["blue"],
        opacity=0.7,
    )
)

fig.add_vline(
    x=best_ic,
    line_dash="dash",
    line_color=COLORS["amber"],
    annotation_text=f"Selected: {best_ic:.4f}",
)

fig.add_vline(
    x=0,
    line_dash="dot",
    line_color=COLORS["neutral"],
    annotation_text="True IC = 0",
)

fig.update_layout(
    title=f"Mean IC of {N_FACTORS} pure-noise factors, with the selected one marked",
    xaxis_title="Mean IC",
    yaxis_title="Count",
    height=350,
)

show_plotly_with_alt(
    fig,
    alt=(
        "A histogram of the mean IC of a hundred factors built entirely from noise, so "
        "every one of them has a true IC of zero. The distribution is roughly symmetric "
        "about the dotted line marking that true value, spanning about minus 0.02 to plus "
        "0.02. An amber dashed line marks the factor with the highest IC, standing at the "
        "extreme right edge of the distribution, well clear of the bulk and of the true "
        "value the whole sample was drawn from."
    ),
)

# %% [markdown] tags=[]
# 由于分布中的每个因子都是真正的零，整个分布以零为中心。标记线显示的是从该分布抽取 100 次后得到的最大值；
# 最大值并不是被最大化对象本身的估计值。把选中因子的 IC 当作该因子的真实 IC 来报告，就是选择偏差问题的全部所在：
# 没有任何量被测错，但这个数值仍然不对，因为它没有计入选择步骤。

# %% [markdown] tags=[]
# <a id="publication-figure-artifact"></a>
#
# ### 出版图表中间产物
#
# 本节书中图表读取紧凑 NumPy 中间产物，因此修改格式时无需重新运行零假设模拟。

# %% tags=[]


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
    p_values_figure = 2 * stats.norm.sf(np.abs(t_stats))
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

# %% [markdown] tags=[]
# <a id="benjamini-hochberg-fdr-control"></a>
#
# ## Benjamini-Hochberg FDR 控制
#
# **错误发现率（FDR）**控制全部拒绝结果中误发现的期望占比：
#
# $$FDR = E\left[\frac{\text{False Positives}}{\text{All Discoveries}}\right]$$
#
# BH 流程如下：
# 1. 排序 p 值：p₍₁₎ ≤ p₍₂₎ ≤ ... ≤ p₍ₙ₎
# 2. 找到满足 p₍ₖ₎ ≤ (k/n) × α 的最大 k
# 3. 拒绝第 1、2、...、k 个假设

# %% [markdown] tags=[]
# 下方的 p 值经过 HAC 调整，而非使用朴素估计。后续校正程序会直接使用输入的 p 值，因此若输入朴素 p 值，
# `06_ic_inference` 中的依赖问题就不会得到处理，而是会直接带入校正结果。
#
# 对合成面板的每次 HAC 调用都传入 `NON_OVERLAPPING`，因为这些面板的各期是独立生成的，因此标签不会重叠。这是对数据性质的判断，值得明确说明：
# 若省略该参数，库会仅根据样本量推断带宽，并警告该估计可能不够保守；对于真实的重叠标签，这个警告是正确的，但在这里并不适用。
# 本 notebook 后面的 ETF 搜索则会传入实际期限。

# %% tags=[]
p_values = []
for f in range(n_factors):
    hac_stats = compute_ic_hac_stats(ic_series_all[f], label_horizon=NON_OVERLAPPING)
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

# %% tags=[]
# 可视化 BH 流程
fig = make_subplots(rows=1, cols=2, subplot_titles=["P-Value Distribution", "BH Procedure"])

# p 值直方图；零假设下应近似均匀分布
fig.add_trace(
    go.Histogram(
        x=p_values,
        nbinsx=20,
        name="P-values",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)

fig.add_vline(x=0.05, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)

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
        marker=dict(size=5, color=COLORS["blue"]),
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
        line=dict(dash="dash", color=COLORS["amber"]),
    ),
    row=1,
    col=2,
)

fig.update_layout(
    height=350,
    title_text="P-values of the noise factors, and the Benjamini-Hochberg threshold",
)
fig.update_xaxes(title_text="P-value", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_xaxes(title_text="Rank", row=1, col=2)
fig.update_yaxes(title_text="P-value", row=1, col=2)

show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel is a histogram of the p-values across the hundred "
        "noise factors: roughly flat between zero and one, which is what a uniform "
        "distribution under a true null looks like, with a dashed amber line at the "
        "significance level near the left edge. The right panel plots the sorted p-values "
        "against their rank as a rising curve from near zero to one, with the "
        "Benjamini-Hochberg threshold drawn as a dashed amber line rising almost flat "
        "along the bottom. The sorted curve sits above the threshold line everywhere "
        "except at the very lowest ranks, so no p-value is far enough below it to be "
        "declared a discovery."
    ),
)

# %% [markdown] tags=[]
# <a id="holm-bonferroni-fwer-control"></a>
#
# ### Holm-Bonferroni FWER 控制
#
# BH 控制 **FDR**，即拒绝结果中误发现的期望占比。
# Holm-Bonferroni 控制 **FWER**，即出现*任意一次*误发现的概率。
#
# 若任何一个假阳性都不可接受，就应使用 FWER；例如，部署一项会承担真实资金风险的新策略时。

# %% tags=[]
# 对相同的 p 值应用 Holm-Bonferroni 校正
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

# %% [markdown] tags=[]
# <a id="rademacher-complexity-ras"></a>
#
# ## Rademacher 复杂度（RAS）
#
# 当因子相互相关时，Rademacher 复杂度比独立性假设给出更紧的界限。
# RAS（Rademacher Anti-Serum）调整会计入假设类的实际复杂度。
#
# 同一因子的 100 个相关变体，其有效搜索复杂度低于 100 个相互独立的因子。

# %% [markdown] tags=[]
# <a id="two-scales-and-why-the-distinction-matters"></a>
#
# ### 两种尺度，以及区分二者的原因
#
# Rademacher 复杂度根据逐期表现矩阵估计，**结果单位由该矩阵本身的单位决定**。这里有两个不同的问题，需要使用不同的尺度；混用会造成不易察觉的错误：
#
# - *候选集合有多相关？* 将 $\hat{R}$ 与 Massart 界 $\sqrt{2\log N / T}$ 比较。Massart 界限制了 $N$ 个**标准化**均值的最大值，
#   因此只有对标准化 IC 进行比较才有意义。
# - *应该从观测 IC 中扣除多少？* RAS 界限
#   $\theta_N \ge \hat{\theta}_N - 2\hat{R} - 2\kappa\sqrt{\log(2/\delta)/T}$
#   会从 IC 中扣除 $2\hat{R}$，因此这里的 $\hat{R}$ 必须以 **IC 单位**表示。
#
# 标准化会将每个因子对应的列除以该因子**逐期** IC 的标准差——即该因子的 IC 在各日期间的离散程度，而不是不同因子平均 IC 之间的离散程度。
# 这里两者相差超过一个数量级，下方单元会同时打印两者，使换算结果可以核对，而不只是口头断言。若将标准化尺度的 $\hat{R}$ 用于校正，
# 扣除的惩罚会比集合中的任何 IC 大很多倍：界限会拒绝所有因子，无论数据如何都一样。

# %% tags=[]
# 在两种尺度上计算 Rademacher 复杂度
ic_matrix = ic_series_all.T  # 形状：(T, N)
ic_matrix_norm = (ic_matrix - np.mean(ic_matrix, axis=0)) / np.std(ic_matrix, axis=0, ddof=1)

n_rad_sims = N_RAD_SIMS
# 标准化尺度：可与 Massart 界限比较，回答“候选集合有多相关？”
R_hat_norm = rademacher_complexity(ic_matrix_norm, n_simulations=n_rad_sims, random_state=42)
# 原始 IC 单位：下方 RAS 惩罚所使用的尺度
R_hat = rademacher_complexity(ic_matrix, n_simulations=n_rad_sims, random_state=42)

# Massart 界限，即因子相互独立时的理论最大值
massart_bound = np.sqrt(2 * np.log(n_factors) / n_periods)

print(
    pl.DataFrame(
        {
            "metric": [
                "R-hat (standardized)",
                "Massart bound",
                "Ratio",
                "R-hat (IC units, used by RAS)",
                "per-period IC std (mean over factors, the divisor)",
                "implied scale: R-hat raw / R-hat standardized",
                "std of the averaged ICs across factors (NOT the divisor)",
            ],
            "value": [
                f"{R_hat_norm:.4f}",
                f"{massart_bound:.4f}",
                f"{R_hat_norm / massart_bound:.1%}",
                f"{R_hat:.6f}",
                f"{np.mean(np.std(ic_matrix, axis=0, ddof=1)):.6f}",
                f"{R_hat / R_hat_norm:.6f}",
                f"{np.std(observed_ics, ddof=1):.6f}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 比率接近 1 表示因子几乎相互独立，因此应采用完整的多重检验惩罚。比率远低于 1 表明候选因子之间存在相关性，有效假设数低于名义假设数。
#
# RAS 惩罚是绝对扣减——两倍 Rademacher 平均值加上估计项——而不是按比例收缩，因此下方单元会报告这两个组成部分和最终下界。显著性沿用库本身的约定：调整后的 IC 大于零。

# %% [markdown] tags=[]
# `kappa` 是集中不等式（Hoeffding）项所需的界限，它约束的是参与平均的*逐期* IC 观测值，而不是平均后的 IC。这与上方复杂度项存在同样的单位混淆，
# 而且很容易发生：平均 IC 的数值很小，容易让人选取较小的 kappa；但逐期 Spearman IC 的取值范围是 -1 到 1。
#
# **报告的界限使用 Spearman 的完整取值范围。** Hoeffding 要求在观察数据*之前*就确定界限。观测样本最大值取决于正在用来计算界限的同一批样本，
# 因此代入该值并不能以更小常数得到保守界限，而是完全无法保证覆盖率；下游的“显著”标记也就没有意义。
#
# 同时也会计算并列出经验最大值，但它**仅用于敏感性分析**：展示假设观测范围持续不变时估计项的大小。不能根据这一行作出显著性结论。
# 之所以列出它，是因为两者之间的差距反映了在一年数据上使用无分布假设界限所付出的实际代价；若只显示一个数值，这项代价就会被隐藏。

# %% tags=[]
KAPPA = 1.0  # Spearman IC 取值范围；无需额外假设，可用于推断
kappa_empirical = float(np.max(np.abs(ic_matrix)))  # 仅用于敏感性分析，依赖数据

ras = ras_ic_adjustment(
    observed_ic=observed_ics,
    complexity=R_hat,
    n_samples=n_periods,
    delta=0.05,
    kappa=KAPPA,
    return_result=True,
)
ras_sensitivity = ras_ic_adjustment(
    observed_ic=observed_ics,
    complexity=R_hat,
    n_samples=n_periods,
    delta=0.05,
    kappa=kappa_empirical,
    return_result=True,
)
print(
    pl.DataFrame(
        {
            "kappa": [
                f"{KAPPA:.4f}  (Spearman support)",
                f"{kappa_empirical:.4f}  (observed per-period |IC| max)",
            ],
            "role": ["REPORTED bound", "sensitivity only (data-dependent)"],
            "best adjusted IC": [
                f"{np.max(ras.adjusted_values):+.4f}",
                f"{np.max(ras_sensitivity.adjusted_values):+.4f}",
            ],
            "significant": [
                f"{int(np.sum(ras.adjusted_values > 0))}/{n_factors}",
                "not a valid claim",
            ],
        }
    )
)
adjusted_ics = ras.adjusted_values

# 同时打印两个组成部分；哪一项占主导取决于 kappa、N 和 T。
n_positive_raw = int(np.sum(observed_ics > 0))

print(
    pl.DataFrame(
        {
            "metric": [
                "Positive IC before RAS",
                "Significant after RAS (adj IC > 0)",
                "Best observed IC",
                "Data-snooping penalty (2 R-hat)",
                "Estimation error",
                "Best adjusted IC (lower bound)",
            ],
            "value": [
                f"{n_positive_raw}/{n_factors}",
                f"{ras.n_significant}/{n_factors}",
                f"{best_ic:.4f}",
                f"{ras.data_snooping_penalty:.4f}",
                f"{ras.estimation_error:.4f}",
                f"{adjusted_ics[best_idx]:.4f}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# 100 个因子全是噪声，RAS 下界也反映了这一点：没有任何因子的保守下界高于零，尽管不少因子因偶然因素而得到正的原始 IC。该惩罚是在 IC 单位上的绝对扣减，
# 而非按比例缩小每个 IC；它由两部分组成。数据窥探项 $2\hat{R}$ 是进行候选集合搜索所付出的代价；估计项
# $2\kappa\sqrt{\log(2/\delta)/T}$ 则是有限样本带来的代价。
#
# 现在两项都使用 IC 单位，因此可以比较其大小，而且这种比较有意义——应查看上方表格中的数值，而不是在这里直接下结论，因为哪一项占主导并不是方法本身的固定性质。
# 它会随 $\kappa$、$N$ 和 $T$ 变化：搜索项取决于候选数量及其相关性，估计项则随 $\kappa/\sqrt{T}$ 变化。在这个面板中，采用无分布假设的 $\kappa$ 且仅有一年数据时，
# 有限样本造成的代价明显更大。延长样本或扩大候选集合后，二者的大小顺序就会改变。
#
# 这段文字此前已经写错过两次，且方向相反；这正说明应打印各组成项，而不是用叙述代替数值：正文中断言的大小顺序，可能在重新运行并推翻它之后仍然留着。
#
# 与观测到的最大 IC 相比，总扣减额大出许多倍，足以压低所有候选因子。这是正确的，因为这里按构造生成的每个候选因子都是噪声。
#
# 将复杂度转换为 IC 单位，比较结果才真正能说明数据情况。在标准化尺度上，单独的搜索惩罚就比上方打印的集合中最大 IC 大一个数量级，因而无论 IC 取值如何都会拒绝全部候选。
# 对任何输入都返回相同结论的界限，并没有测量任何东西。

# %% [markdown] tags=[]
# <a id="harvey-et-al-2016-thresholds"></a>
#
# ## Harvey 等人（2016）阈值
#
# 基于数百个已发表因子构成的因子动物园，Harvey 等人建议，宣布发现新因子时采用的 t 统计量阈值应比单次检验严格得多。下方会明确声明并打印这些阈值，
# 而不是只在正文中提及，因为后续单元会实际应用它们，二者不应出现偏差。

# %% tags=["results"]
HARVEY_THRESHOLDS = (
    ("traditional", 2.0, "the level a single test would use"),
    ("modern", 3.0, "accounts for the factors already searched"),
    ("strict", 3.5, "for a paper claiming a new factor"),
)
SINGLE_TEST_ALPHA = 0.05

print(f"{'context':<14}{'t >':>6}   rationale")
print("-" * 66)
for label, threshold, rationale in HARVEY_THRESHOLDS:
    print(f"{label:<14}{threshold:>6.1f}   {rationale}")

print(
    f"\nAt a {SINGLE_TEST_ALPHA:.0%} level, searching {N_FACTORS_ZOO} candidates that are "
    f"all noise still yields\n{N_FACTORS_ZOO * SINGLE_TEST_ALPHA:.0f} expected "
    f"'discoveries' - which is the reason the threshold moves."
)

# %% tags=[]
# 模拟因子动物园情形
n_factors_zoo = N_FACTORS_ZOO
n_true = N_TRUE_ZOO
n_periods_zoo = N_PERIODS_ZOO
n_assets_zoo = N_ASSETS_ZOO

true_ic = 0.03

print(
    f"Factor zoo: {n_factors_zoo} factors ({n_true} true, IC={true_ic}), "
    f"{n_periods_zoo} days ({n_periods_zoo // 252} years), {n_assets_zoo} assets"
)

# %% tags=[]
# 生成因子信号和收益
rng_zoo = np.random.default_rng(123)
factor_signals_zoo = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo, n_factors_zoo))

# 收益率 = 基础噪声 + 仅来自真实因子的贡献
base_returns = rng_zoo.standard_normal((n_periods_zoo, n_assets_zoo)) * 0.02
true_signal = factor_signals_zoo[:, :, :n_true].sum(axis=2) * true_ic * 0.01
forward_returns_zoo = base_returns + true_signal

# 计算 IC 和 HAC p 值
zoo_results = []
is_true_factor = np.array([f < n_true for f in range(n_factors_zoo)])

for f in range(n_factors_zoo):
    ics = []
    for t in range(n_periods_zoo):
        ic = pooled_ic(factor_signals_zoo[t, :, f], forward_returns_zoo[t, :], method="spearman")
        ics.append(ic)

    hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)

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

# %% tags=[]
# 应用不同的阈值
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
    """按误报数与发现总数的比值计算已实现误发现率。"""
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

# %% tags=[]
# 可视化因子动物园模拟结果
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["t-Statistic Distribution", "Method Comparison"]
)

# t 统计量分布
t_stats = zoo_df["t_stat_hac"].to_numpy()
true_mask = is_true_factor

fig.add_trace(
    go.Histogram(
        x=t_stats[~true_mask],
        name="Noise factors",
        marker_color=COLORS["neutral"],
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
        marker_color=COLORS["blue"],
        opacity=0.8,
        nbinsx=15,
    ),
    row=1,
    col=1,
)

# 带注释的阈值线
for thresh, label, color in [(2.0, "t=2.0", COLORS["amber"]), (3.0, "t=3.0", COLORS["blue"])]:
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

# 方法对比，使用色盲友好配色：蓝色/橙色
methods = ["Naive (t>2)", "Harvey (t>3)", "BH-FDR", "Holm-Bonf"]
tp_counts = [naive_tp, harvey_tp, bh_tp, holm_tp]
fp_counts = [naive_fp, harvey_fp, bh_fp, holm_fp]

fig.add_trace(
    go.Bar(x=methods, y=tp_counts, name="True Positives", marker_color=COLORS["blue"]),
    row=1,
    col=2,
)
fig.add_trace(
    go.Bar(x=methods, y=fp_counts, name="False Positives", marker_color=COLORS["amber"]),
    row=1,
    col=2,
)

fig.add_hline(
    y=n_true,
    line_dash="dot",
    line_color=COLORS["neutral"],
    row=1,
    col=2,
    annotation_text=f"N true = {n_true}",
    annotation_position="top left",
)

fig.update_layout(
    height=400,
    barmode="stack",
    title_text="Factor-zoo t-statistics, and discoveries by selection rule",
)
fig.update_xaxes(title_text="t-statistic (HAC)", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_yaxes(title_text="Count", row=1, col=2)

show_plotly_with_alt(
    fig,
    alt=(
        "Two panels. The left panel overlays the HAC t-statistics of the true factors and "
        "the noise factors; the noise distribution is a tall bell centred on zero, the "
        "true factors a low scatter reaching out to the right past a t of five, and "
        "dashed vertical lines mark the several candidate thresholds. The right panel is "
        "a stacked bar for each of four selection rules, splitting that rule's "
        "discoveries into true positives and false positives, with a dotted line at the "
        "number of factors that are genuinely non-null. The naive rule stands well above "
        "that line with a large false-positive block on top. The Harvey threshold keeps "
        "only a sliver of false positives, and the two correction procedures show none at "
        "all - the strictest of them landing below the line, having given up several "
        "genuine factors to get there."
    ),
)

# %% [markdown] tags=[]
# <a id="practical-pipeline"></a>
#
# ## 实用流程
#
# 评估大量因子时，建议采用以下流程：
#
# 1. 为每个因子**计算 HAC 调整后的 p 值**
# 2. **应用 BH-FDR** 控制误发现率
# 3. 报告发现结果时同时给出**调整后的 p 值**
# 4. 因子相互相关时考虑使用 **RAS**，例如同一参数的多个变体

# %% tags=[]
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

# %% [markdown] tags=[]
# <a id="exploration-vs-confirmation-pass"></a>
#
# ### 探索与确认两阶段
#
# 章节的*探索与确认分开进行*一节建议将评估拆为两个阶段：
#
# 1. **探索**：在前一部分数据上筛查全部候选，
#    根据各折稳定性而不是峰值表现决定晋级
# 2. **确认**：只在留出数据上重新评估晋级候选，并缩小比较集合
#
# 确认阶段的搜索集合仅包含晋级候选，因此可以更严格地控制 FDR。

# %% tags=[]
# 将因子动物园数据拆分为探索集（前 80%）和确认集（后 20%）
n_explore = int(n_periods_zoo * 0.8)

explore_signals = factor_signals_zoo[:n_explore]
explore_returns = forward_returns_zoo[:n_explore]
confirm_signals = factor_signals_zoo[n_explore:]
confirm_returns = forward_returns_zoo[n_explore:]

# 探索阶段：为全部因子计算 IC 和 HAC p 值
explore_p_values = np.zeros(n_factors_zoo)
explore_ics = np.zeros(n_factors_zoo)

for f in range(n_factors_zoo):
    ics = [
        pooled_ic(explore_signals[t, :, f], explore_returns[t, :], method="spearman")
        for t in range(n_explore)
    ]
    hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)
    explore_p_values[f] = hac["p_value"]
    explore_ics[f] = np.mean(ics)

# 在完整搜索集合上对探索结果应用 BH
explore_bh = benjamini_hochberg_fdr(explore_p_values, alpha=0.10, return_details=True)
promoted_idx = np.where(explore_bh["rejected"])[0]

# %% tags=[]
# 确认阶段：仅重新评估晋级的候选因子
if len(promoted_idx) > 0:
    confirm_p_values = np.zeros(len(promoted_idx))
    confirm_ics = np.zeros(len(promoted_idx))

    for i, f in enumerate(promoted_idx):
        ics = [
            pooled_ic(confirm_signals[t, :, f], confirm_returns[t, :], method="spearman")
            for t in range(len(confirm_returns))
        ]
        hac = compute_ic_hac_stats(ics, label_horizon=NON_OVERLAPPING)
        confirm_p_values[i] = hac["p_value"]
        confirm_ics[i] = np.mean(ics)

    # 在缩小后的搜索集合上对确认结果应用 BH
    confirm_bh = benjamini_hochberg_fdr(confirm_p_values, alpha=0.05, return_details=True)
    confirmed_mask = confirm_bh["rejected"]
    confirmed_idx = promoted_idx[confirmed_mask]

    # 统计各阶段的真阳性和假阳性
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

# %% [markdown] tags=[]
# 确认阶段只在较小的搜索集合（晋级候选）上运行，因此 BH 校正不会那么严苛。同时，使用留出数据可以防止重复使用数据，避免抬高探索阶段的发现率。
# 这两阶段流程是对章节所述“探索与确认分开进行”原则的实际落实。

# %% [markdown] tags=[]
# <a id="applied-example-etf-feature-search"></a>
#
# ### 应用示例：ETF 特征搜索
#
# 下方搜索中的 HAC 调用会传入 `label_horizon`，因为前瞻收益在多日窗口内按日采样，因此 IC 序列会重叠。若不传入该参数，库就只会根据样本量选择截断长度，
# 这正是 `06_ic_inference` 所修正的问题。此前 notebook 中的合成因子模拟按期独立抽样，因此自动规则只适用于那些合成数据。
#
# 上方的合成模拟使用已知的真实答案来验证校正方法是否有效。现在，我们将相同流程用于 ETF 资产池中的真实特征；这些数据也用于 notebook 05、06 和 08。
#
# 一共计算 13 个候选特征，包括 6 个回看期的动量、3 个期限的反转、已实现波动率和成交量比率，并使用 HAC 推断检验各自 IC 的显著性。
# 对 13 项同时检验执行 BH-FDR 校正后，还有多少特征可以保留？

# %% tags=[]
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
        (pl.col("close").shift(-ETF_LABEL_HORIZON).over("symbol") / pl.col("close"))
        .log()
        .alias("fwd_5d"),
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

# %% tags=[]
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

# %% tags=[]
# 为每个特征计算经过 HAC 推断的横截面 IC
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

    # 与期限匹配的截断长度；详见此单元上方的说明。
    hac = compute_ic_hac_stats(ics, label_horizon=ETF_LABEL_HORIZON)
    etf_test_results.append(
        {"feature": name, "ic": hac["mean_ic"], "t_hac": hac["t_stat"], "p_hac": hac["p_value"]}
    )
    all_ic_series.append(ics)

# %% tags=[]
# 应用 BH-FDR、Holm-Bonferroni 和 Rademacher 分析
etf_p = np.array([r["p_hac"] for r in etf_test_results])
etf_bh = benjamini_hochberg_fdr(etf_p, alpha=0.05, return_details=True)
etf_holm = holm_bonferroni(etf_p, alpha=0.05)

# 在相关 IC 矩阵上计算 Rademacher 复杂度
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

# %% tags=[]
# 按特征展示 IC，并根据 BH-FDR 显著性着色
sort_idx = np.argsort(etf_p)
sorted_names = [etf_test_results[i]["feature"] for i in sort_idx]
sorted_ics = [etf_test_results[i]["ic"] for i in sort_idx]
sorted_bh = [bool(etf_bh["rejected"][i]) for i in sort_idx]
colors_etf = [COLORS["amber"] if b else COLORS["neutral"] for b in sorted_bh]

fig = go.Figure(
    go.Bar(
        y=sorted_names,
        x=sorted_ics,
        orientation="h",
        marker_color=colors_etf,
    )
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(
    title="Mean IC of the searched ETF features, ordered by p-value",
    xaxis_title="Mean IC (HAC)",
    height=400,
)
show_plotly_with_alt(
    fig,
    alt=(
        "A horizontal bar chart of the mean HAC IC of each searched ETF feature, ordered "
        "so the least significant sits at the top and the most significant at the bottom. "
        "The bars are all the same neutral colour, because none of them was declared a "
        "discovery. Magnitudes run from about minus 0.008 for a five-day momentum feature "
        "to about plus 0.026 for a ten-day realized-volatility feature, and both signs "
        "appear among the smallest bars at the top. A dashed line marks zero."
    ),
)

# %% [markdown] tags=[]
# 所有柱形颜色相同，因为没有任何特征通过阈值：在这个错误发现率水平下，搜索没有找到可称为发现的特征。绝对值最大的两个 IC 来自已实现波动率特征，
# 幅度并不小；值得注意的是，在经过搜索的集合中，一个看起来不错的 IC 并非证据，校正结果说明了这一点。

# %% [markdown] tags=[]
# 上方打印的 Rademacher 比率远低于 1，反映出不同动量变体之间高度相关——测试 6 个回看期并不等于进行了 6 次独立试验。即使考虑到这一点后有效惩罚较轻，
# 这些特征在 HAC 推断后仍未通过 BH-FDR 校正。
#
# 在本次搜索的相关动量、反转、波动率和成交量特征中，经过 HAC 推断后，没有特征在上方设定的水平通过 BH-FDR 校正。
# 按单个特征进行的双变量 IC 筛查只是一个筛选步骤；第 11—12 章会在多变量环境中评估这些特征，重点考察它们对拟合模型的条件贡献，而不是单特征显著性。
# 这里的校正确保被*选入*该流程的特征不是仅凭选择偏差晋级的。

# %% [markdown] tags=[]
# <a id="output-discovery-report"></a>
#
# ## 输出：发现报告
#
# 下列 JSON 结构可作为生产日志模板。报告同时记录搜索集合规模、校正方法、
# 各方法发现数量与 Rademacher 分析，使结果自包含并可审计。

# %% tags=[]
# 构建结构化输出：包含朴素阈值和 Harvey 阈值的基础报告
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

# %% tags=[]
# 添加 FDR、Holm-Bonferroni 和 Rademacher 分析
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
    # 标准化尺度：可与 Massart 界限比较的尺度
    "empirical_complexity_standardized": round(float(R_hat_norm), 4),
    "massart_bound": round(float(massart_bound), 4),
    "complexity_ratio": round(float(R_hat_norm / massart_bound), 3),
    # IC 单位：RAS 惩罚实际采用的尺度
    "empirical_complexity_ic_units": round(float(R_hat), 6),
}

# %% tags=[]
print(json.dumps(discovery_report, indent=2))

# %% [markdown] tags=[]
# <a id="deflated-sharpe-ratio-dsr"></a>
#
# ## 去膨胀夏普比率（DSR）
#
# 当评估结果是策略夏普比率（而非因子 IC）时，Bailey 与 López de Prado（2014）提出的**去膨胀夏普比率**用于校正多策略测试中的选择偏差。
#
# DSR 回答的是：“测试 N 个策略并保留夏普比率最高的一个后，该比率真正为正的概率是多少？”
#
# $$DSR = P\left[\hat{SR} > E\left[\max_{k \in K} SR_k\right] \mid H_0\right]$$

# %% tags=[]
# 模拟噪声策略的收益序列
rng_dsr = np.random.default_rng(99)
n_strategies = N_STRATEGIES_DSR
n_days = N_DAYS_DSR

strategy_returns = [rng_dsr.standard_normal(n_days) * 0.01 for _ in range(n_strategies)]

# 对所有策略应用 DSR：选取最佳策略并进行校正
dsr_result = deflated_sharpe_ratio(strategy_returns, frequency="daily")

print(
    pl.DataFrame(
        {
            "metric": [
                "Strategies tested",
                "Sample (days)",
                "Best Sharpe (ann.)",
                "E[max] under null (ann.)",
                "Excess over E[max] (ann.)",
                "DSR probability",
                "Significant (95%)",
            ],
            "value": [
                f"{n_strategies}",
                f"{n_days}",
                f"{dsr_result.sharpe_ratio_annualized:.2f}",
                # expected_max_sharpe 和 deflated_sharpe 是逐期数值，与
                # dsr_result.sharpe_ratio 一样；将它们年化，使本列统一采用同一尺度
                f"{dsr_result.expected_max_sharpe * np.sqrt(252):.2f}",
                f"{dsr_result.deflated_sharpe * np.sqrt(252):.2f}",
                f"{dsr_result.probability:.1%}",
                f"{dsr_result.is_significant}",
            ],
        }
    )
)

# %% [markdown] tags=[]
# **上表每一行都采用年化尺度。** 这点比听起来更重要：库返回的 `sharpe_ratio`、`expected_max_sharpe` 和 `deflated_sharpe` 是逐期值，`sharpe_ratio_annualized` 则已经年化。
# 若不转换就把它们放在同一列，相邻两行之间会相差一个交易年平方根的倍率。只有统一尺度后，表格中最高 Sharpe 与原假设下预期最大值的比较才有意义。
#
# 按此尺度解读，上表的结果很鲜明。纯噪声策略中得分最高者仍有一个看起来不错的年化 Sharpe，而原假设下的预期最大值仅略低于它。几乎全部表面表现都来自选择。
# 去膨胀后只剩下很小的超额，DSR 概率也远未达到任何常见置信水平。`expected_max_sharpe` 让这一点一目了然：它表示*即使所有策略都毫无技巧*，得分最高者仍会看起来有多好。

# %% [markdown] tags=[]
# <a id="probability-of-backtest-overfitting-pbo"></a>
#
# ## 回测过拟合概率（PBO）
#
# PBO（Bailey 等人，2017）估计样本内排名第一的策略在样本外落入后半部分的概率。通常将高于一半的 PBO 解读为严重过拟合；不过本 notebook 会测量这一点，而非直接断言。
#
# 该方法使用组合式净化交叉验证（CPCV）：把数据划分为 S 组，
# 一半作为样本内，其余作为样本外，并遍历全部 $\binom{S}{S/2}$ 种组合。
#
# 第 16 章将介绍包含 CPCV 切分的完整实现。这里使用预先计算的 IS/OOS 表现
# 演示 `compute_pbo()`。

# %% tags=[]
# 模拟策略的样本内/样本外（IS/OOS）表现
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

# %% [markdown] tags=[]
# 这里应与**一半而非零**比较。策略 0 只被赋予较大的样本内优势，除此之外并无优势；在样本外，它与其他 19 个策略一样服从标准正态分布。
# 因而，样本内选出的策略其实是从噪声中选出的，其样本外排名服从均匀分布：大约一半时间会落在中位数以下。对于没有真实优势的策略选择，PBO 接近一半是*正确*解读；
# 上方打印的样本外中位排名也位于所有策略的正中央，从另一个角度说明了同一件事。
#
# 因此，对“PBO 高于一半意味着严重过拟合”这一经验法则需要谨慎。它不是一个低于它就能安心通过的门槛。若策略优势完全是选择造成的假象，PBO 就会*处于*一半；
# 而基于当前组合数量估计 PBO 时，抽样误差足够大，因此略低于一半的点估计仍完全可能对应一个毫无优势的策略。真正令人放心的结果应是 PBO 接近零，同时策略样本内排名第一，
# 且样本外排名仍接近前列。
#
# PBO 是 DSR 的有力补充。DSR 关注 Sharpe 膨胀；PBO 则直接衡量样本内表现最佳的配置在样本外是否*退化*。
# 有关使用真实 CPCV 回测切分计算 PBO 的方法，参见第 16 章。

# %% [markdown] tags=[]
# 下表中的 FWER 校正由各试验 Sharpe 之间的差异程度决定：如果每个候选策略得分完全相同，搜索更多策略也不会带来新信息。因此，把试验方差设为零会关闭校正，
# 每一列都会给出单次检验的结果。这里采用的离散程度来自上方去膨胀 Sharpe 搜索中的实际结果，因此表格报告的是那次搜索的代价，而非假设情形下的代价。

# %% [markdown] tags=[]
# <a id="minimum-track-record-length-mintrl"></a>
#
# ## 最短历史记录长度（MinTRL）
#
# 需要多长的历史记录，Sharpe 比率才值得信任？
# `compute_min_trl()` 给出达到统计显著性所需的最少观测数，并针对收益率的非正态性进行调整，
# 包括偏度、峰度和自相关。
# `min_trl_fwer()` 还会根据测试策略数量进行调整。

# %% tags=[]
# MinTRL 表：改变 Sharpe 比率和策略数量
sharpes = [0.5, 1.0, 1.5, 2.0]
n_trials_list = [1, 10, 100]

# 离散程度取自上方的 DSR 搜索；详见此单元上方的说明。
variance_trials_observed = dsr_result.variance_trials
print(
    f"Sharpe dispersion across the {n_strategies} strategies searched for the DSR: "
    f"variance={variance_trials_observed:.6f} (per-period sd={np.sqrt(variance_trials_observed):.4f})"
)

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
                variance_trials=variance_trials_observed,
                target_sharpe=0.0,
                frequency="daily",
            )
        years = result.min_trl_years
        row[f"N={n}"] = "never" if years == float("inf") else f"{years:.1f}y"
    rows.append(row)

mintrl_df = pl.DataFrame(rows)
display(mintrl_df)

# %% [markdown] tags=[]
# **解读**：横向阅读每一行，而非纵向比较各列。搜索范围越大，每一行所需记录期都会变长，但增长速度并不相同。
#
# Sharpe 最低的一行即使不做搜索，也需要超过十年的日度数据；只要测试了少数几个候选，就无论收集多久都无法确认——表中的 `never` 就表示所需记录期增长速度
# 超过了延长记录期所能增加的证据。Sharpe 次高的一行在不搜索时几年即可确认，测试少数候选后则需要超过一个职业生涯那么长的数据，测试 100 个候选后会达到 `never`。
# 只有 Sharpe 最高的一行，在所有搜索规模下所需记录期都没有超过一个职业生涯。
#
# 各列的差异只来自试验 Sharpe 的差异，这就是整个机制：FWER 校正对*搜索*计价，因此搜索得分相近的候选几乎不增加代价，而搜索得分分散的候选代价更高。
# Sharpe 越高，所需记录期越短，但同一行中的顺序始终不会反转。
#
# 这与 NB06 的 IC 历史记录期规划一致：IC 和 Sharpe 所需记录
# 都比实务中通常假设的更长。

# %% [markdown] tags=[]
# <a id="one-call-production-alternative"></a>
#
# ## 生产环境的一次调用替代方案
#
# `multiple_testing_summary()` 将手工 HAC → BH/Holm 流程封装为一次调用。
# 计算完逐因子检验结果后即可使用。

# %% tags=[]
# 使用因子动物园模拟中预先计算的 HAC 统计量构建检验结果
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

# %% [markdown] tags=[]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="key-concepts"></a>
#
# ### 核心概念
#
# | 概念 | 含义 |
# |---------|-------------|
# | **选择偏差** | 测试多个因子时，最佳 IC/Sharpe 会被抬高 |
# | **BH-FDR** | 控制误发现的期望占比 |
# | **Holm-Bonferroni** | 控制发生*任意一次*误发现的概率（FWER） |
# | **Rademacher 复杂度** | 为相关假设提供更紧的界限 |
# | **去膨胀夏普比率（DSR）** | 校正从 N 个策略中选择最佳 Sharpe 所造成的偏差 |
# | **PBO** | 样本内表现最佳的配置在样本外退化至最差水平的概率（第 16 章详述） |
# | **MinTRL** | 判断 Sharpe 显著性所需的最短历史记录期 |
# | **Harvey 阈值** | 学术文献中发现新因子所要求的更高 t 统计量门槛 |
#
# <a id="when-to-use-what"></a>
#
# ### 方法选择
#
# | 场景 | 工具 |
# |-----------|------|
# | 筛查大量因子（IC） | BH-FDR 或 Holm-Bonferroni |
# | 相关因子变体 | Rademacher（RAS）调整 |
# | 选择最佳策略（Sharpe） | 去膨胀夏普比率（DSR） |
# | 验证回测结果 | PBO + DSR |
# | 规划数据收集 | 最短历史记录长度（MinTRL） |
#
# <a id="next-notebooks"></a>
#
# ### 后续笔记本
#
# - [`08_causal_sanity_checks`](08_causal_sanity_checks.ipynb)：因果证伪检验
# - 第 8 章笔记本：因子正交性与稳健性分析
# - 第 16 章：使用 CPCV 回测切分完整计算 PBO
