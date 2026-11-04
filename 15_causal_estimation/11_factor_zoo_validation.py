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
# <a id="factor-zoo-validation-via-post-double-selection-lasso"></a>
#
# # 使用双重选择后 LASSO 验证因子动物园
#
# **第 15 章：因果机器学习**
#
# 本 notebook 使用双重选择后 LASSO，考察在控制十个主成分后，管理型投资组合因子收益是否能为 SPY 提供增量时间序列解释力。这是将本章讨论的 Belloni-Chernozhukov-Hansen 选择逻辑用于因子覆盖检验的一个精简示例。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 区分朴素单因子关联与条件因子载荷。
# - 使用按时间顺序划分的交叉验证执行两次 LASSO 选择。
# - 将筛选结果的并集纳入包含截距的 OLS 回归，并进行 HAC 推断。
# - 解读本例能够以及不能够说明的因子动物园问题。
#
# **教材参考**：第 14 章第 14.1 节（论证潜在因子的作用），以及第 15 章第 15.4 节（使用 DML 隔离因子效应）。
#
# **预备条件**：[`01_pca_equity_sectors`](../14_latent_factors/01_pca_equity_sectors.ipynb) 和 [`03_econml_dml`](03_econml_dml.ipynb)。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# ETF 数据为日频，因此立方根 Newey-West 带宽为序列相关性提供了一个透明的默认设定。带宽在 60 日预热期之后计算。

# %%
"""使用双重选择后 LASSO 进行因子覆盖验证。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import statsmodels.api as sm
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt, zero_line

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
MIN_OBSERVATIONS = 252
N_PCA_FACTORS = 10
N_CV_SPLITS = 5
N_ALPHAS = 60
SIGNIFICANCE_LEVEL = 0.05
MAX_SYMBOLS = 0  # 0 表示使用所有符合条件的标的。
OUTCOME_SYMBOL = "SPY"
WARMUP = 60
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="1-build-a-balanced-disjoint-etf-panel"></a>
#
# ## 1. 构建平衡且不重叠的 ETF 面板
#
# SPY 不纳入因子构建资产集合，只作为结果变量。数据源中的 ETF 上市日期各不相同。若将上市前的观测替换为零，就会凭空制造收益率，因此分析只保留所请求样本期内每个日期都有观测的长历史标的。
#
# 该纳入规则使用当前整理的 ETF 名单，并非历史时点对应的资产集合。此处结果是样本内教学示例，并非消除了幸存者偏差的回测，也没有留出测试数据。

# %%
etf_data = load_etfs(start_date=START_DATE, end_date=END_DATE).sort(["symbol", "timestamp"])

duplicate_keys = etf_data.select(pl.struct("symbol", "timestamp").is_duplicated().sum()).item()
if duplicate_keys:
    raise ValueError(f"ETF input contains {duplicate_keys} duplicate symbol-timestamp keys")

etf_returns = etf_data.with_columns(
    pl.col("close").pct_change().over("symbol").alias("return")
).drop_nulls(subset=["return"])

n_source_dates = etf_returns["timestamp"].n_unique()
symbol_coverage = etf_returns.group_by("symbol").len().sort("symbol")
eligible_symbols = symbol_coverage.filter(
    (pl.col("len") == n_source_dates) & (pl.col("len") >= MIN_OBSERVATIONS)
)["symbol"].to_list()

if OUTCOME_SYMBOL not in eligible_symbols:
    raise ValueError(f"Outcome {OUTCOME_SYMBOL!r} lacks complete sample coverage")
if MAX_SYMBOLS > 0:
    eligible_symbols = eligible_symbols[:MAX_SYMBOLS]
    if OUTCOME_SYMBOL not in eligible_symbols:
        eligible_symbols.append(OUTCOME_SYMBOL)

# %% [markdown]
# 覆盖度筛选后再进行透视，得到真正平衡的面板。空值和有限值断言使“不进行插补”的约定能够通过代码执行检查。

# %%
return_wide = (
    etf_returns.filter(pl.col("symbol").is_in(eligible_symbols))
    .pivot(on="symbol", index="timestamp", values="return")
    .sort("timestamp")
)

symbols_all = [column for column in return_wide.columns if column != "timestamp"]
if len(symbols_all) <= N_PCA_FACTORS + 1:
    raise ValueError("The balanced universe is too small for the requested PCA basis")
if return_wide.select(pl.sum_horizontal(pl.exclude("timestamp").null_count())).item() != 0:
    raise ValueError("Balanced return panel contains missing values")

returns_all = return_wide.select(symbols_all).to_numpy().astype(np.float64)
if not np.isfinite(returns_all).all():
    raise ValueError("Balanced return panel contains non-finite values")

outcome_idx = symbols_all.index(OUTCOME_SYMBOL)
outcome_return = returns_all[:, outcome_idx]
zoo_mask = np.ones(returns_all.shape[1], dtype=bool)
zoo_mask[outcome_idx] = False
zoo_returns = returns_all[:, zoo_mask]
zoo_symbols = [symbol for symbol in symbols_all if symbol != OUTCOME_SYMBOL]
T, N = zoo_returns.shape

print(
    f"Analysis window: {return_wide['timestamp'].min()} to {return_wide['timestamp'].max()} "
    f"({T:,} trading days)"
)
print(f"Outcome: {OUTCOME_SYMBOL}; factor-building universe: {N} long-history ETFs")
print("Missing returns imputed: 0")

# %% [markdown]
# <a id="2-extract-principal-component-controls"></a>
#
# ## 2. 提取主成分控制变量
#
# 标准化可避免高波动 ETF 主导协方差结构。最终主成分基底在完整的预热期后推断样本上拟合，因为这些控制变量明确属于样本内变量；不确定性是在该估计基底条件下计算的。下方的选择过程会在每一折内重新拟合这两种变换。

# %%
pca_scaler = StandardScaler()
zoo_returns_inference = zoo_returns[WARMUP:]
zoo_returns_scaled = pca_scaler.fit_transform(zoo_returns_inference)
pca = PCA(n_components=N_PCA_FACTORS, random_state=SEED)
factor_returns = pca.fit_transform(zoo_returns_scaled)

factor_names = [f"PC{i + 1}" for i in range(N_PCA_FACTORS)]
variance_table = pl.DataFrame(
    {
        "factor": factor_names,
        "variance_explained": pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(pca.explained_variance_ratio_),
    }
).with_columns(pl.selectors.numeric().round(4))

print(
    f"Cumulative variance explained by {N_PCA_FACTORS} PCs: {pca.explained_variance_ratio_.sum():.1%}"
)
variance_table

# %% [markdown]
# <a id="3-construct-lagged-managed-portfolio-factors"></a>
#
# ## 3. 构建滞后管理型投资组合因子
#
# 每个投资组合使用截至 $t-1$ 的信息确定多头和空头篮子，再记录其在 $t$ 时点的收益。四个候选因子仅在排序统计量和回看窗口上不同。

# %%
momentum_20d = np.zeros(T)
for t in range(20, T):
    momentum = zoo_returns[t - 20 : t].sum(axis=0)
    top = momentum >= np.percentile(momentum, 80)
    bottom = momentum <= np.percentile(momentum, 20)
    momentum_20d[t] = zoo_returns[t, top].mean() - zoo_returns[t, bottom].mean()

momentum_60d = np.zeros(T)
for t in range(60, T):
    momentum = zoo_returns[t - 60 : t].sum(axis=0)
    top = momentum >= np.percentile(momentum, 80)
    bottom = momentum <= np.percentile(momentum, 20)
    momentum_60d[t] = zoo_returns[t, top].mean() - zoo_returns[t, bottom].mean()

# %% [markdown]
# 低波动率和均值回归投资组合会反转排序方向：买入低波动率或近期输家五分位组合，并卖出相反的五分位组合。

# %%
low_vol = np.zeros(T)
for t in range(60, T):
    volatility = zoo_returns[t - 60 : t].std(axis=0)
    low = volatility <= np.percentile(volatility, 20)
    high = volatility >= np.percentile(volatility, 80)
    low_vol[t] = zoo_returns[t, low].mean() - zoo_returns[t, high].mean()

mean_reversion = np.zeros(T)
for t in range(5, T):
    recent_return = zoo_returns[t - 5 : t].sum(axis=0)
    losers = recent_return <= np.percentile(recent_return, 20)
    winners = recent_return >= np.percentile(recent_return, 80)
    mean_reversion[t] = zoo_returns[t, losers].mean() - zoo_returns[t, winners].mean()

# %% [markdown]
# 统一的预热期会在进行任何推断前移除初始化产生的零值。此处年化 Sharpe 比率仅作描述性摘要，不作为筛选标准。

# %%
candidate_names = ["Mom_20d", "Mom_60d", "LowVol", "MeanRev"]
candidates = np.column_stack([momentum_20d, momentum_60d, low_vol, mean_reversion])[WARMUP:]
outcome_trimmed = outcome_return[WARMUP:]
controls_trimmed = factor_returns
HAC_LAGS = max(1, int(len(outcome_trimmed) ** (1 / 3)))

candidate_summary = pl.DataFrame(
    {
        "factor": candidate_names,
        "annualized_sharpe": [
            candidates[:, i].mean() / candidates[:, i].std(ddof=1) * np.sqrt(252)
            for i in range(len(candidate_names))
        ],
        "daily_volatility": [candidates[:, i].std(ddof=1) for i in range(len(candidate_names))],
    }
).with_columns(pl.selectors.numeric().round(4))

print(f"Inference sample: {len(outcome_trimmed):,} days; Newey-West bandwidth: {HAC_LAGS} lags")
candidate_summary

# %% [markdown]
# <a id="4-match-the-naive-and-conditional-estimands"></a>
#
# ## 4. 对齐朴素和条件估计目标
#
# 因子均值检验和回归载荷回答的是不同问题。下方比较固定了目标：朴素斜率来自 SPY 对单个候选因子的回归，而选择后斜率还加入了筛选出的 PCA 控制变量。两个模型都包含截距，并使用相同的 Newey-West 协方差估计器。


# %%
def ols_hac_test(outcome: np.ndarray, design: np.ndarray, hac_lags: int) -> dict[str, float]:
    """在包含截距的 OLS-HAC 回归中估计第一个斜率系数。"""
    design_2d = design.reshape(-1, 1) if design.ndim == 1 else design
    model = sm.OLS(outcome, sm.add_constant(design_2d)).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags}
    )
    return {
        "coef": float(model.params[1]),
        "se": float(model.bse[1]),
        "t_stat": float(model.tvalues[1]),
        "p_value": float(model.pvalues[1]),
    }


# %%
naive_results = []
for index, name in enumerate(candidate_names):
    result = ols_hac_test(outcome_trimmed, candidates[:, index], HAC_LAGS)
    naive_results.append({"factor": name, **result})

naive_table = pl.DataFrame(naive_results).with_columns(
    pl.col("coef", "se").round(4),
    pl.col("t_stat").round(2),
    pl.col("p_value").round(4),
)
naive_table

# %% [markdown]
# <a id="5-select-controls-without-leaking-future-folds"></a>
#
# ## 5. 选择控制变量，避免未来折的信息泄漏
#
# 每次 LASSO 都使用扩展式时间序列划分。其流程会在每个训练折上重新拟合输入缩放器、PCA 基底和控制变量缩放器，因此后续观测不会改变较早验证折的预测。固定且范围较宽的 alpha 网格可避免使用完整目标序列来校准候选惩罚参数。


# %%
def fit_lasso_selector(target: np.ndarray, pca_inputs: np.ndarray) -> dict:
    """调节折内 PCA-LASSO 流程，并返回其全样本支持集。"""
    alpha_grid = np.geomspace(1e-8, 1e-2, N_ALPHAS)
    pipeline = make_pipeline(
        StandardScaler(),
        PCA(n_components=N_PCA_FACTORS, random_state=SEED),
        StandardScaler(),
        Lasso(max_iter=20_000, random_state=SEED),
    )
    search = GridSearchCV(
        pipeline,
        {"lasso__alpha": alpha_grid},
        cv=TimeSeriesSplit(n_splits=N_CV_SPLITS),
        scoring="neg_mean_squared_error",
# 网格较小，设计矩阵也只有几千行；若每个核心都启动一个工作进程，会占满整台机器，使同时运行的其他 notebook 无法使用资源。
        n_jobs=1,
    )
    search.fit(pca_inputs, target)
    coefficients = search.best_estimator_.named_steps["lasso"].coef_
    return {
        "selected": np.flatnonzero(np.abs(coefficients) > 1e-10),
        "alpha": float(search.best_params_["lasso__alpha"]),
    }


# %% [markdown]
# 第一次选择找出能够解释 SPY 的 PCA 控制变量，第二次选择找出与候选因子相关的 PCA 控制变量。两者的并集可以避免某一个预测方程单独使用时遗漏控制变量，从而保护候选因子的斜率估计。


# %%
def double_selection_test(
    outcome: np.ndarray,
    candidate: np.ndarray,
    controls: np.ndarray,
    pca_inputs: np.ndarray,
    control_names: list[str],
    hac_lags: int,
) -> dict:
    """对一个候选斜率执行双重选择后估计和 HAC 推断。"""
    outcome_selection = fit_lasso_selector(outcome, pca_inputs)
    candidate_selection = fit_lasso_selector(candidate, pca_inputs)
    selected_union = sorted(
        set(outcome_selection["selected"]) | set(candidate_selection["selected"])
    )

    final_design = candidate.reshape(-1, 1)
    if selected_union:
        final_design = np.column_stack([candidate, controls[:, selected_union]])
    inference = ols_hac_test(outcome, final_design, hac_lags)

    return {
        **inference,
        "n_outcome": len(outcome_selection["selected"]),
        "n_candidate": len(candidate_selection["selected"]),
        "n_union": len(selected_union),
        "outcome_alpha": outcome_selection["alpha"],
        "candidate_alpha": candidate_selection["alpha"],
        "selected_names": [control_names[i] for i in selected_union],
    }


# %% [markdown]
# <a id="6-run-post-double-selection-for-the-four-candidates"></a>
#
# ## 6. 对四个候选因子执行双重选择后估计

# %%
post_results = []
for index, name in enumerate(candidate_names):
    result = double_selection_test(
        outcome_trimmed,
        candidates[:, index],
        controls_trimmed,
        zoo_returns_inference,
        factor_names,
        HAC_LAGS,
    )
    post_results.append({"factor": name, **result})

post_table = pl.DataFrame(post_results).select(
    "factor",
    pl.col("coef").round(4),
    pl.col("se").round(4),
    pl.col("t_stat").round(2),
    pl.col("p_value").round(4),
    "n_outcome",
    "n_candidate",
    "n_union",
)
post_table

# %% [markdown]
# <a id="7-compare-uncertainty-and-selection-breadth"></a>
#
# ## 7. 比较不确定性与筛选范围
#
# 左侧面板比较同一 SPY 载荷在 PCA 条件化前后的结果，并给出常用双侧阈值下的 Newey-West 区间。右侧面板展示两次 LASSO 分别选中了什么，因为最终回归使用的并集是否有信息，取决于其背后的两次选择：如果结果方程保留了整个基底，那么无论候选方程选了什么，并集都会是整个基底；此时双重选择后估计就退化为控制所有变量。

# %%
factor_positions = np.arange(len(candidate_names))
naive_coef = np.array([result["coef"] for result in naive_results])
naive_se = np.array([result["se"] for result in naive_results])
post_coef = np.array([result["coef"] for result in post_results])
post_se = np.array([result["se"] for result in post_results])
outcome_selected = np.array([result["n_outcome"] for result in post_results])
candidate_selected = np.array([result["n_candidate"] for result in post_results])
figure_subtitle = (
    f"HAC estimates; {N}-ETF factor zoo; {return_wide['timestamp'].min()} "
    f"to {return_wide['timestamp'].max()}"
)

# %% [markdown]
# 系数面板同时使用位置、标记形状和颜色进行编码，因此在灰度下仍然易于辨读。筛选条从零开始。

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"], sharey=True)

axes[0].errorbar(
    naive_coef,
    factor_positions - 0.12,
    xerr=1.96 * naive_se,
    fmt="o",
    color=COLORS["neutral"],
    capsize=3,
    label="Naive",
)
axes[0].errorbar(
    post_coef,
    factor_positions + 0.12,
    xerr=1.96 * post_se,
    fmt="s",
    color=COLORS["blue"],
    capsize=3,
    label="Post-double-selection",
)
zero_line(axes[0], axis="x")
axes[0].set_yticks(factor_positions, candidate_names)
axes[0].set_xlabel("SPY loading (slope)")
_ = axes[0].legend(loc="best")

axes[1].barh(
    factor_positions - 0.18,
    outcome_selected,
    height=0.34,
    color=COLORS["blue"],
    alpha=0.85,
    label="Selected for SPY",
)
axes[1].barh(
    factor_positions + 0.18,
    candidate_selected,
    height=0.34,
    color=COLORS["amber"],
    alpha=0.85,
    label="Selected for the candidate",
)
axes[1].set_xlim(0, N_PCA_FACTORS)
axes[1].set_xlabel("Selected PCA controls (count)")
# 对每个候选因子，结果变量 LASSO 都会保留全部十个主成分，因此每根藏青色柱都横跨整个坐标轴，面板内没有空角落。若将图例放在某个面板中，它会覆盖同色柱而无法辨读，因此改放在面板上方。
axes[1].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=8)
axes[1].invert_yaxis()

add_message_title(
    axes[0],
    "SPY loading before and after PCA conditioning",
    subtitle=figure_subtitle,
)
show_with_alt(
    fig,
    "Two panels sharing a vertical axis of candidate factor names. The left panel plots each "
    "factor's SPY loading twice, the naive estimate and the post-double-selection estimate at "
    "slightly offset heights with different marker shapes, each with a horizontal "
    "Newey-West interval and a vertical line at zero. The right panel is a grouped "
    "horizontal bar chart of how many of the ten PCA controls each LASSO selected for that "
    "factor, one bar for the SPY equation and one for the candidate equation, with a legend "
    "naming them; the regression uses their union.",
)

# %% [markdown]
# **解读**：朴素斜率混合了各管理型因子与 SPY 的关联，以及这些因子与广泛市场共同变动的相关性。加入 PCA 基底后，系数幅度收缩至零附近，HAC 区间也包含零。结果变量选择 LASSO 保留了全部十个主成分，因此这个低维示例实际上变成了一个保守的全主成分覆盖检验。
#
# 这并非对 Feng、Giglio 和 Xiu（2020）的直接复现。他们的目标是基于许多测试资产估计的横截面 SDF 载荷。这里的目标是一个独立 ETF 的条件时间序列载荷；本例用于单独展示双重选择后估计的机制，并不声称估计了 SDF 或因果估计目标。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **比较同类对象**：两列都检验候选因子的 SPY 载荷；条件版本仅多了筛选出的 PCA 控制变量。
# 2. **筛选过程中的时序验证很重要**：扩展式折划分以及折内缩放和 PCA，可防止后续观测进入较早的验证过程。
# 3. **序列相关会改变不确定性**：包含截距的 Newey-West 推断取代了 IID 均值检验和手动 HC1 计算。
# 4. **缺失数据属于估计目标的一部分**：分析使用长历史平衡面板，而不是将资产上市前的观测改成零。
# 5. **适用范围仍有限**：这些系数是样本内关联，且以估计的主成分和当前整理的 ETF 集合为条件。横截面 SDF 推断和时点可得的资产定价验证需要更丰富的设计。
#
# **与第 15.3 节的联系**：双重选择后方法通过取结果变量和目标因子的预测控制变量并集，保护一个目标系数。若要开展生产级研究，下一步应加入时点可得的资产集合、横截面测试资产，以及针对估计 SDF 载荷设计的推断方法。
