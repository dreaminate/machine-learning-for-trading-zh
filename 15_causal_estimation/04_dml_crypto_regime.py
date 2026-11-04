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
# <a id="double-machine-learning-on-crypto-premium-index-with-regime-conditioning"></a>
#
# # 对加密货币溢价指数使用双重机器学习并进行市场状态条件分析
#
# **第 15 章：使用机器学习进行因果估计**
# **Docker 镜像**：`ml4t`
#
# **章节参考**：DML 见第 15.4 节，反驳检验见第 15.3 节。
#
# <a id="purpose"></a>
#
# ## 目的
# 将双重机器学习应用于永续期货溢价：溢价大幅偏离时是否会影响下一根 8 小时 K 线的收益率？在平静和高波动市场中，结论是否不同？面板包含 19 种永续合约，每种合约共享相同时间戳；因此本 notebook 后半部分会讨论各种修正方法如何界定“邻近”。
#
# 估计目标是在调整可观测的处理前控制变量后，14 日溢价 z-score 每变化一个单位，对下一根 K 线收益率产生的边际效应：
#
# $$\theta = \frac{\partial}{\partial t}\, E[Y(t)] \bigm|_{t = \text{premium z-score}}$$
#
# 各市场状态下的估计是在不同波动率区间内估计同一目标（即子组 ATE），并非条件平均处理效应（CATE）；后者需要一个统一的异质性模型，而非分别按状态拟合。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 本 notebook 中的定义 |
# |---|---|
# | 分析单位 | 加密货币永续合约面板中的“标的 × 8 小时 K 线”（19 个标的） |
# | 处理变量 | `premium_zscore_14d`（连续变量） |
# | 结果变量 | `fwd_ret_8h`（下一根 K 线收益率） |
# | 控制变量（EconML 中的 W） | `price_vol_14d`、`funding_rate`、`premium_dev_mean_14d`、`premium_vol_72h`、`vol_ratio_short`、`premium_persistence_7d` |
# | 效应修饰变量（X） | 波动率状态（高或低），通过分状态 DML 和单模型交互项引入 |
# | 效应识别假设 | 条件于这六个控制变量，处理的选择仅依赖可观测变量；控制变量严格由处理前信息构造 |
# | 主要失败模式 | 溢价衍生控制变量导致的不当控制偏差；处理时点与控制变量期限错位；控制变量未捕捉的跨标的传染效应 |
# | 估计目标 | z-score 每变化一个单位的边际效应；各波动率状态内的 ATE；交互模型中 T × 状态的系数 |
#
# **学习目标**：
# - 在多标的面板上拟合 DML，并报告按 K 线而非面板行计数的标准误。
# - 估计不同波动率状态下的处理效应，并在一个模型中检验状态间差异。
# - 构造区块长度与其标签所声明的时间跨度相匹配的区块置换。
#
# **方法说明**（遵循 Chernozhukov 等，2017）：
# - **WalkForwardCV**：按决策时点进行交叉拟合，并执行 purge 和 embargo。
# - **Driscoll-Kraay 标准误**：先按时间戳聚合得分，再应用 Newey-West 核，因此一根 K 线上的 19 个永续合约仍只计为一个时期。
# - **在标的内部进行区块置换**：安慰剂处理变量会保留自身持续性。
#
# **时序约定**：混杂因素是 `t` 之前已知的预计算特征；处理变量是时点 `t` 测量的 `premium_zscore_14d`；结果变量是随后一根 K 线的收益率。
#
# **交叉引用**：
# - 第 15 章：[`03_econml_dml`](03_econml_dml.ipynb)（ETF 动量 DML）。
# - 第 8 章：加密货币溢价特征。
# - 第 14 章：潜在因子市场状态检测。
#
# **预备条件**：DML 方法见 [`03_econml_dml`](03_econml_dml.ipynb)；加密货币溢价数据来自第 2 章的数据流程。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""对加密货币溢价指数使用双重机器学习并进行市场状态条件分析：估计不同市场状态下的因果效应。"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.splitters import WalkForwardCV
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor

import utils.style  # noqa: F401  # 注册并启用 ml4t Plotly 模板
from case_studies.utils.causal import (
    block_permute,
    empirical_permutation_p,
    manual_dml_timeseries,
)
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# scikit-learn 会在每次拟合干扰模型时重复提示：模型使用带特征名的数据框拟合，却用普通数组进行预测；这是 EconML 内部操作导致的。收敛警告和数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 使用 Statsmodels 计算 HAC 标准误
import statsmodels.api as sm
from econml.dml import LinearDML
from statsmodels.regression.linear_model import OLS

# %% [markdown]
# <a id="settings-and-what-the-bandwidth-is-derived-from"></a>
#
# ### 设置项与带宽的依据
#
# 这里的序列相关带宽不是任意设置的。单个标的的连续观测会共享最多 14 天的溢价 z-score 输入，因此修正带宽应覆盖该窗口；`HAC_LAGS` 以 8 小时 K 线为单位表示该长度。远期收益率只跨越一根 K 线，没有重叠；与 21 日标签不同，它不会增加所需带宽。

# %% tags=["parameters"]
# 配置项，读者可以修改
CASE_STUDY_ID = "crypto_perps_funding"
PRIMARY_LABEL = "fwd_ret_8h"
MAX_SYMBOLS = 0
SEED = 42
CV_FOLDS = 5
MAX_SAMPLES = 30000  # 数据集过大时按时间抽样

# 交叉验证参数
EMBARGO_PERIODS = 3  # 8 小时 K 线下，3 根 K 线对应 24 小时 embargo
EMBARGO_PCT = 0.01

# 反驳检验参数
N_PLACEBO_PERMUTATIONS = 100
# 区块置换大小（以 8 小时 K 线计）。分别测试 1 天、7 天和 14 天区块，
# 使安慰剂保留 14 日溢价 z-score 处理变量产生的自相关结构，而不只是短期结构。
BLOCK_SIZES = [3, 21, 42]
BLOCK_SIZE_HEADLINE = 21  # 核心检验使用 7 天区块（相当于处理变量半衰期）

# 带宽取处理变量自身的窗口长度，以 K 线数表示（见上方说明）。
BARS_PER_DAY = 3  # 每根 K 线为 8 小时
TREATMENT_WINDOW_DAYS = 14  # premium_zscore_14d
HAC_LAGS = TREATMENT_WINDOW_DAYS * BARS_PER_DAY

# %%
set_global_seeds(SEED)

# BLOCK_SIZES 和 BLOCK_SIZE_HEADLINE 在参数单元中并列声明，读者很容易做出会破坏二者关系的修改：网格会为每种区块大小拟合一行，而下方的核心图表会按 BLOCK_SIZE_HEADLINE 的值读取对应行。此检查放在参数注入点之后的第一个单元中，因此也能覆盖 papermill 覆盖参数的情况，并会在置换运行前立即触发。
if BLOCK_SIZE_HEADLINE not in BLOCK_SIZES:
    raise ValueError(
        f"BLOCK_SIZE_HEADLINE={BLOCK_SIZE_HEADLINE} is not one of the block sizes the sweep "
        f"runs ({BLOCK_SIZES}), so the headline row would not exist. Add it to BLOCK_SIZES "
        f"or pick a headline from the grid."
    )

print("DML Crypto Premium Index Configuration:")
print(f"  Case study: {CASE_STUDY_ID}")
print(f"  Label: {PRIMARY_LABEL}")
print(f"  CV Folds: {CV_FOLDS}")
print(f"  Embargo: {EMBARGO_PERIODS} bars (24h)")

# %% [markdown]
# <a id="2-load-pre-computed-features-from-modeling-pipeline"></a>
#
# ## 2. 从建模流程加载预计算特征
#
# 使用 `load_modeling_dataset()` 加载预计算的溢价特征（第 8 章）和标签；这些数据已完成连接，可直接用于分析。这样就无需手动加载 OHLCV 并构造混杂因素。本 notebook 仅使用真实数据，不回退到合成数据。若建模数据集缺失，notebook 会明确报错，不会悄然切换到合成替代数据。

# %%
# 仅使用真实数据；加载失败时立即报错。
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)

treatment_col = "premium_zscore_14d"
confounder_cols = [
    "price_vol_14d",
    "funding_rate",
    "premium_dev_mean_14d",
    "premium_vol_72h",
    "vol_ratio_short",
    "premium_persistence_7d",
]

available = set(mds.dataset.columns)
missing = [c for c in [treatment_col] + confounder_cols if c not in available]
if missing:
    raise RuntimeError(
        f"Required columns missing from modeling dataset "
        f"{CASE_STUDY_ID}/{PRIMARY_LABEL}: {missing}. "
        f"Available features: {mds.feature_names[:20]}... "
        f"Rebuild the Ch8 features pipeline for case study '{CASE_STUDY_ID}'."
    )

# %%
# 根据已加载的特征构造分析用 DataFrame
outcome_col = mds.label_col
date_col = mds.date_col

analysis_cols = [date_col] + mds.entity_cols + [treatment_col, outcome_col] + confounder_cols
df = (
    mds.dataset.select([c for c in analysis_cols if c in available])
    .drop_nulls()
    .sort(date_col)
    .to_pandas()
)

if len(df) > MAX_SAMPLES:
    # 抽取最近的 MAX_SAMPLES 个唯一时间戳，不能截断横截面。在多标的堆叠面板上，
    # 按行取 iloc 尾部会使最后一个时间戳对应的横截面不完整。
    rows_per_ts = df.groupby(date_col).size().median()
    n_ts = int(np.ceil(MAX_SAMPLES / max(rows_per_ts, 1)))
    keep_ts = df[date_col].drop_duplicates().iloc[-n_ts:]
    df = df[df[date_col].isin(keep_ts)].reset_index(drop=True)
    print(
        f"Taking most recent {n_ts} timestamps ({len(df):,} rows) "
        f"from {len(keep_ts):,} unique timestamps"
    )

# 每个时间戳对应一个全市场状态，阈值滞后一根 K 线（见上方说明）。
market_vol = (
    df.groupby(date_col)["price_vol_14d"].median().sort_index().rename("market_vol").to_frame()
)
market_vol["vol_threshold"] = (
    market_vol["market_vol"].shift(1).rolling(168, min_periods=50).median()
)
market_vol["high_vol_regime"] = (market_vol["market_vol"] > market_vol["vol_threshold"]).astype(
    "Int64"
)

df = df.merge(
    market_vol[["high_vol_regime"]],
    left_on=date_col,
    right_index=True,
    how="left",
)
df = df.dropna(subset=["high_vol_regime"]).reset_index(drop=True)
df["high_vol_regime"] = df["high_vol_regime"].astype(int)

print(f"Analysis data: {df.shape[0]:,} rows")
print(f"Date range: {df[date_col].min()} to {df[date_col].max()}")
print(f"Treatment: {treatment_col}, Outcome: {outcome_col}")
print(f"Confounders: {confounder_cols}")
if "symbol" in df.columns:
    print(f"Assets: {df['symbol'].nunique()}")

# %% [markdown]
# <a id="the-panel-keys"></a>
#
# ### 面板键
#
# 每行对应一个标的和一根 8 小时 K 线；数据框按时间戳排序，因此相邻 19 行表示同一根 K 线上的 19 个永续合约，而非 19 根 K 线。下方所有涉及“邻近”的修正——标准误、交叉拟合折及 embargo、置换区块——都会使用两个数组，并按决策时点而非行数计数。若按行计数，`maxlags` 为 12 时，整个带宽都只会落在单根 K 线内。

# %%
entity_col = mds.entity_cols[0]
decision_times = df[date_col].to_numpy()
entities = df[entity_col].to_numpy()
time_codes = pd.factorize(decision_times, sort=False)[0]

print(
    f"{len(df):,} rows over {len(np.unique(decision_times)):,} decision times "
    f"and {df[entity_col].nunique()} entities "
    f"({len(df) / len(np.unique(decision_times)):.0f} rows per bar)"
)


def driscoll_kraay(endog, exog, times, maxlags=HAC_LAGS):
    """拟合 OLS，并返回使用 Driscoll-Kraay 标准误的结果。

    `cov_type="hac-groupsum"` 会先按决策时点聚合回归得分，再应用 Newey-West 核；因此带宽按 K 线而不是行数计数，同一根 K 线上永续合约之间的共同成分也会被吸收，不会被额外计为时期。案例分析在 `case_studies/utils/causal.py` 中也使用相同调用。
    """
    return (
        OLS(endog, exog)
        .fit()
        .get_robustcov_results(
            cov_type="hac-groupsum",
            time=pd.factorize(times, sort=False)[0],
            maxlags=maxlags,
            use_correction="hac",
            df_correction=False,
        )
    )


# %% [markdown]
# <a id="3-define-treatment-outcome-and-confounders"></a>
#
# ## 3. 定义处理变量、结果变量和混杂因素

# %%
T = df[treatment_col].values
Y = df[outcome_col].values
X = df[confounder_cols].values
regime = df["high_vol_regime"].values

print("\nCausal Setup:")
print(f"  Treatment (T): {treatment_col}, range [{T.min():.6f}, {T.max():.6f}]")
print(f"  Outcome (Y): {outcome_col}, range [{Y.min():.4f}, {Y.max():.4f}]")
print(f"  Confounders (X): {len(confounder_cols)} variables")
print(f"  Regime: {regime.sum():,} high-vol, {(1 - regime).sum():,} low-vol")

# %% [markdown]
# <a id="4-naive-estimate-biased"></a>
#
# ## 4. 朴素估计（有偏）

# %%
print("\nNaive Estimate (OLS, ignoring confounders)...")

T_with_const = np.column_stack([np.ones(len(T)), T])

ols_naive_iid = OLS(Y, T_with_const).fit()
naive_effect = float(ols_naive_iid.params[1])
se_naive_iid = float(ols_naive_iid.bse[1])

ols_naive = driscoll_kraay(Y, T_with_const, decision_times)
se_naive_hac = float(np.sqrt(np.asarray(ols_naive.cov_params())[1, 1]))
t_stat_naive = naive_effect / se_naive_hac

print(f"  Naive effect: {naive_effect:.4f}")
print(f"  SE (IID): {se_naive_iid:.4f}")
print(f"  SE (Driscoll-Kraay, {HAC_LAGS} bars): {se_naive_hac:.4f}")
print(f"  SE inflation (DK/IID): {se_naive_hac / se_naive_iid:.2f}x")
print(f"  t-stat (Driscoll-Kraay): {t_stat_naive:.2f}")

# %% [markdown]
# <a id="5-dml-with-walk-forward-cv--embargo"></a>
#
# ## 5. 使用 Walk-Forward CV 和 embargo 的 DML
#
# 使用 `utils.causal` 中共享的 `manual_dml_timeseries`。

# %%
print("\nDouble Machine Learning with walk-forward CV + embargo...")

dml_result = manual_dml_timeseries(
    Y,
    T,
    X,
    n_folds=CV_FOLDS,
    embargo=EMBARGO_PERIODS,
    return_residuals=True,
    groups=decision_times,
    hac_maxlags=HAC_LAGS,
)

dml_effect = dml_result["theta"]
dml_se_iid = dml_result["se_iid"]
dml_se_hac = dml_result["se_hac"]
dml_t_stat = dml_result["t_stat_hac"]
Y_res = dml_result.get("Y_res", np.zeros_like(Y))
T_res = dml_result.get("T_res", np.zeros_like(T))

# 控制变量解释掉处理变量后剩余的部分。第二阶段会用去混杂后的结果变量回归这一剩余部分，因此它的方差构成估计量分母的全部。
cross_fitted = np.isfinite(Y_res) & np.isfinite(T_res)
treatment_residual_share = float(T_res[cross_fitted].var() / T[cross_fitted].var())

print(f"\nDML Results (walk-forward CV with {EMBARGO_PERIODS}-bar embargo):")
print(f"  DML effect: {dml_effect:.4f}")
print(f"  SE (IID): {dml_se_iid:.4f}")
print(f"  SE (Driscoll-Kraay): {dml_se_hac:.4f}")
print(f"  SE inflation: {dml_se_hac / dml_se_iid:.2f}x")
print(f"  t-stat (Driscoll-Kraay): {dml_t_stat:.2f}")
print(
    f"  Treatment variance surviving the controls: {treatment_residual_share:.1%} "
    f"({cross_fitted.sum():,} cross-fitted rows)"
)

# %% [markdown]
# <a id="6-compare-naive-vs-dml"></a>
#
# ## 6. 比较朴素估计与 DML

# %%
bias = naive_effect - dml_effect
bias_pct = bias / abs(dml_effect) * 100 if dml_effect != 0 else 0

comparison_df = pd.DataFrame(
    {
        "Naive": [naive_effect, se_naive_hac, t_stat_naive],
        "DML": [dml_effect, dml_se_hac, dml_t_stat],
    },
    index=["Effect", "SE (Driscoll-Kraay)", "t-stat"],
)
display(comparison_df)

print(f"Confounding bias (naive - DML): {bias:.4f} ({bias_pct:+.1f}%)")

# %% [markdown]
# <a id="7-regime-conditional-effects"></a>
#
# ## 7. 市场状态条件效应
#
# **估计目标与术语**。本 notebook 要估计的量是：在调整可观测的处理前控制变量后，14 日溢价 z-score 每变化一个单位对下一根 K 线收益率产生的边际效应：
#
# $$
# \theta = \frac{\partial}{\partial t}\, E[Y(t)] \bigm|_{t = \text{premium z-score}}
# $$
#
# 各市场状态下的估计是在不同波动率区间内估计同一目标，因此属于**子组 ATE**，而非条件平均处理效应（CATE）。CATE 指由单一模型（如 Causal Forest、X-learner）估计的个体层面或给定协变量的异质性。这里是在每个市场状态内重复估计同一目标，而不是拟合一个统一的异质性模型。

# %% [markdown]
# <a id="a-subgroup-is-episodes-so-its-standard-error-needs-the-whole-grid"></a>
#
# ### 一个市场状态由多个片段组成，因此计算标准误需要完整时间网格
#
# 下方两个拟合会在各自市场状态内重新拟合所有部分，包括干扰模型；因此它们与全样本拟合使用的是不同估计量，而不是仅对更少的行使用相同估计量。这正是它们有价值的原因，也正是其时间网格会出问题的原因。
#
# 一个市场状态由一组**活跃片段**构成，而非一个连续区间：市场会反复进入和退出高波动状态，下方单元会打印每个状态包含多少片段及其持续时长。若只把该状态自己的时间戳交给协方差估计器，它就会将这些时间戳连续编号；于是，不论两个片段之间隔了多少日历时间，一个片段的最后一根 K 线和下一个片段的第一根 K 线都会被当成相邻时点。这样，`HAC_LAGS` 根 K 线的带宽就会按*保留下来的*K 线计数，可能跨过该状态并未活跃的数周时间。
#
# 因此，交叉拟合在各市场状态内部进行，而标准误则在完整时间网格上计算。去混杂后的结果变量和处理变量会放回各自对应的 K 线，其余每根 K 线填入零。零值不会改变该时点的聚合得分，这正是非活跃时点应有的贡献；它也不改变斜率——零行既不改变 `X'X`，也不改变 `X'y`——因此只有原先有问题的部分发生变化。每次拟合都会并列打印按筛选后时间网格和完整时间网格计算的结果。
#
# 市场状态之间的**差异**仍由后面的交互模型估计：该模型在全样本上进行一次回归，因此不需要上述处理。

# %%
print("\nRegime-Conditional Treatment Effects (Regime-Stratified ATE)...")

low_vol_mask = regime == 0
high_vol_mask = regime == 1

# 片段结构：一次市场状态持续期是该状态下由连续时间戳构成的最长区间。
regime_by_time = pd.Series(regime, index=decision_times).groupby(level=0).first().sort_index()
episode_id = (regime_by_time != regime_by_time.shift()).cumsum()
episode_lengths = regime_by_time.groupby([regime_by_time, episode_id]).size()
for label, name in ((0, "Low"), (1, "High")):
    # 若调低 MAX_SAMPLES，某个市场状态可能变为空，因为波动率阈值至少需要 50 个先前时间戳才能生成标签。
    if label not in episode_lengths.index.get_level_values(0):
        print(f"  {name}-vol regime: 0 episodes in this sample")
        continue
    lengths = episode_lengths.loc[label]
    print(
        f"  {name}-vol regime: {len(lengths)} episodes, "
        f"median {lengths.median():.0f} bars, longest {lengths.max()} bars"
    )


def regime_effect(mask, name):
    """在一个市场状态内交叉拟合，再基于完整时间网格计算标准误。

    一个市场状态由多个活跃片段组成，片段之间穿插着另一个市场状态的 K 线。若将筛选后的时间戳交给标准误计算步骤，被移除区间两侧的 K 线会被视为相邻时点；此时长度为 42 的带宽按 42 根*保留的*K 线计数，可能跨越数月的日历时间。这里则将去混杂后的变量对放回完整时间网格；市场状态不活跃的时点填零：零得分不会对该时点的聚合得分产生贡献，这正是不活跃时点应有的贡献，同时核函数也会重新按实际 K 线计数。填入零不会改变斜率——零行既不改变 X'X，也不改变 X'y——因此只有标准误会变化，这正是此处要达到的效果。

    `manual_dml_timeseries` 执行的第二阶段是 `Y_res = alpha + theta * T_res`。这里保留截距，是因为在扩展窗口下交叉拟合残差的均值不一定为零。补齐后的设计矩阵必须将截距作为一列保留，不能删掉；否则比较的就不是同一个回归：这一列在子组拟合所用的行上取 1，在其他行上取 0，从而仍由相同行估计相同的两个系数。不属于任何测试折的行会返回 NaN，并通过同一列排除在估计之外。

    下方两项检查都按 K 线而不是行数计数。该面板中，150 行对应 8 根 K 线，既不足以进行带 embargo 的五折交叉拟合，也远不足以支持带宽为 42 根 K 线的核估计；即使某市场状态通过拟合前检查，交叉拟合的结果仍可能全为 NaN。不可用的子组必须返回 NaN：全零设计即使没有报错，也会给出恰好为零的效应和标准误，读起来像是得到了精确估计的零效应，但实际上根本没有可用估计。
    """
    if np.unique(decision_times[mask]).size <= HAC_LAGS:
        print(f"\n  {name}:\n    Fewer bars than the {HAC_LAGS}-bar bandwidth")
        return float("nan"), float("nan"), float("nan")

    fit = manual_dml_timeseries(
        Y[mask],
        T[mask],
        X[mask],
        n_folds=CV_FOLDS,
        embargo=EMBARGO_PERIODS,
        groups=decision_times[mask],
        hac_maxlags=HAC_LAGS,
        return_residuals=True,
    )
    # 截距列在子组拟合使用的行上取 1，其他行取 0；见上方 docstring。
    used = np.zeros(len(decision_times), dtype=bool)
    used[mask] = np.isfinite(fit["Y_res"]) & np.isfinite(fit["T_res"])
    y_full = np.zeros(len(decision_times))
    t_full = np.zeros(len(decision_times))
    used_bars = np.unique(decision_times[used]).size
    if used_bars <= HAC_LAGS:
        print(
            f"\n  {name}:\n    Cross-fitting left {used_bars} usable bars, fewer than the "
            f"{HAC_LAGS}-bar bandwidth"
        )
        return float("nan"), float("nan"), float("nan")

    y_full[used] = fit["Y_res"][used[mask]]
    t_full[used] = fit["T_res"][used[mask]]
    design = np.column_stack([used.astype(float), t_full])
    model = driscoll_kraay(y_full, design, decision_times)
    effect, se, t_stat = float(model.params[1]), float(model.bse[1]), float(model.tvalues[1])

    print(f"\n  {name}:")
    print(f"    Effect: {effect:.4f} (t={t_stat:.2f}, SE={se:.4f})")
    print(
        f"    Standard error on the filtered grid would be {fit['se_hac']:.4f}, "
        f"which counts retained bars rather than elapsed ones"
    )
    return effect, se, t_stat


effect_low, se_low_hac, t_low = regime_effect(low_vol_mask, "Low Volatility Regime")
effect_high, se_high_hac, t_high = regime_effect(high_vol_mask, "High Volatility Regime")

# %%
# 子样本相互独立的近似；下方的交互模型更合适。
effect_diff = effect_high - effect_low
se_diff_independent = np.sqrt(se_low_hac**2 + se_high_hac**2)
t_diff_independent = (
    effect_diff / se_diff_independent
    if np.isfinite(effect_diff) and se_diff_independent > 0
    else float("nan")
)

print(f"\n  Regime Difference (independence approximation): {effect_diff:.4f}")
print(f"    SE: {se_diff_independent:.4f}, t={t_diff_independent:.2f}")

# %% [markdown]
# 上述差异的计算将两个子组方差相加，仿佛两项估计相互独立。互不重叠的子样本并不意味着估计相互独立：它们都来自同一个市场，而且构造其残差时共享了同一批干扰模型。
#
# 更合适的做法是使用交互模型。该模型在去混杂后的全样本上，用处理变量、市场状态及两者的乘积拟合一次回归；因此乘积项的系数就是市场状态间的差异，其标准误来自联合拟合。设计矩阵中还包含市场状态主效应，使交互项是相对于各状态自己的截距识别出来的，而不是吸收状态间的水平差异。

# %%
keep = ~np.isnan(T_res) & ~np.isnan(Y_res)
T_res_int = T_res[keep]
Y_res_int = Y_res[keep]
regime_int = regime[keep]

if len(T_res_int) > 100:
    interaction_design = np.column_stack(
        [
            np.ones(len(T_res_int)),
            regime_int,
            T_res_int,
            T_res_int * regime_int,
        ]
    )
    interaction_model = driscoll_kraay(Y_res_int, interaction_design, decision_times[keep])
    interaction_effect = float(interaction_model.params[3])
    interaction_se = float(interaction_model.bse[3])
    interaction_t = float(interaction_model.tvalues[3])
    interaction_p = float(interaction_model.pvalues[3])

    print(f"\n  Regime Interaction (Driscoll-Kraay, single model): {interaction_effect:.4f}")
    print(f"    SE: {interaction_se:.4f}, t={interaction_t:.2f}, p={interaction_p:.3f}")
    # 报告的差异、标准误和 t 值都来自这一次拟合；若将两个子组之差与交互项的 t 值配对，就混用了两个模型。
    effect_diff_reported = interaction_effect
    t_diff = interaction_t
    se_diff = interaction_se
    diff_source = "interaction, single Driscoll-Kraay fit"
else:
    interaction_effect = interaction_se = interaction_t = interaction_p = float("nan")
    effect_diff_reported = effect_diff
    t_diff = t_diff_independent
    se_diff = se_diff_independent
    diff_source = "difference of the two subgroup fits, independence approximation"

print(f"  -> |t| on the interaction: {abs(t_diff):.2f}")

# %% [markdown]
# <a id="8-econml-comparison"></a>
#
# ## 8. 与 EconML 的比较
#
# `LinearDML` 会在传入的折上进行交叉拟合。`WalkForwardCV` 按传入位置计数 `label_horizon` 和 embargo；若直接传入面板行，它只会清除一根 K 线的一部分，并允许折边界切开一个横截面。下方的折先按有序 K 线构造，再按成员关系扩展回面板行；`manual_dml_timeseries` 在收到 `groups` 后内部执行的也是这一过程。

# %%
print("\nEconML LinearDML Comparison...")

n_bars = int(time_codes.max()) + 1
bar_splitter = WalkForwardCV(
    n_splits=CV_FOLDS,
    label_horizon=EMBARGO_PERIODS,
    embargo_pct=EMBARGO_PCT,
    expanding=True,
)
panel_folds = [
    (
        np.flatnonzero(np.isin(time_codes, train_bars)),
        np.flatnonzero(np.isin(time_codes, test_bars)),
    )
    for train_bars, test_bars in bar_splitter.split(np.arange(n_bars).reshape(-1, 1))
]

linear_dml = LinearDML(
    model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    cv=panel_folds,
    random_state=SEED,
)
# 混杂因素通过 W 传入；市场状态的划分仍保持分层（见上方说明）。
# T 以一维数组传入：若传入列向量，每次干扰模型拟合都会因形状而发出警告。
linear_dml.fit(Y, T, W=X)

econml_effect = float(linear_dml.ate())
ci_lower, ci_upper = (float(v) for v in linear_dml.ate_interval(alpha=0.05))

print(f"  EconML effect: {econml_effect:.4f}")
print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
print(f"  Manual DML effect: {dml_effect:.4f}")
print(f"  Difference: {abs(econml_effect - dml_effect):.6f}")

# %% [markdown]
# <a id="9-refutation-tests"></a>
#
# ## 9. 反驳检验
#
# **区块置换**会打乱处理变量与结果变量之间的对应关系，同时保留处理变量自身的持续性。普通随机打乱也会消除这种持续性，从而使安慰剂分布过窄，导致观测效应看起来过于容易与安慰剂区分。
#
# 区块会沿每个标的自身的有序 K 线，在**标的内部**置换。若只传入一个数组，`block_permute` 会按面板行数计算 `block_size`；而这里连续 19 行实际对应同一根 8 小时 K 线。因此，21 行的“七天区块”只会包含同一根 K 线上的少数永续合约，这恰恰是本检验要避免的随机打乱方式。通过传入 `groups` 和 `units`，下方的网格会覆盖每个标的自身历史中的一天、七天和十四天，这样不同区块长度之间的比较才有意义。
#
# 处理变量是 14 日溢价 z-score，多个控制变量也使用数日窗口，因此只有十四日区块覆盖了处理变量的完整输入窗口。
#
# **比较使用 t 统计量，而不是效应大小。**控制变量解释了处理变量大部分方差——第 5 节会打印剩余方差占比——而置换后的处理变量不再被这些控制变量解释，因此其残差方差会大得多。由于这个残差方差是第二阶段的分母，无论是否存在可检出的效应，安慰剂效应在数值上都会比观测效应小。仅这一点就会使原始效应构成的安慰剂分布偏窄；若将观测效应与之比较，就会报告标准误并不支持的显著性。每次置换的 t 统计量都除以各自的标准误，因此尺度差异会抵消，剩下的才是反驳检验要回答的问题：处理变量与结果变量之间的对应关系，是否比随机打乱后更强？
#
# 每个安慰剂样本也会运行正在检验的估计量，并使用相同的折数和 embargo。若安慰剂只用更少的折拟合，它就成了基于不同数量交叉拟合行的另一种估计量；此时零假设分布的中心会受这种差异影响，而不再由“没有效应”决定。
#
# **抵消尺度差异并不能解决什么。**这只消除了一个已知偏差，并不能校准检验。置换检验要有效，零假设下被置换的标签必须满足可交换性；如果处理变量可以被持续性混杂因素预测，就不满足这一条件，因为置换会连同效应一起打破混杂关系。此时，若估计量本身有偏，它就会远离自身的置换零假设分布，检验报告的只是这种距离。在 12 个真实效应恰为零的合成面板上，学生化比较仍有 5 个在常见的 5% 水平上拒绝零假设。下方的网格比较不同区块长度与随机打乱的结果；它不能证明显著性水平得到校准。

# %%
block_sweep_rows = []

for block_size in BLOCK_SIZES:
    print(
        f"\n  Block size {block_size} bars "
        f"({block_size * 8 // 24}d): {N_PLACEBO_PERMUTATIONS} permutations..."
    )
    placebo_t_stats = []
    placebo_effects_block = []
    rng = np.random.default_rng(SEED)

    for _ in range(N_PLACEBO_PERMUTATIONS):
        T_placebo = block_permute(
            T,
            block_size,
            rng=rng,
            groups=decision_times,
            units=entities,
            expected_step="8h",
        )
        perm_result = manual_dml_timeseries(
            Y,
            T_placebo,
            X,
            n_folds=CV_FOLDS,  # 与待检验估计使用相同设置；见上方说明
            embargo=EMBARGO_PERIODS,
            groups=decision_times,
            hac_maxlags=HAC_LAGS,
        )
        if np.isfinite(perm_result["t_stat_hac"]):
            placebo_t_stats.append(perm_result["t_stat_hac"])
            placebo_effects_block.append(perm_result["theta"])

    if len(placebo_t_stats) >= 10:
        p_mean = float(np.mean(placebo_t_stats))
        p_std = float(np.std(placebo_t_stats))
        z = (dml_t_stat - p_mean) / p_std if p_std > 0 else np.inf
        # 使用加一校正，因此下限为 1 / (n + 1)；n 统计返回有限 t 值的抽样次数，而不是请求的抽样次数。这不是错误发现率。
        block_p = empirical_permutation_p(np.asarray(placebo_t_stats), dml_t_stat)
    else:
        p_mean = p_std = z = block_p = float("nan")

    block_sweep_rows.append(
        {
            "block_size": block_size,
            "n_successful": len(placebo_t_stats),
            "block_days": block_size / BARS_PER_DAY,
            "placebo_t_mean": p_mean,
            "placebo_t_std": p_std,
            "placebo_effect_std": float(np.std(placebo_effects_block))
            if placebo_effects_block
            else float("nan"),
            "z_score": z,
            "permutation_p": block_p,
        }
    )

block_sweep_df = pd.DataFrame(block_sweep_rows).set_index("block_size")
print("\nBlock-permutation sweep:")
display(block_sweep_df)

# 从 7 天区块（21 根 K 线）对应的行中读取核心数值
headline = block_sweep_df.loc[BLOCK_SIZE_HEADLINE]
placebo_t_mean = headline["placebo_t_mean"]
placebo_t_std = headline["placebo_t_std"]
z_score = headline["z_score"]
permutation_p = headline["permutation_p"]

print(
    f"\nHeadline block size: {BLOCK_SIZE_HEADLINE} bars "
    f"({BLOCK_SIZE_HEADLINE / BARS_PER_DAY:.0f}d of one symbol's bars). "
    f"observed t={dml_t_stat:.2f} against a placebo t distribution centred at "
    f"{placebo_t_mean:.2f} with spread {placebo_t_std:.2f}: "
    f"z={z_score:.2f}, permutation p={permutation_p:.4f} "
    f"(floor {1 / (headline['n_successful'] + 1):.4f})"
)
print(
    "  Placebo effects are on a different scale from the observed one: their spread is "
    f"{headline['placebo_effect_std']:.6f} against a Driscoll-Kraay standard error of "
    f"{dml_se_hac:.6f}, which is why the comparison is made on t-statistics."
)

# %% [markdown]
# <a id="10-visualization"></a>
#
# ## 10. 可视化

# %%
# 去混杂散点图：原始关系与 DML 调整后的关系
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Raw: Premium Index vs Forward Return", "Residualized (DML)"),
)

plot_rng = np.random.default_rng(SEED)
sample_idx = plot_rng.choice(len(T), size=min(2000, len(T)), replace=False)
fig.add_trace(
    go.Scatter(
        x=T[sample_idx],
        y=Y[sample_idx],
        mode="markers",
        marker=dict(size=3, opacity=0.3, color=COLORS["blue"]),
        name="Raw",
    ),
    row=1,
    col=1,
)

valid_res = ~np.isnan(Y_res) & ~np.isnan(T_res) & (Y_res != 0) & (T_res != 0)
if valid_res.sum() > 100:
    sample_res_idx = plot_rng.choice(
        np.where(valid_res)[0], size=min(2000, valid_res.sum()), replace=False
    )
    fig.add_trace(
        go.Scatter(
            x=T_res[sample_res_idx],
            y=Y_res[sample_res_idx],
            mode="markers",
            marker=dict(size=3, opacity=0.3, color=COLORS["amber"]),
            name="Residualized",
        ),
        row=1,
        col=2,
    )

# %%
# 叠加回归线，展示朴素估计与 DML 的斜率
x_range = np.linspace(T.min(), T.max(), 100)
fig.add_trace(
    go.Scatter(
        x=x_range,
        y=naive_effect * x_range,
        mode="lines",
        line=dict(color=COLORS["negative"], width=2),
        name="Naive slope",
    ),
    row=1,
    col=1,
)

if valid_res.sum() > 100:
    x_range_res = np.linspace(T_res[valid_res].min(), T_res[valid_res].max(), 100)
    fig.add_trace(
        go.Scatter(
            x=x_range_res,
            y=dml_effect * x_range_res,
            mode="lines",
            line=dict(color=COLORS["negative"], width=2),
            name="DML slope",
        ),
        row=1,
        col=2,
    )

fig.update_xaxes(title_text="Premium z-score (treatment)", row=1, col=1)
fig.update_yaxes(title_text="Forward 8h return", row=1, col=1)
fig.update_xaxes(title_text="Residualized premium (T_res)", row=1, col=2)
fig.update_yaxes(title_text="Residualized return (Y_res)", row=1, col=2)
fig.update_layout(
    height=440,
    title_text="Premium against forward return, raw and after residualization",
    margin=dict(t=90, b=70, l=70, r=40),
    # 每个面板恰好包含一组点云和一条拟合线，坐标轴标题已标明两者，因此图例只会重复显示两个颜色相同的斜率项。
    showlegend=False,
)
# 子图标题默认字号为 16pt，比上方的整图标题更大。
fig.update_annotations(font_size=12)
show_plotly_with_alt(
    fig,
    "Two scatter panels. The left plots a sample of the raw premium z-scores against the "
    "forward 8-hour return; the right plots the residualized treatment against the "
    "residualized outcome on the cross-fitted rows, after the confounders are partialled "
    "out. Each panel carries one straight fitted line through the origin, the naive slope "
    "on the left and the DML slope on the right, and both lines are close to flat against "
    "point clouds that span the full height of their panels.",
)

# %%
# 比较各市场状态；NaN 子组会被省略，而不会画成数值为零的柱形。
regime_bars = [
    (label, effect, se, colour)
    for label, effect, se, colour in (
        ("Low Vol", effect_low, se_low_hac, COLORS["blue"]),
        ("High Vol", effect_high, se_high_hac, COLORS["amber"]),
        ("Overall", dml_effect, dml_se_hac, COLORS["neutral"]),
    )
    if np.isfinite(effect) and np.isfinite(se)
]

bar_labels, bar_effects, bar_ses, bar_colours = (list(column) for column in zip(*regime_bars))

fig2 = go.Figure()
fig2.add_trace(
    go.Bar(
        x=bar_labels,
        y=bar_effects,
        error_y=dict(type="data", array=[1.96 * se for se in bar_ses]),
        marker_color=bar_colours,
    )
)
fig2.update_layout(
    title="Adjusted premium effect by volatility regime",
    xaxis_title="Volatility regime",
    yaxis_title="Causal effect (unit return per unit premium-index)",
    height=440,
    margin=dict(t=90, b=60, l=80, r=40),
)
show_plotly_with_alt(
    fig2,
    f"Bar chart of the adjusted premium effect for {', '.join(bar_labels)}, each with a "
    "95 percent error bar. The bars are small relative to their error bars, and every "
    "error bar spans zero.",
)

# %% [markdown]
# 这里不展示两个市场状态估计值的比率。两者相对于各自的标准误都很小，因此相除时，分子和分母的符号都没有被数据确定；比率会随之变化，却不能提供信息。交互模型回答的是同一个问题，并直接给出相应标准误。

# %%
# 为主要结论计算量化摘要
se_inflation_naive = se_naive_hac / se_naive_iid
se_inflation_dml = dml_se_hac / dml_se_iid
print(f"Driscoll-Kraay over iid SE, naive: {se_inflation_naive:.1f}x, DML: {se_inflation_dml:.1f}x")
print(f"Confounding bias (naive vs DML): {bias_pct:+.1f}%")
print(f"Regime interaction (high minus low): {effect_diff_reported:+.6f} (t={t_diff:.2f})")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **处理变量背后存在作用机制。**溢价大幅偏离会通过资金费率抬高永续合约多头的持仓成本，因此有理由预期溢价会收敛；这也间接构成了预期收益率会发生变化的理由。`02_dowhy_causal_graph` 估计的是前一种关系；本 notebook 研究的是后一种关系。
#
# 2. **标准误比估计量本身更能决定估计结果可以支持什么结论。**上方打印的膨胀比率是 IID 标准误相对于 Driscoll-Kraay 标准误的大小；后者将每根 8 小时 K 线视为一个时期，而不是 19 个时期。效应必须超出由此得到的区间，结论才站得住脚。
#
# 3. **比较市场状态差异需要一个模型，而不是两个。**将两个子组方差相加，等于假设两项估计是相互独立的抽样结果；但同一市场中的不相交子样本并不独立。此外，仅在各自活跃片段上拟合的子组没有连续时间网格可供标准误计数。去混杂后的全样本交互模型避开了这两个问题，只需对每根 K 线进行一次拟合，就能同时得到差异及其标准误。
#
# 4. **区块置换只有沿时间划分区块才是真正的区块置换。**在这个面板上，直接调用 `block_permute` 会在同一根 K 线内打乱数据。这里比较一天、七天和十四天的区块，正是因为这些区块现在确实彼此不同，结果才值得解读。
#
# 5. **只有将安慰剂和估计结果放在共同尺度上，二者才可比较。**置换处理变量也会使其脱离控制变量的解释，因此安慰剂估计量的分母远大于被检验估计量的分母。比较 t 统计量会按照各自标准误定义的尺度进行比较；比较效应大小则是在比较两个不同的估计量，并把两者差异误当作证据。
#
# **下一步**：[`05_momentum_causal_trading`](05_momentum_causal_trading.ipynb) 将市场状态条件效应转换为仓位规模。

# %% [markdown]
# <a id="11-summary"></a>
#
# ## 11. 总结

# %%
# 汇总结果表
summary_rows = [
    ("Naive OLS", naive_effect, se_naive_hac, t_stat_naive, "n/a"),
    ("DML (overall)", dml_effect, dml_se_hac, dml_t_stat, f"{bias_pct:+.1f}%"),
    ("DML (low vol)", effect_low, se_low_hac, t_low, "n/a"),
    ("DML (high vol)", effect_high, se_high_hac, t_high, "n/a"),
]

summary_df = pl.DataFrame(
    {
        "Estimator": [r[0] for r in summary_rows],
        "Effect": [r[1] for r in summary_rows],
        "SE (Driscoll-Kraay)": [r[2] for r in summary_rows],
        "t-stat": [r[3] for r in summary_rows],
        "Bias vs DML": [r[4] for r in summary_rows],
    }
)
summary_df

# %%
# 反驳检验与市场状态差异
refutation_str = (
    f"observed t={dml_t_stat:.2f}, z={z_score:.2f} on the placebo t distribution, "
    f"permutation p={permutation_p:.4f}"
    if np.isfinite(z_score)
    else "insufficient successful permutations"
)
print(f"Regime difference: {effect_diff_reported:.4f} (t={t_diff:.2f}, {diff_source})")
print(f"Block permutation refutation: {refutation_str}")

# %% [markdown]
# **表格解读。**“Bias vs DML”列表示未调整斜率与调整后斜率相差多少，以调整后估计值的比例表示；它衡量六个控制变量解释了多少差异，而不表示剩余估计中有多少是因果效应。各市场状态对应的行以及其下方的交互项回答了平静和高波动市场中的效应是否不同；交互项的标准误考虑了这两行来自同一个市场。
#
# 区块置换构造了用于比较该估计值的零假设分布。沿每个标的自身的 K 线在标的内部置换，会保留处理变量实际具有的持续性，从而使该分布更宽；若打乱时破坏了持续性，分布就会变窄，使估计值看起来比数据实际支持的程度更容易与安慰剂区分。这里使用 t 统计量的零假设分布，原因见第 9 节：置换后的处理变量不再被控制变量吸收，因此其残差方差（即第二阶段的分母）比观测处理变量的残差方差大一个数量级；原始安慰剂效应因此更小，这种差异只是计算结果，并非因果证据。
