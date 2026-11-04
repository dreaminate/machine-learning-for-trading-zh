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
# <a id="double-machine-learning-for-momentum-causal-effect"></a>
#
# # 使用双重机器学习估计动量因果效应
#
# **第 15 章：因果估计**
# **Docker 镜像**：`ml4t`
# **章节参考**：DML 理论和 ETF 因子应用见第 15.4 节。
#
# <a id="purpose"></a>
#
# ## 目的
# **双重机器学习**（DML）在 ETF 面板上估计动量信号对远期收益的影响，同时调整波动率和市场状态。估计结果是本 notebook 要讨论的两件事之一；另一件是面板数据会让所有依赖“邻近”概念的修正失效：除非另作说明，标准误、交叉验证折、置换区块和时间子集都按行计数；但在堆叠后的面板中，相邻行可能属于不同 ETF，而非同一 ETF 的相邻日期。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# - LO1：解释混杂因素对因子回归的影响，以及调整能够或不能恢复什么。
# - LO2：使用 EconML 针对连续处理变量拟合 DML 估计器。
# - LO3：比较未经调整和调整后的估计，并判断偏差方向。
# - LO4：构造按决策时点而非行计数的折、标准误和置换方式。
# - LO5：解读反驳检验，包括无法反驳任何内容的检验。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：第 8 章（ETF 动量特征）。
# - **后续内容**：第 16 章（策略模拟）、第 19 章（风险管理）。
# - **相关内容**：[`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)（图模型方法）、[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb)（市场状态效应）。
#
# <a id="methodological-notes"></a>
#
# ## 方法说明
# 遵循 Chernozhukov 等（2017）和 de Prado（2018）：
# - 基于面板决策时点构造 ml4t-diagnostics 中的 **WalkForwardCV**，并进行 purge 和 embargo。
# - 使用 **Driscoll-Kraay 标准误**，先按决策时点聚合，再应用 Newey-West 核。
# - 在实体内部进行**区块置换**，使安慰剂处理变量保留原有持续性。
#
# **预备条件**：DoWhy 工作流见 [`02_dowhy_causal_graph`](02_dowhy_causal_graph.ipynb)；此外，还需由特征流程构建的 ETF 建模数据集。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 本 notebook 中的定义 |
# |---|---|
# | 分析单位 | ETF 建模面板中的“ETF—日期”行 |
# | 处理变量 | `skip_recent_6_1`：6/1 动量因子（连续变量） |
# | 结果变量 | `fwd_ret_21d`：21 日远期收益率 |
# | 控制变量（EconML 中的 W） | `vol_21d`、`vol_126d`、`regime`、`yield_curve_slope`，均为处理前的历史变量 |
# | 效应修饰变量（X） | 本 notebook 中无，目标是常数 ATE。X 参数示例见 `04_dml_crypto_regime`。 |
# | 效应识别假设 | 给定四个控制变量后，选择仅依赖可观测变量；处理前信息充分 |
# | 主要失败模式 | 未观测混杂（情绪/宏观冲击）、干扰模型错设；交叉验证未按日期分组时发生面板时间泄漏 |
# | 估计目标 | 调整后，6/1 动量每增加一个单位对 21 日远期收益率产生的边际效应 |

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""动量因果效应的双重机器学习：估计动量对远期收益率的因果影响。"""

import warnings

import numpy as np
import pandas as pd
from ml4t.diagnostic.splitters import WalkForwardCV
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

from case_studies.utils.causal import (
    block_permute,
    empirical_permutation_p,
    manual_dml_timeseries,
)
from utils.modeling import load_modeling_dataset
from utils.reproducibility import set_global_seeds

# 每次拟合干扰模型时，scikit-learn 都会重复提示：模型使用带特征名的数据框拟合，却用裸数组进行预测；这是 EconML 内部的处理方式。收敛和数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 使用 statsmodels 计算 HAC 标准误
import statsmodels.api as sm
from econml.dml import LinearDML
from statsmodels.regression.linear_model import OLS

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置

# %% tags=["parameters"]
# 配置项——读者可以修改
CASE_STUDY_ID = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
MAX_SYMBOLS = 0
CV_FOLDS = 5
MAX_SAMPLES = 50000  # 数据集过大时按时间子采样
SEED = 42

# WalkForwardCV 交叉验证参数
FORWARD_HORIZON = 21  # 21 日远期收益率
LABEL_HORIZON = FORWARD_HORIZON  # purge 重叠样本
EMBARGO_PCT = 0.01  # 测试集之后的 1% embargo

# 反驳检验参数
N_PLACEBO_PERMUTATIONS = 100
BLOCK_SIZE = 21  # 置换区块大小（与远期预测期限相同）

# %%
set_global_seeds(SEED)
print(f"Seed: {SEED}")

# %% [markdown]
# <a id="1-load-etf-features-from-modeling-pipeline"></a>
#
# ## 1. 从建模流程加载 ETF 特征
#
# 使用 `load_modeling_dataset()` 加载预计算特征（第 8 章）、时间特征（第 9 章）和标签；这些数据已经完成连接，可直接用于分析。
# 仅使用真实数据，不提供合成数据回退。如果建模数据集缺失，notebook 会明确报错，而非悄然切换到会生成相似结果的合成替代数据。

# %%
# 若加载失败则直接报错，不回退到合成数据。
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)

treatment_col = "skip_recent_6_1"
outcome_col = mds.label_col
confounder_cols = ["vol_21d", "vol_126d", "regime", "yield_curve_slope"]
entity_col = mds.entity_cols[0]

available = set(mds.dataset.columns)
missing = [c for c in [treatment_col, outcome_col] + confounder_cols if c not in available]
if missing:
    raise RuntimeError(
        f"Required columns missing from modeling dataset "
        f"{CASE_STUDY_ID}/{PRIMARY_LABEL}: {missing}. "
        f"Available features: {mds.feature_names[:20]}... "
        f"Set ML4T_DATA_PATH and rebuild the Ch8 features pipeline for case "
        f"study '{CASE_STUDY_ID}'."
    )

# 转换为 pandas 格式供 sklearn/EconML 使用，并按日期排序
analysis_cols = [mds.date_col] + mds.entity_cols + [treatment_col, outcome_col] + confounder_cols
df = (
    mds.dataset.select([c for c in analysis_cols if c in available])
    .drop_nulls()
    .sort(mds.date_col)
    .to_pandas()
)
# 数据过大时按时间取子样本：选择最近 N 个唯一日期，避免从横截面中间截断。`df.iloc[-MAX_SAMPLES:]` 会在堆叠面板上按行截取，使最后一个日期的横截面残缺。
if len(df) > MAX_SAMPLES:
    rows_per_date = df.groupby(mds.date_col).size().median()
    n_dates = int(np.ceil(MAX_SAMPLES / max(rows_per_date, 1)))
    keep_dates = df[mds.date_col].drop_duplicates().iloc[-n_dates:]
    df = df[df[mds.date_col].isin(keep_dates)].reset_index(drop=True)
    print(f"Taking most recent {n_dates} dates ({len(df):,} rows) from {len(keep_dates):,} dates")

print(f"Analysis data: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"Date range: {df[mds.date_col].min()} to {df[mds.date_col].max()}")
print(f"Treatment: {treatment_col}, Outcome: {outcome_col}")

# %% [markdown]
# <a id="the-panel-keys-and-why-everything-below-needs-them"></a>
#
# ### 面板键，以及下方分析为何都需要它们
#
# 每行对应一个 ETF 和一个日期；数据框按日期排序，因此相邻行通常是同一天的不同 ETF，而非同一 ETF 的相邻日期。本 notebook 中所有涉及“邻近”的修正——标准误、交叉验证折、置换区块和时间子集——都必须按决策时点而非行计数。若在此数据框中按行计数，实际取到的可能只是一天横截面的一部分，却被误称为三周。
#
# 下方两个数组保存了这些信息，上述四个需要时序结构的环节都会使用它们。

# %%
decision_times = df[mds.date_col].to_numpy()
entities = df[entity_col].to_numpy()

unique_dates = np.sort(pd.unique(decision_times))
date_position = pd.Series(np.arange(len(unique_dates)), index=unique_dates)
row_date_position = date_position.reindex(decision_times).to_numpy()

print(
    f"{len(df):,} rows over {len(unique_dates):,} decision times "
    f"and {df[entity_col].nunique()} entities "
    f"({len(df) / len(unique_dates):.0f} rows per decision time)"
)


def panel_folds(n_splits):
    """先按决策时点构造 walk-forward 折，再扩展为面板行。

    WalkForwardCV 根据传入序列中的位置计算 `label_horizon` 和 embargo。若传入面板的行号，就会只 purge 一个日期的一部分；若传入排序后的唯一日期，则会准确 purge 远期收益率实际覆盖的 21 个交易日。随后根据成员关系映射回行索引，因此折边界不会切开横截面。
    """
    splitter = WalkForwardCV(
        n_splits=n_splits,
        label_horizon=LABEL_HORIZON,
        embargo_pct=EMBARGO_PCT,
        expanding=True,
    )
    folds = []
    for train_dates, test_dates in splitter.split(np.arange(len(unique_dates)).reshape(-1, 1)):
        folds.append(
            (
                np.flatnonzero(np.isin(row_date_position, train_dates)),
                np.flatnonzero(np.isin(row_date_position, test_dates)),
            )
        )
    return folds


# %% [markdown]
# <a id="2-the-unadjusted-slope"></a>
#
# ## 2. 未调整斜率
#
# 对远期收益率仅使用动量进行 OLS 回归，不加入其他变量。它是解读调整后估计值的参照，并且按构造就存在混杂：波动率和收益率曲线状态都会影响动量信号及远期收益率，因此回归斜率包含它们的贡献以及动量自身的贡献。混杂会将斜率推向哪个方向，是下方比较要回答的实证问题。

# %% [markdown]
# <a id="which-robust-standard-error-a-panel-takes"></a>
#
# ### 面板数据应使用哪种稳健标准误
#
# 相互重叠的 21 日收益率使同一 ETF 的相邻观测相关；常见做法是使用带宽设为标签期限的 Newey-West 标准误。但对当前面板而言，这会将修正应用于错误的轴。`cov_type="HAC"` 会沿行方向应用核函数，而这里 21 行只有一个日横截面的五分之一，因此该修正会把同一天的不同 ETF 当作连续日期。
#
# **Driscoll-Kraay** 标准误适用于面板数据。它会先按决策时点聚合回归得分，再对该时间序列应用 Newey-West 核，因此既能稳健处理收益重叠导致的序列相关，也能处理 ETF 在某一天共同受到的影响。statsmodels 通过传入 `time` 参数并设置 `cov_type="hac-groupsum"` 实现该方法；`case_studies/utils/causal.py` 中所有案例研究也使用相同调用方式。

# %%
y = df[outcome_col].values
X_with_const = sm.add_constant(df[[treatment_col]])

ols_iid = OLS(y, X_with_const).fit()
naive_estimate = float(ols_iid.params.iloc[1])
se_iid = float(ols_iid.bse.iloc[1])

# Driscoll-Kraay 的核沿决策时点计算，带宽取标签期限，因为 21 日前瞻收益在每 21 天中有 20 天重叠。
HAC_LAGS = FORWARD_HORIZON
time_codes = pd.factorize(decision_times, sort=False)[0]
ols_dk = ols_iid.get_robustcov_results(
    cov_type="hac-groupsum",
    time=time_codes,
    maxlags=HAC_LAGS,
    use_correction="hac",
    df_correction=False,
)
se_hac = float(np.sqrt(np.asarray(ols_dk.cov_params())[1, 1]))
t_stat_hac = naive_estimate / se_hac

naive_ci = (naive_estimate - 1.96 * se_hac, naive_estimate + 1.96 * se_hac)

print("=" * 60)
print("NAIVE ESTIMATE (ignoring confounders)")
print("=" * 60)
print(f"Coefficient: {naive_estimate:.6f}")
print(f"Standard Error (IID): {se_iid:.6f}")
print(f"Standard Error (Driscoll-Kraay): {se_hac:.6f}")
print(f"SE Inflation (DK/IID): {se_hac / se_iid:.2f}x")
print(f"95% CI (Driscoll-Kraay): [{naive_ci[0]:.6f}, {naive_ci[1]:.6f}]")
print(f"t-statistic (Driscoll-Kraay): {t_stat_hac:.2f}")

# %% [markdown]
# <a id="3-double-machine-learning-estimate-under-observed-confounder-adjustment"></a>
#
# ## 3. 调整可观测混杂后的双重机器学习估计
#
# DML 使用三步正交化流程：
#
# 1. **根据混杂因素预测结果变量**：$\hat{Y} = g(X)$ → 残差 $\tilde{Y} = Y - \hat{Y}$。
# 2. **根据混杂因素预测处理变量**：$\hat{T} = m(X)$ → 残差 $\tilde{T} = T - \hat{T}$。
# 3. **用残差处理变量回归残差结果变量**：$\tilde{Y} \sim \theta \tilde{T}$。
#
# 系数 $\theta$ 是处理效应的*正交化*估计，前提是指定的控制变量能够捕捉相关的处理前混杂变异。DML 可降低结果模型和处理模型误差的影响，但本身无法解决未观测混杂、同时性、干扰或不当控制偏差。
#
# 折由 `WalkForwardCV` 生成，而非使用 `KFold` 或 `TimeSeriesSplit`，因为对远期标签进行交叉拟合需要两项它们都不具备的机制。**Purging** 会剔除 21 日标签窗口与测试窗口重叠的训练行；**Embargo** 则在测试窗口之后留出间隔，避免自相关延伸至下一训练集（Chernozhukov 等，2017；de Prado，2018）。

# %% [markdown]
# 混杂因素应传入 EconML 的 `W` 参数，该参数接收用于残差化的控制变量。`X` 参数则用于效应修饰变量，即处理效应允许沿其变化的变量。若将普通混杂因素放入 `X`，仍会得到单个 ATE，代码不会明显出错；但这会养成错误习惯。在 `04_dml_crypto_regime` 中，这两个参数接收不同变量，二者的区别会决定模型实际估计什么。

# %%
Y = df[outcome_col].to_numpy()
T = df[treatment_col].to_numpy()
W = df[confounder_cols].to_numpy()  # 用于残差化的控制变量

# 按决策时点构造 walk-forward 折，再扩展为面板行（见上方 `panel_folds`）。
cv = panel_folds(CV_FOLDS)
print(
    f"Using WalkForwardCV over decision times (label_horizon={LABEL_HORIZON} trading days, "
    f"embargo={EMBARGO_PCT:.1%})"
)
for i, (train_idx, test_idx) in enumerate(cv):
    print(f"  fold {i}: train {len(train_idx):,} rows, test {len(test_idx):,} rows")

dml = LinearDML(
    model_y=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    model_t=GradientBoostingRegressor(n_estimators=50, max_depth=3, random_state=SEED),
    cv=cv,
    random_state=SEED,
)

dml.fit(Y, T, W=W)

dml_estimate = float(dml.ate())
dml_ci_lower, dml_ci_upper = (float(v) for v in dml.ate_interval(alpha=0.05))
bias = naive_estimate - dml_estimate
bias_pct = 100 * bias / abs(dml_estimate) if dml_estimate != 0 else float("inf")

# %%
print("\n" + "=" * 60)
print("DOUBLE ML ESTIMATE (controlling for confounders)")
print("=" * 60)
print(f"Average Treatment Effect: {dml_estimate:.6f}")
if not np.isnan(dml_ci_lower):
    print(f"95% CI: [{dml_ci_lower:.6f}, {dml_ci_upper:.6f}]")
else:
    print(
        "95% CI: unavailable (EconML inference returned NaN - "
        "likely numerically degenerate first-stage residualization)"
    )

print("\n" + "=" * 60)
print("COMPARISON: Naive vs DML")
print("=" * 60)
print(f"Naive estimate: {naive_estimate:.6f}")
print(f"DML estimate:   {dml_estimate:.6f}")
print(f"Bias (Naive - DML): {bias:.6f}")
print(f"Bias percentage: {bias_pct:.1f}%")

if abs(naive_estimate) > abs(dml_estimate):
    print("\n-> The adjusted effect is smaller: the controls were inflating the raw slope")
else:
    print("\n-> The adjusted effect is larger: the controls were masking part of the slope")

# %% [markdown]
# **解读**：朴素 OLS 估计同时捕捉了动量的因果效应，以及共同混杂因素（波动率、市场状态）引入的伪相关。DML 会先分别对处理变量和结果变量进行混杂调整，再估计最终系数，以消除这些混杂影响。
#
# 偏差方向能够揭示混杂结构。若朴素估计的绝对值小于 DML 估计，说明混杂因素*掩盖*了真实效应——例如，高波动率会同时降低动量和收益率。若朴素估计较大，则混杂因素会*夸大*表面上的预测能力。
#
# **这会如何影响下游操作**：根据原始斜率决定仓位时，会将混杂因素对斜率的贡献一并继承。若未对波动率和市场状态分别对冲，应使用调整后估计值确定仓位；两者的差异则表示原始斜率中包含了多少混杂影响。

# %% [markdown]
# <a id="4-the-same-estimate-assembled-by-hand"></a>
#
# ## 4. 手动实现同一估计
#
# `case_studies/utils/causal.py` 中的 `manual_dml_timeseries` 会显式运行上述三个步骤：在带 embargo 的 walk-forward 折上交叉拟合两个干扰模型，计算残差，再以其中一个残差回归另一个。传入 `groups` 后，它会按决策时点构造各折并报告 Driscoll-Kraay 标准误；若不传入，则会按行处理两项操作。

# %%
# 使用共用的手动 DML 实现
dml_result = manual_dml_timeseries(
    df[outcome_col].values,
    df[treatment_col].values,
    df[confounder_cols].values,
    n_folds=CV_FOLDS,
    embargo=LABEL_HORIZON,
    groups=decision_times,
    horizon=FORWARD_HORIZON,
)

manual_ate = dml_result["theta"]
manual_se_iid = dml_result["se_iid"]
manual_se_hac = dml_result["se_hac"]
manual_t_hac = dml_result["t_stat_hac"]
manual_ci = (manual_ate - 1.96 * manual_se_hac, manual_ate + 1.96 * manual_se_hac)

print("\n" + "=" * 60)
print("MANUAL DML WITH WALK-FORWARD CV + EMBARGO")
print("=" * 60)
print(f"ATE estimate: {manual_ate:.6f}")
print(f"Standard Error (IID): {manual_se_iid:.6f}")
print(f"Standard Error (HAC): {manual_se_hac:.6f}")
print(f"SE Inflation (HAC/IID): {manual_se_hac / manual_se_iid:.2f}x")
print(f"95% CI (HAC): [{manual_ci[0]:.6f}, {manual_ci[1]:.6f}]")
print(f"t-statistic (Driscoll-Kraay): {manual_t_hac:.2f}")

# %% [markdown]
# <a id="5-refutation-tests"></a>
#
# ## 5. 反驳检验
#
# **因果有效性的重要检查**：使用反驳检验验证 DML 估计。
#
# 1. **时间安慰剂**：用未来的 T 回归 Y（若不存在反向因果，系数应接近 0）。
# 2. **区块置换**：按区块打乱处理变量，以保留自相关性。
# 3. **子集稳定性**：检查效应在不同时间子集上是否稳定。

# %%
print("\n" + "=" * 60)
print("REFUTATION TESTS")
print("=" * 60)

# 在各标的内部向前移位；按行移位会在边界处混合不同 ETF。
print("\n1. TEMPORAL PLACEBO TEST (lead of treatment)")
df_placebo = df.sort_values([entity_col, mds.date_col]).copy()
df_placebo["treatment_lead"] = df_placebo.groupby(entity_col)[treatment_col].shift(-FORWARD_HORIZON)
# 拟合前恢复按日期排序。移位操作需要将行排为实体优先；而交叉验证折要求同一决策时点的所有行相邻。`manual_dml_timeseries` 会拒绝未排序或不连续的分组，而不会悄然将同一天切分到两个折中。
df_placebo = (
    df_placebo.dropna(subset=["treatment_lead", outcome_col])
    .sort_values(mds.date_col, kind="stable")
    .reset_index(drop=True)
)

if len(df_placebo) > 100:
    placebo_result = manual_dml_timeseries(
        df_placebo[outcome_col].values,
        df_placebo["treatment_lead"].values,
        df_placebo[confounder_cols].values,
        n_folds=CV_FOLDS,
        embargo=LABEL_HORIZON,
        groups=df_placebo[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )
    placebo_effect = placebo_result["theta"]

    print(f"   Lead treatment effect (DML): {placebo_effect:.6f}")
    print(f"   Original DML effect:         {manual_ate:.6f}")
    print(f"   Ratio |lead / original|:     {abs(placebo_effect) / abs(manual_ate):.3f}")
else:
    placebo_effect = None
    print("   Insufficient data for placebo test")

# %% [markdown]
# **解读时间安慰剂。** 此处的检验结果比率接近 1，但这并不意味着存在反向因果。处理变量是一个 21 个交易日内变化很小的动量信号，因此按预测期限平移后的安慰剂变量几乎与真实处理变量相同，会产生相似效应。对如此持续的处理变量而言，这种信号平移安慰剂无法反驳任何内容。
#
# 下方的区块置换检验能够进行反驳，因为它在保留处理变量自身持续性的同时，打破处理与结果之间的对齐关系——但前提是区块按时间构造。

# %% [markdown]
# <a id="blocks-along-time-not-along-rows"></a>
#
# ### 按时间构造区块，而非按行
#
# 若向 `block_permute` 传入普通数组，`BLOCK_SIZE` 就会按照数组位置计数。在此面板中，这约为一个日横截面的五分之一，因此所谓的“区块”只包含同一天的少数 ETF。打乱这些区块会破坏检验原本要保留的序列相关性。`block_permute` 自身的文档字符串也提醒，独立同分布的打乱会让安慰剂检验过于容易通过。
#
# 传入 `groups` 和 `units` 后，置换会在每只 ETF 内部进行；此时 `BLOCK_SIZE` 按该 ETF 自身有序的交易日计数，一个区块对应参数所指的三周。
#
# 每项安慰剂检验都会运行待检验的估计器，并保持折数和 embargo 一致。若将基于三个折拟合的安慰剂与基于五个折的估计结果比较，实际比较的就是不同估计器和不同数量的交叉拟合行；零分布的中心反映的将是这些差异，而非无效应状态。观测统计量本身也会随这两种设置而变化。

# %%
# 检验 2：区块置换检验（使用共用的 block_permute）
print(f"\n2. BLOCK PERMUTATION TEST ({N_PLACEBO_PERMUTATIONS} permutations)")
placebo_effects = []
placebo_t_stats = []
permutation_failures = 0
T_original = df[treatment_col].values
rng = np.random.default_rng(SEED)

for i in range(N_PLACEBO_PERMUTATIONS):
    T_permuted = block_permute(
        T_original,
        BLOCK_SIZE,
        rng=rng,
        groups=decision_times,
        units=entities,
    )

    df_perm = df.copy()
    df_perm[treatment_col] = T_permuted

    try:
        perm_result = manual_dml_timeseries(
            df_perm[outcome_col].values,
            df_perm[treatment_col].values,
            df_perm[confounder_cols].values,
            n_folds=CV_FOLDS,  # 与原始估计使用相同设置；见上方 Markdown 说明
            embargo=LABEL_HORIZON,
            groups=decision_times,
            horizon=FORWARD_HORIZON,
        )
        if np.isfinite(perm_result["t_stat_hac"]):
            placebo_t_stats.append(perm_result["t_stat_hac"])
            placebo_effects.append(perm_result["theta"])
        else:
            permutation_failures += 1
    except Exception as exc:
        permutation_failures += 1
        print(f"   Permutation {i} failed: {type(exc).__name__}: {exc}")

PERMUTATION_MIN_SUCCESS = max(10, int(0.5 * N_PLACEBO_PERMUTATIONS))
print(f"   Permutations: {len(placebo_effects)} successful, {permutation_failures} failed")
if len(placebo_effects) < PERMUTATION_MIN_SUCCESS:
    raise RuntimeError(
        f"Block-permutation placebo: only {len(placebo_effects)} successful "
        f"runs (need ≥{PERMUTATION_MIN_SUCCESS}); refuter cannot be trusted."
    )

# %% [markdown]
# <a id="compared-on-t-statistics-not-on-effect-sizes"></a>
#
# ### 比较 t 统计量，而非效应大小
#
# 置换处理变量也会使其与控制变量脱离。第二阶段用残差化处理变量回归残差化结果变量，因此分母中会留下控制变量能够解释的部分；被置换的处理变量不再能由控制变量解释，其残差方差会更大。无论是否存在效应，安慰剂效应都会机械地小于观测效应。若直接比较原始效应值和其零分布，就会报告标准误并不支持的显著性。每次置换的 t 统计量都除以自身标准误，从而抵消尺度影响，只保留处理变量与结果变量之间的对齐关系。
#
# p 值表示安慰剂分布中至少与观测统计量同样极端的比例，并加入 plus-one 修正，因为观测统计量本身也是该分布可能产生的一个样本。若没有修正，某次运行中若所有安慰剂统计量都未达到观测值，就会报告零；有限次置换无法证明概率为零。若有 n 次抽样，最小可报告值为 1/(n+1)，并会作为下限一并打印。它不是错误发现率；该数值此前曾被误称为错误发现率。
#
# **抵消尺度影响并不意味着什么。** 它只消除一种已知偏差，并不会让检验自动校准。在零假设下，置换标签必须具有可交换性，置换检验才有效；但持续性混杂因素能够预测处理变量，因此并不满足这一点。置换会同时破坏混杂关系和真实效应，所以即使原始估计本身有偏，它也可能远离自身的置换零分布，检验结果反映的只是这种距离。在 12 个真实效应恰为零且混杂因素具有持续 AR(1) 结构的合成面板上，使用 studentized 统计量的比较仍有 5 个在常见的 5% 水平拒绝零假设；原始效应比较则有 11 个。`10_case_study_insights` 汇总了这一测量。下方计数应视为与置换结果的比较，而非显著性水平。

# %%
if len(placebo_t_stats) > 10:
    placebo_mean = np.mean(placebo_t_stats)
    placebo_std = np.std(placebo_t_stats)
    z_score = (manual_t_hac - placebo_mean) / placebo_std if placebo_std > 0 else np.inf
    # plus-one 修正使得下方报告的最小值为 1 / (n + 1)；详见上方 Markdown 说明。
    permutation_p = empirical_permutation_p(np.asarray(placebo_t_stats), manual_t_hac)

    print(f"   Placebo t mean: {placebo_mean:.4f}")
    print(f"   Placebo t std:  {placebo_std:.4f}")
    print(f"   Observed t (Driscoll-Kraay): {manual_t_hac:.4f}")
    print(f"   Z-score vs placebo: {z_score:.2f}")
    print(
        f"   Permutation p-value: {permutation_p:.4f} (floor {1 / (len(placebo_t_stats) + 1):.4f})"
    )

    print(
        f"   Placebo draws at least as extreme: "
        f"{int(round(permutation_p * (len(placebo_t_stats) + 1))) - 1} of {len(placebo_t_stats)}"
    )
    print(
        f"   Placebo effect spread {np.std(placebo_effects):.6f} against a Driscoll-Kraay "
        f"standard error of {manual_se_hac:.6f}; the comparison above is on t-statistics, "
        f"which holds whatever the ratio of those two turns out to be"
    )
else:
    print("   Insufficient successful permutations")
    z_score = None
    permutation_p = None

# %% [markdown]
# **z-score 和 p 值可能给出不同结论，应以计数为准。** z-score 衡量观测 t 统计量距离安慰剂*均值*有多少个安慰剂标准差，因此对应的是以安慰剂均值为中心的正态分布。置换 p 值则统计安慰剂抽样中有多少个达到或超过观测统计量的幅度。当安慰剂分布的中心不接近零时，二者回答不同问题；只有计数是针对该检验实际构造的零假设给出的结论。解读 z-score 前，应先查看上方打印的计数及其旁边的均值和标准差。
#
# **该零分布并非以零为中心，值得关注，而不应掩盖。** 若置换真正实现了“无关联”，安慰剂统计量应围绕零分布。两种显而易见的解释经检查后都不成立：按标的去均值后安慰剂估计仍为正，按日期去均值也如此，因此这既不是保留了标的间成分，也不是保留了日期间成分所致。这里尚未确定真正原因。在此之前，应阅读计数统计量——它回答的是无论分布中心在哪里，置换处理变量达到观测统计量的频率；而 z-score 衡量的是与安慰剂均值之间的距离，单位为安慰剂标准差，它描述的分布机制尚未得到解释。

# %% [markdown]
# 两个子集的分界设在决策时点，而非行号处，因此都不会包含不完整的横截面。这与上方子采样保留完整日期的原因相同。

# %%
print("\n3. SUBSET STABILITY TEST (temporal halves)")
midpoint_date = unique_dates[len(unique_dates) // 2]
df_first_half = df[decision_times < midpoint_date]
df_second_half = df[decision_times >= midpoint_date]

if len(df_first_half) > 100 and len(df_second_half) > 100:
    result_first = manual_dml_timeseries(
        df_first_half[outcome_col].values,
        df_first_half[treatment_col].values,
        df_first_half[confounder_cols].values,
        n_folds=3,
        groups=df_first_half[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )
    result_second = manual_dml_timeseries(
        df_second_half[outcome_col].values,
        df_second_half[treatment_col].values,
        df_second_half[confounder_cols].values,
        n_folds=3,
        groups=df_second_half[mds.date_col].to_numpy(),
        horizon=FORWARD_HORIZON,
    )

    effect_first = result_first["theta"]
    se_first = result_first["se_hac"]
    effect_second = result_second["theta"]
    se_second = result_second["se_hac"]

    print(f"   First half effect:  {effect_first:.6f} (SE: {se_first:.6f})")
    print(f"   Second half effect: {effect_second:.6f} (SE: {se_second:.6f})")

    diff = abs(effect_first - effect_second)
    diff_se = np.sqrt(se_first**2 + se_second**2)
    diff_z = diff / diff_se if diff_se > 0 else 0

    print(f"   Difference: {diff:.6f} (z = {diff_z:.2f})")

    print(f"   First half: {len(df_first_half):,} rows before {midpoint_date}")
    print(f"   Second half: {len(df_second_half):,} rows from {midpoint_date}")
else:
    print("   Insufficient data for subset test")

# %% [markdown]
# <a id="6-nuisance-model-sensitivity"></a>
#
# ## 6. 干扰模型敏感性
#
# DML 结果取决于干扰模型的质量。下面比较不同的模型选择。

# %%
results = []

nuisance_models = [
    ("Linear", Ridge(alpha=1.0), Ridge(alpha=1.0)),
    (
        "GBM (shallow)",
        GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=SEED),
        GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=SEED),
    ),
    (
        "GBM (deep)",
        GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=SEED),
        GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=SEED),
    ),
]

cv_sensitivity = panel_folds(3)

for name, model_y, model_t in nuisance_models:
    dml_test = LinearDML(model_y=model_y, model_t=model_t, cv=cv_sensitivity, random_state=SEED)
    dml_test.fit(Y, T, W=W)
    ate = float(dml_test.ate())
    results.append({"Nuisance Model": name, "ATE Estimate": ate})

sensitivity_df = pd.DataFrame(results)
print("\n" + "=" * 60)
print("NUISANCE MODEL SENSITIVITY")
print("=" * 60)
print(sensitivity_df.to_string(index=False))
# 若不同设定的效应估计以零为中心对称分布，按绝对值计算的比率会报告 1.00x，看起来完全没有分散；但这是干扰模型选择会改变结论而非仅改变效应大小的唯一情形。有符号的范围能够显示这一点。
lo = float(sensitivity_df["ATE Estimate"].min())
hi = float(sensitivity_df["ATE Estimate"].max())
print(
    f"\nAcross {len(sensitivity_df)} nuisance specifications the estimate spans "
    f"{lo:.6f} to {hi:.6f}, a range of {hi - lo:.6f} in {outcome_col} units"
)
print(f"  Specifications agreeing in sign: {'all' if lo * hi > 0 else 'not all'}")

# %% [markdown]
# <a id="7-results-summary"></a>
#
# ## 7. 结果总结

# %%
print("\n" + "=" * 60)
print("CHAPTER 15 NOTEBOOK RESULTS: 03_econml_dml.py")
print("=" * 60)

results_summary = {
    "naive_estimate": naive_estimate,
    "naive_se_iid": se_iid,
    "naive_se_hac": se_hac,
    "naive_ci_lower": naive_ci[0],
    "naive_ci_upper": naive_ci[1],
    "manual_dml_estimate": manual_ate,
    "manual_dml_se_iid": manual_se_iid,
    "manual_dml_se_hac": manual_se_hac,
}

if dml_estimate is not None:
    results_summary["econml_dml_estimate"] = dml_estimate
    results_summary["econml_dml_ci_lower"] = dml_ci_lower
    results_summary["econml_dml_ci_upper"] = dml_ci_upper
    results_summary["bias_from_confounding"] = bias
    results_summary["bias_pct"] = bias_pct

if z_score is not None:
    results_summary["placebo_z_score"] = z_score
if permutation_p is not None:
    results_summary["permutation_p"] = permutation_p

for key, value in results_summary.items():
    if isinstance(value, float):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

# %% [markdown]
# <a id="key-methodological-points"></a>
#
# ## 关键方法选择
#
# <a id="the-four-choices-that-decide-whether-the-estimate-means-anything"></a>
#
# ### 决定估计是否有意义的四项选择
# 1. **带清除和隔离期的交叉拟合**，按决策时点而非按行拆分。清除会删除标签与测试窗口重叠的训练行；隔离期在测试窗口之后增加缓冲（Chernozhukov et al. 2017，de Prado 2018）。
# 2. **Driscoll-Kraay 标准误**，使序列相关校正沿时间维度进行，同一日期内的横截面依赖被吸收，而不被计作额外观测。
# 3. **实体内的分块置换**，使安慰剂分布基于保留了自身持续性的处理变量构建。
# 4. **干扰模型扫描**，因为点估计取决于第一阶段，不同规格之间的差异才如实体现该发现的宽度。

# %% [markdown]
# <a id="three-intervals-on-one-effect"></a>
#
# ### 同一效应的三种区间
#
# 本笔记本对同一数量给出三种不确定性描述，结果并不一致。EconML 的 `ate_interval` 将残差化观测视为独立抽样。手动 DML 路径报告 Driscoll-Kraay 标准误，它按决策时点汇总并吸收 ETF 在同一天共享的因素。置换检验则将估计与在每只 ETF 内打乱处理变量构建的零假设分布比较。
#
# 三者之间的差异不代表任何一个本身有缺陷。这是面板结构带来的代价：区间是否可靠取决于它对独立性的描述是否正确，而 52,000 个 ETF-日并非 52,000 个独立观测。

# %%
se_inflation = se_hac / se_iid

print("Quantitative Findings")
print("-" * 40)
print(f"SE inflation, Driscoll-Kraay over iid: {se_inflation:.2f}x")
if dml_estimate is not None:
    direction = "larger" if abs(naive_estimate) > abs(dml_estimate) else "smaller"
    print(
        f"Adjustment moves the slope by {abs(bias_pct):.1f}% - the unadjusted estimate is "
        f"{direction} in magnitude"
    )
    if not np.isnan(dml_ci_lower):
        print(
            f"EconML DML: {dml_estimate:.6f}, iid 95% CI "
            f"[{dml_ci_lower:.6f}, {dml_ci_upper:.6f}], width {dml_ci_upper - dml_ci_lower:.6f}"
        )
    else:
        print(f"EconML DML: {dml_estimate:.6f} (interval unavailable)")
print(
    f"Manual DML:  {manual_ate:.6f}, Driscoll-Kraay 95% CI "
    f"[{manual_ci[0]:.6f}, {manual_ci[1]:.6f}], width {manual_ci[1] - manual_ci[0]:.6f}"
)
print(
    f"Naive OLS:   {naive_estimate:.6f}, Driscoll-Kraay 95% CI [{naive_ci[0]:.6f}, {naive_ci[1]:.6f}]"
)
if z_score is not None:
    print(f"Placebo z-score (on t-statistics): {z_score:.2f}")
if permutation_p is not None:
    print(f"Permutation p-value: {permutation_p:.4f}")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **DML 是经调整的估计，并非免费午餐**。只有在所维持的假设成立时，正交化系数才能解释为因果效应：处理前控制变量充分、正值性成立、不存在干扰效应，以及所指定的 DAG 正确。
#
# 2. **稳健标准误必须匹配数据的维度。** 重叠的 21 日标签会使 iid 标准误过小；在堆叠面板上，普通 Newey-West 校正却沿错误的维度处理问题：它的滞后跨越了横截面。Driscoll-Kraay 先按决策时点汇总；上方打印的标准误膨胀幅度度量的正是这一差异。
#
# 3. **手动 DML 与 EconML 在概念上一致，数值上不同。** 点估计随干扰模型的灵活性变化，第 6 节的扫描展示变化幅度。Neyman 正交性提供的是关于干扰估计误差一阶敏感性的保证，而不是不同干扰模型选择所得结果相同。
#
# 4. **反驳检验必须按其名称所指的单位计数。** 只有区块沿每个实体自身的交易日排列，分块置换才会保留自相关。在展平的面板上，同一调用置换的却是某一天横截面的一部分，相当于该检验本来要避免的 iid 打乱。滚动前推折和按时间划分的两半也有相同要求。
#
# 5. **混杂偏差的符号是结果，不是规则。** 在这里，控制变量使动量斜率沿一个方向变化；在 `02_dowhy_causal_graph` 的加密资金费率溢价中，它们使斜率沿另一个方向变化。上方打印的比较说明这份数据上发生了什么；作出判定的是打印的数字，而不是这句话。
