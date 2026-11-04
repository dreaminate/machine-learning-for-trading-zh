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
# <a id="outcome-choice-and-causal-credibility-in-crypto-funding-premiums"></a>
#
# # 加密货币资金费率溢价的结果变量选择与因果可信度
#
# **第 15 章：使用机器学习进行因果估计**
# **Docker 镜像**：`ml4t`
# **章节参考**：结果变量选择见第 15.2 节，验证流程见第 15.3 节，双结果对照见第 15.4 节（表 15.2）。
#
# <a id="purpose"></a>
#
# ## 目的
# 一个处理变量、两个结果变量，对应的因果可信度却截然不同。处理变量是溢价*状态*，而非资金费率支付：永续合约价格高于现货价格两个标准差以上，这会形成资金压力和套利动机。两个结果变量分别是远期收益率（受所有加密市场驱动因素影响的广泛市场变量）和远期溢价回归（资金费率机制直接作用的对象）。使用同一估计器、同一调整变量集合和同一套验证检验，对二者会得出截然不同的结论。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本 notebook 后，你将能够：
# - LO1：在 DoWhy 中指定 DAG，并读出它识别的调整变量集合。
# - LO2：解释处理变量与结果变量之间的机制强弱如何限制结论可信度。
# - LO3：判断现有控制变量能否合理地阻断特定处理—结果配对所产生的后门路径。
# - LO4：解读 partial-R2 敏感性分析及其报告的稳健性值。
#
# <a id="cross-references"></a>
#
# ## 交叉引用
# - **前置内容**：`data/crypto/download.py` 中的加密货币溢价指数和永续合约 OHLCV 数据。
# - **后续内容**：[`04_dml_crypto_regime`](04_dml_crypto_regime.ipynb) 在相同数据上使用 DML 分析市场状态异质性。
# - **相关内容**：[`01_library_overview`](01_library_overview.ipynb) 介绍 DoWhy 在本章程序库中的定位。
#
# <a id="data-requirements"></a>
#
# ## 数据要求
# - 8 小时频率的加密货币溢价指数——通过 `load_crypto_premium(frequency="8h")` 加载。
# - 1 小时频率的加密货币永续期货 OHLCV——通过 `load_crypto_perps(frequency="1h")` 加载。
#
# 两者均由 `data/crypto/download.py` 生成。
#
# <a id="causal-design"></a>
#
# ## 因果设计
#
# | 结果变量 | 作用机制 | 主要验证检验 |
# |---|---|---|
# | 未来 24 小时收益率 | 间接的情绪和风险渠道 | 样本外稳定性、安慰剂日期偏移、收益率尺度和溢价回归尺度的负对照、partial-R2 敏感性分析 |
# | 未来 24 小时溢价 | 直接的套利压力渠道 | 样本外稳定性、安慰剂日期偏移、收益率尺度和溢价回归尺度的负对照、partial-R2 敏感性分析 |
#
# 计算得到的比较表位于 notebook 末尾。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 定义 |
# |---|---|
# | 分析单位 | 一个 BTC 的 8 小时 K 线 |
# | 处理变量 | `extreme_high_premium` = `premium_zscore > 2`（溢价状态的二元指示变量） |
# | 结果变量 | `fwd_return_24h`（3 根 K 线）和 `fwd_premium_change`（3 根 K 线） |
# | 控制变量 | `return_24h`、`volatility_24h`（均为回看变量，严格早于处理时点） |
# | 效应修饰变量 | 本 notebook 中无 |
# | 效应识别假设 | 给定指定 DAG 后，选择仅依赖可观测变量；不存在同期未观测原因 |
# | 主要失败模式 | 未观测混杂（情绪冲击）、不当控制变量、处理时点错误 |
# | 估计目标 | 进入极端高溢价状态的 ATE，而非溢价 z-score 每增加一个单位的边际效应 |
#
# **预备条件**：程序库背景见 [`01_library_overview`](01_library_overview.ipynb)。

# %% [markdown]
# <a id="the-crypto-funding-rate-mechanism"></a>
#
# ## 加密货币资金费率机制
#
# 在永续期货市场中：
# - **溢价** =（永续合约价格 - 现货价格）/ 现货价格。
# - **资金费率** = 为弥合价差而定期支付的费用。
# - **高溢价** $\rightarrow$ 多头向空头支付 $\rightarrow$ 多头平仓压力上升。
#
# **两个因果问题**：
# 1. 极端高溢价会导致未来**收益率**变化吗？这是方向交易者想要了解的问题。
# 2. 极端高溢价会导致溢价**回归**吗？套利者正是根据这一点采取行动。
#
# 两个问题使用同一处理变量，但从处理变量到结果变量之间涉及的因果路径不同。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置
#
# 此处按类别和模块屏蔽三条第三方警告。DoWhy 编译正则表达式和文档字符串时使用未转义反斜杠，Python 会在导入程序包时发出警告。解析因果图字符串的 pydot 会调用已被 pyparsing 重命名的方法。第三条来自 DoWhy 的 `robustness_value_func` 中一段不会触发的代码：在默认显著性水平下，它会与 `1 / f_critical` 比较，而按构造 `f_critical` 为零，因此比较对象是无穷大，条件永远不成立。收敛警告和其他所有数值警告仍会显示。

# %% [markdown]
# <a id="timing-protocol"></a>
#
# ## 时序约定
#
# 此处的因果有效性完全依赖下方的时间顺序：每个混杂因素都根据处理变量测量前收盘的 K 线计算，每个结果变量则根据其后开盘的 K 线计算。
#
# ```
# 时间：       t-168h         t-24h           t            t+24h
#              |               |              |              |
#              +-- premium_ma -+              |              |
#              +-- premium_std +              |              |
#                              +- return_24h -+              |
#                              +- volatility_24h -+          |
#                                              |              |
#                                    premium_zscore（处理变量）
#                                    extreme_high_premium（处理变量：z > 2）
#                                              |              |
#                                              +- fwd_return_24h --+
#                                              +- fwd_premium_change -+
#
# 要点：所有混杂因素都在处理决策时点之前计算。
# 结果变量严格取自处理时点之后。
# ```

# %%
"""加密货币溢价的因果推断：演示结果变量选择为何影响因果可信度。"""

import warnings
from datetime import datetime

import dowhy
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from dowhy import CausalModel
from IPython.display import Markdown, display
from scipy import stats

from data import load_crypto_perps, load_crypto_premium
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_with_alt

# 此处按类别和模块屏蔽三条第三方警告；详见上方说明。
warnings.filterwarnings("ignore", category=SyntaxWarning, module=".*dowhy")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydot")
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="divide by zero encountered in scalar divide",
    module=".*linear_sensitivity_analyzer",
)

# 兼容 networkx 3.x（d_separated 已移至 d_separation 下）
if not hasattr(nx.algorithms, "d_separated") and hasattr(
    nx.algorithms.d_separation, "is_d_separator"
):
    nx.algorithms.d_separated = nx.algorithms.d_separation.is_d_separator


# %% tags=["parameters"]
MAX_SYMBOLS = 0
START_DATE = "2019-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

print(f"DoWhy version: {dowhy.__version__}")

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置

# %%
# 配置项——读者可以修改
N_SAMPLES = 20000
EXTREME_THRESHOLD = 2.0  # Z-score 阈值
REFUTATION_SIMULATIONS = 50

# 后门调整变量集合只声明一次。下方两个 DAG 都包含指向处理变量和结果变量的相同两条边，因此二者识别出同一调整集合；本 notebook 中的所有估计器和诊断检验都仅对这两个变量进行条件化。
CONTROLS = ("return_24h", "volatility_24h")

# 训练/测试切分日期（按时间切分，而非随机切分）
TRAIN_END_DATE = "2023-06-30"

rng = np.random.default_rng(SEED)

# %% [markdown]
# <a id="1-load-and-prepare-data"></a>
#
# ## 1. 加载并准备数据

# %%
# 通过标准加载器加载溢价指数（8 小时频率）和 OHLCV（1 小时频率，重采样至 8 小时）
premium = load_crypto_premium(frequency="8h")
ohlcv_1h = load_crypto_perps(frequency="1h")

print(f"Premium data (8h): {premium.shape}")
print(f"OHLCV data (1h): {ohlcv_1h.shape}")

# %%
# 聚焦 BTC，以进行清晰的单资产分析
btc_prem = premium.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")

# 将 1 小时 OHLCV 重采样至 8 小时，以匹配溢价数据频率
btc_ohlcv_1h = ohlcv_1h.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp")
btc_ohlcv = (
    btc_ohlcv_1h.group_by_dynamic("timestamp", every="8h")
    .agg(
        pl.col("open").first(),
        pl.col("high").max(),
        pl.col("low").min(),
        pl.col("close").last(),
        pl.col("volume").sum(),
    )
    .sort("timestamp")
)

# 按 8 小时时间戳合并溢价与 OHLCV 数据
btc = btc_prem.join(
    btc_ohlcv.select(["timestamp", "close", "volume"]),
    on="timestamp",
    how="inner",
)

print(f"BTC data (8h): {btc.shape}")
print(f"Date range: {btc['timestamp'].min()} to {btc['timestamp'].max()}")

# %% [markdown]
# <a id="feature-engineering"></a>
#
# ### 特征工程
#
# 每个混杂变量都由处理变量测量之前已经收盘的 bar 构建；各滚动窗口上的 `shift(1)` 保证了这一时间顺序。按 8 小时频率，3 根 bar 跨越 24 小时，21 根 bar 跨越 7 天。
#
# 该单元格还构建两个负对照结果变量，使用在处理发生*之前* 48 小时结束的 24 小时窗口，因此处理不可能影响它们。两项主要结果的量纲各对应一个负对照：一个是收益率，一个是溢价变化，使每项估计都有按自身单位度量的对照。

# %%
# 步骤 1：基础特征
btc = btc.with_columns(
    pl.col("premium_index_close").alias("premium"),
    pl.col("close").pct_change().alias("return_8h"),
)

# 步骤 2：滚动特征（仅使用历史数据）
# 8 小时频率下：21 根 K 线 = 7 天，3 根 K 线 = 24 小时
btc = btc.with_columns(
    # 滚动统计量：7 天窗口（8 小时频率下为 21 根 K 线），整体滞后 1 根 K 线
    pl.col("premium").shift(1).rolling_mean(window_size=21).alias("premium_ma"),
    pl.col("premium").shift(1).rolling_std(window_size=21).alias("premium_std"),
    # 24 小时收益率与波动率：8 小时频率下为 3 根 K 线，整体滞后 1 根 K 线
    pl.col("return_8h").shift(1).rolling_sum(window_size=3).alias("return_24h"),
    pl.col("return_8h").shift(1).rolling_std(window_size=3).alias("volatility_24h"),
)

# 步骤 3：处理变量（在时点 t 测量）和结果变量（面向未来）
btc = btc.with_columns(
    # 时点 t 的溢价 z-score（处理变量）
    ((pl.col("premium") - pl.col("premium_ma")) / pl.col("premium_std")).alias("premium_zscore"),
    # 远期溢价变化：从 t 到 t+24 小时 = 3 根 K 线（结果变量 2：溢价回归）
    (pl.col("premium").shift(-3) - pl.col("premium")).alias("fwd_premium_change"),
    # 远期收益率：从 t 到 t+24 小时 = 3 根 K 线（结果变量 1：收益率）
    pl.col("close").pct_change(n=3).shift(-3).alias("fwd_return_24h"),
    # 负对照变量：每个结果变量各使用一项，尺度分别对应其结果变量
    pl.col("close").pct_change(n=3).shift(6).alias("past_return_48h"),
    (pl.col("premium").shift(6) - pl.col("premium").shift(9)).alias("past_premium_change_48h"),
)

# 步骤 4：构造二元处理变量
btc = btc.with_columns(
    (pl.col("premium_zscore") > EXTREME_THRESHOLD).cast(pl.Int32).alias("extreme_high_premium"),
)

# 删除 null 值
btc = btc.drop_nulls()

print(f"After feature engineering: {btc.shape}")

# %% [markdown]
# <a id="2-traintest-split"></a>
#
# ## 2. 训练/测试切分
#
# 使用时间切分，与第 15.2 节讨论的处理前时序原则保持一致。
#
# 结果变量是未来 24 小时收益率（按 8 小时频率为 3 根 K 线），因此切分点前最后 `HORIZON_BARS` 行所对应的结果会在*测试窗口内*实现。我们会 purge 这一边界区间，确保所有训练结果都在测试期开始前完全可观测。切分边界会转换为数据自身的时间戳类型，以避免时间精度或时区不匹配。

# %%
HORIZON_BARS = 3  # 8 小时频率下的 24 小时远期结果变量
PURGE_HOURS = 8 * HORIZON_BARS

train_end = datetime.fromisoformat(TRAIN_END_DATE)
train_end_lit = pl.lit(train_end).cast(btc["timestamp"].dtype)
purge_boundary_lit = pl.lit(train_end - pd.Timedelta(hours=PURGE_HOURS)).cast(
    btc["timestamp"].dtype
)

# 按时间切分并按预测期限 purge：训练样本的结果必须在测试期开始之前实现。
train_data = btc.filter(pl.col("timestamp") <= purge_boundary_lit)
test_data = btc.filter(pl.col("timestamp") > train_end_lit)

# 使用最近的观测值进行子采样，最多保留 N_SAMPLES 行（非随机抽样）
if len(test_data) > N_SAMPLES:
    test_data = test_data.tail(N_SAMPLES)

train_sample_size = min(len(train_data), N_SAMPLES)
train_data = train_data.tail(train_sample_size)

# 转换为 pandas 格式供 DoWhy 使用
df_train = train_data.to_pandas()
df_test = test_data.to_pandas()

print(
    f"Train: {len(df_train):,} obs (up to {TRAIN_END_DATE}), "
    f"extreme rate: {df_train['extreme_high_premium'].mean():.1%}"
)
print(
    f"Test:  {len(df_test):,} obs (after {TRAIN_END_DATE}), "
    f"extreme rate: {df_test['extreme_high_premium'].mean():.1%}"
)

# %% [markdown]
# <a id="3-descriptive-statistics-is-there-anything-to-explain"></a>
#
# ## 3. 描述性统计：是否存在需要解释的现象？
#
# 提出因果问题之前，首先必须存在关联。这里在训练集上用前瞻溢价变化对溢价 z-score 拟合 AR(1) 回归，以度量该关联；下方两个均值回归比例则统计两个方向的极端读数之后，有多少次在 24 小时内向均值回归。

# %%
slope, intercept, r, p, se = stats.linregress(
    df_train["premium_zscore"], df_train["fwd_premium_change"]
)

print("AR(1): premium_zscore -> fwd_premium_change (train)")
print(f"  Slope: {slope:.6f}, t={slope / se:.1f}, p={p:.2e}, R2={r**2:.3f}")

# 溢价回归率
extreme_high = df_train["premium_zscore"] > EXTREME_THRESHOLD
extreme_low = df_train["premium_zscore"] < -EXTREME_THRESHOLD

if extreme_high.sum() > 0:
    high_reverts = (df_train.loc[extreme_high, "fwd_premium_change"] < 0).mean()
    print(f"  Extreme HIGH -> drops in 24h: {high_reverts:.1%}")

if extreme_low.sum() > 0:
    low_reverts = (df_train.loc[extreme_low, "fwd_premium_change"] > 0).mean()
    print(f"  Extreme LOW  -> rises in 24h: {low_reverts:.1%}")

# %% [markdown]
# 关联确实存在，而且相当明显。后续分析要回答的是：它反映了溢价状态对随后结果的影响，还是同一组力量在两者中的共同体现；以及答案在多大程度上取决于所问的结果变量。

# %% [markdown]
# <a id="4-causal-graph-specification"></a>
#
# ## 4. 指定因果图
#
# 我们用 DAG 编码领域知识。处理变量 `extreme_high_premium` 是一个有方向的指标：溢价 z-score 高于阈值。采用有方向的处理变量，可以避免把极高与极低溢价合并后出现的相互抵消。
#
# ```
#     return_24h ---------> extreme_high_premium
#          |                        |
#          v                        v
#     volatility_24h -----> OUTCOME
# ```
#
# 两个混杂变量（近期收益和波动率）都会影响处理与结果，产生调整集必须阻断的后门路径。下方的敏感性分析将量化：还需要多强的*额外*未观测混杂，才会改变结论。

# %%
# 收益率结果变量的 DAG（混杂更多）
graph_returns = """
digraph {
    return_24h -> extreme_high_premium;
    return_24h -> fwd_return_24h;

    volatility_24h -> extreme_high_premium;
    volatility_24h -> fwd_return_24h;

    extreme_high_premium -> fwd_return_24h;
}
"""

# 溢价回归结果变量的 DAG（作用机制更直接）
graph_reversion = """
digraph {
    return_24h -> extreme_high_premium;
    return_24h -> fwd_premium_change;

    volatility_24h -> extreme_high_premium;
    volatility_24h -> fwd_premium_change;

    extreme_high_premium -> fwd_premium_change;
}
"""


# %% [markdown]
# 这里有意不为两个负对照结果指定 DAG。它们均早于处理，因此正确的图会省略从 `extreme_high_premium` 指向它们的任何边；DoWhy 的后门识别随后会因这一构造而返回零：图已经排除了该路径，并没有说明数据的情况。因此，第 9 节改用同一调整集上的 OLS 回归直接测量残余关联；这是安慰剂诊断，不是可识别的因果效应。

# %% [markdown]
# <a id="identifying-the-adjustment-set"></a>
#
# ### 识别调整集
#
# DoWhy 的 `identify_effect` 对我们的 DAG 应用后门准则，确定必须以哪些变量为条件才能阻断混杂路径。下方的估计目标会显示识别出的调整集。

# %%
# 使用收益率因果图演示效应识别
model_demo = CausalModel(
    data=df_train,
    treatment="extreme_high_premium",
    outcome="fwd_return_24h",
    graph=graph_returns,
)
estimand_demo = model_demo.identify_effect(proceed_when_unidentifiable=True)
print(estimand_demo)

# %% [markdown]
# 后门调整集由 `{return_24h, volatility_24h}` 构成；它们是处理与结果之间非因果路径上的已观测混杂变量。以这些变量为条件，可以阻断虚假关联，同时保留 `extreme_high_premium` $\rightarrow$ `outcome` 这条因果路径。两张图共用相同调整集，因为混杂结构一致，只有结果变量不同。

# %% [markdown]
# <a id="5-causal-analysis-helper-functions"></a>
#
# ## 5. 因果分析辅助函数
#
# 我们把分析流程分为三个可复用阶段：估计、反驳检验和敏感性分析。

# %% [markdown]
# <a id="fit-and-estimate"></a>
#
# ### 拟合与估计
#
# 构建 `CausalModel`，通过后门准则识别估计目标，并用线性回归估计平均处理效应（ATE）。

# %%
def fit_and_estimate(df, outcome_col, graph):
    """使用 DoWhy 后门准则识别并估计因果效应。

    返回 (estimate, estimand, model) 元组。
    """
    model = CausalModel(
        data=df,
        treatment="extreme_high_premium",
        outcome=outcome_col,
        graph=graph,
    )
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    estimate = model.estimate_effect(
        estimand,
        method_name="backdoor.linear_regression",
    )
    return estimate, estimand, model


# %% [markdown]
# <a id="hac-standard-errors"></a>
#
# ### HAC 标准误
#
# DoWhy 的 `linear_regression` 估计器报告 iid 标准误。对于 8 小时加密资产序列，滚动窗口混杂变量与重叠的前瞻结果都带有持续性，因此残差的自相关由数据构造产生。我们为每项 DoWhy 估计补充使用相同调整集、采用 Newey-West HAC 标准误的 OLS 回归，既保留 DoWhy 的教学形式，也让推断适应数据结构。

# %%
def estimate_backdoor_ols_hac(
    df,
    outcome_col,
    treatment_col="extreme_high_premium",
    controls=CONTROLS,
    maxlags=HORIZON_BARS,
):
    """计算经调整的处理效应及其 HAC（Newey-West）标准误。

    滞后阶数默认为 `HORIZON_BARS`，即远期结果覆盖的 8 小时 K 线数量，因为相邻结果在该窗口内重叠，残差按构造具有相关性。点估计与 `backdoor.linear_regression` 在数值精度范围内一致，但标准误不同。
    """
    cols = [treatment_col, *controls]
    X = sm.add_constant(df[cols])
    y = df[outcome_col]
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "effect": float(model.params[treatment_col]),
        "se_hac": float(model.bse[treatment_col]),
        "t_hac": float(model.tvalues[treatment_col]),
        "p_hac": float(model.pvalues[treatment_col]),
    }


# %% [markdown]
# <a id="refutation-tests"></a>
#
# ### 反驳检验
#
# 每项估计都运行 DoWhy 的两个反驳器。**安慰剂处理**反驳器会置换处理变量列，在保持边际分布不变的同时破坏真实的处理—结果联系：若置换后估计值仍然很大，它就来自处理变量以外的因素。**随机共同原因**反驳器会向调整集加入一个独立随机抽样变量；它不可能构成混杂，因此估计值若发生变化，说明估计对调整集本身不稳定。
#
# 两者都报告为相对于原始估计的比值，而不是通过或失败，因为多小才算小取决于原估计自身的标准误，而比值不包含这一信息。

# %%
def run_refutations(model, estimand, estimate, n_sims=20):
    """运行安慰剂处理变量和随机共同原因两种反驳检验。

    返回一个字典，将检验名称映射到相对于原始估计值的比率：安慰剂效应的幅度，以及随机共同原因导致的变化。二者都无量纲，因此可以跨两个结果变量比较。
    """
    denominator = max(abs(estimate.value), 1e-8)

    refute_placebo = model.refute_estimate(
        estimand,
        estimate,
        method_name="placebo_treatment_refuter",
        placebo_type="permute",
        num_simulations=n_sims,
    )
    refute_random = model.refute_estimate(
        estimand,
        estimate,
        method_name="random_common_cause",
        num_simulations=n_sims,
    )
    return {
        "Placebo treatment |effect| / |original|": abs(refute_placebo.new_effect) / denominator,
        "Random common cause |shift| / |original|": abs(refute_random.new_effect - estimate.value)
        / denominator,
    }


# %% [markdown]
# <a id="sensitivity-analysis"></a>
#
# ### 敏感性分析
#
# 第 15.3 节把敏感性问题表述为：*遗漏的混杂变量需要多强，才能推翻结果*。对于线性后门估计，这个问题有闭式答案：**稳健性值**是指，在控制已观测变量后，一个未观测混杂变量与处理及结果都需要达到的偏 $R^2$，才能将估计推至零（Cinelli and Hazlett，2020）。DoWhy 通过 `simulation_method="linear-partial-R2"` 计算它。
#
# 偏 $R^2$ 参数化使两项结果可以比较。它表示残余方差的占比，因此不继承结果变量的尺度；以百分比计量的前瞻收益与以指数点计量的溢价变化便可放在同一坐标轴上。将已观测控制变量传入 `benchmark_common_causes`，还可以把假设混杂变量的强度表示为模型中已有控制变量强度的倍数。

# %%
def run_sensitivity(model, estimand, estimate, benchmark_covariates):
    """针对线性后门估计进行 partial-R2 敏感性分析。

    返回 DoWhy 的 LinearSensitivityAnalyzer。其 `stats` 包含稳健性值、5% 显著性水平下的稳健性值，以及未调整估计值的 t 统计量；`compute_bias_adjusted(r2tu, r2yu)` 返回在相应强度的遗漏混杂因素影响下剩余的估计值。
    """
    return model.refute_estimate(
        estimand,
        estimate,
        method_name="add_unobserved_common_cause",
        simulation_method="linear-partial-R2",
        benchmark_common_causes=list(benchmark_covariates),
        effect_fraction_on_treatment=[1],
        effect_fraction_on_outcome=[1],
# 若不禁用此功能，DoWhy 会自行绘制等高线图并调用 plt.show()。下方图形会在同一坐标轴上展示两个结果变量的相同信息。
        plot_estimate=False,
    )


# %% [markdown]
# <a id="6-analysis-a-returns-as-outcome"></a>
#
# ## 6. 分析 A：以收益率为结果变量
#
# 我们先检验极高溢价是否*导致* BTC 的前瞻收益。这里的机制是间接的：高溢价反映看涨情绪，而该情绪也可能通过其他渠道影响收益。

# %%
n_sims = REFUTATION_SIMULATIONS

# 在训练集上估计
est_ret_train, estd_ret_train, model_ret_train = fit_and_estimate(
    df_train, "fwd_return_24h", graph_returns
)
# 在测试集上估计（样本外）
est_ret_test, _, _ = fit_and_estimate(df_test, "fwd_return_24h", graph_returns)

ate_diff_ret = abs(est_ret_train.value - est_ret_test.value) / max(abs(est_ret_train.value), 1e-6)
stable_ret = ate_diff_ret < 0.5

print(f"ATE (train): {est_ret_train.value:.6f}")
print(f"ATE (test):  {est_ret_test.value:.6f}")
print(f"Train/test difference: {ate_diff_ret:.1%} {'(stable)' if stable_ret else '(unstable)'}")

# %%
# 使用相同调整变量集合进行 HAC 校正推断
hac_ret = estimate_backdoor_ols_hac(df_train, "fwd_return_24h")
print(
    f"OLS+HAC effect: {hac_ret['effect']:.6f}, "
    f"SE: {hac_ret['se_hac']:.6f}, "
    f"t: {hac_ret['t_hac']:.2f}, "
    f"p: {hac_ret['p_hac']:.3f}"
)

# %% [markdown]
# DoWhy 的反驳器从 numpy 的旧版全局随机流中抽样，因此每个反驳检验区块之前都会重新设置随机种子。否则，第二项结果的抽样会取决于第一项结果消耗了多少随机数。

# %%
np.random.seed(SEED)
refut_ret = run_refutations(model_ret_train, estd_ret_train, est_ret_train, n_sims)
for test_name, ratio in refut_ret.items():
    print(f"  {test_name}: {ratio:.3f}")

# %%
sens_ret = run_sensitivity(model_ret_train, estd_ret_train, est_ret_train, CONTROLS)
rv_ret = float(sens_ret.stats["robustness_value"])
print(f"Unadjusted t-statistic (iid): {sens_ret.stats['t_statistic']:.2f}")
print(f"Robustness value: {rv_ret:.4f}")

# %% [markdown]
# 稳健性值回答了一个读者可以结合自身加密市场知识判断的问题：若某个遗漏混杂变量能解释处理与结果各自残余方差的这一比例，就会把估计推至零。
#
# 它描述的是拟合的代数关系，而不是抽样不确定性。稳健性值是处理与结果之间偏 $R^2$ 的函数，OLS 拟合通过恒等式 $t^2 / \mathit{df} = R^2 / (1 - R^2)$ 固定了这一关系。将 iid 标准误换成 HAC 标准误，会改变估计对自身精度的主张；但不会改变拟合系数，也不会改变遗漏变量偏差公式所使用的残余方差，因此稳健性值保持不变。
#
# 正因如此，这里没有报告 DoWhy 的*给定显著性水平下*的稳健性值。该值问的是需要多强的混杂才会使估计在统计上无法与零区分；这是关于标准误的问题，而上方 OLS+HAC 回归已经显示，iid 标准误不适用于重叠的 24 小时结果。

# %% [markdown]
# <a id="7-analysis-b-premium-reversion-as-outcome"></a>
#
# ## 7. 分析 B：以溢价回归为结果变量
#
# 现在检验极端高溢价是否会导致溢价*回归*。这里的作用机制是直接的：高溢价会触发套利交易（卖出永续合约、买入现货），从而机械地推动溢价回归零值。

# %%
# 在训练集上估计
est_rev_train, estd_rev_train, model_rev_train = fit_and_estimate(
    df_train, "fwd_premium_change", graph_reversion
)
# 在测试集上估计（样本外）
est_rev_test, _, _ = fit_and_estimate(df_test, "fwd_premium_change", graph_reversion)

ate_diff_rev = abs(est_rev_train.value - est_rev_test.value) / max(abs(est_rev_train.value), 1e-6)
stable_rev = ate_diff_rev < 0.5

print(f"ATE (train): {est_rev_train.value:.6f}")
print(f"ATE (test):  {est_rev_test.value:.6f}")
print(f"Train/test difference: {ate_diff_rev:.1%} {'(stable)' if stable_rev else '(unstable)'}")

# %%
# 使用相同调整变量集合进行 HAC 校正推断
hac_rev = estimate_backdoor_ols_hac(df_train, "fwd_premium_change")
print(
    f"OLS+HAC effect: {hac_rev['effect']:.6f}, "
    f"SE: {hac_rev['se_hac']:.6f}, "
    f"t: {hac_rev['t_hac']:.2f}, "
    f"p: {hac_rev['p_hac']:.3f}"
)

# %%
np.random.seed(SEED)
refut_rev = run_refutations(model_rev_train, estd_rev_train, est_rev_train, n_sims)
for test_name, ratio in refut_rev.items():
    print(f"  {test_name}: {ratio:.3f}")

# %%
sens_rev = run_sensitivity(model_rev_train, estd_rev_train, est_rev_train, CONTROLS)
rv_rev = float(sens_rev.stats["robustness_value"])
print(f"Unadjusted t-statistic (iid): {sens_rev.stats['t_statistic']:.2f}")
print(f"Robustness value: {rv_rev:.4f}")

# %% [markdown]
# 较大的稳健性值并不能证明溢价回归结论可靠。流动性、资金费率拥堵、交易所信用风险和全市场杠杆都可能同时影响极端溢价状态及其衰减速度，但这些因素都未纳入调整变量集合。稳健性值所界定的是：混杂因素可以弱到何种程度，仍足以推翻估计；这只是对论证强度的下限，而非为其辩护。溢价回归这一结果变量在机制上也与处理变量十分接近，因为二者都由同一条溢价序列构造，因此测得的衰减有一部分只是极端读数之后的普通均值回归。

# %% [markdown]
# <a id="8-side-by-side-comparison"></a>
#
# ## 8. 并列比较

# %%
comparison = pd.DataFrame(
    {
        "Metric": [
            "ATE (train)",
            "ATE (test)",
            "OOS drift",
            "Robustness value",
        ],
        "Returns": [
            f"{est_ret_train.value:.6f}",
            f"{est_ret_test.value:.6f}",
            f"{ate_diff_ret:.1%}",
            f"{rv_ret:.4f}",
        ],
        "Reversion": [
            f"{est_rev_train.value:.6f}",
            f"{est_rev_test.value:.6f}",
            f"{ate_diff_rev:.1%}",
            f"{rv_rev:.4f}",
        ],
    }
).set_index("Metric")

display(comparison)

# %% [markdown]
# <a id="how-fast-each-estimate-decays-under-omitted-confounding"></a>
#
# ### 遗漏混杂下各估计值衰减的速度
#
# 每条曲线显示给定强度的遗漏混杂因素会使估计值保留多少比例，相对于 notebook 实际报告的估计值表示。两条曲线都从 1 开始，因为强度为零的混杂因素不会改变结果；并分别在对应的稳健性值处穿过零点。使用比例而非估计值水平，才能将两个结果变量放在同一坐标轴上：它们的 ATE 相差五倍，且单位不同。

# %%
confounder_grid = np.linspace(0.0, 0.35, 71)


def bias_adjusted_fraction(analyzer, unadjusted_estimate):
    """沿 r2tu = r2yu 路径计算偏差调整后的估计值占未调整估计值的比例。"""
    adjusted = [
        float(analyzer.compute_bias_adjusted(strength, strength)["bias_adjusted_estimate"])
        for strength in confounder_grid
    ]
    return np.asarray(adjusted) / unadjusted_estimate


ret_fraction = bias_adjusted_fraction(sens_ret, est_ret_train.value)
rev_fraction = bias_adjusted_fraction(sens_rev, est_rev_train.value)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(confounder_grid, ret_fraction, color=COLORS["blue"], label="Forward returns (indirect)")
ax.plot(
    confounder_grid,
    rev_fraction,
    color=COLORS["copper"],
    linestyle="--",
    label="Premium reversion (direct)",
)
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.axvline(rv_ret, color=COLORS["blue"], linewidth=0.8, alpha=0.6)
ax.axvline(rv_rev, color=COLORS["copper"], linewidth=0.8, alpha=0.6)
ax.set_ylim(-1.0, 1.1)
ax.set_xlabel("Partial $R^2$ of an omitted confounder with treatment and with outcome")
ax.set_ylabel("Bias-adjusted ATE / reported ATE")
ax.set_title("Bias-adjusted effect against omitted-confounder strength")
ax.legend()

show_with_alt(
    fig,
    "Line chart of the bias-adjusted average treatment effect as a fraction of the "
    "reported estimate, against the partial R-squared an omitted confounder would have "
    "with both the treatment and the outcome. Both curves start at one on the left. The "
    "forward-returns curve falls steeply and crosses zero very close to the left edge, "
    "continuing well below it. The premium-reversion curve declines gradually and crosses "
    "zero near the right of the range. A vertical line marks each crossing point.",
)

# %% [markdown]
# <a id="9-additional-validation-placebo-date-and-negative-control"></a>
#
# ## 9. 补充验证：安慰剂日期与负对照
#
# 第 15.3 节还介绍了上述敏感性分析之外的两项验证检验。**安慰剂日期检验**会将处理变量分配时间向后移动若干天；若因果效应可信，处理变量落在错误时间后，效应应消失。**负对照结果变量**是一个发生在处理之前、处理变量不可能影响的变量，因此调整后若仍存在关联，说明存在混杂或泄漏，而非因果效应。

# %% [markdown]
# <a id="placebo-date-test"></a>
#
# ### 安慰剂日期检验
#
# 将处理变量（`extreme_high_premium`）向前移动 21 根 K 线（按 8 小时频率计算为 7 天）。此时每行处理值都来自一周前，远超 24 小时作用机制窗口。若原始效应确由处理变量导致，安慰剂效应应接近零。

# %%
shift_periods = 21  # 8 小时频率下的 7 天跨度

# 移动处理变量，并重新估计两个结果变量
df_placebo = df_train.copy()
df_placebo["extreme_high_premium"] = df_placebo["extreme_high_premium"].shift(shift_periods)
df_placebo = df_placebo.dropna()

est_placebo_rev, _, _ = fit_and_estimate(df_placebo, "fwd_premium_change", graph_reversion)
est_placebo_ret, _, _ = fit_and_estimate(df_placebo, "fwd_return_24h", graph_returns)

placebo_df = pd.DataFrame(
    {
        "Outcome": ["Forward Returns", "Premium Reversion"],
        "Original ATE": [
            f"{est_ret_train.value:.6f}",
            f"{est_rev_train.value:.6f}",
        ],
        "Placebo ATE (7d shift)": [
            f"{est_placebo_ret.value:.6f}",
            f"{est_placebo_rev.value:.6f}",
        ],
        "Ratio |placebo/original|": [
            f"{abs(est_placebo_ret.value) / max(abs(est_ret_train.value), 1e-8):.1%}",
            f"{abs(est_placebo_rev.value) / max(abs(est_rev_train.value), 1e-8):.1%}",
        ],
    }
).set_index("Outcome")

display(placebo_df)

# %% [markdown]
# 若因果效应可信，安慰剂处理会使效应趋近于零，因为提前一周测量的处理变量不可能通过作用机制影响结果。若安慰剂 ATE 仍接近原始估计值，则说明关联来自序列中持续存在的因素，而非处理变量在实际时点发生。由于两个结果变量的尺度不同，此处以比率形式报告，便于解读。

# %% [markdown]
# <a id="negative-control-outcomes"></a>
#
# ### 负对照结果变量
#
# 每个主要结果变量都配有一个同尺度的负对照：收益 ATE 使用 `past_return_48h`（在处理前 48 小时结束的 24 小时收益率）；溢价回归 ATE 使用 `past_premium_change_48h`（在处理前 48 小时结束的 24 小时溢价变化）。
#
# 由于负对照 DAG（正确地）不包含 `extreme_high_premium → past_*` 这条边，DoWhy 的后门识别不会归因出因果效应——*图结构本身*排除了这条路径，因此 `fit_and_estimate` 会按构造返回零。这种行为适用于可识别性检查，但无法提供数据中*残余关联*的数值诊断。
#
# 为了获得该诊断，我们对每个过去结果变量进行 OLS 回归，以处理变量和混杂因素作为解释变量，并使用 HAC 标准误。若处理变量系数不可忽略，就表示后门调整未能阻断所有混杂路径——尽管处理变量不可能对处理前结果产生真实因果效应。

# %%
neg_ret_assoc = estimate_backdoor_ols_hac(df_train, "past_return_48h")
neg_rev_assoc = estimate_backdoor_ols_hac(df_train, "past_premium_change_48h")

neg_ratio_ret = abs(neg_ret_assoc["effect"]) / max(abs(hac_ret["effect"]), 1e-8)
neg_ratio_rev = abs(neg_rev_assoc["effect"]) / max(abs(hac_rev["effect"]), 1e-8)

print("Returns outcome (negative-control association via OLS+HAC):")
print(
    f"  past_return_48h ~ treatment: {neg_ret_assoc['effect']:.6f} "
    f"(SE {neg_ret_assoc['se_hac']:.6f}, t {neg_ret_assoc['t_hac']:.2f}, "
    f"p {neg_ret_assoc['p_hac']:.3f})"
)
print(f"  Relative to returns OLS+HAC effect: {neg_ratio_ret:.1%}")
print("Reversion outcome (negative-control association via OLS+HAC):")
print(
    f"  past_premium_change_48h ~ treatment: {neg_rev_assoc['effect']:.6f} "
    f"(SE {neg_rev_assoc['se_hac']:.6f}, t {neg_rev_assoc['t_hac']:.2f}, "
    f"p {neg_rev_assoc['p_hac']:.3f})"
)
print(f"  Relative to reversion OLS+HAC effect: {neg_ratio_rev:.1%}")

# %% [markdown]
# 每项残余关联都应相对于对应的主要效应可以忽略。若某个结果变量的比率很大，而另一个不大，则说明受影响结果变量的主要结论存在后门调整未阻断的残余混杂。应将此视为安慰剂诊断，而非可识别的因果效应，因为 DAG 结构上禁止了这条路径。

# %% [markdown]
# <a id="10-what-separates-the-two-outcomes"></a>
#
# ## 10. 两项结果的区别
#
# 两项分析采用相同的估计器、调整集和样本。区别在于处理与结果之间隔着多少市场因素，而诊断所捕捉的正是这一差别。
#
# <a id="forward-returns"></a>
#
# ### 前瞻收益
# ```
# market_sentiment -> { premium, returns }   (backdoor path, unmeasured)
#           premium -> returns               (causal path, indirect)
# ```
# 投机需求、杠杆和风险偏好同时影响资金费率溢价与后续收益，形成调整集必须阻断的后门路径。`return_24h` 和 `volatility_24h` 只能代理其中一部分，不能代理其余部分，因此该路径仍部分开放。负对照在处理前收益中发现的残余关联，就是直接证据。
#
# <a id="premium-reversion"></a>
#
# ### 溢价均值回归
# ```
# premium -> funding pressure -> arbitrage -> premium reversion   (causal path, direct)
# ```
# 溢价较高时，资金费率使持有永续合约多头变得昂贵，从而产生卖出永续合约、买入现货的激励，压缩溢价。这条路径足够短，使同一个未测量情绪因素较少有机会独立于处理影响结果。它也短到部分关系可能是机械性的，因为处理与结果由同一条溢价序列构建。

# %% [markdown]
# <a id="11-practical-implications"></a>
#
# ## 11. 实际启示
#
# - **先选择结果变量，再选择估计器。** 结果变量决定存在哪些后门路径，也就决定现有控制变量能否阻断这些路径，同时保留处理自身的机制。广泛的市场结果变量会通过调整集遗漏的各种因素开放路径，任何估计器都无法补救。
# - **运行会因不同原因而失败的检查。** 安慰剂日期移位能发现不依赖时点的效应，负对照能发现调整后仍存在的残余关联，样本外估计值漂移能发现仅适合某个时期的拟合，稳健性值则说明多弱的未观测混杂就足以抹去估计。每项检查都有其他检查才能发现的盲点。
# - **按估计自身的尺度解读样本外漂移。** 当估计很小时，即使相对漂移很大，也可能完全落在其标准误之内。因此，应将漂移与 HAC 标准误并列解读，而不是对照固定阈值。

# %% [markdown]
# <a id="12-results-summary"></a>
#
# ## 12. 结果汇总

# %%
print(f"Train samples: {len(df_train):,}  |  Test samples: {len(df_test):,}")
print(f"Treatment: extreme high premium (z > {EXTREME_THRESHOLD})\n")
print(
    f"Returns   -- ATE train: {est_ret_train.value:.6f}, test: {est_ret_test.value:.6f}, "
    f"OOS drift: {ate_diff_ret:.1%}, robustness value: {rv_ret:.4f}"
)
print(
    f"Reversion -- ATE train: {est_rev_train.value:.6f}, test: {est_rev_test.value:.6f}, "
    f"OOS drift: {ate_diff_rev:.1%}, robustness value: {rv_rev:.4f}"
)

# %% [markdown]
# <a id="reading-the-four-diagnostics-together"></a>
#
# ### 综合解读四项诊断
#
# 单项诊断无法决定这场比较，而且这些诊断彼此并不独立。下方单元格根据上述数值，并列报告四项诊断。

# %%
display(
    Markdown(
        "| Diagnostic | Forward returns | Premium reversion | What a smaller number means |\n"
        "|---|---|---|---|\n"
        f"| Out-of-sample drift | {ate_diff_ret:.1%} | {ate_diff_rev:.1%} | "
        "the estimate reproduces on data it was not fitted on |\n"
        f"| Placebo-date ratio (7d shift) | "
        f"{abs(est_placebo_ret.value) / max(abs(est_ret_train.value), 1e-8):.1%} | "
        f"{abs(est_placebo_rev.value) / max(abs(est_rev_train.value), 1e-8):.1%} | "
        "the effect depends on the treatment landing at the right time |\n"
        f"| Negative control / headline | {neg_ratio_ret:.1%} | {neg_ratio_rev:.1%} | "
        "the adjustment leaves little association with a pre-treatment outcome |\n"
        f"| Robustness value | {rv_ret:.4f} | {rv_rev:.4f} | "
        "*larger* is better here: a weaker confounder suffices to overturn a small one |\n"
    )
)

# %% [markdown]
# 负对照是四项中最有区分力的，因为只有它通过构造保证不受处理影响：发现的任何关联都是残余混杂或泄漏，不是微小的真实效应。稳健性值指向相同方向，但两者测量的不是同一件事。稳健性值以调整正确为前提，询问额外混杂变量需要多强；负对照则提供调整不正确的证据。它并不说明这种混杂变量与处理或结果的偏 $R^2$，因此不能被当成对稳健性值所用度量的测量。
#
# 样本外估计值漂移对两项结果的区分在程度上，而非性质上。两项估计在训练期和测试期之间都有显著变化，因此绝对而言都不稳定。两项主张都依赖单一资产的短样本，其中溢价均值回归这一主张更有依据。
#
# 四项诊断都没有确立均值回归效应的因果性。它们排除的是特定失败情形：结果出现在错误日期，结果出现在处理先于其发生的结果变量上，结果在样本外消失，或任意弱的混杂变量就能抹去结果。资金费率使多头昂贵、从而产生卖出永续合约并买入现货的真实激励，这一机制论证才是诊断据以检验的依据，也正是它在支撑解释。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **结果变量属于研究设计，而非报告时的选择。** 这里两项结果都是合理的问题。它们开放的后门路径数量不同，因此两个控制变量能否充分阻断路径也不同；诊断所发现的正是这一点。
# 2. **接近机制的结果更容易得到支持，也更容易成为显而易见的结论。** 溢价回归与处理足够接近，极端读数之后的一般均值回归便能解释其中一部分；这就是更紧密机制的代价。
# 3. **报告估计通过和未通过了哪些检查**，以及多强的遗漏混杂会推翻它。稳健性值接近零，说明该估计无法与数据看不见的混杂区分。
# 4. **让标准误适应数据的依赖关系。** 8 小时频率下的重叠前瞻结果会使 iid 标准误过小，因此这里对每项估计都按结果期限设置 Newey-West 滞后后重新报告。
# 5. **混杂变量先于处理，处理先于结果**；按结果期限清除训练窗口，使任何训练行的结果都不在测试期内实现。
