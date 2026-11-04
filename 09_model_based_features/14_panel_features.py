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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="panel-features"></a>
#
# # 面板特征
#
# **第 9 章 | 第 9.6 节**
#
# **Docker 镜像**：`ml4t`
#
# 目前为止的每个特征都由一个序列计算得到。本 Notebook 则计算需要两个或更多序列的特征；这些特征分为两类，
# 除了都需要面板数据外，几乎没有共同之处。
#
# **成对特征**读取两个价格序列，并检验它们的某种组合是否平稳，即便两个序列本身都不平稳。这就是协整问题，
# 其输出包括价差、对冲比率和均值回复速度。
#
# **横截面特征**读取同一日期多个资产的某一指标，并用该指标在资产间的相对位置替代其绝对水平。同一个季度
# 年化波动率对国债基金和能源基金的含义不同；通过排序，读者无须知道具体数值，也能判断两者的相对位置。
#
# **学习目标**
#
# - 用两种方法检验一对序列是否协整，并解读两种方法结果不一致的含义。
# - 使用 Kalman 滤波器估计随时间变化的对冲比率，并比较它与全样本回归给出的单个数值。
# - 在第一个数据块上估计均值回复半衰期，并据此确定交易信号所用窗口长度，避免利用未来数据选择窗口。
# - 将时序特征转换为横截面排名和相对于基准的数值，并说明下游模型应采用哪一种。
# - 在资产池内聚合各资产的市场状态指标，同时避免用每个资产自身的未来数据进行排序。
#
# **书中对应内容**
#
# 第 9 章第 9.6 节（横截面与面板特征）。
#
# **前置条件**
#
# 先阅读 `04_kalman_filter`，了解对冲比率所用的递推方法；再阅读 `11_hmm_regimes`，了解本 Notebook 最后一节
# 要聚合的市场状态指标。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""面板特征：协整配对、横截面排名和资产池聚合指标。"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.cross_asset import (
    beta_to_market,
    co_integration_score,
    correlation_regime_indicator,
    rolling_correlation,
)
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

with warnings.catch_warnings():
    # filterpy 的 docstring 中包含无效转义序列；Python 第一次将该模块编译为字节码时会报告，之后不再提示。
    # 这一问题不会影响滤波器本身。
    warnings.simplefilter("ignore", SyntaxWarning)
    from filterpy.kalman import KalmanFilter

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0  # 设为 0 时加载资产池中的所有标的
SIGNIFICANCE = 0.05
TRAIN_FRACTION = 0.5
ENTRY_THRESHOLD = 2.0
MINIMUM_LOOKBACK = 20
MINIMUM_SESSIONS = 252
CORRELATION_WINDOW = 60
COINTEGRATION_WINDOW = 120
FEATURE_WINDOW = 60
REGIME_WINDOW = 252
SESSIONS_PER_YEAR = 252

# %% [markdown]
# <a id="the-universe"></a>
#
# ## 资产池
#
# 此处使用 ETF 资产池，因为成对分析需要选择关系有经济依据的两个序列，而交易型基金本身就标明了其投资对象。
# 上半部分使用能源板块基金与原油基金构成的配对；若测试数据较少，则退回使用两只广泛股票指数基金。

# %%
universe = load_etfs().filter(
    pl.col("timestamp").is_between(pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date())
)
if MAX_SYMBOLS > 0:
    kept = universe["symbol"].unique().sort().to_list()[:MAX_SYMBOLS]
    universe = universe.filter(pl.col("symbol").is_in(kept))

available = set(universe["symbol"].unique().to_list())
DEPENDENT, INDEPENDENT = ("XLE", "USO") if {"XLE", "USO"} <= available else ("SPY", "QQQ")


def pair_frame(dependent: str, independent: str) -> pd.DataFrame:
    """返回两个标的共同交易时段的收盘价，并以日期作为索引。"""
    columns = []
    for symbol, name in ((dependent, "dependent"), (independent, "independent")):
        columns.append(
            universe.filter(pl.col("symbol") == symbol)
            .select(["timestamp", "close"])
            .rename({"close": name})
            .sort("timestamp")
        )
    joined = columns[0].join(columns[1], on="timestamp", how="inner").drop_nulls()
    frame = joined.to_pandas().set_index("timestamp")
    frame.index = pd.DatetimeIndex(frame.index)
    return frame


pair = pair_frame(DEPENDENT, INDEPENDENT)
train_end = int(len(pair) * TRAIN_FRACTION)

print(f"Universe: {len(available)} symbols, {universe.height:,} rows")
print(f"Pair: {DEPENDENT} against {INDEPENDENT}, {len(pair):,} shared sessions")
print(f"Sessions used to estimate before any signal is taken: {train_end:,}")
display(pair.tail(3))

# %% [markdown]
# <a id="two-tests-for-one-question"></a>
#
# ## 用两种方法检验同一个问题
#
# 两个价格序列**协整**，是指它们的某种固定组合平稳，即使两个序列本身都不平稳。这比相关性更强，也回答了
# 不同的问题：两个序列可以每天同步变动，却在多年中无限漂离；而决定它们之间价差是否会回复的，正是这种漂移。
#
# 两种标准检验采用不同方法回答这一问题。**Engle-Granger 检验**将一个序列对另一个序列进行回归，并对残差
# 进行单位根检验；因此它将其中一个序列视为因变量，交换两个序列的角色会得到不同结果。**Johansen 检验**
# 将这对序列视为一个系统，检验其中存在多少个平稳组合；该方法对两个序列是对称的，也可以扩展到两个以上序列。
#
# 此处在整个样本上运行两种检验，这对于它们当前的用途是恰当的。是否值得交易某一配对，应根据当时可得的历史
# 数据在交易前进行判断；答案不是特征，也不会进入设计矩阵。下方信号所读取的任何内容都不得使用整个样本。

# %%
statistic, p_value, _ = coint(pair["dependent"], pair["independent"], trend="c")[:3]

johansen = coint_johansen(pair[["dependent", "independent"]].to_numpy(), det_order=0, k_ar_diff=1)
trace_statistics = johansen.lr1
critical_values = johansen.cvt[:, 1]
johansen_rejects = bool(trace_statistics[0] > critical_values[0])
johansen_vector = johansen.evec[:, 0]

display(
    pd.DataFrame(
        [
            {
                "test": "Engle-Granger",
                "statistic": statistic,
                "threshold": np.nan,
                "p value": p_value,
                "rejects no cointegration": bool(p_value < SIGNIFICANCE),
            },
            {
                "test": "Johansen, no stationary combination",
                "statistic": trace_statistics[0],
                "threshold": critical_values[0],
                "p value": np.nan,
                "rejects no cointegration": johansen_rejects,
            },
            {
                "test": "Johansen, at most one",
                "statistic": trace_statistics[1],
                "threshold": critical_values[1],
                "p value": np.nan,
                "rejects no cointegration": bool(trace_statistics[1] > critical_values[1]),
            },
        ]
    ).set_index("test")
)

print(
    f"Hedge ratio implied by the leading Johansen vector: {-johansen_vector[1] / johansen_vector[0]:.4f}"
)

# %% [markdown]
# 这组配对的结果本身就是一课，而非成功示例。能源板块基金和原油基金之间的经济联系可以用一句话说明，但在
# 此样本中，两种检验都没有判定它们协整。原因可以从基金持仓中看出：一只持有收益受油价影响的公司股权，
# 另一只持有期货合约并需要展期；展期成本会逐步累积成漂移，没有任何固定组合能将其消除。
#
# 上方打印的隐含对冲比率，能很好地说明检验未通过意味着什么。它与回归得到的比率相差很大；当一组序列不存在
# 平稳组合时，主特征向量估计的并非此类组合，而是在一个不存在良好方向的系统中，找出表现最不差的方向。其
# 比率不应作为持仓依据。
#
# 即便如此，下方的计算过程仍值得学习，因为每一步都会产生结果，且即便对于未通过检验的配对，每一步的输出
# 仍能说明问题。

# %% [markdown]
# <a id="two-hedge-ratios"></a>
#
# ## 两种对冲比率
#
# 计算价差需要一个比率：持有一个序列的一个单位时，应对冲另一个序列的多少单位。全样本回归给出一个数值，
# 而滤波器给出一个序列；两者之间的区别并非主观偏好。
#
# 回归在整个样本上拟合，因此其比率在除最后一个日期外的任何时点都不可用。此处仍报告该数值，因为协整检验
# 使用的就是它；下方的平稳性检验也针对该回归得到的价差进行。
#
# **Kalman 滤波器**将截距和比率视为遵循随机游走的二维状态，并逐个交易时段更新。在时段 $t$ 得到的估计值
# 只使用截至 $t$ 的数据，这正是据以建仓的对冲比率必须满足的条件。决定滤波器行为的两个参数是测量噪声和
# 过程噪声，它们的比值决定整体调节方式：增大过程噪声会让比率变动更快，更早跟踪真实结构变化，但也更容易
# 追随噪声。

# %%
MEASUREMENT_NOISE = 1e-3
PROCESS_NOISE = 1e-5

regression = LinearRegression().fit(pair[["independent"]], pair["dependent"])
static_ratio = float(regression.coef_[0])
pair["spread_static"] = pair["dependent"] - static_ratio * pair["independent"]

adf_statistic, adf_p_value = adfuller(pair["spread_static"], autolag="AIC")[:2]


def kalman_hedge_ratio(
    dependent: np.ndarray, independent: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """逐个交易时段向前滤波，估计截距和对冲比率。"""
    filter_ = KalmanFilter(dim_x=2, dim_z=1)
    filter_.F = np.eye(2)
    filter_.x = np.array([[0.0], [1.0]])
    filter_.P = np.eye(2)
    filter_.R = np.array([[MEASUREMENT_NOISE]])
    filter_.Q = np.eye(2) * PROCESS_NOISE

    intercepts = np.empty(len(dependent))
    ratios = np.empty(len(dependent))
    for step in range(len(dependent)):
        filter_.H = np.array([[1.0, independent[step]]])
        filter_.predict()
        filter_.update(np.array([[dependent[step]]]))
        intercepts[step] = filter_.x[0, 0]
        ratios[step] = filter_.x[1, 0]
    return ratios, intercepts


pair["hedge_ratio"], _ = kalman_hedge_ratio(
    pair["dependent"].to_numpy(), pair["independent"].to_numpy()
)
pair["spread"] = pair["dependent"] - pair["hedge_ratio"] * pair["independent"]

print(f"Hedge ratio from a regression on the whole sample: {static_ratio:.4f}")
print(
    f"Its spread, augmented Dickey-Fuller: statistic {adf_statistic:.4f}, p value {adf_p_value:.4f}"
)
print(
    f"Filtered hedge ratio: from {pair['hedge_ratio'].min():.4f} to "
    f"{pair['hedge_ratio'].max():.4f}, ending at {pair['hedge_ratio'].iloc[-1]:.4f}"
)

# %% [markdown]
# <a id="how-fast-the-spread-comes-back"></a>
#
# ## 价差回复的速度
#
# 对价差拟合一阶自回归模型，其系数表示一个交易时段后偏离量中仍保留的比例。以变化量表示为：
#
# $$\Delta s_t = \alpha + \phi\, s_{t-1} + \varepsilon_t$$
#
# $\phi$ 为负表示价差会向其水平回复；**半衰期**是预期偏离量减半所需的交易时段数：
# $-\ln 2 / \ln(1 + \phi)$。若 $\phi$ 非负，则价差不会向任何方向回复，也就没有半衰期可报告。
#
# 下方会根据半衰期选择计算交易信号均值和标准差的窗口，因此这里只使用样本最前面的 `TRAIN_FRACTION` 比例
# 数据估计半衰期。使用全样本选择窗口长度会造成轻微的数据泄漏，而且容易被忽略，因为窗口长度看起来不像一个
# 参数。


# %%
def estimate_half_life(spread: pd.Series) -> float:
    """根据一阶自回归模型，估计偏离量减半所需的交易时段数。"""
    level = spread.dropna()
    change = level.diff().dropna()
    lagged = level.shift(1).dropna().loc[change.index]

    coefficient = float(
        LinearRegression().fit(lagged.to_numpy().reshape(-1, 1), change.to_numpy()).coef_[0]
    )
    if coefficient >= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log1p(coefficient))


half_life_train = estimate_half_life(pair["spread"].iloc[:train_end])
half_life_full = estimate_half_life(pair["spread"])
LOOKBACK = max(int(2 * half_life_train), MINIMUM_LOOKBACK)

print(f"Half-life on the first block: {half_life_train:.1f} sessions")
print(f"Half-life on the whole sample, for comparison only: {half_life_full:.1f} sessions")
print(f"Signal window, twice the first block's half-life: {LOOKBACK} sessions")

# %% [markdown]
# 两个半衰期估计值并不相同，而它们之间的差异正是窗口长度会变化的幅度。作为估计值，两者都没有更正确；但
# 只有第一个是在必须选择窗口长度时能够获得的数值。

# %% [markdown]
# <a id="from-spread-to-position"></a>
#
# ## 从价差到持仓
#
# 信号是价差相对于近期历史的度量：先减去滚动均值，再除以滚动标准差，结果以价差自身的波动为单位。若价差
# 低于近期均值 `ENTRY_THRESHOLD` 个标准差，就建立多头方向的仓位，即做多因变量序列，并做空另一个序列的
# `hedge_ratio` 个单位；持仓直到价差向上穿过均值为止。
#
# 均值和标准差都是滚动计算的，并且都使用上方选定的窗口，因此每个值在对应交易时段都已可用。持仓按交易时段
# 逐步向前计算，而非用向量运算一次性算出，因为当前持仓取决于上一时段的持仓：尚未回复的入场信号会继续保持。

# %%
rolling_mean = pair["spread"].rolling(LOOKBACK).mean()
rolling_deviation = pair["spread"].rolling(LOOKBACK).std()
pair["spread_mean"] = rolling_mean
pair["upper_band"] = rolling_mean + ENTRY_THRESHOLD * rolling_deviation
pair["lower_band"] = rolling_mean - ENTRY_THRESHOLD * rolling_deviation
pair["z_score"] = (pair["spread"] - rolling_mean) / rolling_deviation

scores = pair["z_score"].to_numpy()
position = np.zeros(len(pair), dtype=np.int64)
held = 0
for step in range(1, len(pair)):
    if step < train_end:
        continue
    if scores[step] < -ENTRY_THRESHOLD:
        held = 1
    elif scores[step] > ENTRY_THRESHOLD:
        held = -1
    elif held * scores[step] > 0:
        held = 0
    position[step] = held

pair["position"] = position

held_positions = pair["position"].to_numpy()
previous_positions = np.concatenate([[0], held_positions[:-1]])
entries = int(((held_positions != previous_positions) & (held_positions != 0)).sum())

print(f"Sessions with a position open: {int((held_positions != 0).sum()):,}")
print(f"Entries, counting a reversal as a new one: {entries:,}")

# %%
fig, axes = plt.subplots(4, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(pair.index, pair["dependent"], linewidth=0.8, color=COLORS["blue"], label=DEPENDENT)
ax.plot(pair.index, pair["independent"], linewidth=0.8, color=COLORS["copper"], label=INDEPENDENT)
ax.set_ylabel("US dollars")
ax.set_title("Two funds with a reason to move together", fontsize=9)
ax.legend(fontsize=7)

ax = axes[1]
ax.plot(pair.index, pair["hedge_ratio"], linewidth=0.9, color=COLORS["blue"], label="filtered")
ax.axhline(static_ratio, color=COLORS["amber"], linestyle="--", linewidth=0.9, label="whole sample")
ax.set_ylabel("Units held short")
ax.set_title("The filtered hedge ratio moves; the regression cannot", fontsize=9)
ax.legend(fontsize=7)

ax = axes[2]
ax.plot(pair.index, pair["spread"], linewidth=0.8, color=COLORS["blue"])
ax.plot(pair.index, pair["spread_mean"], linewidth=0.8, color=COLORS["amber"], linestyle="--")
ax.fill_between(
    pair.index, pair["lower_band"], pair["upper_band"], alpha=0.2, color=COLORS["silver_muted"]
)
ax.set_ylabel("US dollars")
ax.set_title("The spread against a band of its own recent variability", fontsize=9)

ax = axes[3]
ax.plot(pair.index, pair["z_score"], linewidth=0.8, color=COLORS["blue"])
for level in (-ENTRY_THRESHOLD, ENTRY_THRESHOLD):
    ax.axhline(level, color=COLORS["negative"], linestyle="--", linewidth=0.7)
ax.axhline(0, color=COLORS["recede"], linewidth=0.7)
ax.axvline(pair.index[train_end], color=COLORS["neutral"], linestyle=":", linewidth=0.9)
ax.set_ylabel("Standard deviations")
ax.set_xlabel("Session")
ax.set_title("Entries at the dashed lines, exits at the crossing", fontsize=9)

fig.suptitle(f"{DEPENDENT} against {INDEPENDENT}: spread, band and signal")
show_with_alt(
    fig,
    "Four stacked panels for one pair of funds. The top plots both price series. The second "
    "plots the filtered hedge ratio as a moving line against a flat dashed line for the "
    "whole-sample regression, and the two are far apart for long stretches. The third plots the "
    "spread with a shaded band around a dashed rolling mean. The bottom plots the spread's "
    "standardized deviation with dashed entry lines above and below zero and a dotted vertical "
    "line where the estimation block ends.",
)

# %% [markdown]
# <a id="what-the-position-would-have-returned"></a>
#
# ## 持仓收益如何计算
#
# 在交易时段 $t$ 持有的是一份因变量基金，以及 $\beta_{t-1}$ 份另一只基金，因为 $\beta_{t-1}$ 是滤波器
# 截至前一交易日收盘时得到的比率。以美元计的利润，是两只基金的价格变化分别乘以相应持仓后求和：
#
# $$\Delta P_t - \beta_{t-1}\, \Delta Q_t$$
#
# 若要将其表示为收益率，则需除以两条腿所占用的资金，即一份第一只基金的价值加上
# $|\beta_{t-1}|$ 份第二只基金的价值。
#
# 这里有意不使用 `spread` 列的一阶差分。时段 $t$ 的价差由 $\beta_t$ 定义，因此对其求差分会将该时段的价格
# 变化与比率自身的变化混在一起；持仓者也无法在该时段收盘时才得知的比率上重新平衡。只有在滤波比率保持不变
# 时，两种计算才会一致。
#
# 此处也不使用两只基金收益率之差。收益率之差表示两条腿投入相同金额时的利润，即按资金而非份额进行对冲，
# 完全不使用估计比率。策略应采用哪一种是可以选择的；但估计一种却报告另一种则不可以。
#
# 这里有三个结构性局限，无法在本节中消除。计算未计入交易成本和滑点，而价差策略的交易频率较高，因此会受
# 两者显著影响；假设可以无借券成本地做空；此外，选择配对时使用了同一段历史数据，下方的筛选部分会进一步
# 讨论这个问题。

# %%
evaluated = pair.index >= pair.index[train_end]

profit = pair["position"].shift(1) * (
    pair["dependent"].diff() - pair["hedge_ratio"].shift(1) * pair["independent"].diff()
)
committed = pair["dependent"].shift(1) + pair["hedge_ratio"].shift(1).abs() * pair[
    "independent"
].shift(1)
pair["strategy_return"] = (profit / committed).fillna(0.0)

realized = pair.loc[evaluated, "strategy_return"]
curve = (1.0 + realized).cumprod()

display(
    pd.DataFrame(
        [
            {
                "sessions evaluated": int(len(realized)),
                "sessions with a position": int((pair.loc[evaluated, "position"] != 0).sum()),
                "total return": float(curve.iloc[-1] - 1.0),
                "annualized mean return": float(realized.mean() * SESSIONS_PER_YEAR),
                "annualized volatility": float(realized.std() * np.sqrt(SESSIONS_PER_YEAR)),
                "deepest drawdown": float((curve / curve.cummax() - 1.0).min()),
            }
        ]
    ).T.rename(columns={0: DEPENDENT + " against " + INDEPENDENT})
)

# %% [markdown]
# 入场次数是值得关注的数值，也是本节的结论。以数月的半衰期为依据，会选出约一年的窗口；如此宽的区间很少
# 被突破，因此在评估年份中只开仓数次，随后持有超过一半的交易时段。这并非均值回复策略，而是对价差进行
# 缓慢的方向性押注；协整检验未能找到平稳组合时，结果正说明了这一点。
#
# 因此，这个收益并不能作为方法有效的证据；它只是与入场次数相同数量的交易中得到的一次结果。值得关注的
# 数值是回撤：它反映了持仓者在等待价差回复期间所承受的风险，而价差本身并无机制保证会回复。

# %% [markdown]
# <a id="screening-and-what-a-screen-costs"></a>
#
# ## 筛选及其代价
#
# 对六组候选配对都给出了它们可能相关的理由，并使用相同的两种检验进行评估。本节的重点在于这张表：提出
# 理由不等于提供证据，而且两种检验的结果并不总是一致。
#
# 筛选还有一项表格无法展示的代价。在相同显著性水平上检验六组配对，再报告其中通过检验的配对，会导致报告
# 的显著性水平失真：六个独立检验中至少一个错误拒绝真实零假设的概率，远高于任何单个检验的显著性水平。
# 因此，此处不对结果进行校正，而是给出解读原则：通过筛选的配对，其通过的门槛低于单独检验的配对；还需
# 在筛选未使用的数据上验证其价差是否稳定。

# %%
CANDIDATE_PAIRS = [
    ("GLD", "SLV", "gold against silver"),
    ("XLE", "USO", "energy equity against crude oil"),
    ("QQQ", "SMH", "the Nasdaq 100 against semiconductors"),
    ("SPY", "VTI", "the S&P 500 against the total market"),
    ("TLT", "IEF", "long against intermediate Treasuries"),
    ("EEM", "VWO", "two emerging market funds"),
]

screen_rows = []
for dependent, independent, description in CANDIDATE_PAIRS:
    if not {dependent, independent} <= available:
        continue
    candidate = pair_frame(dependent, independent)
    if len(candidate) < MINIMUM_SESSIONS:
        continue

    candidate_p_value = coint(candidate["dependent"], candidate["independent"], trend="c")[1]
    candidate_johansen = coint_johansen(
        candidate[["dependent", "independent"]].to_numpy(), det_order=0, k_ar_diff=1
    )
    ratio = float(
        LinearRegression().fit(candidate[["independent"]], candidate["dependent"]).coef_[0]
    )
    spread = candidate["dependent"] - ratio * candidate["independent"]

    screen_rows.append(
        {
            "pair": f"{dependent} / {independent}",
            "why it might hold": description,
            "sessions": len(candidate),
            "Engle-Granger p value": candidate_p_value,
            "Johansen rejects": bool(candidate_johansen.lr1[0] > candidate_johansen.cvt[0, 1]),
            "hedge ratio": ratio,
            "half-life in sessions": estimate_half_life(spread),
        }
    )

screen = pd.DataFrame(screen_rows).set_index("pair")
display(screen)

print(
    f"Pairs both tests reject no cointegration for: {int(((screen['Engle-Granger p value'] < SIGNIFICANCE) & screen['Johansen rejects']).sum())}"
)
print(
    f"Pairs exactly one test rejects for: {int(((screen['Engle-Granger p value'] < SIGNIFICANCE) ^ screen['Johansen rejects']).sum())}"
)

# %% [markdown]
# 先看表格下方打印的两个计数。在此样本中，没有任何配对在给定水平上通过 Engle-Granger 检验；有一组配对
# 仅被 Johansen 检验判定为协整。六组有明确理由的配对中只有一个弱信号：这就是结果。相比一张报告成功配对
# 的表格，该结果更有用，因为这些配对的选择理由本身并无明显问题。
#
# 半衰期列回答的问题不同于关系是否存在。若半衰期只有几个交易时段，就有机会在价差回复过程中入场和离场。
# 但此处所有半衰期都以月计，即使最短的一组，持仓也会跨越一个季度；期间关系可能已经因过去数据检验无法
# 识别的原因而发生变化。配对需要同时满足两个条件：价差会回复，且回复速度足以进行交易。

# %% [markdown]
# <a id="the-same-features-as-library-expressions"></a>
#
# ## 程序库表达式也能生成相同特征
#
# 上方的成对分析使用 statsmodels 和 numpy 逐对实现。`ml4t-engineer` 提供了对应的滚动 Polars 表达式，适合
# 在多个配对上运行的流水线：`rolling_correlation` 和 `beta_to_market` 读取收益列，`co_integration_score`
# 读取价格列，而 `correlation_regime_indicator` 读取相关性列，并根据其水平输出标记。
#
# 这些表达式不能替代上方的检验。基于滚动窗口计算的分数描述的是该窗口，而协整则说明一种关系是否能在较长
# 样本中保持；两者回答的问题不同。

# %%
LIBRARY_PAIR = ("GLD", "SLV") if {"GLD", "SLV"} <= available else (DEPENDENT, INDEPENDENT)

library = (
    pair_frame(*LIBRARY_PAIR)
    .pipe(pl.from_pandas, include_index=True)
    .rename({"dependent": "first_close", "independent": "second_close"})
    .with_columns(
        first_return=pl.col("first_close").pct_change(),
        second_return=pl.col("second_close").pct_change(),
    )
    .drop_nulls()
    .with_columns(
        correlation=rolling_correlation("first_return", "second_return", window=CORRELATION_WINDOW),
        beta=beta_to_market("second_return", "first_return", window=CORRELATION_WINDOW),
        cointegration_score=co_integration_score(
            "first_close", "second_close", window=COINTEGRATION_WINDOW
        ),
    )
)
library = library.with_columns(**correlation_regime_indicator("correlation"))

print(f"Library pair: {LIBRARY_PAIR[0]} against {LIBRARY_PAIR[1]}, {library.height:,} sessions")
display(
    library.select(["correlation", "beta", "cointegration_score"])
    .describe()
    .filter(pl.col("statistic").is_in(["mean", "std", "min", "max"]))
)
display(library.select(pl.col("^corr_regime.*$")).mean())

# %% [markdown]
# <a id="a-level-replaced-by-a-position"></a>
#
# ## 用相对位置替代绝对水平
#
# 本 Notebook 的后半部分改变了特征的计算维度。这里不使用滚动窗口；运算会读取某一日期多个资产的数据，并
# 返回各资产在该日期的相对位置。
#
# 同一思路有三种形式，彼此不可互换。**排名**是整数位置，取值受资产数量限制，因此不说明资产间相差多远。
# **百分位数**将排名除以资产数量，使由 10 个资产组成的资产池可与由 500 个资产组成的资产池进行比较。
# **z 分数**先减去横截面均值，再除以横截面标准差；它保留了资产间距，也保留了离群值。因此，如果某个日期
# 有一项资产的变动幅度是其他资产的五倍，三种形式中只有 z 分数能体现这一差异。
#
# 这三种形式都不使用未来日期。值得明确这一点，因为因果性问题看起来与本章其他内容相同，答案却不同：横截面
# 运算只读取同一日期不同资产的数据，因此无论其他操作如何，都不会向未来读取信息。

# %%
RANK_SYMBOLS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "GLD", "XLE", "XLF", "XLV"]
selected = [symbol for symbol in RANK_SYMBOLS if symbol in available]

panel = (
    universe.filter(pl.col("symbol").is_in(selected))
    .select(["timestamp", "symbol", "close"])
    .sort(["symbol", "timestamp"])
    .with_columns(returns=pl.col("close").pct_change().over("symbol"))
    .with_columns(
        momentum=pl.col("returns").rolling_mean(FEATURE_WINDOW).over("symbol"),
        volatility=pl.col("returns").rolling_std(FEATURE_WINDOW).over("symbol")
        * np.sqrt(SESSIONS_PER_YEAR),
    )
    .drop_nulls()
    .with_columns(
        momentum_rank=pl.col("momentum").rank().over("timestamp"),
        volatility_rank=pl.col("volatility").rank().over("timestamp"),
        momentum_percentile=(pl.col("momentum").rank().over("timestamp") - 1)
        / (pl.col("momentum").count().over("timestamp") - 1),
        momentum_z_score=(pl.col("momentum") - pl.col("momentum").mean().over("timestamp"))
        / pl.col("momentum").std().over("timestamp"),
    )
)

print(f"Panel: {panel['symbol'].n_unique()} symbols, {panel.height:,} rows")
snapshot_date = panel["timestamp"].unique().sort().to_list()[-REGIME_WINDOW]
display(
    panel.filter(pl.col("timestamp") == snapshot_date)
    .select(["symbol", "momentum", "momentum_rank", "momentum_percentile", "momentum_z_score"])
    .sort("momentum_rank")
)

# %% [markdown]
# 对照快照中的最后两列进行解读。无论动量值如何，百分位数都是按构造均匀分布的，每项资产占一个位置；z 分数
# 则不是如此。当 z 分数集中在一起时，百分位数却人为地将几乎相同的资产区分开来。这就是取舍所在：排名通过
# 丢弃资产间距而变得稳健，也正因如此可能产生误导。

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)
HIGHLIGHT = [symbol for symbol in ("SPY", "GLD", "XLE") if symbol in selected]
palette = [COLORS["blue"], COLORS["amber"], COLORS["copper"]]

for symbol, color in zip(HIGHLIGHT, palette, strict=False):
    series = panel.filter(pl.col("symbol") == symbol).to_pandas()
    axes[0].plot(
        series["timestamp"],
        series["momentum_percentile"],
        linewidth=0.8,
        color=color,
        label=symbol,
    )
    axes[1].plot(
        series["timestamp"], series["volatility_rank"], linewidth=0.8, color=color, label=symbol
    )

axes[0].axhline(0.5, color=COLORS["recede"], linestyle="--", linewidth=0.7)
axes[0].set_ylabel("Percentile")
axes[0].set_title("Momentum measured against the rest of the universe", fontsize=9)
axes[0].legend(fontsize=7)

axes[1].set_ylabel("Rank")
axes[1].set_xlabel("Session")
axes[1].set_title("Volatility rank, where one is the calmest of the universe", fontsize=9)

fig.suptitle("A cross-sectional feature is bounded whatever the market does")
show_with_alt(
    fig,
    "Two stacked panels tracking three funds. The top plots each fund's momentum percentile "
    "against a dashed line at one half; the lines travel the full range and cross often. The "
    "bottom plots each fund's volatility rank, which steps between integer levels and holds "
    "for months at a time.",
)

# %% [markdown]
# 下方面板中的排名会长时间保持不变，然后跳变；这与其来源序列属于不同的统计对象。滚动标准差每个交易时段
# 都会变化，而排名只有在资产顺序发生改变时才会变化。下游模型读取排名时看到的是阶梯函数，读取原始波动率时
# 看到的则是连续序列。具体需要哪一种，取决于问题是要衡量某项资产有多大波动，还是要判断哪些资产波动较大。

# %% [markdown]
# <a id="a-level-replaced-by-a-difference-from-a-benchmark"></a>
#
# ## 用相对于基准的差值替代绝对水平
#
# 将特征置于背景中的另一种方法，是减去基准的对应值，并保留原有单位。资产动量减去市场动量后，得到的仍是
# 相同单位的动量，但移除了所有资产共同具有的部分。资产波动率除以市场波动率得到一个比率，大于 1 表示该
# 资产的变动幅度超过市场。
#
# 基准如何进入特征，决定了应采用哪种运算。动量是收益之和，市场成分以加法形式加入，因此通过减法即可移除。
# 波动率是一个尺度，市场压力会对其产生乘法影响，因此应使用比率消除市场因素，而非使用差值。

# %%
BENCHMARK = "SPY" if "SPY" in selected else selected[0]
COMPARED = "XLE" if "XLE" in selected else selected[-1]

benchmark = (
    panel.filter(pl.col("symbol") == BENCHMARK)
    .select(["timestamp", "momentum", "volatility"])
    .rename({"momentum": "market_momentum", "volatility": "market_volatility"})
)

relative = panel.join(benchmark, on="timestamp", how="inner").with_columns(
    momentum_less_market=pl.col("momentum") - pl.col("market_momentum"),
    volatility_over_market=pl.col("volatility") / pl.col("market_volatility"),
)

compared = relative.filter(pl.col("symbol") == COMPARED).to_pandas()

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

axes[0].plot(
    compared["timestamp"],
    compared["momentum"],
    linewidth=0.8,
    color=COLORS["blue"],
    label="its own",
)
axes[0].plot(
    compared["timestamp"],
    compared["momentum_less_market"],
    linewidth=0.8,
    color=COLORS["copper"],
    label="less the market's",
)
axes[0].axhline(0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
axes[0].set_ylabel("Mean daily return")
axes[0].set_title("Subtracting the market leaves what was specific to the fund", fontsize=9)
axes[0].legend(fontsize=7)

axes[1].plot(
    compared["timestamp"],
    compared["volatility_over_market"],
    linewidth=0.8,
    color=COLORS["blue"],
)
axes[1].axhline(1.0, color=COLORS["recede"], linestyle="--", linewidth=0.7)
axes[1].set_ylabel("Ratio")
axes[1].set_xlabel("Session")
axes[1].set_title("Volatility as a multiple of the market's, not a difference", fontsize=9)

fig.suptitle(f"{COMPARED} against {BENCHMARK}, in units that survive the comparison")
show_with_alt(
    fig,
    f"Two stacked panels for {COMPARED}. The top plots its own momentum and its momentum less "
    f"{BENCHMARK}'s, both against a dashed zero line; the two diverge most where the market "
    "itself moved. The bottom plots the ratio of its volatility to the market's against a "
    "dashed line at one, and the ratio stays above one for most of the sample.",
)

# %% [markdown]
# 下方面板改变了对结果的解读。市场普遍下跌期间，比率接近 1 表示该基金的波动率并不高于其他资产；绝对
# 波动率无法说明这一点，因为当时所有资产的波动率都很高。

# %% [markdown]
# <a id="one-measure-aggregated-across-the-universe"></a>
#
# ## 在资产池内聚合一项指标
#
# 最后一种构造方法将单个资产的市场状态指标转化为资产池级特征。三个聚合量分别回答关于同一日期的不同问题：
#
# - 资产间压力指标的**均值**，反映整体水平。
# - **广度**，即超过某一阈值的资产比例，可用于区分只有少数资产承压，还是所有资产都承压。
# - **离散程度**，即资产间的标准差；当所有资产同步变动时较低，当资产池出现分化时较高。
#
# 此处使用的单资产指标，是每项资产在过去 `REGIME_WINDOW` 个交易时段中的波动率排名，用以近似表示
# `11_hmm_regimes` 生成的滤波市场状态概率。使用 `rolling_rank` 可避免数据泄漏：若根据每项资产的整个历史
# 对其波动率排序，就会将今日数值与尚未发生年份的数据进行比较；所得序列看起来像市场状态指标，但除了最后
# 一个日期外，在其他日期都无法获得。

# %%
STRESS_THRESHOLD = 0.7

stress = (
    panel.select(["timestamp", "symbol", "volatility"])
    .sort(["symbol", "timestamp"])
    .with_columns(
        stress=pl.col("volatility").rolling_rank(window_size=REGIME_WINDOW).over("symbol")
        / REGIME_WINDOW
    )
    .drop_nulls()
)

aggregates = (
    stress.group_by("timestamp")
    .agg(
        mean_stress=pl.col("stress").mean(),
        breadth=(pl.col("stress") > STRESS_THRESHOLD).mean(),
        dispersion=pl.col("stress").std(),
        assets=pl.len(),
    )
    .sort("timestamp")
)

benchmark_level = (
    universe.filter(pl.col("symbol") == BENCHMARK)
    .select(["timestamp", "close"])
    .sort("timestamp")
    .with_columns(cumulative=(pl.col("close") / pl.col("close").first() - 1.0) * 100)
)

aggregated = aggregates.join(
    benchmark_level.select(["timestamp", "cumulative"]), on="timestamp", how="inner"
).to_pandas()

print(
    f"Aggregate rows: {len(aggregated):,}, assets per date: {aggregates['assets'].min()} to {aggregates['assets'].max()}"
)
display(aggregates.select(["mean_stress", "breadth", "dispersion"]).describe())

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

axes[0].plot(
    aggregated["timestamp"], aggregated["cumulative"], linewidth=0.8, color=COLORS["neutral"]
)
axes[0].set_ylabel("Percent")
axes[0].set_title(f"{BENCHMARK} cumulative return, for context", fontsize=9)

axes[1].fill_between(
    aggregated["timestamp"], 0, aggregated["breadth"], alpha=0.4, color=COLORS["copper"]
)
axes[1].set_ylabel("Fraction")
axes[1].set_title("Breadth: how much of the universe is in its own high-stress range", fontsize=9)

axes[2].plot(aggregated["timestamp"], aggregated["dispersion"], linewidth=0.8, color=COLORS["blue"])
axes[2].set_ylabel("Standard deviation")
axes[2].set_xlabel("Session")
axes[2].set_title("Dispersion: whether the universe agrees about the stress", fontsize=9)

fig.suptitle("Three aggregates of one per-asset measure, each saying something different")
show_with_alt(
    fig,
    f"Three stacked panels. The top plots {BENCHMARK}'s cumulative return. The middle fills the "
    "fraction of the universe in its own high-stress range, which rises to near one during the "
    "sharp declines above it. The bottom plots the cross-sectional dispersion of the stress "
    "measure, which falls when the breadth is at its highest.",
)

# %% [markdown]
# 广度和离散程度在极端情况下会反向变化，因此值得同时保留。当所有资产都承压时，广度接近 1，各资产之间
# 几乎没有分歧，因此离散程度接近零。离散程度较高时，资产池中的部分资产承压，其他资产则没有；这是另一种
# 市场环境，并非同一环境下程度较轻的情况。
#
# 两者都根据过去窗口中的排名计算，因此在描述的交易时段都已可用。但两者都不是市场状态概率：排名表示今日
# 在该资产过去 `REGIME_WINDOW` 个交易时段中的位置，而拟合模型表示基于全部观测数据得到的状态概率。无论
# 使用哪一种指标，聚合方式相同；这正是本节要说明的内容。

# %% [markdown]
# <a id="takeaways"></a>
#
# ## 要点
#
# 1. **协整描述的是漂移，而非共同变动。** 两只基金即使每天走势相似，仍可能无法通过两种检验；其中一只基金
#    需要支付期货展期成本，就足以造成这一结果。筛选应从明确的经济理由开始，但理由本身不是证据：这里六组
#    理由充分的配对都未能在既定水平上通过 Engle-Granger 检验。
# 2. **Engle-Granger 和 Johansen 检验可能不一致，而这种分歧包含信息。** 一种检验指定因变量，另一种将
#    配对视为一个系统。如果只有其中一种检验拒绝零假设，就说明该配对的关系会因问题的提法不同而改变。
# 3. **用于持仓的对冲比率必须经过滤波。** 全样本回归只给出一个数值，除最后一天外，在其他日期都不可用。
#    Kalman 递推则给出一个序列；过程噪声的设置决定模型是在跟踪真实变化，还是追随噪声。
# 4. **窗口长度也是参数，也会造成数据泄漏。** 这里只根据第一个数据块估计半衰期，并用它确定信号窗口；
#    如果依据全样本选取窗口长度，就会造成一种不易察觉的数据泄漏。
# 5. **计算实际持仓的收益，而非绘制出来的价差列。** 利润是两只基金的价格变化分别乘以前一交易时段持仓后
#    得出的。对比率会变化的价差求差分，会把比率自身变化也计入其中；对两只基金的收益求差，则表示每条腿
#    投入相同金额进行对冲，而非按照估计出的份额比率对冲。
# 6. **排名、百分位数和 z 分数舍弃的信息不同。** 排名和百分位数都会舍弃资产间的距离；这使它们更稳健，
#    也会人为地区分原本几乎相同的资产。
# 7. **横截面运算不会读取未来，而基于单个资产历史计算的排名会。** 前者读取一个日期的多个资产；后者虽
#    使用了相同的“排名”概念，却沿时间轴计算，因此与其他时序特征一样，需要使用滚动窗口。
#
# **上一节**：`13_regime_as_feature` 将市场状态列用于下游模型。
# **下一节**：`case_study_temporal_summary` 汇总本章各 Notebook 生成的内容。
