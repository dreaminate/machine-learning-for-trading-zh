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
# <a id="structural-break-detection"></a>
#
# # 结构突变检测
#
# **第 9 章 | 第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# **结构突变**指序列的数据生成过程发生改变的时间点：均值水平发生变化、典型变动幅度改变，
# 或者当前观测对上一期观测的依赖方式发生变化。此前时期拟合的模型描述的是已不再发生的过程，
# 因此建模前应定位突变，建模后也应持续监控。
#
# 本 Notebook 按适用范围由窄到宽介绍三种方法：允许出现一个突变点的检验、能够找到多个突变点的
# 序列分段，以及基于候选日期前后时期的对比统计量、学习突变模式的分类器。
#
# **学习目标**
#
# - 用检验识别价格序列的突变，并由检验估计突变日期，而非预先指定日期。
# - 将长序列划分为若干段，使每段内部的平均水平保持稳定，并解读分段得到的日期。
# - 将检测到的突变转为模型可在指定日期读取的特征列，且不使用该日期之后发生的信息。
# - 随新观测到来持续监控突变：分别使用累积证据的统计量和只查看近期窗口的统计量，并理解各自用途。
# - 构造比较相邻两个窗口的统计量，包括均值、离散程度、整体分布和相互依赖关系，并将它们
#   合并为一个检测器。
#
# **书中对应内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics`，了解平稳性检验和 ADF 检验；并熟悉假设检验及 p 值的解读。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""结构突变检测：经典检验、因果特征与分类。"""

import logging
import warnings
from datetime import datetime
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import ruptures as rpt
from arch.unitroot import ZivotAndrews
from IPython.display import display
from lightgbm import LGBMClassifier
from ml4t.engineer.features.statistics import (
    coefficient_of_variation,
    rolling_drift,
    rolling_kl_divergence,
    rolling_wasserstein,
)
from ml4t.engineer.logging import setup_logging
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_curve
from sklearn.model_selection import cross_val_predict, cross_val_score

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 特征程序库逐次调用时显示的耗时信息反映的是当前机器，而不是数据本身。每个特征记录器会在
# 创建时读取该日志级别，因此要在首次使用前调用此设置。
setup_logging(level=logging.ERROR)
# `ruptures` 每次拟合时都会警告其默认的 jump 参数即将改变；下方的拟合均显式传入该参数，
# 因而不会受到这一变更影响。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="ruptures")

# %% tags=["parameters"]
START_DATE = "2000-01-01"
END_DATE = "2024-12-31"
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-series"></a>
#
# ## 序列
#
# 本例使用跟踪 S&P 500 的交易所交易基金 SPY：其二十年的日收盘价包含两个公认的突变时期，
# 即 2008 年信贷危机和 2020 年 3 月的停摆，也包含许多并非突变的普通市场时期。有效的检测器
# 应能够将两者区分开来。
#
# `START_DATE` 和 `END_DATE` 规定了本 Notebook 中各方法可读取的交易时段范围。ETF 面板中 SPY
# 的历史数据始于 2006 年，因此设定的开始日期并未进一步缩短样本；实际使用该面板所含数据。
#
# 收益采用**对数收益**，即收盘价对数之差，并按百分比缩放。取对数后，多日收益等于每日收益之和；
# 本 Notebook 后续累积统计量依赖这一性质。

# %%
etfs = load_etfs(symbols=["SPY"])

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")

spy = (
    etfs.filter((pl.col("timestamp") >= START.date()) & (pl.col("timestamp") <= END.date()))
    .sort("timestamp")
    .select(["timestamp", "close"])
)

spy_pd = spy.to_pandas().set_index("timestamp")
spy_pd.index = pd.DatetimeIndex(spy_pd.index)
spy_pd["returns"] = np.log(spy_pd["close"]).diff() * 100
returns = spy_pd["returns"].dropna()

print(
    f"SPY: {len(spy_pd):,} sessions "
    f"({spy_pd.index.min().date()} to {spy_pd.index.max().date()}), "
    f"{len(returns):,} daily returns"
)

# %% [markdown]
# <a id="part-1-finding-breaks-in-a-price-series"></a>
#
# # 第一部分：在价格序列中寻找突变

# %% [markdown]
# <a id="one-break-with-its-date-estimated-zivot-andrews"></a>
#
# ## 估计突变日期：Zivot-Andrews 检验
#
# ADF 检验假定整个样本由同一过程生成，并据此检验序列是否存在单位根。若样本中存在突变，该
# 假定就会以一种特定方式失效：均值发生一次跳变的平稳序列，在无法识别跳变的检验看来，与水平
# 游走的序列没有区别。因此，ADF 检验可能无法拒绝一个实际并不存在的单位根。
#
# **Zivot-Andrews** 检验取消了这一假定。它针对每个候选突变日期分别拟合 ADF 回归，允许截距和
# 趋势在该日期发生变化，并报告最不支持单位根的突变日期。其原假设是序列存在单位根且没有突变；
# 拒绝原假设则意味着序列围绕发生一次偏移的水平和趋势平稳。
#
# 三个设置决定了检验能够检测到什么。`trend="ct"` 允许水平和斜率同时在突变点发生变化，这是
# 价格序列的常见情况。`trim` 会排除样本两端指定比例区间内的候选日期；本例中两端各排除 15%，
# 因为仅凭少数观测无法可靠估计突变日期。`lags=12` 是回归中的差分滞后阶数：对于日频数据，
# 该值足以吸收短期动态，也不会占用过多样本。


# %%
def run_zivot_andrews(series: pd.Series, name: str) -> dict:
    """运行 Zivot-Andrews 检验并报告其选出的突变日期。"""
    series = series.dropna()
    za = ZivotAndrews(series, lags=12, trend="ct", trim=0.15)

    return {
        "series": name,
        "statistic": za.stat,
        "p_value": za.pvalue,
        "critical_1pct": za.critical_values["1%"],
        "critical_5pct": za.critical_values["5%"],
        "rejects_unit_root": bool(za.pvalue < 0.05),
    }


za_results = pd.DataFrame(
    [
        run_zivot_andrews(spy_pd["close"], "SPY close"),
        run_zivot_andrews(returns, "SPY daily return"),
    ]
)
display(za_results)

# %% [markdown]
# 和所有单突变检验一样，这项检验也有局限。未拒绝原假设时，仍有两种它无法区分的可能：序列存在
# 单位根，或者序列有多个突变点、无法用一次水平变化来描述。下一节会介绍多突变点方法。

# %% [markdown]
# <a id="several-breaks-segmenting-the-series"></a>
#
# ## 多个突变点：序列分段
#
# **序列分段**采用另一种思路。它不检验假设，而是把序列划分为连续的若干段，并选择使段内总成本
# 最小的切分点。使用平方误差作为成本时，每段的拟合值是该段均值，因此算法会寻找平均水平变化的位置。
#
# `ruptures` 中的两种算法都可执行此操作，二者的区别在于需要提供的参数：
#
# - **PELT** 为每个额外突变点设置惩罚，并返回在成本上值得保留的突变点数量。本例中的惩罚值为样本量
#   对数乘以序列方差，其形式类似贝叶斯信息准则：方差使惩罚与待最小化的成本单位一致，对数项则让
#   突变点的代价随样本量缓慢增长。
# - **二分分段**需要给定突变点数量，并递归切分序列；它先选择最能降低成本的切分点，然后对每个部分
#   按相同方法继续切分。
#
# `min_size=60` 不允许短于约一个季度的分段，避免算法把单次抛售当作突变点。

# %%
MIN_SEGMENT = 60
REQUESTED_BREAKS = 4


def detect_multiple_breaks(series: np.ndarray, n_breaks: int, model: str = "l2") -> dict:
    """使用两种方法对 *series* 分段：带惩罚的 PELT 和固定数量的切分。"""
    penalty = np.log(len(series)) * series.var()
    pelt = rpt.Pelt(model=model, min_size=MIN_SEGMENT).fit(series).predict(pen=penalty)
    binseg = rpt.Binseg(model=model, min_size=MIN_SEGMENT).fit(series).predict(n_bkps=n_breaks)

    # 两种算法都会将序列末尾作为最后一个边界返回；该位置不是突变点。
    return {"pelt": pelt[:-1], "binseg": binseg[:-1]}


prices = spy_pd["close"].to_numpy()
dates = spy_pd.index
breaks = detect_multiple_breaks(prices, n_breaks=REQUESTED_BREAKS)

print(f"PELT, under the penalty: {len(breaks['pelt'])} breaks")
print(f"Binary segmentation, as requested: {len(breaks['binseg'])} breaks")

# %%
fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True)

for ax, key, title in [
    (axes[0], "pelt", "PELT chooses how many breaks the penalty will pay for"),
    (axes[1], "binseg", f"Binary segmentation splits {REQUESTED_BREAKS} times as asked"),
]:
    ax.plot(dates, prices, linewidth=0.8, color=COLORS["blue"])
    for position in breaks[key]:
        ax.axvline(dates[position], color=COLORS["negative"], linestyle="--", alpha=0.7)
    ax.set_title(title)
    ax.set_ylabel("US dollars")

axes[1].set_xlabel("Session")
fig.suptitle("Where the average level of the SPY close moves")
show_with_alt(
    fig,
    "Two stacked panels, each drawing the SPY closing price over the sample with vertical "
    "dashed lines at the detected breaks. The upper panel, from PELT under a penalty, "
    "carries eight lines, none of them before 2012 and four of them after 2020. The lower "
    "panel, from binary segmentation, carries four lines, the earliest in 2014. Neither "
    "panel marks the 2008 trough or the 2020 drop.",
)

# %% [markdown]
# 两个面板给出的结果不同，这种不一致正是要展示的内容，并非缺陷。二分分段被告知要找到多少个突变点，
# 就会在最合适的位置找到指定数量；PELT 被告知突变点的成本，则会返回成本允许的数量。两个数量都
# 不代表真实突变点数，因为序列分段并不知道突变点的“真实”数量；它只会根据选定的成本函数和约束，
# 给出成本最低的划分结果。
#
# 两个面板没有标记的地方，比它们标记的地方更有启发性：两个危机都没有对应的竖线。这是因为被最小化
# 的成本是价格相对于分段均值的平方误差，而该价格在样本期内上涨了数倍。下方打印的两个数值反映了
# 竞争切分的两种变化尺度；回撤幅度远小于价格水平变化，因此突变点落在平均价格变化处，而不是市场
# 发生冲击的时期。
#
# 这是所提问题本身的特性，不是算法的缺陷。对价格水平使用均值变化成本，就会检测价格水平的变化。
# 波动率突变存在于另一个序列中，需要使用不同的成本函数；本 Notebook 的后续部分将介绍这一点。

# %%
annual_mean = spy_pd["close"].resample("YE").mean()
deepest_fall = (spy_pd["close"].cummax() - spy_pd["close"]).max()
print(f"Deepest peak-to-trough fall in the sample: {deepest_fall:,.0f} dollars")
print(
    "Widest gap between two annual average closes: "
    f"{annual_mean.max() - annual_mean.min():,.0f} dollars"
)

# %% [markdown]
# <a id="turning-a-break-into-a-feature-the-reader-could-have-had"></a>
#
# ## 将突变转为当时可用的特征
#
# 上述方法都根据全样本确定突变点，用来描述历史时这是合适的，但构造特征时会产生前视偏差：在 PELT
# 标记的 2012 年交易时段，当时算法还未看到之后十二年的数据，而这些数据正是该时段在全样本分析中
# 显得像突变的原因。使用这种方法构建的特征列，会让模型读取一个当时不可能知道的日期。
#
# 解决方法是重新拟合。在每个重新拟合日期，分段算法只读取截至当日的交易时段，不读取之后的数据；
# 它生成的特征列会沿用到下次重新拟合。三个设置决定计算方式。`REFIT_EVERY` 设置重拟合频率，
# 本例为每季度一次，这是实际重建此类特征时合理的频率。`LOOKBACK` 设置每次拟合读取的历史范围，
# 本例为五年而非全部历史，因为该特征要回答的是当前市场状态何时开始；二十年前的突变不会改变这一
# 答案，而且拟合成本会随历史长度增长。`LEVEL_WINDOW` 限定突变点两侧用于计算平均水平变化的窗口。
#
# 有限回看窗口会带来一个需要明确说明的后果：`sessions_since_break` 的取值受回看范围限制。如果
# 窗口中没有突变，结果会报告无突变，意思是“过去五年内没有”，而不是“历史上从未发生”。

# %%
LOOKBACK = 1260  # 每次重拟合读取的交易时段数：约五年
REFIT_EVERY = 63  # 两次重拟合之间的交易时段数：约一个季度
LEVEL_WINDOW = 252  # 突变点两侧用于计算水平变化的平均交易时段数


def causal_break_features(series: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """沿样本时间向前重新拟合分段，只读取过去的数据。"""
    rows = []
    for stop in range(LOOKBACK, len(series), REFIT_EVERY):
        history = series[stop - LOOKBACK : stop]
        penalty = np.log(len(history)) * history.var()
        found = rpt.Pelt(model="l2", min_size=MIN_SEGMENT).fit(history).predict(pen=penalty)
        # 位置是相对于回看窗口起点的偏移量；最后一个位置是窗口末尾，不是突变点。
        found = [stop - LOOKBACK + position for position in found if position < LOOKBACK]

        last = max(found) if found else None
        row = {
            "timestamp": index[stop],
            "breaks_in_lookback": len(found),
            "break_detected": int(bool(found)),
            "sessions_since_break": stop - last if last is not None else np.nan,
            "level_shift_usd": np.nan,
        }
        if last is not None:
            before = series[max(0, last - LEVEL_WINDOW) : last]
            after = series[last : min(stop, last + LEVEL_WINDOW)]
            if len(before) and len(after):
                row["level_shift_usd"] = after.mean() - before.mean()
        rows.append(row)

    refits = pd.DataFrame(rows).set_index("timestamp")
    # 每次重拟合结果会用于下次重拟合前的所有交易时段，因此将季度结果向前填充到交易时段索引上。
    # 首次重拟合之前的交易时段保持为空：当时尚未进行拟合，向后填充会凭空产生数值。
    return refits.reindex(index, method="ffill")


break_features = causal_break_features(prices, dates)
display(break_features.dropna(how="all").head(10))

# %% [markdown]
# 将前几行与上方的事后分析图对照，就能看到二者的差异：全样本拟合识别到的突变，只有等到某次
# 重拟合的回看窗口包含该日期、且其后数据足以覆盖惩罚时，才会出现在表中。`sessions_since_break`
# 从当时可检测到的突变开始计数，因此模型在某日读取这个值时，读取的是当天早上就能计算出的信息。
# `level_shift_usd` 使用计算时序列的单位；对于未复权的价格水平，同一幅度的变化在 2008 年和
# 2024 年对应不同数值，因此模型若要跨整个样本读取该特征，应先对其缩放。
#
# `breaks_in_lookback` 可用于比较不同重拟合结果，但不能与上方全样本拟合的数量比较。惩罚值为样本量
# 对数乘以待分段序列的方差，因此其单位取决于对应窗口的方差。此处每次重拟合读取的交易时段数相同，
# 所以该列的数值可随时间比较；而全样本拟合按十九年方差为突变点定价，因此识别出的突变点少得多。
#
# 此构造有两个性质，同样适用于其他重拟合特征。各列在两次重拟合之间呈阶梯状变化，因此每日读取时，
# 模型一个季度内看到的数值都相同，其样本期内的变化幅度也远小于底层序列的日度波动。随着新数据到来，
# 突变点估计位置可能在下次重拟合时移动，因此该列表示滚动估计，而非事件记录。

# %% [markdown]
# <a id="monitoring-cusum-and-mosum"></a>
#
# ## 监控：CUSUM 和 MOSUM
#
# 序列分段利用已有样本离线回答“突变发生在哪里”；监控则随着新观测到来，在线回答“是否刚刚发生突变”。
# 以下两个统计量都将新数据与一段只估计一次的参考期比较。这段样本起始处的**预热期**被视作具有代表性，
# 此后不再重新估计。正是这一点保证了因果性：在任一后续日期，统计量只使用预热期和截至该日的观测。
#
# **累积和**（CUSUM）将各观测与参考均值的偏差累加。没有变化时，统计量会在零附近波动；发生偏移后，
# 它会持续朝偏移方向移动，因为此后的每个观测值都会加入总和。
#
# **移动和**（MOSUM）在截至当前日期的固定宽度窗口内累加相同偏差，并按参考期的尺度标准化：
#
# $$M_t = \frac{1}{\hat{\sigma}\sqrt{h}} \sum_{i=t-h+1}^{t} (x_i - \bar{x}_{\text{burn-in}})$$
#
# 移动和项数固定，因此只依赖最后 $h$ 个观测：每收到一个新值，窗口就移除一个旧值。这就是它与 CUSUM
# 的主要区别，也需要准确理解其效果。**暂时性**波动会在窗口移过后从统计量中消失，因此 MOSUM 可继续
# 监控下一个事件，也适用于估计突变发生时间。大小为 $\Delta$ 的**永久性**偏移不会消失，但也不会继续
# 累积：统计量的期望值会移至 $\Delta\sqrt{h}/\hat{\sigma}$，随后统计量围绕该值继续波动。若均值仍在
# 持续变化，统计量也会继续移动；因此固定窗口限制的是*恒定*偏移的影响，不是任意偏移的影响。

# %%
BURN_IN = 252  # 用于估计参考均值和尺度的交易时段数
MOSUM_BANDWIDTHS = [20, 50]


def cusum_and_mosum(series: np.ndarray, burn_in: int, bandwidths: list[int]) -> pd.DataFrame:
    """使用前 *burn_in* 个观测固定参考值，并计算两种监控统计量。"""
    reference_mean = series[:burn_in].mean()
    reference_std = series[:burn_in].std()
    deviations = series - reference_mean

    out = {"cusum": np.cumsum(deviations)}
    for bandwidth in bandwidths:
        moving = pd.Series(deviations).rolling(bandwidth).sum().to_numpy()
        out[f"mosum_{bandwidth}"] = moving / (reference_std * np.sqrt(bandwidth))

    frame = pd.DataFrame(out)
    frame.iloc[:burn_in] = np.nan  # 预热期用作参考，不是监控期
    return frame


monitoring = cusum_and_mosum(returns.to_numpy(), BURN_IN, MOSUM_BANDWIDTHS)
monitoring.index = returns.index

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(returns.index, returns.to_numpy(), linewidth=0.3, alpha=0.5, color=COLORS["blue"])
ax.set_title("SPY daily log return")
ax.set_ylabel("Percent")

ax = axes[1]
ax.plot(monitoring.index, monitoring["cusum"], linewidth=0.8, color=COLORS["blue"])
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_title("CUSUM keeps every deviation it has seen")
ax.set_ylabel("Cumulative percent")

ax = axes[2]
for bandwidth, color in zip(MOSUM_BANDWIDTHS, [COLORS["amber"], COLORS["blue"]]):
    ax.plot(
        monitoring.index,
        monitoring[f"mosum_{bandwidth}"],
        linewidth=0.8,
        color=color,
        alpha=0.8,
        label=f"{bandwidth}-session window",
    )
ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.5)
ax.set_title("MOSUM forgets everything outside its window")
ax.set_ylabel("Standardized sum")
ax.set_xlabel("Session")
ax.legend(fontsize=7, loc="lower left")

fig.suptitle(f"Two monitors against a {BURN_IN}-session reference")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. Top: SPY daily log returns, with visible "
    "bursts of large moves in 2008 and 2020. Middle: the CUSUM statistic, which turns "
    "sharply downward through 2008 and then stays far below zero for the remaining "
    "fifteen years without recovering. Bottom: two MOSUM series at twenty and fifty "
    "session windows, both oscillating around zero with sharp excursions at the crisis "
    "dates and a return to zero within a few months afterwards.",
)

# %% [markdown]
# 这两个面板展示了两种方法之间的权衡。CUSUM 会保留每次偏差，因此偏移会永久改变统计量的基线；
# 第二次偏移是在第一次偏移后的基线上衡量的，2008 年和 2020 年的变化都没有消失。MOSUM 只保留
# 窗口内的数据，某次偏移被窗口完全吸收后就不再累积，因而统计量仍可用于观察后续事件；但如果漂移过于
# 缓慢，以至于在 $h$ 个观测内无法显现，它便无法识别。这里的统计量回到零附近，是因为每次危机之后的
# 平均收益再次接近预热期均值，而不是因为统计量忘记了永久偏移。
#
# 窗口带宽也体现了同样的权衡：短窗口反应快，但仅由噪声引起的阈值穿越更多；长窗口更平稳，反应也更晚。
# 两者没有默认选项，应根据偏移持续多久后需要采取行动来设定。

# %% [markdown]
# <a id="part-2-break-detection-as-a-classification-problem"></a>
#
# # 第二部分：将突变检测视为分类问题
#
# ADIA Lab 结构突变挑战以第三种形式提出这一问题：给定一个序列和候选边界日期，判断数据生成过程
# 是否在该日期发生改变。输入为一个序列和一个日期，输出为一个概率。这一表述将问题转化为有监督学习：
# 检测器从标注样例中学习，而非由原假设推导；它也可以使用任何能够区分边界两侧的证据。
#
# 接下来的重点是特征。每项特征都概括边界前后窗口的差异；以下特征类别分别覆盖两个样本可能存在的四类
# 差异：位置、离散程度、分布形状，以及观测值对前一观测值的依赖关系。

# %% [markdown]
# <a id="labelled-examples"></a>
#
# ## 标注样例
#
# 真实突变样本稀少，突变日期也可能存在争议，因此检测器使用生成过程已知的序列进行训练。每个样例包含
# 500 个步骤，候选边界位于中点。一半样例在边界处没有变化，另一半样例则包含四种变化之一，每种变化
# 都由不同的特征类别负责识别。
#
# 下图展示了其中三种变化。第四种变化是每个数值对前一数值的依赖强度改变。图中省略该例，因为两面板均
# 无法显示它：它不会改变水平、离散程度或分布，只改变相同数值的排列顺序。这正说明五个特征类别中有一类
# 专门衡量依赖关系，其他类别无法捕捉这种变化。
#
# 为了在依赖关系变化时保持离散程度不变，生成器中有三处需要特别处理。系数为 $\phi$、创新项方差为
# 1 的一阶自回归序列，其边际方差为 $1/(1-\phi^2)$，因此提高 $\phi$ 也会增加离散程度；将创新项缩放为
# $\sqrt{1-\phi^2}$，可使突变两侧的边际方差均保持为 1。令 $\phi$ 小于 1，可确保两段序列都平稳。
# 此外，递推在整个序列上连续进行，并从满足平稳方差的随机初始值开始，而不是从零开始。若从零开始，
# 第 $i$ 步的方差为 $1 - \phi^{2i}$；若突变两侧分别重新启动，恰好会在待检验边界处产生方差瞬态，
# 这与样例设计目标不符。

# %%
N_EXAMPLES = 200
SERIES_LENGTH = 500
BREAK_TYPES = ["mean_shift", "var_shift", "trend_shift", "autocorr_shift"]
AR_PHI_BEFORE = 0.2  # 边界前的自回归系数；边界后的系数随变化幅度增大


def generate_break_series(
    n: int, break_type: str, magnitude: float = 1.0, seed: int | None = None
) -> np.ndarray:
    """生成长度为 *n* 的序列，在中点加入指定变化；也可以不加入变化。"""
    rng = np.random.RandomState(seed)
    mid = n // 2

    if break_type == "none":
        return rng.randn(n)
    if break_type == "mean_shift":
        return np.concatenate([rng.randn(mid), rng.randn(n - mid) + magnitude])
    if break_type == "var_shift":
        return np.concatenate([rng.randn(mid), rng.randn(n - mid) * (1 + magnitude)])
    if break_type == "trend_shift":
        steps = np.arange(n, dtype=float)
        before = 0.001 * steps[:mid]
        after = before[-1] + magnitude * 0.01 * (steps[mid:] - steps[mid])
        return np.concatenate([before, after]) + rng.randn(n) * 0.5
    if break_type == "autocorr_shift":
        phi_after = AR_PHI_BEFORE + 0.35 * magnitude
        values = np.zeros(n)
        values[0] = rng.randn()
        for i in range(1, n):
            phi = AR_PHI_BEFORE if i < mid else phi_after
            values[i] = phi * values[i - 1] + np.sqrt(1 - phi**2) * rng.randn()
        return values

    msg = f"Unknown break_type: {break_type}"
    raise ValueError(msg)


magnitude_rng = np.random.RandomState(SEED)
series_list = []
labels = []

for i in range(N_EXAMPLES):
    if i < N_EXAMPLES // 2:
        series_list.append(generate_break_series(SERIES_LENGTH, "none", seed=i))
        labels.append(0)
    else:
        break_type = BREAK_TYPES[(i - N_EXAMPLES // 2) % len(BREAK_TYPES)]
        magnitude = magnitude_rng.uniform(0.3, 2.0)
        series_list.append(
            generate_break_series(SERIES_LENGTH, break_type, magnitude=magnitude, seed=i)
        )
        labels.append(1)

labels = np.array(labels)
print(f"{N_EXAMPLES} examples: {(labels == 0).sum()} without a break, {(labels == 1).sum()} with")

# %%
fig, axes = plt.subplots(2, 4, figsize=FIGSIZE["dashboard_2x3"], sharex="row")

for column, break_type in enumerate(["none", *BREAK_TYPES[:3]]):
    example = generate_break_series(SERIES_LENGTH, break_type, magnitude=1.0, seed=99)
    mid = SERIES_LENGTH // 2

    ax = axes[0, column]
    ax.plot(example, linewidth=0.5, color=COLORS["blue"])
    ax.axvline(mid, color=COLORS["negative"], linestyle="--", alpha=0.7)
    ax.set_title(break_type.replace("_", " "))
    if column == 0:
        ax.set_ylabel("Value")

    ax = axes[1, column]
    ax.hist(example[:mid], bins=30, alpha=0.55, density=True, color=COLORS["blue"], label="Before")
    ax.hist(example[mid:], bins=30, alpha=0.55, density=True, color=COLORS["amber"], label="After")
    if column == 0:
        ax.set_ylabel("Density")
        ax.legend(fontsize=7)

axes[0, 0].set_xlabel("Step")
axes[1, 0].set_xlabel("Value")
fig.suptitle("Three of the four constructed changes, and a boundary with none")
show_with_alt(
    fig,
    "A two by four grid. The top row draws one example series per column with a dashed "
    "line at the midpoint boundary: no change, a level that steps up, a spread that "
    "widens, and a slope that steepens. The bottom row overlays the histogram of the "
    "values before the boundary on the histogram after it, so the level shift appears as "
    "two offset humps and the variance shift as one hump inside a wider one.",
)

# %% [markdown]
# <a id="family-1-where-the-two-windows-sit"></a>
#
# ## 特征类别 1：两个窗口的位置
#
# **Welch t 检验**比较两个均值，不假定两组样本的方差相同。在此处这一点很重要，因为突变往往会同时
# 改变均值和方差。检验先用于原始数值，再用于三种窗口宽度下的绝对值：取绝对值会将离散程度的变化
# 转化为水平变化，因此同一检验能够发现原始值对比会遗漏的方差变化。
#
# 然后使用 **Fisher 方法**合并三种窗口宽度下的结果，即对独立 p 值取对数后求和，生成一个综合 p 值。
# 该方法常用于判断一组较弱信号合在一起是否强于随机结果。此处的窗口彼此重叠，因此 p 值并不独立，
# 合并结果也不是经过校准的概率；这里将其作为特征使用，只要求该数值随证据强度单调变化。

# %%
FISHER_WINDOWS = [50, 100, 250]


def location_shift_features(series: np.ndarray, boundary: int) -> dict:
    """比较两个窗口的位置：对原始值及绝对值运行 Welch t 检验。"""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    t_stat, p_value = stats.ttest_ind(before, after, equal_var=False)
    features["welch_t_pval"] = p_value
    features["welch_t_stat"] = abs(t_stat)

    for window in FISHER_WINDOWS:
        width = min(window, len(before), len(after))
        if width < 10:
            features[f"local_t_abs_{window}"] = 0.5
            continue
        _, p_value = stats.ttest_ind(
            np.abs(before[-width:]), np.abs(after[:width]), equal_var=False
        )
        features[f"local_t_abs_{window}"] = p_value

    # 对同样的三个窗口使用 Fisher 方法，并设置下限以避免出现 log(0)。
    p_values = [max(features[f"local_t_abs_{w}"], 1e-300) for w in FISHER_WINDOWS]
    fisher_stat = -2 * sum(np.log(p) for p in p_values)
    features["fisher_location"] = stats.chi2.sf(fisher_stat, df=2 * len(p_values))

    pooled_std = np.sqrt((before.var() + after.var()) / 2)
    features["mean_diff_std"] = (
        abs(before.mean() - after.mean()) / pooled_std if pooled_std > 0 else 0.0
    )
    return features


# %% [markdown]
# <a id="family-2-how-spread-out-they-are"></a>
#
# ## 特征类别 2：两个窗口的离散程度
#
# 三项检验回答相同问题，但假设不同。比较方差比的 **F 检验**仅当两个样本都服从正态分布时才是精确的；
# 样本非正态时结果不可靠，而金融收益并不服从正态分布。**Levene 检验**比较各组相对组中心的平均
# 绝对偏差，对非正态样本仍较稳健。**Fligner-Killeen 检验**在比较前先对偏差排序，因此最大观测值的
# 大小不会单独左右结果。金融数据应主要解读后两项检验；仍保留三项，是因为分类器可以学习它们出现
# 分歧的情况。


# %%
def scale_shift_features(series: np.ndarray, boundary: int) -> dict:
    """比较两个窗口的离散程度：方差比、Levene 检验和 Fligner 检验。"""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    var_before = max(before.var(ddof=1), 1e-10)
    var_after = max(after.var(ddof=1), 1e-10)
    features["var_ratio"] = var_after / var_before
    features["log_var_ratio"] = abs(np.log(features["var_ratio"]))

    # F 统计量将较大的方差置于分子，因此自由度须按方差较大的样本对应设置；若始终使用固定顺序，
    # 每当第二个窗口更安静时，计算出的尾部概率就会错误。
    if var_after >= var_before:
        f_stat, df_numerator, df_denominator = (
            var_after / var_before,
            len(after) - 1,
            len(before) - 1,
        )
    else:
        f_stat, df_numerator, df_denominator = (
            var_before / var_after,
            len(before) - 1,
            len(after) - 1,
        )
    f_pval = 2 * stats.f.sf(f_stat, df_numerator, df_denominator)
    features["f_test_pval"] = f_pval
    features["neg_log10_f_pval"] = -np.log10(max(f_pval, 1e-300))

    features["fligner_pval"] = stats.fligner(before, after).pvalue
    features["levene_pval"] = stats.levene(before, after).pvalue
    return features


# %% [markdown]
# <a id="family-3-what-shape-they-are"></a>
#
# ## 特征类别 3：两个窗口的分布形状
#
# 即使均值和方差不变，突变仍可能改变分布，因此此类别对完整样本进行比较。**Kolmogorov-Smirnov**
# 统计量是两个累积分布之间的最大差值。**Jensen-Shannon 散度**和 **Hellinger 距离**均用于衡量
# 两个直方图的差异：前者衡量把一个分布当作另一个分布时的信息损失，后者以几何方式衡量差异。两者
# 都有界，因此可用于不同序列之间比较。**Wasserstein 距离**表示将一个分布移动为另一个分布所需的成本；
# 与前面三种度量不同，它会随概率质量需要移动的距离增加，并保留数据本身的单位。


# %%
def distribution_shift_features(series: np.ndarray, boundary: int, n_bins: int = 50) -> dict:
    """将两个窗口作为分布进行比较：KS、Jensen-Shannon、Hellinger 和 Wasserstein 距离。"""
    features = {}
    before = series[:boundary]
    after = series[boundary:]

    ks = stats.ks_2samp(before, after)
    features["ks_stat"] = ks.statistic
    features["ks_pval"] = ks.pvalue

    # 以下三种差异度量基于分布定义，因此两个窗口使用同一组区间划分；归一化前将每个直方图频数的
    # 下限设为一个非零值。
    edges = np.linspace(series.min() - 0.1, series.max() + 0.1, n_bins + 1)
    before_hist = np.histogram(before, bins=edges)[0] + 1e-10
    after_hist = np.histogram(after, bins=edges)[0] + 1e-10
    before_hist = before_hist / before_hist.sum()
    after_hist = after_hist / after_hist.sum()

    features["jsd"] = jensenshannon(before_hist, after_hist) ** 2
    features["hellinger"] = np.sqrt(1 - np.sum(np.sqrt(before_hist * after_hist)))
    features["wasserstein"] = stats.wasserstein_distance(before, after)
    return features


# %% [markdown]
# <a id="family-4-how-each-observation-depends-on-the-last"></a>
#
# ## 特征类别 4：每项观测对上一项观测的依赖关系
#
# 两个窗口即使在上述所有分布统计量上相同，排列顺序仍可能不同，因为分布本身不描述序列关系。一阶
# 自相关反映数值本身的顺序；平方值的一阶自相关则反映大幅变动是否聚集，这正是波动率状态变化时会改变
# 的依赖关系。


# %%
def dependence_shift_features(series: np.ndarray, boundary: int) -> dict:
    """比较边界两侧数值及其平方值的一阶依赖关系。"""

    def lag_one(window: np.ndarray) -> float:
        if len(window) < 3 or window.std() == 0:
            return 0.0
        return float(np.corrcoef(window[:-1], window[1:])[0, 1])

    before = series[:boundary]
    after = series[boundary:]

    features = {
        "autocorr_pre": lag_one(before),
        "autocorr_post": lag_one(after),
        "sq_autocorr_diff": abs(lag_one(after**2) - lag_one(before**2)),
    }
    features["autocorr_diff"] = abs(features["autocorr_post"] - features["autocorr_pre"])
    return features


# %% [markdown]
# <a id="family-5-does-the-data-agree-on-where-the-boundary-is"></a>
#
# ## 特征类别 5：数据是否支持候选边界
#
# 上述四类特征将边界视为已知，并检验边界处发生了什么变化。本类别直接检验候选边界：运行一个可自行
# 选择任意日期的变点检测器，再衡量其检测结果与候选日期的距离。如果候选日期确实有突变，两个检测器
# 都应将结果指向该日期；若序列没有突变，其结果则可能落在任意位置。


# %%
def alignment_features(series: np.ndarray, boundary: int) -> dict:
    """衡量自由估计的变点位置与候选边界的接近程度。"""
    features = {}
    n = len(series)

    cusum = np.cumsum(series - series.mean())
    cusum_position = int(np.argmax(np.abs(cusum)))
    features["cusum_dist_to_boundary"] = abs(cusum_position - boundary) / n
    features["cusum_max"] = abs(cusum[cusum_position]) / (series.std() * np.sqrt(n))

    # 序列分段属于优化过程，对于较短且近似恒定的序列可能不返回结果；距离归一化后的最大值为 1。
    try:
        found = rpt.Pelt(model="l2", min_size=20).fit(series).predict(pen=np.log(n) * series.var())
        found = [position for position in found if position < n]
    except (ValueError, RuntimeError):
        found = []
    features["ruptures_dist_to_boundary"] = (
        min(abs(position - boundary) for position in found) / n if found else 1.0
    )
    return features


# %% [markdown]
# <a id="the-feature-matrix"></a>
#
# ## 特征矩阵
#
# 每类特征都是序列和边界的函数，因此特征矩阵是将五类函数应用于每个样例后的结果。通过相同函数生成
# “特征列到类别”的映射，而不是手动输入映射，可确保下方的特征贡献图在某类新增或减少特征列时仍然准确。

# %%
FEATURE_FAMILIES = {
    "location": location_shift_features,
    "scale": scale_shift_features,
    "distribution": distribution_shift_features,
    "dependence": dependence_shift_features,
    "alignment": alignment_features,
}


def compute_all_break_features(series: np.ndarray, boundary: int) -> dict:
    """对一个序列和一个候选边界计算全部类别的特征。"""
    features = {}
    for family in FEATURE_FAMILIES.values():
        features.update(family(series, boundary))
    return features


X = (
    pd.DataFrame([compute_all_break_features(series, len(series) // 2) for series in series_list])
    .replace([np.inf, -np.inf], np.nan)
    .fillna(0)
)
y = labels

column_family = {
    column: name
    for name, family in FEATURE_FAMILIES.items()
    for column in family(series_list[0], SERIES_LENGTH // 2)
}

print(f"Feature matrix: {X.shape[0]} examples, {X.shape[1]} columns")
display(
    pd.Series(column_family)
    .groupby(lambda column: column_family[column])
    .apply(lambda group: ", ".join(group.index))
    .rename("columns")
    .to_frame()
)
display(X.head())

# %% [markdown]
# <a id="classification"></a>
#
# ## 分类
#
# 梯度提升树集成将各特征列组合起来，适用于此任务：各特征类别的结果会依突变类型而不同，这体现了
# 类别之间的交互；树模型能够表示这些交互，而不必预先指定搜索位置。通过五折交叉验证计算分数，并用
# 同一组折生成折外概率以绘制 ROC 曲线，因此每个样例的评分都来自未见过该样例的模型。

# %%
CV_FOLDS = 5

classifier = LGBMClassifier(n_estimators=100, max_depth=3, random_state=SEED, verbose=-1)
cv_auc = cross_val_score(classifier, X, y, cv=CV_FOLDS, scoring="roc_auc")
out_of_fold = cross_val_predict(classifier, X, y, cv=CV_FOLDS, method="predict_proba")[:, 1]

classifier.fit(X, y)
importances = pd.Series(classifier.feature_importances_, index=X.columns).sort_values()

print(
    f"{CV_FOLDS}-fold cross-validated AUC: {cv_auc.mean():.4f} (standard deviation {cv_auc.std():.4f})"
)

# %%
fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
top = importances.tail(15)
ax.barh(top.index, top.to_numpy(), color=COLORS["blue"])
ax.set_title("Which columns the trees split on")
ax.set_xlabel("Split count")
ax.tick_params(axis="y", labelsize=6)

ax = axes[1]
false_positive, true_positive, _ = roc_curve(y, out_of_fold)
ax.plot(false_positive, true_positive, linewidth=2, color=COLORS["blue"])
ax.plot([0, 1], [0, 1], linestyle="--", linewidth=0.5, color=COLORS["neutral"])
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Out-of-fold separation")

fig.suptitle("Constructed breaks are easy; the score belongs to the construction")
show_with_alt(
    fig,
    "Two panels. Left: a horizontal bar chart of the fifteen most-split feature columns, "
    "led by the absolute-value t-test at the widest window and by the autocorrelation of "
    "the window after the boundary. Right: the out-of-fold ROC curve, which rises to the "
    "top left corner and runs flat along the top, far above the diagonal chance line.",
)

# %% [markdown]
# 该分数描述的是用于测量的样例，而这些样例本就是为呈现特征要检测的变化而构造的。因此，分数只能
# 说明各部分连接正常，不能说明同一检测器在市场序列上的表现；最后一节会对此进行检验。

# %% [markdown]
# <a id="which-family-carries-the-signal"></a>
#
# ## 哪一类特征包含信号
#
# 按特征类别加总决策树的切分次数，可以看到树模型在哪里进行了切分。结果只适用于这些样例：生成器
# 以相同比例产生四种突变，因此即使某类特征对其中一种变化非常有效，若它只能识别这一种，也最多只能
# 承担四分之一的检测任务。

# %%
family_totals = importances.groupby(importances.index.map(column_family)).sum().sort_values()

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(family_totals.index, family_totals.to_numpy(), color=COLORS["blue"])
add_message_title(
    ax,
    "Location leads the splits and every family gets used",
    subtitle="Total LightGBM split count per family, over the constructed examples",
)
ax.set_xlabel("Split count")
show_with_alt(
    fig,
    "A horizontal bar chart of five feature families ordered by total split count. "
    "Location is much the longest bar, followed by dependence and distribution, with "
    "scale and alignment short but not zero.",
)

# %% [markdown]
# <a id="the-same-detector-on-market-data"></a>
#
# ## 在市场数据上使用同一检测器
#
# 重要的检验是：用构造的突变样例训练出的检测器能否迁移到市场数据。下方各时期取指定日期两侧数量
# 相等的交易时段，并将该日期作为候选边界评分。三个日期对应公认的市场事件；另外三个是年中平静日期，
# 其附近没有类似事件。

# %%
PERIOD_SESSIONS = 250

PERIODS = [
    ("2008-09-15", "2008 credit crisis"),
    ("2020-03-11", "2020 shutdown"),
    ("2011-08-05", "2011 US downgrade"),
    ("2015-06-15", "mid-2015"),
    ("2017-06-15", "mid-2017"),
    ("2019-06-15", "mid-2019"),
]


def features_around(series: pd.Series, center_date: str, label: str) -> dict[str, Any] | None:
    """计算候选边界 *center_date* 的突变特征；日期以交易时段计。"""
    position = int(series.index.searchsorted(pd.Timestamp(center_date)))
    start = max(0, position - PERIOD_SESSIONS)
    stop = min(len(series), position + PERIOD_SESSIONS)
    window = series.iloc[start:stop].to_numpy()
    if len(window) < 100:
        return None

    features = compute_all_break_features(window, position - start)
    features["period"] = label
    features["sessions"] = len(window)
    return features


period_df = pd.DataFrame(
    [
        features
        for date, label in PERIODS
        if (features := features_around(returns, date, label)) is not None
    ]
)
period_df["break_probability"] = classifier.predict_proba(
    period_df[X.columns].replace([np.inf, -np.inf], np.nan).fillna(0)
)[:, 1]

display(
    period_df[
        ["period", "sessions", "ks_stat", "jsd", "wasserstein", "var_ratio", "break_probability"]
    ]
)

# %%
ordered = period_df.sort_values("break_probability")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(ordered["period"], ordered["break_probability"], color=COLORS["blue"], alpha=0.85)
ax.set_xlabel("Break probability")
ax.set_xlim(0, 1)
add_message_title(
    ax,
    "The detector calls almost every market window a break",
    subtitle=f"{PERIOD_SESSIONS} SPY sessions either side of each date, scored by the "
    "classifier fitted above",
)
show_with_alt(
    fig,
    "A horizontal bar chart of six SPY windows ordered by the probability the detector "
    "assigns them. Four bars reach the right-hand edge at close to certainty, one of them "
    "a quiet mid-year date; a fifth stops just short of the edge; and the last is too "
    "short to see.",
)

# %%
quiet = period_df[period_df["period"].str.startswith("mid-")]
flagged = int((quiet["break_probability"] > 0.5).sum())
print(f"Quiet windows scored above one half: {flagged} of {len(quiet)}")
print(
    "Widest distributional gap among the quiet windows: "
    f"{quiet['wasserstein'].max():.3f}, against "
    f"{period_df.loc[~period_df.index.isin(quiet.index), 'wasserstein'].max():.3f} "
    "among the crisis windows"
)

# %% [markdown]
# 检测器的代码没有错误，特征也并非无用：表中的分布统计量对不同时期的排序合理，危机窗口在相同度量
# 上的差异比平静窗口更大。问题出在概率校准，原因可追溯到训练集。训练样例长度为 500，方差恒定，
# 并在中点发生一次给定幅度的变化。而真实指数的 500 个交易时段中，在出现人们所称的危机之前，往往已
# 包含十余次幅度相近的变化，因此在该检测器看来，几乎所有真实窗口都像正类样例。
#
# 这一教训并不限于本例。有监督检测器从标签继承正类定义，而合成标签根据构造方式而非实际后果来定义
# 正类。可采用两种办法：根据带日期的事件标注真实历史，从而得到可讨论的定义；或者不使用概率输出，
# 直接将特征列交给下游模型。本章其余基于模型的特征通常采用后一方式。

# %% [markdown]
# <a id="the-same-statistics-as-polars-expressions"></a>
#
# ## 将相同统计量实现为 Polars 表达式
#
# 上述函数接收 NumPy 数组和一个边界，适合为候选日期评分。生产特征的形态相反：在一个长面板中，
# 每项统计量对应一列，并在滚动窗口上重新计算。`ml4t.engineer` 提供了可在同一面板上使用的 Polars
# 表达式；本章其余内容也使用该面板。
#
# `coefficient_of_variation` 是标准差除以均值绝对值，因此只适用于均值不接近零的序列。日收益的均值
# 几乎为零，会导致比率急剧增大；此处改为对绝对收益计算该值，因为其均值确定为正，结果可解读为变动
# 幅度的相对变异程度。

# %%
ENGINEER_WINDOWS = {"short": 50, "long": 100}

engineered = (
    spy.with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
    .with_columns(
        cv_abs_return=coefficient_of_variation(
            pl.col("returns").abs(), window=ENGINEER_WINDOWS["short"]
        ),
        kl_divergence=rolling_kl_divergence("returns", window=ENGINEER_WINDOWS["long"]),
        wasserstein=rolling_wasserstein("returns", window=ENGINEER_WINDOWS["long"]),
        drift=rolling_drift("returns", window=ENGINEER_WINDOWS["long"]),
    )
)

display(
    engineered.select(["cv_abs_return", "kl_divergence", "wasserstein", "drift"])
    .drop_nulls()
    .describe()
    .to_pandas()
)

# %% [markdown]
# 每列都比较近期窗口与其前一个窗口，因此这些列共同构成上方分布类特征的滚动版本，可在任一交易时段
# 读取而无需重新拟合。这使它们可以和监控统计量一起用作连续输入，正是前两节提示中推荐的形式。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **单突变检验和序列分段回答不同问题。** Zivot-Andrews 检验假设并估计一个日期；序列分段则最小化
#    成本，并按惩罚或指定数量返回若干日期。二者都不报告真实的突变数量，因为它们都无法直接得知该数量。
# 2. **全样本检测到的突变不能直接作为特征。** 应随样本时间前移重新拟合检测器，确保每个值都只依赖
#    之前的数据；因果特征列会更粗略，也会随着历史数据积累而更新。
# 3. **CUSUM 和 MOSUM 在保留历史信息与便于解读之间权衡。** 累积统计量保留所有偏差，因此不会重置；
#    移动统计量会忘记窗口以外的信息，可继续用于观察下一次突变。两者都需要固定而非重新估计的参考期，
#    才能保证因果性。
# 4. **五类特征覆盖两个窗口之间可能出现的差异**：位置、离散程度、分布形状、数值对上一观测值的依赖，
#    以及自由变点检测器是否支持候选边界。只读取一类特征的检测器，只能识别该类特征敏感的突变。
# 5. **学习型检测器从标签继承突变定义。** 用构造样例训练，它就能区分构造样例；用于市场窗口时，
#    同一模型输出的概率没有可解释的阈值，不过底层统计量仍能合理地给窗口排序。
#
# **已知局限。** 分类部分在相同的构造分布上训练和评估，因此其交叉验证分数不能说明模型在市场数据上的
# 表现。因果特征按季度重新拟合，这是成本方面的选择，而非统计学要求；若突变刚好发生在一次重拟合之后，
# 最多可能延迟一个季度才被发现。监控统计量也没有设置决策阈值：是否应在越过阈值时采取行动，取决于
# 误报成本，而本 Notebook 没有足够信息回答这一问题。
#
# **前一篇**：`01_visual_diagnostics`，介绍平稳性检验。
# **下一篇**：`03_fractional_differencing`，介绍在达到平稳性的同时保留水平信息。
