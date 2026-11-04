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
# <a id="spectral-and-wavelet-features"></a>
#
# # 频谱与小波特征
#
# **第 9 章 | 第 9.2 节**
#
# **Docker 镜像**：`ml4t`
#
# 前面介绍的方法都是根据序列随时间的变化来描述它。**频谱**方法则根据序列的组成描述它：不同频率、
# 不同强度的振荡之和。关注的问题从“水平将走向何处”，转为“有多少变动发生在周周期，有多少发生在
# 季度周期”；一些在价格图中看不见的信息，在频谱分解中会很明显。
#
# **学习目标**
#
# - 将收益序列拆分为不同时间尺度的成分，并判断哪些尺度承载了大部分变化。
# - 说明为何标准分解结果不能直接用作特征，并将其揭示的信息转为可因果计算的滚动统计量。
# - 计算滚动窗口的频率组成，并将其转为特征列：总变动量、最强振荡对应的周期、频率能量的分散程度，
#   以及最慢频带所占比例。
# - 通过对重叠片段取平均，更稳定地估计相同频率组成，并将结果读作频率随时间变化的图像。
# - 识别某个频谱指标何时只是已有指标的缩放形式。
#
# **书中对应内容**
#
# 第 9 章第 9.2 节（转换信号以揭示隐藏结构）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics` 了解平稳性，因为频谱只有对平稳序列才有意义：若序列性质随时间改变，
# 其频率组成会混合并不属于同一状态的多个时期。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""频谱与小波特征：频域特征工程。"""

import importlib
import logging
from datetime import datetime
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from matplotlib.colors import LinearSegmentedColormap
from ml4t.engineer.features.ml import fourier_features, rolling_entropy
from ml4t.engineer.logging import setup_logging
from scipy.signal import welch

from data import load_etfs
from utils.style import COLORS, FIGSIZE, show_with_alt

setup_logging(level=logging.ERROR)  # 屏蔽逐次调用的耗时提示，仅保留结果

pywt = cast(Any, importlib.import_module("pywt"))

# 为唯一的热图设置顺序色阶，颜色来自调色板，明度沿单一方向由浅至深变化，并能适应灰度打印。
SPECTRUM_CMAP = LinearSegmentedColormap.from_list(
    "ml4t_spectrum", [COLORS["bg_light"], COLORS["amber"], COLORS["copper"], COLORS["blue"]]
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %% [markdown]
# <a id="the-series"></a>
#
# ## 序列
#
# 使用十年期的 SPY 日收益，而非价格。频谱会将序列分解为围绕常数水平的振荡；价格不存在可供振荡的
# 常数水平，因此其频谱会被趋势主导，无法揭示其他信息。

# %%
etfs = load_etfs(symbols=["SPY"])
spy = etfs.select(["timestamp", "close"]).sort("timestamp")

START = datetime.strptime(START_DATE, "%Y-%m-%d")
END = datetime.strptime(END_DATE, "%Y-%m-%d")
spy = spy.filter((pl.col("timestamp") >= START) & (pl.col("timestamp") <= END))
spy = spy.with_columns(returns=pl.col("close").pct_change()).drop_nulls()

spy_pd = spy.to_pandas().set_index("timestamp")
returns = spy_pd["returns"].to_numpy(dtype=float, copy=True)
prices = spy_pd["close"].to_numpy(dtype=float, copy=True)
sessions = spy_pd.index

print(f"SPY: {len(spy_pd):,} sessions ({sessions.min().date()} to {sessions.max().date()})")

# %% [markdown]
# <a id="part-1-wavelets-and-why-they-stay-in-the-research-notebook"></a>
#
# # 第一部分：小波及其仅用于研究的原因
#
# **小波分解**将序列拆为时间尺度逐级翻倍的成分。第一层细节项包含变化最快的部分，第二层包含速度约
# 慢一倍的变化，依此类推；最后剩下的是最慢的变动。对日频数据使用五层分解时，各成分大致对应 2 至 4、
# 4 至 8、8 至 16、16 至 32、32 至 64 个交易时段，以及更慢的所有变动。
#
# 该分解只用于分析、不直接作为特征，原因在于它的构造方式。离散小波变换会在完整序列上正向和反向
# 运行滤波器，因此任一交易时段的成分值都会依赖该时段之后的数据。所有分解成分均非因果；基于此训练的
# 模型会读取自己的未来。此分解的用途是确定哪些尺度值得构造因果特征，本部分后半段将据此展开。

# %% [markdown]
# <a id="three-wavelet-families"></a>
#
# ## 三种小波族
#
# **小波族**决定变换所使用的滤波器形状。下方三种小波在滤波器长度和对称程度上不同，因此需要权衡
# 时间定位与频率定位：滤波器越长，频率区分越清晰，但突发事件也会被分散到更多交易时段。

# %%
WAVELET_FAMILIES = {"db6": "Daubechies-6", "sym6": "Symlet-6", "coif3": "Coiflet-3"}
DEFAULT_WAVELET = "db6"
DECOMPOSITION_LEVELS = 5

display(
    pd.DataFrame(
        [
            {
                "wavelet": name,
                "code": code,
                "filter length": pywt.Wavelet(code).dec_len,
                "vanishing moments": pywt.Wavelet(code).vanishing_moments_psi,
                "symmetry": pywt.Wavelet(code).symmetry,
            }
            for code, name in WAVELET_FAMILIES.items()
        ]
    )
)


# %%
def wavelet_decompose(signal: np.ndarray, wavelet: str, level: int) -> dict[str, np.ndarray]:
    """将 *signal* 按尺度拆分为多个成分。该方法非因果，会读取整个序列。"""
    coefficients = pywt.wavedec(signal, wavelet, level=level)

    components = {
        f"A{level}": pywt.upcoef("a", coefficients[0], wavelet, level=level, take=len(signal))
    }
    for i, detail in enumerate(coefficients[1:], 1):
        components[f"D{level - i + 1}"] = pywt.upcoef(
            "d", detail, wavelet, level=level - i + 1, take=len(signal)
        )
    return components


SCALE_LABELS = {
    "D1": "D1, 2 to 4 sessions",
    "D2": "D2, 4 to 8 sessions",
    "D3": "D3, 8 to 16 sessions",
    "D4": "D4, 16 to 32 sessions",
    "D5": "D5, 32 to 64 sessions",
    "A5": "A5, slower than 64 sessions",
}

decomposition = wavelet_decompose(returns, DEFAULT_WAVELET, DECOMPOSITION_LEVELS)

# %% [markdown]
# 下方面板及后续方差图均按尺度从快到慢排列，因此这里显式指定顺序。若按成分名称的字母顺序排列，
# 因为 `A` 排在 `D` 之前，最慢的尺度反而会排在最前面。

# %%
ordered_scales = [f"D{level}" for level in range(1, DECOMPOSITION_LEVELS + 1)] + [
    f"A{DECOMPOSITION_LEVELS}"
]
fig, axes = plt.subplots(len(ordered_scales) + 1, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

axes[0].plot(sessions, returns, linewidth=0.3, alpha=0.7, color=COLORS["neutral"])
axes[0].set_title("Returns")
for ax, name in zip(axes[1:], ordered_scales):
    ax.plot(sessions, decomposition[name], linewidth=0.5, color=COLORS["blue"])
    ax.set_title(SCALE_LABELS[name])
axes[-1].set_xlabel("Session")

fig.suptitle(f"The same returns split across {DECOMPOSITION_LEVELS} doubling time scales")
show_with_alt(
    fig,
    "Seven stacked panels sharing a time axis. The top is the SPY daily return series. "
    "Below it, one panel per scale from the fastest to the slowest: the fast panels look "
    "like the return series itself and carry most of its amplitude, and each successive "
    "panel is smoother and smaller, with the slowest panel a gentle wave close to zero. "
    "Every panel but the slowest widens sharply in early 2020, and the slowest makes its "
    "largest excursion there.",
)

# %% [markdown]
# <a id="which-scales-carry-the-movement"></a>
#
# ## 哪些尺度承载了这些变动
#
# 各分解成分相加后会还原原始序列，因此其方差可以表示收益总变动在不同时间尺度上的分布。这正是该
# 分解要得到的主要结果。

# %%
scale_variance = pd.DataFrame(
    [
        {
            "scale": SCALE_LABELS[name],
            "share of return variance, percent": 100
            * np.var(decomposition[name])
            / np.var(returns),
        }
        for name in ordered_scales
    ]
)
display(scale_variance)

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(
    scale_variance["scale"],
    scale_variance["share of return variance, percent"],
    color=COLORS["blue"],
)
ax.invert_yaxis()
ax.set_xlabel("Percent of return variance")
ax.set_title("Most of the variation of daily returns is at the fastest scale")
show_with_alt(
    fig,
    "A horizontal bar chart of six wavelet scales ordered from fastest at the top to "
    "slowest at the bottom. The fastest scale's bar is much the longest and each "
    "successive bar is shorter, with the slowest two barely visible.",
)

# %% [markdown]
# <a id="do-the-families-disagree"></a>
#
# ## 不同小波族的结果是否有差异？
#
# 选择哪种小波族往往是首先会被问到、但在这里影响最小的决定。比较三种小波族的最快和最慢成分，可以
# 看出这一选择在哪些情况下会产生影响、哪些情况下不会。

# %%
fig, axes = plt.subplots(len(WAVELET_FAMILIES), 2, figsize=FIGSIZE["grid_3x2"], sharex=True)

for row, (code, name) in enumerate(WAVELET_FAMILIES.items()):
    components = wavelet_decompose(returns, code, DECOMPOSITION_LEVELS)
    axes[row, 0].plot(
        sessions, components[f"A{DECOMPOSITION_LEVELS}"], linewidth=0.8, color=COLORS["blue"]
    )
    axes[row, 0].set_title(f"{name}: slowest component")
    axes[row, 1].plot(sessions, components["D1"], linewidth=0.3, alpha=0.7, color=COLORS["copper"])
    axes[row, 1].set_title(f"{name}: fastest component")

axes[-1, 0].set_xlabel("Session")
axes[-1, 1].set_xlabel("Session")
fig.suptitle("The family barely moves the slow component")
show_with_alt(
    fig,
    "A three by two grid, one row per wavelet family. The left column shows the slowest "
    "component under each family and the three panels are almost identical. The right "
    "column shows the fastest component and the three differ visibly in their fine detail "
    "while agreeing on where the large excursions are.",
)

# %% [markdown]
# 三种小波族的慢成分几乎相同，而快成分在细节上有所不同。这一结果符合预期：慢成分覆盖数百个交易时段，
# 因此十二抽头或十八抽头滤波器的形状差异会被平均掉；快成分仅跨几个交易时段，滤波器形状对其影响更大。
# 真正重要的是分解层数，因为它决定了“慢”的含义。

# %% [markdown]
# <a id="from-a-scale-to-a-feature-that-can-be-computed"></a>
#
# ## 从尺度构造可计算的特征
#
# 每个尺度都对应一段周期范围，与其长度大致相同的滚动窗口能以因果方式覆盖相同范围。下表检查计算成本
# 更低的因果版本能够在多大程度上跟踪计算成本更高的非因果版本：对每个尺度，计算对应窗口内收益滚动
# 标准差与该尺度成分绝对值滚动均值之间的相关性。
#
# 高相关性表示滚动统计量捕捉到了分解结果在该尺度上的信息，而且模型可以使用这一滚动统计量。

# %%
SCALE_TO_WINDOW = {"D1": 3, "D2": 5, "D3": 10, "D4": 21, "D5": 63, "A5": 126}


def trailing(values: np.ndarray, window: int, statistic) -> np.ndarray:
    """对每个交易时段之前的 *window* 个时段计算 *statistic*；窗口未满时返回 NaN。"""
    out = np.full(len(values), np.nan)
    for t in range(window, len(values)):
        out[t] = statistic(values[t - window : t])
    return out


proxy_rows = []
for scale, window in SCALE_TO_WINDOW.items():
    causal = trailing(returns, window, np.std)
    scale_size = trailing(np.abs(decomposition[scale]), window, np.mean)
    both = ~np.isnan(causal) & ~np.isnan(scale_size)
    proxy_rows.append(
        {
            "scale": scale,
            "rolling window, sessions": window,
            "correlation with the scale's size": np.corrcoef(causal[both], scale_size[both])[0, 1],
        }
    )

display(pd.DataFrame(proxy_rows))

# %% [markdown]
# <a id="part-2-the-frequency-content-of-a-moving-window"></a>
#
# # 第二部分：滚动窗口中的频率组成
#
# **离散傅里叶变换**将有限序列表示为一组正弦波之和，每个频率都能在序列长度内完整出现整数次，
# 并计算各频率成分的含量。将其用于滚动窗口时，因果性由构造方式保证：某交易时段的值只使用该窗口内
# 的数据，不使用之后的信息。
#
# 每个窗口的**功率谱**会给出四项量，用于描述各频率的强度：
#
# - **频谱能量**：所有频率的总强度。
# - **主导周期**：最强振荡的周期长度。
# - **频谱熵**：强度在各频率间的均匀程度。当各频率贡献大致相同时，熵值较高，类似噪声；当单一振荡
#   占主导时，熵值较低。
# - **低频比率**：窗口能够分辨的两个最慢振荡所占的总能量比例。
#
# 熵值除以该窗口频率数量所能达到的最大值，使其范围处于 0 至 1，可跨窗口长度比较。若不做这一步，
# 较长窗口中可分配能量的频率更多，熵值会仅因这一原因而更高。
#
# 累加功率时需要处理一个细节：实数序列的每个频率都与其负频率成对，而 `rfft` 每对只返回一次；常数项
# 没有对应频率，在偶数窗口长度下，最高频率也没有对应频率。因此，偶数窗口要将最高频率区间的权重减半，
# 这样总功率才会等于窗口本身的能量，与窗口长度无关。


# %%
def rolling_fft_features(
    signal: np.ndarray, window: int, target_periods: list[int]
) -> dict[str, np.ndarray]:
    """对每个交易时段之前 *window* 个时段的频谱进行汇总。"""
    n = len(signal)
    names = ["spectral_energy", "dominant_period", "spectral_entropy", "low_freq_ratio"]
    out = {name: np.full(n, np.nan) for name in names}
    out.update({f"energy_period_{p}": np.full(n, np.nan) for p in target_periods})
    out["valid"] = np.zeros(n, dtype=bool)

    frequencies = np.fft.rfftfreq(window)
    # 窗口能够分辨的两个最慢振荡。按频率区间数量而非日历周期定义频带，可确保任意窗口长度下频带均非空。
    slow_band = (frequencies > 0) & (frequencies < 3.0 / window)

    for t in range(window, n):
        segment = signal[t - window : t]
        power = np.abs(np.fft.rfft(segment - segment.mean())) ** 2
        if window % 2 == 0:
            power[-1] *= 0.5  # 未配对的最高频率区间，详见函数上方的说明
        total = power[1:].sum()
        if total <= 0:
            continue

        out["spectral_energy"][t] = total
        out["dominant_period"][t] = 1.0 / frequencies[np.argmax(power[1:]) + 1]

        share = power[1:] / total
        share = share[share > 0]
        out["spectral_entropy"][t] = -np.sum(share * np.log(share)) / np.log(len(power) - 1)

        out["low_freq_ratio"][t] = power[slow_band].sum() / total

        for period in target_periods:
            centre = int(np.argmin(np.abs(frequencies - 1.0 / period)))
            out[f"energy_period_{period}"][t] = power[max(1, centre - 1) : centre + 2].sum()

        out["valid"][t] = True
    return out


# %%
FFT_WINDOW = 63  # 每个窗口的交易时段数：约一个季度
TARGET_PERIODS = [5, 21, 63]  # 一周、一个月、一个季度的交易时段数

fft_out = rolling_fft_features(returns, FFT_WINDOW, TARGET_PERIODS)
covered = fft_out["valid"]

# %% [markdown]
# <a id="one-of-the-four-is-not-a-new-feature"></a>
#
# ## 四项指标中有一项并非新特征
#
# 阅读四列之前，先检查第一列代表什么。Parseval 定理指出，片段总功率等于该片段数值相对其均值的平方
# 偏差之和，因此窗口的频谱能量等于该窗口方差乘以一个仅取决于窗口长度的常数。它完全不包含频率信息。
#
# 此处分别使用奇数和偶数两种窗口长度进行验证，因为该恒等式涉及 Nyquist 区间的处理：实数变换中，每个
# 频率都与其负频率成对；偶数窗口下的最高频率没有对应项，因此若对其按完整权重计入，总和就会产生依赖
# 数据的项。

# %%
parseval_rows = []
for window in [FFT_WINDOW, FFT_WINDOW + 1]:
    energy = rolling_fft_features(returns, window, TARGET_PERIODS)["spectral_energy"]
    variance = trailing(returns, window, np.var)
    usable = ~np.isnan(energy) & ~np.isnan(variance)
    ratio = energy[usable] / variance[usable]
    parseval_rows.append(
        {
            "window": window,
            "length": "odd" if window % 2 else "even",
            "correlation with the variance": np.corrcoef(energy[usable], variance[usable])[0, 1],
            "mean ratio": ratio.mean(),
            "spread of the ratio": ratio.std(),
            "half the squared window": window**2 / 2,
        }
    )
display(pd.DataFrame(parseval_rows))

# %% [markdown]
# 两种窗口长度下，二者相关性均为 1，且比率是同一个常数（窗口长度平方的一半）。因此，同时将频谱能量
# 和滚动方差作为特征，会向模型重复提供同一列信息。保留计算成本较低的一项即可；当要回答的问题是
# *哪些*频率包含能量时，再使用频谱，因为其他三列能回答这一问题，而该特征不能。
#
# 更普遍的教训比这个例子本身更重要：保留总能量的变换，在计算总量时总会得到经过缩放的方差。在将派生
# 特征加入模型前，应先确认它最终化简为什么量。

# %%
fig, axes = plt.subplots(3, 1, figsize=FIGSIZE["grid_3x2"], sharex=True)

ax = axes[0]
ax.plot(sessions[covered], fft_out["dominant_period"][covered], linewidth=0.8, color=COLORS["blue"])
for period, label in [(5, "One week"), (21, "One month")]:
    ax.axhline(period, color=COLORS["negative"], linestyle="--", linewidth=0.5)
    ax.annotate(
        label,
        xy=(0.005, period),
        xycoords=("axes fraction", "data"),
        xytext=(0, 2),
        textcoords="offset points",
        fontsize=7,
        color=COLORS["negative"],
    )
ax.set_ylabel("Sessions")
ax.set_title("Dominant period: where the strongest oscillation sits")

ax = axes[1]
ax.plot(
    sessions[covered], fft_out["spectral_entropy"][covered], linewidth=0.8, color=COLORS["amber"]
)
ax.set_ylim(0, 1)
ax.set_ylabel("Share of the maximum")
ax.set_title("Spectral entropy: how evenly the power is spread")

ax = axes[2]
ax.plot(
    sessions[covered], fft_out["low_freq_ratio"][covered], linewidth=0.8, color=COLORS["copper"]
)
SLOW_BINS = 2  # 低频比率使用的频率区间数量
white_noise_share = SLOW_BINS / (FFT_WINDOW // 2)
ax.axhline(white_noise_share, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
ax.annotate(
    f"{SLOW_BINS} of {FFT_WINDOW // 2} frequencies: the share under white noise",
    xy=(0.995, white_noise_share),
    xycoords=("axes fraction", "data"),
    xytext=(0, 4),
    textcoords="offset points",
    ha="right",
    fontsize=7,
    color=COLORS["neutral"],
)
ax.set_ylabel("Share of total power")
ax.set_xlabel("Session")
ax.set_title("Low-frequency ratio: the share in the two slowest oscillations")

fig.suptitle(f"Three spectral features over a {FFT_WINDOW}-session window")
show_with_alt(
    fig,
    "Three stacked panels sharing a time axis. The top plots the dominant period in "
    "sessions, a spiky series that mostly sits at the short end near the weekly reference "
    "line with occasional jumps to much longer periods. The middle plots the normalised "
    "spectral entropy, a high and fairly flat series close to the top of its range. The "
    "bottom plots the low-frequency ratio against a dashed reference at the share white "
    "noise would put in the same band, oscillating around and mostly below it.",
)

# %% [markdown]
# 三个面板从不同角度描述了日频指数收益的同一特征。熵值接近最大值，说明功率几乎均匀分布在各频率；
# 低频比率在白噪声情况下的两频带占比附近波动；主导周期则不断变化，因为频谱近乎平坦时，最大频率区间
# 由噪声决定。这就是近似白噪声序列的频谱特征。合理的解读是：这些特征可用于发现序列*偏离*该状态的
# 情形，而序列本身并未承载固定的周期结构。

# %% [markdown]
# <a id="energy-at-calendar-periods"></a>
#
# ## 日历周期上的能量
#
# 与其询问峰值位于何处，不如预先指定关心的周期，再衡量这些周期附近有多少功率。`energy_period_*`
# 返回指定周期附近三个频率区间的原始功率；与其他功率值一样，它会随窗口波动率变化。图中将各值除以
# 窗口总功率，使三条曲线可以相互比较，且不受波动率水平影响。模型若读取原始列，也必须进行相同的除法，
# 否则它会将波动率重复读取三次。

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for period, label, color in [
    (5, "Weekly", COLORS["blue"]),
    (21, "Monthly", COLORS["amber"]),
    (63, "Quarterly", COLORS["copper"]),
]:
    share = fft_out[f"energy_period_{period}"][covered] / fft_out["spectral_energy"][covered]
    ax.plot(sessions[covered], share, linewidth=0.7, color=color, label=label, alpha=0.85)
ax.set_ylabel("Share of window power")
ax.set_xlabel("Session")
ax.set_title("No calendar period holds a lasting share of the power")
ax.legend(fontsize=7)
show_with_alt(
    fig,
    "Three overlaid series showing the share of each window's power near the weekly, "
    "monthly and quarterly frequencies. All three oscillate in the same low range with no "
    "persistent separation and no trend over the decade; the weekly share reaches the "
    "highest individual peaks and the quarterly share the lowest.",
)

# %% [markdown]
# <a id="part-3-a-steadier-estimate-of-the-same-thing"></a>
#
# # 第三部分：以更稳定的方式估计频谱
#
# 对单个窗口进行一次 Fourier 变换，得到的频谱估计会有噪声：窗口变长并不会降低估计方差，因为较长
# 窗口增加的是频率数量，而非提高每个频率的估计精度。**Welch 方法**通过将序列切为重叠片段、分别
# 进行变换并取平均，以降低频率分辨率换取稳定性。频率数更少，但每个频率的估计更精确。

# %%
WELCH_SEGMENT = 128  # 每个片段的交易时段数
WELCH_OVERLAP = 64  # 相邻片段间重叠的交易时段数

welch_freqs, welch_psd = welch(returns, fs=1.0, nperseg=WELCH_SEGMENT, noverlap=WELCH_OVERLAP)
welch_periods = np.where(welch_freqs > 0, 1.0 / np.maximum(welch_freqs, 1e-12), np.inf)

fig, axes = plt.subplots(1, 2, figsize=FIGSIZE["dual_h_tall"])

ax = axes[0]
ax.semilogy(welch_freqs[1:], welch_psd[1:], linewidth=1, color=COLORS["blue"])
for frequency, label in [(1 / 5, "Weekly"), (1 / 21, "Monthly"), (1 / 63, "Quarterly")]:
    ax.axvline(frequency, color=COLORS["neutral"], linestyle="--", linewidth=0.6)
    ax.annotate(
        label,
        xy=(frequency, 0.98),
        xycoords=("data", "axes fraction"),
        rotation=90,
        fontsize=6,
        va="top",
        ha="right",
        color=COLORS["neutral"],
    )
ax.set_xlabel("Cycles per session")
ax.set_ylabel("Power, log scale")
ax.set_title("Across all frequencies")

ax = axes[1]
slow_half = slice(1, 50)
ax.plot(
    welch_periods[slow_half],
    welch_psd[slow_half],
    linewidth=1,
    marker="o",
    markersize=2,
    color=COLORS["blue"],
)
ax.set_xlabel("Period, sessions")
ax.set_ylabel("Power")
ax.set_title("The slow half, on a period axis")

fig.suptitle("The return spectrum is close to flat")
show_with_alt(
    fig,
    "Two panels of the same Welch estimate. The left plots power against frequency on a "
    "log vertical axis with dashed markers at the weekly, monthly and quarterly "
    "frequencies; the curve is close to horizontal across the whole range with no peak at "
    "any marker. The right plots the slow half against period in sessions and shows the "
    "same near-flat level with scattered small fluctuations.",
)

# %% [markdown]
# 平坦频谱是白噪声的频谱，而日频指数收益与白噪声非常接近。没有突出的日历频率，这是一个结果，而不是
# 失败：流动性充足的指数中若存在可交易的周周期，应该会被套利消除；若在这里发现这种周期，反而应该
# 怀疑计算过程。随时间变化的是整条曲线的*水平*，也就是波动率；下图将展示这一点。

# %% [markdown]
# <a id="frequency-against-time"></a>
#
# ## 频率随时间的变化
#
# 在滚动窗口上重复相同估计并叠加结果，即可得到一幅图：一轴为时间，另一轴为周期，颜色表示相应组合
# 上的功率大小。垂直色带表示某段时间内各频率的变动都更强；横向色带则表示某个周期长度持续较强，本例
# 中没有出现这种情况。

# %%
PSD_WINDOW = 252  # 每次估计使用的交易时段数：约一年
PSD_STEP = 5  # 两次估计之间的交易时段数：一周
PSD_SEGMENT = 64  # 每次估计中片段的交易时段数；也是其能够分辨的最慢周期


def rolling_welch_psd(signal: np.ndarray, window: int, step: int, segment: int):
    """在连续窗口上执行 Welch 估计；返回窗口终点索引、频率和功率。"""
    ends, estimates, frequencies = [], [], None
    for end in range(window, len(signal), step):
        freqs, power = welch(
            signal[end - window : end],
            fs=1.0,
            nperseg=min(segment, window // 2),
            noverlap=segment // 2,
        )
        frequencies = freqs if frequencies is None else frequencies
        ends.append(end)
        estimates.append(power)
    return np.array(ends), frequencies, np.array(estimates)


psd_ends, psd_freqs, psd_matrix = rolling_welch_psd(returns, PSD_WINDOW, PSD_STEP, PSD_SEGMENT)

# %%
drawn = psd_freqs > 0
periods = 1.0 / psd_freqs[drawn]
power = np.log10(psd_matrix[:, drawn].T)

fig, ax = plt.subplots(figsize=FIGSIZE["single_tall"])
# 颜色范围覆盖数据主体，而不取极值，避免少数网格单元压缩整体色差。
mesh = ax.pcolormesh(
    sessions[psd_ends],
    periods,
    power,
    cmap=SPECTRUM_CMAP,
    shading="auto",
    vmin=np.percentile(power, 2),
    vmax=np.percentile(power, 98),
)
ax.set_ylim(periods.min(), periods.max())
ax.set_ylabel("Period, sessions")
ax.set_xlabel("Session the window ends")
ax.set_title("Power moves with volatility, not with any period")
fig.colorbar(mesh, ax=ax, label="Power, log base 10")
show_with_alt(
    fig,
    "A heat map with time across the bottom and oscillation period up the side, shaded "
    "from pale for low power to dark for high. The shading is close to uniform vertically "
    "at any given time, so no period stands out. It darkens across the whole height for a "
    "wide band running from mid-2020 into 2021, and again more faintly around 2023.",
)

# %% [markdown]
# 阅读此图时需注意两点。深色带出现在导致它的事件之后，而且持续时间更长：每列都是对*截至*该交易时段
# 的一年数据做出的估计，因此一个波动剧烈的月份，会使之后一年内所有仍包含该月份的窗口都变深。其次，
# 图中显示的最慢周期由每次估计中片段的长度决定，而非整个窗口长度：对 64 个交易时段的片段取平均，
# 提高了估计稳定性，也使这些估计所能看到的最慢振荡周期为 64 个交易时段。

# %% [markdown]
# <a id="part-4-the-feature-table"></a>
#
# # 第四部分：特征表
#
# 将同样三项特征应用于三种窗口长度。短窗口可分辨的频率较少、更新较快；长窗口可分辨的频率较多、
# 响应较慢。保留三种窗口可让模型根据实际信息选择时间尺度，而不必预先固定某一个。

# %%
FEATURE_WINDOWS = [21, 63, 126]

feature_columns = {"timestamp": sessions}
for window in FEATURE_WINDOWS:
    computed = rolling_fft_features(returns, window, TARGET_PERIODS)
    for name in ["spectral_entropy", "low_freq_ratio", "dominant_period"]:
        feature_columns[f"{name}_{window}d"] = computed[name]

# Polars 会区分 NaN 和 null，而 `drop_nulls` 只移除后者，因此需先将预热期的 NaN 转为 null，再进行删除。
feature_df = (
    pl.DataFrame(feature_columns).with_columns(pl.exclude("timestamp").fill_nan(None)).drop_nulls()
)
print(f"Feature table: {feature_df.height:,} rows, {feature_df.width - 1} feature columns")
display(feature_df.tail(5))

# %% [markdown]
# <a id="what-they-are-worth"></a>
#
# ## 特征价值
#
# 此处的**信息系数**是某项特征与未来五个交易时段收益之间的 Pearson 相关系数。解读前需注意两点：
# 前向窗口彼此重叠，因此相邻各行并不独立，不能仅根据样本量判断显著性；另外，对十年样本整体计算一次
# 相关系数，也无法说明该关系是否始终成立。

# %%
FORWARD_SESSIONS = 5

forward = np.full(len(prices), np.nan)
forward[:-FORWARD_SESSIONS] = (prices[FORWARD_SESSIONS:] - prices[:-FORWARD_SESSIONS]) / prices[
    :-FORWARD_SESSIONS
]

scored = feature_df.join(
    pl.DataFrame({"timestamp": sessions, "forward_return": forward}).with_columns(
        pl.col("forward_return").fill_nan(None)
    ),
    on="timestamp",
    how="inner",
).drop_nulls()
forward_values = scored["forward_return"].to_numpy()

ic_df = pd.DataFrame(
    [
        {
            "feature": column,
            "information coefficient": np.corrcoef(scored[column].to_numpy(), forward_values)[0, 1],
            "sessions": scored.height,
        }
        for column in scored.columns
        if column not in ("timestamp", "forward_return")
    ]
).sort_values("information coefficient", key=abs, ascending=False)
display(ic_df)

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 衡量内容 | 是否因果 |
# |---|---|---|
# | `spectral_entropy` | 功率在各频率间的均匀程度，并按最大值归一化 | 是 |
# | `dominant_period` | 窗口内最强振荡的周期 | 是 |
# | `low_freq_ratio` | 窗口所能分辨的两个最慢振荡所占的功率比例 | 是 |
# | `energy_period_*` | 指定日历周期附近频率区间的原始功率 | 是 |
# | 小波成分 | 按时间尺度拆分后的序列 | **否**，该变换会读取完整序列 |
#
# 此处有意省略 `spectral_energy`。它只是经过缩放的窗口方差，直接计算滚动方差即可。

# %% [markdown]
# <a id="the-librarys-spectral-helpers"></a>
#
# ## 程序库中的频谱辅助函数
#
# `ml4t.engineer` 提供了两个相关表达式，二者回答的问题与上方的特征不同。
#
# `rolling_entropy` 将窗口内的数值分箱，并以 **bits** 为单位计算所得直方图的 Shannon 熵。它衡量的是
# 收益分布的熵，而非频谱的熵：上方的频谱熵描述功率如何分布在各频率上，这一函数则描述数值如何分布在
# 各个区间。其最大值为分箱数的以二为底对数，解读打印出的均值时应以此为参照。
#
# `fourier_features` 实际上并不测量序列，这一点值得明确，因为函数名容易让人产生误解。它会按照调用者
# 提供的基准周期，对**行索引**计算对应的正弦和余弦值；其中不包含价格信息。该函数用于让线性模型表示
# 已知周期的平滑波动，这是合理但不同的用途。默认基准周期为 390，即美国交易时段的分钟数，因此应用
# 于日频数据时，必须传入实际目标周期。

# %%
ENTROPY_WINDOW = 50
ENTROPY_BINS = 10
SEASONAL_PERIOD = 252  # 一年的交易时段数，也是正弦、余弦特征所描述的周期
SEASONAL_COMPONENTS = 3

seasonal = fourier_features("close", n_components=SEASONAL_COMPONENTS, period=SEASONAL_PERIOD)
engineered = spy.with_columns(**seasonal).with_columns(
    return_entropy=rolling_entropy("returns", window=ENTROPY_WINDOW, n_bins=ENTROPY_BINS)
)

entropy_values = engineered["return_entropy"].drop_nulls()
print(f"Rolling entropy of returns: mean {entropy_values.mean():.3f} bits")
print(f"Maximum possible with {ENTROPY_BINS} bins: {np.log2(ENTROPY_BINS):.3f} bits")
print(f"Seasonal basis columns: {len(seasonal)} for {SEASONAL_COMPONENTS} harmonics")
display(
    engineered.select(["timestamp", "fourier_sin_1", "fourier_cos_1", "return_entropy"]).tail(3)
)

# %% [markdown]
# 熵值接近最大值，这是平坦频谱在分布上的对应表现：在 50 个交易时段的窗口中，收益在各箱内分布得
# 接近分箱方式所允许的最均匀状态。若收益集中于少数箱，熵值就会更低，而该特征正是用于检测这种偏离。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **小波分解是研究工具。** 它读取完整序列，因此其分解成分均不能直接作为特征。分解结果可用于决定
#    哪些时间尺度值得进一步构造滚动特征。
# 2. **小波层数比小波族更重要。** 三种小波族得到的慢成分几乎相同，只有最快的细节成分不同；分解层数
#    则决定每个尺度覆盖的时间范围。
# 3. **检查派生特征最终化简为什么量。** 总频谱能量等于窗口方差乘以常数；相关系数为 1、比率固定均
#    验证了这一点。若同时提供两者，模型会重复接收同一列信息。
# 4. **比较不同窗口前，先对受窗口长度影响的量做尺度归一化。** 频谱熵会随窗口频率数量增加而增大，
#    因此此处用其最大值进行归一化；原始熵值会无关数据地将长窗口排在短窗口之前。
# 5. **平坦频谱也是一种发现。** 日频指数收益几乎没有周期结构，因此频谱特征揭示的是对该状态的偏离，
#    而非某个周期。会发生变化的是整个频谱的水平，也就是波动率；`08_garch_volatility` 会直接建模它。
#
# **已知局限。** 本章的频谱指标都假设窗口内的数据来自不变的过程；如果窗口内包含波动率突变，估计值就
#    会混合两个状态。此处的信息系数是针对单个标的和单一期限、在重叠的前向窗口上计算的，不能用于
#    显著性判断。小波尺度与滚动窗口的映射是经验规则，本例通过相关性进行了检查，但并非由理论推导得出。
#
# **下一步**：阅读 `06_path_signatures`，提取路径而非频率特征；阅读 `07_arima_features`，了解在时域
#    中拟合模型。
