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
# # 频谱与小波特征
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍频域特征工程：使用小波分解进行多分辨率分析，使用滚动 FFT 构造
# 生产级频谱特征，并使用 Welch 方法稳健估计功率谱密度。
#
# **学习目标**：
# - 使用小波将收益率分解为不同频率成分，作为研究工具
# - 计算滚动 FFT 特征：频谱能量、主导频率和熵
# - 使用 Welch 方法估计功率谱密度
# - 构造滚动频谱热力图，观察时频结构
# - 计算对市场状态敏感的 `low_freq_ratio` 特征
#
# **教材对应章节**：第 9 章第 9.2 节（信号变换与频谱特征）
#
# **前置内容**：`01_visual_diagnostics` 中的平稳性概念。

# %%
"""频谱与小波特征：频域特征工程。"""

import importlib
import warnings
from typing import Any, cast

warnings.filterwarnings("ignore")

from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from IPython.display import display
from ml4t.engineer.features.ml import fourier_features, rolling_entropy
from scipy.signal import welch

from data import load_etfs

pywt = cast(Any, importlib.import_module("pywt"))

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

# %% [markdown]
# ## 加载数据
#
# SPY 收益率是一类适合频谱分析的平稳信号。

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
dates = spy_pd.index

print(f"SPY: {len(spy_pd):,} obs ({dates.min().date()} to {dates.max().date()})")

# %% [markdown]
# ---
#
# # 第一部分：小波分析（离线研究工具）
#
# 小波能够进行**多分辨率分析**，用于识别不同时间尺度上信号与噪声的分布。标准 DWT
# 会使用完整序列，因而不具备因果性；它适合分析，不应直接作为生产特征生成器。
#
# **核心思路**：先用小波分析理解尺度关系，再将结论转换为更简单的**因果代理特征**，
# 例如滚动均值与滤波器输出。

# %% [markdown]
# ### 适用于金融数据的小波族
#
# 不同小波族的取舍如下：
#
# | 小波族 | 主要性质 | 适用场景 |
# |--------|----------|----------|
# | `db6`（Daubechies 6） | 时频局部化效果较好 | 通用分析 |
# | `sym6`（Symlet 6） | 近似对称，可减小相位失真 | 趋势分析 |
# | `coif3`（Coiflet 3） | 近零矩，重构效果较好 | 特征设计 |

# %%
families = pywt.families()
print("Available wavelet families:", families)
print()
for name, wname in [("Daubechies-6", "db6"), ("Symlet-6", "sym6"), ("Coiflet-3", "coif3")]:
    w = pywt.Wavelet(wname)
    print(f"  {name:15s} ({wname}): filter length={w.dec_len}, vanishing moments={w.dec_len // 2}")

# %% [markdown]
# ### 多分辨率分解
#
# 将收益率分解为不同时间尺度上的近似分量（趋势）和细节分量（波动）。


# %%
def wavelet_decompose(
    signal: np.ndarray,
    wavelet: str = "db6",
    level: int = 5,
) -> dict[str, np.ndarray]:
    """将信号分解为近似分量和细节分量。

    注意：该方法使用完整序列，不具备因果性，仅用于分析。
    """
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    result = {}

    # 近似分量，即最低频率或趋势成分
    approx = pywt.upcoef("a", coeffs[0], wavelet, level=level, take=len(signal))
    result[f"A{level}"] = approx

    # 细节分量，即较高频率成分
    for i, detail in enumerate(coeffs[1:], 1):
        d = pywt.upcoef("d", detail, wavelet, level=level - i + 1, take=len(signal))
        result[f"D{level - i + 1}"] = d

    return result


# %%
decomp = wavelet_decompose(returns, wavelet="db6", level=5)

fig, axes = plt.subplots(len(decomp) + 1, 1, figsize=(14, 12), sharex=True)

axes[0].plot(dates, returns, linewidth=0.3, alpha=0.7)
axes[0].set_title("Original Returns")
axes[0].set_ylabel("Return")

scale_labels = {
    "D1": "D1 (~2-4 days)",
    "D2": "D2 (~4-8 days)",
    "D3": "D3 (~8-16 days)",
    "D4": "D4 (~16-32 days)",
    "D5": "D5 (~32-64 days)",
    "A5": "A5 (>64 days, trend)",
}

for i, name in enumerate(sorted(decomp.keys()), 1):
    axes[i].plot(dates, decomp[name], linewidth=0.5)
    label = scale_labels.get(name, name)
    axes[i].set_title(label)
    axes[i].set_ylabel("Amplitude")

plt.suptitle("Wavelet Decomposition of SPY Returns (db6, 5 levels)", fontsize=14, fontweight="bold")
plt.show()

# %% [markdown]
# ### 尺度方差分析
#
# 哪些时间尺度包含最多方差，以及潜在的有效信号？

# %%
total_var = np.var(returns)

scale_names = []
scale_pcts = []
for name in sorted(decomp.keys()):
    var = np.var(decomp[name])
    pct = 100 * var / total_var
    scale_names.append(scale_labels.get(name, name))
    scale_pcts.append(pct)

fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(scale_names, scale_pcts)
ax.set_xlabel("Variance Explained (%)")
ax.set_title("Variance Decomposition by Wavelet Scale")
ax.invert_yaxis()
plt.show()

# %% [markdown]
# ### 小波族比较
#
# 比较 db6、sym6 与 coif3 对同一信号的分解结果。

# %%
fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)

for row, (wname, label) in enumerate(
    [("db6", "Daubechies-6"), ("sym6", "Symlet-6"), ("coif3", "Coiflet-3")]
):
    dec = wavelet_decompose(returns, wavelet=wname, level=5)

    # 展示 A5 趋势分量与 D1 噪声分量
    axes[row, 0].plot(dates, dec["A5"], linewidth=0.8)
    axes[row, 0].set_title(f"{label}: A5 (Trend)")

    axes[row, 1].plot(dates, dec["D1"], linewidth=0.3, alpha=0.7)
    axes[row, 1].set_title(f"{label}: D1 (High-Frequency)")

plt.suptitle("Wavelet Family Comparison", fontsize=14, fontweight="bold")
plt.show()

# %% [markdown]
# **结论**：三种小波族得到的趋势分量（A5）几乎一致，但高频细节（D1）存在差异。
# Daubechies-6（`db6`）在金融数据的时频局部化之间取得较好平衡，可作为默认选择。
# 与分解层级相比，小波族的具体选择通常影响较小。

# %% [markdown]
# ### 从尺度分析到因果代理特征
#
# 生产特征必须满足因果性要求。可将小波尺度分析的结论转换为滚动窗口特征：
#
# | 小波尺度 | 时间范围 | 因果代理特征 |
# |----------|----------|--------------|
# | D1 | 2-4 日 | 3 日滚动特征 |
# | D2 | 4-8 日 | 5 日滚动特征 |
# | D3 | 8-16 日 | 10 日滚动特征 |
# | D4 | 16-32 日 | 21 日滚动特征 |
# | D5 | 32-64 日 | 63 日滚动特征 |
# | A5 | 64 日以上 | 126 日滚动特征 |

# %%
scale_to_window = {"D1": 3, "D2": 5, "D3": 10, "D4": 21, "D5": 63, "A5": 126}

proxy_results = {}
for scale, window in scale_to_window.items():
    # 使用滚动波动率作为尺度能量的因果代理
    vol = np.full(len(returns), np.nan)
    for t in range(window, len(returns)):
        vol[t] = np.std(returns[t - window : t])
    proxy_results[f"vol_{window}d"] = vol

    # 与小波尺度能量比较
    wavelet_energy = np.abs(decomp[scale])
    # 小波能量的滚动均值
    wav_roll = np.full(len(returns), np.nan)
    for t in range(window, len(returns)):
        wav_roll[t] = np.mean(wavelet_energy[t - window : t])
    proxy_results[f"wav_energy_{scale}"] = wav_roll

# 计算因果代理特征与小波能量之间的相关系数
proxy_corr_rows = []
for scale, window in scale_to_window.items():
    vol = proxy_results[f"vol_{window}d"]
    wav = proxy_results[f"wav_energy_{scale}"]
    mask = ~np.isnan(vol) & ~np.isnan(wav)
    if mask.sum() > 50:
        corr = np.corrcoef(vol[mask], wav[mask])[0, 1]
        proxy_corr_rows.append({"scale": scale, "rolling_window_days": window, "correlation": corr})

display(pd.DataFrame(proxy_corr_rows))

# %% [markdown]
# ---
#
# # 第二部分：滚动 FFT 特征（生产应用）
#
# Fourier 分析将时间序列分解为不同频率成分，可揭示时域中不易观察的周期结构。
# **滚动 FFT** 能够构造满足因果性要求的生产级特征。

# %% [markdown]
# ### 滚动 FFT 实现
#
# 在每个滚动窗口内计算 FFT，并从功率谱中提取特征。


# %%
def rolling_fft_features(
    signal: np.ndarray,
    window: int = 63,
    target_periods: list[int] | None = None,
) -> dict[str, np.ndarray]:
    """使用滚动 FFT 计算频谱特征。

    提取的特征包括：
    - spectral_energy：总功率，不含直流分量
    - dominant_period：峰值频率对应的周期，以样本数计
    - spectral_entropy：归一化功率谱的熵
    - low_freq_ratio：低于 1/21 周期/样本的能量占比
    - 目标周期能量：指定日历频率附近的功率
    """
    if target_periods is None:
        target_periods = [5, 21, 63]

    n = len(signal)
    spectral_energy = np.full(n, np.nan)
    dominant_period = np.full(n, np.nan)
    spectral_entropy = np.full(n, np.nan)
    low_freq_ratio = np.full(n, np.nan)
    valid = np.zeros(n, dtype=bool)
    freq_energies = {p: np.full(n, np.nan) for p in target_periods}

    for t in range(window, n):
        segment = signal[t - window : t]

        # 去除趋势，即减去均值
        segment = segment - segment.mean()

        # FFT
        fft_vals = np.fft.rfft(segment)
        power = np.abs(fft_vals) ** 2
        freqs = np.fft.rfftfreq(window)

        # 总频谱能量，不含直流分量
        total_power = np.sum(power[1:])
        spectral_energy[t] = total_power

        # 主导周期
        if len(power) > 1 and total_power > 0:
            dom_idx = np.argmax(power[1:]) + 1
            if freqs[dom_idx] > 0:
                dominant_period[t] = 1.0 / freqs[dom_idx]

        # 频谱熵
        if total_power > 0:
            p_norm = power[1:] / total_power
            p_norm = p_norm[p_norm > 0]
            spectral_entropy[t] = -np.sum(p_norm * np.log(p_norm))

        # 低频占比：低于 1/21 周期/样本的能量，即月度及更长周期
        low_mask = (freqs > 0) & (freqs < 1.0 / 21)
        if low_mask.any() and total_power > 0:
            low_freq_ratio[t] = np.sum(power[low_mask]) / total_power

        # 目标周期附近的能量
        for tp in target_periods:
            target_freq = 1.0 / tp
            freq_idx = np.argmin(np.abs(freqs - target_freq))
            low_idx = max(1, freq_idx - 1)
            high_idx = min(len(power), freq_idx + 2)
            freq_energies[tp][t] = np.sum(power[low_idx:high_idx])

        valid[t] = True

    result = {
        "spectral_energy": spectral_energy,
        "dominant_period": dominant_period,
        "spectral_entropy": spectral_entropy,
        "low_freq_ratio": low_freq_ratio,
        "valid": valid,
    }
    for tp, energy in freq_energies.items():
        result[f"energy_period_{tp}"] = energy

    return result


# %%
fft_out = rolling_fft_features(returns, window=63, target_periods=[5, 21, 63])

valid_mask = fft_out["valid"]
valid_dates = dates[valid_mask]

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)

ax = axes[0]
ax.plot(dates, returns, linewidth=0.3, alpha=0.5, color="gray")
energy_scaled = fft_out["spectral_energy"][valid_mask]
energy_scaled = energy_scaled / energy_scaled.max() * np.abs(returns).max()
ax.plot(valid_dates, energy_scaled, linewidth=1, color="blue", label="Spectral Energy (scaled)")
ax.set_title("Returns vs Spectral Energy")
ax.legend()

ax = axes[1]
ax.plot(valid_dates, fft_out["dominant_period"][valid_mask], linewidth=0.8, color="green")
ax.axhline(5, color="red", linestyle="--", linewidth=0.5, label="Weekly (5d)")
ax.axhline(21, color="orange", linestyle="--", linewidth=0.5, label="Monthly (21d)")
ax.set_title("Dominant Period (Days)")
ax.set_ylabel("Period")
ax.legend()

ax = axes[2]
ax.plot(valid_dates, fft_out["spectral_entropy"][valid_mask], linewidth=0.8, color="purple")
ax.set_title("Spectral Entropy (Complexity)")
ax.set_ylabel("Entropy")

ax = axes[3]
ax.plot(valid_dates, fft_out["low_freq_ratio"][valid_mask], linewidth=0.8, color="teal")
ax.axhline(0.5, color="red", linestyle="--", linewidth=0.5, label="50% threshold")
ax.set_title("Low-Frequency Ratio (Regime Indicator)")
ax.set_ylabel("Ratio")
ax.legend()

plt.suptitle("Rolling FFT Spectral Features (63-Day Window)", fontsize=14, fontweight="bold")
plt.show()

# %% [markdown]
# ### 日历周期识别
#
# 比较周度、月度和季度频率上的能量，以识别周期性模式。

# %%
fig, ax = plt.subplots(figsize=(14, 4))

for tp, color, label in [(5, "blue", "Weekly"), (21, "green", "Monthly"), (63, "red", "Quarterly")]:
    energy = fft_out[f"energy_period_{tp}"][valid_mask]
    energy_norm = energy / np.nanmax(energy)
    ax.plot(valid_dates, energy_norm, linewidth=0.8, color=color, label=label, alpha=0.8)

ax.set_title("Normalized Energy at Calendar-Cycle Frequencies")
ax.set_ylabel("Normalized Energy")
ax.legend()
plt.show()

# %% [markdown]
# ---
#
# # 第三部分：Welch 方法（稳健 PSD 估计）
#
# Welch 方法对重叠区间的周期图取平均，以牺牲部分频率分辨率为代价降低估计方差。
# 在估计功率谱密度（PSD）时，它通常比单次 FFT 更稳健。

# %% [markdown]
# ### 全样本 PSD
#
# 计算完整收益率序列的 PSD，识别持续存在的周期结构。

# %%
# 完整收益率序列的 Welch PSD
freqs_welch, psd_welch = welch(returns, fs=1.0, nperseg=128, noverlap=64)

# 将频率转换为周期，便于解释
periods_welch = np.where(freqs_welch > 0, 1.0 / freqs_welch, np.inf)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.semilogy(freqs_welch[1:], psd_welch[1:], linewidth=1)
for freq, label, color in [
    (1 / 5, "Weekly", "red"),
    (1 / 21, "Monthly", "orange"),
    (1 / 63, "Quarterly", "green"),
]:
    ax.axvline(freq, color=color, linestyle="--", linewidth=0.8, label=label)
ax.set_xlabel("Frequency (cycles/day)")
ax.set_ylabel("PSD (log scale)")
ax.set_title("Power Spectral Density (Welch)")
ax.legend()

ax = axes[1]
ax.plot(periods_welch[1:50], psd_welch[1:50], linewidth=1, marker="o", markersize=3)
for period, label in [(5, "Weekly"), (21, "Monthly")]:
    ax.axvline(period, color="red", linestyle="--", linewidth=0.5, label=label)
ax.set_xlabel("Period (trading days)")
ax.set_ylabel("PSD")
ax.set_title("PSD vs Period (Low-Frequency Detail)")
ax.legend()

plt.suptitle("Welch PSD Estimation — SPY Returns", fontsize=14, fontweight="bold")
plt.show()

# %% [markdown]
# ### 滚动 Welch PSD
#
# 在滚动窗口内计算 Welch PSD，跟踪频谱轮廓随时间的变化。


# %%
def rolling_welch_psd(
    signal: np.ndarray,
    window: int = 252,
    step: int = 5,
    nperseg: int = 64,
) -> tuple[np.ndarray, Any, np.ndarray]:
    """计算滚动 Welch PSD。

    返回 (time_indices, frequencies, psd_matrix)，其中 psd_matrix 的形状为
    (n_windows, n_freqs)。
    """
    n = len(signal)
    time_indices = []
    psd_list = []
    freqs_out = None

    for end in range(window, n, step):
        segment = signal[end - window : end]
        f, pxx = welch(segment, fs=1.0, nperseg=min(nperseg, window // 2), noverlap=nperseg // 2)
        if freqs_out is None:
            freqs_out = f
        psd_list.append(pxx)
        time_indices.append(end)

    return np.array(time_indices), freqs_out, np.array(psd_list)


# %%
time_idx, freqs_w, psd_matrix = rolling_welch_psd(returns, window=252, step=5, nperseg=64)

# %% [markdown]
# ### 时频热力图
#
# 采用类似声谱图的形式展示频谱能量随时间的迁移。颜色较亮的区域表示能量集中在
# 某一频率的时段。

# %%
# 将纵轴转换为周期，并截断至 126 日
period_mask = freqs_w > 1.0 / 126  # 只显示不超过 126 日的周期
freqs_plot = freqs_w[period_mask]
periods_plot = 1.0 / freqs_plot
psd_plot = psd_matrix[:, period_mask]

fig, ax = plt.subplots(figsize=(14, 6))

# 使用对数尺度 PSD，提高可读性
log_psd = np.log10(psd_plot.T + 1e-15)

im = ax.pcolormesh(
    dates[time_idx],
    periods_plot,
    log_psd,
    cmap="YlOrRd",
    shading="auto",
)

ax.set_ylabel("Period (trading days)")
ax.set_title("Rolling Spectral Heatmap (Welch PSD)")
ax.set_ylim(2, 126)

# 标记日历频率
for period, label in [(5, "Weekly"), (21, "Monthly"), (63, "Quarterly")]:
    ax.axhline(period, color="cyan", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.text(dates[time_idx[-1]], period * 1.05, label, fontsize=8, color="cyan", va="bottom")

plt.colorbar(im, ax=ax, label="log10(PSD)")
fig.subplots_adjust(left=0.08, right=0.92, top=0.92, bottom=0.12)
plt.show()

# %% [markdown]
# ---
#
# # 第四部分：统一提取特征
#
# 将 FFT 与 Welch 方法得到的频谱特征汇总为一张特征表，供下游机器学习任务使用。

# %% [markdown]
# ### 多窗口频谱特征
#
# 使用多个 FFT 窗口长度，覆盖不同的频率分辨率。

# %%
windows = [21, 63, 126]
all_features = {"timestamp": dates}

for w in windows:
    fft = rolling_fft_features(returns, window=w, target_periods=[5, 21])
    all_features[f"spectral_energy_{w}d"] = fft["spectral_energy"]
    all_features[f"spectral_entropy_{w}d"] = fft["spectral_entropy"]
    all_features[f"low_freq_ratio_{w}d"] = fft["low_freq_ratio"]
    all_features[f"dominant_period_{w}d"] = fft["dominant_period"]

feature_df = pl.DataFrame(all_features).drop_nulls()

print(f"Feature table: {len(feature_df):,} rows x {len(feature_df.columns)} columns")
feature_df.tail(10)

# %% [markdown]
# ### 频谱特征的预测价值
#
# 计算信息系数，即特征与未来收益率之间的秩相关系数。

# %%
# 加入未来收益率
fwd_5d = np.full(len(returns), np.nan)
fwd_5d[:-5] = (prices[5:] - prices[:-5]) / prices[:-5]

fwd_df = pl.DataFrame({"timestamp": dates, "fwd_ret_5d": fwd_5d})
eval_df = feature_df.join(fwd_df, on="timestamp", how="inner").drop_nulls()

feature_cols = [c for c in eval_df.columns if c not in ("timestamp", "fwd_ret_5d")]
fwd = eval_df["fwd_ret_5d"].to_numpy()

ic_rows = []
for col in feature_cols:
    vals = eval_df[col].to_numpy()
    mask = np.isfinite(vals) & np.isfinite(fwd)
    if mask.sum() > 100:
        ic = np.corrcoef(vals[mask], fwd[mask])[0, 1]
        ic_rows.append({"feature": col, "ic_5d_fwd": ic, "n_obs": int(mask.sum())})

ic_df = pd.DataFrame(ic_rows).sort_values("ic_5d_fwd", key=lambda s: s.abs(), ascending=False)
display(ic_df)

# %% [markdown]
# ## 频谱特征目录
#
# | 特征 | 来源 | 计算方式 | 更新频率 |
# |------|------|----------|----------|
# | `spectral_energy` | 滚动 FFT | 总功率，不含直流分量 | 每日 |
# | `dominant_period` | 滚动 FFT | 峰值频率对应的周期 | 每日 |
# | `spectral_entropy` | 滚动 FFT | 归一化频谱熵 | 每日 |
# | `low_freq_ratio` | 滚动 FFT | 低于 1/21 周期/样本的能量 | 每日 |
# | `energy_period_5` | 滚动 FFT | 周度频率附近的功率 | 每日 |
# | `energy_period_21` | 滚动 FFT | 月度频率附近的功率 | 每日 |
#
# **小波特征**不具备因果性，仅用于研究。实际建模时，应将尺度分析结论转换为滚动窗口
# 因果代理特征。

# %% [markdown]
# ## ml4t-engineer：频谱与熵特征
#
# 上述手工滚动 FFT 每类特征约需 30 行 NumPy 代码。`ml4t-engineer` 提供用于频谱
# 分解的 `fourier_features()`，以及用于构造信息论特征的 `rolling_entropy()`；
# 两者均以 Polars 表达式形式返回。

# %%
# 加载 SPY，演示 ml4t-engineer
spy_ml4t = (
    etfs.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "close"])
    .sort("timestamp")
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
)

# Fourier 特征用于刻画周期性模式
fourier_exprs = fourier_features("close", n_components=5)
spy_spectral = spy_ml4t.with_columns(**fourier_exprs)

# 滚动熵用于衡量可预测性
spy_spectral = spy_spectral.with_columns(
    entropy=rolling_entropy("returns", window=50, n_bins=10),
)

print("=== ml4t-engineer: Spectral Features ===")
print(f"Fourier components: {len(fourier_exprs)} (sin/cos pairs for 5 harmonics)")
entropy_vals = spy_spectral["entropy"].drop_nulls()
print(f"Entropy: mean={entropy_vals.mean():.4f}, std={entropy_vals.std():.4f}")
print("  High entropy = unpredictable (efficient market)")
print("  Low entropy = patterned (potential signal)")

# %% [markdown]
# `fourier_features()` 在不同频率上生成成对的正弦与余弦项，用于刻画价格序列中的
# 周期结构。`rolling_entropy()` 使用 Shannon 熵衡量收益率的可预测性，是信息域中
# 对频谱能量的补充。

# %% [markdown]
# ## 要点
#
# 1. **小波属于分析工具**：多分辨率分解可以识别承载信号的时间尺度，但 DWT 不具备
#    因果性；生产环境应将其结论转换为滚动窗口代理特征
# 2. **滚动 FFT 可生成生产特征**：`spectral_energy`、`dominant_period`、
#    `spectral_entropy` 与 `low_freq_ratio` 均满足因果性，可每日更新
# 3. **Welch 方法更稳健**：对重叠区间取平均可降低 PSD 估计方差，适合全样本分析和
#    时频热力图
# 4. **`low_freq_ratio` 对市场状态敏感**：高值表示趋势成分占主导，低值表示市场噪声
#    较强且更倾向均值回归，可用作条件特征
# 5. **多窗口覆盖不同尺度**：21 日、63 日和 126 日窗口分别提供短期、中期与长期的
#    互补频率分辨率
#
# **下一步**：`06_path_signatures` 介绍基于路径的特征，`07_arima_features` 介绍
# 时域预测特征。
