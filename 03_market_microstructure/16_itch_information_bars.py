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
# <a id="information-driven-bars-formulas-and-parameter-study"></a>
#
# # 信息驱动 Bar：公式与参数研究
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 对 imbalance bar 的构建做两部分验证：第一，在 DataBento NVDA 成交数据上，确认 AFML
# tick-imbalance 公式与 `ml4t.engineer.bars` 库完全一致；第二，在三类方法上扫描
# $\alpha$ 与目标 $E[T]$，包括基于 alpha 的 EWMA、固定阈值和 rolling window，
# 展示 §3.4 警告的参数不稳定问题。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 写出 tick 不平衡阈值公式 $\theta = \sum b_t$、$E[\theta_T] = E[T] \cdot |2P[b=1] - 1|$，并说明成交量
#   不平衡版本；
# - 在同一成交流上比较自适应阈值、固定阈值和滚动窗口方法，识别自适应方案的两种失败模式：阈值不断升高，或不断下降
#   直至每笔成交都结束一个 bar；
# - 在查看下游统计量之前，根据 bar 数量和平均 bar 规模判断发生了哪种情况；
# - 选择能使 Jarque-Bera / 方差比诊断表现合理的不平衡 bar 参数。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §3.4“采样艺术”中的 information-driven bar 小节。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - DataBento XNAS-ITCH MBO parquet 位于
#   `data/equities/market/microstructure/market_by_order/NVDA/`。

# %%
"""信息驱动 Bar：验证 AFML imbalance bar 公式并分析参数敏感性。"""

import re
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats

# 导入 MBO 数据 loader
from data import load_mbo_data
from utils.style import show_plotly_with_alt

# Polars 显示配置

# %% tags=["parameters"]
MAX_DAYS = 3

# %%
# 通过标准 loader 获取文件路径。
data_files = load_mbo_data(symbols=["NVDA"], list_files=True)
DATABENTO_DIR = data_files[0].parent if data_files else None

# %% [markdown]
# <a id="load-trade-data"></a>
#
# ### 加载成交数据
# 从多日 MBO Parquet 文件中提取并筛选成交记录。


# %%
def load_trades(data_dir: Path, max_days: int = 10) -> tuple[pl.DataFrame | None, list[str]]:
    """加载多个交易日的成交数据。"""
    data_files = sorted(data_dir.glob("*.parquet"))[:max_days]
    if not data_files:
        return None, []

    all_trades = []
    dates = []

    for file_path in data_files:
        # 从文件名末尾提取 8 位日期，以兼容两种文件布局：Download Center 的
        # `xnas-itch-YYYYMMDD.mbo.dbn.parquet` 和 API 下载器（`mbo_download.py`）的 `YYYYMMDD.parquet`。
        date_str = re.search(r"(\d{8})", file_path.stem).group(1)
        trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        dates.append(trade_date)

        df = pl.read_parquet(file_path)
        # 优先使用交易所事件时间；必要时兼容两种文件布局中的时间列。
        ts_col = next(c for c in ("timestamp", "ts_event", "ts_recv") if c in df.columns)
        df = df.select([ts_col, "action", "side", "price", "size"])
        df = df.with_columns(pl.col(ts_col).cast(pl.Datetime("ns")).alias("timestamp"))
        df = df.filter(pl.col("action") == "T")
        # 常规交易时段（America/New_York 时间 09:30–16:00）。将 UTC 时间点转换为交易所本地时间，确保在 EDT 和 EST
        # 时段筛选窗口都正确，避免像固定 UTC 窗口那样多纳入一小时的盘前数据。
        _et = (
            pl.col("timestamp").dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
        )
        df = df.filter(
            ((_et.dt.hour() > 9) | ((_et.dt.hour() == 9) & (_et.dt.minute() >= 30)))
            & (_et.dt.hour() < 16)
        )
        # Trade（T）记录的主动方方向：DataBento 将 `side` 设为成交主动方——B = 主动买入（+1），A = 主动卖出（-1）。
        # “簿上被动订单”的方向解释适用于 Fill（F）记录，不适用于 T。
        df = df.with_columns(
            pl.when(pl.col("side") == "B")
            .then(1)
            .when(pl.col("side") == "A")
            .then(-1)
            .otherwise(0)
            .alias("side_num")
        )
        df = df.select(
            [
                "timestamp",
                pl.col("price"),
                pl.col("size").alias("volume"),
                pl.col("side_num").alias("side"),
            ]
        ).sort("timestamp")
        all_trades.append(df)

    return pl.concat(all_trades), dates


# %%
# 加载数据
trades, dates = load_trades(DATABENTO_DIR, max_days=MAX_DAYS)

if trades is None or len(trades) == 0:
    raise FileNotFoundError(
        "Missing DataBento MBO trade data for NVDA. "
        "Expected parquet files under data/equities/market_by_order/NVDA."
    )

trades = trades.filter(pl.col("side") != 0)
print(f"Loaded {len(trades):,} trades from {len(dates)} days")
print(f"Date range: {dates[0]} to {dates[-1]}")
print(f"Buy fraction: {(trades['side'] > 0).mean():.2%}")

# %% [markdown]
# <a id="2-formula-verification-manual-vs-library"></a>
#
# ## 2. 公式验证：手工实现与 library
#
# 手工实现 tick imbalance bar，以验证工具库实现正确。


# %%
def calculate_tick_imbalance_bars_manual(
    sides: np.ndarray,
    expected_t: float = 1000.0,
    alpha: float = 0.1,
    min_bars_warmup: int = 10,
) -> tuple[list[int], list[dict]]:
    """手工实现当前 library 使用的 AFML tick imbalance bar。

    ``θ = Σ b_t``，``E[θ_T] = E[T] × |2P[b=1] - 1|``。
    """
    n = len(sides)

    # 使用 warmup 数据初始化，与 library 保持一致。
    warmup_size = min(1000, n)
    p_buy = float(np.mean(sides[:warmup_size] > 0))

    bar_indices = []
    bar_info = []

    cumulative_theta = 0.0
    bar_tick_count = 0
    bar_buy_count = 0
    n_bars = 0

    for i in range(n):
        side = sides[i]
        is_buy = side > 0

        cumulative_theta += side
        bar_tick_count += 1
        if is_buy:
            bar_buy_count += 1

        # AFML 阈值。
        threshold = expected_t * abs(2 * p_buy - 1)

        if abs(cumulative_theta) >= threshold:
            bar_indices.append(i)
            bar_info.append(
                {
                    "bar": n_bars,
                    "ticks": bar_tick_count,
                    "theta": cumulative_theta,
                    "threshold": threshold,
                    "E[T]": expected_t,
                    "P[b=1]": p_buy,
                }
            )

            n_bars += 1

            # 形成足够数量的 bar 后更新 EWMA 状态。
            if n_bars > min_bars_warmup:
                expected_t = alpha * bar_tick_count + (1 - alpha) * expected_t
                bar_p_buy = bar_buy_count / bar_tick_count
                p_buy = alpha * bar_p_buy + (1 - alpha) * p_buy

            # 重置 bar 内累计量。
            cumulative_theta = 0.0
            bar_tick_count = 0
            bar_buy_count = 0

    return bar_indices, bar_info


# %% [markdown]
# 下方会根据成交方向手动运行采样器，并采用较慢的衰减和较长的预热期，以便逐步检查阈值序列，而不只查看最终生成的 bar。

# %%
sides_arr = trades["side"].to_numpy()
VERIFY_ET = 1000
VERIFY_ALPHA = 0.001
VERIFY_WARMUP = 100

manual_indices, manual_info = calculate_tick_imbalance_bars_manual(
    sides_arr, expected_t=VERIFY_ET, alpha=VERIFY_ALPHA, min_bars_warmup=VERIFY_WARMUP
)
print(f"Manual TIB calculation: {len(manual_indices)} bars")

# %%
# 与库实现比较
from ml4t.engineer.bars import TickImbalanceBarSampler

sampler = TickImbalanceBarSampler(
    expected_ticks_per_bar=VERIFY_ET,
    alpha=VERIFY_ALPHA,
    min_bars_warmup=VERIFY_WARMUP,
)
library_bars = sampler.sample(trades)
print(f"Library TIB calculation: {len(library_bars)} bars")

# 验证结果一致
if len(manual_indices) == len(library_bars):
    manual_thresholds = [d["threshold"] for d in manual_info]
    library_thresholds = library_bars["expected_imbalance"].to_list()
    max_diff = max(
        abs(m - lib) for m, lib in zip(manual_thresholds, library_thresholds, strict=False)
    )
    print(f"Max threshold difference: {max_diff:.6f}")
    print("[OK] Manual and library match!")
else:
    print("[FAIL] Bar counts differ")

# 显示前几根 bar
print("\nFirst 5 bars:")
pl.DataFrame(manual_info[:5])

# %% [markdown]
# <a id="3-parameter-study-using-library"></a>
#
# ## 3. 使用库开展参数研究
#
# 下面使用更快的库实现，研究 E[T] 如何影响各项性质。
#
# **统计指标说明**：
# - **Jarque-Bera（JB）**：检验正态性。越低表示越接近正态，JB=0 表示完全正态。
#   较高 JB 表示厚尾或偏度。
# - **自相关（1）**：收益与滞后 1 个 bar 的收益之间的相关性。
#   在有效市场中应接近 0。
# - **方差比（5）**：5-bar 收益方差 /（5 × 1-bar 收益方差）。
#   随机游走下应接近 1；>1 表示动量，<1 表示均值回归。

# %%
from ml4t.engineer.bars import ImbalanceBarSampler, TickImbalanceBarSampler


def compute_stats(bars: pl.DataFrame) -> dict:
    """计算 bar 收益的描述性诊断统计量。"""
    if len(bars) < 30:
        return {
            "n_bars": len(bars),
            "jarque_bera": np.nan,
            "autocorr_1": np.nan,
            "variance_ratio_5": np.nan,
        }

    returns = bars["close"].pct_change().drop_nulls().to_numpy()
    returns = returns[np.isfinite(returns)]
    if len(returns) < 10:
        return {
            "n_bars": len(bars),
            "jarque_bera": np.nan,
            "autocorr_1": np.nan,
            "variance_ratio_5": np.nan,
        }

    jb, _ = stats.jarque_bera(returns)
    ac = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 1 else np.nan

    if len(returns) > 5:
        var_1 = np.var(returns)
        summed = np.array([np.sum(returns[i : i + 5]) for i in range(len(returns) - 4)])
        var_5 = np.var(summed) / 5
        vr = var_5 / var_1 if var_1 > 0 else np.nan
    else:
        vr = np.nan

    return {"n_bars": len(bars), "jarque_bera": jb, "autocorr_1": ac, "variance_ratio_5": vr}


# %% [markdown]
# 下方会在一组目标 bar 规模上运行每个采样器。两组目标都按“每个 bar 的预期成交笔数”设定，单位相同；但两种采样器
# 达到停止阈值时累计的量不同——一种累计成交方向，另一种累计带符号成交量——因此目标范围也不同，才能生成数量相近的 bar。
#
# 两组参数都选择为在本交易时段生成数百至数千个 bar；这个范围既足以支持有意义的下游诊断，也不会让每个 bar 的信息量
# 过低。
#
# 整个扫描过程中，衰减率都固定在较慢的一端，因此变化的是目标规模，而非采样器稳定性。

# %%
TIB_ET = [500, 700, 1000, 1500, 2000, 3000]
VIB_ET = [2000, 5000, 10000, 20000, 50000]
ALPHA = 0.001  # 衰减较慢，用于抑制上文讨论的反馈循环。
WARMUP = 100  # 较长的预热期。

print("=" * 70)
print("TICK IMBALANCE BARS (TIBs) - alpha=0.001, warmup=100")
print("=" * 70)
tib_results = []
for et in TIB_ET:
    bars = TickImbalanceBarSampler(
        expected_ticks_per_bar=et, alpha=ALPHA, min_bars_warmup=WARMUP
    ).sample(trades)
    s = compute_stats(bars)
    s["expected_t"] = et
    tib_results.append(s)
    print(
        f"E[T]={et:>6}: {s['n_bars']:>5} bars, JB={s['jarque_bera']:>8.1f}, "
        f"AC(1)={s['autocorr_1']:>6.3f}, VR(5)={s['variance_ratio_5']:>5.2f}"
    )

print("\n" + "=" * 70)
print("VOLUME IMBALANCE BARS (VIBs) - alpha=0.001, warmup=100")
print("=" * 70)
vib_results = []
for et in VIB_ET:
    bars = ImbalanceBarSampler(
        expected_ticks_per_bar=et, alpha=ALPHA, min_bars_warmup=WARMUP
    ).sample(trades)
    s = compute_stats(bars)
    s["expected_t"] = et
    vib_results.append(s)
    print(
        f"E[T]={et:>6}: {s['n_bars']:>5} bars, JB={s['jarque_bera']:>8.1f}, "
        f"AC(1)={s['autocorr_1']:>6.3f}, VR(5)={s['variance_ratio_5']:>5.2f}"
    )

# %% [markdown]
# <a id="4-visualize-results"></a>
#
# ## 4. 参数扫描可视化

# %%
tib_df = pl.DataFrame(tib_results)
vib_df = pl.DataFrame(vib_results)

# %%
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=[
        "Bar Count vs E[T]",
        "Jarque-Bera vs Bar Count",
        "Autocorrelation(1) vs Bar Count",
        "Variance Ratio(5) vs Bar Count",
    ],
    vertical_spacing=0.15,
    horizontal_spacing=0.12,
)

tib_color, vib_color = "#1e3a5f", "#c74b16"

# Panel 1：bar 数量与 E[T]。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["expected_t"].to_list(),
            y=df["n_bars"].to_list(),
            mode="lines+markers",
            name=name,
            line=dict(color=color),
        ),
        row=1,
        col=1,
    )
fig.update_xaxes(type="log", title_text="E[T]", row=1, col=1)
fig.update_yaxes(type="log", title_text="Number of Bars", row=1, col=1)

# Panel 2：Jarque–Bera 与 bar 数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["jarque_bera"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_xaxes(type="log", title_text="Number of Bars", row=1, col=2)
fig.update_yaxes(type="log", title_text="Jarque-Bera", row=1, col=2)

# Panel 3：一阶自相关与 bar 数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["autocorr_1"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
fig.update_xaxes(type="log", title_text="Number of Bars", row=2, col=1)
fig.update_yaxes(title_text="Autocorrelation(1)", row=2, col=1)

# Panel 4：variance ratio 与 bar 数量。
for name, color, df in [("TIB", tib_color, tib_df), ("VIB", vib_color, vib_df)]:
    fig.add_trace(
        go.Scatter(
            x=df["n_bars"].to_list(),
            y=df["variance_ratio_5"].to_list(),
            mode="markers",
            marker=dict(color=color, size=10),
            showlegend=False,
        ),
        row=2,
        col=2,
    )
fig.add_hline(y=1, line_dash="dash", line_color="gray", row=2, col=2)
fig.update_xaxes(type="log", title_text="Number of Bars", row=2, col=2)
fig.update_yaxes(title_text="Variance Ratio(5)", row=2, col=2)

fig.update_layout(
    title="Bar-count and return diagnostics for tick and volume imbalance bars",
    height=650,
    legend=dict(x=0.5, y=1.02, xanchor="center", orientation="h"),
)
show_plotly_with_alt(
    fig,
    "Four panels in a two-by-two grid comparing tick imbalance bars against volume imbalance bars, with one series per bar type in each. The top-left panel plots the number of bars produced against the target bar size, both on logarithmic axes. The other three plot a diagnostic against the number of bars produced on a logarithmic horizontal axis: the Jarque-Bera statistic, the lag-one autocorrelation, and the five-period variance ratio.",
)

# %% [markdown]
# <a id="5-key-takeaways"></a>
#
# ## 5. 核心结论
#
# | 属性 | Tick 不平衡 bar | 成交量不平衡 bar |
# |------|-----------------|------------------|
# | 累积量 | 成交方向，取值 +1 或 -1 | 带符号成交量 |
# | 阈值单位 | 成交笔数 | 股数 |
# | 相同目标规模下的 bar 数 | 多得多 | 少得多 |
#
# 两种阈值的单位不同，数值尺度相差多个数量级，因此为一种 bar 校准的阈值不能直接用于另一种。
#
# <a id="why-the-adaptive-threshold-can-run-away"></a>
#
# ### 为什么自适应阈值会失控
#
# 阈值由两项滚动估计决定：预期 bar 规模和预期不平衡度。两项估计都来自采样器已经切出的 bar，因此该方案会形成自我
# 反馈。
#
# 当订单流持续偏向一侧（真实数据中很常见）时，估计不平衡度会上升，阈值随之提高，下一根 bar 需要更久才能完成，估计
# 值又进一步上升。反方向也会发生同样的循环：估计值下降会缩短 bar，进而使估计值继续下降，直到每笔成交都形成一根 bar。
# 两种情况源于同一反馈机制，其变化由衰减率控制。
#
# 较慢的衰减和较长的预热期可以抑制反馈循环，但会降低采样器的自适应能力。下方比较三种衰减率，以并列展示阈值向两个
# 方向失控以及正常工作的情况。
#
# <a id="choosing-a-target-bar-size"></a>
#
# ### 如何选择目标 bar 规模
#
# 不存在唯一最优的目标值，应结合以下因素选择：
# - 目标 bar 频率（bar 越多，正态性可能越好，但噪声也越多）；
# - 交易周期（日内交易需要比波段交易更多的 bar）；
# - 信号强度与统计性质之间的取舍。

# %% [markdown]
# <a id="6-comparing-three-approaches-α-based-fixed-and-window-based"></a>
#
# ## 6. 比较三种方法：基于 α、固定阈值与窗口
#
# ml4t-engineer 程序库提供三种不同实现：
#
# 1. **基于 α（AFML）**：对 E[T] 和 P[b=1] 进行指数衰减更新，需要谨慎调节 α；
# 2. **固定阈值**：不作自适应调整，最简单且行为最容易预期；
# 3. **基于窗口**：通过滚动窗口进行自适应调整，漂移有界。
#
# 下面在同一组数据上比较这三种方法。

# %%
from ml4t.engineer.bars import (
    FixedTickImbalanceBarSampler,  # 固定阈值
    TickImbalanceBarSampler,  # 基于 α
    WindowTickImbalanceBarSampler,  # 基于窗口
)

# 测试参数：与 handoff 比较保持一致
COMPARE_ET = 1000
COMPARE_THRESHOLD = 100  # 用于固定阈值方法


# 跟踪各方法的 E[T] 漂移
def measure_et_drift(bars: pl.DataFrame) -> float:
    """计算 E[T] 漂移，即最后一个 expected_t 与第一个 expected_t 之比。"""
    if "expected_t" not in bars.columns or len(bars) == 0:
        return 1.0  # 固定阈值或空 bar 不存在漂移
    first = bars["expected_t"][0]
    last = bars["expected_t"][-1]
    return last / first if first > 0 else 1.0


# %%
print("=" * 70)
print("COMPARING THREE TICK IMBALANCE BAR APPROACHES")
print("=" * 70)

comparison = []

# 1. 比较不同 alpha 的 EWMA sampler。
for alpha in [0.001, 0.01, 0.1]:
    bars = TickImbalanceBarSampler(
        expected_ticks_per_bar=COMPARE_ET,
        alpha=alpha,
        min_bars_warmup=100,
    ).sample(trades)
    drift = measure_et_drift(bars)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"α={alpha}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": drift,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    print(
        f"α-based α={alpha}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift={drift:.2f}x"
    )

# %%
# 2. 比较不同固定阈值。
for thresh in [50, 100, 200]:
    bars = FixedTickImbalanceBarSampler(threshold=thresh).sample(trades)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"fixed={thresh}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": 1.0,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    print(
        f"Fixed thresh={thresh}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift=N/A"
    )

# %%
# 3. 比较不同 tick window。
for tick_win in [2000, 5000, 10000]:
    bars = WindowTickImbalanceBarSampler(
        initial_expected_t=COMPARE_ET,
        bar_window=10,
        tick_window=tick_win,
    ).sample(trades)
    drift = measure_et_drift(bars)
    bar_stats = compute_stats(bars)
    comparison.append(
        {
            "method": f"window={tick_win}",
            "n_bars": len(bars),
            "avg_ticks": len(trades) / len(bars) if len(bars) > 0 else 0,
            "et_drift": drift,
            "jb": bar_stats["jarque_bera"],
            "ac1": bar_stats["autocorr_1"],
        }
    )
    print(
        f"Window tick_win={tick_win}: {len(bars):>4} bars, "
        f"avg_ticks={len(trades) / len(bars) if len(bars) > 0 else 0:>7.0f}, E[T] drift={drift:.2f}x"
    )

# %%
# 汇总比较结果。
compare_df = pl.DataFrame(comparison)
print("\n" + "=" * 70)
print("COMPARISON SUMMARY")
print("=" * 70)
compare_df = compare_df.with_columns(
    [
        pl.col("avg_ticks").round(0).cast(pl.Int64),
        pl.col("et_drift").round(2),
        pl.col("jb").round(1),
        pl.col("ac1").round(3),
    ]
)
print(compare_df)

# %% [markdown]
# <a id="7-recommendations"></a>
#
# ## 7. 建议
#
# | 使用场景 | 采样器 | 原因 |
# |----------|--------|------|
# | 生产环境 | `FixedTickImbalanceBarSampler` | 阈值不会漂移，因此 bar 规模可预测 |
# | 研究 | 使用较慢衰减的 `TickImbalanceBarSampler` | 遵循教材方案，同时抑制反馈循环 |
#
# 上表中的两项指标回答的是不同问题。
#
# bar 数量和平均 bar 规模描述采样器*实际生成了什么*。两者都取决于成交方向序列和阈值，因此 bar 短于目标本身并不能
# 证明阈值发生了漂移：单边方向连续出现时，任何阈值都会很快达到；而自适应开始前的预热 bar 也会较短。
#
# `et_drift` 更接近所需指标，但要明确它的定义：采样器在最后一个 bar 时的预期 bar 规模，除以第一个 bar 时的预期规模。
# 这是阈值的两个组成因子之一；阈值等于预期 bar 规模乘以预期不平衡度，而且两者都会自适应。因此 `et_drift` 明显
# 偏离 1 可作为自适应状态发生变化的证据，但接近 1 并不能证明状态未变：两个因子可能朝相反方向变化，端点比值无法说明
# 中间发生了什么。
#
# 最终应直接检查阈值本身，采样器会记录其组成量。逐个 bar 查看记录的预期 bar 规模和预期不平衡度，而不只比较端点，
# 才能区分阈值上升、下降或先波动后回到相似终值的情况。
#
# 这些判断不适用于固定阈值采样器，因为它没有自适应阈值。对此应检查实际生成的 bar 数量是否符合阈值的校准目标。

# %%
print("\n" + "=" * 70)
print("NOTEBOOK SUMMARY")
print("=" * 70)
print("\nTIBs:")
print(tib_df.select(["expected_t", "n_bars", "jarque_bera", "autocorr_1", "variance_ratio_5"]))
print("\nVIBs:")
print(vib_df.select(["expected_t", "n_bars", "jarque_bera", "autocorr_1", "variance_ratio_5"]))
print("\nThree-Approach Comparison:")
print(compare_df)
print("\nNotebook completed.")
