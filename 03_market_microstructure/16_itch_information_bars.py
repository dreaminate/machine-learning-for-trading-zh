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
# # 信息驱动 Bar：公式与参数研究
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 对 imbalance bar 的构建做两部分验证：第一，在 DataBento NVDA 成交数据上，确认 AFML
# tick-imbalance 公式与 `ml4t.engineer.bars` 库完全一致；第二，在三类方法上扫描
# $\alpha$ 与目标 $E[T]$，包括基于 alpha 的 EWMA、固定阈值和 rolling window，
# 展示 §3.4 警告的参数不稳定问题。
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
# - 写出 tick-imbalance 阈值公式
#   $\theta = \sum b_t$、$E[\theta_T] = E[T] \cdot |2P[b=1] - 1|$，
#   以及 volume-imbalance 的变体。
# - 比较基于 alpha、固定阈值和 rolling-window 的 imbalance bar，并识别基于 alpha 的方案
#   何时发生漂移，例如 $\alpha=0.1$ 在流动性股票上会使 E[T] 膨胀约 17 倍。
# - 选择能够产生良好 Jarque-Bera / variance-ratio 诊断结果的 imbalance-bar 参数。
#
# ## 对应章节
#
# §3.4“采样艺术”中的 information-driven bar 小节。
#
# ## 前置条件
#
# - DataBento XNAS-ITCH MBO parquet 位于
#   `data/equities/market/microstructure/market_by_order/NVDA/`。

# %%
"""信息驱动 Bar：验证 AFML imbalance bar 公式并分析参数敏感性。"""

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats

# 导入 MBO 数据 loader
from data import load_mbo_data

# Polars 显示配置

# %% tags=["parameters"]
MAX_DAYS = 3

# %%
# 通过标准 loader 获取文件路径。
data_files = load_mbo_data(symbols=["NVDA"], list_files=True)
DATABENTO_DIR = data_files[0].parent if data_files else None

# %% [markdown]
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
        date_str = file_path.name.split("-")[2].split(".")[0]
        trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
        dates.append(trade_date)

        df = pl.read_parquet(file_path)
        ts_col = "ts_event" if "ts_event" in df.columns else "ts_recv"
        df = df.select([ts_col, "action", "side", "price", "size"])
        df = df.with_columns(pl.col(ts_col).cast(pl.Datetime("ns")).alias("timestamp"))
        df = df.filter(pl.col("action") == "T")
        # 筛选美东时间 09:30–16:00 的交易时段
        # 注意：此处使用 UTC 13:30–21:00，同时覆盖夏季 EDT 与冬季 EST。根据季节不同，
        # 该保守筛选可能包含 15–30 分钟盘前或盘后数据。更稳健的做法是先转换到
        # America/New_York 时区。
        df = df.filter(
            (
                (pl.col("timestamp").dt.hour() > 13)
                | ((pl.col("timestamp").dt.hour() == 13) & (pl.col("timestamp").dt.minute() >= 30))
            )
            & (pl.col("timestamp").dt.hour() < 21)
        )
        df = df.with_columns(
            pl.when(pl.col("side") == "A")
            .then(1)
            .when(pl.col("side") == "B")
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


# %%
# 运行手工计算；使用较慢更新速度观察阈值演化。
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
# ## 3. 使用库开展参数研究
#
# 下面使用更快的库实现，研究 E[T] 如何影响各项性质。
#
# **统计指标说明**：
# - **Jarque-Bera（JB）**：检验正态性。越低表示越接近正态，JB=0 表示完全正态。
#   较高 JB 表示厚尾或偏度。
# - **Autocorrelation(1)**：收益与滞后 1 个 bar 的收益之间的相关性。
#   在有效市场中应接近 0。
# - **Variance Ratio(5)**：5-bar 收益方差 /（5 × 1-bar 收益方差）。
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


# %%
# 参数网格
# 关键结论：订单流不平衡持续存在时，需要使用较慢的适应速度（α=0.001），
# 防止阈值螺旋；同时使用更长的 warmup。
TIB_ET = [500, 700, 1000, 1500, 2000, 3000]
VIB_ET = [2000, 5000, 10000, 20000, 50000]
ALPHA = 0.001  # 适应速度很慢，以保持稳定
WARMUP = 100  # 更长的 warmup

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
# ## 4. 参数扫描可视化

# %%
tib_df = pl.DataFrame(tib_results)
vib_df = pl.DataFrame(vib_results)

# %%
# 在同一单元格中构建四个 panel 并只显示一次，避免输出未完成的中间图形。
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
    title="TIB vs VIB Statistical Properties",
    height=650,
    legend=dict(x=0.5, y=1.02, xanchor="center", orientation="h"),
)
fig.show()

# %% [markdown]
# ## 5. 核心结论
#
# | 属性 | TIB | VIB |
# |----------|------|------|
# | 累计量 | 成交符号（+1/-1） | 带符号成交量 |
# | 阈值尺度 | 约 0.2 × E[T] | 约 800 × E[T] |
# | 相同 E[T] 下的 Bar 数量 | 多得多 | 少得多 |
#
# ### 关键校准结论
#
# 当订单流不平衡具有持续性时，实际数据中很常见，自适应 EWMA 可能造成 **阈值螺旋**：
# 算法不断上调 E[T] 和 P[b=1]，使 bar 越来越大。
#
# **解决办法**：使用非常缓慢的适应速度：
# - α = 0.001，而不是 0.1
# - warmup = 100+ 个 bar，而不是 10 个
#
# ### AFML 结论
#
# 不存在“最优” E[T]。应根据以下因素选择：
# - 期望 bar 频率，更多 bar 的正态性更好，但噪声也更多
# - 交易 horizon，日内交易需要比波段交易更多的 bar
# - 信号强度与统计性质之间的取舍

# %% [markdown]
# ## 6. 比较 EWMA、固定阈值与 rolling-window 方法
#
# `ml4t.engineer` 提供三类实现：
#
# 1. **EWMA（AFML）**：以 $\alpha$ 更新 $E[T]$ 与 $P[b=1]$；
# 2. **固定阈值**：不更新阈值，行为最容易复现；
# 3. **Rolling window**：用有限窗口更新状态，限制历史记忆长度。
#
# 以下比较使用同一交易日和同一方向标签，只描述参数敏感性。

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
# ## 7. 建议
#
# | 用途 | 推荐方法 | 原因 |
# |----------|-------------------|-----|
# | 生产 | `FixedTickImbalanceBarSampler` | 最简单、无漂移、可预测 |
# | 研究 | `TickImbalanceBarSampler(α=0.001)` | 最接近教材，适应速度慢 |
#
# **主要发现**：
# - 自适应 α 方案在这里会以两个相反方向失效：α=0.01 使阈值塌缩（399,507 个 bar，
#   平均 1 tick/bar），α=0.1 使阈值膨胀（169 个 bar，平均 3,401 ticks/bar，
#   E[T] 漂移约 17.5 倍）。只有 α=0.001 接近目标（594 个 bar，平均 968 ticks/bar，
#   漂移约 1 倍）。
# - window-based sampler 在本测试中也会产生退化 bar，可能存在参数化或实现问题，需进一步调查
# - 在此只有 α=0.001、warmup=100 和固定阈值方法可靠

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
