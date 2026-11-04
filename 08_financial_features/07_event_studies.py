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
# <a id="event-studies"></a>
#
# # 事件研究
#
# **第 8 章：特征工程**
# **对应正文**：第 8.6 节 - 组合特征并控制搜索
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 事件研究衡量信号触发、宏观公告和财报等特定事件附近的异常收益，
# 用于评估预测力，是验证交易信号的关键技术。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 理解事件研究方法（MacKinlay，1997）
# 2. 正确计算异常收益
# 3. 计算 CAAR 及正确置信带
# 4. 使用事件研究验证信号
# 5. 识别事件聚集与窗口重叠等常见问题
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# **事件研究流程**：
# 1. 定义事件，如信号触发和公告
# 2. 在估计窗口估计“正常”收益
# 3. 在事件窗口计算异常收益
# 4. 跨事件聚合为 CAAR
# 5. 检验统计显著性
#
# <a id="references"></a>
#
# ## 参考文献
#
# - MacKinlay, A.C.（1997）：《Event Studies in Economics and Finance》
# - Boehmer 等（1991）：事件诱导方差调整
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**。

# %%
"""事件研究：围绕信号触发和宏观公告计算异常收益。"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会启用 ml4t Plotly 模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
# 置信带、柱形着色和显著性判断都使用这个双侧正态临界值。在此处统一声明，修改时三处会同时更新。
Z_CRIT = 1.96
SEED = 42

# %% [markdown]
# `CONF_LEVEL` 在下一个单元格中推导，而不是与上方参数单元格里的 `Z_CRIT` 放在一起；这个位置安排至关重要。
# Papermill 会在带标签的单元格*之后*插入新单元格来注入覆盖值，因此在带标签单元格内计算的内容仍会使用默认值。
# 若在那个单元格中推导置信水平，所有置信带标签看起来都会相同，但被覆盖的临界值却会悄然改变置信带。

# %%
CONF_LEVEL = 2 * stats.norm.cdf(Z_CRIT) - 1
print(f"confidence bands and significance shading use z = {Z_CRIT}, a {CONF_LEVEL:.1%} level")

set_global_seeds(SEED)

# %% [markdown]
# <a id="data-loading"></a>
#
# ## 数据加载
#
# 使用 ETF 数据演示事件研究，并根据动量突破这一交易信号生成事件，
# 作为验证示例。

# %%
from data import load_etfs

etfs = load_etfs()


# 选择高流动性 ETF 进行事件研究
SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD"]

# 过滤
etf_filtered = (
    etfs.filter(pl.col("symbol").is_in(SYMBOLS))
    .filter(
        (pl.col("timestamp") >= datetime.strptime(START_DATE, "%Y-%m-%d"))
        & (pl.col("timestamp") < datetime.strptime(END_DATE, "%Y-%m-%d"))
    )
    .sort(["symbol", "timestamp"])
)

print(f"ETF data: {len(etf_filtered):,} rows")
print(f"Symbols: {etf_filtered['symbol'].n_unique()}")
print(f"Date range: {etf_filtered['timestamp'].min()} to {etf_filtered['timestamp'].max()}")

# %%
# 计算日收益率
returns_df = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
    .drop_nulls()
)

print(f"Returns: {len(returns_df):,} observations")

# 基准：使用 SPY 作为市场代理
benchmark_returns = (
    returns_df.filter(pl.col("symbol") == "SPY")
    .select(["timestamp", "return"])
    .rename({"return": "benchmark_return"})
)

print(f"Benchmark: {len(benchmark_returns):,} days")

# %% [markdown]
# <a id="generate-events"></a>
#
# ## 生成事件
#
# 演示根据**动量突破**，即创 20 日新高，生成事件。
# 实际事件还可以是：
# - 交易信号触发
# - 财报公告
# - FOMC 会议
# - 指数再平衡


# %%
def generate_momentum_breakout_events(
    prices: pl.DataFrame,
    lookback: int = 20,
    min_gap_days: int = 21,
) -> pl.DataFrame:
    """
    价格创 N 日新高时生成事件。

    参数
    ----------
    prices：包含 timestamp、symbol、close 的 DataFrame
    lookback：计算新高的回看天数
    min_gap_days：事件之间的最小间隔，用于避免聚集

    返回
    -------
    包含 timestamp、symbol、event_type 的 DataFrame
    """
    events = []

    for symbol in prices["symbol"].unique().to_list():
        if symbol == "SPY":  # 跳过基准资产
            continue

        symbol_data = prices.filter(pl.col("symbol") == symbol).sort("timestamp")
        close_prices = symbol_data["close"].to_numpy()
        timestamps = symbol_data["timestamp"].to_list()

        last_event_idx = -min_gap_days - 1

        for i in range(lookback, len(close_prices) - 30):  # 为事件窗口预留数据
            # 检查是否创出新高
            if close_prices[i] >= max(close_prices[i - lookback : i]):
                # 检查最小间隔
                if i - last_event_idx >= min_gap_days:
                    events.append(
                        {
                            "timestamp": timestamps[i],
                            "symbol": symbol,
                            "event_type": "momentum_breakout",
                        }
                    )
                    last_event_idx = i

    return pl.DataFrame(events)


# %%
# 生成事件
events_df = generate_momentum_breakout_events(
    etf_filtered.select(["timestamp", "symbol", "close"]),
    lookback=20,
    min_gap_days=30,  # 同一标的的相邻事件至少间隔 30 天
)

print(f"Generated {len(events_df)} events")
print("\nEvents by symbol:")
events_df.group_by("symbol").len().sort("symbol")

# %% [markdown]
# <a id="event-study-manual-implementation"></a>
#
# ## 事件研究：手动实现
#
# 我们将所有标的和基准对齐到同一个日期索引（宽格式收益表），以便通过相对于事件行的整数偏移定位事件窗口，
# 而不使用可能匹配到重复日期的标签查找。
#
# 手工实现展示以下机制：
# 1. 为每个事件提取估计窗口和事件窗口
# 2. 在估计窗口估计市场模型（CAPM）
# 3. 在事件窗口计算异常收益
# 4. 跨事件聚合


# %% [markdown]
# <a id="3a-market-model-estimation"></a>
#
# ### 3a. 市场模型估计
#
# 对每个事件，使用事件前估计窗口估计 CAPM 参数 $\alpha$、$\beta$，
# 建立“正常收益”基准。


# %%
def _estimate_market_model(
    returns_wide: pl.DataFrame,
    event_idx: int,
    symbol: str,
    estimation_window: tuple[int, int],
    min_estimation_obs: int,
) -> tuple[float, float] | None:
    """根据估计窗口估计市场模型 alpha 与 beta。"""
    est_start = event_idx + estimation_window[0]
    est_end = event_idx + estimation_window[1]

    if est_start < 0:
        return None

    est_slice = returns_wide.slice(est_start, est_end - est_start + 1)
    asset_est = est_slice[symbol].to_numpy()
    bench_est = est_slice["benchmark_return"].to_numpy()

    valid = np.isfinite(asset_est) & np.isfinite(bench_est)
    if np.sum(valid) < min_estimation_obs:
        return None

    try:
        slope, intercept, _, _, _ = stats.linregress(bench_est[valid], asset_est[valid])
        return intercept, slope  # alpha, beta
    except Exception:
        return None


# %% [markdown]
# <a id="3b-abnormal-return-computation"></a>
#
# ### 3b. 异常收益计算
#
# 给定估计的 $\alpha$ 和 $\beta$，在事件窗口计算异常收益：
# $AR_t = R_{actual} - (\alpha + \beta \cdot R_{market})$。


# %%
def _compute_abnormal_returns(
    returns_wide: pl.DataFrame,
    event_idx: int,
    event_date,
    symbol: str,
    alpha: float,
    beta: float,
    event_window: tuple[int, int],
) -> tuple[list[dict], dict | None]:
    """计算事件窗口内的异常收益。"""
    evt_start = event_idx + event_window[0]
    evt_end = event_idx + event_window[1]

    if evt_end >= len(returns_wide):
        return [], None

    evt_slice = returns_wide.slice(evt_start, evt_end - evt_start + 1)
    asset_evt = evt_slice[symbol].to_numpy()
    bench_evt = evt_slice["benchmark_return"].to_numpy()
    evt_dates = evt_slice["timestamp"].to_list()

    ars = []
    car = 0.0
    for i, (date, r_actual, r_market) in enumerate(
        zip(evt_dates, asset_evt, bench_evt, strict=False)
    ):
        if not (np.isfinite(r_actual) and np.isfinite(r_market)):
            continue
        r_expected = alpha + beta * r_market
        ar = r_actual - r_expected
        car += ar
        day_relative = event_window[0] + i
        ars.append(
            {
                "event_date": event_date,
                "symbol": symbol,
                "day": day_relative,
                "ar": ar,
                "car_to_day": car,
            }
        )

    event_car = {
        "event_date": event_date,
        "symbol": symbol,
        "car": car,
        "alpha": alpha,
        "beta": beta,
    }
    return ars, event_car


# %% [markdown]
# <a id="3c-aggregation-aar-and-caar"></a>
#
# ### 3c. 聚合：AAR 与 CAAR
#
# 跨事件取平均，得到各相对日期的平均异常收益（AAR），
# 再累积得到 CAAR 与正确标准误：
#
# $$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_{s=1}^{t} \frac{\sigma_s^2}{n_s}}$$


# %%
def _aggregate_to_caar(
    all_ars: list[dict],
    event_cars: list[dict],
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """将异常收益聚合为 AAR 与 CAAR。"""
    ar_df = pl.DataFrame(all_ars) if all_ars else pl.DataFrame()
    car_df = pl.DataFrame(event_cars) if event_cars else pl.DataFrame()

    if len(ar_df) > 0:
        daily_aar = (
            ar_df.group_by("day")
            .agg(
                [
                    pl.col("ar").mean().alias("aar"),
                    pl.col("ar").std().alias("std"),
                    pl.len().alias("n"),
                ]
            )
            .sort("day")
            .with_columns((pl.col("std") / pl.col("n").sqrt()).alias("se"))
        )
        # CAAR 及其标准误
        daily_aar = daily_aar.with_columns(pl.col("aar").cum_sum().alias("caar"))
        daily_aar = daily_aar.with_columns(
            (pl.col("std").pow(2) / pl.col("n")).cum_sum().sqrt().alias("caar_se")
        )
        daily_aar = daily_aar.with_columns(
            [
                (pl.col("aar") / pl.col("se")).alias("t_stat"),
                (pl.col("caar") / pl.col("caar_se")).alias("caar_t_stat"),
            ]
        )
    else:
        daily_aar = pl.DataFrame()

    return ar_df, car_df, daily_aar


# %% [markdown]
# <a id="3d-event-study-wrapper"></a>
#
# ### 3d. 事件研究封装
#
# 该封装协调三个阶段：估计市场模型、计算异常收益、聚合为 CAAR。


# %%
def compute_event_study(
    returns_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    events_df: pl.DataFrame,
    estimation_window: tuple[int, int] = (-60, -6),
    event_window: tuple[int, int] = (-5, 10),
    min_estimation_obs: int = 30,
) -> dict:
    """
    使用上述三阶段流水线计算事件研究。

    参数
    ----------
    returns_df：长格式收益，包含 timestamp、symbol、return
    benchmark_df：基准收益，包含 timestamp、benchmark_return
    events_df：事件，包含 timestamp、symbol
    estimation_window：相对于事件的估计窗口 `(start, end)`
    event_window：相对于事件的事件窗口 `(start, end)`
    min_estimation_obs：估计窗口最少观测数

    返回
    -------
    字典包含：
        - abnormal_returns：按事件日记录 AR 的 DataFrame
        - event_cars：按事件记录 CAR 的 DataFrame
        - daily_aar：按相对日期记录 AAR 的 DataFrame
    """
    # 创建宽格式收益，便于高效查找
    returns_wide = returns_df.pivot(on="symbol", index="timestamp", values="return").sort(
        "timestamp"
    )
    returns_wide = returns_wide.join(benchmark_df, on="timestamp", how="inner")

    dates = returns_wide["timestamp"].to_list()
    date_to_idx = {d: i for i, d in enumerate(dates)}
    symbols = [c for c in returns_wide.columns if c not in ["timestamp", "benchmark_return"]]

    all_ars = []
    event_cars = []

    for row in events_df.iter_rows(named=True):
        event_date = row["timestamp"]
        symbol = row["symbol"]
        if symbol not in symbols or event_date not in date_to_idx:
            continue
        event_idx = date_to_idx[event_date]

        # 检查事件窗口上界
        if event_idx + event_window[1] >= len(dates):
            continue

        # 阶段 1：估计市场模型
        model = _estimate_market_model(
            returns_wide, event_idx, symbol, estimation_window, min_estimation_obs
        )
        if model is None:
            continue
        alpha, beta = model

        # 阶段 2：计算异常收益
        ars, event_car = _compute_abnormal_returns(
            returns_wide, event_idx, event_date, symbol, alpha, beta, event_window
        )
        all_ars.extend(ars)
        if event_car:
            event_cars.append(event_car)

    # 阶段 3：聚合
    ar_df, car_df, daily_aar = _aggregate_to_caar(all_ars, event_cars)

    return {
        "abnormal_returns": ar_df,
        "event_cars": car_df,
        "daily_aar": daily_aar,
        "n_events": len(car_df),
    }


# %%
# 运行事件研究
result = compute_event_study(
    returns_df.select(["timestamp", "symbol", "return"]),
    benchmark_returns,
    events_df,
    estimation_window=(-60, -6),
    event_window=(-5, 10),
)

print(f"Processed {result['n_events']} events")

if len(result["event_cars"]) > 0:
    print("\nCAR Summary:")
    cars = result["event_cars"]["car"].to_numpy()
    print(f"  Mean CAR: {np.mean(cars) * 100:.2f}%")
    print(f"  Median CAR: {np.median(cars) * 100:.2f}%")
    print(f"  Std CAR: {np.std(cars) * 100:.2f}%")

# %% [markdown]
# <a id="visualize-caar-with-confidence-bands"></a>
#
# ## 可视化 CAAR 与置信带
#
# CAAR 的方差是日度 AAR 方差的**累积和**，不是滚动计算；异常收益逐日累积，因此方差也逐日相加：
#
# $$\text{Var}(\text{CAAR}_t) = \sum_{s=1}^{t} \text{Var}(\text{AAR}_s)$$
#
# $$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_{s=1}^{t} \frac{\sigma_s^2}{n_s}}$$

# %%
if len(result["daily_aar"]) > 0:
    daily_aar = result["daily_aar"]

    fig = go.Figure()

    days = daily_aar["day"].to_list()
    caar = daily_aar["caar"].to_numpy() * 100  # 转为百分比
    caar_se = daily_aar["caar_se"].to_numpy() * 100

    # 置信带使用 CONF_LEVEL；Var(CAAR_t) 是日度 AAR 方差的累积和
    upper = caar + Z_CRIT * caar_se
    lower = caar - Z_CRIT * caar_se

    fig.add_trace(
        go.Scatter(
            x=days + days[::-1],
            y=np.concatenate([upper, lower[::-1]]).tolist(),
            fill="toself",
            fillcolor="rgba(10, 22, 40, 0.15)",  # COLORS["blue"] 的不透明度为 15%
            line=dict(width=0),
            name=f"{CONF_LEVEL:.0%} CI",
        )
    )

    # 在置信带上方绘制 CAAR 曲线
    fig.add_trace(
        go.Scatter(
            x=days,
            y=caar,
            mode="lines+markers",
            name="CAAR",
            line=dict(color=COLORS["blue"], width=2),
        )
    )

    # 事件日标记与零值参考线
    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text="Event day",
        annotation_position="top left",
    )
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])

    fig.update_layout(
        title=f"Cumulative average abnormal return around the event, {CONF_LEVEL:.0%} band",
        xaxis_title="Trading days relative to event",
        yaxis_title="Cumulative average abnormal return (%)",
        height=500,
    )

    show_plotly_with_alt(
        fig,
        (
            "A line chart of cumulative average abnormal return, in percent, against trading "
            "days relative to the event, running from five days before to ten days after. A "
            "grey band marks the confidence interval and an amber "
            "vertical line labelled Event day marks day zero. The line starts at zero five "
            "days before, climbs steadily through the pre-event days, and rises most "
            "steeply between the day before and the event day itself, where it reaches its "
            "highest level. After the event it is flat to slightly declining for the rest "
            "of the window, ending a little below its peak. The confidence band is narrow "
            "before the event and widens steadily after it, with its lower edge "
            "coming closer to zero at the right without reaching it."
        ),
    )

# %% [markdown]
# 解读这条曲线时，应将下面两点分开考虑。
#
# 事件前的上升并不能证明预测能力。事件由*动量突破*定义，因此事件前的几天按定义就是价格上涨的日子；
# 从第 -5 天到第 0 天累积异常收益上升，只是图中呈现了事件的定义。应关注第 0 天之后的变化，
# 因为只有这部分在信号触发时是未知的。
#
# 第 0 天之后的曲线基本持平并略有下降，始终位于逐日变宽的置信带内。置信带变宽是机械结果，因为每一天都会向
# 累积和中增加方差；这也说明 CAAR 窗口必须事先固定：若不断延长窗口直到置信带排除零，就等于进行搜索，
# 而这种选择会让置信带更容易排除零。
#
# <a id="daily-abnormal-returns"></a>
#
# ### 日度异常收益
#
# 将 CAAR 分解为逐日贡献，可显示异常收益*在哪些日期*产生。t 统计量超过 `Z_CRIT` 的柱形使用主色，
# 其余柱形颜色较浅；事件日无论是否显著都会突出显示。

# %%
if len(result["daily_aar"]) > 0:
    daily_aar = result["daily_aar"]

    days = daily_aar["day"].to_list()
    aar_pct = (daily_aar["aar"] * 100).to_list()
    t_stats = daily_aar["t_stat"].to_list()

# 根据显著性着色；突出显示事件日
    bar_colors = [
        COLORS["amber"]
        if d == 0
        else (COLORS["blue"] if abs(t) > Z_CRIT else COLORS["silver_muted"])
        for d, t in zip(days, t_stats, strict=True)
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=days, y=aar_pct, marker_color=bar_colors, name="AAR"))
    fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["amber"])

    fig.update_layout(
        title="Average abnormal return by day, shaded by significance",
        xaxis_title="Trading days relative to event",
        yaxis_title="Average abnormal return (%)",
        height=400,
    )

    show_plotly_with_alt(
        fig,
        (
            "A bar chart of average abnormal return in percent by trading day relative to the "
            "event, from five days before to ten days after, against a dashed zero line. "
            "Bars are shaded by significance: those whose t-statistic clears the critical "
            "value are dark, the rest are pale grey, and the event-day bar is amber. The "
            "amber bar at day zero is by far the tallest, several times the height of any "
            "other. Two pre-event bars, three days and one day before, are dark and "
            "positive, so they clear the threshold too. The remaining bars are small and "
            "pale, scattered on both sides of zero, with the post-event days slightly more "
            "often negative than positive."
        ),
    )

# %% [markdown]
# <a id="4b-library-alternative-eventstudyanalysis"></a>
#
# ## 4b. 库替代方案：EventStudyAnalysis
#
# 上述手工实现用于讲解 MacKinlay（1997）方法。
# `ml4t-diagnostic` 还提供稳健方差调整，即 BMP 检验（Boehmer 等，1991），
# 以及 Corrado 秩检验等非参数检验。

# %%
from ml4t.diagnostic.config import EventConfig
from ml4t.diagnostic.config.event_config import WindowSettings
from ml4t.diagnostic.evaluation import EventStudyAnalysis

# 将数据整理为库所需格式
# 收益：date、asset、return
lib_returns = returns_df.select(
    pl.col("timestamp").alias("date"),
    pl.col("symbol").alias("asset"),
    pl.col("return"),
)

# 基准：date、return
lib_benchmark = benchmark_returns.rename({"timestamp": "date", "benchmark_return": "return"})

# 事件：date、asset
lib_events = events_df.select(
    pl.col("timestamp").alias("date"),
    pl.col("symbol").alias("asset"),
)

# 配置事件研究
config = EventConfig(
    window=WindowSettings(
        estimation_start=-60,
        estimation_end=-6,
        event_start=-5,
        event_end=10,
    ),
    model="market_model",
    min_estimation_obs=30,
)

# 运行库版事件研究
lib_analysis = EventStudyAnalysis(
    returns=lib_returns,
    events=lib_events,
    benchmark=lib_benchmark,
    config=config,
)
# 库会对无法拟合而被丢弃的事件发出警告。这是本次分析的事实，而非实现问题，因此捕获这些警告并将其作为输出的一部分；
# 读者需要知道下方数值实际基于多少个事件。
with warnings.catch_warnings(record=True) as _caught:
    warnings.simplefilter("always")
    lib_result = lib_analysis.run()

_skips = [str(w.message) for w in _caught if "Skipped" in str(w.message)]
print(f"events supplied: {len(lib_events)}")
for _msg in _skips:
    print(f"  {_msg}")
if not _skips:
    print("  none skipped")

# %%
# 比较结果
print("=== Library EventStudyAnalysis Results ===\n")
print(lib_result.summary())

# 库默认使用 Boehmer 等（1991）的 BMP 检验，该检验对事件诱导的方差变化稳健；上方手动实现的 t 检验则假设方差恒定。
print("\n=== Robust significance test (library) ===")
print(f"Test: {lib_result.test_name}")
print(f"Test statistic: {lib_result.test_statistic:.2f}")
print(f"P-value: {lib_result.p_value:.4f}")
print(f"Significant at 5%: {'Yes' if lib_result.p_value < 0.05 else 'No'}")

# %% [markdown]
# 手工实现讲解市场模型 $R_i = \alpha + \beta R_m$ 与 CAAR 计算。
# 库额外提供：
#
# | 功能 | 手工实现 | 库实现 |
# |---------|--------|---------|
# | 市场模型 | 是 | 是 |
# | 均值调整模型 | 否 | 是 |
# | BMP 检验（稳健方差） | 否 | 是 |
# | Corrado 秩检验 | 否 | 是 |
# | 事件聚集处理 | 否 | 是 |

# %% [markdown]
# <a id="car-distribution"></a>
#
# ## CAR 分布
#
# 检查单个事件 CAR 分布，可以判断聚合效应来自大量小效应，
# 还是少数大效应。

# %%
if len(result["event_cars"]) > 0:
    cars = result["event_cars"]["car"].to_numpy() * 100

    # 显示两种分布而非一种；原因见下方说明。
    _post = (
        result["abnormal_returns"]
        .filter(pl.col("day") > 0)
        .group_by(["event_date", "symbol"])
        .agg((pl.col("ar").sum() * 100).alias("car_post"))
    )
    post_cars = _post["car_post"].to_numpy()

    for _label, _v in (
        ("full window, days -5 to +10", cars),
        ("post-event only, days +1 to +10", post_cars),
    ):
        print(f"{_label}, across {len(_v)} events:")
        print(f"  mean {_v.mean():+.2f}%   median {np.median(_v):+.2f}%", end="")
        print(
            f"   skewness {float(stats.skew(_v)):+.2f}   share positive {float((_v > 0).mean()):.1%}"
        )

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=cars,
            nbinsx=25,
            marker_color=COLORS["blue"],
            name="CAR distribution",
        )
    )

    # 零值参考线与均值（均值以琥珀色突出显示）
    fig.add_vline(
        x=0,
        line_dash="dot",
        line_color=COLORS["neutral"],
        annotation_text="Zero",
        annotation_position="top left",
    )
    fig.add_vline(
        x=float(np.mean(cars)),
        line_dash="dash",
        line_color=COLORS["amber"],
        annotation_text=f"Mean: {np.mean(cars):.2f}%",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Cumulative abnormal return per event, with zero and mean marked",
        xaxis_title="Cumulative abnormal return over event window (%)",
        yaxis_title="Number of events",
        height=400,
    )

    show_plotly_with_alt(
        fig,
        (
            "A histogram of cumulative abnormal return per event, in percent, with the count "
            "of events on the vertical axis. The bulk of the distribution sits between "
            "about minus five and plus ten percent, with a tall bar just above zero and a "
            "roughly symmetric fall-off on both sides; a few isolated events sit far out "
            "in each tail. Two vertical dashed lines cross the distribution near its "
            "centre, one labelled Zero and one labelled with the mean, the mean line "
            "sitting a little to the right of zero. The gap between them is small relative "
            "to the width of the distribution."
        ),
    )

    # 统计检验：平均 CAR = 0
    t_stat, p_value = stats.ttest_1samp(cars, 0)

    print("\nStatistical Test (H0: Mean CAR = 0):")
    print(f"  Mean CAR: {np.mean(cars):.2f}%")
    print(f"  Median CAR: {np.median(cars):.2f}%")
    print(f"  T-statistic: {t_stat:.2f}")
    print(f"  P-value: {p_value:.4f}")
    print(f"  Significant at 5%: {'Yes' if p_value < 0.05 else 'No'}")

# %% [markdown]
# **解读**：图上方打印了两行数字，直方图展示的是第一行。
#
# 对每一行，都应结合均值、中位数、偏度和正向事件占比进行比较。这些统计量共同说明聚合结果代表的是典型事件，
# 还是由少数大事件主导：如果均值和中位数接近、偏度接近零，且正向事件占比远高于一半，说明效应分布于整个样本；
# 如果均值远高于接近零的中位数，则说明效应由少数事件产生。这个区别很重要，因为两种情况下 t 统计量都可能显著，
# 但只有第一种聚合结果适合用于确定仓位规模。
#
# 两行之间的对比正是使用这些分布的目的；在本样本中，两行对效应符号给出的判断并不一致。完整窗口覆盖事件前 5 天至
# 事件后 10 天。事件前的这些日期并非随意选择：事件正是因为这一时段内价格上涨而被选中的，因此样本选择部分依据了
# 第一行所测量的数量。这种选择不会强制异常收益为正，因为异常收益要减去拟合的市场收益，股票价格可以上涨而残差下跌；
# 此外，事件后的大幅亏损也可能抵消事件前的涨幅。但这种选择确实会使完整窗口的图形向上偏，且研究无法分离出偏差幅度；
# 仅这一点就足以说明，第一行不能作为突破后表现的证据。第二行剔除了这些事件前日期，只保留信号触发时尚未知的部分。
#
# 在本样本中，窗口划分决定了效应符号；本 notebook 前面的 CAAR 图也呈现了相同形态：大部分上升都发生在第 0 天之前。
# 拆分窗口才能将样本选择与研究发现区分开来；对于由信号而非公告选出的事件，事件研究首先就应这样处理。
#
# 仅凭少数 ETF 上约百次突破的一个样本无法得出定论，单个窗口中的一个数字也不足以支持任何决策。
# 这项比较所确立的是方法：每次都单独报告事件后窗口，让读者同时看到两个窗口的结果。

# %% [markdown]
# <a id="event-study-heatmap"></a>
#
# ## 事件研究热图
#
# 展示不同事件与相对日期的异常收益，以识别形态。

# %%
if len(result["abnormal_returns"]) > 0:
    ar_df = result["abnormal_returns"]

    # 创建唯一事件标识；同一 date + symbol 可能有多个事件
    ar_df = ar_df.with_columns(
        (pl.col("event_date").dt.strftime("%Y-%m-%d") + "_" + pl.col("symbol")).alias("event_id")
    )

    # 转为宽格式：event × day
    ar_pivot = ar_df.pivot(on="day", index="event_id", values="ar").sort("event_id")

    # 转换为 numpy，绘制热力图
    day_cols = sorted([c for c in ar_pivot.columns if c != "event_id"], key=lambda x: int(x))
    ar_matrix = ar_pivot.select(day_cols).to_numpy() * 100

    # 最多展示 30 个事件，保证可读性
    if len(ar_matrix) > 30:
        ar_matrix = ar_matrix[:30]
        event_ids = ar_pivot["event_id"].to_list()[:30]
    else:
        event_ids = ar_pivot["event_id"].to_list()

    # ML4T 发散色标以零为中心（红色表示负 AR，绿色表示正 AR）
    diverging_scale = [
        [0.0, COLORS["negative"]],
        [0.5, COLORS["silver_muted"]],
        [1.0, COLORS["positive"]],
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=ar_matrix,
            x=day_cols,
            y=event_ids,
            colorscale=diverging_scale,
            zmid=0,
            colorbar=dict(title="AR (%)"),
        )
    )

    fig.add_vline(x=0, line_dash="dash", line_color=COLORS["amber"], line_width=2)

    fig.update_layout(
        title="Abnormal return by event and day, one row per event",
        xaxis_title="Trading days relative to event",
        yaxis_title="Event (date + symbol)",
        height=600,
    )

    show_plotly_with_alt(
        fig,
        (
            "A heatmap with one row per event, labelled by date and ticker down the left "
            "edge, and trading days relative to the event across the bottom from five "
            "before to ten after. Cells are shaded by abnormal return on a diverging "
            "scale, green for positive and red for negative, with a colour bar at the "
            "right. A dashed amber vertical line marks the event day. Most of the grid is "
            "pale, including the event-day column, where only one or two rows show a "
            "strong green; the largest individual cells, in both directions, are scattered "
            "through the pre- and post-event days rather than concentrated at day zero."
        ),
    )

# %% [markdown]
# <a id="caveats-and-best-practices"></a>
#
# ## 注意事项与最佳实践
#
# <a id="event-clustering"></a>
#
# ### 事件聚集
#
# 同一天发生多个事件时（例如板块级公告），横截面相关会抬高 t 统计量。
# 解决办法包括：
# - 使用组合层面收益
# - 对标准误进行聚集调整
# - 每日聚合为一个“事件”
#
# <a id="overlapping-windows"></a>
#
# ### 窗口重叠
#
# 如果事件间隔较近，估计窗口与事件窗口可能重叠，从而污染“正常收益”估计。
# 解决办法包括：
# - 强制事件之间保持最小间隔，本例使用 30 天
# - 使用更短估计窗口
# - 使用日历时间投资组合方法
#
# <a id="confounding-events"></a>
#
# ### 混杂事件
#
# 窗口内的财报、宏观新闻等其他事件可能造成混杂。
# 解决办法包括：
# - 筛查混杂事件
# - 使用匹配对照
# - 分析子样本

# %% [markdown]
# <a id="using-event-studies-for-signal-validation"></a>
#
# ## 使用事件研究验证信号
#
# 事件研究通过检验由信号生成的“事件”是否产生异常收益，验证交易信号。


# %%
def validate_signal_with_event_study(
    returns_df: pl.DataFrame,
    benchmark_df: pl.DataFrame,
    signal_df: pl.DataFrame,
    signal_column: str = "signal",
    threshold: float = 2.0,
    event_window: tuple[int, int] = (-5, 10),
) -> dict:
    """
    使用事件研究方法验证交易信号。

    参数
    ----------
    returns_df：长格式收益
    benchmark_df：基准收益
    signal_df：信号取值，包含 timestamp、symbol、signal
    signal_column：信号字段名
    threshold：触发事件的 Z-score 阈值
    event_window：事件前后需要分析的天数

    返回
    -------
    包含多头与空头事件研究结果的字典
    """
    # 对信号执行横截面 Z-score
    signal_zscored = signal_df.with_columns(
        (
            (pl.col(signal_column) - pl.col(signal_column).mean().over("timestamp"))
            / pl.col(signal_column).std().over("timestamp")
        ).alias("zscore")
    )

    # 根据极端信号生成事件
    long_events = (
        signal_zscored.filter(pl.col("zscore") > threshold)
        .select(["timestamp", "symbol"])
        .with_columns(pl.lit("long_signal").alias("event_type"))
    )

    short_events = (
        signal_zscored.filter(pl.col("zscore") < -threshold)
        .select(["timestamp", "symbol"])
        .with_columns(pl.lit("short_signal").alias("event_type"))
    )

    print(f"Long signal events: {len(long_events)}")
    print(f"Short signal events: {len(short_events)}")

    results = {}

    if len(long_events) > 10:
        results["long"] = compute_event_study(
            returns_df, benchmark_df, long_events, event_window=event_window
        )

    if len(short_events) > 10:
        results["short"] = compute_event_study(
            returns_df, benchmark_df, short_events, event_window=event_window
        )

    return results


# %% [markdown]
# 示例：将动量信号的每次触发都视为一个事件，检验其后是否出现异常收益，以此验证该信号。

# %%
prices_wide = (
    etf_filtered.select(["timestamp", "symbol", "close"])
    .pivot(on="symbol", index="timestamp", values="close")
    .sort("timestamp")
)

symbols = [c for c in prices_wide.columns if c != "timestamp"]

# 21 日动量
momentum = prices_wide.select(
    pl.col("timestamp"), *[(pl.col(s) / pl.col(s).shift(21) - 1).alias(s) for s in symbols]
)

# 转换为长格式
momentum_long = (
    momentum.unpivot(index="timestamp", variable_name="symbol", value_name="momentum")
    .drop_nulls()
    .filter(pl.col("momentum").is_finite())
)

print(f"Momentum signal: {len(momentum_long):,} observations")

# %%
# 验证动量信号
validation = validate_signal_with_event_study(
    returns_df.select(["timestamp", "symbol", "return"]),
    benchmark_returns,
    momentum_long,
    signal_column="momentum",
    threshold=1.5,
)

if "long" in validation and len(validation["long"]["daily_aar"]) > 0:
    print("\nLong Signal Validation:")
    aar_long = validation["long"]["daily_aar"]
    final_caar = aar_long["caar"].to_numpy()[-1] * 100
    final_t = aar_long["caar_t_stat"].to_numpy()[-1]
    print(f"  Final CAAR: {final_caar:.2f}%")
    print(f"  CAAR t-stat: {final_t:.2f}")
    print(f"  Significant: {'Yes' if abs(final_t) > Z_CRIT else 'No'}")

if "short" in validation and len(validation["short"]["daily_aar"]) > 0:
    print("\nShort Signal Validation:")
    aar_short = validation["short"]["daily_aar"]
    final_caar = aar_short["caar"].to_numpy()[-1] * 100
    final_t = aar_short["caar_t_stat"].to_numpy()[-1]
    print(f"  Final CAAR: {final_caar:.2f}%")
    print(f"  CAAR t-stat: {final_t:.2f}")
    print(f"  Significant: {'Yes' if abs(final_t) > Z_CRIT else 'No'}")

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="methodology"></a>
#
# ### 方法
#
# - **估计窗口**：事件前 60 天，排除 5 天间隔
# - **事件窗口**：事件前 5 天至事件后 10 天
# - **模型**：市场模型（$R_i = \alpha + \beta \cdot R_{market}$）
#
# <a id="key-formulas"></a>
#
# ### 核心公式
#
# | 指标 | 公式 |
# |--------|---------|
# | 异常收益 | $AR = R_{actual} - (\alpha + \beta \cdot R_{market})$ |
# | CAR | 事件窗口内 AR 的累积和 |
# | CAAR | 跨事件的 CAR 平均值 |
# | CAAR 标准误 | $\sqrt{\sum_{s=1}^{t} \sigma_s^2 / n_s}$ |
#
# <a id="interpretation-guide"></a>
#
# ### 结果解读指南
#
# | 形态 | 含义 | 交易含义 |
# |---------|---------|---------------------|
# | 事件前漂移 | 信息泄漏 | 事件后 alpha 有限 |
# | 事件日跳变 | 干净公告效应 | 事件时点很重要 |
# | 事件后漂移 | 反应不足 | 事件后动量 |
# | 反转 | 过度反应 | 均值回归 |
#
# <a id="caveats"></a>
#
# ### 限制
#
# - 事件聚集会抬高 t 统计量
# - 窗口重叠会污染估计
# - 需要筛查混杂事件

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **对齐很重要**：在共享日期索引上按整数偏移定位事件窗口，避免重复或缺失日期导致窗口错位。
#
# 2. **CAAR 方差是累积的**：$\text{SE}(\text{CAAR}_t) = \sqrt{\sum_s
#    \sigma_s^2 / n_s}$；每日方差相加，而不是通过滚动公式传播。
#
# 3. **事件研究用于验证信号**：如果信号有预测力，由信号触发的“事件”
#    应产生显著异常收益。
#
# 4. **注意事件聚集**：同日事件违反 t 检验所依赖的独立性假设。
#
# 5. **最小间隔用于防止重叠**：同一标的的事件之间至少间隔 20-30 天，
#    以避免估计窗口重叠。
#
# <a id="next-notebook"></a>
#
# ### 后续 notebook
#
# - `case_study_feature_summary`：跨案例研究特征清单
