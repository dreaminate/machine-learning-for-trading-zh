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
# # 事件研究
#
# **第 8 章：特征工程**
# **对应正文**：第 8.6 节 - 组合特征并控制搜索
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 事件研究衡量信号触发、宏观公告和财报等特定事件附近的异常收益，
# 用于评估预测力，是验证交易信号的关键技术。
#
# ## 学习目标
#
# 1. 理解事件研究方法（MacKinlay，1997）
# 2. 正确计算异常收益
# 3. 计算 CAAR 及正确置信带
# 4. 使用事件研究验证信号
# 5. 识别事件聚集与窗口重叠等常见问题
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
# ## 参考文献
#
# - MacKinlay, A.C. (1997). "Event Studies in Economics and Finance"
# - Boehmer et al. (1991). Event-induced variance adjustments
#
# ## 数据使用原则
#
# 所有示例均使用**真实 ETF 数据**。

# %%
"""事件研究：衡量信号触发与宏观公告附近的异常收益。"""

from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from scipy import stats

from utils.reproducibility import set_global_seeds

warnings.filterwarnings("ignore")

# %% tags=["parameters"]
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 1. 加载数据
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
# ## 2. 生成事件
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
# ## 3. 事件研究：手工实现
#
# **关键要求**：使用 MultiIndex 或对齐 DataFrame 正确索引，
# 不要对可能不唯一的索引调用 `get_loc()`。
#
# 手工实现展示以下机制：
# 1. 为每个事件提取估计窗口和事件窗口
# 2. 在估计窗口估计市场模型（CAPM）
# 3. 在事件窗口计算异常收益
# 4. 跨事件聚合


# %% [markdown]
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
# ### 3c. 聚合：AAR 与 CAAR
#
# 跨事件取平均，得到各相对日期的 Average Abnormal Return（AAR），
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
# ## 4. 使用正确置信带展示 CAAR
#
# **关键要求**：CAAR 方差是日度 AAR 方差的**累积和**，不是滚动计算。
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

    # CAAR 曲线
    fig.add_trace(
        go.Scatter(
            x=days,
            y=caar,
            mode="lines+markers",
            name="CAAR",
            line=dict(color="steelblue", width=2),
        )
    )

    # 95% 置信带；使用正确公式
    upper = caar + 1.96 * caar_se
    lower = caar - 1.96 * caar_se

    fig.add_trace(
        go.Scatter(
            x=days + days[::-1],
            y=np.concatenate([upper, lower[::-1]]).tolist(),
            fill="toself",
            fillcolor="rgba(70, 130, 180, 0.2)",
            line=dict(width=0),
            name="95% CI",
        )
    )

    # 事件日标记
    fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Event Day")
    fig.add_hline(y=0, line_dash="dot", line_color="gray")

    fig.update_layout(
        title="Cumulative Average Abnormal Return (CAAR) - Momentum Breakouts",
        xaxis_title="Days Relative to Event",
        yaxis_title="CAAR (%)",
        height=500,
    )

    fig.show()

# %%
# 输出日度 AAR 与 CAAR 表
if len(result["daily_aar"]) > 0:
    daily_aar = result["daily_aar"]
    print("\nDaily AAR and CAAR:")
    print("-" * 80)
    print(f"{'Day':>5} {'AAR (%)':>10} {'t-stat':>10} {'CAAR (%)':>12} {'CAAR t':>10} {'n':>8}")
    print("-" * 80)

    for row in daily_aar.iter_rows(named=True):
        sig = "*" if abs(row["t_stat"]) > 1.96 else ""
        caar_sig = "*" if abs(row["caar_t_stat"]) > 1.96 else ""
        print(
            f"{row['day']:>5} {row['aar'] * 100:>10.3f} {row['t_stat']:>10.2f}{sig}"
            f" {row['caar'] * 100:>12.3f} {row['caar_t_stat']:>10.2f}{caar_sig} {row['n']:>8}"
        )

    print("-" * 80)
    print("* = significant at 5%")

# %% [markdown]
# ## 4b. 库替代方案：EventStudyAnalysis
#
# 上述手工实现用于讲解 MacKinlay（1997）方法。
# `ml4t-diagnostic` 还提供稳健方差调整，即 BMP test（Boehmer 等，1991），
# 以及 Corrado rank test 等非参数检验。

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
lib_result = lib_analysis.run()

# %%
# 比较结果
print("=== Library EventStudyAnalysis Results ===\n")
print(lib_result.summary())

# 库提供手工实现没有的检验：
print("\n=== Additional Statistical Tests ===")
if hasattr(lib_result, "bmp_test"):
    print(f"BMP test (robust to event-induced variance): t={lib_result.bmp_test['t_stat']:.2f}")
if hasattr(lib_result, "corrado_test"):
    print(f"Corrado rank test (non-parametric): z={lib_result.corrado_test['z_stat']:.2f}")

# %% [markdown]
# 手工实现讲解市场模型 $R_i = \alpha + \beta R_m$ 与 CAAR 计算。
# 库额外提供：
#
# | 功能 | 手工实现 | 库实现 |
# |---------|--------|---------|
# | Market model | 是 | 是 |
# | Mean-adjusted model | 否 | 是 |
# | BMP test（稳健方差） | 否 | 是 |
# | Corrado rank test | 否 | 是 |
# | Event clustering 处理 | 否 | 是 |

# %% [markdown]
# ## 5. CAR 分布
#
# 检查单个事件 CAR 分布，可以判断聚合效应来自大量小效应，
# 还是少数大效应。

# %%
if len(result["event_cars"]) > 0:
    cars = result["event_cars"]["car"].to_numpy() * 100

    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=cars,
            nbinsx=25,
            marker_color="steelblue",
            name="CAR Distribution",
        )
    )

    # 均值线与零线
    fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Zero")
    fig.add_vline(
        x=np.mean(cars),
        line_dash="solid",
        line_color="green",
        annotation_text=f"Mean: {np.mean(cars):.2f}%",
    )

    fig.update_layout(
        title="Distribution of Event CARs",
        xaxis_title="Cumulative Abnormal Return (%)",
        yaxis_title="Frequency",
        height=400,
    )

    fig.show()

    # 统计检验：平均 CAR = 0
    t_stat, p_value = stats.ttest_1samp(cars, 0)

    print("\nStatistical Test (H0: Mean CAR = 0):")
    print(f"  Mean CAR: {np.mean(cars):.2f}%")
    print(f"  Median CAR: {np.median(cars):.2f}%")
    print(f"  T-statistic: {t_stat:.2f}")
    print(f"  P-value: {p_value:.4f}")
    print(f"  Significant at 5%: {'Yes' if p_value < 0.05 else 'No'}")

# %% [markdown]
# **结果解读**：如果 CAR 分布右偏且正均值统计显著，说明动量突破后确实存在异常收益，
# 而不是仅由少数异常事件造成。如果分布双峰，或由少数事件造成严重偏斜，
# 聚合 CAAR 就不适合用于策略设计。均值与中位数比较也很重要：
# 如果中位数接近零而均值为正，说明结果由少数大事件驱动。

# %% [markdown]
# ## 6. 事件研究热力图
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

    fig = go.Figure(
        data=go.Heatmap(
            z=ar_matrix,
            x=day_cols,
            y=event_ids,
            colorscale="RdBu",
            zmid=0,
            colorbar=dict(title="AR (%)"),
        )
    )

    fig.add_vline(x=0, line_dash="dash", line_color="yellow", line_width=2)

    fig.update_layout(
        title="Abnormal Returns Heatmap (Events x Days)",
        xaxis_title="Days Relative to Event",
        yaxis_title="Event Date",
        height=600,
    )

    fig.show()

# %% [markdown]
# ## 7. 限制与实务提示
#
# ### 事件聚集
#
# 同一天发生多个事件时，例如板块级公告，横截面相关会抬高 t-statistic。
# 解决办法包括：
# - 使用组合层面收益
# - 针对聚集调整标准误
# - 每日聚合为一个“事件”
#
# ### 窗口重叠
#
# 如果事件间隔较近，估计窗口与事件窗口可能重叠，污染“正常收益”估计。
# 解决办法包括：
# - 强制事件之间保持最小间隔，本例使用 30 天
# - 使用更短估计窗口
# - 使用 calendar-time portfolio 方法
#
# ### 混杂事件
#
# 窗口内的财报、宏观新闻等其他事件可能造成混杂。
# 解决办法包括：
# - 筛查混杂事件
# - 使用匹配对照
# - 分析子样本

# %% [markdown]
# ## 8. 使用事件研究验证信号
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


# %%
# 示例：验证动量信号
# 创建动量信号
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
    print(f"  Significant: {'Yes' if abs(final_t) > 1.96 else 'No'}")

if "short" in validation and len(validation["short"]["daily_aar"]) > 0:
    print("\nShort Signal Validation:")
    aar_short = validation["short"]["daily_aar"]
    final_caar = aar_short["caar"].to_numpy()[-1] * 100
    final_t = aar_short["caar_t_stat"].to_numpy()[-1]
    print(f"  Final CAAR: {final_caar:.2f}%")
    print(f"  CAAR t-stat: {final_t:.2f}")
    print(f"  Significant: {'Yes' if abs(final_t) > 1.96 else 'No'}")

# %% [markdown]
# ## 9. 总结
#
# ### 方法
#
# - **估计窗口**：事件前 60 天，排除 5 天 gap
# - **事件窗口**：事件前 5 天至事件后 10 天
# - **模型**：市场模型（$R_i = \alpha + \beta \cdot R_{market}$）
#
# ### 核心公式
#
# | 指标 | 公式 |
# |--------|---------|
# | 异常收益 | $AR = R_{actual} - (\alpha + \beta \cdot R_{market})$ |
# | CAR | 事件窗口内 AR 累积和 |
# | CAAR | 跨事件平均 CAR |
# | CAAR SE | $\sqrt{\sum_{s=1}^{t} \text{Var}(AAR_s) / n}$ |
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
# ### 限制
#
# - 事件聚集会抬高 t-stat
# - 窗口重叠会污染估计
# - 需要筛查混杂事件

# %% [markdown]
# ## 要点
#
# 1. **必须正确索引**：使用对齐 DataFrame，不要对可能不唯一的索引调用 `get_loc()`。
#
# 2. **CAAR 方差是累积量**：SE(CAAR_t) = sqrt(日方差之和)，
#    不能使用简单传播公式。
#
# 3. **事件研究用于验证信号**：如果信号有预测力，由信号触发的“事件”
#    应产生显著异常收益。
#
# 4. **注意事件聚集**：同日事件违反 t-test 所依赖的独立性假设。
#
# 5. **最小间隔用于防止重叠**：同一标的事件间至少相隔 20-30 天，
#    保持估计窗口干净。
#
# ### 后续 Notebook
#
# - `case_study_feature_summary`：跨案例特征清单
