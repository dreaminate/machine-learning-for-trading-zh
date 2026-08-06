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
# # Databento MBO：多日 bar 阈值校准
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 目的
#
# 使用 10 个 NVDA 交易日的 MBO 数据校准 bar 采样参数，这是单日 ITCH 样本无法完成的
# 工作。本研究回答两个问题：每日成交量变化如何转化为 bar 数量不稳定性，以及
# imbalance bar 参数在不同市场状态下有多稳健？
#
# ## 学习目标
#
# 完成本 notebook 后，你将能够：
# - 使用 Polars streaming 高效加载并处理多日 MBO 成交数据；
# - 量化每日成交量变化及其对固定阈值 bar 数量的影响；
# - 为目标每日 bar 数校准 dollar、volume 和 imbalance bar 阈值；
# - 根据逐日诊断结果提出可用于生产的校准方法。
#
# ## 对应章节
#
# 第 §3.4 节 *The Art of Sampling* 中关于多日校准与固定阈值 imbalance bar 的段落。
#
# ## 前置条件
#
# - DataBento XNAS-ITCH MBO Parquet 位于
#   `data/equities/market/microstructure/market_by_order/NVDA/`，包含 2024 年 11 月的
#   10 个交易日。
#
# ---

# %% [markdown]
# ## 1. 环境设置

# %%
"""Databento MBO 多日 bar 校准研究：跨交易日校准采样参数。"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ML4T 路径解析与 MBO 数据加载器
from data import load_mbo_data
from utils.paths import get_output_dir

# %% tags=["parameters"]
# 生产默认值；Papermill 在 CI 中注入覆盖参数
N_DAYS = 10  # 分析的交易日数量
MAX_ROWS_PER_DAY = 0  # 0 表示读取全部行

# %%
# 绘图样式配置
sns.set_style("whitegrid")

# Polars 显示配置

# %%
# 目录与参数配置
OUTPUT_DIR = get_output_dir(3, "databento")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYMBOL = "NVDA"
# 通过规范 loader 获取文件路径，同时兼容新旧路径
data_files = load_mbo_data(symbols=[SYMBOL], list_files=True)
SYMBOL_DATA_DIR = data_files[0].parent if data_files else None

# 多日校准配置
TARGET_BARS_PER_DAY = 500  # RTH 共 6.5 小时，约每分钟一根 bar
THRESHOLD_LABEL_FMTS = {
    "time": lambda t: f"{int(t)}m",
    "tick": lambda t: f"{int(t):,}",
    "volume": lambda t: f"{int(t / 1000)}K",
    "dollar": lambda t: f"${int(t / 1000)}K",
}

# 标准化 MAX_ROWS_PER_DAY；0 表示不限制
if MAX_ROWS_PER_DAY == 0:
    MAX_ROWS_PER_DAY = None

# %% [markdown]
# ## 2. 多日数据加载
#
# 从多个交易日加载成交数据并准备校准分析。筛选 Regular Trading Hours，
# 即美东时间 09:30–16:00，对应 UTC 13:30–21:00。

# %% [markdown]
# ### 加载单日成交
#
# 将单个 Parquet 文件解析为带主动方方向分类的 RTH 成交记录。


# %%
def _load_day_trades(file_path: Path, max_rows_per_day: int | None = None) -> pl.DataFrame:
    """从单日 parquet 加载并处理成交记录。

    筛选常规交易时段（13:30-21:00 UTC），并按 Databento MBO 约定映射主动成交方向。
    """
    # 从文件名 xnas-itch-YYYYMMDD.mbo.dbn.parquet 提取日期
    date_str = file_path.name.split("-")[2].split(".")[0]
    trade_date = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"

    # 加载原始 MBO 数据
    df = pl.read_parquet(file_path)

    # 选择所需字段；数据采用规范 timestamp 列
    df = df.select(["timestamp", "action", "side", "price", "size"])

    # 转换 timestamp 类型
    df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))

    # 仅保留成交记录（action == 'T'）
    df = df.filter(pl.col("action") == "T")

    # 筛选 RTH；13:30-21:00 UTC 同时覆盖 EDT 与 EST。该保守区间全年可用，但在
    # 夏令时切换附近可能包含 30 至 60 分钟盘前或盘后数据；生产系统应使用正式交易日历。
    df = df.filter(
        (
            (pl.col("timestamp").dt.hour() > 13)
            | ((pl.col("timestamp").dt.hour() == 13) & (pl.col("timestamp").dt.minute() >= 30))
        )
        & (pl.col("timestamp").dt.hour() < 21)
    )

    # 添加日期列
    df = df.with_columns(pl.lit(trade_date).alias("date"))

    # 映射成交方向：Databento MBO 的 side 表示被击中的静态订单一侧。
    # A：成交击中 ASK，主动买入（+1）；B：成交击中 BID，主动卖出（-1）；N：未知（0）。
    df = df.with_columns(
        pl.when(pl.col("side") == "A")
        .then(1)  # 主动买入，击中 ask
        .when(pl.col("side") == "B")
        .then(-1)  # 主动卖出，击中 bid
        .otherwise(0)
        .alias("side_num")
    )

    # 选择最终输出列
    df = df.select(
        [
            "timestamp",
            "date",
            pl.col("price"),
            pl.col("size").alias("volume"),
            pl.col("side_num").alias("side"),
        ]
    )

    if max_rows_per_day is not None:
        df = df.head(max_rows_per_day)

    return df


# %% [markdown]
# ### 合并多日成交
#
# 发现每日文件，使用辅助函数逐个加载，再拼接为一个 DataFrame。


# %%
def load_multiday_trades(
    data_dir: Path, n_days: int, max_rows_per_day: int | None = None
) -> pl.DataFrame:
    """加载多个交易日的成交数据。

    参数
    ----
    data_dir : Path
        存放单日 parquet 文件的目录。
    n_days : int
        需要加载的交易日数量。
    max_rows_per_day : int, optional
        每日最大行数，用于测试。

    返回
    ----
    pl.DataFrame
        合并后的成交表，包含 timestamp、date（字符串）、price、volume 与 side。
    """
    data_files = sorted(data_dir.glob("*.parquet"))[:n_days]

    if not data_files:
        print(f"No data files found in {data_dir}")
        return pl.DataFrame()

    all_trades = []

    for file_path in data_files:
        df = _load_day_trades(file_path, max_rows_per_day)
        all_trades.append(df)
        # 从已加载数据中提取日期，用于日志
        trade_date = df["date"][0] if len(df) > 0 else file_path.name
        print(f"  {trade_date}: {len(df):,} trades")

    if not all_trades:
        return pl.DataFrame()

    combined = pl.concat(all_trades).sort(["date", "timestamp"])
    print(f"\nTotal: {len(combined):,} trades across {len(all_trades)} days")

    return combined


# %%
# 加载多日成交数据
print(f"Loading {N_DAYS} days of {SYMBOL} trade data...\n")
trades = load_multiday_trades(SYMBOL_DATA_DIR, n_days=N_DAYS, max_rows_per_day=MAX_ROWS_PER_DAY)

if len(trades) == 0:
    print("No trade data loaded. Check data directory.")
    trades = None

# %% [markdown]
# ## 3. 每日成交量概况
#
# 校准 bar 阈值前，先了解交易活动的日间变化。这说明为什么单日校准并不充分。

# %%
if trades is not None and len(trades) > 0:
    # 计算逐日统计量
    daily_stats = (
        trades.group_by("date")
        .agg(
            [
                pl.len().alias("trade_count"),
                pl.col("volume").sum().alias("total_volume"),
                (pl.col("price") * pl.col("volume")).sum().alias("dollar_volume"),
                pl.col("price").mean().alias("avg_price"),
            ]
        )
        .sort("date")
    )

    # 添加派生指标
    daily_stats = daily_stats.with_columns(
        [
            (pl.col("dollar_volume") / 1e6).alias("dollar_volume_M"),
            (pl.col("total_volume") / 1e6).alias("volume_M"),
        ]
    )

    print("=== Daily Trading Profile ===\n")
    print(daily_stats.select(["date", "trade_count", "volume_M", "dollar_volume_M"]))

    # 计算日间变异指标
    cv_trades = daily_stats["trade_count"].std() / daily_stats["trade_count"].mean()
    cv_volume = daily_stats["total_volume"].std() / daily_stats["total_volume"].mean()
    cv_dollar = daily_stats["dollar_volume"].std() / daily_stats["dollar_volume"].mean()

    print("\n=== Day-to-Day Variability (CV = StdDev/Mean) ===")
    print(f"  Trade count CV: {cv_trades:.2%}")
    print(f"  Volume CV:      {cv_volume:.2%}")
    print(f"  Dollar volume CV: {cv_dollar:.2%}")
    print("\nConclusion: ~20-40% daily variability means single-day calibration is unreliable.")

# %% [markdown]
# ## 4. Bar 采样器
#
# 导入 `ml4t.engineer.bars` 提供的向量化 sampler。

# %%
# 导入 bar sampler
from ml4t.engineer.bars import (
    DollarBarSampler,
    ImbalanceBarSampler,
    TickBarSampler,
    TickImbalanceBarSampler,
    VolumeBarSampler,
)

print("Bar samplers imported successfully")

# %% [markdown]
# ## 5. 校准函数
#
# 定义构造 bar 和计算校准统计量的函数。

# %% [markdown]
# ### 构造时间 Bar（Time Bar）
#
# 按固定时间间隔聚合 OHLCV。


# %%
def _build_time_bars(day_trades: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """使用 ``group_by_dynamic`` 将成交聚合为时间 Bar。"""
    return (
        day_trades.group_by_dynamic("timestamp", every=f"{int(threshold)}m")
        .agg(
            [
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("tick_count"),
            ]
        )
        .filter(pl.col("volume") > 0)
    )


# %% [markdown]
# ### 构造 imbalance bar
#
# 只使用具有 Databento B/A aggressor side 的成交构造 imbalance bar。


# %%
def _build_imbalance_bars(
    day_trades: pl.DataFrame, bar_type: str, threshold: float, alpha: float
) -> pl.DataFrame | None:
    """根据方向已知的成交构造 volume 或 tick imbalance bar。

    已分类方向的成交不足 50% 时返回 ``None``。
    """
    usable = day_trades.filter(pl.col("side") != 0)
    if len(usable) < len(day_trades) * 0.5:
        return None

    if bar_type == "imbalance":
        # 成交量不平衡 Bar（Volume Imbalance Bar，VIB）：θ = Σ b_t × v_t
        sampler = ImbalanceBarSampler(expected_ticks_per_bar=int(threshold), alpha=alpha)
    else:
        # Tick 不平衡 Bar（Tick Imbalance Bar，TIB）：θ = Σ b_t
        sampler = TickImbalanceBarSampler(expected_ticks_per_bar=int(threshold), alpha=alpha)

    return sampler.sample(usable)


# %% [markdown]
# ### 构造单日 bar
#
# 根据类型为单个交易日调用相应的 bar 采样器。


# %%
def build_bars_for_day(
    day_trades: pl.DataFrame,
    bar_type: str,
    threshold: float,
    alpha: float = 0.1,
) -> pl.DataFrame | None:
    """按给定参数构造单日 bar。

    参数
    ----
    day_trades : pl.DataFrame
        单日成交数据，包含 timestamp、price、volume 与 side。
    bar_type : str
        可选 ``time``、``tick``、``volume``、``dollar``、``imbalance`` 或
        ``tick_imbalance``。
    threshold : float
        bar 阈值，具体含义取决于 ``bar_type``。
    alpha : float
        imbalance bar 的 EWMA alpha。

    返回
    ----
    pl.DataFrame or None
        OHLCV bar；数据不足时返回 ``None``。
    """
    if len(day_trades) < 100:
        return None

    try:
        if bar_type == "time":
            bars = _build_time_bars(day_trades, threshold)
        elif bar_type == "tick":
            sampler = TickBarSampler(ticks_per_bar=int(threshold))
            bars = sampler.sample(day_trades)
        elif bar_type == "volume":
            sampler = VolumeBarSampler(volume_per_bar=threshold)
            bars = sampler.sample(day_trades)
        elif bar_type == "dollar":
            sampler = DollarBarSampler(dollars_per_bar=threshold)
            bars = sampler.sample(day_trades)
        elif bar_type in ("imbalance", "tick_imbalance"):
            bars = _build_imbalance_bars(day_trades, bar_type, threshold, alpha)
            if bars is None:
                return None
        else:
            raise ValueError(f"Unknown bar_type: {bar_type}")

        return bars if len(bars) > 10 else None

    except Exception as e:
        print(f"Error building {bar_type} bars: {e}")
        return None


# %% [markdown]
# ### 计算 bar 收益统计量
#
# 计算 bar 收益的统计性质，包括正态性、自相关和 variance ratio。


# %%
def compute_bar_statistics(bars: pl.DataFrame) -> dict | None:
    """计算 bar 收益的统计特征。

    指标含义如下：
    - **Jarque-Bera（JB）**：检验偏离正态分布的程度，越低越接近正态。JB=0 表示
      完全符合正态分布，较高值反映厚尾或偏度；event-driven bar 的 JB 通常低于
      time bar。
    - **一阶自相关**：``r(t)`` 与 ``r(t-1)`` 的相关系数。有效市场下应接近 0，
      较高值可能反映可预测性或微观结构效应。
    - **偏度**：收益分布的不对称程度，0 表示对称。股票收益常见负偏，即左尾较厚。
    - **超额峰度**：尾部权重，正态分布为 0；正值表示厚尾，金融收益通常大于 0。
    - **方差比 VR(q)**：q 期收益方差除以 q 倍单期收益方差。随机游走下 VR(q)=1，
      VR>1 表示动量，VR<1 表示均值回归。

    返回
    ----
    dict or None
        统计量字典；数据不足时返回 ``None``。
    """
    if bars is None or len(bars) < 30:
        return None

    closes = bars["close"].to_numpy()
    returns = np.diff(np.log(closes))
    returns = returns[~np.isnan(returns) & ~np.isinf(returns)]

    if len(returns) < 20:
        return None

    # Jarque-Bera 检验
    jb_stat, jb_pval = stats.jarque_bera(returns)

    # 各阶矩
    skewness = stats.skew(returns)
    kurtosis = stats.kurtosis(returns)  # 超额峰度

    # 一阶自相关
    autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1]

    # 方差比 VR(5)，用于检验随机游走
    # VR(q) = Var(r_t + ... + r_{t+q-1}) / (q * Var(r_t))
    # 随机游走下 VR(q) = 1
    q = 5
    if len(returns) > q * 2:
        # 多期收益
        multi_returns = np.array([np.sum(returns[i : i + q]) for i in range(len(returns) - q + 1)])
        var_ratio = np.var(multi_returns) / (q * np.var(returns))
    else:
        var_ratio = np.nan

    return {
        "n_bars": len(bars),
        "jb_stat": jb_stat,
        "jb_pval": jb_pval,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "autocorr": autocorr,
        "var_ratio": var_ratio,
        "mean_ret": np.mean(returns) * 100,
        "std_ret": np.std(returns) * 100,
    }


# %% [markdown]
# ## 6. 校准实验
#
# 对全部交易日和 bar 类型运行校准实验。测试多组阈值，寻找每天约 500 根 bar 的配置。

# %%
# 定义校准网格。NVDA 日成交金额约 60 亿至 100 亿美元，因此约 1,000 万至
# 2,000 万美元的阈值可得到约 500 根 bar。
CALIBRATION_GRID = {
    "time": [1, 2, 5, 10],  # 分钟
    "tick": [500, 1000, 2000, 4000],
    "volume": [25_000, 50_000, 100_000, 200_000],
    "dollar": [5_000_000, 10_000_000, 15_000_000, 25_000_000],
}
# Information bar 校准。持续订单流失衡下（NVDA 买入占比约 52%-60%），使用较慢的
# α=0.001 自适应速度，避免阈值螺旋。

# 成交量不平衡 Bar（Volume Imbalance Bar，VIB）：θ = Σ b_t × v_t
# 阈值：E[T] × |2v⁺ - E[v]|
VIB_EXPECTED_T = [5_000, 10_000, 20_000, 50_000]

# Tick 不平衡 Bar（Tick Imbalance Bar，TIB）：θ = Σ b_t
# 阈值：E[T] × |2P[b=1] - 1|
# 相同 E[T] 下，TIB 产生的 bar 数约为 VIB 的 800 倍
TIB_EXPECTED_T = [500, 1_000, 2_000, 3_000]

# 共用参数：采用较慢自适应，防止阈值螺旋
IMBALANCE_ALPHA = [0.001]  # 不使用 0.1，以避免反馈循环
IMBALANCE_WARMUP = 100  # 延长 warmup，使初始化更稳定

# %%
if trades is not None and len(trades) > 0:
    print("=== Running Calibration Experiment ===\n")

    # 取得唯一交易日期
    dates = trades["date"].unique().sort().to_list()

    # 保存跨单元累计的结果
    calibration_results = []
    stats_results = []

# %%
if trades is not None and len(trades) > 0:
    for bar_type, thresholds in CALIBRATION_GRID.items():
        print(f"\n{bar_type.upper()} bars:")

        for threshold in thresholds:
            for date in dates:
                day_trades = trades.filter(pl.col("date") == date).drop("date")
                bars = build_bars_for_day(day_trades, bar_type, threshold)

                if bars is not None:
                    bar_stats = compute_bar_statistics(bars)
                    calibration_results.append(
                        {
                            "bar_type": bar_type,
                            "threshold": str(threshold),
                            "threshold_num": float(threshold),
                            "date": date,
                            "n_bars": len(bars),
                            "expected_t": None,
                            "alpha": None,
                        }
                    )
                    if bar_stats:
                        bar_stats["bar_type"] = bar_type
                        bar_stats["threshold"] = str(threshold)
                        bar_stats["date"] = date
                        stats_results.append(bar_stats)

            # 汇总当前阈值
            threshold_bars = [
                r["n_bars"]
                for r in calibration_results
                if r["bar_type"] == bar_type and r["threshold"] == str(threshold)
            ]
            if threshold_bars:
                print(
                    f"  {threshold:>12}: {np.mean(threshold_bars):>6.0f} bars/day "
                    f"(±{np.std(threshold_bars):.0f})"
                )

# %% [markdown]
# ### Imbalance bar 单日辅助函数
# 使用一组 imbalance bar 配置处理单个交易日，并追加结果。


# %%
def _process_imbalance_day(
    day_trades, date, sampler_cls, expected_t, alpha, bar_type_name, tkey, cal_results, stat_results
):
    """对单日采样 imbalance bar，并记录校准与统计结果。"""
    known = day_trades.filter(pl.col("side") != 0)
    if len(known) < 1000:
        return
    try:
        sampler = sampler_cls(
            expected_ticks_per_bar=expected_t,
            alpha=alpha,
            min_bars_warmup=IMBALANCE_WARMUP,
        )
        bars = sampler.sample(known)
    except Exception:
        bars = None
    if bars is not None and len(bars) > 10:
        bar_stats = compute_bar_statistics(bars)
        cal_results.append(
            {
                "bar_type": bar_type_name,
                "threshold": tkey,
                "threshold_num": float(expected_t),
                "date": date,
                "n_bars": len(bars),
                "expected_t": expected_t,
                "alpha": alpha,
            }
        )
        if bar_stats:
            bar_stats.update(
                {
                    "bar_type": bar_type_name,
                    "threshold": tkey,
                    "date": date,
                    "expected_t": expected_t,
                    "alpha": alpha,
                }
            )
            stat_results.append(bar_stats)


# %% [markdown]
# ### Imbalance bar 校准扫描
# 对一种 imbalance bar 类型，在多个阈值和 alpha 上运行校准扫描。


# %%
def _calibrate_imbalance_bars(
    trades_df,
    dates,
    expected_t_list,
    alpha_list,
    sampler_cls,
    bar_type_name,
    cal_results,
    stat_results,
):
    """对一种 imbalance bar 执行校准参数扫描。"""
    for expected_t in expected_t_list:
        for alpha in alpha_list:
            tkey = f"E[T]={expected_t},α={alpha}"
            for date in dates:
                day = trades_df.filter(pl.col("date") == date).drop("date")
                _process_imbalance_day(
                    day,
                    date,
                    sampler_cls,
                    expected_t,
                    alpha,
                    bar_type_name,
                    tkey,
                    cal_results,
                    stat_results,
                )
            bars_et = [
                r["n_bars"]
                for r in cal_results
                if r["bar_type"] == bar_type_name and r.get("expected_t") == expected_t
            ]
            if bars_et:
                print(
                    f"  E[T]={expected_t:>5}: {np.mean(bars_et):>6.0f} bars/day "
                    f"(±{np.std(bars_et):.0f})"
                )


# %%
if trades is not None and len(trades) > 0:
    print("\nTICK IMBALANCE BARS (TIBs):")
    print("  Formula: θ = Σ b_t (accumulate signed ticks)")
    _calibrate_imbalance_bars(
        trades,
        dates,
        TIB_EXPECTED_T,
        IMBALANCE_ALPHA,
        TickImbalanceBarSampler,
        "tick_imbalance",
        calibration_results,
        stats_results,
    )

# %%
if trades is not None and len(trades) > 0:
    print("\nVOLUME IMBALANCE BARS (VIBs):")
    print("  Formula: θ = Σ b_t × v_t (accumulate signed volume)")
    _calibrate_imbalance_bars(
        trades,
        dates,
        VIB_EXPECTED_T,
        IMBALANCE_ALPHA,
        ImbalanceBarSampler,
        "volume_imbalance",
        calibration_results,
        stats_results,
    )

# %%
if trades is not None and len(trades) > 0:
    calibration_df = pl.DataFrame(
        calibration_results,
        schema={
            "bar_type": pl.Utf8,
            "threshold": pl.Utf8,
            "threshold_num": pl.Float64,
            "date": pl.Utf8,
            "n_bars": pl.Int64,
            "expected_t": pl.Int64,
            "alpha": pl.Float64,
        },
    )
    stats_df = pl.DataFrame(stats_results)

    print(f"\nTotal calibration runs: {len(calibration_df):,}")
    print(f"Statistical analysis runs: {len(stats_df):,}")

# %% [markdown]
# ## 7. 可视化
#
# 绘制校准结果和统计性质比较图。

# %% [markdown]
# ### 图 1：每日成交量概况

# %%
if trades is not None and "daily_stats" in dir() and len(daily_stats) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    dates_plot = range(len(daily_stats))
    date_labels = [d[:5] for d in daily_stats["date"].to_list()]  # MM-DD

    # 成交笔数
    ax = axes[0]
    ax.bar(dates_plot, daily_stats["trade_count"].to_numpy() / 1000, color="steelblue")
    ax.axhline(daily_stats["trade_count"].mean() / 1000, color="red", linestyle="--", label="Mean")
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    ax.set_ylabel("Trades (thousands)")
    ax.set_title("Daily Trade Count")
    ax.legend()

    # 成交量
    ax = axes[1]
    ax.bar(dates_plot, daily_stats["volume_M"].to_numpy(), color="forestgreen")
    ax.axhline(daily_stats["volume_M"].mean(), color="red", linestyle="--", label="Mean")
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    ax.set_ylabel("Volume (millions)")
    ax.set_title("Daily Volume")
    ax.legend()

    # 成交金额
    ax = axes[2]
    ax.bar(dates_plot, daily_stats["dollar_volume_M"].to_numpy() / 1000, color="coral")
    ax.axhline(
        daily_stats["dollar_volume_M"].mean() / 1000,
        color="red",
        linestyle="--",
        label="Mean",
    )
    ax.set_xticks(dates_plot)
    ax.set_xticklabels(date_labels, rotation=45, ha="right")
    ax.set_ylabel("Dollar Volume (billions)")
    ax.set_title("Daily Dollar Volume")
    ax.legend()

    plt.suptitle(f"{SYMBOL} Daily Trading Profile ({N_DAYS} Days)", y=1.02)
    plt.show()

    print("\nThis variability (CV=20-40%) is why multi-day calibration matters.")

# %% [markdown]
# ### 图 2：不同阈值下的 bar 数量


# %% [markdown]
# ### 校准子图辅助函数
# 绘制一种 bar 类型的 bar 数量与阈值关系，并显示误差条和目标线。


# %%
def _plot_bar_calibration(ax, calibration_df, bar_type):
    """绘制单类 bar 的阈值与 bar 数量关系。"""
    type_data = calibration_df.filter(
        (pl.col("bar_type") == bar_type) & (pl.col("threshold").str.contains("=").not_())
    )
    if len(type_data) == 0:
        ax.set_title(f"{bar_type.title()} Bars (no data)")
        return

    threshold_stats = (
        type_data.group_by(["threshold", "threshold_num"])
        .agg(
            [
                pl.col("n_bars").mean().alias("mean_bars"),
                pl.col("n_bars").std().alias("std_bars"),
            ]
        )
        .sort("threshold_num")
    )

    thresholds = threshold_stats["threshold_num"].to_numpy()
    mean_bars = threshold_stats["mean_bars"].to_numpy()
    std_bars = threshold_stats["std_bars"].fill_null(0).to_numpy()

    ax.errorbar(
        range(len(thresholds)),
        mean_bars,
        yerr=std_bars,
        marker="o",
        capsize=5,
        linewidth=2,
        markersize=8,
    )
    ax.axhline(
        TARGET_BARS_PER_DAY, color="red", linestyle="--", label=f"Target={TARGET_BARS_PER_DAY}"
    )

    labels = [THRESHOLD_LABEL_FMTS.get(bar_type, str)(t) for t in thresholds]
    ax.set_xticks(range(len(thresholds)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Bars per Day")
    ax.set_title(f"{bar_type.title()} Bars")
    ax.legend()


# %%
if "calibration_df" in dir() and len(calibration_df) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, bar_type in enumerate(["tick", "volume", "dollar", "time"]):
        _plot_bar_calibration(axes[i // 2, i % 2], calibration_df, bar_type)

    plt.suptitle(f"Bar Count Calibration ({SYMBOL}, {N_DAYS} Days)", y=1.02)
    plt.show()

# %% [markdown]
# ### 图 3：统计性质比较

# %%
if "stats_df" in dir() and len(stats_df) > 0:
    # 为每类 bar 选择最接近每日 500 根的阈值
    best_thresholds = {}

    for bar_type in ["time", "tick", "volume", "dollar"]:
        type_cal = calibration_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold").str.contains("=").not_())
        )
        if len(type_cal) > 0:
            thresh_means = type_cal.group_by("threshold").agg(
                pl.col("n_bars").mean().alias("mean_bars")
            )
            # 查找最接近目标值的阈值
            thresh_means = thresh_means.with_columns(
                (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
            )
            best = thresh_means.sort("dist").head(1)["threshold"].item()
            best_thresholds[bar_type] = str(best)

# %%
if "stats_df" in dir() and len(stats_df) > 0:
    # 从校准结果中选择最佳 TIB 参数
    tib_cal = calibration_df.filter(pl.col("bar_type") == "tick_imbalance")
    if len(tib_cal) > 0:
        tib_means = tib_cal.group_by("threshold").agg(pl.col("n_bars").mean().alias("mean_bars"))
        tib_means = tib_means.with_columns(
            (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
        )
        best_tib = tib_means.sort("dist").head(1)["threshold"].item()
        best_thresholds["tick_imbalance"] = best_tib
    else:
        best_thresholds["tick_imbalance"] = "E[T]=1000,α=0.001"

    # 从校准结果中选择最佳 VIB 参数
    vib_cal = calibration_df.filter(pl.col("bar_type") == "volume_imbalance")
    if len(vib_cal) > 0:
        vib_means = vib_cal.group_by("threshold").agg(pl.col("n_bars").mean().alias("mean_bars"))
        vib_means = vib_means.with_columns(
            (pl.col("mean_bars") - TARGET_BARS_PER_DAY).abs().alias("dist")
        )
        best_vib = vib_means.sort("dist").head(1)["threshold"].item()
        best_thresholds["volume_imbalance"] = best_vib
    else:
        best_thresholds["volume_imbalance"] = "E[T]=10000,α=0.001"

    print("Selected thresholds (closest to 500 bars/day):")
    for bt, th in best_thresholds.items():
        print(f"  {bt}: {th}")

# %%
combined_stats = None
if "stats_df" in dir() and len(stats_df) > 0 and "best_thresholds" in dir():
    best_stats = []
    for bar_type, threshold in best_thresholds.items():
        type_stats = stats_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold") == threshold)
        )
        best_stats.append(type_stats)

    if best_stats:
        combined_stats = pl.concat(best_stats)

# %%
stat_metrics = [
    ("jb_stat", "Jarque-Bera (log scale)", True),
    ("autocorr", "Lag-1 Autocorrelation", False),
    ("kurtosis", "Excess Kurtosis", False),
    ("var_ratio", "Variance Ratio VR(5)", False),
]
bar_types_order = [
    "time",
    "tick",
    "volume",
    "dollar",
    "tick_imbalance",
    "volume_imbalance",
]
box_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
label_map = {"tick_imbalance": "TIB", "volume_imbalance": "VIB"}

# %%
if combined_stats is not None and len(combined_stats) > 0:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, (metric, title, use_log) in enumerate(stat_metrics):
        ax = axes[i // 2, i % 2]
        data_for_plot, labels = [], []
        for bt in bar_types_order:
            bt_data = combined_stats.filter(pl.col("bar_type") == bt)[metric].to_numpy()
            if len(bt_data) > 0:
                data_for_plot.append(bt_data)
                labels.append(label_map.get(bt, bt.title()))
        if data_for_plot:
            bp = ax.boxplot(data_for_plot, tick_labels=labels, patch_artist=True)
            for patch, color in zip(bp["boxes"], box_colors[: len(bp["boxes"])], strict=False):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            if use_log:
                ax.set_yscale("log")
            if metric == "var_ratio":
                ax.axhline(1.0, color="red", linestyle="--", label="Random Walk")
                ax.legend()
            ax.set_ylabel(title)
            ax.set_title(title)

    plt.suptitle(f"Statistical Properties by Bar Type ({SYMBOL}, {N_DAYS} Days)", y=1.02)
    plt.show()

# %% [markdown]
# ### 图 4：固定 α 下 Tick Imbalance Bar 对 E[T] 的敏感度
#
# Tick imbalance bar（TIB）可以接近每天约 500 根的目标，而相同 E[T] 下的 volume
# imbalance bar 数量要少得多。将 α 固定在稳定值，较大的 α 会导致 threshold spiral，
# 下方扫描专门分析 E[T] 阈值如何影响 bar 数量及其日间稳定性。

# %%
imb_has_data = False
if "calibration_df" in dir() and len(calibration_df) > 0:
    # 提取 tick-imbalance 结果；校准扫描使用该标签，不存在单独的 ``imbalance`` bar_type。
    imb_results = calibration_df.filter(pl.col("bar_type") == "tick_imbalance")

    if len(imb_results) > 0 and "expected_t" in imb_results.columns:
        imb_has_data = True
        # 透视生成热力图数据
        heatmap_data = (
            imb_results.group_by(["expected_t", "alpha"])
            .agg(
                [
                    pl.col("n_bars").mean().alias("mean_bars"),
                    pl.col("n_bars").std().alias("std_bars"),
                ]
            )
            .sort(["expected_t", "alpha"])
        )

        # 创建透视表
        pivot = heatmap_data.pivot(index="expected_t", on="alpha", values="mean_bars").sort(
            "expected_t"
        )

        # 提取热力图矩阵
        expected_t_vals = pivot["expected_t"].to_list()
        alpha_vals = [col for col in pivot.columns if col != "expected_t"]
        heatmap_matrix = pivot.select(alpha_vals).to_numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# %%
if imb_has_data:
    ax = axes[0]
    im = ax.imshow(heatmap_matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(alpha_vals)))
    ax.set_xticklabels([f"α={a}" for a in alpha_vals])
    ax.set_yticks(range(len(expected_t_vals)))
    ax.set_yticklabels([f"E[T]={t}" for t in expected_t_vals])
    ax.set_xlabel("Alpha (EWMA decay)")
    ax.set_ylabel("Expected Ticks per Bar")
    ax.set_title("Mean Bars per Day")

    # 添加数值标注
    for i in range(len(expected_t_vals)):
        for j in range(len(alpha_vals)):
            val = heatmap_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=10)

    plt.colorbar(im, ax=ax, label="Bars/Day")

    # 标出最接近 500 根目标的单元格
    target_diff = np.abs(heatmap_matrix - TARGET_BARS_PER_DAY)
    best_idx = np.unravel_index(np.nanargmin(target_diff), target_diff.shape)
    ax.add_patch(
        plt.Rectangle(
            (best_idx[1] - 0.5, best_idx[0] - 0.5),
            1,
            1,
            fill=False,
            edgecolor="blue",
            linewidth=3,
        )
    )

# %%
if imb_has_data:
    # CV 热力图，用于观察稳定性
    cv_pivot = (
        heatmap_data.with_columns((pl.col("std_bars") / pl.col("mean_bars")).alias("cv"))
        .pivot(index="expected_t", on="alpha", values="cv")
        .sort("expected_t")
    )

    cv_matrix = cv_pivot.select(alpha_vals).to_numpy()

    ax = axes[1]
    im = ax.imshow(cv_matrix, cmap="YlGn_r", aspect="auto")
    ax.set_xticks(range(len(alpha_vals)))
    ax.set_xticklabels([f"α={a}" for a in alpha_vals])
    ax.set_yticks(range(len(expected_t_vals)))
    ax.set_yticklabels([f"E[T]={t}" for t in expected_t_vals])
    ax.set_xlabel("Alpha (EWMA decay)")
    ax.set_ylabel("Expected Ticks per Bar")
    ax.set_title("Bar Count CV (lower = more stable)")

    for i in range(len(expected_t_vals)):
        for j in range(len(alpha_vals)):
            val = cv_matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10)

    plt.colorbar(im, ax=ax, label="CV")

    plt.suptitle(f"Tick Imbalance Bar Sensitivity ({SYMBOL}, α={IMBALANCE_ALPHA[0]})", y=1.02)
    plt.show()

    print(f"\nBest parameters for ~{TARGET_BARS_PER_DAY} bars/day:")
    print(f"  E[T]={expected_t_vals[best_idx[0]]}, α={alpha_vals[best_idx[1]]}")

# %% [markdown]
# ## 8. Bar 时间比较：bar 如何沿时间伸缩
#
# 信息驱动 bar 的核心特征是：它们在活跃时段**聚集**，在平静时段**拉开**。
# 本节直接展示这一现象。
#
# 对固定时间窗口，例如一小时，比较：
# - Time bar：无论市场活动如何都均匀分布；
# - Event bar：在高活动时段聚集。

# %%
# 构造单日 bar，用于时间位置可视化
if trades is not None and len(trades) > 0:
    # 使用第一个交易日
    first_date = trades["date"].unique().sort().head(1).item()
    day_trades = trades.filter(pl.col("date") == first_date).drop("date")

    print(f"Building bars for {first_date} ({len(day_trades):,} trades)")

    # 使用目标为每日约 500 根的校准阈值构造 bar
    bar_data = {}

    # 1 分钟 time bar
    time_bars = (
        day_trades.group_by_dynamic("timestamp", every="1m")
        .agg(
            [
                pl.col("timestamp").first().alias("bar_start"),
                pl.col("timestamp").last().alias("bar_end"),
                pl.col("price").first().alias("open"),
                pl.col("price").max().alias("high"),
                pl.col("price").min().alias("low"),
                pl.col("price").last().alias("close"),
                pl.col("volume").sum().alias("volume"),
                pl.len().alias("tick_count"),
            ]
        )
        .filter(pl.col("volume") > 0)
    )
    time_bars = time_bars.with_columns(
        (pl.col("bar_end") - pl.col("bar_start")).dt.total_seconds().alias("duration_sec")
    )
    bar_data["time"] = time_bars

# %%
if trades is not None and len(trades) > 0:
    # tick bar：按成交笔数将目标设为每日约 500 根
    avg_daily_ticks = len(day_trades)
    tick_threshold = max(100, avg_daily_ticks // 500)
    tick_sampler = TickBarSampler(ticks_per_bar=tick_threshold)
    tick_bars = tick_sampler.sample(day_trades)
    # 添加形成间隔
    if "timestamp" in tick_bars.columns:
        tick_bars = (
            tick_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start")).dt.total_seconds().alias("duration_sec")
            )
        )
    bar_data["tick"] = tick_bars

    # 成交量 Bar（Volume Bar）
    total_volume = day_trades["volume"].sum()
    vol_threshold = max(1000, int(total_volume / 500))
    vol_sampler = VolumeBarSampler(volume_per_bar=vol_threshold)
    vol_bars = vol_sampler.sample(day_trades)
    if "timestamp" in vol_bars.columns:
        vol_bars = (
            vol_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start")).dt.total_seconds().alias("duration_sec")
            )
        )
    bar_data["volume"] = vol_bars

# %%
if trades is not None and len(trades) > 0:
    total_dollar = (day_trades["price"] * day_trades["volume"]).sum()
    dollar_threshold = max(100_000, int(total_dollar / 500))
    dollar_sampler = DollarBarSampler(dollars_per_bar=dollar_threshold)
    dollar_bars = dollar_sampler.sample(day_trades)
    if "timestamp" in dollar_bars.columns:
        dollar_bars = (
            dollar_bars.with_columns(pl.col("timestamp").alias("bar_start"))
            .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
            .with_columns(
                (pl.col("bar_end") - pl.col("bar_start")).dt.total_seconds().alias("duration_sec")
            )
        )
    bar_data["dollar"] = dollar_bars

# %%
if trades is not None and len(trades) > 0:
    # information bar：采用较慢自适应，避免阈值螺旋
    known_side = day_trades.filter(pl.col("side") != 0)
    if len(known_side) > 1000:
        # Tick 不平衡 Bar（Tick Imbalance Bar，TIB）：θ = Σ b_t
        tib_sampler = TickImbalanceBarSampler(
            expected_ticks_per_bar=1000, alpha=0.001, min_bars_warmup=100
        )
        tib_bars = tib_sampler.sample(known_side)
        if "timestamp" in tib_bars.columns:
            tib_bars = (
                tib_bars.with_columns(pl.col("timestamp").alias("bar_start"))
                .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
                .with_columns(
                    (pl.col("bar_end") - pl.col("bar_start"))
                    .dt.total_seconds()
                    .alias("duration_sec")
                )
            )
        bar_data["tick_imbalance"] = tib_bars

        # 成交量不平衡 Bar（Volume Imbalance Bar，VIB）：θ = Σ b_t × v_t
        vib_sampler = ImbalanceBarSampler(
            expected_ticks_per_bar=10000, alpha=0.001, min_bars_warmup=100
        )
        vib_bars = vib_sampler.sample(known_side)
        if "timestamp" in vib_bars.columns:
            vib_bars = (
                vib_bars.with_columns(pl.col("timestamp").alias("bar_start"))
                .with_columns(pl.col("bar_start").shift(-1).alias("bar_end"))
                .with_columns(
                    (pl.col("bar_end") - pl.col("bar_start"))
                    .dt.total_seconds()
                    .alias("duration_sec")
                )
            )
        bar_data["volume_imbalance"] = vib_bars

    print("\nBars created:")
    for name, df in bar_data.items():
        print(f"  {name}: {len(df)} bars")

# %% [markdown]
# ### 图 5：时间轴上的 bar 形成位置
#
# 该图展示不同 bar 类型如何以不同方式对同一时间段采样。每条水平线代表一种 bar，
# 每个标记表示一根 bar 的形成时间。

# %%
y_positions = {
    "time": 6,
    "tick": 5,
    "volume": 4,
    "dollar": 3,
    "tick_imbalance": 2,
    "volume_imbalance": 1,
}
timing_colors = {
    "time": "#1f77b4",
    "tick": "#ff7f0e",
    "volume": "#2ca02c",
    "dollar": "#d62728",
    "tick_imbalance": "#9467bd",
    "volume_imbalance": "#8c564b",
}

# %%
timestamps = []
if "bar_data" in dir() and bar_data:
    # 取得实际时间戳，用于筛选
    sample_bars = bar_data.get("time", list(bar_data.values())[0])
    timestamps = sample_bars["timestamp"].to_list() if "timestamp" in sample_bars.columns else []

    if timestamps:
        fig, ax = plt.subplots(figsize=(16, 6))

        for bar_type, bars in bar_data.items():
            if "timestamp" not in bars.columns:
                continue
            # 取得时间戳，并只保留前 100 根以便阅读
            ts = bars["timestamp"].head(100).to_list()
            y = [y_positions[bar_type]] * len(ts)
            ax.scatter(
                ts,
                y,
                c=timing_colors[bar_type],
                s=30,
                alpha=0.7,
                label=f"{bar_type.title()} ({len(bars)} bars)",
            )
            ax.hlines(
                y_positions[bar_type],
                ts[0],
                ts[-1],
                colors=timing_colors[bar_type],
                alpha=0.3,
                linewidth=1,
            )

        ax.set_yticks(list(y_positions.values()))
        ax.set_yticklabels([k.title() for k in y_positions.keys()])
        ax.set_xlabel("Time")
        ax.set_ylabel("Bar Type")
        ax.set_title(
            f"Bar Formation Times ({first_date}, First 100 Bars)\n"
            "Information-driven bars cluster during active periods"
        )
        ax.legend(loc="upper right")
        plt.xticks(rotation=45)
        plt.show()

        print("\nKey observation: Time bars are evenly spaced.")
        print("Event-driven bars cluster during high-activity periods.")

# %% [markdown]
# ## 9. 跨视角分布
#
# 各类 bar 固定某一维度，同时允许其他属性变化：
# - **Time bar**：固定时长，成交量和 tick 数可变；
# - **Tick bar**：固定 tick 数，时长和成交量可变；
# - **Volume bar**：固定成交量，时长和 tick 数可变；
# - **Dollar bar**：固定成交金额，时长和 tick 数可变；
# - **TIB**：自适应 tick imbalance 阈值，所有维度都可变；
# - **VIB**：自适应 volume imbalance 阈值，所有维度都可变。
#
# 本节明确展示这些分布。

# %%
if "bar_data" in dir() and bar_data:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    bar_types = ["time", "tick", "volume", "dollar", "tick_imbalance", "volume_imbalance"]
    bar_type_colors = {
        "time": "#1f77b4",
        "tick": "#ff7f0e",
        "volume": "#2ca02c",
        "dollar": "#d62728",
        "tick_imbalance": "#9467bd",
        "volume_imbalance": "#8c564b",
    }

    # 图 1：每根 bar 的形成间隔（秒）。横轴截断在跨序列第 99 百分位，避免安静时段
    # time bar 的单个长尾把其他分布压缩到第一个 bin。
    ax = axes[0, 0]
    all_durations = []
    for bt in bar_types:
        if bt in bar_data and "duration_sec" in bar_data[bt].columns:
            durations = bar_data[bt]["duration_sec"].drop_nulls().to_numpy()
            durations = durations[durations > 0]
            if len(durations) > 10:
                ax.hist(durations, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt])
                all_durations.append(durations)
    ax.set_xlabel("Duration (seconds)")
    ax.set_ylabel("Count")
    ax.set_title("Bar Duration Distribution")
    ax.legend()
    if all_durations:
        xmax = float(np.quantile(np.concatenate(all_durations), 0.99))
        ax.set_xlim(0, xmax)

    # 图 2：每根 bar 的成交量
    ax = axes[0, 1]
    all_volumes = []
    for bt in bar_types:
        if bt in bar_data and "volume" in bar_data[bt].columns:
            volumes = bar_data[bt]["volume"].drop_nulls().to_numpy()
            if len(volumes) > 10:
                ax.hist(
                    volumes / 1000, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt]
                )
                all_volumes.append(volumes / 1000)
    ax.set_xlabel("Volume (thousands)")
    ax.set_ylabel("Count")
    ax.set_title("Bar Volume Distribution")
    ax.legend()
    if all_volumes:
        xmax = float(np.quantile(np.concatenate(all_volumes), 0.99))
        ax.set_xlim(0, xmax)

    # 图 3：每根 bar 的成交笔数
    ax = axes[0, 2]
    all_ticks = []
    for bt in bar_types:
        if bt in bar_data and "tick_count" in bar_data[bt].columns:
            ticks = bar_data[bt]["tick_count"].drop_nulls().to_numpy()
            if len(ticks) > 10:
                ax.hist(ticks, bins=50, alpha=0.5, label=bt.title(), color=bar_type_colors[bt])
                all_ticks.append(ticks)
    ax.set_xlabel("Tick Count")
    ax.set_ylabel("Count")
    ax.set_title("Bar Tick Count Distribution")
    ax.legend()
    if all_ticks:
        xmax = float(np.quantile(np.concatenate(all_ticks), 0.99))
        ax.set_xlim(0, xmax)

    # 图 4：变异系数 CV 对比
    ax = axes[1, 0]
    cv_data = []
    for bt in bar_types:
        if bt not in bar_data:
            continue
        bars = bar_data[bt]
        row = {"bar_type": bt.title()}
        if "duration_sec" in bars.columns:
            d = bars["duration_sec"].drop_nulls().to_numpy()
            d = d[d > 0]
            row["duration_cv"] = np.std(d) / np.mean(d) if len(d) > 10 else np.nan
        else:
            row["duration_cv"] = np.nan
        if "volume" in bars.columns:
            v = bars["volume"].drop_nulls().to_numpy()
            row["volume_cv"] = np.std(v) / np.mean(v) if len(v) > 10 else np.nan
        else:
            row["volume_cv"] = np.nan
        if "tick_count" in bars.columns:
            t = bars["tick_count"].drop_nulls().to_numpy()
            row["tick_cv"] = np.std(t) / np.mean(t) if len(t) > 10 else np.nan
        else:
            row["tick_cv"] = np.nan
        cv_data.append(row)

    if cv_data:
        x = np.arange(len(cv_data))
        width = 0.25
        for i, col in enumerate(["duration_cv", "volume_cv", "tick_cv"]):
            values = [r.get(col, np.nan) for r in cv_data]
            ax.bar(x + i * width, values, width, label=col.replace("_cv", "").title())
        ax.set_xticks(x + width)
        ax.set_xticklabels([r["bar_type"] for r in cv_data], rotation=30, ha="right")
        ax.set_ylabel("Coefficient of Variation")
        ax.set_title("Variability by Bar Type")
        ax.legend()
        ax.axhline(0, color="black", linewidth=0.5)

    # 图 5：形成间隔箱线图
    ax = axes[1, 1]
    duration_data = []
    duration_labels = []
    for bt in bar_types:
        if bt in bar_data and "duration_sec" in bar_data[bt].columns:
            d = bar_data[bt]["duration_sec"].drop_nulls().to_numpy()
            d = d[(d > 0) & (d < np.percentile(d, 99))]
            if len(d) > 10:
                duration_data.append(d)
                duration_labels.append(bt.title())
    if duration_data:
        bp = ax.boxplot(duration_data, tick_labels=duration_labels, patch_artist=True)
        for patch, bt in zip(bp["boxes"], duration_labels, strict=False):
            patch.set_facecolor(bar_type_colors.get(bt.lower(), "gray"))
            patch.set_alpha(0.7)
    ax.set_ylabel("Duration (seconds)")
    ax.set_title("Duration Distribution by Bar Type")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # 图 6：描述性统计表
    ax = axes[1, 2]
    ax.axis("off")
    summary_text = "=== Bar Characteristics ===\n\n"
    summary_text += f"{'Bar Type':<12} {'Count':>8} {'Avg Duration':>14} {'Avg Volume':>12}\n"
    summary_text += "-" * 50 + "\n"
    for bt in bar_types:
        if bt not in bar_data:
            continue
        bars = bar_data[bt]
        n = len(bars)
        if "duration_sec" in bars.columns:
            d = bars["duration_sec"].drop_nulls().to_numpy()
            avg_dur = f"{np.mean(d[d > 0]):.1f}s" if len(d) > 0 else "N/A"
        else:
            avg_dur = "N/A"
        if "volume" in bars.columns:
            v = bars["volume"].drop_nulls().to_numpy()
            avg_vol = f"{np.mean(v) / 1000:.1f}K" if len(v) > 0 else "N/A"
        else:
            avg_vol = "N/A"
        summary_text += f"{bt.title():<12} {n:>8} {avg_dur:>14} {avg_vol:>12}\n"
    ax.text(
        0.1,
        0.9,
        summary_text,
        transform=ax.transAxes,
        fontfamily="monospace",
        fontsize=10,
        verticalalignment="top",
    )

    plt.suptitle(f"Cross-Perspective Bar Distributions ({first_date})", y=1.02, fontsize=14)
    plt.show()

    print("\nKey insight:")
    print("- Time bars: Low duration CV (fixed), high volume CV (varies)")
    print("- Volume bars: Low volume CV (fixed), high duration CV (varies)")
    print("- Information bars: All dimensions vary based on market activity")

# %% [markdown]
# ## 10. 校准阈值统计汇总表

# %%
if "stats_df" in dir() and len(stats_df) > 0 and "best_thresholds" in dir():
    # 汇总最佳阈值对应的统计量
    summary_rows = []

    for bar_type, threshold in best_thresholds.items():
        type_stats = stats_df.filter(
            (pl.col("bar_type") == bar_type) & (pl.col("threshold") == threshold)
        )

        if len(type_stats) > 0:
            summary_rows.append(
                {
                    "bar_type": bar_type.title(),
                    "threshold": str(threshold),
                    "n_bars_mean": type_stats["n_bars"].mean(),
                    "n_bars_std": type_stats["n_bars"].std(),
                    "jb_median": type_stats["jb_stat"].median(),
                    "autocorr_median": type_stats["autocorr"].median(),
                    "kurtosis_median": type_stats["kurtosis"].median(),
                    "var_ratio_median": type_stats["var_ratio"].median(),
                }
            )

    summary_df = pl.DataFrame(summary_rows)

    print("\n=== Summary Statistics (Best Thresholds) ===\n")
    print(summary_df)

    # 结果解释
    print("\n--- Interpretation ---")
    print("| Metric | Meaning | Better Value |")
    print("|--------|---------|--------------|")
    print("| JB Stat | Distance from normality | Lower |")
    print("| Autocorr | Serial dependence | Closer to 0 |")
    print("| Kurtosis | Tail weight (0=normal) | Lower |")
    print("| VR(5) | Random walk test | Closer to 1 |")

# %% [markdown]
# ## 11. 保存校准结果

# %%
if "calibration_df" in dir() and len(calibration_df) > 0:
    # 保存校准结果
    calibration_df.write_parquet(OUTPUT_DIR / f"{SYMBOL}_calibration_results.parquet")
    print(f"Saved: {SYMBOL}_calibration_results.parquet")

if "stats_df" in dir() and len(stats_df) > 0:
    stats_df.write_parquet(OUTPUT_DIR / f"{SYMBOL}_bar_statistics.parquet")
    print(f"Saved: {SYMBOL}_bar_statistics.parquet")

# 保存逐日概况
if "daily_stats" in dir() and len(daily_stats) > 0:
    daily_stats.write_parquet(OUTPUT_DIR / f"{SYMBOL}_daily_profile.parquet")
    print(f"Saved: {SYMBOL}_daily_profile.parquet")

# 保存 bar 数据，供第 5 章 GT-GAN 等下游任务使用
if "bar_data" in dir() and bar_data:
    for bar_type_name, bars_df in bar_data.items():
        if bars_df is not None and len(bars_df) > 0:
            bar_file = OUTPUT_DIR / f"{SYMBOL}_{bar_type_name}_bars.parquet"
            bars_df.write_parquet(bar_file)
            print(f"Saved: {bar_file.name} ({len(bars_df)} bars)")

# %% [markdown]
# ## 12. 校准建议
#
# 根据多日分析，可以得到以下生产校准建议：
#
# ### NVDA 推荐阈值（约 500 bars/day）
#
# | Bar 类型 | 阈值 | Bars/Day | 标准差 |
# |----------|------|----------|--------|
# | Time | 1 分钟 | 450 | 0（固定） |
# | Tick | 500 ticks | 约 496 | ±103 |
# | Volume | 50K shares | 约 471 | ±86 |
# | Dollar | \$10M | 约 343 | ±64 |
# | TIB | E[T]=2000, α=0.001 | 约 237 | ±239 |
# | VIB | E[T]=5000, α=0.001 | 约 150 | ±141 |
#
# **注意**：Imbalance bar 的波动很大，标准差高于均值，反映订单流持续性的真实日间变化。
# 如果希望获得更多 bar，\$5M 阈值的 dollar bar 每天约产生 679 根。
#
# ### 校准方法
#
# 1. 使用**每日成交量中位数**校准阈值，而不是均值，因为它对异常交易日更稳健。
#
# 2. 对标准 bar 而言，每日 bar 数量在 ±30% 内变化属于正常情况；imbalance bar 的变化
#    可以更大，因为它反映真实市场活动变化。
#
# 3. 推荐将 **Dollar bar** 作为默认选择：
#    - 以价值加权，适合组合计算；
#    - 同时考虑价格和成交量变化；
#    - 对高价股票而言，比 volume bar 更稳定。
#
# 4. **Imbalance bar 用于信息驱动采样**：
#    - 使用 α=0.001，适应速度很慢，以避免 threshold spiral；
#    - 使用更高的 E[T] 获得更少、但更显著的 bar；
#    - 预期其日间变化高于标准 bar。
#
# ### 主要发现
#
# 1. 在上述测试配置中，**event-driven bar 的 Jarque–Bera 统计量和一阶自相关都低于
#    time bar**，各 bar 类型的具体数值见比较表。本 notebook 不评估由这些序列产生的
#    下游机器学习表现。
#
# 2. **单日校准不可靠**：
#    - 每日成交量的 CV 为 20%–40%；
#    - 根据单日得到的阈值可能在其他交易日失效。
#
# 3. 所有 bar 类型的 **Variance Ratio VR(5) ≈ 1**：
#    - 根据 VR(5)，收益无法与随机游走区分；
#    - 本测试在 5 个 bar 的周期上没有检测到可预测性。
#
# ---

# %% [markdown]
# ## Bar 类型汇总比较（单日）
#
# 为便于在第 3 章表 3.7 中直接比较，本节使用推荐阈值为一个代表性交易日构造 bar，
# 并报告统计性质。这里使用 DataBento 直接提供的主动方标签，不需要估计。

# %%
# 使用建议阈值为第一个交易日构造全部 bar 类型
if trades is not None and len(trades) > 0:
    summary_date = trades["date"].unique().sort().head(1).item()
    summary_day = trades.filter(pl.col("date") == summary_date).drop("date")
    summary_usable = summary_day.filter(pl.col("side") != 0)
    n_summary = len(summary_day)
    buy_frac_summary = (summary_day["side"] > 0).mean()

    print(f"Day: {summary_date}, Trades: {n_summary:,}, P[buy] = {buy_frac_summary:.3f}")
    print(f"  Usable (with side): {len(summary_usable):,} ({len(summary_usable) / n_summary:.1%})")

    # 使用目标为每日约 400 至 500 根的阈值构造 bar
    summary_configs = [
        ("Time (1-min)", None, None),
        ("Tick (500)", "tick", 500),
        ("Volume (50K)", "volume", 50_000),
        ("Dollar ($5M)", "dollar", 5_000_000),
    ]

    summary_results = []
    for label, bt, thresh in summary_configs:
        if bt is None:
            # 时间 Bar（Time Bar）
            bars = (
                summary_day.group_by_dynamic("timestamp", every="1m")
                .agg(
                    [
                        pl.col("price").first().alias("open"),
                        pl.col("price").max().alias("high"),
                        pl.col("price").min().alias("low"),
                        pl.col("price").last().alias("close"),
                        pl.col("volume").sum().alias("volume"),
                    ]
                )
                .filter(pl.col("volume") > 0)
            )
        else:
            bars = build_bars_for_day(summary_day, bt, thresh)

        s = compute_bar_statistics(bars) if bars is not None else None
        if s:
            summary_results.append({"label": label, **s})

    # Volume Imbalance bar：只使用方向已知的有效成交
    vib_bars = build_bars_for_day(summary_usable, "imbalance", 500, alpha=0.001)
    vib_stats = compute_bar_statistics(vib_bars)
    if vib_stats:
        summary_results.append({"label": "Vol Imbalance", **vib_stats})

    # 按表 3.7 的格式打印汇总表
    print(f"\n{'Bar Type':<20} {'N Bars':>8} {'JB Stat':>12} {'Lag-1 AC':>10}")
    print("=" * 54)
    for row in summary_results:
        print(
            f"{row['label']:<20} {row['n_bars']:>8,} {row['jb_stat']:>12.1f} {row['autocorr']:>10.3f}"
        )
    print(f"\nTotal trades: {n_summary:,}, P[buy] = {buy_frac_summary:.3f}")

# %% [markdown]
# ## 核心要点
#
# ### 多日校准是必要条件
#
# ITCH 只提供单日数据，因此校准仅能基于一天的市场活动。DataBento 的多日 MBO 数据
# 支持更稳健的阈值选择，并能纳入日间变化。
#
# ### Bar 类型选择指南
#
# | 目标 | 推荐 Bar | 原因 |
# |------|----------|------|
# | 通用机器学习特征 | Dollar bar | 价值加权、稳定 |
# | 信息到达 | Imbalance bar | 适应订单流 |
# | 高频信号 | Tick bar | 按市场活动标准化 |
# | 常规分析 | Time bar | 易于对齐 |
#
# ### DataBento 与 ITCH 的 Bar 采样比较
#
# | 特征 | DataBento | ITCH |
# |------|-----------|------|
# | 多日数据 | [OK] 62 天以上 | [FAIL] 单日 |
# | 校准 | [OK] 稳健 | WARNING：不稳定 |
# | 主动方方向 | [OK] 直接标签，约 83% | WARNING：Lee–Ready 估计 |
# | Imbalance bar | [OK] ground truth | WARNING：估计值 |
#
# ### 后续内容
#
# 1. **OFI 分析**：参见 `09_databento_mbo_analysis` 的 order flow imbalance；
# 2. **Lee–Ready 验证**：参见 `15_itch_lee_ready` 的分类方法；
# 3. **ITCH 比较**：参见 `14_itch_bar_sampling` 的单日分析；
# 4. **特征工程**：参见第 8 章的 bar 型机器学习特征。
#
# ---
#
# **参考资料**：
# - López de Prado（2018）：*Advances in Financial Machine Learning*，第 2 章；
# - DataBento 文档：MBO Schema。
