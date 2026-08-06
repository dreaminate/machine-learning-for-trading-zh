# ---
# jupyter:
#   jupytext:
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
# # 信息驱动 Bar：超越等时间间隔采样
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 使用 AAPL 单个 ITCH 交易日，构造 3.4 节介绍的各类 bar：时间 bar、tick bar、成交量 bar、
# 成交额 bar，以及不平衡 bar 和游程 bar；比较其统计性质，包括正态性和自相关，并生成
# 图 3.4 的采样方法比较面板。
#
# ## 学习目标
#
# 完成本 Notebook 后，你应能够：
# - 使用基于向量化 Polars 与 Numba 的 `ml4t.engineer.bars`，根据原始成交构造 tick bar、
#   成交量 bar、成交额 bar 与不平衡 bar；
# - 比较从时间 bar 切换到成交量或成交额 bar 后正态性的改善，表现为更低的 JB 统计量
#   与峰度；
# - 对不含主动方字段的 ITCH 数据应用 Lee-Ready 主动买卖方分类，并比较 tick test 与
#   基于报价中点的不平衡 bar。
#
# ## 教材位置
#
# 3.4 节“采样的艺术：从 Tick 到 Bar”。本 Notebook 生成图 3.4，时间窗口为
# 10:00 至 12:00（美国东部时间），共 2 小时。
#
# ## 先修条件
#
# - 统一 loader 路径下已解析的 ITCH `P`/`A`/`F`/`D`/`X`/`E`/`C`/`U` Parquet，
#   即 `01_itch_parser` 的输出。Lee-Ready 部分会根据这些消息动态重建 LOB。
#
# ---

# %% [markdown]
# ## 环境设置

# %%
"""根据原始成交构造 tick、成交量、成交额与不平衡 bar。"""

import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
from limit_orderbook import classify_trades_lee_ready

# ML4T Engineer bar 采样器
from ml4t.engineer.bars import (
    DollarBarSampler,
    FixedTickImbalanceBarSampler,
    TickBarSampler,
    VolumeBarSampler,
)
from ml4t.engineer.bars.run import TickRunBarSampler
from scipy import stats

from data.equities.loader import load_nasdaq_itch
from utils.paths import get_output_dir

# %% tags=["parameters"]
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
MAX_TRADES = 0  # 0 表示使用全部成交

# %%
sns.set_style("whitegrid")

# 标准化 MAX_TRADES：0 表示不设上限
if MAX_TRADES == 0:
    MAX_TRADES = None

# %%
# 输入：统一数据目录中预先解析的 ITCH 消息
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：本 Notebook 生成的 bar
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "bars"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"Input directory (messages): {MESSAGE_DIR}")
print(f"Output directory (bars): {OUTPUT_DIR}")

# 核验由 `01_itch_parser` 或 Rust 解析器生成的 ITCH 数据
assert MESSAGE_DIR.exists(), (
    f"Parsed ITCH data not found at {MESSAGE_DIR}.\n"
    "Run the ITCH pipeline first:\n"
    "  1. Download: uv run python data/equities/market/microstructure/nasdaq_itch_download.py\n"
    "  2. Parse:    Run 01_itch_parser.py (Section 4) or Rust parser (Section 6)"
)
msg_types = sorted([d.name for d in MESSAGE_DIR.iterdir() if d.is_dir()])
assert "P" in msg_types, f"Trade messages (P) not found in {MESSAGE_DIR}. Available: {msg_types}"
print(f"\nAvailable message types: {msg_types}")

# %% [markdown]
# ## 1. 从 ITCH 加载成交数据
#
# 使用 ITCH 数据中类型为 `P` 的成交消息。这些消息代表交易所中的真实成交，为 bar 构造
# 提供原始逐笔成交序列。


# %%
def load_itch_trades(symbol: str, max_trades: int | None = None) -> pl.DataFrame:
    """从 ITCH Parquet 加载成交消息，并使用 tick test 分类。

    参数：
        symbol: 待筛选的股票代码；
        max_trades: 按时间顺序返回的最大成交笔数。

    `ml4t.engineer.bars` 模块要求以下字段：
    - `timestamp`：日期时间列；
    - `price`：数值价格；
    - `volume`：成交量；
    - `side`：主动买入为 1，主动卖出为 -1。

    ITCH 成交（P）消息中，每笔成交的 `buy_sell_indicator` 均为 `'B'`。该字段表示簿中
    非显示委托的方向，而不是主动成交方，不能用于判断交易方向。因此使用 **tick test**
    （Lee & Ready, 1991）推断主动方：价格上涨记为主动买入（+1），价格下跌记为主动卖出
    （-1），零价格变动继承前一个非零方向。该低成本分类器的准确率约为 78%；第 7 节将
    重建 LOB，使用准确率约 94% 的 Lee-Ready 报价中点方法，并比较两者。
    """
    trade_dir = MESSAGE_DIR / "P"
    assert trade_dir.exists(), f"No trade data at {trade_dir}"

    # 使用支持谓词下推的惰性扫描，提高效率
    # 将筛选条件下推到 Parquet 读取阶段，减少内存占用
    df = (
        pl.scan_parquet(trade_dir / "*.parquet")
        .filter(pl.col("stock") == symbol)
        .collect()
        # Tick test 依赖成交路径，因此必须在按时间排序的序列上分类。设置上限时，取时间上
        # 最早的 N 笔成交，而不是按任意 Parquet 顺序截取。
        .sort("timestamp")
        .with_columns((pl.col("price") / 10000).alias("price"))
    )
    if max_trades is not None:
        df = df.head(max_trades)

    # Tick test：使用价格变化的符号；零价格变动继承上一笔有方向成交。首笔成交没有前序
    # 记录，默认记为主动买入。
    trades = (
        df.with_columns(
            pl.when(pl.col("price").diff() > 0)
            .then(1)
            .when(pl.col("price").diff() < 0)
            .then(-1)
            .otherwise(None)
            .alias("side")
        )
        .with_columns(pl.col("side").forward_fill().fill_null(1).cast(pl.Int64))
        .select(
            [
                pl.col("timestamp"),
                pl.col("price"),
                pl.col("shares").alias("volume"),
                pl.col("side"),
            ]
        )
    )

    n_buy = trades.filter(pl.col("side") == 1).height
    n_sell = trades.filter(pl.col("side") == -1).height
    print(
        f"Tick-test classification: {n_buy:,} buyer-initiated, {n_sell:,} seller-initiated "
        f"({100 * n_sell / max(len(trades), 1):.1f}% sells)"
    )

    return trades


# %% [markdown]
# **注意**：`classify_trades_lee_ready` 从 `utils.limit_orderbook` 导入，与
# `02_itch_lob_reconstruction` 共用同一套 LOB 重建逻辑，确保委托池跟踪一致，并正确处理
# Replace（U）消息链。

# %%
# 加载目标股票的成交
# 预先初始化变量，使数据缺失时可以平稳处理
all_trades = None
trades = None
time_1m = None
tick_bars = None
volume_bars = None
dollar_bars = None
imbalance_bars = None
run_bars = None

if MESSAGE_DIR.exists():
    all_trades = load_itch_trades(SYMBOL, max_trades=MAX_TRADES)
    print(f"Symbol: {SYMBOL}")
    print(f"Trading Date: {TRADING_DATE}")
    print(f"Total trades: {len(all_trades):,}")

    if len(all_trades) > 0:
        print("\nSample:")
        print(all_trades.head(5))
        print("\nStats:")
        print(f"  Price range: ${all_trades['price'].min():.2f} - ${all_trades['price'].max():.2f}")
        print(f"  Total volume: {all_trades['volume'].sum():,.0f} shares")
        print(f"  Dollar volume: ${(all_trades['price'] * all_trades['volume']).sum():,.0f}")

# %%
# 筛选常规交易时段：9:30 至 16:00（美国东部时间）
# 注意：ITCH 时间戳使用 US/Eastern，即交易所当地时间，但不含时区信息。以下筛选假设数据
# 已经采用美国东部时间。若要正确处理夏令时，需先为时间戳指定时区。
if all_trades is not None and len(all_trades) > 0:
    start_time = pd.Timestamp(f"{TRADING_DATE} 09:30:00")
    end_time = pd.Timestamp(f"{TRADING_DATE} 16:00:00")

    trades = all_trades.filter(
        (pl.col("timestamp") >= start_time) & (pl.col("timestamp") <= end_time)
    ).sort("timestamp")  # group_by_dynamic 要求按 timestamp 排序

    print(f"\nTrades in regular hours: {len(trades):,}")
    print(f"Pre-market trades excluded: {len(all_trades) - len(trades):,}")

# %% [markdown]
# ## 2. 使用 ml4t.engineer 构造全部 Bar 类型
#
# `ml4t.engineer.bars` 模块提供向量化的 bar 构造方法：
# - **TickBarSampler**：每根 bar 包含固定成交笔数；
# - **VolumeBarSampler**：每根 bar 包含固定成交量；
# - **DollarBarSampler**：每根 bar 包含固定成交额；
# - **FixedTickImbalanceBarSampler**：带符号的 tick 不平衡度超过固定阈值时结束 bar；
#   该方法稳定，可避免自适应反馈循环；
# - **TickRunBarSampler**：同方向成交的游程超过预期长度时结束 bar。
#
# 不平衡 bar 与游程 bar 均有方向，需要为每笔成交提供买卖方标签。这里使用第 1 节加载时
# 计算的 **tick test** 标签；第 7 节将使用更准确的 Lee-Ready 报价中点分类器重新构造
# 不平衡 bar，并比较两者。

# %%
if trades is not None and len(trades) > 0:
    print("Creating bars using ml4t.engineer...")

    # 使用 Polars 重采样构造时间 bar
    time_1m = (
        trades.group_by_dynamic("timestamp", every="1m")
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
        .drop_nulls()
    )
    print(f"Time bars (1-min): {len(time_1m):,}")

    # Tick bar：每根 100 笔成交；AAPL 的成交笔数少于 NVDA
    tick_sampler = TickBarSampler(ticks_per_bar=100)
    tick_bars = tick_sampler.sample(trades)
    print(f"Tick bars (100): {len(tick_bars):,}")

    # 成交量 bar：每根 10K 股；拆股前 AAPL 价格约为 320 美元
    volume_sampler = VolumeBarSampler(volume_per_bar=10_000)
    volume_bars = volume_sampler.sample(trades)
    print(f"Volume bars (10K): {len(volume_bars):,}")

    # 成交额 bar：每根 3M 美元；根据约 320 美元的价格调整
    dollar_sampler = DollarBarSampler(dollars_per_bar=3_000_000)
    dollar_bars = dollar_sampler.sample(trades)
    print(f"Dollar bars ($3M): {len(dollar_bars):,}")

# %%
# 不平衡 bar：带符号的 tick 不平衡度超过固定阈值时结束
# AFML 的 tick 不平衡统计量：θ = Σ b_t，使用固定阈值，而不是自适应 E[θ_T]
if trades is not None and len(trades) > 0:
    # 有意义的不平衡 bar 和游程 bar 需要真实的双边订单流，因此必须同时存在两个方向。若
    # 成交序列只有单一方向，例如 tick test 分类前的原始 ITCH `buy_sell_indicator`，带符号
    # 不平衡度会单调变化，使不平衡 bar 退化为近似 tick bar。
    n_buy = trades.filter(pl.col("side") == 1).height
    n_sell = trades.filter(pl.col("side") == -1).height
    has_valid_sides = n_buy > 0 and n_sell > 0

    # 使用固定不平衡阈值，而不是自适应 EWMA 采样器。自适应阈值
    # E[θ_T] = E[T] × |2P[b=1] − 1| 会对自身 bar 长度形成反馈；订单流持续单边时，阈值会
    # 螺旋上升，产生本节所述不稳定性。工具库建议实际使用固定阈值采样器，因其稳定且可
    # 复现。`threshold=20` 在约 15K 笔成交的 AAPL 当日样本上生成约 130 根不平衡 bar，
    # 与上方成交量和成交额 bar 的数量接近。
    if has_valid_sides:
        imbalance_sampler = FixedTickImbalanceBarSampler(threshold=20)
        imbalance_bars = imbalance_sampler.sample(trades)
        print(f"Tick imbalance bars: {len(imbalance_bars):,}")
    else:
        print("Imbalance bars skipped (insufficient side attribution in trade data)")
        imbalance_bars = pl.DataFrame()

# %%
# 游程 bar：累计同向成交笔数超过预期阈值时结束
# AFML 公式：θ = max(累计主动买入笔数, 累计主动卖出笔数)
# 一侧占据主导时形成 bar，表示持续的方向性订单流
if trades is not None and len(trades) > 0 and has_valid_sides:
    try:
        run_sampler = TickRunBarSampler(
            expected_ticks_per_bar=50,  # 初始 E[T]
            alpha=0.001,  # 较小的 EWMA 衰减系数，使自适应阈值保持稳定
        )
        run_bars = run_sampler.sample(trades)
        print(f"Tick run bars: {len(run_bars):,}")
    except Exception as e:
        print(f"Run bars skipped (requires trade direction): {e}")
        run_bars = pl.DataFrame()
elif trades is not None and len(trades) > 0:
    print("Run bars skipped (insufficient side attribution in trade data)")
    run_bars = pl.DataFrame()

# %% [markdown]
# ## 3. 比较统计性质
#
# 比较会影响机器学习模型表现的关键性质：
# - **收益率分布**：越接近正态分布越好；
# - **自相关**：越低越好，表示更接近独立同分布（IID）；
# - **异方差性**：方差越稳定越好。


# %%
def analyze_returns(bars: pl.DataFrame, bar_type: str) -> dict | None:
    """分析指定 bar 类型的收益率统计量。"""
    if "close" not in bars.columns or len(bars) < 10:
        return None

    # 转为 pandas，供 scipy.stats 使用
    returns = bars["close"].pct_change().drop_nulls().to_numpy()

    if len(returns) < 10:
        return None

    # Jarque-Bera 正态性检验
    jb_stat, jb_pval = stats.jarque_bera(returns)

    # 一阶自相关
    autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1] if len(returns) > 1 else 0

    return {
        "bar_type": bar_type,
        "n_bars": len(bars),
        "mean_return": np.mean(returns) * 100,
        "std_return": np.std(returns) * 100,
        "skewness": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
        "jb_stat": jb_stat,
        "jb_pval": jb_pval,
        "autocorr_1": autocorr,
    }


# %%
if time_1m is not None:
    # 分析全部 bar 类型
    results = []

    bar_list = [
        (time_1m, "Time (1-min)"),
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]
    # 若可用，则加入游程 bar
    if run_bars is not None and len(run_bars) > 0:
        bar_list.append((run_bars, "Run"))

    for bars, name in bar_list:
        result = analyze_returns(bars, name)
        if result:
            results.append(result)

    stats_df = pd.DataFrame(results).set_index("bar_type")
    print("\n=== Statistical Properties Comparison ===\n")
    print(stats_df.round(4).to_string())

# %% [markdown]
# ### 结果解读
#
# | 指标 | 含义 | 更优取值 |
# |------|------|----------|
# | JB 统计量 | 与正态分布的距离 | 越低越好 |
# | 自相关 | 序列依赖程度 | 越接近 0 越好 |
# | 峰度 | 厚尾程度，即超过 3 的部分 | 越低越好 |

# %% [markdown]
# ## 4. 可视化收益率分布

# %%
if time_1m is not None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    bar_types = [
        (time_1m, "Time (1-min)"),
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]

    for i, (bars, name) in enumerate(bar_types):
        ax = axes[i]
        if "close" in bars.columns and len(bars) > 10:
            returns = bars["close"].pct_change().drop_nulls().to_numpy() * 100
            returns = returns[(returns > -2) & (returns < 2)]  # 截断极端值

            if len(returns) > 5:
                ax.hist(returns, bins=50, density=True, alpha=0.7, color="steelblue")

                # 叠加正态分布
                x = np.linspace(returns.min(), returns.max(), 100)
                ax.plot(
                    x,
                    stats.norm.pdf(x, returns.mean(), returns.std()),
                    "r-",
                    linewidth=2,
                    label="Normal",
                )

            ax.set_title(f"{name}\n(n={len(bars):,})")
            ax.set_xlabel("Return (%)")
            ax.set_ylabel("Density")
            ax.legend()

    # 隐藏空子图
    axes[5].axis("off")

    plt.suptitle(f"{SYMBOL} - Return Distributions by Bar Type ({TRADING_DATE})", fontsize=14)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 5. Bar 形成间隔分析
#
# 信息驱动 bar 的形成间隔可变：市场活跃时形成较快，平静时形成较慢。

# %%
if tick_bars is not None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    bar_types = [
        (tick_bars, "Tick (100)"),
        (volume_bars, "Volume (10K)"),
        (dollar_bars, "Dollar ($3M)"),
        (imbalance_bars, "Imbalance"),
    ]

    for i, (bars, name) in enumerate(bar_types):
        ax = axes[i // 2, i % 2]

        # 计算相邻 bar 之间的形成间隔
        timestamps = bars["timestamp"].to_numpy()
        if len(timestamps) > 1:
            durations = np.diff(timestamps).astype("timedelta64[s]").astype(float)

            ax.plot(range(len(durations)), durations, alpha=0.5, linewidth=0.5)
            ax.axhline(
                np.mean(durations),
                color="red",
                linestyle="--",
                label=f"Mean: {np.mean(durations):.1f}s",
            )

            ax.set_title(f"{name} Bar Duration")
            ax.set_xlabel("Bar Index")
            ax.set_ylabel("Duration (seconds)")
            ax.legend()

    plt.suptitle(f"{SYMBOL} - Bar Duration Over Time ({TRADING_DATE})", fontsize=14)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ## 6. 买卖成交量分解
#
# `ml4t.engineer` bar 采样器根据逐笔成交的 `side` 标签分别跟踪主动买入量与主动卖出量。
# **ITCH 成交（P）消息不包含真实主动方方向**；本数据集中每笔成交的
# `buy_sell_indicator` 均为 `'B'`。因此，下方分解基于第 1 节的 **tick test** 分类，而不是
# 交易所提供的主动方字段，应将其视为准确率约 78% 的替代估计。
#
# 更准确的替代方法：
# - **Lee-Ready 算法**：将成交价格与报价中点比较，见下方第 7 节；
# - **委托匹配**：跟踪成交减少了订单簿的哪一侧；
# - **Databento MBO+MBP-1**：提供经过统一处理的真实成交方向字段。

# %%
if volume_bars is not None and "buy_volume" in volume_bars.columns:
    # 检查是否存在真实的买卖方向差异
    volume_bars_pd = volume_bars.to_pandas()
    has_sell_volume = volume_bars_pd["sell_volume"].sum() > 0

    if has_sell_volume:
        print("=== Order Flow Analysis ===\n")

        # 计算位于 [-1,1] 的带符号不平衡度。`buy_volume` 和 `sell_volume` 是无符号 uint32，
        # 因此相减前必须转为浮点数；否则每根卖方主导 bar 的无符号差值会下溢到约 2^32。
        buy_v = volume_bars_pd["buy_volume"].astype("float64")
        sell_v = volume_bars_pd["sell_volume"].astype("float64")
        volume_bars_pd["imbalance"] = (buy_v - sell_v) / (buy_v + sell_v)

        print(f"Mean imbalance: {volume_bars_pd['imbalance'].mean():.4f}")
        print(f"Std imbalance: {volume_bars_pd['imbalance'].std():.4f}")
    else:
        print("=== Order Flow Analysis ===\n")
        print("WARNING: ITCH Trade (P) messages do not provide aggressor direction.")
        print("   All trades show buy_sell_indicator='B' uniformly.")
        print("\nSee Section 7 below for Lee-Ready classification using LOB midpoint.")

# %%
if volume_bars is not None and "buy_volume" in volume_bars.columns:
    if volume_bars_pd["sell_volume"].sum() > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 不平衡度随时间变化
        ax = axes[0]
        colors = ["green" if x > 0 else "red" for x in volume_bars_pd["imbalance"]]
        ax.bar(
            range(len(volume_bars_pd)),
            volume_bars_pd["imbalance"],
            color=colors,
            alpha=0.6,
            width=1.0,
        )
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title("Volume Imbalance Over Time")
        ax.set_xlabel("Bar Index")
        ax.set_ylabel("(Buy - Sell) / Total")

        # 不平衡度与收益率
        ax = axes[1]
        volume_bars_pd["return"] = volume_bars_pd["close"].pct_change()
        ax.scatter(
            volume_bars_pd["imbalance"].iloc[:-1],
            volume_bars_pd["return"].iloc[1:] * 100,
            alpha=0.3,
            s=5,
        )
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(0, color="black", linewidth=0.5)
        ax.set_title("Imbalance vs Next Bar Return")
        ax.set_xlabel("Imbalance (t)")
        ax.set_ylabel("Return (t+1, %)")

        plt.tight_layout()
        plt.show()

# %% [markdown]
# ## 7. Lee–Ready 成交方向分类
#
# ITCH 成交（P）消息不提供主动方方向，因此使用 **Lee-Ready 算法**分类成交。
# **验证准确率约为 94%**；单独使用 tick test 约为 78%，详见
# `15_itch_lee_ready`。
#
# **报价检验（Quote Test）**，作为主要方法：
# - 将成交价格与最优买卖报价中点比较；
# - 成交价 > 中间价 → 主动买入；
# - 成交价 < 中间价 → 主动卖出。
#
# **Tick test**，用于报价中点上的成交：
# - 相对前一笔成交价格上涨 → 主动买入；
# - 向下跳动（downtick）→ 卖出；
# - 零价格变动 → 使用上一笔成交方向。
#
# **单独使用 tick test 容易失效的原因**：83% 的连续成交价格相同。连续 tick test 会延续
# 前一个方向，但误差会持续传播，逐渐偏离真实主动方意图。
#
# 该方法需要在每个成交时间戳重建 LOB 状态；完整 LOB 状态机见
# `02_itch_lob_reconstruction`。

# %%
# Lee-Ready 分类速度较慢，但更准确
# 计算成本较高，因此只在完整模式下运行
lee_ready_trades = None
lee_ready_imbalance_bars = None

if MESSAGE_DIR.exists():
    print("=== Lee-Ready Classification ===\n")
    print("Reconstructing LOB state to classify trades by quote midpoint...")
    print("(Using shared utils.limit_orderbook with correct order pool tracking)\n")

    try:
        # 使用 utils.limit_orderbook 的共享函数正确重建 LOB
        # 筛选常规交易时段：9:30 至 16:00
        from datetime import datetime

        start_time = datetime.strptime(f"{TRADING_DATE} 09:30:00", "%Y-%m-%d %H:%M:%S")
        end_time = datetime.strptime(f"{TRADING_DATE} 16:00:00", "%Y-%m-%d %H:%M:%S")

        lee_ready_trades = classify_trades_lee_ready(
            itch_dir=MESSAGE_DIR,
            symbol=SYMBOL,
            start_time=start_time,
            end_time=end_time,
        )

        # 将 shares 重命名为 volume，兼容 ImbalanceBarSampler
        if lee_ready_trades is not None and len(lee_ready_trades) > 0:
            lee_ready_trades = lee_ready_trades.rename({"shares": "volume"})

    except Exception as e:
        print(f"Lee-Ready classification failed: {e}")
        print("This requires complete ITCH data (A, D, E, X, P messages).")

# %%
if lee_ready_trades is not None and len(lee_ready_trades) > 0:
    # 使用 Lee-Ready 分类构造不平衡 bar
    usable = lee_ready_trades.filter(pl.col("side") != 0)
    if len(usable) > len(lee_ready_trades) * 0.5:
        print("\nBuilding tick imbalance bars with Lee-Ready classification...")
        # 使用与第 2 节 tick-test 不平衡 bar 相同的采样器，即固定 `threshold=20`，
        # 使下方比较只反映分类方法差异，而不是分箱差异。
        imb_sampler = FixedTickImbalanceBarSampler(threshold=20)
        lee_ready_imbalance_bars = imb_sampler.sample(lee_ready_trades)
        print(f"Lee-Ready Imbalance bars: {len(lee_ready_imbalance_bars):,}")

        # 与 tick-test 不平衡 bar 比较
        if imbalance_bars is not None:
            print("\n=== Classification Method Comparison ===")
            print(f"Tick-test imbalance bars: {len(imbalance_bars):,}")
            print(f"Lee-Ready imbalance bars: {len(lee_ready_imbalance_bars):,}")

            # 比较 JB 统计量
            from scipy import stats as sp_stats

            def jb_stat(bars):
                closes = bars["close"].to_numpy()
                returns = np.diff(np.log(closes))
                return sp_stats.jarque_bera(returns)[0]

            tick_jb = jb_stat(imbalance_bars) if len(imbalance_bars) > 30 else None
            lr_jb = (
                jb_stat(lee_ready_imbalance_bars) if len(lee_ready_imbalance_bars) > 30 else None
            )

            if tick_jb and lr_jb:
                # Jarque-Bera 统计量越低，越接近正态分布；同时报告两者
                diff = abs(lr_jb - tick_jb)
                closer = "Lee-Ready" if lr_jb < tick_jb else "Tick-test"
                print("\nJarque-Bera (lower = closer to normal):")
                print(f"  Tick-test: {tick_jb:.1f}")
                print(f"  Lee-Ready: {lr_jb:.1f}")
                print(f"  Difference: {diff:.1f} (closer to normal: {closer})")

# %% [markdown]
# ## 8. 日内模式分析
#
# ITCH 数据覆盖完整交易日，因此可以分析 bar 形成的日内模式。

# %%
if tick_bars is not None and len(tick_bars) > 0:
    # 增加小时列
    tick_bars_pd = tick_bars.to_pandas()
    tick_bars_pd["hour"] = tick_bars_pd["timestamp"].dt.hour

    # 统计每小时 bar 数
    bars_per_hour = tick_bars_pd.groupby("hour").size()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 每小时 bar 数
    ax = axes[0]
    bars_per_hour.plot(kind="bar", ax=ax, color="steelblue", alpha=0.7)
    ax.set_title(f"{SYMBOL} - Tick Bars per Hour")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("Number of Bars")
    ax.set_xticklabels([f"{h}:00" for h in bars_per_hour.index], rotation=45)

    # 每小时成交量
    ax = axes[1]
    volume_per_hour = tick_bars_pd.groupby("hour")["volume"].sum()
    volume_per_hour.plot(kind="bar", ax=ax, color="green", alpha=0.7)
    ax.set_title(f"{SYMBOL} - Volume per Hour")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("Volume (shares)")
    ax.set_xticklabels([f"{h}:00" for h in volume_per_hour.index], rotation=45)

    plt.tight_layout()
    plt.show()

    print("\nIntraday Pattern (U-shape expected):")
    print("Opening hour typically has highest activity due to overnight information processing.")
    print("Closing hour has high activity due to portfolio rebalancing and MOC orders.")

# %% [markdown]
# ## 9. 保存结果

# %%
if time_1m is not None:
    # 保存 bar 数据
    bar_outputs = [
        (time_1m, "time_1m"),
        (tick_bars, "tick_100"),
        (volume_bars, "volume_10k"),
        (dollar_bars, "dollar_3m"),
        (imbalance_bars, "imbalance_tick"),
        (lee_ready_imbalance_bars, "imbalance_lee_ready"),
    ]
    for bars, name in bar_outputs:
        if bars is not None and len(bars) > 0:
            output_file = OUTPUT_DIR / f"{SYMBOL}_{name}_bars.parquet"
            bars.write_parquet(output_file)
            print(f"Saved: {output_file.name}")

# %% [markdown]
# ## 核心结论
#
# ### Bar 类型选择指南
#
# | Bar 类型 | 适用任务 | 优势 | 局限 |
# |----------|----------|------|------|
# | **时间 bar** | 日历对齐 | 简单、通用 | 每根 bar 信息量不等 |
# | **Tick bar** | 订单流分析 | 成交笔数相等 | 忽略单笔成交量 |
# | **成交量 bar** | 市场活跃度采样 | 按成交量加权 | 形成时间不规则 |
# | **成交额 bar** | 经济活动采样 | 经价格调整 | 计算较复杂 |
# | **不平衡 bar** | 知情交易分析 | 捕捉方向性信号 | 对参数敏感 |
#
# ### 成交方向分类方法（验证准确率）
#
# | 方法 | 准确率 | 覆盖率 | 所需数据 | 适用场景 |
# |------|-------:|---------:|----------|----------|
# | **直接主动方标记** | 100% | 100% | Databento MBO、CME FIX | 实际系统 |
# | **Lee-Ready** | **约 94%** | 100% | LOB + 成交 | ITCH 重建 |
# | **仅 Tick test** | **约 78%** | 100% | 仅成交价格 | 较弱的替代方法 |
#
# **关键结论**：单独使用 tick test 的准确率约为 78%，显著低于约 94% 的 Lee-Ready。
# 零价格变动成交，即与上一笔成交价格相同，会传播分类误差。构造不平衡 bar 时，不应单独
# 使用 tick test。
#
# Lee-Ready 使用 LOB 报价中点分类，仅对少数位于中点的成交回退到 tick test，因而达到
# 约 94% 准确率。若存在直接主动方字段，例如 Databento、CME，应始终优先使用。完整的
# 多日验证结果见 `15_itch_lee_ready`。
#
# ### ITCH 数据的优势
#
# 1. **完整交易日覆盖**：覆盖全日全部股票与全部消息；
# 2. **消息级粒度**：可观察每次委托新增、撤单与成交；
# 3. **免费样本数据**：NASDAQ 提供研究用样本文件；
# 4. **可使用 Lee-Ready**：能够重建 LOB，完成成交方向分类。
#
# ### `ml4t.engineer` Bar 工具库
#
# 1. **向量化实现**：上方对照运行中，Polars/Numba 每秒处理 10,000 行以上；
# 2. **买卖方向跟踪**：bar 输出内置订单流分解；
# 3. **一致 API**：tick、成交量、成交额与不平衡 bar 使用相同接口；
# 4. **类型与测试覆盖**：全程使用类型提示，并由工具库测试套件覆盖。
#
# ---
#
# **参考资料**：López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
