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
# <a id="information-driven-bars-beyond-time-sampling"></a>
#
# # 信息驱动 Bar：超越等时间间隔采样
#
# **第 3 章：市场微观结构**
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 根据 AAPL 一个交易日的 ITCH 数据构造 §3.4 介绍的四类基础 bar（time、tick、volume、dollar），以及不平衡和游程
# 信息驱动 bar；比较它们的统计性质（正态性、自相关），并生成采样方式对比面板。
#
# <a id="learning-objectives"></a>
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
# <a id="book-reference"></a>
#
# ## 教材位置
#
# 第 §3.4 节“采样方法：从 Tick 到 Bar”——本 Notebook 使用 AAPL 一个交易日的 ITCH 数据，构造该节讨论的采样方式
# 对比。
#
# <a id="prerequisites"></a>
#
# ## 先修条件
#
# - 统一 loader 路径下已解析的 ITCH `P`/`A`/`F`/`D`/`X`/`E`/`C`/`U` Parquet，
#   即 `01_itch_parser` 的输出。Lee-Ready 部分会根据这些消息动态重建 LOB。
#
# ---

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""根据原始成交构造 tick、成交量、成交额与不平衡 bar。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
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
from utils import ML4T_PATH
from utils.paths import get_output_dir
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
SYMBOL = "AAPL"
TRADING_DATE = "2020-01-30"
MAX_TRADES = 0  # 0 表示使用全部成交

# %%
# 规范化 MAX_TRADES：0 表示不设上限。
if MAX_TRADES == 0:
    MAX_TRADES = None

# %%
# 输入：统一数据目录中预先解析的 ITCH 消息
MESSAGE_DIR = load_nasdaq_itch(get_base_path=True)

# 输出：本 Notebook 生成的 bar
OUTPUT_DIR = get_output_dir(3, "nasdaq_itch") / "bars"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _repo_relative(path: Path) -> Path:
    """返回相对于仓库根目录的路径；若路径位于仓库外，则返回绝对路径。

    ``ML4T_DATA_PATH`` 可以指向任意位置，例如共享数据卷，或多个 worktree 共用的同级检出目录，因此数据目录不一定
    位于仓库内。
    """
    try:
        return path.relative_to(ML4T_PATH)
    except ValueError:
        return path


# 在可行时打印仓库相对路径，使输出可在不同机器间复用。
print(f"Input directory (messages): {_repo_relative(MESSAGE_DIR)}")
print(f"Output directory (bars): {_repo_relative(OUTPUT_DIR)}")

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
# <a id="1-load-trade-data-from-itch"></a>
#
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
# **说明**：`classify_trades_lee_ready` 从本章的 `limit_orderbook` 模块导入，与
# `02_itch_lob_reconstruction` 使用相同的 LOB 重建逻辑，包括一致的订单池追踪和正确处理 Replace（U）替换链。

# %% [markdown]
# <a id="load-trades-and-classify-aggressor-side"></a>
#
# ### 加载成交并分类主动方
#
# 先将各类 bar 变量初始化为 `None`，使 ITCH 数据不可用时下游单元仍能妥善处理；随后加载 `SYMBOL` 的逐笔成交流，并
# 使用 tick test 分类主动方。

# %%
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

# %% [markdown]
# bar 仅使用常规交易时段数据。ITCH 时间戳是交易所本地时钟的午夜起算纳秒数，不带时区，因此下方窗口已经是交易所本地
# 时间，无需转换；这也意味着下游任何地方都不得将这些时间戳当作 UTC。

# %%
if all_trades is not None and len(all_trades) > 0:
    start_time = pd.Timestamp(f"{TRADING_DATE} 09:30:00")
    end_time = pd.Timestamp(f"{TRADING_DATE} 16:00:00")

    trades = all_trades.filter(
        (pl.col("timestamp") >= start_time) & (pl.col("timestamp") <= end_time)
    ).sort("timestamp")  # group_by_dynamic 要求按 timestamp 排序

    print(f"\nTrades in regular hours: {len(trades):,}")
    print(f"Pre-market trades excluded: {len(all_trades) - len(trades):,}")

# %% [markdown]
# <a id="2-create-all-bar-types-using-ml4tengineer"></a>
#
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

    # Tick bar：每根 bar 包含 100 笔成交。
    tick_sampler = TickBarSampler(ticks_per_bar=100)
    tick_bars = tick_sampler.sample(trades)
    print(f"Tick bars (100): {len(tick_bars):,}")

    # 成交量 bar：每根 bar 为 1 万股（AAPL 拆股前股价约 320 美元）。
    volume_sampler = VolumeBarSampler(volume_per_bar=10_000)
    volume_bars = volume_sampler.sample(trades)
    print(f"Volume bars (10K): {len(volume_bars):,}")

    # 成交额 bar：每根 bar 为 300 万美元；按拆股前约 320 美元的股价设置，使 bar 数量可比较。
    dollar_sampler = DollarBarSampler(dollars_per_bar=3_000_000)
    dollar_bars = dollar_sampler.sample(trades)
    print(f"Dollar bars ($3M): {len(dollar_bars):,}")

# %% [markdown]
# <a id="imbalance-bars-close-on-a-fixed-signed-tick-threshold"></a>
#
# ### 不平衡 bar 在固定的带符号 tick 阈值处结束
#
# 当累计带符号订单流越过阈值时，tick 不平衡 bar 结束：
#
# $$\theta_T = \sum_{t=1}^{T} b_t, \qquad b_t \in \{-1, +1\}, \qquad
# \text{close when } |\theta_T| \ge \tau.$$
#
# 这里使用**固定**阈值 $\tau$，而不是自适应目标值
# $E[\theta_T] = E[T]\,\lvert 2P[b_t{=}1] - 1\rvert$。自适应形式会根据自身 bar 长度反馈，在订单流持续单边时
# 造成阈值不断增大的螺旋——这正是 §3.4 提醒的稳定性问题——因此该库建议在生产中使用固定阈值采样器。带符号 bar
# 还要求订单流确实包含买卖两个方向：若所有消息都来自单侧（即 tick-test 分类前的原始 ITCH `buy_sell_indicator`），
# $\theta_T$ 会单调变化，bar 就退化为 tick bar，因此这里要求两个方向的成交都存在。

# %%
if trades is not None and len(trades) > 0:
    n_buy = trades.filter(pl.col("side") == 1).height
    n_sell = trades.filter(pl.col("side") == -1).height
    has_valid_sides = n_buy > 0 and n_sell > 0

    if has_valid_sides:
        imbalance_sampler = FixedTickImbalanceBarSampler(threshold=20)
        imbalance_bars = imbalance_sampler.sample(trades)
        print(f"Tick imbalance bars: {len(imbalance_bars):,}")
    else:
        print("Imbalance bars skipped (insufficient side attribution in trade data)")
        imbalance_bars = pl.DataFrame()

# %% [markdown]
# <a id="run-bars-close-when-one-side-sustains-a-directional-run"></a>
#
# ### 一侧持续形成方向性游程时，Run bar 随之结束
#
# tick-run bar 跟踪累计买入或卖出游程中较长者，其统计量为
# $\theta_T = \max\!\left(\sum b_t^{+},\, \sum b_t^{-}\right)$，超过预期游程长度时 bar 结束。某一方持续占优时会形成 bar，从而标记
# 持续的方向性订单流。较小的 EWMA 衰减系数可使自适应预期游程阈值保持稳定。

# %%
if trades is not None and len(trades) > 0 and has_valid_sides:
    try:
        run_sampler = TickRunBarSampler(
            expected_ticks_per_bar=50,  # 初始 E[T]
            alpha=0.001,  # 较小的 EWMA 衰减系数可保持自适应阈值稳定。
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
# <a id="3-compare-statistical-properties"></a>
#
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
    stats_df.round(4)

# %% [markdown]
# 上方参考表列出全部矩统计量；重点关注**超额峰度**（正态分布为 0，数值越高表示尾部越厚）。下方图表直接展示该指标。
#
# | 指标 | 含义 | 较优方向 |
# |------|------|----------|
# | JB 统计量 | 与正态分布的距离 | 越低越好 |
# | 自相关（滞后 1 阶） | 序列依赖 | 越接近 0 越好 |
# | 峰度 | 超额峰度，反映厚尾程度（正态分布为 0） | 越低越好 |

# %% [markdown]
# <a id="volume-and-dollar-bars-trim-the-fat-tails-that-time-bars-leave-in"></a>
#
# ### 成交量 bar 和成交额 bar 能减轻时间 bar 的厚尾
#
# 按市场活动而非时钟采样，会使收益率峰度向高斯基准靠近。下方按超额峰度对各类 bar 排序；虚线表示正态分布的参考值 0。

# %%
if time_1m is not None:
    kurt = stats_df["kurtosis"].sort_values()
    bar_colors = [
        COLORS["copper"] if name == "Time (1-min)" else COLORS["blue"] for name in kurt.index
    ]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(kurt.index, kurt.to_numpy(), color=bar_colors, alpha=0.9)
    ax.axhline(0, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Normal (0)")
    add_message_title(
        ax,
        "Intraday return excess kurtosis by bar type",
        subtitle=f"{SYMBOL} intraday return excess kurtosis by bar type, {TRADING_DATE}",
    )
    ax.set_xlabel("Bar type")
    ax.set_ylabel("Excess kurtosis (0 = normal)")
    ax.legend()
    plt.xticks(rotation=20, ha="right")
    show_with_alt(
        fig,
        "A vertical bar chart of intraday return excess kurtosis with one bar per bar type, sorted from lowest at the left to highest at the right, and a dashed reference line at zero marking the normal distribution. The rightmost bar, for time bars, is highlighted in a contrasting colour.",
    )

# %% [markdown]
# <a id="4-visualize-return-distributions"></a>
#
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
                ax.hist(returns, bins=50, density=True, alpha=0.7, color=COLORS["blue"])

    # 叠加拟合的正态分布，作为正态性参照。
                x = np.linspace(returns.min(), returns.max(), 100)
                ax.plot(
                    x,
                    stats.norm.pdf(x, returns.mean(), returns.std()),
                    color=COLORS["amber"],
                    linewidth=2,
                    label="Fitted normal",
                )

            ax.set_title(name)
            ax.set_xlabel("Bar return (%)")
            ax.set_ylabel("Density")
            ax.legend()

    # 隐藏空子图
    axes[5].axis("off")

    plt.suptitle(
        f"{SYMBOL} intraday return distribution by bar type, tails clipped",
        fontsize=14,
    )
    show_with_alt(
        fig,
        "A grid of panels, one per bar type, each a histogram of that sampler's bar returns as a density with a fitted normal curve drawn over it. The horizontal axis is the bar return as a percentage, clipped at the tails so the centre of each distribution is comparable across panels.",
    )

# %% [markdown]
# <a id="5-bar-duration-analysis"></a>
#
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

            ax.plot(
                range(len(durations)),
                durations,
                color=COLORS["blue"],
                alpha=0.6,
                linewidth=0.6,
            )
            ax.axhline(
                np.mean(durations),
                color=COLORS["amber"],
                linestyle="--",
                label=f"Mean: {np.mean(durations):.1f}s",
            )

            ax.set_title(f"{name} bar duration")
            ax.set_xlabel("Bar index (chronological)")
            ax.set_ylabel("Duration (seconds)")
            ax.legend()

    plt.suptitle(
        f"{SYMBOL} bar duration by bar type, {TRADING_DATE}",
        fontsize=14,
    )
    show_with_alt(
        fig,
        "A grid of panels, one per bar type, each plotting how long a bar took to fill in seconds against the bar's position in the session, so the series runs chronologically rather than as a distribution. A dashed horizontal line in each panel marks that sampler's mean duration and is labelled with it.",
    )

# %% [markdown]
# <a id="6-buysell-volume-decomposition"></a>
#
# ## 6. 买卖成交量分解
#
# `ml4t.engineer` 的 bar 采样器会根据逐笔成交的 `side` 标签分别统计买入和卖出成交量。由于 **ITCH Trade（P）消息
# 不携带真实主动方方向**——本数据集中每笔成交的 `buy_sell_indicator` 都是 `'B'`——下方分解使用的是 §1 的
# **tick-test** 分类，而不是交易所提供的主动方字段。这是一种推断；`15_itch_lee_ready` 会将其与交易场所自身的
# 标签对比，衡量推断效果。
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
        # 计算范围为 [-1, 1] 的带符号不平衡度。buy_volume/sell_volume 是无符号类型
        #（uint32），因此相减前必须先转换为 float；否则每个卖方占优的 bar 都会因无符号下溢变为约 2^32。
        buy_v = volume_bars_pd["buy_volume"].astype("float64")
        sell_v = volume_bars_pd["sell_volume"].astype("float64")
        volume_bars_pd["imbalance"] = (buy_v - sell_v) / (buy_v + sell_v)

        print(f"Mean imbalance: {volume_bars_pd['imbalance'].mean():.4f}")
        print(f"Std imbalance: {volume_bars_pd['imbalance'].std():.4f}")
    else:
        print("ITCH Trade (P) messages do not provide aggressor direction: all")
        print("trades show buy_sell_indicator='B' uniformly. See §7 for Lee-Ready")
        print("classification using the LOB midpoint.")

# %%
if volume_bars is not None and "buy_volume" in volume_bars.columns:
    if volume_bars_pd["sell_volume"].sum() > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 不平衡度随时间变化
        ax = axes[0]
        bar_colors = [
            COLORS["positive"] if x > 0 else COLORS["negative"] for x in volume_bars_pd["imbalance"]
        ]
        ax.bar(
            range(len(volume_bars_pd)),
            volume_bars_pd["imbalance"],
            color=bar_colors,
            alpha=0.7,
            width=1.0,
        )
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
        ax.set_title("Order-flow imbalance per bar, in sequence")
        ax.set_xlabel("Bar index (chronological)")
        ax.set_ylabel("(Buy - Sell) / total volume")

        # 不平衡度与收益率
        ax = axes[1]
        volume_bars_pd["return"] = volume_bars_pd["close"].pct_change()
        ax.scatter(
            volume_bars_pd["imbalance"].iloc[:-1],
            volume_bars_pd["return"].iloc[1:] * 100,
            alpha=0.3,
            s=5,
            color=COLORS["blue"],
        )
        ax.axhline(0, color=COLORS["neutral"], linewidth=0.6)
        ax.axvline(0, color=COLORS["neutral"], linewidth=0.6)
        ax.set_title("Bar imbalance against the following bar's return")
        ax.set_xlabel("Imbalance at bar t")
        ax.set_ylabel("Return at bar t+1 (%)")

        plt.suptitle(
            f"{SYMBOL} volume-bar order flow (tick-test sides, {TRADING_DATE})",
            fontsize=14,
        )
        show_with_alt(
            fig,
            "Two panels. The left is a bar chart of each bar's order-flow imbalance in sequence, green above the zero line and red below, against bar index. The right scatters that same imbalance against the return over the following bar, one point per bar, with reference lines at zero on both axes.",
        )

# %% [markdown]
# <a id="7-lee-ready-trade-classification"></a>
#
# ## 7. Lee–Ready 成交方向分类
#
# ITCH `P` 消息不包含主动方方向，因此需要推断。**Lee-Ready** 规则依次使用两种检验；`15_itch_lee_ready` 会根据交易场所
# 自身的主动方标签评估这两种检验。
#
# **报价检验（Quote Test）**，作为主要方法：
# - 将成交价格与最优买卖报价中点比较；
# - 成交价 > 中间价 → 主动买入；
# - 成交价 < 中间价 → 主动卖出。
#
# **Tick 检验**，用于成交价等于报价中点的情况：
# - 相对前一笔成交价格上涨 → 主动买入；
# - 向下跳动（downtick）→ 卖出；
# - 零价格变动 → 使用上一笔成交方向。
#
# **为什么需要先进行报价检验，再使用 tick 检验。** 大多数连续成交都发生在相同价格，因此对其中多数成交，tick 检验无从
# 判断，只能沿用上一笔成交的方向。若分类错误，该错误就会持续传播到之后所有价格不变的成交，直到价格再次变化；因此
# 这些误差并不独立。报价检验可直接根据成交时的报价判断，无需依赖历史价格变化。
#
# 该方法需要在每个成交时间戳重建 LOB 状态；完整的 LOB 状态机见
# `02_itch_lob_reconstruction`。

# %%
# Lee-Ready 分类需要重建 LOB，因此比 tick test 慢。
lee_ready_trades = None
lee_ready_imbalance_bars = None

if MESSAGE_DIR.exists():
    print("Reconstructing LOB state to classify trades by quote midpoint...")

    try:
        # 使用本章 `limit_orderbook` 模块中的 classify_trades_lee_ready，并筛选常规交易时段
        #（美东时间 9:30–16:00）。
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
            print("\nClassification method comparison:")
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
# <a id="8-intraday-pattern-analysis"></a>
#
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
    bars_per_hour.plot(kind="bar", ax=ax, color=COLORS["blue"], alpha=0.9)
    ax.set_title("Tick bars formed per hour")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("Number of tick bars")
    ax.set_xticklabels([f"{h}:00" for h in bars_per_hour.index], rotation=45)

    # 每小时成交量
    ax = axes[1]
    volume_per_hour = tick_bars_pd.groupby("hour")["volume"].sum()
    volume_per_hour.plot(kind="bar", ax=ax, color=COLORS["amber"], alpha=0.9)
    ax.set_title("Traded volume by time of day")
    ax.set_xlabel("Hour (ET)")
    ax.set_ylabel("Volume (shares)")
    ax.set_xticklabels([f"{h}:00" for h in volume_per_hour.index], rotation=45)

    plt.suptitle(
        f"{SYMBOL} bar formation and traded volume by time of day, {TRADING_DATE}",
        fontsize=14,
    )
    show_with_alt(
        fig,
        "Two bar charts side by side against hour of the trading session. The left counts the tick bars formed in each hour; the right sums the shares traded in the same hours.",
    )

    print(
        "Intraday U-shape: the opening hour concentrates activity as overnight "
        "information is processed, and the close draws rebalancing and MOC flow."
    )

# %% [markdown]
# <a id="9-save-results"></a>
#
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
# <a id="key-takeaways"></a>
#
# ## 核心结论
#
# <a id="bar-type-selection-guidelines"></a>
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
# <a id="where-trade-direction-comes-from"></a>
#
# ### 成交方向从哪里来
#
# | 来源 | 定义 | 所需数据 |
# |------|------|----------|
# | 交易场所自身的标签 | 记录哪一方主动跨价 | 提供该标签的数据 feed，例如 DataBento MBO 或 CME FIX |
# | Lee-Ready | 根据成交价与报价推断主动方 | 成交数据及重建后的订单簿 |
# | 仅使用 tick test | 根据最近一次价格变动推断 | 仅需成交价格 |
#
# 这一优先次序比任何准确率数字都重要。交易场所标签是直接记录，另外两种是估计，因此有标签时无需推断。在两种估计方法中，
# 报价检验依据成交时有效的报价，tick test 则依据此前的价格变化。当最近一次价格变动方向与成交价相对中间价的位置相反时，
# 两种方法会得出不同结论：例如，价格虽上涨但成交仍低于中间价，tick test 会判为主动买入，而报价检验会判为主动卖出。
# 价格未变的成交是其中一种情形，也是最常见的一种，因为此时 tick test 无从判断，只能沿用上一次的结果。
#
# `15_itch_lee_ready` 会在同一批成交上评估这三种方法，并报告差异。
#
# <a id="itch-data-advantages"></a>
#
# ### ITCH 数据的优势
#
# 1. **完整交易日覆盖**：覆盖全日全部股票与全部消息；
# 2. **消息级粒度**：可观察每次委托新增、撤单与成交；
# 3. **免费样本数据**：NASDAQ 提供研究用样本文件；
# 4. **可使用 Lee-Ready**：能够重建 LOB，完成成交方向分类。
#
# <a id="ml4tengineer-bar-library"></a>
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
