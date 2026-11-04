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
# <a id="microstructure-features"></a>
#
# # 市场微观结构特征
#
# **第 8 章：特征工程**
# **对应正文**：第 8.2 节 - 价格派生特征（市场微观结构）
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
#
# 市场微观结构特征用于捕捉日频 OHLCV 数据无法反映的市场动态，
# 并作为**流动性**、**信息流**和**执行质量**的代理。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 1. 计算基于交易的流动性特征，包括 Kyle λ、Amihud 和 Roll Spread
# 2. 理解订单流失衡及其预测信息
# 3. 区分**流量特征**与**状态特征**（这是关键！）
# 4. 区分 Alpha 特征与可行性/成本输入
#
# <a id="feature-categories"></a>
#
# ## 特征类别
#
# | 类别 | 特征 | 所需数据 |
# |----------|----------|---------------|
# | **流动性** | Kyle λ、Amihud、Roll | OHLCV bar 数据 |
# | **订单流** | OFI、trade intensity | 逐笔成交数据 |
# | **订单簿状态** | Spread、depth | LOB 快照 |
#
# <a id="data-policy"></a>
#
# ## 数据使用原则
#
# 使用**真实 NASDAQ ITCH 数据**。缺少 ITCH 数据时，notebook 会明确报错，
# 不会静默替换为合成示例面板。

# %%
"""市场微观结构特征：基于逐笔数据的流动性与订单流特征。"""

from __future__ import annotations

from datetime import time

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from utils.reproducibility import set_global_seeds
from utils.style import (  # 导入 utils.style 会将 ml4t Plotly 模板设为默认模板
    COLORS,
    show_plotly_with_alt,
)

# %% tags=["parameters"]
SEED = 42

# %%
set_global_seeds(SEED)


# %% [markdown]
# <a id="data-loading-with-availability-check"></a>
#
# ## 数据加载与可用性检查
#
# 微观结构分析需要高频数据。缺少 ITCH 数据时，加载器会明确报错，
# 不会静默回退到合成数据。

# %% [markdown]
# 缺少 ITCH 数据时，加载器会明确报错，而不是静默替换为合成示例面板；
# 因此，该 notebook 成功运行就表示它读取了真实成交数据。

# %%
from data import load_nasdaq_itch

sample = load_nasdaq_itch(message_types=["P"], symbols=["AAPL"])
if len(sample) < 100:
    raise RuntimeError(
        f"Expected NASDAQ ITCH trade data with >=100 rows for AAPL; got {len(sample)}. "
        "Ensure ML4T_DATA_PATH is set and the ITCH dataset is downloaded."
    )
print(f"ITCH data available: {len(sample):,} trade messages loaded")

# %%
trades = load_nasdaq_itch(message_types=["P"], symbols=["AAPL", "MSFT", "TSLA"])

# 将以万分之一美元表示的价格转换为美元
trades = trades.with_columns((pl.col("price") / 10000.0).alias("price"))

# 筛选正常交易时段
trades = trades.filter(
    (pl.col("timestamp").dt.time() >= time(9, 30)) & (pl.col("timestamp").dt.time() < time(16, 0))
).sort(["stock", "timestamp"])

print(f"Loaded {len(trades):,} trades across {trades['stock'].n_unique()} stocks")
_days = trades["timestamp"].dt.date().n_unique()
print(
    f"spanning {_days} trading day(s): {trades['timestamp'].min()} to {trades['timestamp'].max()}"
)

# %% [markdown]
# 阅读本 notebook 中任何数字前，先查看上方打印的时间跨度。该 ITCH 样例数据只有一个交易时段，
# 因此下方所有统计量都基于某个交易场所的一天成交数据计算。这足以展示各特征如何构造、对什么作出反应，
# 但不足以说明这些特征在一般情况下如何表现。对于通常容易引出结论的数值，正文会说明该样本能够和不能够
# 支持哪些结论。

# %% [markdown]
# <a id="aggregate-to-bars"></a>
#
# ## 聚合为 bar
#
# 基于成交的特征使用聚合后的 bar，而不是逐 tick 计算。
# 常见日内周期为 1 分钟、5 分钟和 15 分钟；横截面分析则使用日频数据。


# %%
from ml4t.engineer.features.microstructure import effective_tick_rule


def aggregate_to_bars(
    trades: pl.DataFrame,
    interval: str = "5m",
    stock_col: str = "stock",
    price_col: str = "price",
    volume_col: str = "shares",
) -> pl.DataFrame:
    """将成交记录聚合为 OHLCV bar，并拆分买入与卖出成交量。

    订单流失衡是一个*流量*特征：必须根据每笔交易的方向构造，再进行聚合。我们使用 tick rule 在聚合前将每笔交易
    分类为主动买入或主动卖出，因此每个 bar 都包含真实的 ``buy_volume``/``sell_volume`` 拆分。若改为根据 bar 的
    *收盘价*分类，只能得到该 bar 自身收益的符号，使 OFI 退化为 +/-1，而不是衡量失衡程度。
    """
    classified = trades.sort([stock_col, "timestamp"]).with_columns(
        effective_tick_rule(price_col).over(stock_col).alias("trade_sign")
    )
    bars = (
        classified.group_by_dynamic("timestamp", every=interval, group_by=stock_col)
        .agg(
            [
                pl.col(price_col).first().alias("open"),
                pl.col(price_col).max().alias("high"),
                pl.col(price_col).min().alias("low"),
                pl.col(price_col).last().alias("close"),
                pl.col(volume_col).sum().alias("volume"),
                pl.len().alias("trade_count"),
                pl.col(volume_col).filter(pl.col("trade_sign") > 0).sum().alias("buy_volume"),
                pl.col(volume_col).filter(pl.col("trade_sign") < 0).sum().alias("sell_volume"),
            ]
        )
        .sort([stock_col, "timestamp"])
    )

    # 加入收益率、美元成交额和每个 bar 的真实 OFI。相减前先将汇总的成交股数转换为有符号类型：``shares`` 为无符号类型
    #（UInt32），因此在净卖出的 bar 上直接计算 buy - sell 会发生静默下溢。
    return bars.with_columns(
        [
            (pl.col("close") / pl.col("close").shift(1).over(stock_col) - 1).alias("returns"),
            (pl.col("close") * pl.col("volume")).alias("dollar_volume"),
            pl.when((pl.col("buy_volume") + pl.col("sell_volume")) > 0)
            .then(
                (pl.col("buy_volume").cast(pl.Int64) - pl.col("sell_volume").cast(pl.Int64))
                / (pl.col("buy_volume") + pl.col("sell_volume"))
            )
            .otherwise(0.0)
            .alias("ofi"),
        ]
    )


# 创建 5 分钟 bars
bars = aggregate_to_bars(trades, interval="5m")
print(f"Aggregated to {len(bars):,} bars")
print(f"Columns: {bars.columns}")

# 选择一只股票进行可视化
FOCUS_STOCK = "AAPL"
focus_bars = bars.filter(pl.col("stock") == FOCUS_STOCK).drop_nulls(["returns"])
print(f"\n{FOCUS_STOCK}: {len(focus_bars):,} bars")

# %% [markdown]
# <a id="trade-based-liquidity-features"></a>
#
# ## 基于成交的流动性特征
#
# 这些特征只需要较易获取的 OHLCV bar 数据，
# 用于代理市场流动性和交易成本。
#
# | 特征 | 此处库的计算方式 | 解读 |
# |---------|-------------------------------|----------------|
# | Kyle λ | 在窗口内计算 \|r\| / (V / V̄) 的均值 | 每单位*相对*成交量对应的收益 |
# | Amihud | 在窗口内计算 \|r\| / DollarVol × 10⁶ 的均值 | 每交易 100 万美元对应的收益 |
# | Roll Spread | 2√(-Cov(ΔP_t, ΔP_{t-1})) | 隐含买卖价差 |
#
# Kyle 这一行需要仔细阅读。`kyle_lambda` 接受 `method` 参数，默认值为 `"ratio"`；
# 在当前安装版本中，`method="regression"` 会抛出 `NotImplementedError`。因此，本 notebook 计算的是上方的
# 比率近似值，而不是 Kyle（1985）的回归斜率。两者都称为 Kyle lambda，但只有其中一种是协方差；
# 当前运行的并不是协方差那一种。

# %%
from ml4t.engineer.features.microstructure import (
    amihud_illiquidity,
    kyle_lambda,
    roll_spread_estimator,
    trade_intensity,
)

# 计算基于成交的流动性特征。``ofi`` 已经存在于 bars 中（由 aggregate_to_bars 根据逐笔买入/卖出成交量拆分构造），
# 因此这里不再重新计算。
PERIOD = 20

features_df = focus_bars.with_columns(
    [
        # 流动性指标
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
        roll_spread_estimator("close", period=PERIOD).alias("roll_spread"),
        trade_intensity("volume", period=PERIOD).alias("trade_intensity"),
    ]
)

features_df = features_df.drop_nulls(["kyle_lambda", "amihud"])

print("Trade-based features computed:")
features_df.select(["timestamp", "close", "kyle_lambda", "amihud", "roll_spread", "ofi"]).tail(10)

# %% [markdown]
# **解读**：两个指标都是在窗口内对绝对收益除以某种成交量指标后求均值，因此都不带方向；
# 二者的差别完全来自分母。Kyle 比率的分母是*相对于自身滚动均值*的成交量，Amihud 的分母则是美元成交额。
# 把二者都称为“流动性不足”指标，容易让人以为它们会得出相同结论；下方图中的相关系数显示，
# 在这个交易日里这一点成立到什么程度。

# %% [markdown]
# <a id="kyle-lambda-price-impact"></a>
#
# ### Kyle λ（价格冲击）
#
# Kyle λ 越高，表示单位成交量引起的价格变动越大：市场**流动性越差**，交易的价格冲击也越大。
#
# Kyle（1985）将 λ 定义为收益对带符号订单流的回归斜率，也就是一个回归系数：
#
# $$r_t = \lambda \, S_t + \varepsilon_t$$
#
# 当前安装的 `ml4t-engineer` 并不拟合该回归。它默认采用 `method="ratio"`，
# 对窗口内各 bar 的比率求均值，并用成交量自身的滚动均值进行标准化：
#
# $$\lambda_{\text{ratio}} = \text{mean}_{t}\!\left(\frac{|r_t|}{V_t / \bar{V}_t}\right)$$
#
# 阅读下方图表时应看第二个公式，因为图表就是由第二个公式计算得出的。两种方法对“流动性较低”的方向判断一致，
# 但它们并非同一统计量：比率方法使用绝对收益，因此没有正负号；回归斜率则有正负号。

# %%
# 展示 Kyle Lambda
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[f"{FOCUS_STOCK} Price", "Kyle Lambda (Price Impact)"],
    vertical_spacing=0.1,
)

# 样例数据只有一个交易时段，因此这里取该时段的全部 bar，而不是取末尾一段。
n = min(len(features_df), 200)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
        fill="tozeroy",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

fig.update_layout(height=500, title=f"Kyle Lambda - {FOCUS_STOCK}")
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The top panel plots the AAPL close, which drifts "
        "sideways and slightly lower through the early afternoon, then climbs steadily "
        "into the final hour to finish at the high of the window. The bottom panel fills "
        "Kyle lambda, the price impact per unit of volume, in amber above a dashed zero "
        "line. It begins at its highest value on the left and declines through the "
        "session, with a distinct step down shortly after two o'clock, after which it "
        "holds a lower and flatter level to the close."
    ),
)

# %% [markdown]
# <a id="amihud-illiquidity"></a>
#
# ### Amihud 流动性不足指标
#
# Amihud 比率衡量每美元成交额对应的绝对收益。取值越高，流动性越差。
#
# $$\text{Amihud} = \frac{1}{N} \sum_t \frac{|r_t|}{\text{DollarVolume}_t}$$

# %%
# 比较 Amihud 与 Kyle
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Kyle Lambda", "Amihud Illiquidity"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["kyle_lambda"].to_list()[-n:],
        name="Kyle λ",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["amihud"].to_list()[-n:],
        name="Amihud",
    ),
    row=2,
    col=1,
)

fig.update_layout(height=500, title="Liquidity Measures Comparison")
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020, each on its own vertical scale because the two measures "
        "are in different units. The top panel plots Kyle lambda in dark blue, declining "
        "from its highest value on the left through a step down shortly after two "
        "o'clock to a lower, flatter level for the rest of the window. The bottom panel "
        "plots Amihud illiquidity in amber, which runs the other way over the same hours: "
        "it rises from the left to a broad peak in the middle of the window, then falls "
        "through the last hour to finish at its lowest point."
    ),
)


# 两者都要计算，并且要明确指定方法：pl.corr 默认使用 Pearson，衡量数值水平的共同变动；
# “两个指标对哪些 bar 的流动性不足判断是否一致”是排序问题，应使用 Spearman。
def fmt(value: float | None, spec: str = "+.3f", absent: str = "undefined") -> str:
    """格式化可能因样本较短而未定义的统计量。

    如果相关系数或中位数无法计算（例如列为常量、非空行不足 2 行或数据框为空），Polars 会返回 null 而不是报错。
    这些结果会以 None 传入此处；`format` 处理时会抛出 TypeError，导致 notebook 在较小的数据切片上中断，
    而在较大的切片上可以运行。
    """
    return absent if value is None else format(value, spec)


corr_pearson = features_df.select(pl.corr("kyle_lambda", "amihud")).item()
corr_spearman = features_df.select(pl.corr("kyle_lambda", "amihud", method="spearman")).item()
print(f"Kyle lambda vs Amihud, over {len(features_df)} bars of one session:")
print(f"  Pearson  {fmt(corr_pearson)}")
print(f"  Spearman {fmt(corr_spearman)}")

# %% [markdown]
# 本交易日的两个相关系数都是负值，上图对此有直观展示：Kyle lambda 在下午逐渐下降，Amihud 则升至午间峰值后回落。
# 读者有理由认为这两个指标应该一致，但它们却朝相反方向变化。应关注的是符号而非幅度，因为单只股票的一个交易日
# 无法确定其幅度。
#
# 两个分母有一个容易检查的差异：保持收益和价格不变，将所有成交量乘以一个常数会怎样？Kyle 比率将成交量除以
# 自身滚动均值，因此该常数会抵消。Amihud 的分母是以美元计的成交额，因此这个常数会保留下来。下方单元格会执行
# 这一替换，并将两个比率与原始值进行比较。
#
# 应按它实际说明的内容来理解：成交量采用不同计量单位时，两个指标的反应不同。但这一点本身不能解释上方的负相关；
# 负相关来自该交易日内收益、价格和成交量共同变化。稍后本 notebook 的跨股票部分会分解这些变化，解释二者为何不同。

# %%
# 将所有成交量乘以一个常数后重新计算。一个指标保持不变，另一个会改变。
VOLUME_SCALE = 10

_scaled = features_df.with_columns((pl.col("volume") * VOLUME_SCALE).alias("volume")).with_columns(
    [
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_scaled"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud_scaled"),
    ]
)
print(f"with every volume multiplied by {VOLUME_SCALE}, the median ratio to the original:")
print(f"  Kyle lambda {fmt((_scaled['kyle_scaled'] / _scaled['kyle_lambda']).median(), '.3f')}")
print(f"  Amihud      {fmt((_scaled['amihud_scaled'] / _scaled['amihud']).median(), '.3f')}")

# %% [markdown]
# 替换结果显示：Kyle 比率不变，Amihud 则按该常数的倒数变化。两个指标的尺度并不一致，
# 针对其中一个设定的阈值无法说明另一个指标的情况。

# %% [markdown]
# <a id="order-flow-imbalance-ofi"></a>
#
# ## 订单流失衡（OFI）
#
# OFI 衡量一个 bar 内买入与卖出的失衡程度，可作为**净订单流**的代理指标：
#
# $$\text{OFI} = \frac{V_{buy} - V_{sell}}{V_{buy} + V_{sell}}$$
#
# **重要**：如果交易所没有提供买入/卖出标签，我们会用**tick rule**（Lee-Ready）根据价格变化的符号，
# 判断每笔交易是主动买入还是主动卖出。必须在聚合前的**逐笔交易**层面完成分类，这也是
# `aggregate_to_bars` 会在此处分拆 `buy_volume`/`sell_volume` 的原因。若对一个*bar*的单一收盘价应用 tick rule，
# OFI 就会退化为该 bar 自身收益的符号（+/-1），成为同义反复，而不再是流量指标。这正说明 OFI 是需要成交数据的
# **流量特征**，而非基于 bar-OHLCV 的特征，也体现了本章强调的流量与状态之别。

# %%
# 可视化 OFI
ofi_colors = [
    COLORS["positive"] if x > 0 else COLORS["negative"] for x in features_df["ofi"].to_list()[-n:]
]

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Order Flow Imbalance (Tick Rule)"],
    vertical_spacing=0.1,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Close",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=2,
    col=1,
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"], row=2, col=1)

fig.update_layout(height=500, title=f"Order Flow Imbalance - {FOCUS_STOCK}")
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The top panel plots the AAPL close, flat to slightly "
        "lower early and climbing into the final hour. The bottom panel draws order flow "
        "imbalance as one bar per five-minute bar, green above a dashed zero line where "
        "buying dominates and red below it where selling does. The bars change sign "
        "frequently rather than persisting in one direction; the tallest green bar sits "
        "just before two o'clock and the deepest red bar is the first of the window."
    ),
)

# %% [markdown]
# <a id="feature-timing-alpha-vs-feasibility"></a>
#
# ## 特征时点：Alpha 与可行性
#
# **关键区别**：部分微观结构特征是 Alpha 信号，
# 其他特征则是可行性或成本状态变量。
#
# | 特征 | 类别 | 滞后要求 | 用途 |
# |---------|----------|-----------------|----------|
# | **OFI** | Alpha | 至少滞后 1 个 bar | 预测下一 bar 收益 |
# | **Kyle λ** | 可行性 | 可使用同期值 | 估计执行成本 |
# | **Amihud** | 可行性 | 可使用同期值 | 确定仓位规模 |
# | **Trade Intensity** | 背景 | 可使用同期值 | 识别市场状态 |
#
# <a id="alpha-features-must-be-lagged"></a>
#
# ### Alpha 特征必须滞后
#
# 将 OFI 或类似流量特征用作**预测变量**时，必须将其滞后，
# 以避免前视偏差：
#
# ```python
# # 错误：使用同期 OFI 预测同一 bar 收益
# df["signal"] = df["ofi"]  # 前视！
#
# # 正确：使用滞后 OFI
# df["signal"] = df["ofi"].shift(1)  # 预测下一 bar
# ```

# %%
# 对比有泄漏的同期读数与诚实的预测读数。
alpha_df = features_df.with_columns(
    # 将下一 bar 的收益作为预测目标
    pl.col("returns").shift(-1).alias("fwd_return"),
)
alpha_df = alpha_df.drop_nulls(["ofi", "returns", "fwd_return"])

# 同期 OFI 与同期收益：相关性在机械意义上较强，因为买入失衡的 bar 通常也是上涨的 bar；
# 因此将它用作信号等于提前窥见结果。
corr_same = alpha_df.select(pl.corr("ofi", "returns")).item()
# 将同期 OFI 与下一 bar 的收益比较：这才是诚实且可交易的预测信息。
corr_pred = alpha_df.select(pl.corr("ofi", "fwd_return")).item()


def pearson_interval(r: float | None, n: int, z_crit: float = 1.96) -> tuple[float, float] | None:
    """使用 Fisher z 变换计算 Pearson 相关系数的 95% 区间。

    区间无定义时返回 None：例如相关系数无定义，或观察数少于 4；后一种情况下，变换的标准误计算会除以零。
    """
    if r is None or n < 4:
        return None
    z, se = np.arctanh(r), 1.0 / np.sqrt(n - 3)
    return float(np.tanh(z - z_crit * se)), float(np.tanh(z + z_crit * se))


_n = len(alpha_df)
print(f"OFI predictive content (n={_n} bars):")
for _label, _r in (
    ("same-bar OFI vs same-bar return", corr_same),
    ("OFI vs next-bar return", corr_pred),
):
    _interval = pearson_interval(_r, _n)
    if _interval is None:
        print(f"  {_label:<34} {fmt(_r, '+.4f')}   interval undefined on {_n} bars")
        continue
    _lo, _hi = _interval
    _verdict = "excludes zero" if _lo * _hi > 0 else "includes zero"
    print(f"  {_label:<34} {_r:+.4f}   95% interval ({_lo:+.3f}, {_hi:+.3f}), {_verdict}")

# %% [markdown]
# **解读**：同期相关系数是两个相关系数中较大的一个，但不能作为可交易信号。买入失衡的 bar 往往也是价格上涨的 bar，
# 因此同期相关系数很大程度上只是把上涨 bar 的定义重新读了一遍；使用它的策略等于假设 bar 尚未收盘就已经知道结果。
# 两个相关系数之间的差距，就是这里的前视偏差幅度。
#
# 滞后相关系数才是策略可以据此采取行动的量，但这个样本无法证明它与零不同：它的区间包含零，
# 而同期相关系数的区间不包含零。这就是诚实的解读，并不令人失望。本 notebook 展示了特征的构造方式以及偏差的大小，
# 单个交易日就能看出二者。滞后 OFI 是否包含可交易的信息，需要用许多交易日和许多股票来检验；
# 区间较宽时，正确做法是扩大样本，而不是只报告点估计。

# %% [markdown]
# <a id="flow-vs-state-critical-distinction"></a>
#
# ## 流量与状态：关键区别
#
# > **警告：不要混淆流量与状态**
# >
# > 实务中经常把**流量特征**（窗口内发生的事件）
# > 与**状态特征**（某一时点的快照）混为一谈。
#
# | 概念 | 示例 | 正确计算方式 |
# |---------|---------|---------------------|
# | **流量** | 最近 5 分钟的成交 | 统计窗口内的事件数 |
# | **状态** | 当前买卖价差 | 订单簿状态快照 |
# | **流量** | 成交量失衡 | 汇总买入与卖出成交量 |
# | **状态** | 最佳买价处的订单簿深度 | 当前 LOB 档位 |
#
# <a id="order-book-spread-a-state-feature"></a>
#
# ### 订单簿价差：状态特征
#
# 买卖价差是一个**状态**属性，表示当前订单簿最优档位上的价差。
# 不能根据订单**流量**（订单到达）计算它，原因是：
#
# 1. 撤单会移除订单，但不属于订单到达流
# 2. 成交会从订单簿中移除订单
# 3. 订单簿具有记忆性，而流量只捕捉新增订单
#
# **正确方法**：重建完整 LOB 状态，见第 3 章。

# %%
# 演示：根据流量计算的“价差”并非真实价差
print("For LOB state reconstruction, see Chapter 3 notebooks.")
print("This notebook focuses on trade-based features (flow only).")

# %% [markdown]
# <a id="composite-liquidity-score"></a>
#
# ## 复合流动性评分
#
# 先对多个流动性指标进行 Z-score 标准化，再求和，合成为一个评分。
#
# <a id="scope-descriptive-composite-construction-not-a-prediction-signal"></a>
#
# ### 范围：描述性综合指标构造，不是预测信号
#
# 下方的 Z-score 使用每项指标在完整历史数据上的均值和标准差。所得综合评分是对本样本中三种流动性不足指标如何
# 组合的*事后*描述，正好满足下方仪表板的需要。它**不是**无前视偏差的特征：每个 Z-score 的分母都使用了完整历史
# 的均值和方差，包括未来的 bar，因此 `illiquidity_score` 包含其所附着 bar 之后的信息。将它输入回归模型时，
# 部分拟合评分会基于模型当时无法获得的信息。
#
# 无前视偏差的构造方式（扩展窗口百分位数/滚动 Z-score）见
# [`06_robustness_sensitivity.py`](06_robustness_sensitivity.ipynb)：其中使用扩展窗口分位数为状态变量设定阈值，
# 避免泄漏未来值。各案例研究的特征流水线也采用这一做法，在
# `case_studies/*/data/features/` 下的 walk-forward 折内构造生产特征。

# %%
# 对各特征执行 Z-score 标准化；为演示使用全样本
liquidity_features = ["kyle_lambda", "amihud", "roll_spread"]

for feat in liquidity_features:
    mean_val = features_df[feat].mean()
    std_val = features_df[feat].std()
    if std_val is None or std_val == 0:
        std_val = 1.0
    features_df = features_df.with_columns(
        ((pl.col(feat) - mean_val) / std_val).alias(f"{feat}_z")
    )  # 全样本 Z-score；生产环境应使用滚动计算

# 综合非流动性评分
features_df = features_df.with_columns(
    (pl.col("kyle_lambda_z") + pl.col("amihud_z") + pl.col("roll_spread_z")).alias(
        "illiquidity_score"
    )
)

# %%
# 面板可视化
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price", "Illiquidity Score", "Order Flow Imbalance", "Trade Intensity"],
    vertical_spacing=0.05,
)

fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["close"].to_list()[-n:],
        name="Price",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["illiquidity_score"].to_list()[-n:],
        name="Illiquidity",
        fill="tozeroy",
        line=dict(color=COLORS["negative"]),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["ofi"].to_list()[-n:],
        marker_color=ofi_colors,
        name="OFI",
    ),
    row=3,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=features_df["timestamp"].to_list()[-n:],
        y=features_df["trade_intensity"].to_list()[-n:],
        name="Intensity",
        line=dict(color=COLORS["slate"]),
    ),
    row=4,
    col=1,
)
fig.add_hline(y=1.0, line_dash="dash", line_color=COLORS["neutral"], row=4, col=1)

fig.update_layout(height=700, title=f"Microstructure Dashboard - {FOCUS_STOCK}", showlegend=False)
show_plotly_with_alt(
    fig,
    (
        "Four stacked panels sharing a time axis across the afternoon of a single trading "
        "session in January 2020. The first plots the AAPL close, flat to slightly lower "
        "early and climbing into the final hour. The second fills the composite "
        "illiquidity score in red around a zero line: positive through the first part of "
        "the window with a peak near its middle, crossing below zero shortly before half "
        "past two, then drifting down to its most negative value at the close. The third "
        "repeats the order flow imbalance bars, green where buying dominates and red "
        "where selling does. The fourth plots trade intensity against a dashed reference "
        "line at one, close to that line for most of the window apart from a tall spike "
        "in the middle of the afternoon and a rise at the very end."
    ),
)

# %% [markdown]
# <a id="cross-stock-comparison"></a>
#
# ## 跨股票比较
#
# 微观结构特征有助于识别流动性更高、交易成本更低的股票。

# %% [markdown]
# 下方摘要同时列出两种估计量及其构造所依据的数量，因此可以追溯排序由何而来，而不是只给出结论。最后一列是 Amihud
# 自身的逐 bar 比率：先逐个 bar 计算，再汇总得到比率的中位数，而不是中位数之比。这个区别很重要，因为中位数之比
# 会丢失每个收益与其对应美元成交额之间的配对关系，可能导致不同的股票排序。

# %%
# 为全部股票计算特征
all_features = bars.with_columns(
    [
        kyle_lambda("returns", "volume", period=PERIOD).alias("kyle_lambda"),
        amihud_illiquidity("returns", "volume", "close", period=PERIOD).alias("amihud"),
    ]
).drop_nulls(["kyle_lambda", "amihud"])

# 按股票汇总
summary = (
    all_features.group_by("stock")
    .agg(
        [
            pl.col("kyle_lambda").median().alias("kyle_median"),
            pl.col("amihud").median().alias("amihud_median"),
            # 估计量所依据的数量（见本单元下方的说明）。
            pl.col("returns").abs().median().alias("abs_return_median"),
            (pl.col("close") * pl.col("volume")).median().alias("dollar_volume_median"),
            (pl.col("returns").abs() / (pl.col("close") * pl.col("volume")) * 1e6)
            .median()
            .alias("return_per_mm"),
            pl.len().alias("n_bars"),
        ]
    )
    .sort("kyle_median")
)

print("Liquidity Summary by Stock:")
print(summary)

print()
print("orderings, smallest value first:")
for _col, _label in (
    ("kyle_median", "Kyle lambda"),
    ("amihud_median", "Amihud"),
    ("abs_return_median", "median |return| per bar"),
    ("dollar_volume_median", "median dollar volume per bar"),
    ("return_per_mm", "median |return| per million dollars"),
):
    print(f"  {_label:<36} {' < '.join(summary.sort(_col)['stock'].to_list())}")

# %% [markdown]
# **解读**：先比较上方打印出的两种排序，再据此得出结论。在这个交易日，它们的差异并非细微；应查看两份名单，
# 判断差异中有多少来自重新排序，有多少是顺序反转。若读者把其中一种当作*唯一的*流动性排名，并据此确定仓位，
# 就可能按照另一指标给出的相反排名来确定仓位。
#
# 两种指标都没有错；在这个样本中，上方的五种排序说明了分歧来自哪里。将 Kyle 排序与绝对收益中位数比较，
# 将 Amihud 排序与每百万美元成交额对应的绝对收益中位数比较。每种估计量的排序，都对应于这两个原始数量之一。
#
# 分歧来自分母的不同。Kyle 比率将成交量除以其自身滚动均值，典型 bar 上的结果接近 1，因此跨股票比较时，
# 它实际上按典型收益的大小排序。Amihud 的分母是美元成交额，不同股票之间相差很大，因此它按每美元成交额对应的
# 收益排序。因此，收益最大且美元成交额也最大的股票，会在一份名单中落在流动性最差的一端，在另一份名单中落在
# 流动性最好的一端。这种反转是这三个名字在本交易日中的特性，并非必然会发生；一般而言，两种估计量按不同数量排序，
# 上方的排序则能显示具体按哪一种数量排序。
#
# 实务中，“流动性不足”必须对应一项明确的指标；可行性叠加层也必须说明以哪项指标为门槛，以及原因。
# 此外，一个交易日中的三只股票无法解决这些问题：上方排序展示了两种代理指标可能相差多远，
# 并不是对这三只股票流动性的估计。在生产环境中，这些特征会输入控制仓位规模的叠加层
#（参见 `06_robustness_sensitivity`）。

# %% [markdown]
# <a id="summary"></a>
#
# ## 总结
#
# <a id="trade-based-features-ohlcv"></a>
#
# ### 基于交易的特征（OHLCV）
#
# | 特征 | 库函数 | 用途 |
# |---------|------------------|----------|
# | Kyle λ | `kyle_lambda()` | 价格冲击估计 |
# | Amihud | `amihud_illiquidity()` | 流动性不足溢价 |
# | Roll Spread | `roll_spread_estimator()` | 交易成本代理 |
# | OFI | `effective_tick_rule()` + 逐 bar 买入/卖出成交量汇总 | 短期预测 |
# | Trade Intensity | `trade_intensity()` | 交易活跃度状态 |
#
# <a id="critical-distinctions"></a>
#
# ### 关键区别
#
# 1. **Alpha 与可行性**：OFI 属于 Alpha（需滞后！）；Kyle λ 属于可行性指标（可直接使用）
# 2. **流量与状态**：订单到达流 ≠ 订单簿状态；不要根据流量计算“价差”
# 3. **数据要求**：Kyle λ、Amihud 和 Roll 可使用 OHLCV bar；OFI 是需要逐笔交易分类的
#    流量特征（逐笔应用 tick rule，再进行汇总）；真正的 LOB 特征需要订单簿快照
#
# <a id="integration-with-strategy"></a>
#
# ### 与策略整合
#
# - **可行性叠加层**：使用 Kyle λ、Amihud 确定仓位规模并筛除流动性不足的股票
# - **成本估计**：在交易成本模型中使用 Roll 价差估计量
# - **Alpha 信号**：使用滞后的 OFI 和交易强度进行短期限预测
#
# <a id="next-notebooks"></a>
#
# ### 后续 notebook
#
# - `03_structural_cross_instrument_features`：跨资产、carry、期权隐含变量（§8.3）
# - `04_fundamentals_macro_calendar`：基本面、宏观、日历（§8.4）
