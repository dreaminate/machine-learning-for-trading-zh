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
# <a id="backtesting-first-principles-from-returns-to-portfolio-simulation"></a>
#
# # 回测基本原理：从收益率到投资组合模拟
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 使用 Polars 和 NumPy 从基本原理出发构建可审计的投资组合模拟器。在后续 notebook 引入回测框架之前，本实现会明确说明信号时点、下一交易日开盘执行、交易成本、现金约束和基准再平衡。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 使用期初已经可以交易的权重，将某一期投资组合收益写成各资产收益的加权和。
# - 每月根据十只交易所交易基金各自的历史价格进行排名，确保任一日期的排名只使用该日或更早发布的价格。
# - 按下一交易日的开盘价模拟由此产生的交易，对每一美元交易额收取费用，并确保现金余额不为负。
# - 使用同一模拟器运行固定的 60/40 股债组合，确保两者在相同交易日期、价格和费用下进行比较。
# - 根据回测运行前写下的通过/失败标准为回测评分。
#
# <a id="book-reference"></a>
#
# ## 教材参考
# 第 16 章第 16.2 节（协议规范）和第 16.4 节（非机器学习基准）。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - 第 6 章的策略条款说明惯例。
# - 熟悉收益率、波动率、Sharpe 比率和回撤的计算。
#
# 样本中的每个日期都会报告，因此这里没有留出期估计：策略规则从未在此前未见过的数据上评分。对此示例提供约束的是，配置在运行前固定，且不会根据运行结果进行调整。

# %% [markdown]
# <a id="1-setup-and-protocol"></a>
#
# ## 1. 设置与协议
#
# 投资组合由两项信息驱动，每项都在每月最后一个交易日收盘时读取。第一项是各基金自身的价格历史。第二项是 10Y-2Y 美国国债利差，即十年期美国国债收益率减去两年期国债收益率。利差较宽表示长期借款成本高于短期借款成本，这是收益率曲线的常见形态；这里将其视为*风险偏好*状态。利差处于阈值或低于阈值时（包括短期利率高于长期利率的倒挂情形），则视为*规避风险*状态。
#
# 订单在下一交易日开盘时执行。一个交易日的间隔确保回测没有前视偏差：策略不可能赚取信号产生之前就已开始的收益。动量投资组合和基准都在相同日期再平衡。

# %%
"""回测基本原理：使用时点可得的信号，并在下一交易日开盘执行。"""

import hashlib

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from plotly.subplots import make_subplots

from data import load_etfs, load_macro
from utils import ML4T_DATA_PATH
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
START_DATE = "2010-01-01"
END_DATE = "2024-01-01"
LOOKBACK_PERIOD = 126
TOP_N = 3
REGIME_THRESHOLD = 0.005
INITIAL_CASH = 100_000.0
FEES = 0.0005

# %%
ETF_UNIVERSE = {
    "SPY": "US Large Cap Equity",
    "QQQ": "US Tech Equity",
    "IWM": "US Small Cap Equity",
    "EFA": "Developed International Equity",
    "EEM": "Emerging Markets Equity",
    "AGG": "US Aggregate Bonds",
    "TLT": "US Long Treasury",
    "GLD": "Gold",
    "VNQ": "US Real Estate",
    "DBC": "Commodities",
}
ETF_SYMBOLS = list(ETF_UNIVERSE)
DEFENSIVE_MIX = {"AGG": 0.60, "TLT": 0.40}
BENCHMARK_MIX = {"SPY": 0.60, "AGG": 0.40}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置的作用
#
# **回看窗口。**根据每只基金在过去一段日收盘价窗口内的收益率评分，再除以同一窗口内的波动率。窗口必须足够长，使趋势能够与噪声区分；又必须足够短，使评分描述当前状况而非去年的情况。通常以大约半年的交易日作为折中。
#
# **持仓广度。**风险偏好月份持有评分最高的一部分基金，并采用等权配置。持有过多基金会稀释排名所包含的信息；持有过少则会让结果取决于单只基金。十只中选三只，既让组合足够集中以表达排名信息，又能将单只基金暴跌的影响分散到另外两只持仓上。
#
# **市场状态阈值。**阈值设在略高于零的位置，而不是零，因此利差接近于零的平坦曲线会被视为规避风险状态。历史上，平坦曲线往往先于倒挂；若等到利差符号真正改变，组合在此期间仍会持有股票。
#
# **费用。**每买入或卖出一美元都按比例支付费用。该费率模拟了流动性较好的美国上市 ETF 的佣金和约一半买卖价差。
#
# **防御组合与基准组合。**规避风险月份持有综合债券和长期国债。基准是标准 60/40 股债组合，并在相同日期再平衡，使比较只反映筛选规则的影响。

# %%
print("Signal")
print(f"  Lookback window: {LOOKBACK_PERIOD} sessions of daily closes")
print(f"  Held in a risk-on month: {TOP_N} of {len(ETF_SYMBOLS)} funds, equally weighted")
print("Regime")
print(f"  Risk-on while the 10Y-2Y spread exceeds: {REGIME_THRESHOLD:.2%}")
defensive = ", ".join(f"{w:.0%} {s}" for s, w in DEFENSIVE_MIX.items())
benchmark = ", ".join(f"{w:.0%} {s}" for s, w in BENCHMARK_MIX.items())
print(f"  Risk-off allocation: {defensive}")
print("Trading")
print("  Rebalance: last session of each month, filled at the next session's open")
print(f"  Fee per dollar traded: {FEES * 10_000:.0f} basis points")
print(f"  Starting capital: ${INITIAL_CASH:,.0f}")
print("Comparison")
print(f"  Benchmark: {benchmark}, rebalanced on the same dates")
print(f"  Sample: {START_DATE} through {END_DATE}")

# %% [markdown]
# **资产集合的局限。**这组固定资产是当前手工整理的教学集合，并非历史成分名单。十只 ETF 在 2010 年起始日都有有效观测，但选择如今已熟悉且能取得数据的基金会带来选择偏差和幸存者偏差。因此结果描述的是这十只存续基金，不是消除了幸存者偏差的资产集合估计。

# %% [markdown]
# <a id="2-load-and-validate-the-market-panel"></a>
#
# ## 2. 加载并验证市场面板
#
# 标准加载器返回以 `symbol` 和 `timestamp` 为键的长格式 Polars 数据。开盘价用于确定成交价格；收盘价用于确定日终投资组合价值。向前填充只沿用最近一次观测到的报价，完整案例筛选则会删除基金上市前的行。

# %%
etf_long = load_etfs(
    symbols=ETF_SYMBOLS,
    start_date=START_DATE,
    end_date=END_DATE,
)

duplicate_keys = etf_long.group_by(["symbol", "timestamp"]).len().filter(pl.col("len") > 1).height
assert duplicate_keys == 0, f"Found {duplicate_keys} duplicate ETF keys"

# %%
open_wide = etf_long.pivot(on="symbol", index="timestamp", values="open").sort("timestamp")
close_wide = etf_long.pivot(on="symbol", index="timestamp", values="close").sort("timestamp")
available_symbols = [
    symbol for symbol in ETF_SYMBOLS if symbol in open_wide.columns and symbol in close_wide.columns
]
assert available_symbols == ETF_SYMBOLS, "The configured ETF universe is incomplete"

# %%
price_panel = (
    open_wide.select(
        "timestamp",
        *(pl.col(symbol).alias(f"{symbol}_open") for symbol in ETF_SYMBOLS),
    )
    .join(
        close_wide.select(
            "timestamp",
            *(pl.col(symbol).alias(f"{symbol}_close") for symbol in ETF_SYMBOLS),
        ),
        on="timestamp",
        how="inner",
    )
    .with_columns(pl.exclude("timestamp").forward_fill())
    .drop_nulls()
    .sort("timestamp")
)

dates = price_panel["timestamp"].to_list()
open_prices = price_panel.select(f"{symbol}_open" for symbol in ETF_SYMBOLS).to_numpy()
close_prices = price_panel.select(f"{symbol}_close" for symbol in ETF_SYMBOLS).to_numpy()

assert np.isfinite(open_prices).all() and np.isfinite(close_prices).all()
assert (open_prices > 0).all() and (close_prices > 0).all()

print(f"Loaded {len(dates):,} complete daily bars for {len(ETF_SYMBOLS)} symbols")
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# 在计算任何评分之前，先查看这十只基金及加载器为每只基金返回的历史长度。只有当每个候选基金在排名日都有报价时，横截面排名才有意义；因此这里应检查所有基金是否有相同的首个行情日和相同的行情条数：开始时间较晚的基金要么使用比竞争者更短的窗口评分，要么完全被排除在早期排名之外。

# %%
exposures = pl.DataFrame(
    {"symbol": ETF_SYMBOLS, "exposure": [ETF_UNIVERSE[symbol] for symbol in ETF_SYMBOLS]}
)
universe_table = (
    etf_long.group_by("symbol")
    .agg(
        pl.col("timestamp").min().alias("first_bar"),
        pl.col("timestamp").max().alias("last_bar"),
        pl.len().alias("bars"),
    )
    .join(exposures, on="symbol")
    .select("symbol", "exposure", "first_bar", "last_bar", "bars")
    .sort("symbol")
)
universe_table

# %% [markdown]
# <a id="3-align-the-yield-curve-regime-point-in-time"></a>
#
# ## 3. 按时点对齐收益率曲线状态
#
# 两类数据使用不同的日历：ETF 按交易所交易日交易，美国财政部收益率则按美联储自己的时间表发布。*向后时点连接*会为每个 ETF 日期匹配日期不晚于该日期的最近一条收益率观测，而不会匹配之后的数据。由于订单在下一交易日开盘执行，成交时月末收益率数据已经发布。
#
# 这种连接无法解决文件版本时点的问题。本地 FRED 数据提取文件只是一个当前快照：每条序列都使用 FRED *今天*为该日期发布的数值。美国财政部收益率很少修订，修订幅度也很小，因此对这条规则的影响有限，但该文件仍然是用今天的数据回看过去。下方打印的两项信息——快照覆盖到的日期，以及本次运行读取文件的哈希——可用于与之后的运行进行比较。

# %%
macro_df = load_macro(start_date=START_DATE, end_date=END_DATE)
fred_snapshot_path = ML4T_DATA_PATH / "macro" / "fred_macro.parquet"
fred_snapshot_end = pl.read_parquet(fred_snapshot_path, columns=["date"])["date"].max()
fred_snapshot_hash = hashlib.sha256(fred_snapshot_path.read_bytes()).hexdigest()[:12]

print(f"FRED snapshot covers observations through {fred_snapshot_end}")
print(f"FRED snapshot content hash: sha256:{fred_snapshot_hash}")

yield_curve = macro_df.select(
    "timestamp",
    (pl.col("YIELD_CURVE_SLOPE") / 100).alias("slope"),
).drop_nulls()

# %% [markdown]
# 向后时点连接只有一种情况会找不到匹配：ETF 日期当日或之前不存在收益率观测。这只会发生在财政部序列开始之前。一旦序列开始，连接总能匹配到某条记录，因此行数只能回答*序列是否及时开始*，却无法说明它是否持续发布——若美联储某个月没有发布数据，最后一个利差值仍会被沿用，所有行依旧都能填上。
#
# 两者的区别在于每个日期匹配到的观测有多旧。该序列每个工作日都会发布，因此匹配晚一天属于正常情况；数据源正常时，最长也不应延迟超过一个较长的假期周末。容差在此处预先声明，而非从结果中倒推，因此下方打印的数值是一项检查，而不只是一个数字。

# %%
MAX_SLOPE_AGE_DAYS = 4

regime_panel = (
    price_panel.select("timestamp")
    .join_asof(
        yield_curve.sort("timestamp").with_columns(pl.col("timestamp").alias("slope_asof")),
        on="timestamp",
        strategy="backward",
    )
    .drop_nulls()
)
assert regime_panel.height == price_panel.height, (
    "Yield-curve history begins after the ETF panel does"
)

slope_age_days = regime_panel.select(
    (pl.col("timestamp") - pl.col("slope_asof")).dt.total_days()
).to_series()
print(
    f"Yield-curve observation age when read: median {slope_age_days.median():.0f}d, "
    f"max {slope_age_days.max()}d (tolerance {MAX_SLOPE_AGE_DAYS}d)"
)
assert slope_age_days.max() <= MAX_SLOPE_AGE_DAYS, (
    f"Yield curve went {slope_age_days.max()} days without a publication"
)

yield_curve_slope = regime_panel["slope"].to_numpy()
regime = yield_curve_slope > REGIME_THRESHOLD
risk_on_share = float(regime.mean())

print(f"Risk-on days: {regime.sum():,} ({risk_on_share:.1%})")
print(f"Risk-off days: {(~regime).sum():,} ({1 - risk_on_share:.1%})")

# %% [markdown]
# <a id="4-compute-trailing-risk-adjusted-momentum"></a>
#
# ## 4. 计算回看期风险调整动量
#
# 对 ETF $i$，月末评分只使用截至日期 $t$ 的收盘价：
#
# $$
# m_{i,t} = \frac{P_{i,t}/P_{i,t-L}-1}{\operatorname{sd}(r_{i,t-L+1:t})\sqrt{252}},
# \qquad L=126.
# $$
#
# 每个日期都独立形成横截面排名。评分不使用任何全样本统计量。

# %%
close_frame = price_panel.select(
    "timestamp",
    *(pl.col(f"{symbol}_close").alias(symbol) for symbol in ETF_SYMBOLS),
)

daily_returns_frame = close_frame.select(
    "timestamp",
    *((pl.col(symbol) / pl.col(symbol).shift(1) - 1).alias(symbol) for symbol in ETF_SYMBOLS),
)

# %%
momentum_frame = close_frame.select(
    "timestamp",
    *(
        (
            (pl.col(symbol) / pl.col(symbol).shift(LOOKBACK_PERIOD) - 1)
            / (
                (pl.col(symbol) / pl.col(symbol).shift(1) - 1).rolling_std(LOOKBACK_PERIOD)
                * np.sqrt(252)
            )
        ).alias(symbol)
        for symbol in ETF_SYMBOLS
    ),
)
momentum_scores = momentum_frame.select(ETF_SYMBOLS).to_numpy()

first_valid_idx = int(np.flatnonzero(np.isfinite(momentum_scores).sum(axis=1) >= TOP_N)[0])
print(f"First valid momentum date: {dates[first_valid_idx]}")

# %% [markdown]
# 这是样本最后日期的评分，分数最高者位于顶部。蓝色柱表示风险偏好月份将买入的基金。关键在于分数间距，而非排序本身：若最高分聚集在一起，排名就近乎任意；回看窗口稍有变化，就可能改变持有的三只基金。

# %%
latest_scores = pl.DataFrame({"symbol": ETF_SYMBOLS, "momentum_score": momentum_scores[-1]}).sort(
    "momentum_score", descending=True
)
latest_top = latest_scores.head(TOP_N)["symbol"].to_list()

fig = go.Figure(
    go.Bar(
        x=latest_scores["momentum_score"],
        y=latest_scores["symbol"],
        orientation="h",
        marker_color=[
            COLORS["blue"] if symbol in latest_top else COLORS["neutral"]
            for symbol in latest_scores["symbol"]
        ],
    )
)
fig.update_layout(
    title="Trailing risk-adjusted momentum by fund, last session of the sample",
    xaxis_title=f"{LOOKBACK_PERIOD}-session return per unit of annualized volatility",
    yaxis_title="ETF symbol",
    height=430,
    yaxis=dict(autorange="reversed"),
    showlegend=False,
)
fig.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    (
        "Horizontal bar chart of one trailing momentum score per fund, drawn for the last "
        "session of the sample so the ranking the monthly rule acts on is visible directly. "
        f"The score is a fund's return over the trailing {LOOKBACK_PERIOD}-session window "
        "divided by its annualized volatility over that same window, so the axis is return "
        "per unit of risk rather than return. Funds are sorted with the highest score at the "
        "top, the ones the rule would hold are drawn in navy and the rest in grey, and a "
        "dashed vertical line marks zero."
    ),
)

# %% [markdown]
# <a id="5-generate-target-weights-that-were-tradable-when-the-period-began"></a>
#
# ## 5. 生成期初即可交易的目标权重
#
# 信号根据每个月最后一个交易日的收盘价形成，因此只能在下一交易日开盘后执行。将整个权重矩阵向下移动一行来编码这一时序：执行矩阵的第 $k$ 行保存前一交易日收盘时生成的目标权重。第一行采用防御组合，因为第一天还没有历史评分。
#
# 下方检查依据日历，而非权重构造方式。对该样本应用月度规则时，覆盖到的每个月都必须有一次调仓，此外开盘日还应有一次调仓；任何其他计数都表示月份边界识别错误。

# %%
month_end_signal = np.zeros(len(dates), dtype=bool)
for idx in range(len(dates) - 1):
    month_end_signal[idx] = (dates[idx].year, dates[idx].month) != (
        dates[idx + 1].year,
        dates[idx + 1].month,
    )
month_end_signal[-1] = True

defensive_weights = np.zeros(len(ETF_SYMBOLS))
for symbol, weight in DEFENSIVE_MIX.items():
    defensive_weights[ETF_SYMBOLS.index(symbol)] = weight

# %%
signal_weights = np.zeros_like(close_prices)
current_target = defensive_weights.copy()

for idx in range(len(dates)):
    if month_end_signal[idx]:
        current_target = defensive_weights.copy()
        valid = np.flatnonzero(np.isfinite(momentum_scores[idx]))
        if idx >= first_valid_idx and regime[idx] and len(valid) >= TOP_N:
            ordered = valid[np.argsort(momentum_scores[idx, valid])]
            selected = ordered[-TOP_N:]
            current_target = np.zeros(len(ETF_SYMBOLS))
            current_target[selected] = 1 / TOP_N
    signal_weights[idx] = current_target

# %%
execution_weights = np.vstack([defensive_weights, signal_weights[:-1]])
rebalance_at_open = np.r_[True, month_end_signal[:-1]]

calendar_months = {(day.year, day.month) for day in dates}
assert np.allclose(execution_weights.sum(axis=1), 1.0)
assert rebalance_at_open.sum() == len(calendar_months), "one fill per month, plus the first buy"
print(f"Calendar months in the sample: {len(calendar_months)}")
print(f"Next-open rebalances, including the opening purchase: {rebalance_at_open.sum()}")

# %% [markdown]
# <a id="6-read-the-regime-and-the-allocation-it-produced"></a>
#
# ## 6. 解读市场状态及其产生的资产配置
#
# 两个面板共用时间轴，因此可以一起阅读：上方是利差，下方是由其产生的权重。使用热力图表示权重，是因为若将十只基金都画成折线，就需要十种相互竞争的颜色；而读者要判断的是有无持仓的模式，而非具体水平。AGG 和 TLT 行中的深色带表示防御月份；若三只股票行同时出现深色带，则表示动量轮换。上方面板的虚线是阈值，利差低于阈值后，权重应转向债券——是在之后跟随，而不是当日同步切换——因为市场状态在月末读取，产生的权重要到下一交易日才成交。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.35, 0.65],
    subplot_titles=["10Y-2Y Treasury spread", "Target weights, dated to the session they fill on"],
)
fig.add_trace(
    go.Scatter(x=dates, y=yield_curve_slope * 100, line=dict(color=COLORS["blue"])), row=1, col=1
)
fig.add_hline(
    y=REGIME_THRESHOLD * 100, line_dash="dash", line_color=COLORS["neutral"], row=1, col=1
)
fig.add_trace(
    go.Heatmap(
        x=dates,
        y=ETF_SYMBOLS,
        z=execution_weights.T,
        zmin=0,
        zmax=float(execution_weights.max()),
        colorscale=[[0, COLORS["silver"]], [1, COLORS["blue"]]],
        colorbar=dict(title="Weight", tickformat=".0%"),
    ),
    row=2,
    col=1,
)
fig.update_layout(
    title="The 10Y-2Y spread and the target weights it produced",
    height=700,
    showlegend=False,
)
fig.update_yaxes(title_text="Spread (percentage points)", row=1, col=1)
fig.update_yaxes(title_text="ETF symbol", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=1)
show_plotly_with_alt(
    fig,
    (
        "Two stacked panels sharing a date axis. The upper panel is the 10Y-2Y Treasury "
        "spread in percentage points, with a dashed horizontal line at the risk-off "
        "threshold. The lower panel is a heatmap of target weight by fund and date, one row "
        "per fund, dated to the session each weight fills on rather than the session that "
        "produced it. Drawn so the two panels can be read against each other with that shift "
        "already applied: the regime is read at a month end and the weights it produces are "
        "executed at the next open."
    ),
)

# %% [markdown]
# <a id="7-the-fundamental-return-equation"></a>
#
# ## 7. 基本收益方程
#
# 如果权重在第 $t$ 期开始前即可执行，那么投资组合收益就是以下内积：
#
# $$
# R_{p,t} = \sum_{i=1}^{N} w_{i,t}r_{i,t} = \mathbf{w}_t^\top\mathbf{r}_t.
# $$
#
# 由收盘价产生的信号不能直接与同一时段的收盘到收盘收益一起代入此方程。因此下方模拟器会等到下一交易日开盘再执行交易，并在之后每个收盘时为持仓估值。明确这一事件顺序可防止同一根 K 线内的前视偏差。

# %%
toy_weights = np.array([0.60, 0.40])
toy_asset_returns = np.array([0.01, -0.0025])
toy_portfolio_return = float(toy_weights @ toy_asset_returns)
print(f"Toy portfolio return: {toy_portfolio_return:.3%}")

# %% [markdown]
# <a id="8-simulate-next-open-fills-with-a-cash-constraint"></a>
#
# ## 8. 在现金约束下模拟下一交易日开盘成交
#
# 每次按计划再平衡时，模拟器先卖出并扣除费用，再按剩余现金缩放买入量。每日权益按收盘价计值。这一顺序可以避免同时按完整名义金额调仓可能引入的费用融资和现金为负问题。


# %%
def simulate_portfolio(
    opens: np.ndarray,
    closes: np.ndarray,
    target_weights: np.ndarray,
    rebalance_mask: np.ndarray,
    initial_cash: float,
    fee_rate: float,
) -> dict[str, np.ndarray]:
    """模拟仅做多策略的下一交易日开盘再平衡，并按比例收取费用。"""
    n_bars, n_assets = closes.shape
    holdings = np.zeros(n_assets)
    cash = initial_cash
    equity = np.zeros(n_bars)
    cash_path = np.zeros(n_bars)
    for idx in range(n_bars):
        if rebalance_mask[idx]:
            open_values = holdings * opens[idx]
            open_equity = cash + open_values.sum()
            target_values = target_weights[idx] * open_equity
            sells = np.maximum(open_values - target_values, 0.0)
            holdings -= sells / opens[idx]
            cash += sells.sum() * (1 - fee_rate)
            remaining_values = holdings * opens[idx]
            requested_buys = np.maximum(target_values - remaining_values, 0.0)
            required_cash = requested_buys.sum() * (1 + fee_rate)
            buy_scale = min(1.0, cash / required_cash) if required_cash > 0 else 0.0
            executed_buys = requested_buys * buy_scale
            holdings += executed_buys / opens[idx]
            cash -= executed_buys.sum() * (1 + fee_rate)
        if cash < -1e-8:
            raise RuntimeError(f"Cash constraint violated at bar {idx}: {cash}")
        cash = max(cash, 0.0)
        cash_path[idx] = cash
        equity[idx] = cash + float(holdings @ closes[idx])

    return {"equity": equity, "cash": cash_path}


# %% [markdown]
# 动量策略和基准使用相同的初始资金、费用率、数据窗口及月度下一交易日开盘再平衡掩码，只有目标权重规则不同。

# %%
strategy_result = simulate_portfolio(
    open_prices,
    close_prices,
    execution_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEES,
)

benchmark_weights = np.zeros_like(close_prices)
for symbol, weight in BENCHMARK_MIX.items():
    benchmark_weights[:, ETF_SYMBOLS.index(symbol)] = weight
benchmark_result = simulate_portfolio(
    open_prices,
    close_prices,
    benchmark_weights,
    rebalance_at_open,
    INITIAL_CASH,
    FEES,
)

# %%
portfolio_value = strategy_result["equity"]
benchmark_value = benchmark_result["equity"]
portfolio_returns = (
    np.diff(np.r_[INITIAL_CASH, portfolio_value]) / np.r_[INITIAL_CASH, portfolio_value][:-1]
)
benchmark_returns = (
    np.diff(np.r_[INITIAL_CASH, benchmark_value]) / np.r_[INITIAL_CASH, benchmark_value][:-1]
)

assert strategy_result["cash"].min() >= 0
assert benchmark_result["cash"].min() >= 0
print(f"Final momentum value: ${portfolio_value[-1]:,.2f}")
print(f"Final 60/40 value: ${benchmark_value[-1]:,.2f}")
print(f"Minimum cash balance: ${strategy_result['cash'].min():,.2f}")

# %% [markdown]
# <a id="9-compute-one-internally-consistent-metric-set"></a>
#
# ## 9. 计算一套内部一致的指标
#
# Sharpe 和 Sortino 使用均值周期超额收益，并假设年化无风险利率为零，与 `PortfolioAnalysis` 一致。CAGR 作为独立的增长指标，不替代 Sharpe 分子中的收益率。


# %%
def calculate_metrics(returns: np.ndarray, periods_per_year: int = 252) -> dict[str, float]:
    """计算增长、风险和风险调整后的表现指标。"""
    total_return = float(np.prod(1 + returns) - 1)
    annual_return = float((1 + total_return) ** (periods_per_year / len(returns)) - 1)
    annual_vol = float(np.std(returns, ddof=1) * np.sqrt(periods_per_year))
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(np.r_[1.0, cumulative])[1:]
    max_dd = float(np.min(cumulative / running_max - 1))

    return {
        "Total Return (%)": total_return * 100,
        "CAGR (%)": annual_return * 100,
        "Annual Volatility (%)": annual_vol * 100,
        "Sharpe Ratio": float(sharpe_ratio(returns, periods_per_year=periods_per_year)),
        "Sortino Ratio": float(sortino_ratio(returns, periods_per_year=periods_per_year)),
        "Max Drawdown (%)": max_dd * 100,
        "Calmar Ratio": annual_return / abs(max_dd) if max_dd else np.nan,
    }


# %%
strategy_metrics = calculate_metrics(portfolio_returns)
benchmark_metrics = calculate_metrics(benchmark_returns)
comparison = pl.DataFrame(
    [
        {"portfolio": "ETF Momentum", **strategy_metrics},
        {"portfolio": "60/40 Benchmark", **benchmark_metrics},
    ]
)
comparison

# %% [markdown]
# <a id="10-score-the-run-against-criteria-fixed-before-it"></a>
#
# ## 10. 根据运行前固定的标准评分
#
# 策略条款说明是一份简短的书面文件，规定策略必须达到什么目标才值得运行，并在用回测结果评分之前达成一致。先将其写下来，可以防止根据运行结果调整标准。这里列出三项即可：风险调整收益的下限、投资组合相对于自身峰值的最大跌幅，以及样本期收益必须高于 60/40 组合。

# %%
criteria = pl.DataFrame(
    {
        "criterion": ["Sharpe ratio", "Absolute max drawdown", "Total return vs 60/40"],
        "observed": [
            strategy_metrics["Sharpe Ratio"],
            abs(strategy_metrics["Max Drawdown (%)"]) / 100,
            strategy_metrics["Total Return (%)"] / 100,
        ],
        "required": [0.5, 0.25, benchmark_metrics["Total Return (%)"] / 100],
        "passed": [
            strategy_metrics["Sharpe Ratio"] > 0.5,
            abs(strategy_metrics["Max Drawdown (%)"]) < 25,
            strategy_metrics["Total Return (%)"] > benchmark_metrics["Total Return (%)"],
        ],
    }
)
criteria

# %% [markdown]
# 即使策略未能满足自己的部分条款，仍然值得保留为参照；这正是它在本章后续内容中的作用。它的价值在于背后的每项假设都清晰可见：日期、成交、费用和基准。后续策略若声称表现更好，就必须在相同日期通过同一模拟器运行，这种主张才有意义。

# %% [markdown]
# <a id="11-compare-cumulative-performance-and-drawdowns"></a>
#
# ## 11. 比较累计表现与回撤
#
# 初始资金的增长曲线回答最终谁领先；水下曲线则展示终点比较所掩盖的过程风险。

# %%
strategy_cum = portfolio_value / INITIAL_CASH - 1
benchmark_cum = benchmark_value / INITIAL_CASH - 1

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dates,
        y=strategy_cum * 100,
        name="ETF Momentum",
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=benchmark_cum * 100,
        name="60/40 Benchmark",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
fig.update_layout(
    title="Momentum and 60/40 compared under one trading protocol",
    xaxis_title="Date",
    yaxis_title="Cumulative net return (%)",
    height=500,
)
fig.add_hline(y=0, line_dash="dot", line_color=COLORS["neutral"])
show_plotly_with_alt(
    fig,
    (
        "Line chart of cumulative net return for the ETF momentum portfolio in solid navy "
        "against the 60/40 benchmark in dashed grey. Both are measured against the same "
        "starting capital and carry the same per-trade costs, and both begin at the first "
        "session's close rather than at zero, so each point is growth on the capital "
        "committed at the start. Drawn to put the rule's whole path beside the passive "
        "alternative it has to beat."
    ),
)

# %% [markdown]
# 回撤相对于运行过程中的峰值计算，零值位于顶部，亏损位于下方。


# %%
def compute_drawdown(equity: np.ndarray, initial_cash: float) -> np.ndarray:
    """返回相对于投资组合运行峰值的百分比回撤。"""
    running_max = np.maximum.accumulate(np.r_[initial_cash, equity])[1:]
    return equity / running_max - 1


# %%
strategy_dd = compute_drawdown(portfolio_value, INITIAL_CASH)
benchmark_dd = compute_drawdown(benchmark_value, INITIAL_CASH)

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=dates,
        y=strategy_dd * 100,
        name="ETF Momentum",
        fill="tozeroy",
        line=dict(color=COLORS["blue"]),
    )
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=benchmark_dd * 100,
        name="60/40 Benchmark",
        line=dict(color=COLORS["neutral"], dash="dash"),
    )
)
fig.update_layout(
    title="Drawdown of each portfolio from its own running peak",
    xaxis_title="Date",
    yaxis_title="Drawdown from running peak (%)",
    height=420,
)
fig.update_yaxes(range=[min(strategy_dd.min(), benchmark_dd.min()) * 110, 0])
show_plotly_with_alt(
    fig,
    (
        "Underwater chart of each portfolio's drawdown from its own running peak, zero at the "
        "top and losses below, the momentum rule as a filled navy area and the 60/40 "
        "benchmark as a dashed grey line. Each series is measured against its own peak rather "
        "than a shared one, so the question the panel answers is how far below its own "
        "high-water mark each portfolio was on a given date, independently of the other."
    ),
)

# %% [markdown]
# <a id="12-compare-performance-by-contemporaneous-regime"></a>
#
# ## 12. 按同期市场状态比较表现
#
# 这项描述性切片根据当日观测到的收益率曲线状态归类已实现的策略收益，并不声称市场状态导致了收益差异。

# %%
risk_on_returns = portfolio_returns[regime]
risk_off_returns = portfolio_returns[~regime]
regime_metrics = pl.DataFrame(
    {
        "regime": ["Risk-on", "Risk-off"],
        "days": [len(risk_on_returns), len(risk_off_returns)],
        "mean_daily_return_bps": [
            risk_on_returns.mean() * 10_000,
            risk_off_returns.mean() * 10_000,
        ],
        "annualized_volatility_pct": [
            risk_on_returns.std(ddof=1) * np.sqrt(252) * 100,
            risk_off_returns.std(ddof=1) * np.sqrt(252) * 100,
        ],
    }
)
regime_metrics

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    horizontal_spacing=0.18,
    subplot_titles=["Mean net return", "Annualized volatility"],
)
fig.add_trace(
    go.Bar(
        x=regime_metrics["regime"],
        y=regime_metrics["mean_daily_return_bps"],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=regime_metrics["regime"],
        y=regime_metrics["annualized_volatility_pct"],
        marker_color=[COLORS["blue"], COLORS["neutral"]],
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig.update_layout(
    title="Strategy returns and volatility, split by the state of the curve",
    height=420,
)
fig.update_yaxes(title_text="Mean daily return (bps)", row=1, col=1)
fig.update_yaxes(title_text="Annualized volatility (%)", row=1, col=2)
fig.update_xaxes(title_text="Yield-curve regime", row=1, col=1)
fig.update_xaxes(title_text="Yield-curve regime", row=1, col=2)
show_plotly_with_alt(
    fig,
    (
        "Two bar panels splitting the momentum rule's realized daily returns by the state of "
        "the yield curve on the same session. The left panel is mean daily return in basis "
        "points, the right annualized volatility in percent, and the horizontal axis of both "
        "is the curve regime. Drawn as two panels because a regime split asks two separate "
        "questions: whether the state changes what the rule earns, and whether it changes how "
        "much the rule moves."
    ),
)

# %% [markdown]
# <a id="13-reconcile-with-ml4t-diagnostic"></a>
#
# ## 13. 与 `ml4t-diagnostic` 对账
#
# 该库接收相同的日收益率数组和日期。其主要指标 Sharpe、Sortino、CAGR、波动率和回撤应与上表一致，误差不超过显示精度。

# %%
analysis = PortfolioAnalysis(
    returns=portfolio_returns,
    benchmark=benchmark_returns,
    dates=dates,
    periods_per_year=252,
)
diagnostic_metrics = analysis.compute_summary_stats()

assert np.isclose(diagnostic_metrics.sharpe_ratio, strategy_metrics["Sharpe Ratio"])
assert np.isclose(diagnostic_metrics.sortino_ratio, strategy_metrics["Sortino Ratio"])
assert np.isclose(diagnostic_metrics.max_drawdown * 100, strategy_metrics["Max Drawdown (%)"])
print(diagnostic_metrics.summary())

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **事件顺序属于模型，而非实现细节。**产生信号的收盘价与执行成交的开盘价之间存在时间间隔；这是一个建模选择，改变间隔就会改变结果。运行前应明确写下这个间隔，并通过移动整个权重矩阵一行来编码，而不是将其写成循环中的条件，因为后者很容易遗漏。
# 2. **不能做空或借款的模拟器必须明确规定现金不足时如何处理。**一种规则是先卖出、每条交易腿分别收取费用，再按剩余现金缩放买入量。另一种规则是同时将所有仓位调整到目标值，但这会悄悄地用负现金余额为费用融资。
# 3. **基准必须通过同一个模拟器运行。**若用成交和费用计算策略，却用收益率序列计算基准，比较的就是两套协议，而不是两种策略。这里两个组合都在同一日期、以相同价格交易。
# 4. **相信指标之前，先与现有库对账。**Sharpe、Sortino 和回撤都有多种合理的计算约定；手工实现结果若与库相差一个年化因子，通常就是首先要排查的错误。第 13 节中的断言才是检查依据，文字说明本身不能替代验证。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 资产集合中的十只基金是因为目前仍存在而选入的，因此带有选择偏差和幸存者偏差。这里没有估计该规则在按历史时点可投资资产构建的集合上会有何表现。
# - 宏观序列是单一的当前快照，并非按数据发布版本记录的历史面板，因此任何历史日期使用的利差都可能已被修订。
# - 所有日期都会报告结果，没有留出期，因此该样本无法支持关于策略未来表现的结论。
# - 假设所有成交都在开盘价执行，不考虑市场冲击，也不计固定费用之外的滑点；对于较大资金规模，这一假设过于乐观。第 18 章将为这些成交加入成本模型。
#
# **下一步**：`03_single_asset_vectorbt` 和 `04_single_asset_ml4t_backtest` 会在两个引擎中实现同一 RSI 规则，`06_framework_parity` 则会分析两者结果为何不同。固定规则基准的作用见第 16.4 节。
