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
# <a id="constructing-continuous-options-series"></a>
#
# # 构造期权连续序列
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# 说明“恒定期限”期权序列为何会拼接不同合约、在每次换月时产生虚假价格跳变，并污染标签
# 构造。实现两种替代方案：使用同一合约持有期收益构造正确标签，以及将换月日收益置零后
# 重建可回测的盯市连续序列。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在 30 天平值跨式组合序列中检测合约换月，并量化相对于非换月日收益的偏差。
# - 在原始期权链中查找建仓合约的退出价格，计算持有同一合约的收益。
# - 构造适合回测的连续价格序列，并量化换月日收益处理方式对结果的影响。
# - 区分标签构造所需的序列与盯市序列所需的构造方式。
#
# <a id="book-reference"></a>
#
# ## 对应章节
#
# §2.2，“The asset-class market data landscape”中的衍生品部分。期货对应示例见 `06_futures_continuous`；
# 案例研究扩展版见 `case_studies/sp500_options/02_labels`。
#
# <a id="prerequisites"></a>
#
# ## 前置知识与数据
#
# - 通过 `07_sp500_options_eda` 了解期权链结构。
# - 通过 `08_options_greeks_computation` 了解 theta 与时间衰减。
# - `$ML4T_DATA_PATH/sp500_options/` 中已有 AlgoSeek S&P 500 期权 EDA Parquet。

# %%
"""构造期权连续序列：恒定期限合约切换调整。"""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from data import load_sp500_options_eda
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
DEMO_SYMBOL = "AAPL"
DEMO_YEAR = 2019

# 恒定期限选择参数。这些参数决定序列每天持有哪份合约，因此应与其他已声明输入放在一起，而不是写在应用它们的
# 代码旁边。
DTE_WINDOW = (25, 35)
TARGET_DELTA = 0.50
DELTA_TOL = 0.15
MIN_BID = 0.01
MAX_REL_SPREAD = 0.30

# 同一合约收益的持有期，单位为交易日。
HOLDING_PERIOD = 10

# %% [markdown]
# <a id="1-the-constant-maturity-construction"></a>
#
# ## 1. 恒定期限构造
#
# 30 天 ATM straddle 是常见波动率工具：同时买入或卖出剩余期限约 30 天的 ATM call 和 put。
# 构造日频序列时，每天选择最接近 30 DTE 和 50 delta 的“最佳”straddle。
#
# 问题在于，每天都是**独立**选择。只要新的周度或月度期权进入 25 至 35 DTE 窗口，
# 或标的价格变动足以改变 ATM 行权价，合约身份，即行权价与到期日，就会发生变化。

# %% [markdown]
# <a id="loading-the-raw-chains-for-one-symbol"></a>
#
# ### 加载单个标的的原始期权链

# %%
raw = load_sp500_options_eda(
    symbols=[DEMO_SYMBOL],
    start_date=f"{DEMO_YEAR}-01-01",
    end_date=f"{DEMO_YEAR}-12-31",
).rename({"timestamp": "date"})

print(f"Raw {DEMO_SYMBOL} options ({DEMO_YEAR}): {len(raw):,} rows")
print(f"  Dates: {raw['date'].n_unique()}")
print(
    f"  Unique (strike, expiration): {raw.select(pl.struct('strike', 'expiration')).n_unique():,}"
)

# %% [markdown]
# <a id="selecting-a-constant-maturity-straddle"></a>
#
# ### 选择恒定期限跨式组合
#
# 每个交易日选择最接近 30 DTE 的 ATM straddle，复现 `materialize_options.py` 中的逻辑。

# %% [markdown]
# <a id="straddle-selection-logic"></a>
#
# ### 跨式组合选择逻辑
#
# 每个交易日选择最接近 30 DTE 的 ATM straddle。


# %%
def select_constant_maturity_straddle(raw_options: pl.DataFrame) -> pl.DataFrame:
    """选择每日平值跨式组合：看涨期权和看跌期权具有相同的行权价和到期日。

    独立对两条腿排序，再仅按日期连接，并不能得到跨式组合。这样得到的是各自最接近目标的看涨期权和看跌期权；
    如果两者不同，结果就是宽跨式或对角组合，却被当成一个合约定价、跟踪和换月。因此，先按行权价和到期日配对，
    再对组合排序。
    """
    opts = raw_options.with_columns(
        pl.col("delta").abs().alias("abs_delta"),
        ((pl.col("ask") - pl.col("bid")) / pl.col("mid_price").clip(lower_bound=0.01)).alias(
            "rel_spread"
        ),
    )
    filtered = opts.filter(
        pl.col("days_to_maturity").is_between(DTE_WINDOW[0], DTE_WINDOW[1])
        & (pl.col("bid") >= MIN_BID)
        & (pl.col("rel_spread") <= MAX_REL_SPREAD)
        & (pl.col("iv_convergence") == "Converged")
        & pl.col("abs_delta").is_between(TARGET_DELTA - DELTA_TOL, TARGET_DELTA + DELTA_TOL)
    )

    key = ["date", "strike", "expiration"]
    calls = filtered.filter(pl.col("call_put") == "C").select(
        *key,
        "days_to_maturity",
        "underlying_price",
        pl.col("mid_price").alias("call_mid"),
        pl.col("bid").alias("call_bid"),
        pl.col("ask").alias("call_ask"),
        pl.col("delta").alias("call_delta"),
        pl.col("theta").alias("call_theta"),
        pl.col("abs_delta").alias("call_abs_delta"),
    )
    puts = filtered.filter(pl.col("call_put") == "P").select(
        *key,
        pl.col("mid_price").alias("put_mid"),
        pl.col("bid").alias("put_bid"),
        pl.col("ask").alias("put_ask"),
        pl.col("delta").alias("put_delta"),
        pl.col("theta").alias("put_theta"),
    )

    # 在完整键上执行内连接才能得到跨式组合：只有看涨和看跌两条腿都存在报价并通过各自筛选时，该行权价和到期日
    # 才会保留。
    pairs = calls.join(puts, on=key, how="inner").with_columns(
        (pl.col("call_mid") + pl.col("put_mid")).alias("instr_mid"),
        (pl.col("call_theta") + pl.col("put_theta")).alias("instr_theta"),
        (pl.col("call_delta") + pl.col("put_delta")).alias("instr_delta"),
        (pl.col("call_abs_delta") - TARGET_DELTA).abs().alias("_delta_gap"),
        (pl.col("days_to_maturity") - sum(DTE_WINDOW) / 2).abs().alias("_dte_gap"),
    )

    return (
        pairs.sort(["date", "_delta_gap", "_dte_gap", "strike"])
        .group_by("date")
        .first()
        .drop(["_delta_gap", "_dte_gap"])
        .sort("date")
    )


# %%
cm_straddles = select_constant_maturity_straddle(raw)
print(f"Constant-maturity straddle series: {len(cm_straddles)} days")
print(f"  Date range: {cm_straddles['date'].min()} to {cm_straddles['date'].max()}")
cm_straddles.select(["date", "strike", "expiration", "days_to_maturity", "instr_mid"]).head(10)

# %% [markdown]
# <a id="2-the-roll-problem"></a>
#
# ## 2. 合约切换问题
#
# 底层期权合约多久变化一次？

# %%
cm_straddles = cm_straddles.with_columns(
    pl.col("expiration").shift(1).alias("prev_exp"),
    pl.col("strike").shift(1).alias("prev_strike"),
    pl.col("instr_mid").shift(1).alias("prev_mid"),
)

cm_straddles = cm_straddles.with_columns(
    (pl.col("expiration") != pl.col("prev_exp")).fill_null(False).alias("expiry_moved"),
    (pl.col("strike") != pl.col("prev_strike")).fill_null(False).alias("strike_moved"),
    ((pl.col("instr_mid") - pl.col("prev_mid")) / pl.col("prev_mid")).alias("daily_return"),
).with_columns(
    (pl.col("expiry_moved") | pl.col("strike_moved")).alias("is_roll"),
    pl.when(pl.col("expiry_moved"))
    .then(pl.lit("expiry changed"))
    .when(pl.col("strike_moved"))
    .then(pl.lit("strike moved, same expiry"))
    .otherwise(pl.lit("same contract"))
    .alias("change_kind"),
)

n_rolls = cm_straddles.filter(pl.col("is_roll")).height
n_total = len(cm_straddles) - 1
print(f"Contract changes: {n_rolls} out of {n_total} days ({n_rolls / n_total:.0%})")

# %% [markdown]
# <a id="roll-days-against-non-roll-days"></a>
#
# ### 比较换月日与非换月日
#
# 如果恒定期限序列代表一个真实工具，那么合约变化日与未变化日的收益特征应当相近。实际情况并非如此。
#
# **但“合约发生变化”包含两种不同事件。** 由于现货价格变动，使相邻行权价更接近平值，选择结果可能会在同一到期日
# 内切换到另一行权价；也可能因为新挂牌合约进入期限窗口而切换到另一个到期日。只有第二种情况会重置时间价值，
# 因此只有它会造成虚假跳变。若将两者合为一类，就会把大效应和小效应平均，得到一个两者都无法描述的中间结果。

# %%
by_change = (
    cm_straddles.drop_nulls("daily_return")
    .group_by("change_kind")
    .agg(
        pl.len().alias("days"),
        pl.col("daily_return").mean().alias("mean_return"),
        pl.col("daily_return").median().alias("median_return"),
        (pl.col("daily_return") > 0).mean().alias("pct_positive"),
    )
    .sort("mean_return", descending=True)
)
print("Daily return by what changed in the selection:")
print(by_change)

roll_rets = cm_straddles.filter(pl.col("is_roll"))["daily_return"].drop_nulls()
nonroll_rets = cm_straddles.filter(~pl.col("is_roll"))["daily_return"].drop_nulls()

roll_summary = pl.DataFrame(
    {
        "metric": ["count", "mean_return", "median_return", "pct_positive"],
        "roll_days": [
            float(roll_rets.len()),
            roll_rets.mean(),
            roll_rets.median(),
            (roll_rets > 0).mean(),
        ],
        "non_roll_days": [
            float(nonroll_rets.len()),
            nonroll_rets.mean(),
            nonroll_rets.median(),
            (nonroll_rets > 0).mean(),
        ],
    }
)
roll_summary = roll_summary.with_columns(
    (pl.col("roll_days") - pl.col("non_roll_days")).alias("difference"),
)
roll_summary

# %% [markdown]
# 分组结果显示，只有三组中的一组为正。到期日变化组的平均收益显著为正；仅行权价变化组和合约未变化组的收益则
# 接近且均为负，体现了通常的时间衰减。
#
# 到期日变化组的结果符合机制预测。切换到更晚到期的合约，会补回时间衰减已经损失的价值；序列却将这部分差值记录
# 为一笔并没有任何实际持仓赚到的收益。
#
# 行权价变化组的结果容易诱发错误结论。在同一到期日切换到相邻行权价，相当于将一份合约换成相似合约，并不会重置
# 时间价值；因此，该组均值自然接近合约未变化日的均值。但这只是两个平均值之间的比较，并不能说明逐日表现——而
# 收益序列正是逐日使用的。第 5 节会在取得实际持有合约价格后直接检验逐日情况，结果并非本表所暗示的情况。
#
# 将所有变化合并为一个“换月日”均值，会把一个较大的正向效应与两个难以区分的负向效应混在一起，得到的数值无法
# 描述其中任何一种情况。
#
# 本表并未证明行权价变化无害。两个分组均值可以相近，但背后的单日结果可能在两个方向上都出错。重要的是逐日差值：
# 序列记录的收益与实际持有合约本可获得的收益之间的差距。计算该差距需要实际持有合约的价格；第 5 节会恢复该
# 价格，并逐日进行比较。
#
# 期货中与此类似的是换月收益；两者起初只是程度不同，随后便演变为性质上的不同。季度期货每年换月四次，只产生
# 少量调整；而该期权序列在大多数日期都会重新选择合约，因此虚假部分不是对基本正常收益序列的偶发修正，而是该
# 序列的重要组成部分。
#
# **关于正负号的说明，因为下文所有内容都取决于此。** 本 Notebook 中的每个收益都是*工具本身*的收益：今日价格
# 除以昨日价格，再减 1。正值表示跨式组合价格上涨。
#
# 这是多头口径，本 Notebook 中所有序列都统一采用该口径，因为各节中的价格序列和收益应保持相同含义。本 Notebook
# 为后续卖出跨式组合的案例研究提供数据，而非买入跨式组合。对于固定持仓数量，卖方在*单个*周期内、扣除成本前的
# 盈亏是下方打印的多头收益的相反数。
#
# 这一关系不能直接延伸到累计收益，而且差异并不小。逐周期收益取反后再复利，与先复利再取反是不同序列：多头收益
# 先为 $+10\%$ 再为 $-10\%$，复利结果是 $-1\%$，逐周期取反后复利也得到 $-1\%$。但累计空头收益只有在明确
# 持仓规模后才有定义——整个周期固定数量，还是每天按权益重设数量。因此，本 Notebook 打印多头序列，并在需要空头
# 结果时说明所采用的口径。

# %% [markdown]
# <a id="the-sawtooth"></a>
#
# ### 锯齿形变化

# %%
dates = cm_straddles["date"].to_list()
prices = cm_straddles["instr_mid"].to_list()
dtes = cm_straddles["days_to_maturity"].to_list()
rolls = cm_straddles["is_roll"].to_list()

roll_dates = [d for d, r in zip(dates, rolls, strict=False) if r]
roll_prices = [p for p, r in zip(prices, rolls, strict=False) if r]
nonroll_dates = [d for d, r in zip(dates, rolls, strict=False) if not r]
nonroll_prices = [p for p, r in zip(prices, rolls, strict=False) if not r]

# %% [markdown]
# 两个面板在同一个单元中构建，以免内嵌绘图后端在图表尚未完成时刷新，导致半成品出现在完整图表上方。

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        f"{DEMO_SYMBOL} constant-maturity straddle mid",
        "Days to expiration",
    ],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=nonroll_dates,
        y=nonroll_prices,
        mode="markers",
        name="Same contract",
        marker=dict(size=4, color=COLORS["blue"]),
        opacity=0.7,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=roll_dates,
        y=roll_prices,
        mode="markers",
        name="Contract switch",
        marker=dict(size=6, color=COLORS["negative"], symbol="diamond"),
        opacity=0.9,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=prices,
        mode="lines",
        name="Price",
        line=dict(width=1, color=COLORS["neutral"]),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=dates,
        y=dtes,
        mode="lines+markers",
        name="DTE",
        marker=dict(size=3, color=COLORS["positive"]),
        line=dict(width=1),
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
fig.update_yaxes(title_text="DTE", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_layout(height=600, legend=dict(x=0.01, y=0.99))
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis across the year. The upper panel plots the daily mid price of the selected straddle as a line with the points marked, distinguishing days when the contract stayed the same from days when it switched; the trace is a dense jagged band with no smooth trend, and almost every point is marked as a contract switch rather than a continuation. The lower panel plots days to expiration, which zigzags rapidly and continuously between the two edges of a narrow band, with no sustained run in either direction.",
)

# %% [markdown]
# %% [markdown]
# 下方的持有时长直接根据合约身份计算。若改为编码“未变化”标记的连续区间，就会漏掉每份合约的首次观测——例如
# 合约身份序列 A、B、B、B 只有两个“未变化”标记，但 B 实际持有了三天——使每个持有期都恰好少算一天。

# %%
_dte = cm_straddles["days_to_maturity"]
_delta_dte = (_dte - _dte.shift(1)).drop_nulls()
_held_runs = (
    cm_straddles.select("strike", "expiration")
    .with_columns(
        (
            (pl.col("strike") != pl.col("strike").shift(1))
            | (pl.col("expiration") != pl.col("expiration").shift(1))
        )
        .fill_null(True)
        .cum_sum()
        .alias("spell")
    )
    .group_by("spell")
    .agg(pl.len().alias("days"))
)
print(f"Days to expiration stays within {_dte.min()} and {_dte.max()} all year")
print(f"  it falls on {(_delta_dte < 0).sum()} days and rises on {(_delta_dte > 0).sum()}")
print(f"  longest stretch holding one contract: {_held_runs['days'].max()} days")
print(f"  mean stretch: {_held_runs['days'].mean():.2f} days")

# %% [markdown]
# 锯齿的齿距远小于人们通常描述的情形。剩余到期天数从未走完整个筛选窗口后再重置：单份合约的最长持有期也只有
# 几天，平均不到两天。因此，面板展示的是在窄幅区间内快速锯齿式变化，而非缓慢衰减并偶尔跳变。
#
# 整体方向仍主要向下，体现了时间衰减；向上的阶梯则来自上文识别出的到期日变化。但变化尺度会影响后续分析。一个
# 每隔几天就重置的序列，并非只有少数坏日受到污染的真实工具序列；污染覆盖了大多数观测，对这些日期进行任何调整
# 都会触及样本的大部分数据。

# %% [markdown]
# <a id="3-same-contract-holding-returns"></a>
#
# ## 3. 同一合约持有期收益
#
# Straddle 交易的正确收益计算应为：在 $t$ 日按中间价进入特定合约，在 $t+h$ 日按中间价
# 退出**同一合约**。因此，需要在 $h$ 日后的原始期权链中查询该合约。
#
# $$r_{same} = \frac{P_{exit}^{mid}(K, T) - P_{entry}^{mid}(K, T)}{P_{entry}^{mid}(K, T)}$$
#
# 其中 $(K, T)$ 标识具体的行权价和到期日。

# %% [markdown]
# <a id="an-exit-price-lookup-from-the-raw-chain"></a>
#
# ### 从原始期权链查询退出价格


# %%
def build_exit_lookup(raw_options: pl.DataFrame) -> pl.DataFrame:
    """构造 `(date, strike, expiration, call_put) → mid_price` 查询表。

    用于查询入场 h 个交易日后同一合约的退出价格。
    """
    return raw_options.filter(
        pl.col("bid") >= MIN_BID,
        pl.col("iv_convergence") == "Converged",
    ).select(
        [
            "date",
            "strike",
            "expiration",
            "call_put",
            "mid_price",
            "bid",
            "ask",
            "delta",
            "theta",
            "days_to_maturity",
        ]
    )


# %%
# 根据原始期权链构造查询表
lookup = build_exit_lookup(raw)
print(f"Exit price lookup: {len(lookup):,} rows")
print(
    f"  Unique contracts: {lookup.select(pl.struct('strike', 'expiration', 'call_put')).n_unique():,}"
)

# %% [markdown]
# <a id="computing-same-contract-returns"></a>
#
# ### 计算同一合约收益
#
# 对每日选中的恒定期限跨式组合，在原始期权链中查找 $h$ 个交易日后同一合约的价格。

# %%
# 取得按日期排序的交易日历
trading_dates = cm_straddles["date"].unique().sort().to_list()
date_to_idx = {d: i for i, d in enumerate(trading_dates)}


def get_exit_date(entry_date, h: int, cal: list):
    """取得 `entry_date` 后第 h 个交易日。"""
    idx = date_to_idx.get(entry_date)
    if idx is None or idx + h >= len(cal):
        return None
    return cal[idx + h]


# 构造入场与退出配对
entries = cm_straddles.select(
    [
        "date",
        "strike",
        "expiration",
        "instr_mid",
        "call_mid",
        "put_mid",
        "instr_delta",
        "is_roll",
    ]
).rename({"date": "entry_date", "instr_mid": "entry_mid"})

# 添加退出日期
exit_dates = [
    get_exit_date(d, HOLDING_PERIOD, trading_dates) for d in entries["entry_date"].to_list()
]
entries = entries.with_columns(pl.Series("exit_date", exit_dates).cast(pl.Date))

# 删除退出日期超出样本范围的入场记录
entries = entries.filter(pl.col("exit_date").is_not_null())
print(f"Entry-exit pairs to look up: {len(entries):,}")

# %%
# 查询 call 退出价格
call_exit = lookup.filter(pl.col("call_put") == "C").select(
    [
        pl.col("date").alias("exit_date"),
        "strike",
        "expiration",
        pl.col("mid_price").alias("call_exit_mid"),
    ]
)

# 查询 put 退出价格
put_exit = lookup.filter(pl.col("call_put") == "P").select(
    [
        pl.col("date").alias("exit_date"),
        "strike",
        "expiration",
        pl.col("mid_price").alias("put_exit_mid"),
    ]
)

# 根据相同的 `(strike, expiration)`，把入场合约与退出价格关联
same_contract = entries.join(call_exit, on=["exit_date", "strike", "expiration"], how="left").join(
    put_exit, on=["exit_date", "strike", "expiration"], how="left"
)

# 计算同一 straddle 合约的退出中间价
same_contract = same_contract.with_columns(
    (pl.col("call_exit_mid") + pl.col("put_exit_mid")).alias("exit_mid"),
)

same_contract = same_contract.with_columns(
    ((pl.col("exit_mid") - pl.col("entry_mid")) / pl.col("entry_mid")).alias("same_contract_ret"),
)

# 统计成功查询的比例
found = same_contract.filter(pl.col("exit_mid").is_not_null()).height
print(f"Exit prices found: {found} / {len(same_contract)} ({found / len(same_contract):.1%})")

# %% [markdown]
# <a id="naive-against-same-contract"></a>
#
# ### 比较朴素收益与同一合约收益

# %% [markdown]
# 朴素收益是对恒定期限序列使用 `shift` 得到的收益。为了让比较只反映构造方式，两侧必须覆盖相同窗口：同一合约
# 收益从选择日延伸到 `HOLDING_PERIOD` 个交易日之后，因此朴素收益也必须如此。若像标签平移版本那样晚一天建仓，
# 两条序列的差异就部分来自覆盖日期不同，部分来自换月，比较将无法将两者区分开来。

# %%
naive_rets = cm_straddles.with_columns(
    pl.col("instr_mid").shift(-HOLDING_PERIOD).alias("naive_exit"),
).with_columns(
    ((pl.col("naive_exit") - pl.col("instr_mid")) / pl.col("instr_mid")).alias("naive_ret"),
)

# 对齐两组收益以便比较
comparison = (
    same_contract.filter(pl.col("same_contract_ret").is_not_null())
    .select(["entry_date", "same_contract_ret"])
    .join(
        naive_rets.select([pl.col("date").alias("entry_date"), "naive_ret"]).drop_nulls(),
        on="entry_date",
        how="inner",
    )
)

print(f"Paired observations: {len(comparison):,}")

naive_vs_same = pl.DataFrame(
    {
        "metric": ["mean_return", "std", "median_return", "pct_positive"],
        "naive_chained": [
            comparison["naive_ret"].mean(),
            comparison["naive_ret"].std(),
            comparison["naive_ret"].median(),
            (comparison["naive_ret"] > 0).mean(),
        ],
        "same_contract": [
            comparison["same_contract_ret"].mean(),
            comparison["same_contract_ret"].std(),
            comparison["same_contract_ret"].median(),
            (comparison["same_contract_ret"] > 0).mean(),
        ],
    }
)
corr = comparison.select(pl.corr("naive_ret", "same_contract_ret").alias("correlation")).item()
print(f"Correlation(naive, same-contract) = {corr:.3f}")
naive_vs_same

# %% [markdown]
# 应关注的是相关系数，而它很低。相关系数平方表示朴素序列与实际交易本可获得的收益之间共有的方差比例；该比例
# 很小，说明朴素序列的大部分波动并非来自真实交易。
#
# 两者使用相同日期、相同工具和相同持有期计算。唯一差别在于：一个跟踪建仓时选择的合约，另一个则沿途跟随选择
# 规则挑选的任何合约。根据后者构造的标签，大部分记录的是选择规则本身。

# %%
# 散点图：直接拼接收益与同一合约收益
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=comparison["naive_ret"].to_list(),
        y=comparison["same_contract_ret"].to_list(),
        mode="markers",
        marker=dict(size=3, color=COLORS["blue"], opacity=0.4),
        name="Returns",
    )
)
fig.add_trace(
    go.Scatter(
        x=[-0.5, 0.5],
        y=[-0.5, 0.5],
        mode="lines",
        line=dict(dash="dash", color=COLORS["neutral"]),
        name="45° line",
    )
)
fig.update_layout(
    title=f"{DEMO_SYMBOL}: same-contract against naive chained returns",
    xaxis_title="Naive (chained constant-maturity)",
    yaxis_title="Same-contract holding return",
    width=600,
    height=500,
)
show_plotly_with_alt(
    fig,
    "A scatter of the same-contract holding return against the naive chained return over the same days, with a dashed forty-five degree line. The cloud is broad and only loosely oriented along that line.",
)

# %% [markdown]
# <a id="4-building-a-continuous-series-for-backtesting"></a>
#
# ## 4. 构造用于回测的连续序列
#
# 回测需要一个日收益代表实际盈亏、且换月时没有虚假跳变的价格序列。期货按季度换月，适合采用 Panama 复权；跨式
# 组合大多数交易日都会重新选择合约，因此必须基于收益进行调整：
#
# 1. 非换月日的日收益就是所持合约自身的价格变动。这一点没有争议。
# 2. 换月日看似合理的做法是将收益设为零，理由是换月属于交易，而不是收益。
# 3. 根据所选收益重建价格：$P_{adj,t} = P_0 \prod (1 + r_i)$。
#
# **第 2 步是错误的，本节会量化其错误程度。** 换月日仍然持有一个仓位：从昨日收盘到今日持有的是昨日的合约。该
# 合约随市场变化，这段变动就是真实盈亏。将其收益设为零，不仅消除了虚假跳变，也删除了当日真实收益。
#
# 换月日正确的收益是*实际持有合约*的收益：使用昨日的行权价和到期日，分别按昨日和今日价格计算。第 3 节已经
# 构建了原始期权链查询表，因此只需查表即可得到该收益。
#
# 下方会同时计算两种做法并报告差异。换月成本，即实际切换时支付的买卖价差，是另一个问题；第 18 章会将其作为
# 交易成本建模。


# %%
def held_contract_returns(cm_series: pl.DataFrame, raw_options: pl.DataFrame) -> pl.DataFrame:
    """返回每天进入该日时实际持有合约的价格变动。

    非换月日的合约与序列当前显示的合约相同。换月日则使用昨日的行权价和到期日，并从原始期权链获取该合约今日的
    收盘价格。
    """
    previous = cm_series.select(
        "date",
        pl.col("date").shift(1).alias("prev_date"),
        pl.col("strike").shift(1).alias("prev_strike"),
        pl.col("expiration").shift(1).alias("prev_expiration"),
        pl.col("instr_mid").shift(1).alias("prev_mid"),
    ).drop_nulls("prev_date")

    calls = raw_options.filter(pl.col("call_put") == "C").select(
        "date", "strike", "expiration", pl.col("mid_price").alias("call_now")
    )
    puts = raw_options.filter(pl.col("call_put") == "P").select(
        "date", "strike", "expiration", pl.col("mid_price").alias("put_now")
    )

    return (
        previous.join(
            calls,
            left_on=["date", "prev_strike", "prev_expiration"],
            right_on=["date", "strike", "expiration"],
            how="left",
        )
        .join(
            puts,
            left_on=["date", "prev_strike", "prev_expiration"],
            right_on=["date", "strike", "expiration"],
            how="left",
        )
        .with_columns(
            ((pl.col("call_now") + pl.col("put_now")) / pl.col("prev_mid") - 1).alias("held_ret")
        )
        .select("date", "held_ret")
    )


def build_continuous_straddle_series(cm_series: pl.DataFrame, held: pl.DataFrame) -> pl.DataFrame:
    """用两种方式重建跨式组合价格序列，以比较换月日处理选择。

    ``zeroed_daily_ret`` 将换月日收益设为零。``held_daily_ret`` 使用进入换月日时实际持有合约的收益。两者在
    所有非换月日都相同。
    """
    df = cm_series.join(held, on="date", how="left").with_columns(
        (pl.col("instr_mid") / pl.col("instr_mid").shift(1) - 1).alias("raw_daily_ret"),
    )

    df = df.with_columns(
        pl.when(pl.col("is_roll"))
        .then(0.0)
        .otherwise(pl.col("raw_daily_ret"))
        .alias("zeroed_daily_ret"),
        pl.when(pl.col("is_roll"))
        .then(pl.col("held_ret"))
        .otherwise(pl.col("raw_daily_ret"))
        .alias("held_daily_ret"),
    )

    start_price = cm_series["instr_mid"][0]
    for source, target in [
        ("zeroed_daily_ret", "price_zeroed"),
        ("held_daily_ret", "price_held"),
    ]:
        prices = [start_price]
        for r in df[source].fill_null(0.0).to_list()[1:]:
            prices.append(prices[-1] * (1.0 + r))
        df = df.with_columns(pl.Series(target, prices))

    return df


# %%
held = held_contract_returns(cm_straddles, raw)
adjusted = build_continuous_straddle_series(cm_straddles, held)

adj_roll = adjusted.filter(pl.col("is_roll"))
_found = adj_roll["held_ret"].drop_nulls().len()
print(f"Roll days: {adj_roll.height} of {adjusted.height}")
print(f"  held contract found in the raw chain on {_found} of them")
print(
    f"  phantom return the raw series shows on those days: {adj_roll['raw_daily_ret'].mean():+.4f}"
)
print(f"  return the held contract actually earned:          {adj_roll['held_ret'].mean():+.4f}")

# %% [markdown]
# 每个换月日都能从数据中恢复实际持有的合约，因此没有理由丢弃这些日期。被丢弃的收益也不是围绕零波动的噪声：
# 平均而言，进入换月日时持有的仓位是盈利的，因此将这些日期收益设为零不是消除偏差，而是引入偏差。
#
# 这里也可以回答第 2 节留下的问题。按变化类型拆分换月日后，仅行权价变化日的均值接近合约未变化日；这只说明
# 两组均值相近，不能推出更多结论。构造误差是逐日计算的量——序列记录的收益减去实际持有合约本可获得的收益——
# 单日误差可能很大，但平均后可能很小。

# %%
_error_by_kind = (
    adjusted.filter(pl.col("is_roll"))
    .drop_nulls("held_ret")
    .with_columns((pl.col("raw_daily_ret") - pl.col("held_ret")).alias("construction_error"))
    .group_by("change_kind")
    .agg(
        pl.len().alias("days"),
        pl.col("construction_error").mean().alias("mean_error"),
        pl.col("construction_error").abs().mean().alias("mean_abs_error"),
        pl.col("construction_error").abs().max().alias("worst_abs_error"),
    )
    .sort("mean_abs_error", descending=True)
)
print("Per-day construction error, raw series minus the contract actually held:")
print(_error_by_kind)

# %% [markdown]
# 仅行权价变化日并不干净，其平均误差达到几个百分点。误差定义为原始序列减去实际持仓收益，因此正负号说明了
# 各组平均偏差的方向：到期日变化组为正，表示原始序列记录的收益高于实际持仓收益；仅行权价变化组为负，表示其
# 记录的收益较低。两种偏差方向相反，而且都不小。
#
# 两组的平均绝对误差都大于平均误差的绝对值，这说明并非组内每一天都朝同一方向偏差——平均值是正负误差相抵后的
# 结果；而每组中最差的单日误差达到数十个百分点。即使平均偏差看起来不大，生成某个标签的那一天仍可能有很大偏差。
#
# 因此，第 2 节中的两组均值相近，并不能说明序列在这些日期是正确的。行权价变化日记录的收益部分属于无人持有的
# 合约；该组均值与合约未变化组均值相近，只是聚合后的巧合。比较某个量的平均值无法证明该量在每个案例中都正确；
# 只有逐案例比较才能验证，而这里的逐日比较并未通过。

# %%
_zeroed_total = (1 + adjusted["zeroed_daily_ret"].fill_null(0.0)).product() - 1
_held_total = (1 + adjusted["held_daily_ret"].fill_null(0.0)).product() - 1
_short_held_total = (1 - adjusted["held_daily_ret"].fill_null(0.0)).product() - 1
print(f"Cumulative return of holding the straddle long over {DEMO_YEAR}:")
print(f"  zeroing roll-day returns:         {_zeroed_total:+.1%}")
print(f"  using the held contract's return: {_held_total:+.1%}")
print(f"  the two series differ by:         {_held_total - _zeroed_total:+.1%}")
print(f"Same contracts, same days, held over {DEMO_YEAR}, sold rather than bought:")
print(f"  short series, notional reset against equity each day: {_short_held_total:+.1%}")
print(f"  what negating the long cumulative return would say:  {-_held_total:+.1%}")

# %% [markdown]
# 此处的空头结果通过将每日实际持仓收益取反，并在同一年内复利得到。这对应每天根据权益重设名义持仓的策略盈亏；
# 必须明确说明这一口径，因为它决定了结果。
#
# 在*这一*口径下，空头收益并不是多头收益的相反数；打印出的两个数值显示了差异有多大：两者在全年都亏损，因此
# 取反会连方向都弄错，而不只是幅度有差异。两个序列每天都按各自权益重设敞口，分别再平衡的两条路径不会保持镜像关系。
#
# 采用另一种口径会得到不同答案，其中一种会恰好得到相反数：每天持有相同合约的反向数量且从不再平衡，在扣除成本前
# 会产生相反的美元盈亏；以相同初始资金计算，空头收益就是多头收益的相反数。这里的教训不是说收益取反在任何情况下
# 都错误，而是说在明确持仓规模之前，累计空头收益并没有定义。将复利后的多头收益取反，暗中假设了一种与上方序列
# 不同的持仓规模规则。
#
# 在同一年里，两种换月口径的累计收益相差数十个百分点，尽管它们使用相同合约、相同日期和相同价格。两者唯一的
# 差别是换月日的处理方式。对于明确用于回测的序列，这会让同一策略得到实质上不同的答案。
#
# 将换月日收益设为零看起来更保守，却并不更安全。由于样本中大多数日期都会更换合约，这种做法会删除大部分样本中
# 的真实收益；被删除的收益平均值也不为零。因此，这不是可以相互抵消的噪声，而是在大多数观测中重复进行单方向扣减。
# 在这里，这会让工具的表现看起来比实际更差。
#
# 这种错误的一般形式值得指出，因为它并非跨式组合独有。换月日同时包含两个事实——工具发生了变化，市场也发生了
# 变动——而压低这一天收益的调整会同时抹去两者。期货采用这种粗略做法问题不大，因为季度换月一年只有四天；这里
# 的换月日却占了大多数。

# %%
# 可视化原始与调整后的价格序列
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Constant-maturity straddle mid",
        "Reconstructed continuous price, two roll conventions",
    ],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["instr_mid"].to_list(),
        mode="lines",
        name="Raw",
        line=dict(color=COLORS["negative"], width=1.5),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["price_zeroed"].to_list(),
        mode="lines",
        name="Roll days zeroed",
        line=dict(color=COLORS["amber"], width=1.5, dash="dot"),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["price_held"].to_list(),
        mode="lines",
        name="Held contract's return",
        line=dict(color=COLORS["blue"], width=1.5),
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
fig.update_yaxes(title_text="Reconstructed price ($)", row=2, col=1)
fig.update_layout(
    height=560,
    title=f"{DEMO_SYMBOL} straddle: selected price and two reconstructions",
    legend=dict(orientation="h", yanchor="bottom", y=-0.16, x=0),
)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing a date axis. The upper panel shows the selected straddle's mid price with its repeated sawtooth. The lower panel shows two reconstructed price series that start together and separate steadily through the year, the roll-zeroed one falling further than the one built from the held contract's returns, with the gap widening throughout.",
)

# %% [markdown]
# 两种重建序列都消除了锯齿形变化，这正是调整的目的；但由于它们在大多数日期处理不同，全年两条曲线逐渐分开。
# 收益置零序列位于下方，且差距单调扩大：每个换月日都会再删除一笔收益。
#
# 应使用实际持有合约序列进行回测。换月成本，即切换合约时实际跨越买卖价差产生的费用，是另一项扣减，应在第 18 章
# 作为交易成本处理，而不应包含在价格序列中。
#
# 对于**标签**，这两种重建方式都不合适。标签应表示某笔实际可执行并持有的交易收益，即第 3 节计算的同一合约收益。

# %% [markdown]
# <a id="5-summary-three-approaches-compared"></a>
#
# ## 5. 方法比较
#
# | 方法 | 机制 | 适用场景 |
# |----------|-----------|--------------|
# | 朴素拼接 | 对恒定期限序列使用 `shift(-h)` | 不适用，会污染标签 |
# | 同一合约 | 查询建仓合约 h 天后的价格 | 标签，即逐笔交易盈亏 |
# | 连续序列，实际持仓收益 | 换月日使用实际持有合约的收益 | 回测盯市 |
# | 连续序列，换月日收益置零 | 换月日收益设为零 | 不适用，会删除真实盈亏 |
#
# 四种方法中有三种需要原始期权链，只有换月日收益置零不需要，而这正是该方法唯一的优点。对于每季度重新选择合约的
# 序列，这种简化或许可以接受；但对于大多数交易日都会重新选择合约的序列，它会损失样本中大部分收益——上文已经
# 对此进行了量化，而非只作论证。

# %% [markdown]
# 最后一张表将在相同日期上并列展示各构造方法得到的未来收益。

# %%
adjusted = adjusted.with_columns(
    pl.col("instr_mid").shift(-HOLDING_PERIOD).alias("raw_exit"),
).with_columns(
    ((pl.col("raw_exit") - pl.col("instr_mid")) / pl.col("instr_mid")).alias("naive_fwd_ret"),
)

# 换月置零连续序列
adjusted = adjusted.with_columns(
    pl.col("price_held").shift(-HOLDING_PERIOD).alias("adj_exit"),
).with_columns(
    ((pl.col("adj_exit") - pl.col("price_held")) / pl.col("price_held")).alias("cont_fwd_ret"),
)

# 与同一合约收益合并
comparison_all = (
    adjusted.select([pl.col("date").alias("entry_date"), "naive_fwd_ret", "cont_fwd_ret"])
    .join(
        same_contract.select(["entry_date", "same_contract_ret"]),
        on="entry_date",
        how="left",
    )
    .drop_nulls()
)

print(f"Paired observations: {len(comparison_all):,}")

three_way = pl.DataFrame(
    {
        "metric": ["mean", "std", "corr_with_same_contract"],
        "naive": [
            comparison_all["naive_fwd_ret"].mean(),
            comparison_all["naive_fwd_ret"].std(),
            comparison_all.select(pl.corr("naive_fwd_ret", "same_contract_ret")).item(),
        ],
        "continuous": [
            comparison_all["cont_fwd_ret"].mean(),
            comparison_all["cont_fwd_ret"].std(),
            comparison_all.select(pl.corr("cont_fwd_ret", "same_contract_ret")).item(),
        ],
        "same_contract": [
            comparison_all["same_contract_ret"].mean(),
            comparison_all["same_contract_ret"].std(),
            1.0,
        ],
    }
)
three_way

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **恒定期限序列并不代表一个真实工具。** 该规则每天独立选择最接近目标期限的跨式组合，因此一年中大多数日期
#    都会更换合约身份。每次更换都会重置时间价值，并产生一个没有任何持仓实际经历过的价格跳变。
#
# 2. **换月污染具有系统性，而且影响很大。** 换月日和非换月日的均值方向相反，具体数值已在上方打印，此处不再引用。
#    期货中类似的现象是换月收益，但季度换月一年只有四天，而该序列一年中的大多数日期都会换月，因此本应是修正项
#    的影响变成了信号的主体。值得按变化类型拆分换月日，但也不能过度解读：仅行权价变化组的均值接近合约未变化组，
#    但其相对于实际持有合约的逐日构造误差平均为几个百分点，且方向与到期日变化日的误差相反。两个平均值相近，
#    并不能说明其中的单个数值是正确的。
#
# 3. **空头持仓的累计收益并非多头收益的相反数。** 对固定数量的持仓而言，单周期空头收益确实是多头收益的相反数，
#    因此 Notebook 会打印一个口径，并说明另一种口径。复利会打破这种对称性：在示例年份中，多头序列和每日重设仓位
#    的空头序列都为负，因此仅通过改变正负号读取卖方结果，会把收益方向弄错，而非只是弄错幅度。
#
# 4. **构造误差应逐日计算。** 序列记录的收益减去实际持有合约本可获得的收益，才是进入标签或回测的误差；第 5 节
#    会逐日测量，而不是从分组均值推断。
#
# 5. **同一合约收益才是正确标签。** 在原始期权链中查询建仓合约 h 天后的价格，可以得到一笔实际可执行交易的盈亏。
#    该收益与朴素拼接收益的相关性很低，因此从朴素序列构造的标签大多只是在记录选择规则。
#
# 6. **将换月日收益置零会删除真实盈亏。** 换月日仍然持有昨日的合约，且该合约价格发生了变化；这段变化是收益，
#    不是交易本身。这里每个换月日都能从原始期权链恢复实际持有合约；仅一年时间，两种重建序列使用相同价格却产生了
#    数十个百分点的累计收益差异。被丢弃的收益平均值不为零，因此误差具有单方向，并会在样本的大部分日期累积。连续
#    序列应使用实际持有合约的收益。
#
# 7. **换月成本属于交易成本，而非收益。** 切换合约时实际跨越的买卖价差属于执行成本，应在第 18 章核算，而非纳入
#    价格序列。换月日调整的目的在于处理换月，而不是删除当天的收益。
#
# <a id="next"></a>
#
# ## 下一步
#
# S&P 500 期权案例研究（[`02_labels`](../case_studies/sp500_options/02_labels.ipynb)）使用第 3 节的同一合约
# 构造方式，从原始期权链定价，并在完整资产池和多年样本上构建标签。它是标签流水线，而非回测，因此没有连续盯市
# 序列，也不需要该序列。
