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
# # 构造期权连续序列
#
# **Docker 镜像**：`ml4t`
#
# ## 研究目的
#
# 说明“恒定期限”期权序列为何会拼接不同合约、在每次换月时产生虚假价格跳变，并污染标签
# 构造。实现两种替代方案：使用同一合约持有期收益构造正确标签，以及将换月日收益置零后
# 重建可回测的盯市连续序列。
#
# ## 学习目标
#
# - 识别 30 天 ATM straddle 序列中的合约切换，并量化换月日相对非换月日的收益偏差。
# - 在原始期权链中查询入场合约的退出价格，计算同一合约持有期收益。
# - 构造适合回测的换月收益置零连续序列，并与直接拼接收益比较。
# - 判断标签生成和交易成本核算分别应采用哪种构造方法。
#
# ## 对应章节
#
# 第 2 章 §2.2“各资产类别的市场数据版图”中的衍生品部分。期货中的对应问题见
# `06_futures_continuous`；扩展到案例研究面板的实现见 `case_studies/sp500_options/02_labels`。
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

# %% tags=["parameters"]
DEMO_SYMBOL = "AAPL"
DEMO_YEAR = 2019

# %% [markdown]
# ## 1. 恒定期限构造
#
# 30 天 ATM straddle 是常见波动率工具：同时买入或卖出剩余期限约 30 天的 ATM call 和 put。
# 构造日频序列时，每天选择最接近 30 DTE 和 50 delta 的“最佳”straddle。
#
# 问题在于，每天都是**独立**选择。只要新的周度或月度期权进入 25 至 35 DTE 窗口，
# 或标的价格变动足以改变 ATM 行权价，合约身份，即行权价与到期日，就会发生变化。

# %% [markdown]
# ### 1.1 读取单一标的的原始期权数据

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
# ### 1.2 选择恒定期限 Straddle
#
# 每个交易日选择最接近 30 DTE 的 ATM straddle，复现 `materialize_options.py` 中的逻辑。

# %%
# 恒定期限 straddle 选择参数
DTE_WINDOW = (25, 35)
TARGET_DELTA = 0.50
DELTA_TOL = 0.15
MIN_BID = 0.01
MAX_REL_SPREAD = 0.30

# %% [markdown]
# ### Straddle 选择逻辑
#
# 每个交易日选择最接近 30 DTE 的 ATM straddle。


# %%
def select_constant_maturity_straddle(raw_options: pl.DataFrame) -> pl.DataFrame:
    """从原始期权链中为每天选择最合适的 30 天 ATM straddle。"""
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

    def _best_leg(df: pl.DataFrame, cp: str) -> pl.DataFrame:
        leg = df.filter(pl.col("call_put") == cp)
        leg = leg.with_columns((pl.col("abs_delta") - TARGET_DELTA).abs().alias("_dd"))
        return (
            leg.with_columns(pl.col("_dd").rank("ordinal").over("date").alias("_rank"))
            .filter(pl.col("_rank") == 1)
            .drop(["_rank", "_dd"])
        )

    call_cols = [
        "date",
        "strike",
        "expiration",
        "days_to_maturity",
        "underlying_price",
        pl.col("mid_price").alias("call_mid"),
        pl.col("bid").alias("call_bid"),
        pl.col("ask").alias("call_ask"),
        pl.col("delta").alias("call_delta"),
        pl.col("theta").alias("call_theta"),
    ]
    put_cols = [
        "date",
        pl.col("mid_price").alias("put_mid"),
        pl.col("bid").alias("put_bid"),
        pl.col("ask").alias("put_ask"),
        pl.col("delta").alias("put_delta"),
        pl.col("theta").alias("put_theta"),
    ]
    calls = _best_leg(filtered, "C").select(call_cols)
    puts = _best_leg(filtered, "P").select(put_cols)
    return (
        calls.join(puts, on="date", how="inner")
        .with_columns(
            (pl.col("call_mid") + pl.col("put_mid")).alias("instr_mid"),
            (pl.col("call_theta") + pl.col("put_theta")).alias("instr_theta"),
            (pl.col("call_delta") + pl.col("put_delta")).alias("instr_delta"),
        )
        .sort("date")
    )


# %%
cm_straddles = select_constant_maturity_straddle(raw)
print(f"Constant-maturity straddle series: {len(cm_straddles)} days")
print(f"  Date range: {cm_straddles['date'].min()} to {cm_straddles['date'].max()}")
cm_straddles.select(["date", "strike", "expiration", "days_to_maturity", "instr_mid"]).head(10)

# %% [markdown]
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
    ((pl.col("expiration") != pl.col("prev_exp")) | (pl.col("strike") != pl.col("prev_strike")))
    .fill_null(False)
    .alias("is_roll"),
    ((pl.col("instr_mid") - pl.col("prev_mid")) / pl.col("prev_mid")).alias("daily_return"),
)

n_rolls = cm_straddles.filter(pl.col("is_roll")).height
n_total = len(cm_straddles) - 1  # 排除无法计算收益率的首行
print(f"Contract changes: {n_rolls} out of {n_total} days ({n_rolls / n_total:.0%})")

# %% [markdown]
# ### 2.1 换月日与非换月日收益率
#
# 如果恒定期限序列是真实连续交易工具，换月日与非换月日应有相近的收益特征，但数据并非如此。

# %%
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
# 模式很清楚：换月日收益系统性为正，约 +1.3%；非换月日收益则约为 −0.9%。这不是市场信号，
# 而是从时间价值已经衰减、临近到期、权利金较低的合约，切换到期限更长、权利金较高的新合约
# 所产生的机械效应。
#
# 对卖出 straddle 策略而言，这个虚假“收益”会被解释为亏损；实际上，它是维持恒定期限头寸
# 的成本，类似期货 contango 中的移仓成本，但幅度更大。

# %% [markdown]
# ### 2.2 锯齿形态可视化

# %%
# 准备锯齿形态可视化数据
dates = cm_straddles["date"].to_list()
prices = cm_straddles["instr_mid"].to_list()
dtes = cm_straddles["days_to_maturity"].to_list()
rolls = cm_straddles["is_roll"].to_list()

roll_dates = [d for d, r in zip(dates, rolls, strict=False) if r]
roll_prices = [p for p, r in zip(prices, rolls, strict=False) if r]
nonroll_dates = [d for d, r in zip(dates, rolls, strict=False) if not r]
nonroll_prices = [p for p, r in zip(prices, rolls, strict=False) if not r]

# %%
# 在同一单元内构造两个面板，避免 inline backend 在绘图中途刷新。
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        f"{DEMO_SYMBOL} Constant-Maturity Straddle Price",
        "Days to Expiration (DTE)",
    ],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=nonroll_dates,
        y=nonroll_prices,
        mode="markers",
        name="Same contract",
        marker=dict(size=4, color="#3498db"),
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
        marker=dict(size=6, color="#e74c3c", symbol="diamond"),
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
        line=dict(width=1, color="#95a5a6"),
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
        marker=dict(size=3, color="#2ecc71"),
        line=dict(width=1),
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
fig.update_yaxes(title_text="DTE", row=2, col=1)
fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_layout(template="plotly_white", height=600, legend=dict(x=0.01, y=0.99))
fig.show()

# %% [markdown]
# 锯齿形态十分明显：价格先连续衰减数日，theta 逐步侵蚀权利金；选入时间价值更高的新合约后，
# 价格突然上跳。DTE 面板也验证了这一点：DTE 从约 35 天下滑至约 25 天，换月后再次跳高。
# **每一次换月价格跳变都是虚假收益。**

# %% [markdown]
# ## 3. 同一合约持有期收益
#
# Straddle 交易的正确收益计算应为：在 $t$ 日按中间价进入特定合约，在 $t+h$ 日按中间价
# 退出**同一合约**。因此，需要在 $h$ 日后的原始期权链中查询该合约。
#
# $$r_{same} = \frac{P_{entry}^{mid}(K, T) - P_{exit}^{mid}(K, T)}{P_{entry}^{mid}(K, T)}$$
#
# 其中 $(K, T)$ 标识具体的行权价和到期日。

# %% [markdown]
# ### 3.1 根据原始期权链构造退出价格查询表

# %%
HOLDING_PERIOD = 10  # 天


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
# ### 3.2 计算同一合约收益
#
# 对每天选中的恒定期限 straddle，在原始期权链中查找 $h$ 个交易日后同一合约的价格。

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

# 同一合约收益；对卖出 straddle 而言，正值表示盈利
same_contract = same_contract.with_columns(
    ((pl.col("entry_mid") - pl.col("exit_mid")) / pl.col("entry_mid")).alias("same_contract_ret"),
)

# 统计成功查询的比例
found = same_contract.filter(pl.col("exit_mid").is_not_null()).height
print(f"Exit prices found: {found} / {len(same_contract)} ({found / len(same_contract):.1%})")

# %% [markdown]
# ### 3.3 比较直接拼接收益与同一合约收益

# %%
# 直接拼接收益：在恒定期限序列上使用 shift，原 `02_labels.py` 采用的方法
naive_rets = cm_straddles.with_columns(
    pl.col("instr_mid").shift(-1).alias("naive_entry"),
    pl.col("instr_mid").shift(-(1 + HOLDING_PERIOD)).alias("naive_exit"),
).with_columns(
    ((pl.col("naive_entry") - pl.col("naive_exit")) / pl.col("naive_entry")).alias("naive_ret"),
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
        "metric": ["mean_return", "std", "median_return", "pct_positive_short"],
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
# 直接拼接收益与同一合约收益存在系统性差异。两者相关系数可以反映直接拼接信号中有多少
# 来自真实 P&L，又有多少只是构造伪影。使用直接拼接收益训练的标签或模型，会同时学习
# 实际 straddle P&L 与换月机制。

# %%
# 散点图：直接拼接收益与同一合约收益
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=comparison["naive_ret"].to_list(),
        y=comparison["same_contract_ret"].to_list(),
        mode="markers",
        marker=dict(size=3, color="#3498db", opacity=0.4),
        name="Returns",
    )
)
fig.add_trace(
    go.Scatter(
        x=[-0.5, 0.5],
        y=[-0.5, 0.5],
        mode="lines",
        line=dict(dash="dash", color="gray"),
        name="45° line",
    )
)
fig.update_layout(
    template="plotly_white",
    title=f"{DEMO_SYMBOL}: Naive vs Same-Contract {HOLDING_PERIOD}d Returns",
    xaxis_title="Naive (chained constant-maturity)",
    yaxis_title="Same-contract holding return",
    width=600,
    height=500,
)
fig.show()

# %% [markdown]
# ## 4. 构造用于回测的连续序列
#
# 回测需要一条日收益反映实际 P&L、换月时没有虚假跳变的连续价格序列。期货通常按季度换月，
# 适合 Panama 复权；straddle 几乎每天更换合约，因此这里采用**基于收益率的重建方法**：
#
# 1. 非换月日：日收益等于同一合约内部的真实 P&L；
# 2. 换月日：将收益置为 0，因为换月是一笔交易，不是收益；
# 3. 重建价格：$P_{adj,t} = P_0 \prod_{i=1}^{t} (1 + r_i)$。
#
# 换月成本，即换月时的买卖价差，将在第 18 章作为交易成本单独建模。


# %%
def build_continuous_straddle_series(cm_series: pl.DataFrame) -> pl.DataFrame:
    """根据同一合约内部收益构造 straddle 连续价格序列。

    换月日收益置为 0，因为换月是一笔交易而不是收益。所得序列没有虚假跳变，
    收益率反映实际 P&L。
    """
    df = cm_series.with_columns(
        ((pl.col("instr_mid") - pl.col("instr_mid").shift(1)) / pl.col("instr_mid").shift(1)).alias(
            "raw_daily_ret"
        ),
    )

    # 换月日收益置为 0
    df = df.with_columns(
        pl.when(pl.col("is_roll"))
        .then(0.0)
        .otherwise(pl.col("raw_daily_ret"))
        .alias("clean_daily_ret"),
    )

    # 从首个观测价格开始，根据累计收益重建价格
    start_price = cm_series["instr_mid"][0]
    cum_rets = df["clean_daily_ret"].fill_null(0.0).to_list()

    adj_prices = [start_price]
    for r in cum_rets[1:]:
        adj_prices.append(adj_prices[-1] * (1.0 + r))

    return df.with_columns(pl.Series("price_adjusted", adj_prices))


# %%
adjusted = build_continuous_straddle_series(cm_straddles)

# 比较清洗前后的换月日收益
adj_roll = adjusted.filter(pl.col("is_roll"))
adj_nonroll = adjusted.filter(~pl.col("is_roll"))

raw_vs_clean = pl.DataFrame(
    {
        "metric": ["raw_mean", "clean_mean"],
        "roll_days": [
            adj_roll["raw_daily_ret"].mean(),
            adj_roll["clean_daily_ret"].mean(),
        ],
        "non_roll_days": [
            adj_nonroll["raw_daily_ret"].mean(),
            adj_nonroll["clean_daily_ret"].mean(),
        ],
    }
)
print(
    f"Roll-day bias removed: raw roll mean was {adj_roll['raw_daily_ret'].mean():+.4f}, now 0.0000"
)
raw_vs_clean

# %%
# 可视化原始与调整后的价格序列
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Raw Constant-Maturity Series (sawtooth)", "Continuous (roll-zeroed)"],
    vertical_spacing=0.08,
)

fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["instr_mid"].to_list(),
        mode="lines",
        name="Raw",
        line=dict(color="#e74c3c", width=1.5),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=adjusted["date"].to_list(),
        y=adjusted["price_adjusted"].to_list(),
        mode="lines",
        name="Adjusted",
        line=dict(color="#3498db", width=1.5),
    ),
    row=2,
    col=1,
)

fig.update_yaxes(title_text="Straddle Mid ($)", row=1, col=1)
fig.update_yaxes(title_text="Adjusted Price ($)", row=2, col=1)
fig.update_layout(
    template="plotly_white",
    height=500,
    title=f"{DEMO_SYMBOL} Straddle: Raw vs Continuous (Roll-Adjusted)",
)
fig.show()

# %% [markdown]
# 调整后的序列保留稳定的 theta 衰减，不再出现锯齿跳变，因此适合用于回测。换月成本应在
# 第 18 章中作为交易成本单独建模。
#
# **说明**：这条连续序列只是实际 P&L 的近似，并非精确结果。案例研究在构造标签时采用
# 第 3 节的同一合约持有期收益方法。

# %% [markdown]
# ## 5. 三种方法比较
#
# | 方法 | 机制 | 适用场景 |
# |----------|-----------|--------------|
# | 直接拼接 | 对恒定期限序列使用 `shift(-h)` | **不应使用**，会污染标签 |
# | 同一合约 | 查询入场合约 h 日后的价格 | **标签**，得到正确的逐笔 P&L |
# | 换月置零连续序列 | 换月日收益置零并重建价格 | **回测**，得到平滑盯市序列 |
#
# 第 3 节的同一合约方法需要原始期权链来查询退出价格。第 4 节的连续序列方法只需要恒定
# 期限序列，但必须识别换月并将相应收益置零。

# %%
# 最终比较三种 10 日未来收益构造方法
# 直接拼接方法
adjusted = adjusted.with_columns(
    pl.col("instr_mid").shift(-1).alias("raw_entry"),
    pl.col("instr_mid").shift(-(1 + HOLDING_PERIOD)).alias("raw_exit"),
).with_columns(
    ((pl.col("raw_entry") - pl.col("raw_exit")) / pl.col("raw_entry")).alias("naive_fwd_ret"),
)

# 换月置零连续序列
adjusted = adjusted.with_columns(
    pl.col("price_adjusted").shift(-1).alias("adj_entry"),
    pl.col("price_adjusted").shift(-(1 + HOLDING_PERIOD)).alias("adj_exit"),
).with_columns(
    ((pl.col("adj_entry") - pl.col("adj_exit")) / pl.col("adj_entry")).alias("cont_fwd_ret"),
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
# ## 要点
#
# 1. **恒定期限期权序列会拼接不同合约**：最合适的 30 天 ATM straddle 平均每一至两天
#    变化一次。每次切换都会因时间价值重置而产生虚假价格跳变。
#
# 2. **换月污染具有系统性**：换月日平均收益为 +1.3%，非换月日为 −0.9%，相差 2.2 个百分点。
#    期权时间价值衰减更快、换月也比期货频繁，每年约 184 个换月日会持续累积该偏差。
#
# 3. **同一合约收益才是正确标签**：在原始期权链中查询入场合约 h 日后的价格，才能得到
#    实际持有期 P&L；原始期权链使这种计算成为可能。
#
# 4. **换月收益置零可以构造可回测序列**：将换月日收益置零并重建价格，既能消除虚假跳变，
#    又能保留非换月日同一合约内部的真实 P&L。
#
# 5. **换月成本是交易成本，不是收益**：维持恒定期限头寸时平旧仓、开新仓的成本，应在
#    第 18 章作为执行成本建模，而不是嵌入价格序列。
#
# ## 下一步
#
# S&P 500 期权案例研究中的
# [`02_labels`](../case_studies/sp500_options/02_labels.ipynb) 会把同一合约与换月置零方法
# 扩展到完整股票池和多年样本的面板规模。
