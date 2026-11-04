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
# <a id="reinforcement-learning-for-trade-execution"></a>
#
# # 用强化学习执行交易
#
# **Docker 镜像**：`ml4t`
#
# 静态计划（TWAP、VWAP）会在交易时段揭示流动性成本高低之前，就预先确定交易路径。本 notebook 将
# 执行表述为一个**序列控制问题**，并依据 Nevmyvaka、Feng 和 Kearns（2006）的方法，使用表格型
# Q-learning 学习自适应策略。智能体逐区间决策，根据剩余持仓、剩余交易时间以及最近一个已结束区间的流动性状态，
# 决定交易的激进程度。
#
# 评分体现了 Almgren 和 Chriss 强调的权衡：最小化**执行成本**（半点差加市场冲击），同时加上在波动区间内持有库存所需的**敞口惩罚**。
# 此处的敞口项是以基点计的线性教学代理指标，并非 Almgren-Chriss 均值-方差目标中的二次方差项。交易越快，价格冲击越大；交易越慢，承担的敞口越久。
# 自适应策略可以根据已观测到的流动性和波动率灵活权衡，静态计划则不能。
#
# 所有计算均使用**真实 AlgoSeek NASDAQ-100 分钟线**：真实区间成交量、成交量加权价格、报价点差以及区间内波动率。
# 平方根价格冲击项将固定的场景系数（见 `03_market_impact_calibration`）应用于这些真实成交量；该系数并非本 notebook 拟合的估计值。
#
# **学习目标**
# - 将交易执行表述为有限期马尔可夫决策过程
# - 构建仅包含流动性的状态（不含方向或价格特征），使策略解决的是执行问题，而非 alpha 时机选择
# - 在真实交易时段上训练表格型 Q-learning 策略，并在留出时段上与 TWAP、VWAP 比较
# - 解读学到的策略，了解其如何依据点差、波动率和时间进行条件决策
#
# **书中对应内容：**第18章第18.5节（作为控制机制的执行算法）
#
# **前置条件：**阅读 [`04_vwap_twap_execution`](04_vwap_twap_execution.ipynb) 了解静态基线，阅读
# [`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb) 了解成本-风险目标，并阅读
# [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) 了解真实流动性下的参与率机制。

# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""强化学习执行交易——基于真实 NASDAQ-100 流动性的表格型 Q-learning。"""

from collections import defaultdict

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

import utils  # noqa: F401
from data import load_nasdaq100_bars
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 真实 AlgoSeek NASDAQ-100 分钟线构成执行环境。母订单在单个交易时段内按15分钟网格执行；策略使用较早的交易时段训练，并在之后的时段评估。

# %% tags=["parameters"]
PRIMARY_SYMBOL = "AAPL"
TAQ_START_DATE = "2021-10-01"
TAQ_END_DATE = "2021-12-31"
INTERVAL_MINUTES = 15  # 09:30–16:00，每个交易时段26个区间
ORDER_PCT_ADV = 0.10  # 母订单目标规模占实测 ADV 的比例
IMPACT_COEF_BPS = 10.0  # 固定的平方根价格冲击场景系数
EXPOSURE_WEIGHT = 0.25  # 每单位标准化库存-波动率敞口的基点惩罚
MAX_PARTICIPATION = 0.25  # 实际区间参与率的硬性上限
SHORTFALL_PENALTY_BPS = 100.0  # 对每单位未成交订单比例收取的固定终止惩罚
TRAIN_FRACTION = 0.6  # 较早的交易时段用于训练策略；较晚时段留作测试
INV_BINS = 10  # 剩余库存状态的分箱数
N_EPOCHS = 800  # Q-learning 遍历训练时段的轮数
ALPHA = 0.30  # 学习率
EPSILON_START = 0.5  # 探索率（线性衰减至0）
SEED = 42

# %% [markdown]
# 动作是 VWAP 基准切片（按成交量比例确定的交易速率）的倍数。中性倍数可精确复现 VWAP，因此 VWAP 属于该策略类；智能体只有依据实时状态作出条件决策，才能胜过它——这就是第18.5节所述的
# 滞后状态适应 f(点差, 波动率)。

# %%
set_global_seeds(SEED)
ACTIONS = np.array([0.5, 0.75, 1.0, 1.3, 1.6])

# %% [markdown]
# <a id="2-execution-as-a-sequential-control-problem"></a>
#
# ## 2. 将执行建模为序列控制问题
#
# 交易台必须在收盘前交易 $Q$ 股。在 $H$ 个决策点中的每一个时点，它都要选择释放多少*剩余*库存。开盘时使用仅由训练数据确定的参考状态；后续决策只能观察最近一个已结束区间的状态，不能看到即将交易的区间。本轮执行构成一个有限期马尔可夫决策过程：
#
# - **状态** $s_t = (\text{time remaining}, \text{inventory remaining}, \text{spread}_{t-1}\text{ regime}, \text{volatility}_{t-1}\text{ regime})$
# - **动作** $a_t \in \mathcal{A}$ - VWAP 基准切片的倍数，取自参数单元格中的 `ACTIONS` 档位；中性档在本区间的交易速率恰好等于 VWAP
# - **奖励** $r_t = -\big[\,c_t\,(q_t/Q) + \lambda\,(\bar I_t/Q)\,\sigma_t\,\big]$ - 成交执行成本与线性敞口惩罚之和的负值；敞口项按区间内持有的平均库存 $\bar I_t$ 计算
# - **流动性规则** - 实际成交量不得超过区间成交量的 `MAX_PARTICIPATION` 比例
# - **终止规则** - 收盘后的未成交库存需承担明确的差额惩罚
#
# 评分结合了每个执行交易台都需权衡的两个量：市场冲击（交易越快越高）和库存敞口（交易越慢、库存经过波动区间的时间越长越高）。
# 该评分借鉴了 Almgren-Chriss 的成本-风险权衡，但并不声称复现其二次方差目标。终止差额项可避免评分把无法执行的收盘成交误当作已完成交易。
#
# 关键在于，状态中**不含价格或收益特征**。这使问题保持为纯粹的执行问题：策略只能学会将交易安排到流动性成本较低、风险较低的区间，而不能择时追逐方向性漂移。这正是本 notebook 早期梯度提升版本缺少的约束。
#
# Nevmyvaka、Feng 和 Kearns（2006）提出了这一强化学习建模方式，并表明根据实时市场状态作出条件决策可以优于静态 VWAP 类计划。

# %% [markdown]
# <a id="3-real-intraday-microstructure"></a>
#
# ## 3. 真实日内微观结构
#
# 我们加载 AlgoSeek NASDAQ-100 分钟线，并将其汇总到常规交易时段的15分钟网格。每个区间都包含真实成交量、成交量加权成交价、成交量加权相对报价点差，以及区间内实现波动率（分钟收益的标准差）。


# %%
def load_intraday_panel(
    symbol: str,
    start_date: str,
    end_date: str,
    interval_minutes: int,
) -> pl.DataFrame:
    """将真实分钟线汇总到日内执行网格。

    按 (date, bucket) 返回：区间成交量、成交量加权成交价、
    成交量加权相对报价点差（基点）和区间内实现波动率（基点），
    数据限定在 09:30–16:00。
    """
    session_start = 9 * 60 + 30
    session_end = 16 * 60
    return (
        load_nasdaq100_bars(
            start_date=start_date,
            end_date=end_date,
            include_microstructure=True,
            lazy=True,
        )
        .filter(pl.col("symbol") == symbol)
        .select("timestamp", "volume", "last_trade_price", "close_bid_price", "close_ask_price")
        .filter(
            pl.col("last_trade_price").is_not_null()
            & (pl.col("volume") > 0)
            & (pl.col("close_bid_price") > 0)
            & (pl.col("close_ask_price") >= pl.col("close_bid_price"))
        )
        .with_columns(
            date=pl.col("timestamp").dt.date(),
            minute_of_day=pl.col("timestamp").dt.hour().cast(pl.Int32) * 60
            + pl.col("timestamp").dt.minute().cast(pl.Int32),
            rel_spread_bps=(
                (pl.col("close_ask_price") - pl.col("close_bid_price"))
                / ((pl.col("close_ask_price") + pl.col("close_bid_price")) / 2)
                * 1e4
            ),
        )
        .filter(
            (pl.col("minute_of_day") >= session_start) & (pl.col("minute_of_day") < session_end)
        )
        .with_columns(
            bucket=((pl.col("minute_of_day") - session_start) // interval_minutes).cast(pl.Int32)
        )
        .sort("date", "bucket", "timestamp")
        .group_by("date", "bucket")
        .agg(
            volume=pl.col("volume").sum(),
            price=(pl.col("last_trade_price") * pl.col("volume")).sum() / pl.col("volume").sum(),
            spread_bps=(pl.col("rel_spread_bps") * pl.col("volume")).sum() / pl.col("volume").sum(),
            vol_bps=(pl.col("last_trade_price").pct_change().std() * 1e4),
        )
        .sort("date", "bucket")
        .collect()
    )


# %%
N_BUCKETS = (16 * 60 - (9 * 60 + 30)) // INTERVAL_MINUTES
panel = load_intraday_panel(PRIMARY_SYMBOL, TAQ_START_DATE, TAQ_END_DATE, INTERVAL_MINUTES)
print(
    f"{PRIMARY_SYMBOL}: {panel.height:,} interval rows across "
    f"{panel['date'].n_unique()} sessions ({N_BUCKETS} intervals/session)"
)


# %% [markdown]
# <a id="assemble-per-session-arrays"></a>
#
# ### 组装逐时段数组
#
# 只保留覆盖全部区间的交易时段，使每个时段都能得到长度为 `N_BUCKETS` 的价格、成交量、点差和波动率数组。


# %%
def session_arrays(panel: pl.DataFrame, n_buckets: int) -> dict:
    """为覆盖完整的交易时段返回 {date: {price, volume, spread_bps, vol_bps}}。"""
    out = {}
    for d in panel["date"].unique().to_list():
        g = panel.filter(pl.col("date") == d).sort("bucket")
        if g.height == n_buckets and g["vol_bps"].null_count() == 0:
            out[d] = {
                "price": g["price"].to_numpy(),
                "volume": g["volume"].to_numpy(),
                "spread_bps": g["spread_bps"].to_numpy(),
                "vol_bps": g["vol_bps"].to_numpy(),
            }
    return out


# %%
sessions = session_arrays(panel, N_BUCKETS)
all_days = sorted(sessions)
split_idx = int(len(all_days) * TRAIN_FRACTION)
train_days = all_days[:split_idx]
test_days = all_days[split_idx:]

# ADV 仅根据训练时段测量，因此用于所有策略评估的母订单规模
# 不会使用留出期成交量。
train_day_set = set(train_days)
adv = float(
    panel.filter(pl.col("date").is_in(list(train_day_set)))
    .group_by("date")
    .agg(dv=pl.col("volume").sum())["dv"]
    .mean()
)
order_shares = int(round(ORDER_PCT_ADV * adv))
print(f"Full-coverage sessions: {len(all_days)} ({len(train_days)} train, {len(test_days)} test)")
print(f"Measured ADV: {adv:,.0f} shares")
print(f"Parent order target: {order_shares:,} shares ({ORDER_PCT_ADV:.0%} of ADV)")

# %% [markdown]
# **发现**：母订单规模设为上方训练窗口某日成交量的一定比例，并在单个时段内执行；因此在平坦轨迹下，它的目标规模约等于平均区间成交量的同一比例。实际成交仍受参与率上限约束。

# %%
# 可视化策略将据以作出条件决策的真实微观结构状态。
mean_volume = np.vstack([sessions[d]["volume"] for d in train_days]).mean(axis=0)
mean_spread = np.vstack([sessions[d]["spread_bps"] for d in train_days]).mean(axis=0)
mean_vol = np.vstack([sessions[d]["vol_bps"] for d in train_days]).mean(axis=0)
bucket_idx = np.arange(N_BUCKETS)

# 根据训练期成交量分布计算 VWAP 基准切片（每区间股数）。RL
# 动作会按比例放大或缩小该切片；所有区间的倍数均为1.0时即为 VWAP。
volume_profile = mean_volume / mean_volume.sum()
base_slice = order_shares * volume_profile

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "Mean Volume",
        "Mean Spread (bps)",
        "Mean Realized Vol (bps)",
    ],
)
fig.add_bar(x=bucket_idx, y=mean_volume, marker_color=COLORS["blue"], row=1, col=1)
fig.add_scatter(
    x=bucket_idx,
    y=mean_spread,
    mode="lines+markers",
    line_color=COLORS["copper"],
    row=1,
    col=2,
)
fig.add_scatter(
    x=bucket_idx,
    y=mean_vol,
    mode="lines+markers",
    line_color=COLORS["amber"],
    row=1,
    col=3,
)
fig.update_xaxes(title_text=f"Interval ({INTERVAL_MINUTES}-min, 0 = 09:30)")
fig.update_yaxes(title_text="Shares", row=1, col=1)
fig.update_layout(
    title="Mean volume, spread and realized volatility by intraday interval",
    height=380,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Three panels over the intraday interval grid. Mean volume is a U-shaped bar series, "
    "tallest in the first interval, falling through the middle of the session and rising again "
    "into the close. Mean spread and mean realized volatility both fall steeply away from the "
    "first interval, stay flat and low across the middle of the session, and tick up in the "
    "final interval.",
)

# %% [markdown]
# **发现**：三种状态会带来方向不同的影响。成交量呈 U 形（开盘和收盘时较大），相对点差在开盘时最宽，实现波动率也在开盘时最高。因此，开盘流动性最深（价格冲击较低），但点差*最宽*且波动率*最高*：此时交易的冲击成本较低，却会承担较宽点差；若选择等待，库存则会继续暴露于开盘波动。策略无法事先知道开盘区间结束后的状态，只能从下一区间开始依据该观测作出反应。

# %% [markdown]
# <a id="4-an-execution-plus-exposure-score-on-real-data"></a>
#
# ## 4. 基于真实数据的执行成本与敞口评分
#
# 每笔成交都需支付半点差和依据区间**真实**成交量计算的平方根市场冲击：
#
# $$c_t = \tfrac{1}{2}\,\text{spread}_t + \kappa\sqrt{\frac{q_t}{V_t}}\ \text{(bps)}$$
#
# 持有库存也会产生成本。由于成交在区间 $t$ 内逐步释放，成交前后水平之间的平均库存 $\bar I_t$ 会暴露于该区间的实现波动率 $\sigma_t$。线性敞口代理项为 $\lambda\,(\bar I_t/Q)\,\sigma_t$。最后一次受上限约束的成交后，任何剩余库存 $I_H$ 都要支付固定差额惩罚 $\eta I_H/Q$。
# 教学用总评分为
#
# $$\text{Score} = \underbrace{\sum_t c_t\,\frac{q_t}{Q}}_{\text{execution cost}}
# \;+\; \underbrace{\lambda\sum_t \frac{\bar I_t}{Q}\,\sigma_t}_{\text{exposure proxy}}
# \;+\; \underbrace{\eta\frac{I_H}{Q}}_{\text{terminal shortfall}}\quad\text{(bps)}.$$
#
# 该基点计价的代理指标有意设计得易于解释，但它并不是 Almgren-Chriss 均值-方差模型中的库存方差二次项。


# %%
def interval_cost_bps(spread_bps: float, volume: float, shares: float) -> float:
    """计算成交的执行成本（基点）：半点差加平方根价格冲击。"""
    participation = np.sqrt(max(shares, 0.0) / max(volume, 1.0))
    return spread_bps / 2.0 + IMPACT_COEF_BPS * participation


def capped_fill(requested: float, remaining: float, interval_volume: float) -> float:
    """在库存量和参与率限制内执行非负交易请求。"""
    capacity = MAX_PARTICIPATION * max(interval_volume, 0.0)
    return float(min(max(requested, 0.0), remaining, capacity))


def schedule_components(shares: np.ndarray, sess: dict) -> tuple[float, float, float]:
    """以基点返回执行成本、敞口成本和终止差额成本。"""
    shares = shares.astype(float)
    if np.any(shares < 0) or np.any(np.cumsum(shares) > order_shares + 1e-8):
        raise ValueError("realized fills must be nonnegative and cannot exceed the parent order")
    exec_cost = 0.0
    exposure_cost = 0.0
    remaining = float(order_shares)
    for q, spread, volume_t, sig in zip(
        shares, sess["spread_bps"], sess["volume"], sess["vol_bps"]
    ):
        remaining_after = remaining - q
        average_inventory = 0.5 * (remaining + remaining_after)
        exposure_cost += EXPOSURE_WEIGHT * (average_inventory / order_shares) * sig
        if q > 0:
            exec_cost += interval_cost_bps(spread, volume_t, q) * (q / order_shares)
        remaining = remaining_after
    shortfall_cost = SHORTFALL_PENALTY_BPS * (remaining / order_shares)
    return exec_cost, exposure_cost, shortfall_cost


def schedule_score_bps(shares: np.ndarray, sess: dict) -> float:
    """以基点计的执行、敞口和终止差额评分。"""
    exec_cost, exposure_cost, shortfall_cost = schedule_components(shares, sess)
    return exec_cost + exposure_cost + shortfall_cost


# %% [markdown]
# <a id="5-state-discretization"></a>
#
# ## 5. 状态离散化
#
# 将连续状态映射到较小的网格，使表格型 Q-table 能够覆盖这些状态。点差和波动率状态的分箱依据仅在**训练**时段测得的分位数。开盘时使用训练集的中位数；在区间 `t > 0`，则使用区间 `t - 1` 已完成的汇总值。


# %%
training_spreads = np.concatenate([sessions[d]["spread_bps"] for d in train_days])
training_volatility = np.concatenate([sessions[d]["vol_bps"] for d in train_days])
spread_terciles = np.quantile(training_spreads, [1 / 3, 2 / 3])
vol_median = float(np.median(training_volatility))
initial_spread_bps = float(np.median(training_spreads))
initial_vol_bps = vol_median


def observable_regime(sess: dict, t: int) -> tuple[float, float]:
    """在区间 ``t`` 开始前已知的状态；开盘时使用仅基于训练数据的先验。"""
    if t == 0:
        return initial_spread_bps, initial_vol_bps
    return float(sess["spread_bps"][t - 1]), float(sess["vol_bps"][t - 1])


def encode_state(t: int, remaining: float, spread_bps: float, vol_bps: float) -> tuple:
    """将 (time, inventory, spread, volatility) 映射为离散 Q 表键。"""
    inv_frac = min(remaining / order_shares, 0.999) if order_shares > 0 else 0.0
    inv_bin = int(inv_frac * INV_BINS)
    spread_bin = int(np.digitize(spread_bps, spread_terciles))  # 0,1,2
    vol_bin = int(vol_bps >= vol_median)  # 0 表示平静，1 表示波动
    return (t, inv_bin, spread_bin, vol_bin)


# %% [markdown]
# <a id="6-tabular-q-learning"></a>
#
# ## 6. 表格型 Q-learning
#
# 在训练时段上运行有限期 Q-learning（不使用折扣）。每个区间开始前，智能体只根据已完成区间的信息，以 $\epsilon$-贪心方式选择动作——VWAP 基准切片的一个倍数。它在真实区间内执行该请求，观测实际成本和敞口，
# 并按下式更新 $Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \max_{a'} Q(s',a') - Q(s,a)\,]$。
# 请求成交量随市场成交逐笔计量，不得超过实际区间成交量的限额比例。最后一个区间会请求所有剩余库存，但仍受同一上限约束；最终未成交库存需承担明确的终止差额惩罚。


# %%
def run_episode(sess: dict, q_table: dict, epsilon: float, learn: bool) -> tuple[np.ndarray, float]:
    """根据策略向前推进一个交易时段，并可选择执行 Q 值更新。

    返回各区间的实际成交量和执行评分（基点）。当
    ``learn=False`` 且 ``epsilon=0`` 时，返回对当前策略的贪心
    评估结果。
    """
    remaining = float(order_shares)
    shares = np.zeros(N_BUCKETS)

    for t in range(N_BUCKETS):
        observed_spread, observed_vol = observable_regime(sess, t)
        state = encode_state(t, remaining, observed_spread, observed_vol)
        if t == N_BUCKETS - 1:
            action_idx = len(ACTIONS) - 1  # 在相同上限约束下请求剩余库存
        elif learn and np.random.random() < epsilon:
            action_idx = np.random.randint(len(ACTIONS))
        else:
            action_idx = int(np.argmax(q_table[state]))

        multiplier = ACTIONS[action_idx]
        requested = (
            remaining
            if t == N_BUCKETS - 1
            else float(min(remaining, round(multiplier * base_slice[t])))
        )
        qty = capped_fill(requested, remaining, sess["volume"][t])
        shares[t] = qty

        # 请求在区间 t 内执行。
        # 区间推进期间，成交前后平均库存都会暴露于市场；
        # 实际区间输入仅在动作执行后，才会进入奖励计算。
        remaining_after = remaining - qty
        average_inventory = 0.5 * (remaining + remaining_after)
        exposure_cost = EXPOSURE_WEIGHT * (average_inventory / order_shares) * sess["vol_bps"][t]
        exec_cost = (
            interval_cost_bps(sess["spread_bps"][t], sess["volume"][t], qty) * (qty / order_shares)
            if qty > 0
            else 0.0
        )
        shortfall_cost = (
            SHORTFALL_PENALTY_BPS * (remaining_after / order_shares) if t == N_BUCKETS - 1 else 0.0
        )
        reward = -(exec_cost + exposure_cost + shortfall_cost)

        remaining = remaining_after

        if learn:
            if t < N_BUCKETS - 1:
                next_state = encode_state(
                    t + 1, remaining, sess["spread_bps"][t], sess["vol_bps"][t]
                )
                if t + 1 == N_BUCKETS - 1:
                    # 终止后的下一状态：从最后一个动作档的价值进行引导，
                    # 而不是取未访问的虚拟动作中的最大值；后者会使价值函数中的
                    # 终止差额成本归零。
                    target = reward + q_table[next_state][len(ACTIONS) - 1]
                else:
                    target = reward + np.max(q_table[next_state])
            else:
                target = reward
            q_table[state][action_idx] += ALPHA * (target - q_table[state][action_idx])

    return shares, schedule_score_bps(shares, sess)


# %% [markdown]
# <a id="train-the-policy"></a>
#
# ### 训练策略


# %%
def train_q_policy(train_days: list, sessions: dict) -> dict:
    """在训练时段上执行 Q-learning，并线性衰减探索率。"""
    q_table = defaultdict(lambda: np.zeros(len(ACTIONS)))
    order = list(train_days)
    for epoch in range(N_EPOCHS):
        epsilon = EPSILON_START * (1 - epoch / N_EPOCHS)
        np.random.shuffle(order)
        for d in order:
            run_episode(sessions[d], q_table, epsilon, learn=True)
    return q_table


# %%
print("Training Q-learning execution policy...")
q_table = train_q_policy(train_days, sessions)
print(f"Policy trained: {len(q_table):,} visited states over {N_EPOCHS} epochs")

# %% [markdown]
# **发现**：Q 表覆盖几百个离散状态，规模足够小，可在第9节直接查看。这正是表格型策略的优点：学到的规则完全可检查，而不会隐藏在函数逼近器中。

# %% [markdown]
# <a id="7-static-baselines"></a>
#
# ## 7. 静态基线
#
# TWAP 在每个区间交易等量订单。VWAP 按**训练窗口**的成交量分布分配股数，因此在测试时段上的预测严格属于样本外预测。


# %%
def shares_from_weights(weights: np.ndarray, total: int) -> np.ndarray:
    """按权重比例将整数股数分配到各区间。"""
    raw = total * (weights / weights.sum())
    shares = np.floor(raw).astype(int)
    remainder = total - int(shares.sum())
    if remainder > 0:
        top = np.argsort(raw - shares)[-remainder:]
        shares[top] += 1
    return shares


twap_shares = shares_from_weights(np.ones(N_BUCKETS), order_shares)
vwap_shares = shares_from_weights(mean_volume, order_shares)


# %% [markdown]
# 静态计划定义目标累计轨迹。若参与率上限导致目标成交无法实现，未完成数量会顺延。收盘时会请求成交所有剩余库存，但仍受参与率上限约束，任何剩余量都记为明确的差额。


# %%
def execute_static_schedule(target_shares: np.ndarray, sess: dict) -> np.ndarray:
    """按目标轨迹执行，并将受上限约束的未成交量顺延。"""
    if not np.isclose(target_shares.sum(), order_shares):
        raise ValueError("target schedule must conserve the parent order")
    fills = np.zeros(N_BUCKETS)
    cumulative_target = 0.0
    filled = 0.0
    for t in range(N_BUCKETS):
        remaining = order_shares - filled
        cumulative_target += target_shares[t]
        requested = remaining if t == N_BUCKETS - 1 else max(cumulative_target - filled, 0.0)
        fills[t] = capped_fill(requested, remaining, sess["volume"][t])
        filled += fills[t]
    return fills


# %% [markdown]
# <a id="8-evaluation-on-held-out-sessions"></a>
#
# ## 8. 在留出交易时段上评估
#
# 我们在测试时段上运行三种策略，并比较执行成本、敞口和差额评分。Q 策略采用贪心动作，基线则应用各自固定的目标轨迹。三种策略都受到相同的成交上限约束，将未完成的目标数量顺延，并支付相同的终止差额惩罚。因此，结果差异反映的是各策略请求流动性的时点不同。


# %%
def participation_diagnostics(shares: np.ndarray, sess: dict) -> tuple[float, float, float]:
    """返回最大参与率、终止参与率和终止剩余股数。"""
    participation = np.divide(shares, sess["volume"])
    return float(participation.max()), float(participation[-1]), float(shares[-1])


def evaluate(test_days: list, sessions: dict, q_table: dict) -> pl.DataFrame:
    """按留出交易时段和策略计算评分组成及参与率。"""
    rows = []
    for d in test_days:
        sess = sessions[d]
        rl_shares, _ = run_episode(sess, q_table, epsilon=0.0, learn=False)
        realized = {
            "RL": rl_shares,
            "TWAP": execute_static_schedule(twap_shares, sess),
            "VWAP": execute_static_schedule(vwap_shares, sess),
        }
        for name, sh in realized.items():
            exec_cost, exposure_cost, shortfall_cost = schedule_components(sh, sess)
            max_participation, terminal_participation, terminal_shares = participation_diagnostics(
                sh, sess
            )
            rows.append(
                {
                    "session": d,
                    "strategy": name,
                    "exec_cost_bps": exec_cost,
                    "exposure_cost_bps": exposure_cost,
                    "shortfall_cost_bps": shortfall_cost,
                    "score_bps": exec_cost + exposure_cost + shortfall_cost,
                    "max_participation": max_participation,
                    "terminal_participation": terminal_participation,
                    "terminal_shares": terminal_shares,
                    "shortfall_shares": order_shares - sh.sum(),
                    "shortfall_fraction": (order_shares - sh.sum()) / order_shares,
                }
            )
    return pl.DataFrame(rows)


# %%
eval_df = evaluate(test_days, sessions, q_table)

summary = (
    eval_df.group_by("strategy")
    .agg(
        mean_exec_cost=pl.col("exec_cost_bps").mean(),
        mean_exposure_cost=pl.col("exposure_cost_bps").mean(),
        mean_shortfall_cost=pl.col("shortfall_cost_bps").mean(),
        mean_score=pl.col("score_bps").mean(),
        median_score=pl.col("score_bps").median(),
        worst_participation=pl.col("max_participation").max(),
        worst_terminal_participation=pl.col("terminal_participation").max(),
        worst_shortfall_fraction=pl.col("shortfall_fraction").max(),
    )
    .sort("mean_score")
)
print(f"Held-out evaluation: {eval_df['session'].n_unique()} sessions ({PRIMARY_SYMBOL})")

# %%
paired_scores = eval_df.pivot(on="strategy", index="session", values="score_bps").sort("session")
n_test_sessions = paired_scores.height
rl_wins_vwap = paired_scores.filter(pl.col("RL") < pl.col("VWAP")).height
rl_wins_twap = paired_scores.filter(pl.col("RL") < pl.col("TWAP")).height
rl_minus_vwap = paired_scores["RL"] - paired_scores["VWAP"]
rl_minus_twap = paired_scores["RL"] - paired_scores["TWAP"]
vwap_median = rl_minus_vwap.median()
vwap_q25, vwap_q75 = rl_minus_vwap.quantile(0.25), rl_minus_vwap.quantile(0.75)
twap_median = rl_minus_twap.median()
twap_q25, twap_q75 = rl_minus_twap.quantile(0.25), rl_minus_twap.quantile(0.75)
summary_by_strategy = {row["strategy"]: row for row in summary.to_dicts()}

display(
    Markdown(
        f"**Held-out finding**: Mean execution, exposure, and shortfall score is "
        f"{summary_by_strategy['RL']['mean_score']:.2f} bps for RL, "
        f"{summary_by_strategy['VWAP']['mean_score']:.2f} for VWAP, and "
        f"{summary_by_strategy['TWAP']['mean_score']:.2f} for TWAP. "
        f"On paired sessions, RL is lower than VWAP in {rl_wins_vwap}/{n_test_sessions} "
        f"and lower than TWAP in {rl_wins_twap}/{n_test_sessions}. The median RL-minus-VWAP "
        f"difference is {vwap_median:+.2f} bps "
        f"(IQR {vwap_q25:+.2f} to {vwap_q75:+.2f}); "
        f"against TWAP it is {twap_median:+.2f} bps "
        f"(IQR {twap_q25:+.2f} to {twap_q75:+.2f}). "
        f"These summaries describe this historical holdout; they are not a deployment guarantee."
    )
)

# %%
worst_participation = float(eval_df["max_participation"].max())
worst_terminal_participation = float(eval_df["terminal_participation"].max())
worst_shortfall_fraction = float(eval_df["shortfall_fraction"].max())
if worst_participation > MAX_PARTICIPATION + 1e-12:
    raise ValueError("a modeled fill exceeds the hard participation cap")
display(
    Markdown(
        f"**Terminal-liquidity audit**: The largest realized participation is "
        f"{worst_participation:.1%}, including {worst_terminal_participation:.1%} in the "
        f"final interval, so every fill respects the {MAX_PARTICIPATION:.0%} hard cap. "
        f"The largest unfilled close residual is {worst_shortfall_fraction:.1%} of the parent "
        f"order and is charged at {SHORTFALL_PENALTY_BPS:.0f} bps per unit shortfall fraction."
    )
)

# %%
# 各策略总评分的分布。
fig = go.Figure()
colors = {"RL": COLORS["amber"], "TWAP": COLORS["blue"], "VWAP": COLORS["copper"]}
for strat in ["RL", "TWAP", "VWAP"]:
    vals = eval_df.filter(pl.col("strategy") == strat)["score_bps"].to_list()
    fig.add_box(y=vals, name=strat, marker_color=colors[strat], boxmean=True)
fig.update_layout(
    title="Held-out execution score by policy",
    xaxis_title="Policy",
    yaxis_title="Execution, exposure, and shortfall score (bps)",
    height=450,
)
show_plotly_with_alt(
    fig,
    "Three box plots of the per-session held-out execution score, one per policy, with a dashed "
    "mean line inside each box. The reinforcement-learning box sits lowest and is the narrowest; "
    "the TWAP box sits highest and is the widest; VWAP falls between them. Each policy has one "
    "high outlier well above its whisker.",
)

# %% [markdown]
# 边际分布展示结果的离散程度，上方配对计数则直接回答逐时段的比较问题。该比较仍只是针对这一按时间顺序留出的样本所得的描述性结果。

# %% [markdown]
# <a id="cost-vs-exposure-decomposition"></a>
#
# ### 成本与敞口分解

# %%
# 展示各策略如何在执行成本与敞口之间分解评分。
fig = go.Figure()
strategies = summary["strategy"].to_list()
exec_means = [eval_df.filter(pl.col("strategy") == s)["exec_cost_bps"].mean() for s in strategies]
exposure_means = [
    eval_df.filter(pl.col("strategy") == s)["exposure_cost_bps"].mean() for s in strategies
]
shortfall_means = [
    eval_df.filter(pl.col("strategy") == s)["shortfall_cost_bps"].mean() for s in strategies
]
fig.add_bar(x=strategies, y=exec_means, name="Execution cost", marker_color=COLORS["blue"])
fig.add_bar(x=strategies, y=exposure_means, name="Exposure proxy", marker_color=COLORS["amber"])
fig.add_bar(
    x=strategies, y=shortfall_means, name="Shortfall penalty", marker_color=COLORS["copper"]
)
fig.update_layout(
    title="Mean execution score by policy, split into its three components",
    xaxis_title="Policy",
    yaxis_title="Mean cost (bps)",
    barmode="stack",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Stacked bars of mean cost per policy, split into execution cost, exposure proxy and "
    "shortfall penalty. The exposure proxy is by far the tallest segment in every bar and is "
    "what separates the policies; the execution-cost base is nearly identical across all three, "
    "and the shortfall penalty is a thin cap on each.",
)

# %%
display(
    Markdown(
        f"**Decomposition**: RL averages "
        f"{summary_by_strategy['RL']['mean_exec_cost']:.2f} bps of execution cost and "
        f"{summary_by_strategy['RL']['mean_exposure_cost']:.2f} bps of exposure, "
        f"plus {summary_by_strategy['RL']['mean_shortfall_cost']:.2f} bps of shortfall penalty. "
        f"VWAP averages {summary_by_strategy['VWAP']['mean_exec_cost']:.2f}, "
        f"{summary_by_strategy['VWAP']['mean_exposure_cost']:.2f}, and "
        f"{summary_by_strategy['VWAP']['mean_shortfall_cost']:.2f} bps, respectively."
    )
)

# %% [markdown]
# <a id="9-reading-the-learned-policy"></a>
#
# ## 9. 解读学到的策略
#
# 由于 Q 表是显式表格，我们可以固定时间、库存和点差状态，比较平静与波动状态下的动作。此匹配状态诊断避免将时间分布或库存分布差异错误归因于波动率。倍数高于中性档时，交易速度快于 VWAP 基准切片；低于中性档时则会放缓。


# %%
def matched_volatility_policy(q_table: dict) -> pl.DataFrame:
    """在时间、库存和点差状态匹配时，返回平静与波动状态下的贪心动作。"""
    spread_labels = {0: "tight", 1: "medium", 2: "wide"}
    rows = []
    for (t, inv_bin, spread_bin, vol_bin), calm_q in q_table.items():
        volatile_key = (t, inv_bin, spread_bin, 1)
        if vol_bin != 0 or t == N_BUCKETS - 1 or volatile_key not in q_table:
            continue
        volatile_q = q_table[volatile_key]
        if not np.any(calm_q != 0) or not np.any(volatile_q != 0):
            continue
        calm_multiplier = float(ACTIONS[int(np.argmax(calm_q))])
        volatile_multiplier = float(ACTIONS[int(np.argmax(volatile_q))])
        rows.append(
            {
                "time": t,
                "inventory_bin": inv_bin,
                "spread_regime": spread_labels[spread_bin],
                "calm_multiplier": calm_multiplier,
                "volatile_multiplier": volatile_multiplier,
                "volatile_minus_calm": volatile_multiplier - calm_multiplier,
            }
        )
    if not rows:
        raise ValueError("no matched calm/volatile policy states were learned")
    return pl.DataFrame(rows)


# %%
matched_policy = matched_volatility_policy(q_table)
matched_policy_summary = (
    matched_policy.group_by("spread_regime")
    .agg(
        matched_states=pl.len(),
        calm_multiplier=pl.col("calm_multiplier").mean(),
        volatile_multiplier=pl.col("volatile_multiplier").mean(),
        volatile_minus_calm=pl.col("volatile_minus_calm").mean(),
        volatile_faster_share=(pl.col("volatile_minus_calm") > 0).mean(),
    )
    .sort("spread_regime")
)
matched_policy_summary.with_columns(pl.col(pl.Float64).round(3))

# %%
matched_state_count = matched_policy.height
mean_matched_difference = float(matched_policy["volatile_minus_calm"].mean())
volatile_faster_count = matched_policy.filter(pl.col("volatile_minus_calm") > 0).height
display(
    Markdown(
        f"**Matched-state diagnostic**: Across {matched_state_count} learned state pairs that "
        f"hold time, inventory, and spread fixed, the volatile-state multiplier averages "
        f"{mean_matched_difference:+.3f} relative to the calm state and is higher in "
        f"{volatile_faster_count}/{matched_state_count} pairs. This measures the policy table's "
        f"lagged-volatility conditioning without conflating it with state composition."
    )
)

# %% [markdown]
# <a id="10-summary"></a>
#
# ## 10. 总结
#
# - **执行是控制问题，而非预测问题。** 将其表示为有限期 MDP，可明确呈现可调因素：剩余时间、剩余库存，以及现在交易与继续持仓之间的成本权衡。
# - **仅包含流动性的状态能使策略保持纯粹。** 不含价格或收益特征时，智能体无法转而择时预测方向，只能学习依据滞后的流动性和波动率状态安排交易。这正是本 notebook 早期梯度提升版本缺乏的约束。
# - **整个环境使用真实数据。** 成交量、价格、点差和波动率均来自 AlgoSeek 分钟线；平方根冲击系数和线性敞口权重是明确设定并应用于这些输入的场景参数。
#   硬性参与率上限可防止假定收盘时存在虚构流动性；剩余库存会被显示并受到惩罚，而不会被静默地强制成交。
#
# **下一步**：[`05_almgren_chriss_optimal_execution`](05_almgren_chriss_optimal_execution.ipynb)
# 推导成本-方差最优轨迹的闭式解；
# [`07_ml4t_volume_participation`](07_ml4t_volume_participation.ipynb) 介绍硬性流动性约束。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **将执行视为序列控制问题**：在收盘前交易 $Q$ 股，是一个有限期 MDP；其状态由剩余时间、剩余库存和最近一个已完成区间的流动性状态构成。表格型 Q-learning 在离散网格上求解该问题，并得到完全可检查的策略。
#
# 2. **有意只使用流动性状态**：状态刻意排除价格和收益特征，因此学到的策略优化的是执行成本和库存敞口，而非方向性漂移；否则这正是特征重要性审计需要防范的失效模式。
#
# 3. **滞后状态条件效应可以检验，而非仅凭断言**：匹配状态表单独展示最新已完成的波动率状态如何改变学到的动作；留出期配对计数则显示该策略的得分低于各基线的频率。两者都是对当前样本的描述性结果，并不构成部署效果保证。
