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
# <a id="reinforcement-learning-for-crypto-execution"></a>
#
# # 加密货币执行中的强化学习
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 前一个执行 Notebook 在模拟器内训练智能体。本 Notebook 使用永续合约交易场所
# 记录的小时 bar 替代模拟价格路径，因此能得出和不能得出的结论也随之改变。价格
# 来自真实市场，所以智能体面对的是实际发生过的波动率和流动性；但成交仍为模型
# 估算，因此这里的结果不能证明某笔订单实际会产生多少成本。
#
# 使用记录数据可获得一组模拟器原本只能虚构的状态变量：永续合约与现货的基差、
# 距离下次资金费结算的剩余小时数，以及上一小时的实际成交量。智能体可以根据这
# 三项信息调整策略，最后的诊断会检查它是否如此。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 构建小时级执行面板，确保决策所用的每项特征都来自作出决策时已经收盘的 bar，
#   并指出哪些列若不滞后就会造成泄漏。
# - 解释永续合约相对现货的溢价指数和每八小时进行一次的资金费结算，以及为何这两项
#   信息可能影响交易者的卖出时机。
# - 按日期划分价格历史，使训练回合与报告回合互不重叠，并通过检查验证划分，而非
#   只做口头说明。
# - 在相同窗口上使用配对差值及其标准误，将学习到的执行策略与固定计划和规则计划
#   进行比较。
# - 正确解读强制清算率：它统计什么、不统计什么，以及需要结合哪一列一同查看。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.4 节，*应用一：最优交易执行*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_optimal_execution_ppo`，介绍实施差额、节奏行动和 Almgren-Chriss 参照方案。
# - 通过 `data.load_crypto_perps` 和 `data.load_crypto_premium` 读取的永续合约小时
#   bar 和溢价指数。
# - `crypto_execution_env.CryptoExecutionEnv`，用于回放这些 bar 的环境。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""加密货币执行中的强化学习：在记录的永续合约小时 bar 上学习执行计划。"""

import warnings
from datetime import UTC, datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 这些依赖项的弃用提示会在每次构造环境时重复出现，与本次运行无关。收敛、
# 溢出和值无效警告仍然显示，因为结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="stable_baselines3")
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3")

from crypto_execution_env import CryptoExecutionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from data import load_crypto_perps, load_crypto_premium
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
SYMBOL = "BTCUSDT"  # 订单执行所针对的合约
START_DATE = "2022-01-01"
END_DATE = "2024-12-01"
EVAL_START_DATE = "2024-01-01"  # 每个报告回合均从此日期或之后开始
TOTAL_SHARES = 100.0  # 母订单规模，以合约数计
EXECUTION_HORIZON = 24  # 完成订单的可用小时步数
TOTAL_TIMESTEPS = 200_000  # PPO 训练时可使用的环境步数
EVAL_EPISODES = 200  # 各策略用于评分的 24 小时时间窗口数
EVAL_SEED_BASE = 1000  # 首个评估随机种子，其余种子依次递增
RISK_AVERSION = 1e-4  # 未售库存的权重，按单位价格方差计
SCHEDULE_PENALTY = 5e-4  # 偏离均匀节奏参考计划的惩罚权重
FUNDING_INTERVAL_HOURS = 8  # 此交易场所的结算间隔
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# 订单规模和执行区间共同决定执行问题的难度。100 份合约分散在 24 小时内，平均
# 每小时约 4 份；而小时成交量以数千份计，因此环境中的参与率上限只有在异常清淡
# 的时段才会起作用。这是有意的设定：本练习关注的是*何时*交易，而非订单规模
# 是否能成交；后一个问题由 `07_backtest_with_impact` 讨论。

# %%
display(
    Markdown(f"""
- **Order**: {TOTAL_SHARES:,.0f} contracts of `{SYMBOL}`, over {EXECUTION_HORIZON} hourly steps,
  or about {TOTAL_SHARES / EXECUTION_HORIZON:.1f} contracts an hour at an even pace.
- **History**: {START_DATE} to {END_DATE}. Episodes used for learning start before
  {EVAL_START_DATE}; every reported episode starts on or after it.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps, about
  {TOTAL_TIMESTEPS / EXECUTION_HORIZON:,.0f} complete executions of experience.
- **Evaluation**: {EVAL_EPISODES} windows on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}. A seed fixes the window, and every strategy is run
  on every seed, so the comparison is paired window by window.
- **Reward weights**: inventory risk at {RISK_AVERSION:.0e} and schedule deviation at
  {SCHEDULE_PENALTY:.0e}, on a reward otherwise equal to the negative shortfall in basis
  points.
""")
)

# %% [markdown]
# <a id="1-two-things-a-perpetual-futures-market-has-that-an-equity-market-does-not"></a>
#
# ## 1. 永续合约市场有两项股票市场没有的特征
#
# **永续合约**没有到期日。没有任何机制会迫使其价格与现货价格收敛，因此交易
# 场所通过多头和空头之间定期进行的现金支付来使两者保持同步，这种支付称为
# **资金费**。此交易场所每八小时结算一次资金费，结算时间为 UTC 00:00、08:00
# 和 16:00。
#
# **溢价指数**是交易场所衡量永续合约价格偏离现货价格幅度的指标，以价格的比例
# 表示。资金费支付额依据该指数计算：溢价为正表示永续合约价格偏高，多头向空头
# 支付资金费；此时想卖出的交易者面对的市场，正在为持有多头付费。
#
# 两者都与执行计划有关。溢价较高时，卖方可能更愿意交易；资金费结算前后，交易者
# 会调整仓位，订单流往往集中，从而改变这些时段的可用流动性。它们都不是价格方向
# 信号，本 Notebook 也不作此主张；它们只是允许策略据以调整行动的状态信息。

# %% [markdown]
# <a id="2-build-the-execution-panel"></a>
#
# ## 2. 构建执行面板
#
# 小时 bar 和溢价指数的发布频率不同：bar 按小时更新，溢价指数每八小时发布一次。
# 关联数据时，将最近一次发布的溢价指数延续到每个小时，这与交易者当时能够看到的
# 信息一致。

# %%
ohlcv = load_crypto_perps(
    frequency="1h", symbols=[SYMBOL], start_date=START_DATE, end_date=END_DATE
).sort("timestamp")
premium = load_crypto_premium(symbols=[SYMBOL], start_date=START_DATE, end_date=END_DATE).sort(
    "timestamp"
)

print(f"{SYMBOL}: {ohlcv.height:,} hourly bars, {premium.height:,} premium-index observations")

# %%
panel = ohlcv.join_asof(
    premium.select("timestamp", "symbol", "premium_index_close"),
    on="timestamp",
    by="symbol",
    strategy="backward",
    check_sortedness=False,
)

# %% [markdown]
# <a id="every-feature-is-lagged-to-what-a-decision-could-have-known"></a>
#
# ### 每项特征都滞后到决策当时可知的时点
#
# 在 $t$ 小时开始时作出的决策，可以使用该小时的开盘价，因为交易正以该价格进行；
# 也可以使用日历信息，因为读取时钟不需要市场数据。其他所有信息都必须来自已经
# 收盘的 bar。因此，收益、滚动波动率、成交量和溢价指数在进入面板前都会滞后一小时。
#
# 四项特征中，成交量列的影响最大。环境根据成交量计算市场冲击，而用于计算的是
# 前一小时的成交量，因为它是交易者在当前小时开始时作出决策前能看到的最新数据。
# 根据该列制定的执行计划，依据的是已经发生的流动性；交易者只能基于这种已知信息
# 做选择。

# %%
panel = (
    panel.with_columns(
        pl.col("close").pct_change().shift(1).alias("return_1h"),
        pl.col("close").pct_change().rolling_std(24).shift(1).alias("volatility_24h"),
        pl.col("volume").shift(1).alias("observed_volume"),
        pl.col("volume").rolling_mean(24).shift(1).alias("avg_volume_24h"),
        pl.col("premium_index_close").shift(1),
        pl.col("timestamp").dt.hour().alias("hour"),
        (
            (FUNDING_INTERVAL_HOURS - (pl.col("timestamp").dt.hour() % FUNDING_INTERVAL_HOURS))
            % FUNDING_INTERVAL_HOURS
        ).alias("hours_to_funding"),
    )
    .drop_nulls()
    .sort("timestamp")
)

# %% [markdown]
# <a id="split-by-date-then-check-the-split"></a>
#
# ### 按日期划分，再检查划分结果
#
# 训练回合从 `EVAL_START_DATE` 之前的 bar 抽取，报告结果的回合则从该日期当天或
# 之后的 bar 抽取。下方的断言用于检查划分：只在文字中描述、没有实际验证的划分，
# 无法证明训练集和评估集互不重叠。

# %%
eval_start_ts = pl.lit(datetime.fromisoformat(EVAL_START_DATE).replace(tzinfo=UTC)).cast(
    panel["timestamp"].dtype
)
train_data = panel.filter(pl.col("timestamp") < eval_start_ts)
evaluation_data = panel.filter(pl.col("timestamp") >= eval_start_ts)
assert train_data["timestamp"].max() < evaluation_data["timestamp"].min()

display(
    Markdown(f"""
Panel: **{panel.height:,}** hourly rows, {panel["timestamp"].min():%Y-%m-%d} to
{panel["timestamp"].max():%Y-%m-%d}.

- Training bars: **{train_data.height:,}**, ending {train_data["timestamp"].max():%Y-%m-%d %H:%M}.
- Evaluation bars: **{evaluation_data.height:,}**, starting
  {evaluation_data["timestamp"].min():%Y-%m-%d %H:%M}. An episode is a
  {EXECUTION_HORIZON}-hour window drawn from these, so there are
  {evaluation_data.height - EXECUTION_HORIZON + 1:,} distinct windows to draw from.
""")
)

# %% [markdown]
# <a id="the-history-the-agent-trades-in"></a>
#
# ### 智能体交易所用的历史数据
#
# 展示整个面板的价格、溢价指数和小时成交量，并标出训练 bar 与评估 bar 的分界。
# 评估年份并非样本中平静的一段；在解读该年份的任何结果前，先确认这一点很重要。

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Open price", "Premium index (basis points)", "Hourly volume"],
    vertical_spacing=0.08,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["open"],
        line=dict(color=COLORS["blue"], width=1),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["premium_index_close"] * 10_000,
        line=dict(color=COLORS["copper"], width=1),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["observed_volume"],
        line=dict(color=COLORS["amber"], width=1),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
for row in (1, 2, 3):
    fig.add_vline(
        x=evaluation_data["timestamp"].min(),
        line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
        row=row,
        col=1,
    )
fig.update_yaxes(title_text="Price (USDT)", row=1, col=1)
fig.update_yaxes(title_text="Premium (bps)", row=2, col=1)
fig.update_yaxes(title_text="Contracts", row=3, col=1)
fig.update_xaxes(title_text="Date", row=3, col=1)
fig.update_layout(
    title=(
        f"{SYMBOL} hourly bars over the panel"
        "<br><sup>Dashed line: the boundary between the training bars and the evaluation "
        "bars</sup>"
    ),
    height=760,
)
show_plotly_with_alt(
    fig,
    "Three stacked panels over the whole hourly panel, with a dashed vertical line at the boundary between the training bars and the evaluation bars: the open price, the premium index in basis points around a dotted zero line, and hourly traded volume.",
)

# %% [markdown]
# <a id="3-the-environment"></a>
#
# ## 3. 环境
#
# `CryptoExecutionEnv` 回放面板中的一个时间窗口。`reset` 使用自身的随机数生成器
# 随机抽取开始小时，因此随机种子会固定这个窗口；使用同一随机种子运行的所有策略
# 都会交易相同的 24 小时。
#
# 观测包含七个数值：
#
# | 特征 | 含义 |
# |---|---|
# | `inventory_ratio` | 订单尚未卖出的比例 |
# | `time_ratio` | 剩余执行区间的比例 |
# | `volatility` | 截至前一根 bar 的 24 小时滚动收益波动率 |
# | `premium_index` | 最近一次发布的永续合约相对现货溢价 |
# | `volume_ratio` | 前一小时成交量相对于过去 24 小时平均成交量的比例 |
# | `hour_of_day` | UTC 小时 |
# | `hours_to_funding` | 距离下一次资金费结算的小时数 |
#
# 行动是 $[0, 1]$ 内的单一数值，用于将均匀节奏参考数量缩放至其一半到 1.5 倍，
# 并受前一小时成交量 10% 的上限约束。市场冲击根据参与率按平方根加线性的函数
# 计算，因此一小时内多交易的边际成本会上升，但不会无限增大。
#
# <a id="what-happens-when-a-policy-runs-out-of-horizon"></a>
#
# ### 执行区间结束时策略仍未完成怎么办
#
# 最后一小时也不能豁免参与率上限。策略届时尚未卖出的数量，会根据同一根 bar
# 进行平仓；强制卖出的数量和策略自身的交易量会按其合计参与率计算市场冲击。因此，
# 将订单分成这两部分执行，与一次性卖出相同数量的成本完全相同。每个出现此情况的
# 回合都会被记录为一次**强制清算**。

# %% [markdown]
# <a id="4-two-schedules-to-compare-against"></a>
#
# ## 4. 两种执行计划作为比较基准
#
# **TWAP** 每小时卖出相同数量，不依据任何状态信息调整。**资金费感知规则**也从
# 同一均匀节奏开始，但在溢价较高、且距离资金费结算不足两小时时加快交易速度，
# 这是用手写规则实现的、供智能体学习的行为模式。两者共同构成具体的比较：与
# TWAP 的差距衡量根据状态调整策略的价值；与规则的差距衡量通过学习而非手写规则
# 来进行条件化的价值。


# %%
def summarize_execution(env: CryptoExecutionEnv) -> dict:
    """返回完整回合的实施差额（基点数）及其执行历史。"""
    return {
        "shortfall_bps": env.total_cost / (env.arrival_price * env.total_shares) * 10_000,
        "forced_liquidation": any(h["forced_liquidation"] for h in env.execution_history),
        "history": env.execution_history,
    }


def twap_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    """每小时卖出相同数量。"""
    env.reset(seed=reset_seed)
    done = False
    while not done:
        target = (
            env.remaining_shares
            if env.step_idx == env.horizon - 1
            else env.total_shares / env.horizon
        )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target))
        done = terminated or truncated
    return summarize_execution(env)


# %%
PREMIUM_SCALE = 0.001  # 使节奏调整达到饱和的溢价水平
FUNDING_WINDOW_HOURS = 2  # 剩余该小时数或更少时视为“临近资金费结算”
FUNDING_SPEEDUP = 1.25  # 在该时间窗口内应用的节奏乘数


def funding_aware_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    """在溢价较高和资金费结算临近时加快卖出。"""
    env.reset(seed=reset_seed)
    done = False
    while not done:
        if env.step_idx == env.horizon - 1:
            target = env.remaining_shares
        else:
            market = env.market_state()
            base_rate = env.remaining_shares / max(env.horizon - env.step_idx, 1)
            premium_signal = np.clip(market.premium_index / PREMIUM_SCALE, -1.0, 1.0)
            speedup = FUNDING_SPEEDUP if market.hours_to_funding <= FUNDING_WINDOW_HOURS else 1.0
            target = min(
                base_rate * np.clip(1.0 + 0.5 * premium_signal, 0.5, 1.5) * speedup,
                env.remaining_shares,
            )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target))
        done = terminated or truncated
    return summarize_execution(env)


# %% [markdown]
# <a id="5-train-the-ppo-agent"></a>
#
# ## 5. 训练 PPO 智能体
#
# 智能体只使用训练 bar 学习。每个回合是从这些 bar 中随机抽取的 24 小时时间窗口，
# 因此在二十万步训练过程中，它大约会经历八千个不同的窗口。


# %%
def make_env(seed: int):
    """返回基于训练 bar 的执行环境工厂。"""

    def _init():
        return CryptoExecutionEnv(
            market_data=train_data,
            symbol=SYMBOL,
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=seed,
        )

    return _init


# 策略采用小型 MLP。对于这种规模的网络，将一批数据传到 GPU 的成本高于计算本身，
# 因此 CPU 运行更快。
model = PPO(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=3e-4,
    n_steps=1024,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    seed=SEED,
    verbose=0,
    device="cpu",
)

# %%
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps on {train_data.height:,} hourly bars...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
print("Training complete")


# %%
def ppo_execution(env: CryptoExecutionEnv, reset_seed: int) -> dict:
    """使用训练好的策略执行，依据其观测采取贪心行动。"""
    obs, _ = env.reset(seed=reset_seed)
    done = False
    while not done:
        action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(float(np.asarray(action).reshape(-1)[0]))
        done = terminated or truncated
    return summarize_execution(env)


# %% [markdown]
# <a id="6-evaluate-on-the-held-out-year"></a>
#
# ## 6. 在留出年份上评估
#
# 所有策略都使用相同的随机种子列表在评估 bar 上运行，每个策略均使用新的环境，
# 因此状态不会在策略间延续。随机种子固定 24 小时时间窗口，从而形成配对比较：
# 同一随机种子下两种策略之间的差异来自执行计划，而非它们碰巧得到的小时不同。


# %%
def episode_diagnostics(env: CryptoExecutionEnv, result: dict) -> dict:
    """返回一个回合的成本，以及成交量在执行区间中的分布。"""
    history = result["history"]
    quarter_cutoff = max(env.horizon - env.horizon // 4, 0)
    return {
        "shortfall_bps": result["shortfall_bps"],
        "forced_liquidation": result["forced_liquidation"],
        # `shares_sold` 表示整根 bar 的成交总量，`forced_shares` 表示其中的非自愿部分。
        "last_hour_share": float(history[-1]["shares_sold"]) / env.total_shares,
        "forced_share": sum(float(h["forced_shares"]) for h in history) / env.total_shares,
        "final_quarter_share": sum(
            float(h["shares_sold"]) for h in history if int(h["step"]) >= quarter_cutoff
        )
        / env.total_shares,
        "history": history,
    }


def evaluate_strategy(strategy_name: str, strategy_fn) -> tuple[dict, list[dict]]:
    """对每个评估随机种子运行一种策略，并收集逐回合诊断结果。"""
    diagnostics, all_paths = [], []
    for i in range(EVAL_EPISODES):
        episode_seed = EVAL_SEED_BASE + i
        env = CryptoExecutionEnv(
            market_data=evaluation_data,
            symbol=SYMBOL,
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=episode_seed,
        )
        diag = episode_diagnostics(env, strategy_fn(env, reset_seed=episode_seed))
        diagnostics.append(diag)
        all_paths.extend(
            {"strategy": strategy_name, "episode_id": i, "episode_seed": episode_seed, **row}
            for row in diag["history"]
        )

    shortfalls = np.array([d["shortfall_bps"] for d in diagnostics])
    summary = {
        "shortfall_bps": shortfalls,
        "mean_bps": float(shortfalls.mean()),
        "std_bps": float(shortfalls.std()),
        "min_bps": float(shortfalls.min()),
        "max_bps": float(shortfalls.max()),
        "forced_liq_rate": 100 * float(np.mean([d["forced_liquidation"] for d in diagnostics])),
        "last_hour_share_pct": 100 * float(np.mean([d["last_hour_share"] for d in diagnostics])),
        "forced_share_pct": 100 * float(np.mean([d["forced_share"] for d in diagnostics])),
        "final_quarter_share_pct": 100
        * float(np.mean([d["final_quarter_share"] for d in diagnostics])),
    }
    return summary, all_paths


# %%
STRATEGIES = {
    "TWAP": twap_execution,
    "Funding-aware": funding_aware_execution,
    "PPO": ppo_execution,
}
COLOR_BY_STRATEGY = {
    "TWAP": COLORS["blue"],
    "Funding-aware": COLORS["amber"],
    "PPO": COLORS["copper"],
}
REFERENCE_STRATEGY = "TWAP"

results, evaluation_paths = {}, []
for name, fn in STRATEGIES.items():
    results[name], strategy_paths = evaluate_strategy(name, fn)
    evaluation_paths.extend(strategy_paths)
    print(
        f"{name:15s}: {results[name]['mean_bps']:7.2f} bps mean, "
        f"{results[name]['std_bps']:6.2f} bps std, "
        f"forced liquidation in {results[name]['forced_liq_rate']:5.1f}% of episodes"
    )

# %% [markdown]
# <a id="cost-and-how-much-of-the-difference-the-windows-explain"></a>
#
# ### 成本，以及窗口行情能解释多少差异
#
# 真实价格路径上的实施差额主要由窗口内的价格走势决定，而三种策略面对的价格走势
# 相同。箱线图展示这一影响有多大；旁边的配对差值则将其抵消。

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Per-episode shortfall", f"Paired difference to {REFERENCE_STRATEGY}"),
    horizontal_spacing=0.14,
)
for name, color in COLOR_BY_STRATEGY.items():
    fig.add_trace(
        go.Box(
            y=results[name]["shortfall_bps"],
            name=name,
            marker=dict(color=color),
            boxmean=True,
            showlegend=False,
        ),
        row=1,
        col=1,
    )

paired = {
    name: results[name]["shortfall_bps"] - results[REFERENCE_STRATEGY]["shortfall_bps"]
    for name in STRATEGIES
    if name != REFERENCE_STRATEGY
}
fig.add_trace(
    go.Scatter(
        x=list(paired),
        y=[float(d.mean()) for d in paired.values()],
        error_y=dict(
            type="data",
            array=[float(d.std(ddof=1) / np.sqrt(d.size)) for d in paired.values()],
            color=COLORS["copper"],
            thickness=2,
            width=8,
        ),
        mode="markers",
        marker=dict(color=COLORS["copper"], size=10),
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dash"), row=1, col=2)
fig.update_yaxes(title_text="Shortfall (bps of arrival notional)", row=1, col=1)
fig.update_yaxes(title_text=f"Strategy minus {REFERENCE_STRATEGY} (bps)", row=1, col=2)
fig.update_xaxes(title_text="Strategy", row=1, col=1)
fig.update_layout(
    title=(
        "Shortfall per episode, and the paired difference to the fixed schedule"
        "<br><sup>Right: mean per-episode difference with one standard error; negative is "
        "cheaper than the reference</sup>"
    ),
    height=460,
)
show_plotly_with_alt(
    fig,
    "Two panels. Left: a box per strategy over the per-episode implementation shortfall in basis points. Right: the mean paired difference to the fixed schedule for the other two strategies, as markers with one standard error either side, against a dashed line at zero.",
)

# %% [markdown]
# <a id="7-the-shape-of-each-schedule"></a>
#
# ## 7. 各执行计划的形态
#
# 按小时计算各评估回合的平均值，可以观察每种策略如何安排交易节奏。溢价面板中
# 只画一条线，而非三条：所有策略共用随机种子，因此它们面对的溢价路径相同，重复
# 绘制不会增加信息。

# %%
evaluation_df = pl.DataFrame(evaluation_paths).with_columns(
    pl.col("shortfall").cum_sum().over(["strategy", "episode_id"]).alias("cum_shortfall"),
    (pl.col("premium_index") * 10_000).alias("premium_bps"),
)
trajectory_stats = (
    evaluation_df.group_by("strategy", "step")
    .agg(
        pl.col("shares_sold").mean().alias("mean_shares_sold"),
        pl.col("remaining").mean().alias("mean_remaining"),
        pl.col("cum_shortfall").mean().alias("mean_cum_shortfall"),
        pl.col("premium_bps").mean().alias("mean_premium_bps"),
    )
    .sort("strategy", "step")
)

# %%
fig = make_subplots(
    rows=4,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Execution rate (contracts per hour)",
        "Remaining inventory",
        "Average premium index over the episode windows",
        "Cumulative implementation shortfall",
    ],
    vertical_spacing=0.07,
)
for name, color in COLOR_BY_STRATEGY.items():
    strategy_df = trajectory_stats.filter(pl.col("strategy") == name).sort("step")
    steps = strategy_df["step"].to_list()
    for row, column in ((1, "mean_shares_sold"), (2, "mean_remaining"), (4, "mean_cum_shortfall")):
        fig.add_trace(
            go.Scatter(
                x=steps,
                y=strategy_df[column].to_list(),
                name=name,
                line=dict(color=color, width=2),
                legendgroup=name,
                showlegend=row == 1,
            ),
            row=row,
            col=1,
        )

reference_df = trajectory_stats.filter(pl.col("strategy") == REFERENCE_STRATEGY).sort("step")
fig.add_trace(
    go.Scatter(
        x=reference_df["step"].to_list(),
        y=reference_df["mean_premium_bps"].to_list(),
        line=dict(color=COLORS["neutral"], width=2, dash="dot"),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.update_yaxes(title_text="Contracts", row=1, col=1)
fig.update_yaxes(title_text="Contracts unsold", row=2, col=1)
fig.update_yaxes(title_text="Premium (bps)", row=3, col=1)
fig.update_yaxes(title_text="Shortfall (USDT)", row=4, col=1)
fig.update_xaxes(title_text="Hour of the execution window", row=4, col=1)
fig.update_layout(
    title="Execution rate, inventory, premium and cost, averaged over episodes",
    height=900,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Four stacked panels averaged over the evaluation episodes and shown by hour of the execution window: contracts executed per hour and contracts still unsold, one line per strategy; the average premium index over the same windows on a single dotted line; and cumulative implementation shortfall per strategy.",
)

# %% [markdown]
# <a id="8-forced-liquidation-and-how-to-read-it"></a>
#
# ## 8. 强制清算及其解读方式
#
# 若策略到达最后一小时时持有的未售数量超过该小时可卖出的数量，标记便会触发；
# 这可能是由于交易节奏过慢，也可能是执行计划和参与率上限同时生效。环境会基于
# 同一根 bar 平掉剩余仓位，并按两部分合计的参与率收费。
#
# 该比率统计的是*以非自愿交易告终的回合*。单独看它，既不能说明策略是否将交易
# 后置，也不能说明被强制平掉了多少数量。应结合成交量列解读：策略可能在临近结束
# 时成交的订单比例低于 TWAP，但仍会剩下无法在最后一根 bar 完成交易的部分。这与
# 延迟交易属于完全不同的节奏安排失败。

# %%
fig = go.Figure()
for label, key in [
    ("Episodes ending in a forced trade", "forced_liq_rate"),
    ("Volume unwound involuntarily", "forced_share_pct"),
    (f"Volume in the final {EXECUTION_HORIZON // 4} hours", "final_quarter_share_pct"),
]:
    fig.add_trace(
        go.Bar(x=list(STRATEGIES), y=[results[name][key] for name in STRATEGIES], name=label)
    )
fig.add_hline(
    y=25.0,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even pace, final quarter",
)
fig.update_layout(
    title="Forced-liquidation rate beside the volume it actually involved",
    xaxis_title="Strategy",
    yaxis_title="Per cent (of episodes, or of the order)",
    barmode="group",
    height=460,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Grouped bars per strategy giving the percentage of episodes that ended with a forced trade, the percentage of the order unwound involuntarily, and the percentage traded in the final quarter of the horizon, against a dotted line at the even-pace share of a quarter.",
)

# %% [markdown]
# <a id="9-does-the-agent-condition-on-what-it-was-given"></a>
#
# ## 9. 智能体会依据提供的信息调整策略吗？
#
# 状态中包含溢价指数和距离下一次结算的小时数。汇总所有评估回合的每一步，并按这
# 两项变量分组统计执行速度，可以看出策略在各组中的交易速度。这只能视为相关性，
# 不能作进一步解释：执行速度也取决于剩余库存、剩余执行区间和参与率上限；按溢价
# 状态分组的小时，在这些方面也不相同。因此，即使策略根本不使用溢价信息，柱状图
# 之间也可能出现差异。

# %%
PREMIUM_BAND_BPS = 5.0  # 高溢价、中性和低溢价状态之间的界限

ppo_steps = evaluation_df.filter(pl.col("strategy") == "PPO").with_columns(
    pl.when(pl.col("premium_bps") > PREMIUM_BAND_BPS)
    .then(pl.lit(f"Rich (> {PREMIUM_BAND_BPS:.0f} bps)"))
    .when(pl.col("premium_bps") < -PREMIUM_BAND_BPS)
    .then(pl.lit(f"Cheap (< -{PREMIUM_BAND_BPS:.0f} bps)"))
    .otherwise(pl.lit("Neutral"))
    .alias("premium_state"),
    pl.when(pl.col("hours_to_funding") <= FUNDING_WINDOW_HOURS)
    .then(pl.lit(f"Within {FUNDING_WINDOW_HOURS} hours"))
    .otherwise(pl.lit(f"More than {FUNDING_WINDOW_HOURS} hours"))
    .alias("funding_state"),
)

premium_rates = (
    ppo_steps.group_by("premium_state")
    .agg(pl.col("shares_sold").mean().alias("rate"), pl.len().alias("n"))
    .sort("premium_state")
)
funding_rates = (
    ppo_steps.group_by("funding_state")
    .agg(pl.col("shares_sold").mean().alias("rate"), pl.len().alias("n"))
    .sort("funding_state")
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("By premium state", "By funding proximity"),
    horizontal_spacing=0.16,
)
fig.add_trace(
    go.Bar(
        x=premium_rates["premium_state"].to_list(),
        y=premium_rates["rate"].to_list(),
        marker_color=COLORS["blue"],
        text=[f"n={n:,}" for n in premium_rates["n"]],
        textposition="outside",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Bar(
        x=funding_rates["funding_state"].to_list(),
        y=funding_rates["rate"].to_list(),
        marker_color=COLORS["amber"],
        text=[f"n={n:,}" for n in funding_rates["n"]],
        textposition="outside",
    ),
    row=1,
    col=2,
)
fig.update_yaxes(title_text="Average contracts per hour", rangemode="tozero", row=1, col=1)
fig.update_yaxes(title_text="Average contracts per hour", rangemode="tozero", row=1, col=2)
fig.update_layout(
    title="Learned execution rate grouped by premium state and funding proximity",
    height=440,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "Two bar panels of the learned policy's average execution rate in contracts per hour, the left grouped by premium state and the right by proximity to a funding settlement, each bar labelled with the number of pooled steps behind it.",
)

# %% [markdown]
# <a id="10-summary"></a>
#
# ## 10. 小结

# %%
pl.DataFrame(
    [
        {
            "Strategy": name,
            "Mean IS (bps)": round(r["mean_bps"], 2),
            "Std (bps)": round(r["std_bps"], 2),
            "Min (bps)": round(r["min_bps"], 2),
            "Max (bps)": round(r["max_bps"], 2),
            "Forced liq (%)": round(r["forced_liq_rate"], 1),
            "Last hour (%)": round(r["last_hour_share_pct"], 1),
        }
        for name, r in results.items()
    ]
)

# %% [markdown]
# <a id="11-key-takeaways"></a>
#
# ## 11. 主要结论

# %%


def comparison_row(reference: str, other: str) -> str:
    """用一行比较两个方案，并将配对和非配对标准误并列展示。

    配对会在差值方差中减去两倍协方差，因此只有两个方案同向变动时才会收窄区间。同时报告两种标准误及相关性，可以让读者看到实际属于哪种情形，而不必直接采信。
    """
    a = results[other]["shortfall_bps"]
    b = results[reference]["shortfall_bps"]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{other}** minus **{reference}**: {difference.mean():+.2f} bps per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent "
        f"{unpaired_se:.2f}; the two series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(comparison_row(REFERENCE_STRATEGY, name) for name in paired)
profile_lines = "\n".join(
    f"- **{name}**: {results[name]['mean_bps']:.1f} bps mean shortfall, "
    f"{results[name]['final_quarter_share_pct']:.1f}% of the order in the final quarter, "
    f"forced liquidation in {results[name]['forced_liq_rate']:.1f}% of episodes involving "
    f"{results[name]['forced_share_pct']:.1f}% of the order."
    for name in STRATEGIES
)
premium_line = ", ".join(
    f"{row['premium_state']} {row['rate']:.2f}" for row in premium_rates.iter_rows(named=True)
)
funding_line = ", ".join(
    f"{row['funding_state']} {row['rate']:.2f}" for row in funding_rates.iter_rows(named=True)
)

display(
    Markdown(f"""
{profile_lines}

**Match the windows, and say what matching does and does not remove.** Running every strategy
on the same seeds means the difference between two of them is not a difference between the
hours they were given. It is not a difference net of the price either: the schedules sell
different quantities in different hours, so the difference still contains price movement
weighted by those quantity differences, along with the modelled impact. What the paired
difference measures is one schedule against another on matched windows, timing included.

{paired_lines}

Size each difference with its paired standard error, which carries the covariance between the
arms whichever way it points. The independent-samples figure beside it shows how much the
matching changed the precision.

**The grouped rates are associations, and only associations.** In contracts per hour: by
premium state, {premium_line}; by funding proximity, {funding_line}. A difference between the
groups does not show the policy reading either feature. `shares_sold` is also driven by how
much inventory is left, how much of the horizon remains, the participation cap and any forced
remainder, and all four can differ across these groups in a policy that ignores the premium and
the funding clock entirely - the premium is persistent, so hours grouped by it are not
otherwise alike. Establishing that a feature is used takes a sensitivity check that varies it
while holding the rest of the state fixed, or a policy retrained without it.

**A forced-liquidation rate and a forced volume are different measurements.** A policy can
end most of its episodes with an involuntary trade while unwinding a very small part of the
order that way, which is a pacing habit rather than a failure to execute. Reporting the rate
alone would make the two indistinguishable.

### Known limitations

- The prices are recorded but the fills are not. Every execution here happens at the modelled
  impact price against the previous hour's volume, with no queue, no partial fill, no
  rejection and no other participant reacting to the order.
- Episodes are drawn at random from the evaluation bars and overlap heavily, so the
  {EVAL_EPISODES} windows are not {EVAL_EPISODES} independent observations. The standard
  errors above understate the true uncertainty by an amount this notebook does not estimate.
- The premium index and the funding clock are state, not signals. Nothing here establishes
  that either predicts the price or the cost of trading; the conditional rates in section 9
  describe the policy, not the market.
- One training run at one seed. The sign of the paired differences is a property of this run.

**Next**: `05_deep_hedging_pfhedge` moves from executing a decided trade to choosing a hedge,
where the action is continuous and the objective is a tail-risk measure rather than a mean.
""")
)
