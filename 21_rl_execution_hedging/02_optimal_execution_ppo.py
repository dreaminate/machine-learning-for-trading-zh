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
# <a id="optimal-execution-with-ppo"></a>
#
# # 使用 PPO 进行最优执行
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 交易者必须在固定步数内卖出固定数量。一次性卖出会使价格向不利于订单的方向
# 变动；分散卖出则会让尚未卖出的部分暴露于接下来的价格变化。执行算法就是
# 用于权衡这两方面的执行计划。本 Notebook 训练 PPO 智能体逐步选择执行计划，
# 并在相同的模拟市场路径上将其与两种固定计划进行比较。
#
# 比较方式应能支持诚实解读。两个基准方法都在字节级相同的价格路径上运行；解析
# 基准具有信息优势，这一点会明确说明而非隐藏；诊断结果不仅报告各计划的成本，
# 还报告它们在执行区间中的交易分布。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 将执行计划的成本度量为实施差额占到达名义金额的基点数，并说明其中哪些
#   成本来自价差、市场冲击和等待。
# - 根据风险厌恶参数和市场统计量构造离散的 Almgren-Chriss 计划，并解释它为何
#   需要实时交易者无法预先获知的统计量。
# - 使用连续节奏动作训练 PPO 智能体，并在配对回合中与固定计划比较，使策略
#   差异不受市场路径差异影响。
# - 读出执行计划在执行区间内集中交易的位置，并说明在区间末端取得的低平均
#   成本为何是对流动性的押注，而非成本节省。
# - 区分仿真器中根据市场数据估计的部分与假设的部分，并说明每部分分别支持
#   哪些结论。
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
# - 第 18 章关于交易成本的内容，涉及实施差额和市场冲击。
# - `rl_calibration.CryptoMarketCalibrator`：使用通过 `data.load_crypto_perps` 读取
#   的 `BTCUSDT` 小时 bar，拟合模拟器的波动率、价差和流动性参数。
# - `rl_environments.ExecutionEnv`：三种策略运行所在的 Gymnasium 环境。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""使用 PPO 进行最优执行：学习清仓计划，并与 TWAP 和 Almgren-Chriss 比较。"""

import warnings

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

from rl_calibration import CryptoMarketCalibrator
from rl_environments import ExecutionEnv
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 拟合模拟器市场参数所用的标的
TOTAL_SHARES = 10_000  # 各策略都必须清仓的母订单规模
EXECUTION_HORIZON = 60  # 完成清仓的可用步数
TOTAL_TIMESTEPS = 100_000  # PPO 训练时可使用的环境步数
EVAL_EPISODES = 20  # 各策略用于评分的市场路径数
EVAL_SEED_BASE = 1000  # 首个评估随机种子，其余种子依次递增
RISK_AVERSION = 1e-4  # 持有未售库存的权重，按单位价格方差计
SCHEDULE_PENALTY = 5e-5  # 偏离均匀节奏参考计划的惩罚权重
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# `RISK_AVERSION` 和 `SCHEDULE_PENALTY` 是塑造学习策略的两个主要参数，二者作用
# 相反。风险厌恶项会对智能体持有的剩余仓位收费，因此提高该参数会促使智能体
# 提前卖出，并接受更高的冲击成本。计划惩罚项会对偏离均匀交易节奏收费，因此
# 无论市场状况如何，提高该参数都会将智能体拉回 TWAP。这两项都是奖励中的
# 单步项，在 `ExecutionEnv` 中默认均为零；下方数值为本 Notebook 选定的值。

# %%
display(
    Markdown(f"""
- **Parent order**: {TOTAL_SHARES:,} shares, to be fully liquidated within
  {EXECUTION_HORIZON} steps. The final step sells whatever is left, so no strategy
  can finish holding inventory.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps, about
  {TOTAL_TIMESTEPS / EXECUTION_HORIZON:,.0f} complete liquidations of experience.
- **Evaluation**: {EVAL_EPISODES} episodes on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}. Every strategy is run on every seed, so the
  comparison is paired path by path.
- **Reward weights**: inventory risk at {RISK_AVERSION:.0e} and schedule deviation at
  {SCHEDULE_PENALTY:.0e}, both applied to a reward otherwise equal to the negative
  shortfall of the step.
""")
)

# %% [markdown]
# <a id="1-what-the-simulator-was-fitted-to-and-what-it-assumes"></a>
#
# ## 1. 模拟器拟合了什么，又假设了什么
#
# 智能体需要一个会对自身交易作出反应的市场，而记录下来的价格序列无法做到这一点。
# 因此，模拟器会生成市场路径；`CryptoMarketCalibrator` 根据永续合约小时 bar
# 设置其参数，使这些路径并非随意生成。
#
# 并非所有参数都由数据估计，这一差异关系到结果能够支持哪些主张。其中两个参数
# 由数据直接拟合，两个是有必要了解其局限性的代理值，另两个则是校准过程采用的
# 备选假设。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
source_bars = calibrator.load_data()
cal_params = calibrator.get_execution_env_params()

# %% [markdown]
# <a id="the-parameters-the-environment-receives"></a>
#
# ### 环境接收的参数

# %%
calibration_summary = pl.DataFrame(
    [
        {
            "parameter": "garch_alpha",
            "value": cal_params.garch.alpha,
            "source": "fitted: GARCH(1,1) on hourly log returns",
        },
        {
            "parameter": "garch_beta",
            "value": cal_params.garch.beta,
            "source": "fitted: GARCH(1,1) on hourly log returns",
        },
        {
            "parameter": "garch_uncond_vol",
            "value": cal_params.garch.unconditional_vol,
            "source": "fitted: sample standard deviation of hourly returns",
        },
        {
            "parameter": "p_stay_normal",
            "value": cal_params.regimes.transition_matrix[0, 0],
            "source": "fitted: transitions of a rolling-volatility quartile split",
        },
        {
            "parameter": "p_stay_stressed",
            "value": cal_params.regimes.transition_matrix[1, 1],
            "source": "fitted: transitions of a rolling-volatility quartile split",
        },
        {
            "parameter": "spread_normal",
            "value": cal_params.spread_normal,
            "source": "proxy: median hourly high-low range, not a quoted spread",
        },
        {
            "parameter": "spread_stressed",
            "value": cal_params.spread_stressed,
            "source": "proxy: median hourly high-low range, not a quoted spread",
        },
        {
            "parameter": "depth_normal",
            "value": cal_params.depth_normal,
            "source": "proxy: median hourly traded volume, not resting depth",
        },
        {
            "parameter": "depth_stressed",
            "value": cal_params.depth_stressed,
            "source": "proxy: median hourly traded volume, not resting depth",
        },
        {
            "parameter": "permanent_impact",
            "value": cal_params.permanent_impact,
            "source": "assumed: Amihud estimate falls below the floor, so the floor is used",
        },
        {
            "parameter": "temporary_impact",
            "value": cal_params.temporary_impact,
            "source": "assumed: fixed fraction of the permanent coefficient",
        },
    ]
)
calibration_summary

# %% [markdown]
# <a id="three-things-to-notice-before-reading-any-result"></a>
#
# ### 解读结果前需要注意的三点
#
# **这里使用的价差只是上界，并非真实价差。** 由于小时 bar 不包含报价，
# `estimate_spread_depth` 使用每小时高低价区间的中位数代替买卖价差。对于 BTC
# 永续合约这样流动性充裕的市场，小时区间远宽于报价价差，因此本例中每种策略
# 支付的交易成本都远高于同等规模的真实执行成本。以下所有比较均以这一价差过程
# 为条件：价差随步数和市场状态变化，而三种计划在不同步数交易的数量也各不相同，
# 因此它们的成交量加权价差成本并不相等；若价差过程不同，策略排序也可能改变。
#
# **“深度”指成交量。** 同一个函数使用每小时成交量的中位数，代替订单簿上的
# 静态挂单规模。因此，压力状态下取两个数值中较大的一个：市场承压时成交量上升，
# 而静态深度会下降。结果是，模拟器将压力状态设定为价差更宽、深度更大的市场，
# 而非价差更宽、深度更浅的市场；参与率上限也更宽松，而非更严格。
#
# **冲击系数属于假设。** `estimate_impact` 计算 Amihud 非流动性比率，即每美元
# 成交额对应的平均绝对收益，再将其缩放为冲击系数，并将结果限制在一个区间内。
# 对于流动性如此充裕的市场，缩放后的估计值远低于区间下限，因此环境实际使用的
# 就是下限值。下方冲击模型中的数值均非实测所得。

# %% [markdown]
# <a id="what-the-calibration-read"></a>
#
# ### 校准读取的内容

# %%
display(
    Markdown(f"""
`{CALIBRATION_SYMBOL}` hourly bars: **{source_bars.height:,}** observations from
{source_bars["timestamp"].min():%Y-%m-%d} to {source_bars["timestamp"].max():%Y-%m-%d}.
The regime split assigns the highest quartile of 24-hour rolling volatility to the
stressed state and the rest to the normal state.
""")
)

# %% [markdown]
# <a id="2-the-execution-problem"></a>
#
# ## 2. 执行问题
#
# **实施差额**是以作出决策时屏幕上的价格为基准衡量的执行成本。该参考价格称为
# **到达价格**。如果到达价格为 $P_0$，订单第 $i$ 股的成交价格为 $P_i$，那么
# 卖出的实施差额为
#
# $$\text{IS} = \sum_i (P_0 - P_i)$$
#
# 本例将其报告为到达名义金额 $P_0 Q$ 的**基点数**（百分之一百分点），以便
# 比较不同规模的订单。
#
# 卖出时有三种因素会使 $P_i$ 低于 $P_0$。**价差**：卖方主动成交买价，每股都
# 要让出一半报价价差。**暂时冲击**：一步内大量成交会逐级消耗可用的买盘；这种
# 影响的大小随**参与率**上升，参与率指订单消耗的可用流动性比例。**永久冲击**：
# 市场将订单流解读为信息，价格无法完全恢复，因此每卖出一股，之后的成交价格
# 都会更低。
#
# 除上述三种成本外，等待也有成本。尚未卖出的仓位会受到价格自行变动的影响，而
# 奖励中的风险厌恶项正是对这种风险敞口收费。

# %% [markdown]
# <a id="the-environment"></a>
#
# ### 环境
#
# `ExecutionEnv` 是一个 Gymnasium 环境，每次处理一笔清仓订单。观测包含六个数值：
# 订单未售出的比例、剩余执行区间的比例、当前价差、深度、波动率和市场状态。行动
# 是 $[0, 1]$ 内的一个数值，用于设定本步节奏：取 0 时的交易速度为均匀节奏的一半，
# 取 1 时为其 1.5 倍，但交易量受限于可用深度的固定比例。
#
# 行动是节奏乘数，而非交易数量，以确保任何策略都不能在一步内卖出全部订单；否则，
# 比较的将是两个截然不同的问题。唯一例外是最后一步：此时会卖出全部剩余仓位，
# 并忽略参与率上限。订单必须完成，因此拖延交易的策略会在最后一步付出代价。这使
# 拖延变得可衡量，而非没有成本；第 7 节会对此进行衡量。

# %% [markdown]
# <a id="one-market-path-the-agent-has-to-trade"></a>
#
# ### 智能体需要交易的一条市场路径
#
# 任何策略运行前，先查看一个回合的市场路径：订单执行时的中间价、每步可用流动性，
# 以及以阴影标出的压力时段。

# %%
sample_env = ExecutionEnv(
    total_shares=TOTAL_SHARES,
    horizon=EXECUTION_HORIZON,
    cal_params=cal_params,
    seed=EVAL_SEED_BASE,
)
sample_env.reset(seed=EVAL_SEED_BASE)
sample_path = pl.DataFrame(
    [
        {
            "step": t,
            "mid_price": s.mid_price,
            "spread_bps": s.spread * 10_000,
            "depth": s.depth,
            "regime": s.regime,
        }
        for t, s in enumerate(sample_env.market_path)
    ]
)

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Mid price", "Available depth and half-spread"],
    specs=[[{}], [{"secondary_y": True}]],
    vertical_spacing=0.12,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["mid_price"],
        name="Mid price",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["depth"],
        name="Depth",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=sample_path["step"],
        y=sample_path["spread_bps"] / 2,
        name="Half-spread (bps)",
        line=dict(color=COLORS["copper"], width=2, dash="dash"),
    ),
    row=2,
    col=1,
    secondary_y=True,
)

# 矩形阴影要在轨迹之后添加，并放在轨迹下方：Plotly 默认的
# `exclude_empty_subplots=True` 会丢弃尚无轨迹的子图中的形状，因此先前会悄然
# 移除图题所承诺的阴影区域。
for stressed_step in sample_path.filter(pl.col("regime") == 1)["step"]:
    for panel in (1, 2):
        fig.add_vrect(
            x0=stressed_step - 0.5,
            x1=stressed_step + 0.5,
            fillcolor=COLORS["amber"],
            opacity=0.15,
            line_width=0,
            layer="below",
            row=panel,
            col=1,
        )
fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="Depth (shares)", row=2, col=1)
fig.update_yaxes(title_text="Half-spread (bps)", row=2, col=1, secondary_y=True)
fig.update_xaxes(title_text="Step", row=2, col=1)
fig.update_layout(
    title="One episode of the simulated market, stressed steps shaded",
    height=600,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Two stacked panels over one sixty-step episode, with the stressed steps shaded: the mid price on top, and below it the available depth against a dashed half-spread on a second axis.",
)

# %% [markdown]
# <a id="3-two-fixed-schedules-to-compare-against"></a>
#
# ## 3. 两种固定计划作为比较基准
#
# 只有与其他方案比较，学习策略才有参考价值。下方两个基准代表执行计划可能掌握
# 信息的两端：TWAP 对市场一无所知；而本例使用的 Almgren-Chriss 计划掌握的信息
# 超出了实时交易者可能获得的范围。

# %% [markdown]
# ### TWAP
#
# **TWAP**（时间加权平均价格）在每一步卖出相同数量。在不知道流动性或波动率会
# 如何变化时，这是给定执行区间内可用的最低冲击计划，也是几乎所有执行交易台都会
# 报告的基准。


# %%
def summarize_execution(env: ExecutionEnv) -> dict:
    """返回完整回合的实施差额，单位为美元及到达名义金额的基点数。"""
    return {
        "total_shortfall": env.total_cost,
        "shortfall_bps": env.total_cost / (env.arrival_price * env.total_shares) * 10_000,
        "history": env.execution_history,
    }


def twap_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    """在每一步卖出相同数量。"""
    env.reset(seed=reset_seed)
    shares_per_step = env.total_shares / env.horizon
    done = False

    while not done:
        if env.step_idx == env.horizon - 1:
            target_shares = env.remaining_shares
        else:
            target_shares = min(int(np.ceil(shares_per_step)), env.remaining_shares)
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(target_shares))
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="the-almgren-chriss-schedule"></a>
#
# ### Almgren-Chriss 计划
#
# Almgren 和 Chriss 推导出一种执行计划，使预期冲击成本与由风险厌恶加权的差额
# 方差之和最小。在冲击呈线性的假设下，解是一个静态计划，剩余仓位按双曲正弦
# 函数衰减：
#
# $$q_t = Q \, \frac{\sinh\!\big(\kappa (T - t)\big)}{\sinh(\kappa T)},
# \qquad \kappa^2 = \frac{\lambda \sigma^2}{\eta}$$
#
# 其中，$Q$ 为订单规模，$T$ 为执行区间，$\lambda$ 为风险厌恶系数，$\sigma$ 为
# 价格波动率，$\eta$ 为暂时冲击系数。提高 $\lambda$ 或 $\sigma$ 会增大 $\kappa$，
# 使计划前置；当 $\kappa \to 0$ 时，计划趋于均匀执行的 TWAP。
#
# **这一基准拥有预知信息。** 计算 $\kappa$ 需要 $\sigma$ 和 $\eta$；下方实现从
# **整个回合**的平均波动率和深度中获取这两项参数，交易者在起始时并不知道这些
# 信息。TWAP 和 PPO 均未获得这些信息。因此，该计划用于参照完全知情的静态方案
# 能做到什么程度，而不能据此声称在线策略胜过了它。


# %%
def discrete_almgren_chriss_schedule(
    total_shares: int,
    horizon: int,
    sigma_price: float,
    eta: float,
    gamma: float,
    risk_aversion: float,
) -> np.ndarray:
    """返回离散 Almgren-Chriss 轨迹中每一步的股票数量。"""
    if horizon <= 0:
        return np.array([], dtype=int)

    effective_eta = max(eta - 0.5 * gamma, 1e-8)
    kappa_sq = max(risk_aversion, 0.0) * sigma_price**2 / effective_eta

    if kappa_sq < 1e-10:
        remaining_path = np.linspace(total_shares, 0.0, horizon + 1)
    else:
        kappa = np.arccosh(1.0 + 0.5 * kappa_sq)
        if not np.isfinite(kappa) or abs(np.sinh(kappa * horizon)) < 1e-10:
            remaining_path = np.linspace(total_shares, 0.0, horizon + 1)
        else:
            time_grid = np.arange(horizon + 1)
            remaining_path = (
                total_shares * np.sinh(kappa * (horizon - time_grid)) / np.sinh(kappa * horizon)
            )

    # 先将每步数量取整为整股，再将取整产生的余数分配给小数部分最大的步骤，确保
    # 计划总量仍等于订单数量。
    float_trades = np.maximum(remaining_path[:-1] - remaining_path[1:], 0.0)
    trades = np.floor(float_trades).astype(int)
    remainder = total_shares - int(trades.sum())
    if remainder > 0:
        order = np.argsort(-(float_trades - trades))
        trades[order[:remainder]] += 1

    return trades


# %%
def almgren_chriss_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    """按照根据整个回合统计量计算出的静态 Almgren-Chriss 计划执行。"""
    env.reset(seed=reset_seed)

    sigma_price = env.arrival_price * np.mean([state.volatility for state in env.market_path])
    avg_depth = np.mean([state.depth for state in env.market_path])
    eta = env.arrival_price * env.temporary_impact / max(avg_depth, 1.0)
    gamma = env.arrival_price * env.permanent_impact / max(env.total_shares, 1)
    schedule = discrete_almgren_chriss_schedule(
        total_shares=env.total_shares,
        horizon=env.horizon,
        sigma_price=sigma_price,
        eta=eta,
        gamma=gamma,
        risk_aversion=env.risk_aversion,
    )

    done = False
    while not done:
        if env.step_idx == env.horizon - 1:
            planned_shares = env.remaining_shares
        else:
            planned_shares = min(
                int(schedule[min(env.step_idx, len(schedule) - 1)]), env.remaining_shares
            )
        _, _, terminated, truncated, _ = env.step(env.target_shares_to_action(planned_shares))
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="4-train-the-ppo-agent"></a>
#
# ## 4. 训练 PPO 智能体
#
# PPO 为节奏行动维护一个显式策略，并通过策略梯度步骤改进该策略；如果某次更新会
# 使行动分布大幅偏离采集数据时所用的分布，更新便会受到裁剪。熵奖励 `ent_coef`
# 可防止策略过早收敛到单一节奏。在此环境中，常见的失败模式是智能体很快发现
# TWAP，之后便缺乏离开 TWAP 继续探索的动力。


# %%
def make_env(seed: int):
    """返回经校准的执行环境工厂，并采用本 Notebook 设定的奖励权重。"""

    def _init():
        return ExecutionEnv(
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            cal_params=cal_params,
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
    n_steps=512,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    device="cpu",
    seed=SEED,
    verbose=0,
)

# %%
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
print("Training complete")


# %%
def ppo_execution(env: ExecutionEnv, reset_seed: int | None = None) -> dict:
    """使用训练好的 PPO 策略执行，并根据自身观测采取贪心行动。"""
    obs, _ = env.reset(seed=reset_seed)
    done = False

    while not done:
        action, _ = model.predict(obs.reshape(1, -1), deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action[0])
        done = terminated or truncated

    return summarize_execution(env)


# %% [markdown]
# <a id="5-evaluate-the-three-strategies-on-the-same-paths"></a>
#
# ## 5. 在相同路径上评估三种策略
#
# 所有策略都使用同一组回合随机种子运行，并为每种策略构造新的环境，避免状态在
# 它们之间延续。由于种子固定了整条市场路径，同一种子下两种策略之间的差异来自
# 执行计划本身，而非它们碰巧遇到的市场不同。


# %%
def episode_diagnostics(env: ExecutionEnv, result: dict) -> dict:
    """返回一个回合的成本及执行计划在执行区间内的成交量分布。"""
    history = result["history"]
    final_quarter_cutoff = max(env.horizon - env.horizon // 4, 0)
    final_quarter_volume = sum(
        float(h["shares_sold"]) for h in history if int(h["step"]) >= final_quarter_cutoff
    )
    return {
        "shortfall_bps": result["shortfall_bps"],
        "last_step_share": float(history[-1]["shares_sold"]) / env.total_shares,
        "final_quarter_share": final_quarter_volume / env.total_shares,
        "history": history,
    }


def evaluate_strategy(strategy_name: str, strategy_fn) -> tuple[dict, list[dict]]:
    """对每个评估随机种子运行一种策略，并收集逐回合诊断结果。"""
    diagnostics, all_paths = [], []
    for i in range(EVAL_EPISODES):
        episode_seed = EVAL_SEED_BASE + i
        env = ExecutionEnv(
            total_shares=TOTAL_SHARES,
            horizon=EXECUTION_HORIZON,
            cal_params=cal_params,
            risk_aversion=RISK_AVERSION,
            schedule_penalty=SCHEDULE_PENALTY,
            seed=episode_seed,
        )
        diag = episode_diagnostics(env, strategy_fn(env, reset_seed=episode_seed))
        diagnostics.append(diag)
        for h in diag["history"]:
            all_paths.append(
                {"strategy": strategy_name, "episode_id": i, "episode_seed": episode_seed, **h}
            )

    shortfalls = np.array([d["shortfall_bps"] for d in diagnostics])
    summary = {
        "shortfall_bps": shortfalls,
        "mean_bps": float(shortfalls.mean()),
        "std_bps": float(shortfalls.std()),
        "min_bps": float(shortfalls.min()),
        "max_bps": float(shortfalls.max()),
        "last_step_share_pct": 100 * float(np.mean([d["last_step_share"] for d in diagnostics])),
        "final_quarter_share_pct": 100
        * float(np.mean([d["final_quarter_share"] for d in diagnostics])),
    }
    return summary, all_paths


# %%
STRATEGIES = {
    "TWAP": twap_execution,
    "Almgren-Chriss": almgren_chriss_execution,
    "PPO": ppo_execution,
}
COLOR_BY_STRATEGY = {
    "TWAP": COLORS["blue"],
    "Almgren-Chriss": COLORS["amber"],
    "PPO": COLORS["copper"],
}

results, evaluation_paths = {}, []
for name, fn in STRATEGIES.items():
    results[name], strategy_paths = evaluate_strategy(name, fn)
    evaluation_paths.extend(strategy_paths)
    print(
        f"{name:16s}: {results[name]['mean_bps']:7.2f} bps mean, "
        f"{results[name]['std_bps']:6.2f} bps std across {EVAL_EPISODES} episodes"
    )

# %% [markdown]
# <a id="6-the-schedules-side-by-side"></a>
#
# ## 6. 并列比较执行计划
#
# 逐步计算评估回合的平均值，可以看到每种执行计划的形状。上方图中的带状区域表示
# 每回合执行速度的第 10 至第 90 百分位数。状态响应策略与静态策略的区别在此可见：
# 固定计划无论市场如何变化，交易数量都相同，因此其带状范围自然很窄。

# %%
evaluation_df = pl.DataFrame(evaluation_paths).with_columns(
    pl.col("shortfall").cum_sum().over(["strategy", "episode_id"]).alias("cum_shortfall")
)
trajectory_stats = (
    evaluation_df.group_by(["strategy", "step"])
    .agg(
        pl.col("shares_sold").mean().alias("mean_shares_sold"),
        pl.col("remaining").mean().alias("mean_remaining"),
        pl.col("cum_shortfall").mean().alias("mean_cum_shortfall"),
        pl.col("shares_sold").quantile(0.1).alias("p10_shares_sold"),
        pl.col("shares_sold").quantile(0.9).alias("p90_shares_sold"),
    )
    .sort(["strategy", "step"])
)


# %%
def add_execution_rate_band(fig, strategy_df: pl.DataFrame, name: str, color: str) -> None:
    """为一种策略的第 10 至第 90 百分位执行速度添加阴影区域。"""
    steps = strategy_df["step"].to_list()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["p90_shares_sold"].to_list(),
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["p10_shares_sold"].to_list(),
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=color,
            opacity=0.12,
            showlegend=False,
            hoverinfo="skip",
            legendgroup=name,
        ),
        row=1,
        col=1,
    )


# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Execution rate (shares per step)",
        "Remaining inventory",
        "Cumulative implementation shortfall",
    ],
    vertical_spacing=0.10,
)
for name, color in COLOR_BY_STRATEGY.items():
    strategy_df = trajectory_stats.filter(pl.col("strategy") == name).sort("step")
    steps = strategy_df["step"].to_list()
    add_execution_rate_band(fig, strategy_df, name, color)
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_shares_sold"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_remaining"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=strategy_df["mean_cum_shortfall"].to_list(),
            name=name,
            line=dict(color=color, width=2),
            legendgroup=name,
            showlegend=False,
        ),
        row=3,
        col=1,
    )

fig.update_yaxes(title_text="Shares per step", row=1, col=1)
fig.update_yaxes(title_text="Shares unsold", row=2, col=1)
fig.update_yaxes(title_text="Shortfall ($)", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
fig.update_layout(
    title=(
        "Execution rate, remaining inventory and cost, averaged over episodes"
        "<br><sup>Lines are means over the evaluation episodes; the band on the top panel is the "
        "tenth to ninetieth percentile of the execution rate</sup>"
    ),
    height=760,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Three stacked panels averaged over the evaluation episodes, one line per strategy: shares executed per step with a shaded tenth-to-ninetieth-percentile band, shares still unsold, and cumulative implementation shortfall in dollars.",
)

# %% [markdown]
# <a id="7-cost-and-where-in-the-horizon-it-was-incurred"></a>
#
# ## 7. 成本及其在执行区间中的分布
#
# 下方两幅图是结论所依据的主要结果。第一幅图展示每回合成本的分布，据此判断
# 两个平均值之间的差异是否值得解读。第二幅图展示各计划的成交量分布位置，据此
# 判断低平均成本是通过执行获得的，还是从执行区间末端“借”来的。

# %%
fig = go.Figure()
for name, color in COLOR_BY_STRATEGY.items():
    fig.add_trace(
        go.Box(
            y=results[name]["shortfall_bps"],
            name=name,
            marker=dict(color=color),
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
        )
    )
fig.update_layout(
    title="Per-episode implementation shortfall, one point per evaluation episode",
    yaxis_title="Implementation shortfall (bps of arrival notional)",
    xaxis_title="Strategy",
    showlegend=False,
    height=460,
)
show_plotly_with_alt(
    fig,
    "A box per strategy over the per-episode implementation shortfall in basis points, with every episode drawn as a point beside its box.",
)

# %% [markdown]
# <a id="where-the-volume-sits"></a>
#
# ### 成交量分布在哪里
#
# 将仓位留到最后的计划，必须按当时订单簿上的价格成交；而且最后一步不受参与率
# 上限约束。用两个占比衡量这种风险敞口：在执行区间最后四分之一中成交的订单
# 比例，以及仅在最后一步成交的比例。均匀执行计划会在最后四分之一成交四分之一
# 的订单，并在最后一步成交六十分之一。解读其他计划时可将此作为参照。

# %%
fig = go.Figure()
for label, key in [
    (f"Final quarter (last {EXECUTION_HORIZON // 4} steps)", "final_quarter_share_pct"),
    ("Last step alone", "last_step_share_pct"),
]:
    fig.add_trace(
        go.Bar(
            x=list(STRATEGIES),
            y=[results[name][key] for name in STRATEGIES],
            name=label,
        )
    )
fig.add_hline(
    y=25.0,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even pace, final quarter",
)
fig.update_layout(
    title="Share of the order traded late in the horizon, by strategy",
    xaxis_title="Strategy",
    yaxis_title="Share of the parent order (%)",
    barmode="group",
    height=440,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Grouped bars per strategy giving the share of the parent order traded in the final quarter of the horizon and on the last step alone, against a dotted line at the even-pace share of a quarter.",
)

# %% [markdown]
# <a id="8-summary"></a>
#
# ## 8. 小结

# %%
pl.DataFrame(
    [
        {
            "Strategy": name,
            "Mean IS (bps)": round(r["mean_bps"], 2),
            "Std (bps)": round(r["std_bps"], 2),
            "Min (bps)": round(r["min_bps"], 2),
            "Max (bps)": round(r["max_bps"], 2),
            "Final quarter (%)": round(r["final_quarter_share_pct"], 1),
            "Last step (%)": round(r["last_step_share_pct"], 1),
        }
        for name, r in results.items()
    ]
)

# %% [markdown]
# <a id="9-key-takeaways"></a>
#
# ## 9. 主要结论

# %%
even_final_quarter = 100 * (EXECUTION_HORIZON // 4) / EXECUTION_HORIZON
lowest_mean = min(results, key=lambda name: results[name]["mean_bps"])
REFERENCE_STRATEGY = "TWAP"
shortfall_by_strategy = {name: r["shortfall_bps"] for name, r in results.items()}


def comparison_row(reference: str, other: str, values: dict, unit: str) -> str:
    """比较两种策略分组的一行结果，并列给出配对和非配对标准误。

    配对会使差值方差改变负两倍协方差，因此只有两组结果同向变动时，置信区间才会
    收窄。将相关系数和两种标准误一并报告，读者便能判断适用哪一种，而不必盲目
    相信结果。
    """
    a, b = values[reference], values[other]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{other}** minus **{reference}**: {-difference.mean():+.2f} {unit} per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent "
        f"{unpaired_se:.2f}; the two series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(
    comparison_row(REFERENCE_STRATEGY, name, shortfall_by_strategy, "bps")
    for name in STRATEGIES
    if name != REFERENCE_STRATEGY
)
profile_lines = "\n".join(
    f"- **{name}**: {results[name]['mean_bps']:.1f} bps mean shortfall, standard deviation "
    f"{results[name]['std_bps']:.1f} bps, {results[name]['final_quarter_share_pct']:.1f}% of the "
    f"order in the final quarter and {results[name]['last_step_share_pct']:.1f}% on the last step."
    for name in STRATEGIES
)

display(
    Markdown(f"""
{profile_lines}

**Size the difference, and say which standard error you sized it with.** Every strategy
traded the same market paths, so the difference to the fixed schedule can be taken episode by
episode:

{paired_lines}

Size each difference with its paired standard error: the episodes are matched, so that figure
already carries the covariance between the two arms. The independent-samples figure beside it
shows what the matching bought, which is not guaranteed to be positive - matching narrows the
interval when the arms move together and widens it when they move apart.
**{lowest_mean}** records the lowest mean over {EVAL_EPISODES} episodes, which on this evidence
is not an ordering to carry out of the notebook.

**A schedule's cost and its shape are separate facts.** An even schedule puts
{even_final_quarter:.0f}% of the order in the final quarter. A strategy that puts substantially
more there has moved cost out of the part of the horizon where it could choose its moment and
into the step where it has no choice at all, and the average shortfall alone will not show you
that it did.

**The information a benchmark has is part of the benchmark.** The Almgren-Chriss schedule here
reads the average volatility and depth of the whole episode before its first trade. Any
comparison against it is a comparison against a plan that knew the future, which is worth making
and is not a statement about which method a desk should run.

### Known limitations

- The trading cost is driven by a spread proxy taken from the hourly high-low range, and by
  impact coefficients that are the calibration's clamp rather than an estimate. The absolute
  cost figures are therefore not a forecast of what this order would cost; only the comparison
  between schedules facing the same costs is meaningful.
- Fills are assumed at the modelled price with no queue, no rejection and no latency. There is
  no other participant reacting to the order, so the impact model is the only feedback the market
  has.
- One PPO training run is one draw from a wide distribution over seeds. Distinguishing the
  method from the seed would need repeated training runs.
- The regime process makes stressed steps deeper as well as more volatile, because the depth
  parameter is fitted to traded volume. A simulator built to stress-test execution would need a
  liquidity series that thins when volatility rises.

**Next**: `03_market_making_ppo` moves from liquidating a known order to quoting both sides,
where the agent chooses its inventory instead of being handed it.
""")
)
