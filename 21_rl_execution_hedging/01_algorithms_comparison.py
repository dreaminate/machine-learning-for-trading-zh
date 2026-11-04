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
# <a id="rl-algorithm-comparison-dqn-ppo-and-a2c-on-one-trading-environment"></a>
#
# # RL 算法比较：DQN、PPO 和 A2C 在同一交易环境中
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 在同一交易环境中，以相同交互预算训练三种强化学习算法，再用相同的回合
# 评估。并排比较它们不是为了排名，而是要说明单一平均奖励几乎不能揭示策略
# 实际做了什么；第二个诊断指标——策略选择的仓位及其变动频率——能区分出
# 奖励数值无法区分的策略。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 根据加密货币小时收益拟合 GARCH(1,1) 波动率模型，并用其系数驱动模拟收益
#   序列，使其保留源数据中的聚类特征。
# - 编写 Gymnasium 交易环境，让奖励对应前一步选择的仓位，确保某个行动不能
#   获得行动发生时已经可见的收益。
# - 使用 Stable-Baselines3，以相同输入训练一个基于价值的智能体（DQN）和两个
#   actor-critic 智能体（PPO、A2C），并使用固定的回合随机种子列表进行评估，
#   使三者面对相同的价格路径。
# - 从策略选择的仓位分布中读出其行为，并解释为何平均奖励无法说明策略是在
#   交易还是保持不动。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.3 节，*核心算法：从 DQN 到 Actor-Critic*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 仓库环境中已安装 `stable-baselines3` 和 `gymnasium`。
# - 通过 `data.load_crypto_perps` 读取 `BTCUSDT` 的永续合约小时 bar；第 1 节的
#   GARCH 校准会使用这些数据。环境本身是模拟的，只有波动率模型根据市场数据
#   估计。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""RL 算法比较：DQN、PPO 和 A2C 在同一 GARCH 校准交易环境中的表现。"""

import warnings

import gymnasium as gym
import numpy as np
import plotly.graph_objects as go
import polars as pl
from gymnasium import spaces
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# 这两个依赖项的弃用提示会在每次构造环境时重复出现，与本次运行无关。收敛、
# 溢出和值无效警告仍然显示，因为结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="stable_baselines3")
warnings.filterwarnings("ignore", category=UserWarning, module="stable_baselines3")

from rl_calibration import CryptoMarketCalibrator
from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 拟合 GARCH 模型所用的永续合约标的
STEPS_PER_EPISODE = 252  # 每步为一小时，因此每个回合约为 10.5 个交易日
TOTAL_TIMESTEPS = 50_000  # 每种算法训练时可使用的环境步数
TRADING_COST_BPS = 10  # 仓位每变动一个单位所需的成本，以基点计
EVAL_EPISODES = 10  # 对训练好的策略评分所用的回合数
VOL_WINDOW = 20  # 观测中波动率估计所用的步数
MOM_WINDOW = 5  # 观测中动量求和所用的步数
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# 其中两个参数起主要作用。`TOTAL_TIMESTEPS` 表示每种算法在冻结并评分前可用的
# 环境步数，三种算法的预算保持相同。这样，学到的内容若有差异，反映的是学习
# 方式不同，而非练习量不同。每次仓位变动都要支付 `TRADING_COST_BPS`，因此
# 保持不动也可能是一种合理策略：每步都在多头和空头之间翻转的智能体，支付
# 成本的频率是持有仓位的智能体的两倍。

# %%
display(
    Markdown(f"""
- **Episode length**: {STEPS_PER_EPISODE} steps of one hour each, about
  {STEPS_PER_EPISODE / 24:.0f} days of continuous trading.
- **Learning budget**: {TOTAL_TIMESTEPS:,} environment steps per algorithm, or roughly
  {TOTAL_TIMESTEPS / STEPS_PER_EPISODE:.0f} episodes of experience.
- **Trading cost**: {TRADING_COST_BPS} basis points per unit of position change, charged on
  the size of the change, so a flip from short to long costs twice a move from flat to long.
- **Evaluation**: {EVAL_EPISODES} episodes, drawn from seeds none of the three saw while
  learning, and identical across all three.
- **Observation windows**: volatility over {VOL_WINDOW} steps, momentum summed over
  {MOM_WINDOW} steps.
""")
)

# %% [markdown]
# <a id="1-the-market-the-agents-trade"></a>
#
# ## 1. 智能体交易的市场
#
# 智能体与模拟器交互，而非与记录下来的价格交互，因为智能体的行动必须改变其
# 接下来观察到的内容，固定价格序列无法对此作出响应。模拟器不能凭空构造真实
# 市场中不存在统计特征的市场。因此，收益过程采用根据真实数据估计的
# **GARCH(1,1)** 模型。
#
# GARCH(1,1) 将收益序列的方差建模为其近期历史的函数：
#
# $$\sigma_t^2 = \omega + \alpha \, r_{t-1}^2 + \beta \, \sigma_{t-1}^2$$
#
# 每一步的方差由常数 $\omega$、对上一期收益幅度作出反应的 $\alpha$，以及将
# 前一期方差延续下来的持久项 $\beta$ 组成。当 $\alpha$ 与 $\beta$ 之和接近 1
# 时，大幅收益会抬高方差，而方差只会缓慢衰减，于是大幅波动会成簇出现。这一
# 特征称为**波动聚类**，是投机价格序列中最稳健的统计规律：平静时段之后往往
# 仍然平静，剧烈波动时段之后也往往仍然剧烈，但下一次价格变动的方向仍无法
# 预测。

# %% [markdown]
# <a id="fit-the-volatility-model"></a>
#
# ### 拟合波动率模型
#
# `CryptoMarketCalibrator` 加载小时 bar，对收盘价计算对数收益，再使用 `arch`
# 包拟合 GARCH(1,1)。随后它增加一项原始拟合没有施加的约束：若 $\alpha +
# \beta$ 达到或超过它所采用的平稳性上限，就缩小两个系数，使它们的和恰好
# 落在该上限。估计出的持久性若大于或等于 1，意味着方差过程没有长期水平；
# 模拟路径便会游走到任意尺度，而不会回归到数据呈现的波动率。下表会列出
# 最终保留的持久性，让读者查看拟合值是否触及了上限。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
btc_bars = calibrator.load_data()
btc_returns = calibrator.compute_returns()
garch = calibrator.fit_garch()

GARCH_OMEGA, GARCH_ALPHA, GARCH_BETA = garch.omega, garch.alpha, garch.beta
UNCOND_VOL = garch.unconditional_vol

# %% [markdown]
# <a id="what-the-calibration-read-and-what-came-out"></a>
#
# ### 校准读取了什么，得到了什么

# %%
display(
    Markdown(f"""
`{CALIBRATION_SYMBOL}` hourly bars: **{btc_bars.height:,}** observations from
{btc_bars["timestamp"].min():%Y-%m-%d} to {btc_bars["timestamp"].max():%Y-%m-%d},
giving {len(btc_returns):,} log returns.

| GARCH(1,1) coefficient | Value | What it controls |
|---|---|---|
| $\\alpha$ | {GARCH_ALPHA:.4f} | how strongly the variance reacts to the last return |
| $\\beta$ | {GARCH_BETA:.4f} | how much of the previous variance is carried forward |
| $\\alpha + \\beta$ | {GARCH_ALPHA + GARCH_BETA:.4f} | persistence: how slowly a volatility shock decays |
| $\\omega$ | {GARCH_OMEGA:.2e} | the constant that fixes the long-run variance |

The unconditional hourly volatility implied by these coefficients is
{UNCOND_VOL:.4f}, or {UNCOND_VOL * 100:.2f}% per hour.
""")
)

# %% [markdown]
# <a id="simulate-a-return-path"></a>
#
# ### 模拟收益路径
#
# 模拟一条路径时，逐步向前递推方差，并在每一步进行一次正态抽样。路径从长期
# 方差起步，因此方差水平无需预热期；需要逐渐形成的只有聚类特征。


# %%
def garch_return_path(n_steps: int, rng: np.random.Generator) -> np.ndarray:
    """根据校准后的 GARCH(1,1) 系数模拟一条收益路径。"""
    returns = np.zeros(n_steps)
    variance = UNCOND_VOL**2
    for t in range(n_steps):
        returns[t] = rng.normal(0, np.sqrt(variance))
        variance = GARCH_OMEGA + GARCH_ALPHA * returns[t] ** 2 + GARCH_BETA * variance
        variance = max(variance, 1e-8)
    return returns


# %% [markdown]
# <a id="does-the-simulator-keep-the-clustering"></a>
#
# ### 模拟器保留了聚类特征吗？
#
# 波动聚类体现为*平方收益*的自相关：如果价格变动幅度能够预测下一次变动的
# 幅度，那么 $r_t^2$ 与 $r_{t-k}^2$ 就会相关，即使 $r_t$ 与 $r_{t-k}$ 并不相关。
# 下图将源数据与等长的模拟路径并列展示。左图显示样本期内市场数据的实现小时
# 波动率，即“聚类”呈现在时间序列上的样子；右图则量化了市场数据和模拟器中的
# 这一特征。


# %%
def squared_return_acf(returns: np.ndarray, max_lag: int) -> np.ndarray:
    """计算滞后 1 至 max_lag 阶的平方收益自相关。"""
    squared = returns**2 - np.mean(returns**2)
    denom = np.dot(squared, squared)
    return np.array([np.dot(squared[k:], squared[:-k]) / denom for k in range(1, max_lag + 1)])


MAX_LAG = 48
sim_returns = garch_return_path(len(btc_returns), np.random.default_rng(SEED))

realised_vol = (
    pl.DataFrame({"timestamp": btc_bars["timestamp"][1:], "ret": btc_returns})
    .with_columns(pl.col("ret").rolling_std(window_size=24).alias("vol"))
    .drop_nulls()
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=[
        f"Realised {CALIBRATION_SYMBOL} volatility (24-hour rolling)",
        "Autocorrelation of squared returns",
    ],
)
fig.add_trace(
    go.Scatter(
        x=realised_vol["timestamp"],
        y=realised_vol["vol"] * 100,
        line=dict(color=COLORS["blue"], width=1),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=list(range(1, MAX_LAG + 1)),
        y=squared_return_acf(btc_returns, MAX_LAG),
        name=f"{CALIBRATION_SYMBOL} hourly",
        line=dict(color=COLORS["blue"], width=2),
    ),
    row=1,
    col=2,
)
fig.add_trace(
    go.Scatter(
        x=list(range(1, MAX_LAG + 1)),
        y=squared_return_acf(sim_returns, MAX_LAG),
        name="GARCH simulator",
        line=dict(color=COLORS["amber"], width=2, dash="dash"),
    ),
    row=1,
    col=2,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=2)
fig.update_yaxes(title_text="Hourly volatility (%)", row=1, col=1)
fig.update_xaxes(title_text="Date", row=1, col=1)
fig.update_yaxes(title_text="Autocorrelation", row=1, col=2)
fig.update_xaxes(title_text="Lag (hours)", row=1, col=2)
fig.update_layout(
    title="Volatility clusters in the market data, and the simulator keeps it",
    height=420,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Two panels. Left: a 24-hour rolling standard deviation of hourly BTCUSDT returns over the sample, showing long quiet stretches broken by clusters of high volatility. Right: the autocorrelation of squared returns at lags of one to forty-eight hours for the market data and for one simulated GARCH path, both staying well above zero across the whole range.",
)

# %% [markdown]
# 在两条序列中，平方收益的自相关都会在数十个小时内保持为正，这正是智能体所需
# 市场应有的特征。这也是该模拟器唯一保留的特征：给定当前方差，下一期收益围绕
# 零值抽取，因此无论波动状态如何，其期望值都为零。再加上非负交易成本，该环境
# 中没有任何策略能获得正的期望奖励。某策略在评估结束时收益为正，是抽样波动
# 所致；波动状态真正能够改变的是策略承担的风险敞口大小及其调整成本，而不是
# 收益的正负。

# %% [markdown]
# <a id="2-the-trading-environment"></a>
#
# ## 2. 交易环境
#
# 环境是一个 Gymnasium `Env`，包含三个离散行动：做空（-1）、空仓（0）和做多
# （+1），观测包含五个元素。其中两项设计决策比其余部分更重要。
#
# **奖励归于此前已持有的仓位。** 在 $t$ 步，智能体看到刚刚发生的收益 $r_t$。
# 它获得的奖励是 $p_{t-1} r_t$，即*前一步*所选仓位取得的收益，扣除任何仓位
# 变动的成本。当前采取的行动从 $t+1$ 步起生效。若不遵守这一顺序，智能体就能
# 根据已经观察到的收益采取行动，形成前视偏差，使模拟交易结果失去意义。
#
# **将观测缩放到相近的数量级。** 小时收益只占百分比的一小部分；采用默认权重
# 初始化的神经网络处理数量级为 1 的输入，远好于处理小三个数量级的输入。因此，
# 波动率和动量特征进入观测前会乘以 10，这不会改变其信息含量。

# %% [markdown]
# <a id="the-observation"></a>
#
# ### 观测


# %%
def build_observation(returns: np.ndarray, idx: int, position: int) -> np.ndarray:
    """构造 idx 步的五元素观测，不使用 idx 之后的收益。"""
    ret = returns[idx]
    ret_lag = returns[idx - 1] if idx > 0 else 0.0
    vol = np.std(returns[max(0, idx + 1 - VOL_WINDOW) : idx + 1])
    mom = np.sum(returns[max(0, idx + 1 - MOM_WINDOW) : idx + 1])
    return np.array([ret, ret_lag, vol * 10, mom * 10, position], dtype=np.float32)


# %% [markdown]
# 五个元素分别是当前收益、前一期收益、最近 `VOL_WINDOW` 期收益的标准差、最近
# `MOM_WINDOW` 期收益之和，以及当前持有的仓位。每个窗口都在 `idx` 处结束，
# 因此观测中不会包含当前步之后的信息。

# %% [markdown]
# <a id="the-environment"></a>
#
# ### 环境


# %%
class SimpleTradingEnv(gym.Env):
    """基于模拟 GARCH 收益路径的三行动交易环境。"""

    def __init__(
        self,
        n_steps: int = STEPS_PER_EPISODE,
        trading_cost_bps: float = TRADING_COST_BPS,
        seed: int | None = None,
    ):
        super().__init__()
        self.n_steps, self.trading_cost = n_steps, trading_cost_bps / 10_000
        self.rng = np.random.default_rng(seed)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.returns = garch_return_path(self.n_steps, self.rng)
        self.step_idx, self.position, self.nav = 1, 0, 1.0
        return build_observation(self.returns, self.step_idx, self.position), {}

    def step(self, action: int):
        reward_position = self.position  # 前一步选择的仓位；该仓位获得本期收益 r_t
        new_position = action - 1
        trade = abs(new_position - reward_position)
        strategy_return = reward_position * self.returns[self.step_idx] - trade * self.trading_cost

        self.position = new_position
        self.nav *= 1 + strategy_return
        self.step_idx += 1

        terminated = self.step_idx >= self.n_steps - 1
        info = dict(
            nav=self.nav,
            reward_position=reward_position,
            next_position=new_position,
            strategy_return=strategy_return,
            trade=trade,
        )
        obs = build_observation(self.returns, self.step_idx, self.position)
        return obs, strategy_return * 100, terminated, False, info


# %% [markdown]
# 奖励采用百分数形式的单步收益，而非小数比例。奖励尺度会改变每次梯度更新的
# 实际幅度；原始小时收益过小，在此处设定的预算内，Stable-Baselines3 的默认
# 学习率几乎无法取得进展。

# %% [markdown]
# <a id="3-train-the-three-algorithms"></a>
#
# ## 3. 训练三种算法
#
# 三种算法的学习信号来源各不相同。
#
# **DQN** 是*基于价值*且*离策略*的方法。它学习动作价值函数 $Q(s, a)$，表示
# 在状态 $s$ 采取行动 $a$、此后采取贪心行为时的期望折扣奖励，并选择价值最高
# 的行动。由于可根据任何过去的状态转移更新 $Q$，DQN 会将经验存入回放缓冲区
# 并重复使用。这就是*离策略*的含义，也解释了为何它每取得一定进展所需的新
# 环境步数更少。
#
# **PPO** 是*actor-critic*且*同策略*方法。它显式维护一个策略，通过策略梯度步
# 直接更新策略，并仅使用学得的价值函数降低梯度的方差。同策略表示每批经验均由
# 当前策略采集，并在使用后丢弃。PPO 的关键设计是裁剪目标：如果某次更新会使
# 行动概率偏离采集数据时所用策略超过 `clip_range`，更新幅度便会受到截断，从而
# 保持稳定。
#
# **A2C** 采用同一种 actor-critic 思路，但没有裁剪，并根据很短的轨迹更新。它
# 成本较低、稳定性也较弱。本例纳入 A2C 是因为动作空间为离散型：通常作为
# actor-critic 参照方法的 SAC 需要连续动作。
#
# 三者使用相同环境、随机种子和预算。每种算法各自使用独立的环境实例，避免一种
# 算法的训练推进了下一种算法启动时的随机状态。


# %%
def make_env(seed: int):
    """返回一个新环境工厂，并设置随机种子以复现价格路径。"""

    def _init():
        return SimpleTradingEnv(
            n_steps=STEPS_PER_EPISODE, trading_cost_bps=TRADING_COST_BPS, seed=seed
        )

    return _init


# 此处的 MLP 策略只有几千个参数。对于这么小的网络，将一批数据传到 GPU 的成本
# 高于实际计算成本，因此使用 CPU 更快。
model_dqn = DQN(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=1e-4,
    buffer_size=10_000,
    batch_size=64,
    gamma=0.99,
    exploration_fraction=0.3,
    exploration_final_eps=0.05,
    device="cpu",
    seed=SEED,
    verbose=0,
)
model_ppo = PPO(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    device="cpu",
    seed=SEED,
    verbose=0,
)
model_a2c = A2C(
    "MlpPolicy",
    DummyVecEnv([make_env(seed=SEED)]),
    learning_rate=7e-4,
    n_steps=5,
    gamma=0.99,
    device="cpu",
    seed=SEED,
    verbose=0,
)

# %%
models = {"DQN": model_dqn, "PPO": model_ppo, "A2C": model_a2c}
for name, model in models.items():
    print(f"Training {name} for {TOTAL_TIMESTEPS:,} steps...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
print("Training complete")

# %% [markdown]
# <a id="4-evaluate-on-held-out-episodes"></a>
#
# ## 4. 在留出回合上评估
#
# 使用同一组明确列出的回合随机种子为每个策略评分，因此三者面对完全相同的价格
# 路径，形成配对比较。每个随机种子都会创建新的 `DummyVecEnv`，避免一个策略的
# 评估推进了下一个策略启动时的随机状态。

# %%
eval_seeds = list(range(123, 123 + EVAL_EPISODES))
episode_rewards = {}

for name, model in models.items():
    rewards = []
    for seed in eval_seeds:
        eval_env = DummyVecEnv([make_env(seed=seed)])
        mean_reward, _ = evaluate_policy(model, eval_env, n_eval_episodes=1, deterministic=True)
        rewards.append(float(mean_reward))
    episode_rewards[name] = np.array(rewards)
    print(
        f"{name}: {np.mean(rewards):+.2f} mean, {np.std(rewards):.2f} std over {EVAL_EPISODES} episodes"
    )

# %% [markdown]
# <a id="reward-against-episode-to-episode-spread"></a>
#
# ### 奖励与回合间离散程度
#
# 柱高为刚才列出的平均值，误差线表示十个回合奖励的一个标准差。柱间差异是否
# 值得解读，要结合这一离散程度判断。

# %%
fig = go.Figure(
    go.Bar(
        x=list(episode_rewards),
        y=[float(np.mean(r)) for r in episode_rewards.values()],
        error_y=dict(
            type="data",
            array=[float(np.std(r)) for r in episode_rewards.values()],
            color=COLORS["neutral"],
        ),
        marker=dict(color=COLORS["blue"]),
    )
)
fig.update_layout(
    title="Mean reward across held-out episodes, with one standard deviation",
    xaxis_title="Algorithm",
    yaxis_title="Episode reward",
    height=400,
)
show_plotly_with_alt(
    fig,
    "A bar per algorithm giving its mean reward over the held-out evaluation episodes, with a whisker of one standard deviation of the per-episode rewards. The whiskers are long relative to the differences between the bar heights.",
)

# %% [markdown]
# <a id="5-what-the-policies-actually-do"></a>
#
# ## 5. 策略的实际行为
#
# 每个策略只有一个平均奖励数值。为观察其背后的行为，每个策略都会在一个共同
# 回合上再运行一次，并记录完整轨迹：每步收益对应的仓位、为下一步选择的仓位、
# 奖励以及净值（**NAV**，即一单位资本按单步收益复利后的价值）。


# %%
def run_episode(model, env) -> dict:
    """运行一个确定性回合并收集完整轨迹。"""
    obs, done = env.reset(), False
    reward_positions, chosen_positions, rewards, navs, total_trades = [], [], [], [1.0], 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        reward_positions.append(info[0]["reward_position"])
        chosen_positions.append(info[0]["next_position"])
        rewards.append(float(reward[0]))
        navs.append(info[0]["nav"])
        total_trades += info[0]["trade"]

    return {
        "reward_positions": np.array(reward_positions),
        "chosen_positions": np.array(chosen_positions),
        "rewards": np.array(rewards),
        "navs": np.array(navs),
        "final_nav": navs[-1],
        "total_reward": float(np.sum(rewards)),
        "total_trades": int(total_trades),
    }


DIAGNOSTIC_SEED = 456
trajectories = {
    name: run_episode(model, DummyVecEnv([make_env(seed=DIAGNOSTIC_SEED)]))
    for name, model in models.items()
}

# %% [markdown]
# <a id="the-trajectories-side-by-side"></a>
#
# ### 并列查看轨迹
#
# 三个面板都来自同一个回合，因此收益序列完全相同，图中各条线的差异都来自策略。

# %%
styles = {
    "DQN": {"color": COLORS["blue"], "dash": "solid", "pattern": "/"},
    "PPO": {"color": COLORS["amber"], "dash": "dash", "pattern": "x"},
    "A2C": {"color": COLORS["neutral"], "dash": "dot", "pattern": "."},
}

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Net asset value", "Position earning the step return", "Cumulative reward"],
    vertical_spacing=0.08,
)
for name, traj in trajectories.items():
    style = dict(color=styles[name]["color"], dash=styles[name]["dash"], width=2)
    fig.add_trace(
        go.Scatter(y=traj["navs"], name=name, line=style, legendgroup=name),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=traj["reward_positions"], line=style, legendgroup=name, showlegend=False),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(y=np.cumsum(traj["rewards"]), line=style, legendgroup=name, showlegend=False),
        row=3,
        col=1,
    )

fig.add_hline(y=1.0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=1)
fig.update_yaxes(title_text="NAV (start = 1.0)", row=1, col=1)
fig.update_yaxes(title_text="Position", tickvals=[-1, 0, 1], row=2, col=1)
fig.update_yaxes(title_text="Cumulative reward", row=3, col=1)
fig.update_xaxes(title_text="Step (hours)", row=3, col=1)
fig.update_layout(
    title="NAV, position and cumulative reward on one shared episode",
    height=800,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Three stacked panels sharing a step axis, one line per algorithm on the same episode: net asset value starting at one, the position earning each step's return between minus one and plus one, and cumulative reward.",
)

# %% [markdown]
# <a id="the-distribution-of-chosen-positions"></a>
#
# ### 所选仓位的分布
#
# 当两个策略的线条重合时，上方中间的面板便难以阅读。统计每个策略在各仓位停留
# 的步数，可以表达同样的信息，同时避免线条重叠；这一诊断指标可区分仍在交易的
# 策略和固定在单一仓位、不再变动的策略。

# %%
fig = go.Figure()
for name, traj in trajectories.items():
    chosen = traj["chosen_positions"]
    fig.add_trace(
        go.Bar(
            x=["Short (-1)", "Flat (0)", "Long (+1)"],
            y=[int(np.sum(chosen == v)) for v in (-1, 0, 1)],
            name=name,
            marker=dict(
                color=styles[name]["color"],
                pattern=dict(shape=styles[name]["pattern"]),
                line=dict(color=COLORS["neutral"], width=0.5),
            ),
        )
    )
fig.update_layout(
    title="Steps spent in each position over one episode, by algorithm",
    xaxis_title="Chosen position",
    yaxis_title="Steps",
    barmode="group",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Grouped bars counting how many steps of one episode each algorithm spent short, flat and long.",
)

# %% [markdown]
# <a id="trajectory-summary"></a>
#
# ### 轨迹摘要
#
# `Turnover` 统计一个回合内仓位变动的单位数：从不调整的策略数值为零；每步都在
# 多头和空头之间翻转的策略，数值为回合长度的两倍。

# %%
pl.DataFrame(
    [
        {
            "Algorithm": name,
            "Final NAV": round(traj["final_nav"], 4),
            "Total reward": round(traj["total_reward"], 2),
            "Distinct positions used": int(np.unique(traj["chosen_positions"]).size),
            "Turnover": traj["total_trades"],
        }
        for name, traj in trajectories.items()
    ]
)

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 主要结论
#
# 三种算法使用相同的随机种子列表评分，因此每一对奖励序列都按回合一一匹配，
# 可以在回合内计算差值。根据这些差值得到的配对标准误才是正确的判断依据，因为
# 无论两组数据的协方差正负如何，该标准误都会将其纳入。配对比较*不保证*区间
# 更窄：差值方差会因配对而改变 $-2\,\mathrm{cov}(a, b)$。两组结果同向变动时，
# 匹配会降低方差；反向变动时则会提高方差。同一价格路径下持有相反仓位的两个
# 策略便会反向变动。因此，也会同时报告独立样本标准误；它不用于推断，而是用来
# 显示匹配改变了多少。

# %%
switch_counts = {
    name: int(np.count_nonzero(np.diff(traj["chosen_positions"])))
    for name, traj in trajectories.items()
}
distinct_positions = {
    name: int(np.unique(traj["chosen_positions"]).size) for name, traj in trajectories.items()
}
highest_mean = max(episode_rewards, key=lambda name: episode_rewards[name].mean())


def comparison_row(reference: str, other: str) -> str:
    """比较两种策略分组的一行结果，并列给出配对和非配对标准误。"""
    a, b = episode_rewards[reference], episode_rewards[other]
    difference = a - b
    n = difference.size
    paired_se = float(difference.std(ddof=1) / np.sqrt(n))
    unpaired_se = float(np.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n))
    correlation = float(np.corrcoef(a, b)[0, 1])
    return (
        f"- **{reference}** minus **{other}**: {difference.mean():+.2f} per episode. "
        f"Paired standard error {paired_se:.2f}, treating the arms as independent {unpaired_se:.2f}; "
        f"the two reward series correlate {correlation:+.2f}."
    )


paired_lines = "\n".join(
    comparison_row(highest_mean, name) for name in episode_rewards if name != highest_mean
)
behaviour_lines = "\n".join(
    f"- **{name}** used {distinct_positions[name]} of the three positions and changed position "
    f"{switch_counts[name]} times over the diagnostic episode."
    for name in models
)

display(
    Markdown(f"""
**Size a difference before reading it.** **{highest_mean}** reaches the highest mean reward
over the {EVAL_EPISODES} held-out episodes. Every algorithm was scored on the same seeds, so
the difference to each of the others can be taken episode by episode:

{paired_lines}

The paired standard error is the one to size each difference with: the episodes are matched,
so it already accounts for the covariance between the arms whichever way that covariance
points. The independent-samples figure is beside it to show what the matching did. Where the
correlation is negative - two policies sitting on opposite sides of the same price path -
matching widens the interval rather than narrowing it, which is a fact about these policies
worth seeing rather than a reason to use the other number. None of these means is a claim
about which algorithm learned a better policy. What the mean reward cannot tell you at all is
what each policy does:

{behaviour_lines}

**The diagnostic that separates them is the position distribution.** A policy that settles
on one position has stopped responding to its observation, and it will keep collecting a
respectable average reward for as long as that position happens to suit the market. Plotting
which actions a policy actually takes is the cheapest check that catches it, and it applies
to any RL agent whose action space is small enough to enumerate.

**Match the algorithm to the action space before anything else.** DQN needs discrete
actions because it maximises over them; the actor-critic methods do not, which is why the
execution and hedging notebooks that follow use PPO on continuous action spaces.

### Known limitations

- The simulator has no predictable drift, so there is no policy that could earn a
  consistent directional profit. What is being compared is how the three algorithms behave
  in a market that offers no edge, not how well they find one.
- A single seed per algorithm is one draw from a training distribution that is known to be
  wide for all three methods. Distinguishing the algorithms rather than the seeds would need
  repeated training runs, which is beyond this notebook's budget.
- Fills are assumed at the simulated return with a fixed linear cost, so there is no
  market impact, no partial fill and no latency. Section 21.8 and
  `07_backtest_with_impact` take up what changes when those assumptions are dropped.

**Next**: `02_optimal_execution_ppo` applies PPO to a continuous action space, where the
agent chooses how much of a parent order to trade at each step.
""")
)
