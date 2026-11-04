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
# <a id="market-making-with-ppo"></a>
#
# # 使用 PPO 进行做市
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 做市商同时报出买价和卖价，买卖两边都成交时便可赚取价差。困难在于两边的成交
# 并不均衡：买方连续成交会使做市商持有空头，卖方连续成交则会使其持有多头，
# 由此形成的仓位会暴露于下一次价格变动。每次报价决策都要在预期价差收益和可能
# 积累的库存之间权衡。
#
# 本 Notebook 训练 PPO 智能体进行这种权衡：每一步决定报价相对于中间价的偏移量，
# 以及价差宽度。随后将其与三条已经编码了教材式库存响应的固定规则比较。环境对
# 所有报价都应用这一响应，既包括智能体的报价，也包括固定规则的报价。因此，这项
# 比较聚焦于一个范围明确、可回答的问题：学习得到的报价偏移和可在回合中变化的
# 价差宽度，为已经内置的库存响应增加了什么？
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 编写一个做市环境，使报价离中间价越远，成交概率越低，并解释这一项假设如何
#   形成价差与成交率之间的权衡。
# - 根据库存仓位和波动率估计值计算保留价格，并说明保留价格会将做市商报价推向
#   哪个方向，以及原因。
# - 在报价偏移和价差宽度组成的网格上训练离散动作 PPO 智能体，归一化观测和奖励，
#   并解释归一化可以防止优化器受到什么影响。
# - 在配对回合上将学习策略与固定规则进行比较，用标准误衡量差异，并说明为何
#   对相同的两个策略进行非配对比较会得到错误的标准误。
# - 根据报价偏移与报价发布时库存仓位的关系图，读出策略对库存的响应。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.5 节，*应用二：做市*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 第 18 章关于交易成本的内容，涉及价差作为即时成交成本。
# - `market_making_env`，包含环境、报价几何结构和成交模型。
# - `rl_calibration.CryptoMarketCalibrator`，使用 `BTCUSDT` 小时 bar 拟合 GARCH(1,1)
#   波动率过程。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""使用 PPO 做市：学习报价策略，并与保留价格规则比较。"""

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

from market_making_env import MarketMakingDynamics, MarketMakingEnv
from rl_calibration import CryptoMarketCalibrator
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
CALIBRATION_SYMBOL = "BTCUSDT"  # 拟合波动率过程所用的标的
EPISODE_LENGTH = 500  # 每个回合的报价步数
TOTAL_TIMESTEPS = 300_000  # PPO 训练时可使用的环境步数
EVAL_EPISODES = 240  # 对各策略评分所用的回合数
INVENTORY_LIMIT = 100  # 做市商停止增加该侧仓位报价的持仓界限
LAMBDA_INVENTORY = 0.001  # 归一化库存平方惩罚的权重
LEARNING_RATE = 3e-4
EVAL_SEED_BASE = 1000  # 首个评估随机种子，其余种子依次递增
VIZ_SEED = 999  # 行为图表中抽取的单个回合所用随机种子
SEED = 314

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-quoting-grid"></a>
#
# ### 报价网格
#
# 智能体的行动由九种组合构成：三档**报价偏移**和三档**价差乘数**。报价偏移会将
# 两个报价的中心从保留价格处移开。负向偏移会同时下调两边的报价，降低买单成交的
# 可能性、提高卖单成交的可能性，从而减少多头仓位。价差乘数则围绕该中心扩大或
# 缩小两边报价，在成交率和单次成交收入之间进行权衡。

# %%
SKEW_LEVELS = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
SPREAD_MULTIPLIERS = np.array([0.8, 1.0, 1.25], dtype=np.float32)
RL_LABEL = "PPO"

display(
    Markdown(f"""
- **Episode**: {EPISODE_LENGTH} quoting steps. Whatever inventory is left at the end is
  liquidated at a half-spread cost, so a strategy cannot hide a position by holding it.
- **Inventory limit**: {INVENTORY_LIMIT} units. Beyond it the side of the book that would grow
  the position stops quoting, which caps the risk but also caps the income.
- **Inventory penalty**: {LAMBDA_INVENTORY} per unit of squared normalised inventory, charged
  every step. At the limit that is {LAMBDA_INVENTORY} of the price per step; at half the limit
  it is a quarter of that.
- **Skew levels**: {", ".join(f"{value:g}" for value in SKEW_LEVELS)}, in units of a quarter of
  one standard deviation of the price.
- **Spread multipliers**: {", ".join(f"{value:g}" for value in SPREAD_MULTIPLIERS)}, applied to
  a half-spread that already widens with volatility.
- **Learning budget**: {TOTAL_TIMESTEPS:,} steps, about
  {TOTAL_TIMESTEPS / EPISODE_LENGTH:,.0f} episodes.
- **Evaluation**: {EVAL_EPISODES} episodes on seeds {EVAL_SEED_BASE} to
  {EVAL_SEED_BASE + EVAL_EPISODES - 1}, run by every strategy.
""")
)

# %% [markdown]
# <a id="1-the-volatility-process"></a>
#
# ## 1. 波动率过程
#
# 做市商面对模拟价格路径而非记录下来的价格路径报价，因为它自身的成交必须取决于
# 报价位置。价格路径的波动率遵循 **GARCH(1,1)** 过程，其系数根据永续合约小时
# 收益拟合，因此模拟市场保留了真实市场的波动聚类特征：大幅变动会抬高下一次
# 变动的方差，而方差会缓慢衰减。
#
# $$\sigma_t^2 = \omega + \alpha \, \varepsilon_{t-1}^2 + \beta \, \sigma_{t-1}^2$$
#
# 波动率在这里有两方面作用。首先，它决定价格可能朝不利于累积仓位的方向变动
# 多少。其次，它直接进入报价几何结构：半价差随波动率扩大，因此做市商恰好会在
# 即时成交价值更高时收取更多即时成交费用。

# %%
calibrator = CryptoMarketCalibrator(CALIBRATION_SYMBOL)
source_bars = calibrator.load_data()
garch = calibrator.fit_garch()

if not all(np.isfinite([garch.alpha, garch.beta, garch.omega, garch.unconditional_vol])):
    raise ValueError("Calibrated GARCH parameters contain NaN or Inf")

MM_DYNAMICS = MarketMakingDynamics(
    garch_omega=garch.omega,
    garch_alpha=garch.alpha,
    garch_beta=garch.beta,
    unconditional_vol=garch.unconditional_vol,
    skew_levels=tuple(float(value) for value in SKEW_LEVELS),
    spread_multipliers=tuple(float(value) for value in SPREAD_MULTIPLIERS),
)

# %%
display(
    Markdown(f"""
Fitted on **{source_bars.height:,}** hourly `{CALIBRATION_SYMBOL}` bars,
{source_bars["timestamp"].min():%Y-%m-%d} to {source_bars["timestamp"].max():%Y-%m-%d}.

| Coefficient | Value | What it controls |
|---|---|---|
| $\\alpha$ | {garch.alpha:.4f} | reaction of the variance to the last return |
| $\\beta$ | {garch.beta:.4f} | share of the previous variance carried forward |
| $\\omega$ | {garch.omega:.2e} | constant fixing the long-run variance |
| unconditional volatility | {garch.unconditional_vol:.4f} | per-step standard deviation |
""")
)

# %% [markdown]
# <a id="2-the-market-making-environment"></a>
#
# ## 2. 做市环境
#
# <a id="what-the-maker-sees-and-does"></a>
#
# ### 做市商观察和采取的行动
#
# 观测包含六个数值：库存占其上限的比例、最近一次价格变动、当前波动率、
# **订单失衡**、回合剩余比例，以及做市商当前报价的宽度。订单失衡是 $[-1, 1]$
# 范围内的均值回复序列，用来代表到达订单带来的压力：它会小幅推动价格，并提高
# 订单流正在冲击的一侧的成交概率。
#
# <a id="the-reservation-price"></a>
#
# ### 保留价格
#
# 持有多头仓位的做市商希望减少卖出成交、增加买入成交。通常用**保留价格**表达
# 这种意图：将中间价朝不利于当前库存的方向移动，
#
# $$p^r_t = p_t \left(1 - \frac{q_t}{q_{\max}} \, \sigma_t \right)$$
#
# 其中 $q_t$ 为库存，$q_{\max}$ 为库存上限。多头仓位会同时下调两个报价，因此卖价
# 更接近市场、较容易成交，买价则更远、较不容易成交。本 Notebook 中的三种固定
# 基准都恰好以此价格为中心对称报价，只是价差宽度不同；它们与智能体的唯一区别是
# 自身不会再增加额外的报价偏移。
#
# <a id="how-a-quote-fills"></a>
#
# ### 报价如何成交
#
# 限价单与中间价相距 $d$ 时，在每一步中的成交概率为
#
# $$P(\text{fill}) = 1 - \exp\!\left(-\lambda \, e^{-\kappa d / s} \, m\right)$$
#
# 其中，$s$ 为基础价差，$\lambda$ 为到达率，$\kappa$ 为对距离的敏感度；在订单流
# 冲击的一侧，失衡因子 $m$ 大于 1。这就是权衡的全部内容：报价越紧，成交越频繁，
# 但单次成交收入越低；报价越宽则相反。乘数 $m$ 体现了**逆向选择**：做市商更
# 可能在市场价格正离其报价越来越远的一侧成交。
#
# <a id="the-reward"></a>
#
# ### 奖励
#
# $$r_t = \Delta W_t - \lambda_q \left(\frac{q_t}{q_{\max}}\right)^2 p_{t+1}$$
#
# 其中 $W_t$ 为**盯市财富**，即现金加上按下一期价格计值的库存。惩罚项会对
# 任何持仓施加惩罚，从而避免策略将累积库存视为免费的选择权。回合结束时，剩余库存会
# 按半价差成本清算，该成本计入最后一步的奖励。

# %% [markdown]
# <a id="one-episode-of-the-market-the-maker-quotes-into"></a>
#
# ### 做市商面对的一个市场回合
#
# 任何策略运行之前，先查看单个随机种子生成的路径：中间价、使报价扩大的条件
# 波动率，以及影响两侧成交倾向的订单失衡。

# %%
sample_env = MarketMakingEnv(
    episode_length=EPISODE_LENGTH,
    inventory_limit=INVENTORY_LIMIT,
    lambda_inventory=LAMBDA_INVENTORY,
    dynamics=MM_DYNAMICS,
    seed=VIZ_SEED,
)
sample_env.reset(seed=VIZ_SEED)

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Mid price", "Conditional volatility", "Order imbalance"],
    vertical_spacing=0.08,
)
steps = list(range(EPISODE_LENGTH))
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.prices[:EPISODE_LENGTH],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.volatilities * 100,
        line=dict(color=COLORS["copper"], width=2),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=steps,
        y=sample_env.imbalances,
        line=dict(color=COLORS["amber"], width=2),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=3, col=1)
fig.update_yaxes(title_text="Price", row=1, col=1)
fig.update_yaxes(title_text="Volatility (%)", row=2, col=1)
fig.update_yaxes(title_text="Imbalance", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
fig.update_layout(
    title="One simulated episode: price, volatility and order imbalance",
    height=700,
)
show_plotly_with_alt(
    fig,
    "Three stacked panels over one 500-step episode: the simulated mid price, the conditional volatility driving it, and the mean-reverting order imbalance oscillating around zero.",
)

# %% [markdown]
# <a id="3-train-the-ppo-agent"></a>
#
# ## 3. 训练 PPO 智能体
#
# <a id="why-the-observations-and-rewards-are-normalised"></a>
#
# ### 为什么要归一化观测和奖励
#
# 六个观测分量的尺度差异很大，而单步奖励又受少数几次库存价值的大幅变动主导。
# 这两点都会给策略梯度优化器带来困难：未归一化的观测会使第一层各输入的梯度
# 极不均衡，重尾奖励则会导致优势估计剧烈波动。`VecNormalize` 为观测和奖励维护
# 滚动均值与方差，并裁剪标准化后的数值，使策略看到平稳的输入分布。滚动统计量是
# 训练所得策略的一部分：评估时若不应用这些统计量，就会向网络输入它从未见过的
# 分布。


# %%
def make_env(seed: int):
    """返回一个采用本 Notebook 参数的做市环境工厂。"""

    def _init():
        return MarketMakingEnv(
            episode_length=EPISODE_LENGTH,
            inventory_limit=INVENTORY_LIMIT,
            lambda_inventory=LAMBDA_INVENTORY,
            dynamics=MM_DYNAMICS,
            seed=seed,
        )

    return _init


train_env = VecNormalize(
    DummyVecEnv([make_env(seed=SEED)]),
    norm_obs=True,
    norm_reward=True,
    clip_obs=10.0,
    clip_reward=10.0,
    gamma=0.99,
)

# %% [markdown]
# <a id="the-policy"></a>
#
# ### 策略
#
# Actor 和 critic 各自使用包含两层、每层 64 个隐藏单元的网络，足以处理六元素
# 观测和九种行动。熵奖励可避免策略尚未尝试其他行动就过早定在九种行动之一；在
# 此环境中，最容易诱使策略提前锁定的是最宽价差，它几乎没有风险，但也几乎没有
# 收入。

# %%
model = PPO(
    "MlpPolicy",
    train_env,
    learning_rate=LEARNING_RATE,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    clip_range=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    seed=SEED,
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), ortho_init=True),
    device="cpu",  # 在 SB3 中，两层各 64 单元的 MLP 用 CPU 运行比 GPU 更快
    verbose=0,
)

# %%
print(f"Training PPO for {TOTAL_TIMESTEPS:,} steps...")
model.learn(total_timesteps=TOTAL_TIMESTEPS)
print("Training complete")

# %% [markdown]
# <a id="4-evaluate-against-the-reservation-price-rules"></a>
#
# ## 4. 与保留价格规则比较
#
# 三种基准都围绕保留价格对称报价，并使用三档可选价差宽度。它们已实现了库存响应，
# 因此它们与智能体之间的差异体现了智能体额外增加的部分：根据观测逐步选择报价偏移，
# 以及在回合中改变价差宽度。
#
# 每个回合中，所有策略都在相同随机种子下运行，因此四种策略面对相同的价格路径、
# 波动率和订单失衡序列。下方是配对比较。随机种子会传给回合运行器，而非预先设在
# 环境上，这样配对关系由调用本身决定，不受重置顺序影响。


# %%
def encode_action(skew_idx: int, spread_idx: int) -> int:
    """将（偏移、价差）索引对映射为环境中的离散行动索引。"""
    return skew_idx * len(SPREAD_MULTIPLIERS) + spread_idx


def run_episode(
    env_instance: MarketMakingEnv,
    seed: int,
    model: PPO | None = None,
    fixed_action: int | None = None,
    vec_normalize: VecNormalize | None = None,
) -> dict:
    """使用指定随机种子运行一个回合，由训练策略或固定行动驱动。"""
    obs, _ = env_instance.reset(seed=seed)
    done = False

    while not done:
        if model is not None:
            observation = np.array([obs])
            if vec_normalize is not None:
                observation = vec_normalize.normalize_obs(observation)
            action, _ = model.predict(observation, deterministic=True)
            action = action[0]
        else:
            action = fixed_action

        obs, _, terminated, truncated, info = env_instance.step(action)
        done = terminated or truncated

    return {
        "final_wealth": float(info["wealth"]),
        "terminal_inventory": int(info["terminal_inventory"]),
        "n_trades": env_instance.n_trades,
        "history": env_instance.history,
    }


# %% [markdown]
# 评估前会冻结归一化统计量，因此每个回合都依据策略训练时见过的相同输入分布评分。
# 同时关闭奖励归一化，因为报告的财富必须使用环境本身的单位。

# %%
train_env.training = False
train_env.norm_reward = False

BASELINE_ACTIONS = {
    "Reservation + Tight Spread": encode_action(skew_idx=1, spread_idx=0),
    "Reservation + Base Spread": encode_action(skew_idx=1, spread_idx=1),
    "Reservation + Wide Spread": encode_action(skew_idx=1, spread_idx=2),
}
REFERENCE_BASELINE = "Reservation + Base Spread"

results = {RL_LABEL: []} | {name: [] for name in BASELINE_ACTIONS}

for i in range(EVAL_EPISODES):
    episode_seed = EVAL_SEED_BASE + i
    test_env = MarketMakingEnv(
        episode_length=EPISODE_LENGTH,
        inventory_limit=INVENTORY_LIMIT,
        lambda_inventory=LAMBDA_INVENTORY,
        dynamics=MM_DYNAMICS,
        seed=episode_seed,
    )
    results[RL_LABEL].append(
        run_episode(test_env, seed=episode_seed, model=model, vec_normalize=train_env)
    )
    for name, action in BASELINE_ACTIONS.items():
        results[name].append(run_episode(test_env, seed=episode_seed, fixed_action=action))

print(f"Evaluated {len(results)} strategies over {EVAL_EPISODES} paired episodes")

# %% [markdown]
# <a id="5-how-each-strategy-reached-its-result"></a>
#
# ## 5. 各策略如何取得结果
#
# 期末库存和交易次数描述的是达到结果的过程，而非结果本身，因此仍以表格呈现；
# 财富比较则放在下方的图中。

# %%
summary_records = [
    {
        "strategy": name,
        "mean_final_wealth": float(np.mean([r["final_wealth"] for r in runs])),
        "std_final_wealth": float(np.std([r["final_wealth"] for r in runs])),
        "avg_abs_terminal_inventory": float(np.mean([abs(r["terminal_inventory"]) for r in runs])),
        "avg_trades": float(np.mean([r["n_trades"] for r in runs])),
    }
    for name, runs in results.items()
]

pl.DataFrame(
    [
        {
            "Strategy": row["strategy"],
            "Avg |terminal inventory|": round(row["avg_abs_terminal_inventory"], 1),
            "Avg trades per episode": round(row["avg_trades"]),
        }
        for row in summary_records
    ]
)

# %% [markdown]
# <a id="sizing-the-comparison"></a>
#
# ### 衡量比较差异
#
# 每回合平均财富的噪声较大，因此在其旁列出标准误，并以标准误为单位衡量策略间
# 差异。若没有这一尺度，比较结果看起来像是排名，但实际差异可能只是随机波动。
#
# 每个回合内所有策略都面对相同价格路径，因此样本是配对的；先按回合计算差异，
# 再求平均。若将两个均值视为独立样本，会得到错误的标准误，因为共同价格路径
# 对两组结果的影响会在差值中抵消。
#
# 参考基准会预先固定。若在本次运行中挑选表现最好的基准再进行检验，区间便会受到
# 选择过程影响。因此报告相对于全部三种基准的配对差异，让读者看到完整范围，而非
# 只看一个挑选出来的数值。


# %%
def paired_gap(baseline_name: str) -> tuple[float, float, float]:
    """返回与一种基准相比的逐回合平均财富差、其标准误和两组相关系数。"""
    learned = np.array([run["final_wealth"] for run in results[RL_LABEL]])
    baseline = np.array([run["final_wealth"] for run in results[baseline_name]])
    differences = learned - baseline
    standard_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
    return (
        float(differences.mean()),
        standard_error,
        float(np.corrcoef(learned, baseline)[0, 1]),
    )


RESOLUTION_SIGMA = 3.0  # 差异须超过的标准误倍数，超过后才判定为策略排序

ppo_summary = next(row for row in summary_records if row["strategy"] == RL_LABEL)
baseline_summary = [row for row in summary_records if row["strategy"] != RL_LABEL]
all_gaps = {name: paired_gap(name) for name in BASELINE_ACTIONS}
gap, gap_se, gap_corr = all_gaps[REFERENCE_BASELINE]
gap_sigma = abs(gap) / gap_se
direction = "above" if gap > 0 else "below"

# %% [markdown]
# <a id="the-comparison-as-a-figure"></a>
#
# ### 用图呈现比较结果
#
# 左侧面板给出每种策略在各回合财富的完整分布，因此可在均值旁直接看到离散程度，
# 而非将其隐藏。右侧面板给出相对于每种基准的配对差异，并在两侧各标出一个标准误，
# 以显示评估噪声的尺度。应根据这一尺度解读标记，而非只看零线：上方设定的阈值
# 只有在达到三个标准误时才判定排序，因此一至两个标准误的差异无法由当前回合数
# 得出结论。


# %%
def plot_wealth_comparison(results: dict, all_gaps: dict) -> go.Figure:
    """返回逐回合财富分布，以及相对于各基准的配对差值。"""

    def short(name: str) -> str:
        return name.replace("Reservation + ", "").replace(" Spread", "")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Episode wealth by strategy", "Paired gap to each baseline"),
        horizontal_spacing=0.12,
    )
    for name, runs in results.items():
        focal = name == RL_LABEL
        fig.add_trace(
            go.Box(
                y=[run["final_wealth"] for run in runs],
                name=short(name),
                boxmean=True,
                fillcolor=COLORS["blue"] if focal else COLORS["silver_muted"],
                line=dict(color=COLORS["blue"] if focal else COLORS["neutral"], width=1),
                marker=dict(color=COLORS["neutral"], size=3),
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    names = list(all_gaps)
    fig.add_trace(
        go.Scatter(
            x=[short(name) for name in names],
            y=[all_gaps[name][0] for name in names],
            error_y=dict(
                type="data",
                array=[all_gaps[name][1] for name in names],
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
    # 无论差值朝哪个方向，都确保零线位于面板范围内。
    low = min([0.0] + [all_gaps[name][0] - all_gaps[name][1] for name in names])
    high = max([0.0] + [all_gaps[name][0] + all_gaps[name][1] for name in names])
    pad = 0.15 * (high - low)
    fig.update_yaxes(title_text="Liquidated wealth (USD)", row=1, col=1)
    fig.update_yaxes(
        title_text="Learned minus baseline (USD)", range=[low - pad, high + pad], row=1, col=2
    )
    fig.update_xaxes(title_text="Strategy", row=1, col=1)
    fig.update_xaxes(title_text="Baseline rule", row=1, col=2)
    fig.update_layout(
        title=(
            "Episode wealth and the paired gap to each fixed rule"
            "<br><sup>Box: median and quartiles over evaluation episodes, dashed line at the "
            "mean. Right: paired gap with one standard error</sup>"
        ),
        height=440,
    )
    return fig


# %%
show_plotly_with_alt(
    plot_wealth_comparison(results, all_gaps),
    "Two panels. Left: a box per strategy over the liquidated wealth of each evaluation episode, the learned policy filled darker than the three fixed rules. Right: the mean paired wealth gap to each fixed rule as a marker with one standard error either side, against a dashed line at zero.",
)

# %%
gap_range = "; ".join(
    f"{name} {value:+.1f} USD ({value / standard_error:+.1f} SE)"
    for name, (value, standard_error, _) in all_gaps.items()
)
resolution = (
    "outside evaluation noise at the threshold set above"
    if gap_sigma >= RESOLUTION_SIGMA
    else "inside evaluation noise, so the ordering is not resolved at this episode count"
)
display(
    Markdown(f"""
Over {EVAL_EPISODES} evaluation episodes the learned policy earns mean liquidated wealth of
{ppo_summary["mean_final_wealth"]:.1f} USD, against
{min(row["mean_final_wealth"] for row in baseline_summary):.1f} to
{max(row["mean_final_wealth"] for row in baseline_summary):.1f} USD for the reservation-price
rules. Its wealth standard deviation is {ppo_summary["std_final_wealth"]:.1f} USD, against
{min(row["std_final_wealth"] for row in baseline_summary):.1f} to
{max(row["std_final_wealth"] for row in baseline_summary):.1f} USD for the rules.

Against the prespecified reference rule ("{REFERENCE_BASELINE}") the learned policy sits
{abs(gap):.1f} USD {direction} it, a paired gap of {gap_sigma:.1f} standard errors -
{resolution}. Episode wealth correlates {gap_corr:.2f} across the two arms, which is what makes
the pairing worth doing. The paired gap to each rule is: {gap_range}.

The sign of that gap is a property of this trained policy at seed {SEED}, not of PPO in general.
""")
)

# %% [markdown]
# <a id="6-what-the-learned-policy-does"></a>
#
# ## 6. 学得策略的行为
#
# 训练好的策略在一个回合中的运行情况：在同一时间轴上展示其累积库存、报价偏移
# 和由此产生的财富。

# %%
viz_env = MarketMakingEnv(
    episode_length=EPISODE_LENGTH,
    inventory_limit=INVENTORY_LIMIT,
    lambda_inventory=LAMBDA_INVENTORY,
    dynamics=MM_DYNAMICS,
    seed=VIZ_SEED,
)
viz_history = run_episode(viz_env, seed=VIZ_SEED, model=model, vec_normalize=train_env)["history"]

# %%
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Inventory", "Quote centre offset from mid", "Marked wealth"],
    vertical_spacing=0.08,
)
viz_steps = [h["step"] for h in viz_history]
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["inventory"] for h in viz_history],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["quote_offset_bps"] for h in viz_history],
        line=dict(color=COLORS["amber"], width=2),
        showlegend=False,
    ),
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=viz_steps,
        y=[h["wealth"] for h in viz_history],
        line=dict(color=COLORS["copper"], width=2),
        showlegend=False,
    ),
    row=3,
    col=1,
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=1, col=1)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"), row=2, col=1)
fig.update_yaxes(title_text="Units held", row=1, col=1)
fig.update_yaxes(title_text="Offset (bps)", row=2, col=1)
fig.update_yaxes(title_text="Wealth (USD)", row=3, col=1)
fig.update_xaxes(title_text="Step", row=3, col=1)
fig.update_layout(
    title="Inventory, quote offset and wealth over one episode",
    height=720,
)
show_plotly_with_alt(
    fig,
    "Three stacked panels over one episode under the learned policy: units of inventory held, the quote centre's offset from the mid in basis points, and marked wealth.",
)

# %% [markdown]
# <a id="7-which-part-of-the-inventory-response-is-the-policys"></a>
#
# ## 7. 库存响应中哪些部分来自策略
#
# `compute_quotes` 会将所有报价以保留价格为中心，无论是智能体还是三种固定规则。
# 因此，报价中心随着库存而移动，是环境按照保留价格规则运作的结果，并非策略学到
# 了什么的证据。智能体自身的贡献是额外叠加的报价偏移，
#
# $$\text{quote centre} - \text{reservation price}
#   = a_{\text{skew}} \cdot \tfrac{1}{4}\, \sigma_t \, p_t$$
#
# 当它选择中间档偏移时，该偏移为零。下方会同时绘出两项：市场实际看到的总报价偏移，
# 以及额外报价偏移分量；固定规则的这一分量恒为零。
#
# 解读这两项时，应将其与**报价发出时**持有的库存对照，而非同一行中成交后的仓位：
# 后者等于该库存加上报价之后成交的数量。若以成交后仓位为横轴，就会把部分答案
# 本身带入横轴。

# %%
policy_df = pl.DataFrame(
    [
        {
            "inventory": h["quote_inventory"],
            "quote_offset_bps": h["quote_offset_bps"],
            # 智能体所选的报价偏移，单位相同：报价中心相对于环境提供的保留价格的偏移。
            "skew_bps": (h["quote_center"] - h["reservation_price"])
            / max(h["mid_price"], 1e-6)
            * 10_000,
        }
        for run in results[RL_LABEL]
        for h in run["history"]
    ]
)

inv_min = int(policy_df["inventory"].min())
inv_max = int(policy_df["inventory"].max())
bin_edges = (
    np.array([inv_min - 1, inv_max + 1], dtype=float)
    if inv_min == inv_max
    else np.linspace(inv_min, inv_max, 9)
)
bin_ids = np.digitize(policy_df["inventory"].to_numpy(), bin_edges[1:-1], right=False)

# 库存以整数单位计，每个分箱区间为 [edge, next_edge)，因此标签列出该分箱实际
# 包含的整数。
n_bins = len(bin_edges) - 1
bin_labels = [
    f"{max(int(np.ceil(bin_edges[i])), inv_min)} to "
    f"{inv_max if i == n_bins - 1 else int(np.ceil(bin_edges[i + 1])) - 1}"
    for i in range(n_bins)
]

offsets = policy_df["quote_offset_bps"].to_numpy()
skews = policy_df["skew_bps"].to_numpy()
grouped_df = pl.DataFrame(
    [
        {
            "inv_bin": label,
            "quote_offset_bps": float(offsets[bin_ids == idx].mean()),
            "skew_bps": float(skews[bin_ids == idx].mean()),
        }
        for idx, label in enumerate(bin_labels)
        if np.any(bin_ids == idx)
    ]
)

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=grouped_df["inv_bin"].to_list(),
        y=grouped_df["quote_offset_bps"].to_list(),
        name="Total offset from the mid",
        marker_color=COLORS["blue"],
    )
)
fig.add_trace(
    go.Bar(
        x=grouped_df["inv_bin"].to_list(),
        y=grouped_df["skew_bps"].to_list(),
        name="Skew the agent added",
        marker_color=COLORS["amber"],
    )
)
fig.add_hline(y=0, line=dict(color=COLORS["neutral"], width=1, dash="dot"))
fig.update_layout(
    barmode="group",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    title=(
        "Quote offset by inventory, split into the reservation shift and the skew"
        "<br><sup>Pooled across evaluation episodes. The environment centres every quote on "
        "the reservation price; only the second series is the agent's choice</sup>"
    ),
    xaxis_title="Inventory bucket (units)",
    yaxis_title="Average quote centre offset (bps)",
    height=420,
)
show_plotly_with_alt(
    fig,
    "Grouped bars per inventory bucket, pooled over the evaluation episodes. The first series is the total quote-centre offset from the mid in basis points for quotes posted while holding that inventory; the second is the skew the agent added on top of the environment's reservation price. A dotted line marks zero.",
)

# %% [markdown]
# <a id="8-key-takeaways"></a>
#
# ## 8. 主要结论

# %%
same_sign = sum(1 for value, _, _ in all_gaps.values() if (value > 0) == (gap > 0))
agreement = (
    f"all {len(all_gaps)}" if same_sign == len(all_gaps) else f"{same_sign} of the {len(all_gaps)}"
)
display(
    Markdown(f"""
**Separate what the environment does from what the policy chose.** Every quote in this
simulator, the agent's and the rules', is centred on the reservation price, so a quote centre
that moves against inventory is the environment's arithmetic rather than a learned response.
The second series in section 7 is the part the agent chose: a fixed rule would leave it at
zero at every inventory level, so read it for how far the learned policy departs from one and
whether that departure varies with the position it is holding. The learned policy averages
{ppo_summary["avg_trades"]:.0f} trades an episode against
{min(row["avg_trades"] for row in baseline_summary):.0f} to
{max(row["avg_trades"] for row in baseline_summary):.0f} for the fixed rules, so it is quoting
at a different point on the fill-rate curve rather than simply quoting less.

**Reproducing a mechanism is not the same as improving on the rule that encodes it.** On mean
liquidated wealth the learned policy sits {gap_sigma:.1f} standard errors {direction} the
reference rule over {EVAL_EPISODES} paired episodes, and {direction} {agreement} of the rules.
The threshold this notebook fixed in advance is {RESOLUTION_SIGMA:.0f} standard errors, and it
was fixed in advance for a reason: with three baselines available, reading the ordering off
whichever comparison came out largest would be a selection artefact.

**Pair what you can pair, then check that pairing helped.** Every strategy here trades the
same price path in the same episode, so the difference can be taken per episode. That narrows
the standard error only when the two arms move together: the correlation between the learned
policy and the reference rule is reported above with the gap, and it is what decides whether
the paired interval is tighter than an unpaired one or wider.

### Known limitations

- The fill model has no queue, no order size and no cancellation. A quote either fills one unit
  or does not, with a probability that depends only on its distance from the mid and the
  imbalance, so nothing here captures queue position, which is most of the difficulty in real
  market making.
- Adverse selection is present but crude. The order imbalance both raises the fill
  probability on one side and pushes the next return in the same direction, so the maker is
  systematically filled just before a move against the position it has taken. What is missing
  is any informed participant: the imbalance is an exogenous mean-reverting series that knows
  nothing, so no counterparty here trades because it has worked something out.
- One PPO training run at one seed is one draw from a wide distribution. The sign of the gap
  above is a property of this run.
- The price process has no reaction to the maker's own quotes, so the maker is a price taker in
  a market it is nominally making.

**Next**: `04_crypto_execution_rl` returns to execution, on recorded perpetual-futures bars
rather than a simulated path.
""")
)
