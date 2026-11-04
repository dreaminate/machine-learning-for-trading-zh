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
# <a id="inverse-reinforcement-learning-for-execution"></a>
#
# # 执行问题中的逆强化学习
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# 到目前为止，每个 Notebook 都是在给定目标后求策略。本 Notebook 则反向进行：
# 已知交易者的行为记录，什么目标能让这些行动显得合理？
#
# 这个问题值得研究，因为实际工作中往往只有行为记录。交易台可以查看自己的历史
# 成交记录或交易对手的成交记录，但并不知道执行计划的目标是什么。本节将基于同一
# 组示范数据比较两类方法。**行为克隆**跳过目标推断，直接拟合行动，因此得到的是
# 策略，而不是解释。**逆强化学习**拟合奖励函数，从而得到对行为的解释，并据此
# 获得原则上可迁移到原始执行计划不适用市场中的策略。
#
# 示范数据来自目标已知的规则——TWAP——因此可以根据真实目标检验推断出的奖励，
# 而非仅仅欣赏结果。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 使用示范数据中的状态—行动对拟合行为克隆模型，并按完整回合划分数据，避免同一
#   回合的状态分处训练边界两侧；并说明克隆模型开始独自驱动环境后误差为何会扩大。
# - 定义基于执行特征的线性奖励，并在固定的候选轨迹集中通过最大熵方法拟合，其中
#   包含将目标转化为似然函数的配分函数。
# - 通过匹配专家的特征期望与当前策略的滚动结果来拟合相同的奖励，并指出这两种
#   方法中哪一种具有不断优化的明确目标、哪一种没有。
# - 正确解读推断出的奖励权重：它们描述的是示范行为所伴随的特征，而所用参数化
#   无法唯一确定一个奖励函数。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.7 节，*逆强化学习：从观察到的行为中学习*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `02_optimal_execution_ppo`，介绍实施差额、TWAP 以及本 Notebook 示范数据中记录的
#   节奏行动。
# - `rl_environments.ExecutionEnv` 和 `rl_calibration.CryptoMarketCalibrator`。

# %%
"""执行问题中的逆强化学习：从示范交易中推断奖励。"""

import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

# 这些依赖项的弃用提示会在每次构造环境时重复出现，与本次运行无关。收敛、溢出和值无效
# 警告仍然显示，因为结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=DeprecationWarning, module="gymnasium")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="sklearn")

from rl_calibration import CryptoMarketCalibrator
from rl_environments import ExecutionEnv

import utils  # noqa: F401  - 设置 Plotly 渲染器，使图表包含静态 PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
TOTAL_SHARES = 5_000  # 专家策略要清算的母订单规模
EXECUTION_HORIZON = 30  # 完成清仓的可用步数
N_EXPERT_TRAJECTORIES = 200  # 从专家规则记录的示范轨迹数
TRAIN_FRACTION = 0.8  # 用于拟合的示范数据比例，其余留作验证
BC_EPOCHS = 500  # 神经网络行为克隆模型的优化器遍历轮数
IRL_ITERATIONS = 100  # 最大熵似然的梯度上升步数
N_CANDIDATE_TRAJECTORIES = 400  # 配分函数求和所用固定候选集中的轨迹数
MAXENT_L2 = 0.05  # 奖励权重的岭回归惩罚系数
FEATURE_MATCH_ITERATIONS = 50  # 特征期望匹配基准的迭代次数
N_FEATURE_MATCH_TRAJECTORIES = 50  # 该基准每次迭代的路径滚动次数
N_EVALUATION_EPISODES = 200  # 每种策略用于评分的回合数
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# `N_CANDIDATE_TRAJECTORIES` 决定最大熵拟合结果的含义。精确的最大熵逆强化学习会
# 对环境允许的所有轨迹进行归一化；在连续动作空间中，这些轨迹不可数。本实现用一组
# 固定的候选轨迹代替该求和，因此最大化的是这组候选轨迹上的似然。候选集越大，近似
# 越好，但计算成本也越高。每次迭代都使用同一候选集，确保优化过程中目标函数保持
# 不变。

# %%
display(
    Markdown(f"""
- **Demonstrations**: {N_EXPERT_TRAJECTORIES} episodes of the expert rule liquidating
  {TOTAL_SHARES:,} shares over {EXECUTION_HORIZON} steps.
- **Split**: the first {TRAIN_FRACTION:.0%} of episodes fit both the clone and the reward;
  the rest are held back. Episodes are split whole, so no two states from one episode
  land on opposite sides of the boundary.
- **Maximum-entropy bank**: {N_CANDIDATE_TRAJECTORIES} proposal trajectories plus the
  training demonstrations, fixed before fitting starts.
- **Feature-expectation baseline**: {FEATURE_MATCH_ITERATIONS} iterations of
  {N_FEATURE_MATCH_TRAJECTORIES} fresh rollouts each, redrawn under the current weights.
- **Evaluation**: {N_EVALUATION_EPISODES} episodes, the same seeds for every policy.
""")
)


# %% [markdown]
# <a id="1-the-demonstrations"></a>
#
# ## 1. 示范数据
#
# 专家策略为 **TWAP**，即每步卖出相同数量。选择它作为示范策略是有意为之：其行为
# 具有确定性，因此示范数据中没有可能与策略结构混淆的策略噪声；而且其目标已知，
# 因此可以检验推断出的奖励，而非盲目相信。
#
# 有必要精确说明 TWAP 优化的目标，因为这正是推断算法试图恢复的目标。根据
# Almgren-Chriss 分解，执行计划要权衡冲击成本与时机风险：交易越快，价格越容易
# 向不利于订单的方向移动；交易越慢，未售出的部分越容易受到之后价格变动的影响。
# TWAP 位于这种权衡的风险中性一端。它将订单分散执行，在执行区间允许的范围内尽量
# 降低每一步的参与率及其冲击成本，同时接受分散执行所带来的全部时机风险。它不会
# 根据其他因素调整：既不考虑价差、深度，也不考虑波动率，尽管环境会改变这些因素，
# 观测中也包含这些信息。
#
# 最后这一点使本例成为检验，而非演示。从这些路径中推断出的奖励若对深度或波动率
# 赋予权重，发现的只是相关性，而非 TWAP 的偏好。

# %%
# 根据真实数据校准环境
print("Calibrating simulation from real crypto data...")
calibrator = CryptoMarketCalibrator("BTCUSDT")
cal_params = calibrator.get_execution_env_params()

# 创建环境
INITIAL_PRICE = 100.0

env = ExecutionEnv(
    total_shares=TOTAL_SHARES,
    horizon=EXECUTION_HORIZON,
    initial_price=INITIAL_PRICE,
    cal_params=cal_params,
)


# %% [markdown]
# <a id="expert-policy-twap"></a>
#
# ### 专家策略（TWAP）
#
# 本例中的“专家”每步都以卖出相同数量为目标。环境将行动定义为归一化的节奏控制量，
# 因此该策略会通过环境 API 将目标股票数量转换为行动，而非将行动视为库存比例。


# %%
def twap_policy(obs: np.ndarray, env: ExecutionEnv) -> float:
    """返回环境中对应 TWAP 执行份额的归一化节奏行动。"""
    if obs[0] <= 0:
        return 0.0
    target_shares = env.reference_trade_size()
    return float(env.target_shares_to_action(target_shares)[0])


# %% [markdown]
# <a id="collect-expert-demonstrations"></a>
#
# ### 收集专家示范数据
#
# 在多个回合中运行 TWAP 专家策略，收集状态—行动对，作为行为克隆和逆强化学习的
# 训练数据。


# %%
def collect_expert_trajectories(
    env: ExecutionEnv,
    policy_fn,
    n_trajectories: int,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)

    states = []
    actions = []
    trajectories = []

    for _ in range(n_trajectories):
        obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
        done = False
        traj_states = []
        traj_actions = []

        while not done:
            action = policy_fn(obs, env)
            traj_states.append(obs.copy())
            traj_actions.append(action)

            obs, _, terminated, truncated, _ = env.step(np.array([action]))
            done = terminated or truncated

        states.extend(traj_states)
        actions.extend(traj_actions)
        trajectories.append(
            {
                "states": np.array(traj_states),
                "actions": np.array(traj_actions),
                "total_shortfall": env.total_cost,
                # 到达价格是该回合自身路径上的首个价格，与 `initial_price` 相差一期收益，
                # 且每个回合都不同，因此每回合的实施差额均以自身到达价格为基准归一化。
                "arrival_notional": env.arrival_price * env.total_shares,
            }
        )

    return {
        "states": np.array(states),
        "actions": np.array(actions),
        "trajectories": trajectories,
    }


# %%
print(f"Collecting {N_EXPERT_TRAJECTORIES} expert trajectories...")
expert_data = collect_expert_trajectories(env, twap_policy, n_trajectories=N_EXPERT_TRAJECTORIES)
expert_shortfalls_bps = np.array(
    [t["total_shortfall"] / t["arrival_notional"] * 10_000 for t in expert_data["trajectories"]]
)
expert_mean_bps = float(expert_shortfalls_bps.mean())
expert_std_bps = float(expert_shortfalls_bps.std())

display(
    Markdown(f"""
{N_EXPERT_TRAJECTORIES} episodes give **{len(expert_data["states"]):,}** state-action pairs, each
state a {expert_data["states"].shape[1]}-element observation. The recorded actions span
{expert_data["actions"].min():.3f} to {expert_data["actions"].max():.3f} on the environment's
pacing scale, and they take only two values. The expert asks for exactly the reference quantity,
`remaining / remaining steps`, so the pace multiplier is one and the action that encodes it is
the midpoint of the range at every step. On the last step the conversion returns its maximum,
because the horizon step sells whatever is left whatever the action says.

The expert's own cost over these episodes averages {expert_mean_bps:.1f} basis points of arrival
notional, with a standard deviation of {expert_std_bps:.1f} basis points.
""")
)

# %% [markdown]
# <a id="what-the-demonstrations-look-like"></a>
#
# ### 示范数据的形态
#
# 下方两种方法都要拟合专家采取的节奏行动，因此在拟合前值得先观察这些数据。左侧
# 面板显示每步平均行动；右侧显示各回合成本的分布。
#
# 左侧面板展示的是推断问题中更困难的一部分。专家每一步都采用参考节奏，最后一步
# 则采用该行动允许的最大值；因此，示范数据只包含两种不同的行动，没有任何可由
# 状态变量解释的行动变化。各份示范数据之间变化的是恒定行动所处的市场状况。基于
# 这些数据推断出的奖励几乎没有依据区分不同特征。这种情况下，不可识别性不再只是
# 一条注意事项，而成为了实际结果。

# %%
expert_action_matrix = np.vstack([traj["actions"] for traj in expert_data["trajectories"]])
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Expert pacing action by step", "Expert cost per episode"),
    horizontal_spacing=0.14,
)
fig.add_trace(
    go.Scatter(
        x=list(range(expert_action_matrix.shape[1])),
        y=expert_action_matrix.mean(axis=0),
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(
    y=0.5,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="even-pace reference",
    row=1,
    col=1,
)
fig.add_trace(
    go.Histogram(
        x=expert_shortfalls_bps,
        marker_color=COLORS["amber"],
        showlegend=False,
    ),
    row=1,
    col=2,
)
fig.update_yaxes(title_text="Pacing action", row=1, col=1)
fig.update_xaxes(title_text="Step", row=1, col=1)
fig.update_yaxes(title_text="Episodes", row=1, col=2)
fig.update_xaxes(title_text="Implementation shortfall (bps)", row=1, col=2)
fig.update_layout(
    title="The demonstrations both methods are fitted to",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Two panels describing the expert demonstrations. Left: the mean pacing action at each step, flat at the even-pace reference until the final step, where the conversion returns its maximum. Right: a histogram of the implementation shortfall each demonstration episode produced.",
)

# %% [markdown]
# <a id="2-behaviour-cloning"></a>
#
# ## 2. 行为克隆
#
# **行为克隆**是不做推断的模仿：将记录下来的每个状态作为输入，将该状态下采取的
# 行动作为目标，并拟合一个回归模型。它不需要环境、奖励或路径滚动，因此它是最先
# 尝试的方法，也是衡量复杂推断方法是否值得额外计算的基准。
#
# 由它的原理直接可知，行为克隆有两项局限。它不会生成奖励，因此只能说明专家做了
# 什么，无法解释原因；而且当同一目标在另一市场中要求不同的行动时，行为克隆策略
# 无法直接迁移。它在专家访问过的状态上训练，却需要在自身错误引导到的状态上采取
# 行动。这种错配称为**分布偏移**，其典型表现是模型能准确拟合留出示范数据，但开始
# 独自运行后性能便会下降。第 5 节会对这两点进行衡量。
#
# 本例会拟合两个克隆模型：岭回归和小型神经网络。两者的表现差异可以说明专家从
# 状态到行动的映射是否为线性。

# %% [markdown]
# <a id="splitting-the-demonstrations"></a>
#
# ### 划分示范数据
#
# 按完整回合划分数据，而非按状态—行动对划分。同一回合中相邻状态的库存仅相差
# 一步，时间也仅相差一个步长；若按单个数据对划分，训练行的近似副本就会出现在
# 留出集中，导致模型在近似见过答案的情况下报告拟合结果。

# %%
trajectory_split = int(TRAIN_FRACTION * len(expert_data["trajectories"]))
train_trajectories = expert_data["trajectories"][:trajectory_split]
test_trajectories = expert_data["trajectories"][trajectory_split:]
X_train = np.concatenate([traj["states"] for traj in train_trajectories])
y_train = np.concatenate([traj["actions"] for traj in train_trajectories])
X_test = np.concatenate([traj["states"] for traj in test_trajectories])
y_test = np.concatenate([traj["actions"] for traj in test_trajectories])

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# %%
# 训练行为克隆模型（简单模型和神经网络）
print("\nTraining behavior cloning models...")

# 简单线性模型
bc_linear = Ridge(alpha=0.1)
bc_linear.fit(X_train, y_train)

# 神经网络
bc_nn = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    max_iter=BC_EPOCHS,
    random_state=SEED,
    early_stopping=True,
    validation_fraction=0.1,
)
bc_nn.fit(X_train, y_train)

# 评估
linear_train_mse = np.mean((bc_linear.predict(X_train) - y_train) ** 2)
linear_test_mse = np.mean((bc_linear.predict(X_test) - y_test) ** 2)
nn_train_mse = np.mean((bc_nn.predict(X_train) - y_train) ** 2)
nn_test_mse = np.mean((bc_nn.predict(X_test) - y_test) ** 2)

print("\nBehavior Cloning Results:")
print(f"  Linear - Train MSE: {linear_train_mse:.6f}, Test MSE: {linear_test_mse:.6f}")
print(f"  NN     - Train MSE: {nn_train_mse:.6f}, Test MSE: {nn_test_mse:.6f}")


# %% [markdown]
# <a id="running-the-clones-in-the-environment"></a>
#
# ### 在环境中运行克隆策略
#
# 在留出示范数据上的拟合误差并非关注重点。重要的是当克隆策略开始独自选择行动后
# 会发生什么，因为一旦出现第一个小误差，它便会到达示范数据从未覆盖的状态。本
# Notebook 中所有策略都使用同一组回合随机种子运行，因此每个种子都会为所有策略
# 提供相同的市场路径，策略间差异可按回合逐一计算。


# %%
def evaluate_policy(action_fn, env, episode_seeds: list[int]) -> dict:
    """使用一组固定且共用的回合随机种子评估行动函数。"""
    shortfalls_bps = []
    action_histories = []

    for episode_seed in episode_seeds:
        obs, _ = env.reset(seed=episode_seed)
        done = False
        actions = []

        while not done:
            action = float(np.clip(action_fn(obs), 0, 1))
            actions.append(action)
            obs, _, terminated, truncated, _ = env.step(np.array([action]))
            done = terminated or truncated

        shortfalls_bps.append(env.total_cost / (env.arrival_price * env.total_shares) * 10_000)
        action_histories.append(actions)

    return {"shortfalls_bps": np.array(shortfalls_bps), "action_histories": action_histories}


# 评估行为克隆策略
print("\nEvaluating behavior cloning policies...")
evaluation_seeds = list(range(20_000, 20_000 + N_EVALUATION_EPISODES))
expert_results = evaluate_policy(lambda obs: twap_policy(obs, env), env, evaluation_seeds)
bc_linear_results = evaluate_policy(
    lambda obs: bc_linear.predict(obs.reshape(1, -1))[0], env, evaluation_seeds
)
bc_nn_results = evaluate_policy(
    lambda obs: bc_nn.predict(obs.reshape(1, -1))[0], env, evaluation_seeds
)


def shortfall_bps(result: dict) -> np.ndarray:
    """逐回合实施差额，以该回合到达名义金额的基点数表示。"""
    return result["shortfalls_bps"]


print("Mean shortfall over the evaluation seeds, in basis points of arrival notional:")
for label, result in [
    ("Expert (TWAP)", expert_results),
    ("BC linear", bc_linear_results),
    ("BC neural net", bc_nn_results),
]:
    print(f"  {label:16s}: {shortfall_bps(result).mean():+7.1f}")

# %% [markdown]
# <a id="3-inferring-a-reward"></a>
#
# ## 3. 推断奖励
#
# 下方两种推断方法都假定奖励是状态和行动的一组固定特征的线性组合，
#
# $$R(s, a) = \mathbf{w}^\top \boldsymbol{\phi}(s, a)$$
#
# 因此，一条轨迹的总奖励为 $\mathbf{w}^\top \Phi(\tau)$，其中 $\Phi(\tau)$ 为
# 沿轨迹各步累加的特征向量。接下来需要确定 $\mathbf{w}$，使示范数据看起来像是
# 奖励最大化策略产生的。
#
# <a id="maximum-entropy"></a>
#
# ### 最大熵
#
# **最大熵**方法希望示范轨迹在某个轨迹分布下具有较高概率，同时让该分布尽可能
# 不预设其他偏好。在专家特征计数约束下使熵最大的分布，会随奖励呈指数变化：
#
# $$P(\tau \mid \mathbf{w}) =
# \frac{\exp\!\big(\mathbf{w}^\top \Phi(\tau)\big)}{Z(\mathbf{w})},
# \qquad Z(\mathbf{w}) = \sum_{\tau' \in \mathcal{T}}
# \exp\!\big(\mathbf{w}^\top \Phi(\tau')\big)$$
#
# 其对数似然梯度有直观形式：专家的平均特征计数减去当前分布下的期望特征计数。
# 权重更新会提高专家轨迹相对于 $\mathcal{T}$ 中其他轨迹的概率。
#
# 困难全部集中在 $Z(\mathbf{w})$。它需要对环境允许的所有轨迹求和，而连续动作空间
# 允许的轨迹集合不可数。本实现用固定轨迹集取代 $\mathcal{T}$：在拟合前生成一次，
# 后续不再重新生成。这样，似然便是权重的固定函数，梯度上升所沿着的目标曲面也
# 不会移动。
#
# <a id="reading-the-weights"></a>
#
# ### 如何解读权重
#
# 正权重表示该特征越大，专家轨迹得分越高；负权重则相反。但不能据此得出两种结论：
# 除非特征处于同一尺度，否则不同特征的权重不可比较；较大的权重只能说明它与示范
# 行为相关，不能证明示范策略偏好该特征。第 6 节会进一步说明这一区别为何至关重要。


# %%
def extract_features(state: np.ndarray, action: float) -> np.ndarray:
    """
    提取用于线性奖励参数化的特征。

    这些特征用于描述执行问题：
    - inventory_remaining：持有库存的惩罚
    - time_pressure：接近截止时间时的紧迫度
    - spread_cost：当前价差下交易的成本
    - depth_quality：流动性较高时交易的收益
    - action_pace：相对于参考执行计划的归一化节奏
    - action_inventory_interaction：库存较高时加快交易

    状态为：[inventory_ratio, time_ratio, spread, depth, volatility, regime]
    """
    inventory = state[0]
    time_remaining = state[1]
    spread = state[2]
    depth = state[3]
    volatility = state[4]
    regime = state[5]

    # 越接近截止时间，时间压力越大。
    time_pressure = 1.0 - time_remaining

    return np.array(
        [
            # 核心执行特征
            inventory,  # 0：剩余库存（目标是减少库存）
            time_pressure * inventory,  # 1：紧迫度与库存的交互项
            spread * action,  # 2：交易的价差成本
            depth * action,  # 3：在市场深度较大时交易的收益
            action,  # 4：归一化执行节奏
            # 风险特征
            volatility * inventory,  # 5：波动率风险敞口
            regime * inventory,  # 6：压力市场状态下的风险
            # 交互项
            action * inventory,  # 7：库存较高时加快交易
        ]
    )


# %% [markdown]
# <a id="feature-expectations"></a>
#
# ### 特征期望
#
# 计算所有专家轨迹中特征的经验均值，作为直观的基准。下方的最大熵拟合使用轨迹
# 特征累计计数，因为其似然是针对完整路径定义的。


# %%
def compute_feature_expectations(trajectories: list, extract_fn) -> np.ndarray:
    """根据轨迹计算特征的经验期望。"""
    feature_sums = None
    n_samples = 0

    for traj in trajectories:
        states = traj["states"]
        actions = traj["actions"]

        for state, action in zip(states, actions, strict=False):
            features = extract_fn(state, action)
            if feature_sums is None:
                feature_sums = np.zeros_like(features)
            feature_sums += features
            n_samples += 1

    return feature_sums / n_samples


# 计算专家的特征期望
expert_features = compute_feature_expectations(expert_data["trajectories"], extract_features)
print("Expert Feature Expectations:")
feature_names = [
    "inventory",
    "time_pressure*inv",
    "spread*action",
    "depth*action",
    "action",
    "vol*inventory",
    "regime*inventory",
    "action*inventory",
]
for name, val in zip(feature_names, expert_features, strict=False):
    print(f"  {name:20s}: {val:.4f}")


# %% [markdown]
# <a id="fixed-trajectory-support"></a>
#
# ### 固定轨迹支持集
#
# 精确的最大熵逆强化学习会对所有可行轨迹求和。在此连续环境中，这在计算上不可行，
# 因此教学实现会在拟合前构造一个固定的候选集。候选集包含专家路径，以及以固定
# 随机种子生成的带噪 TWAP、前置执行、后置执行、流动性敏感和随机候选路径。保持
# 支持集固定至关重要：这样，采样得到的配分函数和似然都是确定性的。


# %%
def proposal_action(obs: np.ndarray, env: ExecutionEnv, kind: int, rng) -> float:
    """从五种不依赖权重的候选策略中抽取一个行动。"""
    twap = twap_policy(obs, env)
    if kind == 0:
        action = twap + 0.08 * rng.standard_normal()
    elif kind == 1:
        action = 0.8 + 0.06 * rng.standard_normal()
    elif kind == 2:
        action = (0.2 if obs[1] > 0.4 else 0.8) + 0.06 * rng.standard_normal()
    elif kind == 3:
        action = 0.25 + 0.5 * np.clip(obs[3], 0.0, 1.0)
    else:
        action = rng.beta(2.0, 2.0)
    return float(np.clip(action, 0.0, 1.0))


# %%
def sample_candidate_trajectory(env: ExecutionEnv, rng) -> dict:
    """根据随机选择的候选策略滚动生成一条轨迹。"""
    kind = int(rng.integers(0, 5))
    obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
    done = False
    traj_states, traj_actions = [], []
    while not done:
        action = proposal_action(obs, env, kind, rng)
        traj_states.append(obs.copy())
        traj_actions.append(action)
        obs, _, terminated, truncated, _ = env.step(np.array([action]))
        done = terminated or truncated
    return {"states": np.array(traj_states), "actions": np.array(traj_actions)}


# %% [markdown]
# 下方每一行对应一条完整轨迹的累计特征向量 $\Phi(\tau)$。候选集只生成一次，不受
# 正在估计的奖励权重影响。


# %%
def trajectory_feature_counts(trajectories: list, extract_features_fn) -> np.ndarray:
    """每条轨迹返回一个累计特征计数向量。"""
    return np.vstack(
        [
            np.sum(
                [
                    extract_features_fn(state, action)
                    for state, action in zip(traj["states"], traj["actions"], strict=False)
                ],
                axis=0,
            )
            for traj in trajectories
        ]
    )


# %% [markdown]
# 候选轨迹用于扩充训练示范数据，而非取代它们。两类数据兼备，可使配分函数近似既
# 覆盖专家轨迹附近的区域，也覆盖刻意设计的不同执行计划。


# %%
def build_candidate_bank(
    expert_trajectories: list,
    env: ExecutionEnv,
    n_candidates: int,
    seed: int,
) -> list:
    """将专家路径与固定的候选轨迹集合并。"""
    rng = np.random.default_rng(seed)
    proposals = [sample_candidate_trajectory(env, rng) for _ in range(n_candidates)]
    return [*expert_trajectories, *proposals]


# %% [markdown]
# <a id="maxent-likelihood-optimization"></a>
#
# ### 最大熵似然优化
#
# 在固定支持集上，配分函数是常规且数值稳定的 log-sum-exp。因此，梯度上升优化的是
# 真正的轨迹似然，而非将带噪贪心特征匹配循环重新命名为最大熵方法。


# %%
def maxent_distribution(
    candidate_features: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, float]:
    """返回稳定的最大熵概率和对数配分函数值。"""
    logits = candidate_features @ weights
    max_logit = logits.max()
    exponentials = np.exp(logits - max_logit)
    return exponentials / exponentials.sum(), float(max_logit + np.log(exponentials.sum()))


# %% [markdown]
# 将各轨迹层面的特征标准化，可控制数值条件性，而不会改变固定候选支持集或待优化
# 的似然。


# %%
def prepare_maxent_problem(
    expert_trajectories: list,
    candidate_trajectories: list,
    extract_features_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """标准化轨迹特征计数，以用于最大熵优化。"""
    expert_counts = trajectory_feature_counts(expert_trajectories, extract_features_fn)
    candidate_counts = trajectory_feature_counts(candidate_trajectories, extract_features_fn)
    candidate_std = candidate_counts.std(axis=0)
    feature_scale = np.where(candidate_std > 1e-8, candidate_std, 1.0)
    expert_target = (expert_counts / feature_scale).mean(axis=0)
    return expert_counts, candidate_counts / feature_scale, expert_target, feature_scale


# %% [markdown]
# 正则化目标由专家奖励、对数配分函数项，以及优化时公开采用的 L2 惩罚项组成。


# %%
def regularized_log_likelihood(
    expert_target: np.ndarray,
    candidate_features: np.ndarray,
    weights: np.ndarray,
    l2_penalty: float,
) -> float:
    """计算采样最大熵目标的平均值。"""
    _, log_partition = maxent_distribution(candidate_features, weights)
    likelihood = expert_target @ weights - log_partition
    return float(likelihood - 0.5 * l2_penalty * np.dot(weights, weights))


# %% [markdown]
# 优化器会先标准化特征计数，以改善数值条件性；然后应用有限支持集上精确的似然
# 梯度，并将系数映射回原始特征单位，以便解读。


# %%
def maxent_irl(
    expert_trajectories: list,
    candidate_trajectories: list,
    extract_features_fn,
    n_iterations: int = 100,
    learning_rate: float = 0.05,
    l2_penalty: float = 0.05,
) -> dict:
    """在固定的采样轨迹支持集上拟合线性最大熵奖励。"""
    problem = prepare_maxent_problem(
        expert_trajectories, candidate_trajectories, extract_features_fn
    )
    expert_counts, candidate_scaled, expert_target, feature_scale = problem
    scaled_weights = np.zeros(expert_target.shape[0])
    history = {"weights": [scaled_weights.copy()], "gradient_norm": [], "log_likelihood": []}

    print(f"Running sampled MaxEnt IRL on {len(candidate_trajectories)} fixed trajectories...")
    for iteration in range(n_iterations):
        probabilities, _ = maxent_distribution(candidate_scaled, scaled_weights)
        model_expectation = probabilities @ candidate_scaled
        gradient = expert_target - model_expectation - l2_penalty * scaled_weights
        step = learning_rate / np.sqrt(1.0 + iteration / 10.0)
        scaled_weights = scaled_weights + step * gradient

        mean_log_likelihood = regularized_log_likelihood(
            expert_target, candidate_scaled, scaled_weights, l2_penalty
        )
        history["weights"].append(scaled_weights.copy())
        history["gradient_norm"].append(np.linalg.norm(gradient))
        history["log_likelihood"].append(float(mean_log_likelihood))
        if (iteration + 1) % 10 == 0 or iteration == 0:
            print(f"  Iteration {iteration + 1:3d}: log likelihood = {mean_log_likelihood:.4f}")

    return {
        "weights": scaled_weights / feature_scale,
        "history": history,
        "expert_features": expert_counts.mean(axis=0),
        "candidate_count": len(candidate_trajectories),
        "feature_scale": feature_scale,
    }


# %%
# 仅使用训练轨迹和固定候选集拟合奖励权重。
candidate_trajectories = build_candidate_bank(
    expert_trajectories=train_trajectories,
    env=env,
    n_candidates=N_CANDIDATE_TRAJECTORIES,
    seed=SEED + 10_000,
)
irl_result = maxent_irl(
    expert_trajectories=train_trajectories,
    candidate_trajectories=candidate_trajectories,
    extract_features_fn=extract_features,
    n_iterations=IRL_ITERATIONS,
    learning_rate=0.05,
    l2_penalty=MAXENT_L2,
)

# %% [markdown]
# <a id="feature-expectation-matching-baseline"></a>
#
# ### 特征期望匹配基准
#
# 比较方法使用相同的更新方向 $\mu_E-\mu_{\pi_k}$，但会根据当前权重下新生成的
# 带噪贪心轨迹估计策略期望。它没有配分函数，也没有轨迹似然目标，因此属于特征
# 期望匹配，而非最大熵逆强化学习。


# %%
def best_greedy_action(obs: np.ndarray, weights: np.ndarray, extract_features_fn) -> float:
    """返回 [0.01, 1.0] 范围内使当前线性奖励最大的行动。"""
    action_grid = np.linspace(0.01, 1.0, 20)
    rewards = [np.dot(weights, extract_features_fn(obs, action)) for action in action_grid]
    return float(action_grid[int(np.argmax(rewards))])


# %% [markdown]
# 新路径滚动依赖当前奖励权重。这是该迭代策略匹配过程与上方固定最大熵支持集的
# 区别。


# %%
def sample_feature_matching_trajectory(
    env: ExecutionEnv,
    weights: np.ndarray,
    extract_features_fn,
    rng,
) -> dict:
    """根据带噪贪心策略滚动运行一个回合。"""
    obs, _ = env.reset(seed=int(rng.integers(0, 10000)))
    done = False
    traj_states, traj_actions = [], []
    while not done:
        greedy = best_greedy_action(obs, weights, extract_features_fn)
        action = float(np.clip(greedy + 0.1 * rng.standard_normal(), 0.01, 1.0))
        traj_states.append(obs.copy())
        traj_actions.append(action)
        obs, _, terminated, truncated, _ = env.step(np.array([action]))
        done = terminated or truncated
    return {"states": np.array(traj_states), "actions": np.array(traj_actions)}


# %%
def feature_expectation_irl(
    expert_trajectories: list,
    env: ExecutionEnv,
    extract_features_fn,
    n_iterations: int = 50,
    learning_rate: float = 0.2,
    n_sample_trajectories: int = 50,
    seed: int = 42,
) -> dict:
    """使用带噪贪心策略的路径滚动结果匹配专家特征期望。"""
    rng = np.random.default_rng(seed)
    expert_features = compute_feature_expectations(expert_trajectories, extract_features_fn)
    weights = np.zeros(len(expert_features))
    history = {"weights": [weights.copy()], "gradient_norm": []}

    print("Running feature-expectation matching...")
    for iteration in range(n_iterations):
        sampled = [
            sample_feature_matching_trajectory(env, weights, extract_features_fn, rng)
            for _ in range(n_sample_trajectories)
        ]
        policy_features = compute_feature_expectations(sampled, extract_features_fn)
        gradient = expert_features - policy_features
        weights = weights + learning_rate * gradient
        history["weights"].append(weights.copy())
        history["gradient_norm"].append(float(np.linalg.norm(gradient)))
        if (iteration + 1) % 10 == 0 or iteration == 0:
            print(
                f"  Iteration {iteration + 1:3d}: "
                f"feature mismatch = {history['gradient_norm'][-1]:.4f}"
            )

    return {"weights": weights, "history": history, "expert_features": expert_features}


# %%
feature_match_result = feature_expectation_irl(
    expert_trajectories=train_trajectories,
    env=env,
    extract_features_fn=extract_features,
    n_iterations=FEATURE_MATCH_ITERATIONS,
    learning_rate=0.2,
    n_sample_trajectories=N_FEATURE_MATCH_TRAJECTORIES,
    seed=SEED + 20_000,
)

# %% [markdown]
# <a id="4-the-two-inferred-rewards"></a>
#
# ## 4. 两种推断出的奖励
#
# 两种方法使用相同的线性特征和训练示范数据。由于目标函数不同，它们不一定会推断出
# 相同的系数；当特征彼此相关时，奖励尤其可能不可识别。

# %%
maxent_weights = irl_result["weights"]
feature_match_weights = feature_match_result["weights"]
maxent_sorted = sorted(
    zip(feature_names, maxent_weights, strict=False), key=lambda x: abs(x[1]), reverse=True
)
feature_match_sorted = sorted(
    zip(feature_names, feature_match_weights, strict=False),
    key=lambda x: abs(x[1]),
    reverse=True,
)
weights_table = pl.DataFrame(
    {
        "feature": feature_names,
        "sampled_maxent": [round(float(weight), 4) for weight in maxent_weights],
        "feature_matching": [round(float(weight), 4) for weight in feature_match_weights],
    }
)
weights_table

# %% [markdown]
# 这些权重仅用于说明，并非对交易者偏好的**唯一识别**结构估计。最大熵方法会在
# 有限候选集中提高示范轨迹的似然；特征匹配则降低基于路径滚动的矩差。任一种方法
# 中的较大系数都表示该特征与专家行为相关，但并不一定说明确定性的 TWAP 规则使用了
# 该特征。

# %%
# 可视化奖励权重的变化
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Sampled MaxEnt Log Likelihood", "Reward Weights by Method"),
)

# 似然图
fig.add_trace(
    go.Scatter(
        y=irl_result["history"]["log_likelihood"],
        mode="lines",
        name="Mean Log Likelihood",
        line=dict(color=COLORS["blue"]),
    ),
    row=1,
    col=1,
)

_ = fig.add_trace(
    go.Bar(
        x=feature_names,
        y=maxent_weights,
        marker_color=COLORS["blue"],
        name="Sampled MaxEnt",
    ),
    row=1,
    col=2,
)
_ = fig.add_trace(
    go.Bar(
        x=feature_names,
        y=feature_match_weights,
        marker_color=COLORS["amber"],
        name="Feature Matching",
    ),
    row=1,
    col=2,
)

# %%
fig.update_layout(
    title="Maximum-entropy likelihood, and the weights each method returned",
    showlegend=True,
    height=400,
    barmode="overlay",
    margin=dict(b=120),
)
fig.update_xaxes(title_text="Iteration", row=1, col=1)
fig.update_xaxes(title_text="Feature", tickangle=35, row=1, col=2)
fig.update_yaxes(title_text="Mean Log Likelihood", row=1, col=1)
fig.update_yaxes(title_text="Weight", row=1, col=2)

show_plotly_with_alt(
    fig,
    "Two panels. Left: the maximum-entropy log likelihood against iteration number. Right: overlaid bars giving each method's inferred weight on each of the eight reward features.",
)

# %% [markdown]
# <a id="5-what-the-inferred-rewards-imply-as-policies"></a>
#
# ## 5. 推断出的奖励对应什么策略
#
# 最大熵方法不求解另一个完整的动态规划问题，而是使用一步 Boltzmann 诊断策略；
# 特征匹配方法则使用自身的带噪贪心策略，但评估时不添加噪声。这些映射仅用于诊断，
# 并不表示任一方法恢复了精确的软最优策略。


# %%
def reward_from_weights(state: np.ndarray, action: float, weights: np.ndarray) -> float:
    """使用学得的权重计算奖励。"""
    features = extract_features(state, action)
    return np.dot(weights, features)


# %% [markdown]
# <a id="irl-derived-policy-evaluation"></a>
#
# ### 评估逆强化学习推导出的策略
#
# 将每种推断出的奖励转化为行动，并在相同的评估随机种子上与专家策略和行为克隆
# 策略比较。

# %% [markdown]
# 最大熵拟合得到的是奖励，而非策略：其分布定义在完整轨迹上；若要据此为单个状态
# 选择行动，就必须求解该奖励所定义的控制问题。下方的诊断方法更简单，且与此不同：
# 它根据推断出的奖励为当前状态下的一组离散行动评分，再使用本处选定、而非拟合
# 过程继承的温度参数进行 softmax，并计算期望。温度越低，选择越集中于最高分行动；
# 温度越高，选择越分散。下方结果应理解为奖励在每一步偏好的行动。


# %%
def inferred_boltzmann_action(
    obs: np.ndarray,
    weights: np.ndarray,
    temperature: float = 0.2,
) -> float:
    """返回局部 Boltzmann 分布下的期望行动。"""
    action_grid = np.linspace(0.01, 1.0, 20)
    scores = np.array([reward_from_weights(obs, action, weights) for action in action_grid])
    shifted = (scores - scores.max()) / temperature
    probabilities = np.exp(shifted) / np.exp(shifted).sum()
    return float(probabilities @ action_grid)


# %%
def evaluate_reward_policy(
    weights: np.ndarray,
    action_fn,
    env: ExecutionEnv,
    episode_seeds: list[int],
) -> dict:
    """使用共用的评估随机种子运行一种由奖励推导出的策略。"""
    return evaluate_policy(lambda obs: action_fn(obs, weights), env, episode_seeds)


# %%
# 评估两种由奖励推导出的策略。
maxent_policy_results = evaluate_reward_policy(
    maxent_weights,
    inferred_boltzmann_action,
    env,
    evaluation_seeds,
)
feature_match_policy_results = evaluate_reward_policy(
    feature_match_weights,
    lambda obs, weights: best_greedy_action(obs, weights, extract_features),
    env,
    evaluation_seeds,
)

shortfall_by_policy = {
    "Expert (TWAP)": expert_results,
    "BC linear": bc_linear_results,
    "BC neural net": bc_nn_results,
    "MaxEnt-derived": maxent_policy_results,
    "Feature-match-derived": feature_match_policy_results,
}
pl.DataFrame(
    [
        {
            "Policy": name,
            "Mean shortfall (bps)": round(float(shortfall_bps(result).mean()), 2),
            "Std across episodes (bps)": round(float(shortfall_bps(result).std()), 2),
            "Paired gap to expert (bps)": round(
                float((shortfall_bps(result) - shortfall_bps(expert_results)).mean()), 2
            ),
        }
        for name, result in shortfall_by_policy.items()
    ]
)

# %% [markdown]
# <a id="the-actions-each-reward-implies"></a>
#
# ### 各奖励所隐含的行动
#
# 此处采用分组柱状图而非叠加显示，因为专家的行动分布很集中；在两种推断策略与
# 专家一致的位置，叠加图会将两种推断策略遮住。

# %%
maxent_actions = np.concatenate(maxent_policy_results["action_histories"])
feature_match_actions = np.concatenate(feature_match_policy_results["action_histories"])
expert_actions = np.concatenate(expert_results["action_histories"])
bin_edges = np.linspace(0.0, 1.0, 21)

# %%
fig = go.Figure()
fig.add_trace(
    go.Histogram(
        x=expert_actions,
        name="Expert (TWAP)",
        marker_color=COLORS["blue"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)
fig.add_trace(
    go.Histogram(
        x=maxent_actions,
        name="MaxEnt-derived",
        marker_color=COLORS["amber"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)
fig.add_trace(
    go.Histogram(
        x=feature_match_actions,
        name="Feature-match-derived",
        marker_color=COLORS["slate"],
        xbins=dict(start=bin_edges[0], end=bin_edges[-1], size=bin_edges[1] - bin_edges[0]),
        histnorm="probability density",
    )
)

fig.update_layout(
    title="Pacing actions taken by the expert and by each inferred reward",
    xaxis_title="Normalized pace action (0.5 = reference schedule)",
    yaxis_title="Probability density",
    barmode="group",
    height=400,
)
fig.update_xaxes(range=[0.0, 1.0])

show_plotly_with_alt(
    fig,
    "Grouped, normalised histograms of the pacing actions taken by the expert and by each of the two reward-derived policies, over the pace range from zero to one.",
)

# %% [markdown]
# <a id="cost-of-every-policy-on-the-same-episodes"></a>
#
# ### 各策略在相同回合中的成本
#
# 上表列出各策略的均值和离散程度；下图给出完整分布，据此判断两个均值是否相距
# 足够远。

# %%
fig = go.Figure()
for name, result in shortfall_by_policy.items():
    fig.add_trace(
        go.Box(
            y=shortfall_bps(result),
            name=name,
            boxmean=True,
            marker_color=COLORS["blue"] if name == "Expert (TWAP)" else COLORS["neutral"],
            showlegend=False,
        )
    )
fig.update_layout(
    title="Implementation shortfall per episode, all policies on the same seeds",
    xaxis_title="Policy",
    yaxis_title="Implementation shortfall (bps of arrival notional)",
    height=440,
)
show_plotly_with_alt(
    fig,
    "A box per policy over the per-episode implementation shortfall in basis points, the expert drawn darker than the four fitted policies.",
)

# %% [markdown]
# <a id="6-key-takeaways"></a>
#
# ## 6. 主要结论
#
# <a id="the-three-methods-side-by-side"></a>
#
# ### 三种方法并列比较
#
# | | 行为克隆 | 特征匹配 | 采样最大熵 |
# |---|---|---|---|
# | **拟合对象** | 策略 $\pi(a \mid s)$ | 奖励 $R(s,a)$ | 奖励 $R(s,a)$ |
# | **方法** | 监督回归 | 匹配路径滚动的特征均值 | 最大化轨迹似然 |
# | **归一化方式** | 无 | 无 | 对固定候选集使用配分函数 |
# | **回答的问题** | 专家做了什么 | 哪些特征与专家行动相关 | 哪些特征与专家行动相关 |
# | **失效原因** | 驱动环境后误差累积 | 迭代循环，且没有持续下降的目标 | 支持集近似误差及不可识别性 |
#
# 中间列的方法值得特别关注。特征匹配根据专家与路径滚动特征均值之间的差异更新
# 权重，这看起来像梯度，却并非梯度：它没有对应的标量目标函数，因此迭代可能循环，
# 最终可能只是因为预算耗尽而停止。最大熵拟合加入配分函数，正是它将同一更新方向
# 转化为似然梯度；其代价是，似然针对配分函数所求和的候选轨迹集，而非整个环境。

# %% [markdown]
# 使用每回合实施差额之差比较各策略与专家策略，而非比较两个均值之比。这些回合的
# 平均差额主要由偶然发生的价格走势决定，因此均值很小而标准误很大，可能落在零的
# 任一侧；以该均值作分母构造比率，会使结果随分母噪声而变化，而非反映策略差异。
#
# 差值按回合计算，使比较与两种策略面对的市场冲击相匹配。但价格影响不会因此从
# 比较中抵消：策略在不同步数卖出的数量不同，因此差值仍保留了按这些数量差异加权
# 的价格变动；环境中的永久冲击也取决于各策略的实际交易量。配对图衡量的是在匹配
# 的市场中，将一种执行计划与另一种计划比较，其中包含时机和冲击的影响。


# %%
def gap_to_expert(name: str, result: dict) -> str:
    """按评估随机种子配对，比较一种策略与专家策略。"""
    difference = shortfall_bps(result) - shortfall_bps(expert_results)
    standard_error = float(difference.std(ddof=1) / np.sqrt(difference.size))
    return (
        f"- **{name}**: {difference.mean():+.2f} bps per episode against the expert, where a "
        f"positive number is the more expensive policy. Standard error {standard_error:.2f}, so "
        f"a gap of {abs(difference.mean()) / standard_error:.1f} standard errors."
    )


gap_lines = "\n".join(
    gap_to_expert(name, result)
    for name, result in [
        ("BC linear", bc_linear_results),
        ("BC neural net", bc_nn_results),
        ("MaxEnt-derived", maxent_policy_results),
        ("Feature-match-derived", feature_match_policy_results),
    ]
)
maxent_top_feature, maxent_top_weight = maxent_sorted[0]
feature_top_feature, feature_top_weight = feature_match_sorted[0]
display(
    Markdown(f"""
**Every fitted policy lands within a couple of standard errors of the expert on cost.** Against
it, on {N_EVALUATION_EPISODES} paired episodes:

{gap_lines}

That is a comparison of costs and nothing more. In particular it does not show that the clones
stayed inside the states the demonstrations covered. A clone that predicts a slightly different
pace trades a slightly different quantity, which moves the inventory its next observation
reports, so it can leave the demonstrated distribution however small the cost gap turns out to
be; showing that it did not would take a measurement of state coverage, and this notebook does
not make one. What can be said about the demonstrator is that it is nearly constant - the
reference pace at every step, the conversion's maximum on the last - which leaves a clone
little to get wrong and these columns little to separate.

**An inferred reward is a statement about covariance, not about preference.** The
maximum-entropy fit puts its largest coefficient on **{maxent_top_feature}**
({maxent_top_weight:+.3f}) and feature matching on **{feature_top_feature}**
({feature_top_weight:+.3f}), from the same demonstrations, under the same features, describing
the same behaviour. Two objectives disagreeing about which feature carries the explanation is
the normal case for a linear reward over correlated features, and it is what
non-identifiability looks like in practice. The test worth applying to any such weight is
whether the demonstrator could have read the feature at all: TWAP reads neither the depth nor
the volatility the observation reports, so a large weight on either would have been a
correlate rather than a preference.

**Check what an optimiser is descending before reading its stopping point.** The
maximum-entropy log likelihood moves from {irl_result["history"]["log_likelihood"][0]:.3f} to
{irl_result["history"]["log_likelihood"][-1]:.3f} over its iterations, which is a number that
means something because there is an objective. Feature matching ends with a residual moment gap
of {feature_match_result["history"]["gradient_norm"][-1]:.3f}, which is not a value it was
minimising, and a smaller one would not have meant a better fit.

**Matching a cost is not recovering a policy.** Both reward-derived policies sit close to the
expert on cost, which here is a low bar: an episode's shortfall is mostly what the price did
over it, and any schedule that trades steadily pays a similar amount. Whether either recovered
the expert's *behaviour* is the action-distribution figure in section 5, not the cost column,
and the two rewards behind those policies disagree about which feature explains the
demonstrations at all.

### Known limitations

- Exact maximum-entropy inference normalises over every trajectory the environment admits. This
  implementation normalises over {N_CANDIDATE_TRAJECTORIES} proposals plus the training
  demonstrations, so the likelihood is over that bank. Widening the bank changes the estimate.
- The reward is linear in eight hand-chosen features. A reward the expert actually optimises but
  that is not in that span cannot be recovered, and several of the eight are strongly correlated
  along the expert's own paths, so the coefficients are not separately identified.
- The diagnostic policies are one-step mappings from the inferred reward, not solutions of the
  control problem it defines. They say what the reward prefers locally, not what an agent
  trained on it would do.
- One demonstrator, one environment, one seed. The comparison between the two inference
  procedures is an illustration of how they differ, not a measurement of which recovers more.
- Absolute shortfall over these episodes is dominated by the realised price path rather than by
  the schedule. Only the paired differences above are informative about the policies; the level
  is not.

**Next**: `07_backtest_with_impact` leaves inference aside and asks what market impact does to a
strategy's reported performance when the backtest stops assuming fills are free.
""")
)
