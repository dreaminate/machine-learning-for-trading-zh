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
# <a id="deep-hedging-under-transaction-costs"></a>
#
# # 交易成本下的深度对冲
#
# **第 21 章：用于执行与对冲的强化学习**
#
# <a id="purpose"></a>
#
# ## 目的
#
# Black-Scholes 理论指出，持有 $\Delta = \Phi(d_1)$ 单位的标的资产并连续调仓，
# 可以精确复制一份卖出的看涨期权。这一说法中的两个词带来了问题。*连续*调仓无法
# 实现：对冲只能在离散时间点调整，两次调整之间的仓位会有偏差。*精确*复制则假设
# 调仓免费，但事实并非如此：每次调整都要跨越价差。在这两种摩擦下，完美复制不可行，
# 问题便从如何复制转变为接受什么形态的盈亏分布。
#
# 深度对冲直接研究这一问题。它不先根据复制论证推导对冲策略，再设法处理摩擦；
# 而是先确定期末盈亏的风险度量，再让神经网络在现有摩擦下将其最小化。本 Notebook
# 训练了这样一个对冲器，并在完全相同的价格路径和盈亏口径下，将其与解析 delta
# 对冲、考虑摩擦的解析规则、从零实现的同类方法以及表格型基于价值的基准比较。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 写出比例交易成本下对冲卖出期权的自融资盈亏，并用自己的实现核对程序库的实现，
#   而非假定两者一致。
# - 使用 `pfhedge`，以期望损失为目标训练对冲策略，并解释当目标从方差变为尾部风险
#   度量时，对冲策略会发生什么变化。
# - 在 PyTorch 中从零实现同一方法，包括路径滚动、可微盈亏和尾部损失，并使用相同
#   路径与程序库的实现核对。
# - 在查看评估集之前，根据验证集选择训练随机种子，并说明不这样做会带来什么代价。
# - 使用保留尾部信息的经验累积分布函数，根据盈亏分布的形状而非均值比较对冲策略，
#   以呈现直方图会掩盖的尾部情况。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 21.6 节，*应用三：衍生品深度对冲*。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - 第 19 章关于风险度量的内容，涉及风险价值和期望损失。
# - `pfhedge`，项目的主要依赖之一。
# - 若要复现已提交的数值，需要 CUDA 设备。使用固定种子的 PyTorch 训练结果依赖于
#   设备，因此在不同设备、不同 CUDA 或不同 PyTorch 构建版本上运行，盈亏都可能不同。
#   设置单元会打印生成已提交结果时使用的版本。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""交易成本下的深度对冲：将学习到的对冲策略与解析和表格型基准比较。"""

import platform
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
import torch
import torch.nn as nn
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

# Python 3.14 中，导入 pfhedge 时其文档字符串会触发 SyntaxWarning；这与本次运行
# 无关。收敛、溢出和值无效警告仍然显示，因为对冲结果可能受这些情况影响。
warnings.filterwarnings("ignore", category=SyntaxWarning, module="pfhedge")

import pfhedge
from pfhedge.instruments import EuropeanOption, HestonStock
from pfhedge.nn import (
    BlackScholes,
    ExpectedShortfall,
    Hedger,
    MultiLayerPerceptron,
    WhalleyWilmott,
)

import utils  # noqa: F401  - sets the Plotly renderer so figures carry a static PNG
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(
    f"python {platform.python_version()} | pfhedge {pfhedge.__version__} | "
    f"torch {torch.__version__}"
)
print(
    f"cuda build {torch.version.cuda} | device "
    + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
)

# %% tags=["parameters"]
N_PATHS = 10_000  # 训练集、验证集和评估集各自的路径数
N_STEPS = 20  # 从建仓到期权到期之间的调仓机会数
MATURITY = 30 / 365  # 期权期限，以年计
SPOT = 100.0  # 标的资产初始价格，仅用于以货币金额报告盈亏
STRIKE = 100.0  # 对冲看涨期权的行权价；初始时为平值
COST_BPS = 10  # 比例交易成本，以成交名义金额的基点数表示
N_EPOCHS = 200  # 在训练路径上优化器的遍历轮数
EXPECTED_SHORTFALL_Q = 0.05  # 训练目标计算平均损失所用的尾部概率
HESTON_V0_VOL = 0.20  # Heston 过程的初始及长期波动率
HESTON_KAPPA = 1.5  # 方差回复至长期水平的速度
HESTON_SIGMA = 0.35  # 方差过程的波动率
HESTON_RHO = -0.7  # 价格冲击与方差冲击的相关系数
WHALLEY_WILMOTT_RISK_AVERSION = 1.0  # 决定无交易区间宽度的风险厌恶参数
TRAINING_SEEDS = [42, 314, 2718]  # 每个随机种子训练一个模型
VALIDATION_SEED = 777  # 选择训练随机种子时使用的路径
EVAL_SEED = 999  # 计算所有报告数值所用的路径
QLBS_TRAIN_SEED = 10_999  # 训练表格型基准时使用的路径
SEED = 42

# %%
set_global_seeds(SEED)

# pfhedge 内部所有数值均以初始现货价格为单位，因此行权价也采用相同单位表示，
# 最后再将盈亏换算回货币金额。
COST_RATE = COST_BPS / 10_000
PFHEDGE_STRIKE = STRIKE / SPOT
DT = MATURITY / N_STEPS

# %% [markdown]
# <a id="what-the-settings-decide"></a>
#
# ### 参数设定决定什么
#
# `N_STEPS` 和 `COST_BPS` 这两个参数共同形成了要解决的问题。若可连续、免费调仓，
# delta 对冲便是精确的，无需学习。一个月内只有 20 个调仓日，导致两次调仓之间的
# 对冲存在偏差；每次调整又要支付 10 个基点的成本，因此频繁修正的成本可能高于
# 偏差本身。下方各种方法分别给出了如何权衡的答案。

# %%
display(
    Markdown(f"""
- **Instrument**: a European call struck at {STRIKE:,.0f} on an underlying starting at
  {SPOT:,.0f}, expiring in {MATURITY * 365:.0f} days. The notebook is short the option and
  hedges it.
- **Rebalancing**: {N_STEPS} dates, so one adjustment every
  {MATURITY * 365 / N_STEPS:.1f} days.
- **Transaction cost**: {COST_BPS} basis points of the notional traded, charged on every
  adjustment in both directions.
- **Objective**: expected shortfall at {EXPECTED_SHORTFALL_Q:.0%}, the average P&L over the
  worst {EXPECTED_SHORTFALL_Q:.0%} of paths.
- **Paths**: {N_PATHS:,} in each of three independent sets - one to train on, one to select
  the training seed on, one to report every number from.
""")
)

# %% [markdown]
# <a id="1-the-problem-stated-as-a-pl"></a>
#
# ## 1. 用盈亏表述问题
#
# 本 Notebook 卖出一份看涨期权，并在每个区间持有 $\delta_t$ 单位标的资产。初始
# 建仓后，不再为头寸注入或提取资金，因此对冲组合的期末盈亏为
#
# $$\text{P\&L} = \underbrace{\sum_{t} \delta_t (S_{t+1} - S_t)}_{\text{hedge gains}}
#   \; - \; \underbrace{c \sum_{t} |\delta_t - \delta_{t-1}| \, S_t}_{\text{transaction costs}}
#   \; - \; \underbrace{\max(S_T - K, 0)}_{\text{option payoff}}$$
#
# 其中 $c$ 为比例成本率，且 $\delta_{-1} = 0$。这称为**自融资**：对冲交易由其
# 自身收益支付，唯一的外部现金流是到期时应支付的期权收益。
#
# 完美对冲会使该值成为常数。在离散调仓和交易成本下，它成为一个分布；这一问题
# 关注的正是应该选择哪一种分布。
#
# <a id="the-objective-expected-shortfall"></a>
#
# ### 目标：期望损失
#
# $q$ 水平下的**期望损失**，也称条件风险价值，是最差 $q$ 比例路径上的平均盈亏：
#
# $$\mathrm{ES}_q = -\,\mathbb{E}\!\left[\,\text{P\&L} \mid \text{P\&L} \le F^{-1}(q)\,\right]$$
#
# 最小化期望损失和最小化方差并不相同。方差对正向和负向意外同等计量；期望损失
# 只关注亏损尾部。若两种对冲策略最差的 5% 结果相同，那么无论其余分布多么不同，
# 期望损失都会认为它们相同。

# %% [markdown]
# <a id="2-the-market-a-stochastic-volatility-underlying"></a>
#
# ## 2. 市场：具有随机波动率的标的资产
#
# 标的资产遵循 **Heston** 过程：价格波动率本身是随机的，具有均值回复特性，并与
# 价格变动负相关。
#
# $$dS_t = \sqrt{v_t}\,S_t \, dW^S_t, \qquad
# dv_t = \kappa(\theta - v_t)\,dt + \sigma \sqrt{v_t}\, dW^v_t, \qquad
# d\langle W^S, W^v\rangle_t = \rho \, dt$$
#
# 这一选择会影响比较结果的含义。Black-Scholes delta 假定波动率恒定，因此在 Heston
# 路径上，它不仅因离散调仓而产生偏差，也使用了错误的模型。学习到的对冲策略可能
# 捕捉到这一差异。因此，这里的解析基准会使用各路径的实现波动率，而非单一数值：
# 若不如此，它们的劣势将来自模型错配，而非交易摩擦。


# %%
def build_option(seed: int, n_paths: int) -> EuropeanOption:
    """模拟一组相互独立的 Heston 路径及其对应的卖出看涨期权。"""
    torch.manual_seed(seed)
    stock = HestonStock(
        kappa=HESTON_KAPPA,
        theta=HESTON_V0_VOL**2,
        sigma=HESTON_SIGMA,
        rho=HESTON_RHO,
        cost=COST_RATE,
        dt=DT,
        device=DEVICE,
    )
    option = EuropeanOption(stock, maturity=MATURITY, strike=PFHEDGE_STRIKE).to(device=DEVICE)
    option.simulate(n_paths=n_paths)
    return option


train_options = {seed: build_option(seed, N_PATHS) for seed in TRAINING_SEEDS}
validation_option = build_option(VALIDATION_SEED, N_PATHS)
eval_option = build_option(EVAL_SEED, N_PATHS)

# %% [markdown]
# <a id="what-the-paths-look-like"></a>
#
# ### 路径呈现什么特征
#
# 左侧面板显示价格相对于行权价的最终位置，该位置决定期权到期时有多少内在价值。
# 右侧面板显示期权存续期内的波动率：波动率从长期水平起步，随后逐渐分散；能够
# 读取波动率的对冲策略便可据此采取行动。

# %%
eval_spot = eval_option.ul().spot.detach().cpu().numpy()
eval_vol = eval_option.ul().volatility.detach().cpu().numpy()
time_days = np.arange(eval_spot.shape[1]) * DT * 365

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Price paths, in units of the initial spot", "Realised volatility"),
    horizontal_spacing=0.12,
)
for path in range(60):
    fig.add_trace(
        go.Scatter(
            x=time_days,
            y=eval_spot[path],
            line=dict(color=COLORS["blue"], width=0.7),
            opacity=0.35,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=time_days,
            y=eval_vol[path],
            line=dict(color=COLORS["copper"], width=0.7),
            opacity=0.35,
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
fig.add_hline(
    y=PFHEDGE_STRIKE,
    line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
    annotation_text="strike",
    row=1,
    col=1,
)
fig.add_hline(
    y=HESTON_V0_VOL,
    line=dict(color=COLORS["neutral"], width=1.5, dash="dash"),
    annotation_text="long-run level",
    row=1,
    col=2,
)
fig.update_yaxes(title_text="Price / initial spot", row=1, col=1)
fig.update_yaxes(title_text="Volatility", row=1, col=2)
fig.update_xaxes(title_text="Days to expiry", autorange="reversed", row=1, col=1)
fig.update_xaxes(title_text="Days to expiry", autorange="reversed", row=1, col=2)
fig.update_layout(
    title=(
        "Sixty of the evaluation paths, price and volatility"
        "<br><sup>Volatility starts at its long-run level and disperses over the option's "
        "life</sup>"
    ),
    height=430,
)
show_plotly_with_alt(
    fig,
    "Two panels of sixty simulated Heston paths over the option's life, drawn against days to expiry. Left: price paths in units of the initial spot, with a dashed line at the strike. Right: the realised volatility of the same paths, fanning out from a dashed line at its long-run level.",
)

# %% [markdown]
# <a id="3-one-pl-convention-checked-two-ways"></a>
#
# ## 3. 一种盈亏口径，两种方式核验
#
# 下方将比较五种对冲方法，其中三种是在 `pfhedge` 之外计算的。只有所有方法的盈亏
# 都以相同方式度量，比较才有意义。“口径相同”意味着两种实现结果应一致；这需要
# 核验，而不能只作断言。
#
# 核验过程很直接：先采用 Black-Scholes delta 对冲，使用 `pfhedge` 获取其持有的
# 仓位和计算出的盈亏；再根据这些仓位，使用第 1 节的公式重新计算盈亏并进行比较。


# %%
def hedging_pnl(prices: np.ndarray, positions: np.ndarray, strike: float) -> np.ndarray:
    """计算对冲卖出看涨期权的自融资盈亏，每条路径返回一个数值。"""
    if positions.shape != prices[:, :-1].shape:
        raise ValueError(f"Expected positions shape {prices[:, :-1].shape}, got {positions.shape}")
    previous = np.concatenate([np.zeros((positions.shape[0], 1)), positions[:, :-1]], axis=1)
    hedge_gains = (positions * np.diff(prices, axis=1)).sum(axis=1)
    costs = (np.abs(positions - previous) * prices[:, :-1]).sum(axis=1) * COST_RATE
    return hedge_gains - costs - np.maximum(prices[:, -1] - strike, 0.0)


def hedging_pnl_torch(prices: torch.Tensor, positions: torch.Tensor, strike: float) -> torch.Tensor:
    """hedging_pnl 的可微版本，用于训练循环。"""
    previous = torch.cat([torch.zeros_like(positions[:, :1]), positions[:, :-1]], dim=1)
    hedge_gains = (positions * (prices[:, 1:] - prices[:, :-1])).sum(dim=1)
    costs = ((positions - previous).abs() * prices[:, :-1]).sum(dim=1) * COST_RATE
    return hedge_gains - costs - torch.relu(prices[:, -1] - strike)


# %%
bs_model = BlackScholes(eval_option).to(DEVICE)
bs_hedger = Hedger(bs_model, bs_model.inputs()).to(DEVICE)

library_pnl = bs_hedger.compute_pl(eval_option).detach().cpu().numpy()
own_pnl = hedging_pnl(
    eval_spot,
    bs_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1],
    PFHEDGE_STRIKE,
)
convention_gap = float(np.abs(library_pnl - own_pnl).max())
assert convention_gap < 1e-5, f"P&L conventions disagree by {convention_gap}"

display(
    Markdown(f"""
The two implementations agree to **{convention_gap:.2e}** in units of the initial spot, over
all {N_PATHS:,} evaluation paths. Every P&L below is therefore comparable whichever code
produced it, and the from-scratch hedger in section 6 can be trained against the second
implementation without leaving the comparison.
""")
)


# %% [markdown]
# <a id="reporting-statistics"></a>
#
# ### 报告统计量
#
# 用四个数值描述盈亏分布：均值、标准差、目标尾部概率下的期望损失，以及表现最差
# 的单条路径。尾部风险目标关注后两项；基于方差的目标关注前两项。此处将二者并列，
# 以展示其区别。


# %%
def pnl_stats(pnl: np.ndarray) -> dict:
    """以货币金额表示盈亏分布的均值、离散程度和两项尾部统计量。"""
    scaled = np.asarray(pnl) * SPOT
    cutoff = np.percentile(scaled, 100 * EXPECTED_SHORTFALL_Q)
    return {
        "mean": float(np.mean(scaled)),
        "std": float(np.std(scaled)),
        "expected_shortfall": float(np.mean(scaled[scaled <= cutoff])),
        "worst_path": float(np.min(scaled)),
    }


# %% [markdown]
# <a id="4-two-analytical-baselines"></a>
#
# ## 4. 两种解析基准
#
# **Black-Scholes delta** 在每个调仓日持有 $\Phi(d_1)$ 单位标的资产。若标的资产
# 波动率恒定，且允许连续、免费调仓，该策略便可实现精确对冲；它也是各交易台描述
# 对冲策略时所用的参照。该方法没有考虑交易成本，因此需要承担自身调仓计划产生的
# 全部成本。
#
# **Whalley-Wilmott** 将相同思路扩展为考虑交易摩擦的策略。它在成本较小的极限
# 条件下推导出 delta 周围的无交易区间：只要对冲仓位仍在区间内，就不值得为交易
# 支付成本；仓位超出区间后才调到边界。区间宽度随成本率增加而扩大，随风险厌恶
# 参数增大而缩小。因此，这是对学习型对冲策略通过数值方法寻找的同一权衡问题的
# 解析解。

# %%
ww_criterion = ExpectedShortfall(EXPECTED_SHORTFALL_Q).to(DEVICE)
ww_model = WhalleyWilmott(eval_option, a=WHALLEY_WILMOTT_RISK_AVERSION).to(DEVICE)
ww_hedger = Hedger(ww_model, ww_model.inputs(), criterion=ww_criterion).to(DEVICE)

pnl = {
    "Black-Scholes delta": library_pnl,
    "Whalley-Wilmott": ww_hedger.compute_pl(eval_option).detach().cpu().numpy(),
}

# %% [markdown]
# <a id="5-the-deep-hedger"></a>
#
# ## 5. 深度对冲器
#
# `pfhedge` 的 `Hedger` 用网络将状态映射为仓位。状态包含四个数值：价格除以行权价
# 的对数（**对数价内程度**）、距离到期的剩余时间、当前波动率，以及进入当前步骤
# 时持有的仓位。完整路径滚动过程可微，因此期末盈亏的尾部损失可以直接反向传播至
# 网络权重。训练过程中没有任何部分依赖 delta、复制论证或定价公式。
#
# <a id="three-seeds-and-a-selection-made-before-the-evaluation-set-is-touched"></a>
#
# ### 三个随机种子，以及查看评估集前完成的选择
#
# 一次训练运行是从初始化和路径抽样构成的分布中抽取的一份结果。训练三个模型，每个
# 模型使用各自的一组路径；后续采用验证集期望损失在三者中居中的模型。验证路径只
# 用于作出这一选择，不作其他用途。因此，下方报告的所有数值都来自一组既未参与训练，
# 也未参与选择所报告模型的路径。


# %%
def build_deep_hedger() -> Hedger:
    """根据期望损失准则训练的四输入多层感知机。"""
    return Hedger(
        model=MultiLayerPerceptron(in_features=4, out_features=1),
        inputs=["log_moneyness", "time_to_maturity", "volatility", "prev_hedge"],
        criterion=ExpectedShortfall(EXPECTED_SHORTFALL_Q).to(DEVICE),
    ).to(DEVICE)


# %%
seed_runs = []
for seed in TRAINING_SEEDS:
    print(f"Training pfhedge deep hedger, seed {seed}...")
    seed_hedger = build_deep_hedger()
    seed_hedger.fit(train_options[seed], n_epochs=N_EPOCHS, n_paths=N_PATHS, verbose=False)
    validation_stats = pnl_stats(seed_hedger.compute_pl(validation_option).detach().cpu().numpy())
    seed_runs.append({"seed": seed, "hedger": seed_hedger, "validation": validation_stats})

# %%
seed_summary = pl.DataFrame(
    [
        {
            "Training seed": run["seed"],
            "Validation mean": round(run["validation"]["mean"], 4),
            "Validation std": round(run["validation"]["std"], 4),
            "Validation expected shortfall": round(run["validation"]["expected_shortfall"], 4),
            "Validation worst path": round(run["validation"]["worst_path"], 4),
        }
        for run in seed_runs
    ]
).sort("Training seed")

median_es = float(seed_summary["Validation expected shortfall"].median())
representative_seed = int(
    seed_summary.with_columns(
        (pl.col("Validation expected shortfall") - median_es).abs().alias("distance")
    ).sort("distance", "Training seed")["Training seed"][0]
)
deep_hedger = next(run["hedger"] for run in seed_runs if run["seed"] == representative_seed)
pnl["Deep hedging (pfhedge)"] = deep_hedger.compute_pl(eval_option).detach().cpu().numpy()

print(f"Carried forward: seed {representative_seed}")
seed_summary

# %% [markdown]
# <a id="6-the-same-idea-from-scratch"></a>
#
# ## 6. 从零实现相同思路
#
# 上方的程序库调用隐藏了深度对冲的三个关键组成部分，值得亲自实现一次。网络是
# 普通的多层感知机。路径滚动逐步向前进行，并将每个仓位反馈作为下一步输入。损失
# 是根据第 3 节核验过的同一个函数计算的期末盈亏期望损失。有了这三个部分之后，
# 训练就只是普通的 Adam 循环。
#
# 该方法与其他策略一样，在相同 Heston 路径上训练和评估，因此它在比较表中的结果
# 与其他方法具有相同含义。它与 `pfhedge` 对冲器的唯一区别，是程序库有权选择的
# 实现细节：网络层宽度、初始化方式、输出非线性函数，以及如何在批次内估计损失
# 尾部。

# %% [markdown]
# <a id="the-network"></a>
#
# ### 网络
#
# 网络包含三层，输出端使用 sigmoid。sigmoid 将仓位限制在 $[0, 1]$，看涨期权的
# delta 正位于这一范围内。`pfhedge` 网络没有这一约束，这是两种网络最明显的
# 结构差异。


# %%
class FromScratchHedger(nn.Module):
    """将（对数价内程度、到期剩余时间、波动率、前一仓位）映射为当前仓位。"""

    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


# %% [markdown]
# <a id="the-rollout"></a>
#
# ### 路径滚动
#
# 每个调仓日对应一个仓位，并将上一期仓位传入下一期。时间维度上的循环无法向量化，
# 因为每个日期的仓位都是下一日期的输入；这恰恰说明该问题是控制问题，而非回归。


# %%
def rollout(model: nn.Module, spot: torch.Tensor, volatility: torch.Tensor) -> torch.Tensor:
    """返回每个区间持有的仓位，形状为 (n_paths, n_steps)。"""
    n_paths, n_times = spot.shape
    position = torch.zeros(n_paths, device=spot.device)
    positions = []
    for t in range(n_times - 1):
        features = torch.stack(
            [
                torch.log(spot[:, t] / PFHEDGE_STRIKE),
                torch.full_like(spot[:, t], MATURITY - t * DT),
                volatility[:, t],
                position,
            ],
            dim=1,
        )
        position = model(features).squeeze(1)
        positions.append(position)
    return torch.stack(positions, dim=1)


def expected_shortfall_loss(pnl: torch.Tensor) -> torch.Tensor:
    """返回盈亏张量的期望损失，作为需要最小化的损失函数。"""
    cutoff = torch.quantile(pnl, EXPECTED_SHORTFALL_Q)
    tail = pnl[pnl <= cutoff]
    return -pnl.mean() if tail.numel() == 0 else -tail.mean()


# %% [markdown]
# <a id="training"></a>
#
# ### 训练
#
# 在代表性 `pfhedge` 训练所使用的相同路径上，使用全批次 Adam 训练相同轮数。

# %%
torch.manual_seed(representative_seed)
scratch_model = FromScratchHedger().to(DEVICE)
optimizer = torch.optim.Adam(scratch_model.parameters(), lr=0.01)

scratch_train_option = train_options[representative_seed]
scratch_train_spot = scratch_train_option.ul().spot.to(DEVICE)
scratch_train_vol = scratch_train_option.ul().volatility.to(DEVICE)

training_loss = []
for epoch in range(N_EPOCHS):
    optimizer.zero_grad()
    loss = expected_shortfall_loss(
        hedging_pnl_torch(
            scratch_train_spot,
            rollout(scratch_model, scratch_train_spot, scratch_train_vol),
            PFHEDGE_STRIKE,
        )
    )
    loss.backward()
    optimizer.step()
    training_loss.append(float(loss.detach()))

print(f"From-scratch training complete over {N_EPOCHS} epochs")

# %%
scratch_model.eval()
with torch.no_grad():
    pnl["Deep hedging (from scratch)"] = (
        hedging_pnl_torch(
            eval_option.ul().spot.to(DEVICE),
            rollout(
                scratch_model,
                eval_option.ul().spot.to(DEVICE),
                eval_option.ul().volatility.to(DEVICE),
            ),
            PFHEDGE_STRIKE,
        )
        .cpu()
        .numpy()
    )

# %% [markdown]
# <a id="the-training-curve"></a>
#
# ### 训练曲线
#
# 损失为训练路径盈亏的期望损失，因此对冲对尾部的保护越好，损失就越低。如果曲线
# 到最后一轮仍在下降，说明训练停在哪里由预算决定，而非由方法本身决定。

# %%
fig = go.Figure(
    go.Scatter(
        x=list(range(1, N_EPOCHS + 1)),
        y=training_loss,
        line=dict(color=COLORS["blue"], width=2),
    )
)
fig.update_layout(
    title="Expected shortfall of the training paths, by epoch",
    xaxis_title="Epoch",
    yaxis_title="Expected shortfall (units of initial spot)",
    height=380,
)
show_plotly_with_alt(
    fig,
    "A single line of the from-scratch hedger's training loss, the expected shortfall of the training paths' profit and loss, against the epoch number.",
)

# %% [markdown]
# <a id="7-a-value-based-baseline"></a>
#
# ## 7. 基于价值的基准
#
# 到目前为止，每种对冲策略都直接学习仓位。基于价值的方法则学习每种状态下各个
# 仓位的*价值*，再采取贪心行动。这里使用的是受 Halperin 的 QLBS 表述启发的紧凑
# 表格型 Q-learning：状态是对数价内程度、时间和当前持有仓位组成的粗粒度网格；
# 行动是 0 到 1 之间的十一个仓位之一；每步奖励是单步成本的二次函数，
#
# $$R(c) = -c - \lambda c^2$$
#
# 该奖励同时惩罚成本大小和成本的离散程度。这一基准用于提供直观参照，并非复现
# 论文：这里使用均值-方差奖励，而非论文中的奖励；离散粒度也足够粗，可在一个
# Notebook 小节中完成。


# %%
MONEYNESS_BINS = np.linspace(-0.3, 0.3, 7)
TIME_BINS = np.linspace(0, 1, 5)
HEDGE_LEVELS = np.linspace(0, 1, 11)
QLBS_RISK_AVERSION = 0.5
QLBS_LEARNING_RATE = 0.1
QLBS_DISCOUNT = 0.99


def state_index(spot_level: float, step: int, position_index: int) -> tuple[int, int, int]:
    """将连续状态映射到表格网格。"""
    moneyness = np.clip(
        np.digitize(np.log(spot_level / PFHEDGE_STRIKE), MONEYNESS_BINS) - 1,
        0,
        len(MONEYNESS_BINS) - 1,
    )
    elapsed = np.clip(np.digitize(step * DT / MATURITY, TIME_BINS) - 1, 0, len(TIME_BINS) - 1)
    return (moneyness, elapsed, position_index)


# %% [markdown]
# 每条路径贡献一轮时序差分更新。探索率随路径数逐步下降，因此早期通过随机行动
# 填充表格，后期再通过贪心行动进行改进。


# %%
def qlbs_update(q_table: np.ndarray, path: np.ndarray, exploration: float) -> None:
    """沿一条价格路径应用表格型 Q-learning 更新，并原地修改数据。"""
    position_index = len(HEDGE_LEVELS) // 2
    for t in range(len(path) - 1):
        state = state_index(path[t], t, position_index)
        action = (
            np.random.randint(len(HEDGE_LEVELS))
            if np.random.random() < exploration
            else int(np.argmax(q_table[state]))
        )
        step_cost = COST_RATE * abs(HEDGE_LEVELS[action] - HEDGE_LEVELS[position_index]) * path[t]
        step_pnl = step_cost - HEDGE_LEVELS[action] * (path[t + 1] - path[t])
        reward = -step_pnl - QLBS_RISK_AVERSION * step_pnl**2

        if t < len(path) - 2:
            next_state = state_index(path[t + 1], t + 1, action)
            target = reward + QLBS_DISCOUNT * np.max(q_table[next_state])
        else:
            terminal = HEDGE_LEVELS[action] * path[-1] - max(path[-1] - PFHEDGE_STRIKE, 0.0)
            terminal -= COST_RATE * abs(HEDGE_LEVELS[action]) * path[-1]
            target = terminal - QLBS_RISK_AVERSION * terminal**2

        q_table[state + (action,)] += QLBS_LEARNING_RATE * (target - q_table[state + (action,)])
        position_index = action


# %% [markdown]
# 该基准在自己独立的一组路径上训练。若在相同路径上训练和评估，表格可能会记住
# 实现的价格路径；即便网格如此粗糙，它也足以做到这一点。

# %%
set_global_seeds(SEED)
qlbs_train_spot = build_option(QLBS_TRAIN_SEED, N_PATHS).ul().spot.detach().cpu().numpy()

q_table = np.zeros((len(MONEYNESS_BINS), len(TIME_BINS), len(HEDGE_LEVELS), len(HEDGE_LEVELS)))
for path_idx, price_path in enumerate(qlbs_train_spot):
    qlbs_update(q_table, price_path, exploration=max(0.1, 1.0 - path_idx / (N_PATHS * 0.5)))

print(f"Tabular Q-learning complete; table shape {q_table.shape}")

# %%
qlbs_positions = np.zeros((eval_spot.shape[0], eval_spot.shape[1] - 1))
for path_idx, price_path in enumerate(eval_spot):
    position_index = len(HEDGE_LEVELS) // 2
    for t in range(len(price_path) - 1):
        position_index = int(np.argmax(q_table[state_index(price_path[t], t, position_index)]))
        qlbs_positions[path_idx, t] = HEDGE_LEVELS[position_index]

pnl["Tabular Q-learning"] = hedging_pnl(eval_spot, qlbs_positions, PFHEDGE_STRIKE)

# %% [markdown]
# <a id="8-compare-the-five-hedges"></a>
#
# ## 8. 比较五种对冲方法
#
# <a id="the-distributions"></a>
#
# ### 分布
#
# 经验累积分布函数以各路径的盈亏值为横轴，并以表现更差的路径所占比例为纵轴。
# 该图适用于本次比较，因为目标关注的是分布左端：在纵轴上的任意高度，曲线更靠右
# 表示对应分位数上的结果更好；曲线在图底部的排序，则反映目标关注的尾部排序。

# %%
COLOR_BY_METHOD = {
    "Black-Scholes delta": COLORS["blue"],
    "Whalley-Wilmott": COLORS["neutral"],
    "Deep hedging (pfhedge)": COLORS["copper"],
    "Deep hedging (from scratch)": COLORS["amber"],
    "Tabular Q-learning": COLORS["slate"],
}

fig = go.Figure()
for name, values in pnl.items():
    ordered = np.sort(np.asarray(values) * SPOT)
    fig.add_trace(
        go.Scatter(
            x=ordered,
            y=np.arange(1, ordered.size + 1) / ordered.size,
            mode="lines",
            name=name,
            line=dict(color=COLOR_BY_METHOD[name], width=2),
        )
    )
fig.add_hline(
    y=EXPECTED_SHORTFALL_Q,
    line=dict(color=COLORS["neutral"], width=1, dash="dot"),
    annotation_text="objective's tail probability",
)
fig.update_layout(
    title=(
        "Cumulative distribution of hedged P&L, all methods on the same paths"
        "<br><sup>At any height, a curve further right had a better outcome at that "
        "percentile</sup>"
    ),
    xaxis_title="P&L (currency, per unit of initial spot value)",
    yaxis_title="Fraction of paths at or below",
    height=480,
    legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "One empirical cumulative distribution curve per hedging method over the terminal profit and loss of the evaluation paths, with a dotted horizontal line at the objective's tail probability.",
)

# %% [markdown]
# <a id="the-same-distributions-as-boxes"></a>
#
# ### 同一组分布的箱线图
#
# 累积分布曲线能区分尾部，但会压缩中间部分；箱线图则恰好相反。因此结合两图，
# 可以同时看到各种方法的整体表现和出现不利情况时的表现。

# %%
fig = go.Figure()
for name, values in pnl.items():
    fig.add_trace(
        go.Box(
            y=np.asarray(values) * SPOT,
            name=name,
            marker_color=COLOR_BY_METHOD[name],
            boxpoints=False,
            boxmean=True,
        )
    )
fig.update_layout(
    title="Hedged P&L by method, on identical evaluation paths",
    xaxis_title="Hedging method",
    yaxis_title="P&L (currency)",
    height=460,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "A box per hedging method over the terminal profit and loss of every evaluation path, with the mean marked.",
)

# %% [markdown]
# <a id="the-statistics"></a>
#
# ### 统计量

# %%
stats_by_method = {name: pnl_stats(values) for name, values in pnl.items()}
pl.DataFrame(
    [
        {
            "Method": name,
            "Mean P&L": round(stats["mean"], 4),
            "Std dev": round(stats["std"], 4),
            f"Expected shortfall ({EXPECTED_SHORTFALL_Q:.0%})": round(
                stats["expected_shortfall"], 4
            ),
            "Worst path": round(stats["worst_path"], 4),
        }
        for name, stats in stats_by_method.items()
    ]
)

# %% [markdown]
# <a id="9-what-the-hedges-do-on-one-path"></a>
#
# ## 9. 对冲策略在一条路径上的表现
#
# 统计量说明分布之间有何差异；此处展示差异背后的原因。五种方法都沿同一条路径
# 滚动计算，上方显示价格，下方显示仓位。因此，可以将对冲调整与触发调整的价格
# 变动联系起来解读。

# %%
delta_positions = bs_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
ww_positions = ww_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
deep_positions = deep_hedger.compute_hedge(eval_option).detach().cpu().numpy()[:, 0, :-1]
with torch.no_grad():
    scratch_positions = (
        rollout(
            scratch_model,
            eval_option.ul().spot.to(DEVICE),
            eval_option.ul().volatility.to(DEVICE),
        )
        .cpu()
        .numpy()
    )

positions_by_method = {
    "Black-Scholes delta": delta_positions,
    "Whalley-Wilmott": ww_positions,
    "Deep hedging (pfhedge)": deep_positions,
    "Deep hedging (from scratch)": scratch_positions,
    "Tabular Q-learning": qlbs_positions,
}

# %%
PATH = 0
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Price and strike", "Position held"],
    row_heights=[0.35, 0.65],
    vertical_spacing=0.10,
)
fig.add_trace(
    go.Scatter(
        x=time_days,
        y=eval_spot[PATH],
        line=dict(color=COLORS["blue"], width=2),
        showlegend=False,
    ),
    row=1,
    col=1,
)
fig.add_hline(
    y=PFHEDGE_STRIKE, line=dict(color=COLORS["neutral"], width=1, dash="dash"), row=1, col=1
)
for name, positions in positions_by_method.items():
    series = np.asarray(positions[PATH], dtype=float)
    if not np.isfinite(series).any():
        continue
    fig.add_trace(
        go.Scatter(
            x=time_days[:-1],
            y=series,
            name=name,
            line=dict(color=COLOR_BY_METHOD[name], width=2),
        ),
        row=2,
        col=1,
    )
fig.update_yaxes(title_text="Price / initial spot", row=1, col=1)
fig.update_yaxes(title_text="Units of the underlying", row=2, col=1)
fig.update_xaxes(title_text="Days from inception", row=2, col=1)
fig.update_layout(
    title="Five hedges along one evaluation path",
    height=680,
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
)
show_plotly_with_alt(
    fig,
    "Two stacked panels over one evaluation path. Top: the price against a dashed line at the strike. Bottom: the position each of the five hedging methods held over each interval.",
)

# %% [markdown]
# <a id="10-key-takeaways"></a>
#
# ## 10. 主要结论

# %%
turnover = {
    name: float(
        np.mean(
            np.abs(
                np.diff(
                    np.concatenate(
                        [np.zeros((positions.shape[0], 1)), np.asarray(positions, dtype=float)],
                        axis=1,
                    ),
                    axis=1,
                )
            ).sum(axis=1)
        )
    )
    for name, positions in positions_by_method.items()
}
turnover_lines = "\n".join(
    f"- **{name}**: expected shortfall "
    f"{stats_by_method[name]['expected_shortfall']:.3f}, standard deviation "
    f"{stats_by_method[name]['std']:.3f}, and {turnover[name]:.2f} units of the underlying "
    f"traded over the option's life."
    for name in positions_by_method
)

display(
    Markdown(f"""
{turnover_lines}

**A hedge is a distribution, not a number.** Once rebalancing is discrete and costly, no
strategy makes the P&L constant, and the only honest comparison is between shapes. Two of the
statistics above describe the middle of the distribution and two describe its left tail; a
method can lead on one pair and trail on the other, and reporting only a mean would hide
exactly the difference the objective was chosen to create.

**Train against the measure you report.** The two deep hedgers minimise the expected shortfall
of terminal P&L, so that is the column their training was aimed at. Neither is optimising the
standard deviation, and neither should be expected to lead on it. The analytical baselines
optimise neither: the delta hedge minimises replication error under assumptions this market
violates, and the Whalley-Wilmott band minimises a cost-adjusted objective in the limit of
small costs.

**Turnover is the mechanism, and it is directly observable.** The whole argument for a
cost-aware hedge is that it trades less, which it pays for by carrying more mismatch between
rebalancing dates. The traded quantity above is that mechanism measured; the tail statistic is
whether the exchange was worth making on these paths.

**Verify a shared convention rather than assuming it.** Three of these methods compute their
P&L outside `pfhedge`. Section 3 checks the two implementations against each other on the same
positions, which costs one assertion and is the only thing standing between this comparison and
a table whose rows were computed by different rules.

### Known limitations

- The market is a simulator with a known generating process. There is no model risk, no jump,
  no gap and no liquidity constraint, and the volatility the hedges read is the true volatility
  rather than an estimate of it.
- Fills are assumed at the modelled price with a fixed proportional cost. A real hedge faces a
  bid-ask spread that varies, and it faces it hardest in precisely the states where a cost-aware
  hedge is most likely to need to trade.
- Every method here is evaluated on one set of {N_PATHS:,} paths from one seed. The seed
  selection in section 5 protects the reported numbers from being tuned on them, but it does not
  turn one evaluation draw into a confidence interval.
- The tabular baseline is coarse by construction: {len(MONEYNESS_BINS)} moneyness bins,
  {len(TIME_BINS)} time bins and {len(HEDGE_LEVELS)} positions. It is here for the contrast
  between learning a value and learning a policy, not as a competitive method.

**Next**: `06_inverse_reinforcement_learning` turns the problem around, and asks what objective
a trader was pursuing given only the trades they made.
""")
)
