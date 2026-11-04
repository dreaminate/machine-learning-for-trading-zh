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
# <a id="alternative-data-evaluation-defi-tvl-case-study"></a>
#
# # 另类数据评估：DeFi TVL 案例
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.4 节（理解另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 数据供应商的宣传总是同一套说辞：我们有别人没有的序列，而且回测效果很好。判断是否要购买数据——在本例中，是判断是否要
# 花两周时间整合一个免费的数据源——则是另一项工作。上一个 Notebook 完成了其中一部分；本 Notebook 会走完整个评估流程。
#
# 数据集进入研究流程前，必须回答四个问题，它们不能互相替代：它能预测什么吗？数据本身可靠吗？使用是否合法，其中是否包含
# 重大非公开信息？数据带来的价值是否值得承担维护成本？第一个和最后一个问题通过测量回答；第二个先测量再判断；第三个是
# **硬性门槛**，无论其他三项结果如何，它都能阻止整合。
#
# 本次评估的数据集是 DeFi Llama 的总锁定价值序列，它可以免费获取，因此商业问题关注的是工程时间而非许可费用。这也让评估
# 更直接：无需用数据价格为整合行为辩护。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 将另类数据评估整理为四个问题，并指出哪一项可以单独阻止整合。
# - 用多种定义和期限衡量信号与前向收益之间的关系，并在每项统计中校正这些期限造成的重叠。
# - 识别从多项测量关系中挑选最强者会如何影响显著性，并报告测量数量。
# - 衡量关系随时间的稳定性，而不是只报告整个样本的一个数值。
# - 检查序列中的缺口、空值和不合理变动，并区分数据缺陷与早期历史数据的特征。
# - 解释为什么缺少历史版本会成为回测的硬性门槛，无论其他审计结果如何。
# - 根据给定的基金规模和配置比例，计算信号必须达到多少毛收益才能覆盖持有成本。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 两种数据源均可免费获取，并由同一个下载器缓存在本地：
#
# ```bash
# python data/crypto/onchain/download.py
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **数据来源**：[`09_onchain_fundamentals`](09_onchain_fundamentals.ipynb) 介绍 TVL 序列
# - **相关内容**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb) 衡量了具备历史版本记录的序列的修订
#
# <a id="the-four-questions"></a>
#
# ## 四个评估问题
#
# | 问题 | 如何回答 | 能否单独阻止整合？ |
# |----------|-----------------|--------------------------|
# | **信号** | 它与前向收益是否相关？这种关系随时间是否稳定？ | 否；信号弱意味着不应优先处理 |
# | **数据** | 覆盖范围、缺口、方法，以及能否还原历史当时的状态 | 可以，若历史无法还原 |
# | **法律** | 数据如何取得、是否含有重大非公开信息、许可允许哪些用途 | 可以 |
# | **商业** | 维护数据的成本与其所影响的资金规模相比如何 | 否；它决定信号需要达到的门槛 |

# %%
"""另类数据评估：DeFi TVL 案例研究——基于真实另类数据源测量四个评估维度。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm

from data import load_coingecko_ohlcv, load_defillama_chain_tvl
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 下方设置分为三组。信号定义和期限决定测量多少种关系，这个数量是多重比较讨论的关键。审计阈值决定什么算是不合理变动以及
# 早期历史从何处截断。成本假设决定盈亏平衡计算，也是最值得读者替换为自身假设的一组设置。

# %% tags=["parameters"]
HORIZONS = [7, 14, 30, 60]  # 前向收益的期限，单位为天
ZSCORE_DAYS = 90  # 标准化 TVL 水平所用的窗口
ROLLING_WINDOW = 180  # 衡量关系稳定性所用的窗口
MODERN_ERA_START = "2020-01-01"  # 不再将历史视为启动期曲线的审计起点
EXTREME_DAILY_MOVE = 0.20  # 单日变动大于此值时标记检查
INTEGRATION_HOURS = 40  # 将数据源接入流程的一次性工程工时
MAINTENANCE_HOURS = 20  # 每年维持数据源运行所需工时
HOURLY_RATE = 150  # 工程师每小时的全成本，单位为美元
DATA_FEES = 0  # DeFi Llama 不收取该序列的数据费用
ALLOCATION_SHARE = 0.10  # 该信号将影响的基金资金占比
TARGET_RETURN_ON_COST = 3.0  # 研究预算要求的成本回报倍数

# %% [markdown]
# <a id="1-the-data-under-evaluation"></a>
#
# ## 1. 本次评估的数据
#
# 两条序列：待评估的 TVL 历史，以及用于交易决策的以太币价格。

# %%
tvl = (
    load_defillama_chain_tvl("total").sort("timestamp").with_columns(tvl_bn=pl.col("tvl_usd") / 1e9)
)
# CoinGecko 免费层会在当天日线后附加实时快照，因此最后一个日期可能
# 出现两次；应保留较晚的一行。
eth = (
    load_coingecko_ohlcv("ethereum")
    .select("timestamp", pl.col("price_usd").alias("eth_price"))
    .group_by("timestamp")
    .agg(pl.col("eth_price").last())
    .sort("timestamp")
)
panel = tvl.join(eth, on="timestamp", how="inner").sort("timestamp")

print(f"TVL history: {len(tvl):,} days, {tvl['timestamp'].min()} to {tvl['timestamp'].max()}")
print(f"Price history: {len(eth):,} days, {eth['timestamp'].min()} to {eth['timestamp'].max()}")
print(f"Joined: {len(panel):,} days, {panel['timestamp'].min()} to {panel['timestamp'].max()}")

# %% [markdown]
# <a id="2-signal-does-it-relate-to-forward-returns"></a>
#
# ## 2. 信号：它与前向收益相关吗？
#
# 将水平值转换为信号有三种方式，每种都用四个期限检验。共形成 12 种关系，记住这个数量很重要：无论是否存在真实关系，12 个
# 相关系数中的最大值都会高于单独一个相关系数。
#
# 前向收益根据每个窗口两端的价格计算。连续窗口除了相邻边界的一天外几乎完全重叠，因此下方每项统计都使用 Newey-West 标准误，
# 滞后阶数设为比对应前向期限短一天。

# %%
SIGNALS = {
    "growth_7d": pl.col("tvl_bn").pct_change(7),
    "growth_30d": pl.col("tvl_bn").pct_change(30),
    f"zscore_{ZSCORE_DAYS}d": (pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(ZSCORE_DAYS))
    / pl.col("tvl_bn").rolling_std(ZSCORE_DAYS),
}
FORWARD = {f"fwd_{h}d": pl.col("eth_price").shift(-h) / pl.col("eth_price") - 1 for h in HORIZONS}
measured = panel.with_columns(**SIGNALS).with_columns(**FORWARD)
measured.select("timestamp", *SIGNALS, *FORWARD).tail(3)


# %%
def relationship(frame: pl.DataFrame, signal: str, forward: str, horizon: int) -> dict:
    """计算 `signal` 与 `forward` 的相关性，并使用校正窗口重叠的 t 统计量。"""
    pair = frame.select(signal, forward).drop_nulls()
    x, y = pair[signal].to_numpy(), pair[forward].to_numpy()
    fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": horizon - 1})
    return {
        "signal": signal,
        "horizon_days": horizon,
        "observations": len(pair),
        "independent_windows": round(len(pair) / horizon, 1),
        "correlation": float(np.corrcoef(x, y)[0, 1]),
        "t_statistic": float(fit.tvalues[1]),
    }


relationships = pl.DataFrame(
    [
        relationship(measured, signal, f"fwd_{horizon}d", horizon)
        for signal in SIGNALS
        for horizon in HORIZONS
    ]
)
relationships.sort(pl.col("correlation").abs(), descending=True)

# %% [markdown]
# 这张表的重点是并排查看相关系数和 t 统计量。宣传材料会突出其中最大的相关系数；对应的 t 统计量说明了为什么不应采信它。

# %%
grid = relationships.pivot(on="horizon_days", index="signal", values="t_statistic")
signals_order = list(SIGNALS)
fig = go.Figure(
    go.Heatmap(
        z=[grid.filter(pl.col("signal") == s).drop("signal").row(0) for s in signals_order],
        x=[f"{h} days" for h in HORIZONS],
        y=signals_order,
        colorscale=[[0.0, COLORS["negative"]], [0.5, COLORS["silver"]], [1.0, COLORS["positive"]]],
        zmid=0,
        zmin=-2,
        zmax=2,
        text=[
            [f"{v:.2f}" for v in grid.filter(pl.col("signal") == s).drop("signal").row(0)]
            for s in signals_order
        ],
        texttemplate="%{text}",
        textfont={"size": 14},
        colorbar=dict(title="t"),
    )
)
fig.update_layout(
    title="No signal and horizon pair reaches a t-statistic of two",
    xaxis_title="Forward return horizon",
    yaxis_title="Signal",
    height=340,
)
show_plotly_with_alt(
    fig,
    "Heatmap of overlap-corrected t-statistics for three TVL signals against four forward-return "
    "horizons, on a diverging scale bounded at plus and minus two. Every cell sits well inside "
    "the bounds and the colours are pale throughout.",
)

# %% [markdown]
# 色阶固定在正负 2，即常用阈值；达到该值的单元会显示为饱和色，但这里没有任何单元达到。网格中的每种关系都小于自身的不确定
# 性，而且这还没有考虑共测量了 12 种关系：若从零假设下抽取 12 个结果，最大绝对 t 统计量通常会超过这里任何一个。
#
# <a id="stability"></a>
#
# ### 稳定性
#
# 对整个样本计算的相关系数只有一个数值，无法显示它是如何形成的。让窗口在样本上滚动，可以看出这种关系是否持续存在，还是
# 只由某一个阶段造成。

# %%
stability_signal, stability_horizon = "growth_30d", 30
rolling = measured.select("timestamp", stability_signal, f"fwd_{stability_horizon}d").drop_nulls()
rolling_correlations = [
    rolling.slice(i - ROLLING_WINDOW, ROLLING_WINDOW)
    .select(pl.corr(stability_signal, f"fwd_{stability_horizon}d"))
    .item()
    for i in range(ROLLING_WINDOW, len(rolling))
]
rolling_ic = pl.DataFrame(
    {
        "timestamp": rolling["timestamp"][ROLLING_WINDOW:],
        "rolling_correlation": rolling_correlations,
    }
).drop_nulls()

print(f"Windows: {len(rolling_ic):,} of {ROLLING_WINDOW} days each")
print(f"Mean: {rolling_ic['rolling_correlation'].mean():+.3f}")
print(
    f"Range: {rolling_ic['rolling_correlation'].min():+.3f} to {rolling_ic['rolling_correlation'].max():+.3f}"
)
print(
    f"Share of windows with a positive correlation: {(rolling_ic['rolling_correlation'] > 0).mean():.0%}"
)

# %%
fig = px.area(
    rolling_ic.to_pandas(),
    x="timestamp",
    y="rolling_correlation",
    title="The relationship changes sign inside the one year of data available",
    labels={
        "timestamp": "Window ending",
        "rolling_correlation": f"Correlation over the trailing {ROLLING_WINDOW} days",
    },
    color_discrete_sequence=[COLORS["slate"]],
)
fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(height=380)
show_plotly_with_alt(
    fig,
    "Filled line chart of the rolling correlation between thirty-day TVL growth and the "
    "thirty-day forward ether return. The line crosses zero and spends time on both sides of it.",
)

# %% [markdown]
# 滚动窗口之间的重叠程度与前向收益相同，因此这幅图是描述而非检验。它的描述已经足够说明问题：如果关系在一年的数据中就改变
# 了符号，就还不能证明它存在；而样本太短，也无法区分关系不稳定和完全不存在。
#
# **对信号问题的结论是尚未证实，而不是已经失败**；原因在于样本量。一年日度数据对于月度期限来说只有约 10 个独立窗口。
# 要改变结论，需要更长的价格历史，而不是更巧妙的信号。

# %% [markdown]
# <a id="3-data-is-the-series-itself-sound"></a>
#
# ## 3. 数据：序列本身可靠吗？
#
# 需要确认四件事，检查成本都不高：历史覆盖多长时间、是否缺少日期、是否有缺失值，以及是否存在大到不可能为真的单日变动。

# %%
gaps = tvl.with_columns(
    gap_days=(pl.col("timestamp") - pl.col("timestamp").shift(1)).dt.total_days()
)
moves = tvl.with_columns(daily_change=pl.col("tvl_bn").pct_change())
modern = moves.filter(pl.col("timestamp") >= pl.lit(MODERN_ERA_START).str.to_date())

audit = pl.DataFrame(
    {
        "check": [
            "history in years",
            "days absent from the history",
            "missing values",
            f"daily moves above {EXTREME_DAILY_MOVE:.0%}, whole history",
            f"daily moves above {EXTREME_DAILY_MOVE:.0%}, since {MODERN_ERA_START}",
        ],
        "result": [
            f"{(tvl['timestamp'].max() - tvl['timestamp'].min()).days / 365.25:.1f}",
            str(
                int(
                    gaps.select(
                        (pl.col("gap_days") - 1).filter(pl.col("gap_days") > 1).sum()
                    ).item()
                    or 0
                )
            ),
            str(tvl["tvl_usd"].null_count()),
            str(int((moves["daily_change"].abs() > EXTREME_DAILY_MOVE).sum())),
            str(int((modern["daily_change"].abs() > EXTREME_DAILY_MOVE).sum())),
        ],
    }
)
audit

# %% [markdown]
# 两个变动计数是在两个窗口上执行的同一项检查，二者的差异就是发现。几乎所有不合理的日变动都出现在 TVL 以百万计的早期年份；
# 单个协议上线就能让它变化一半。
#
# 应按**日期**筛除这些年份。按水平值设阈值看起来效果相同，实际并非如此：序列从峰值下跌时会再次经过任何较低水平，因此
# 按数值阈值筛查会从之后的回撤中间删掉一些日期。序列因此出现原本不存在的缺口，缺口审计会将它们报告为数据缺陷，而非
# 筛选造成的问题。

# %%
fig = px.scatter(
    moves.drop_nulls("daily_change").to_pandas(),
    x="timestamp",
    y="daily_change",
    title="Implausible daily moves belong to the launch years, not to the series",
    labels={"timestamp": "Date", "daily_change": "One-day change in total value locked"},
    color_discrete_sequence=[COLORS["blue"]],
    opacity=0.5,
)
for level in (EXTREME_DAILY_MOVE, -EXTREME_DAILY_MOVE):
    fig.add_hline(y=level, line_dash="dot", line_color=COLORS["negative"])
fig.add_vline(x=MODERN_ERA_START, line_dash="dash", line_color=COLORS["neutral"])
fig.update_layout(height=400, yaxis_tickformat=".0%")
show_plotly_with_alt(
    fig,
    "Scatter of every one-day change in total value locked against date, with dotted rules at "
    "plus and minus twenty percent and a dashed vertical rule at the start of 2020. Points "
    "outside the rules cluster almost entirely to the left of the vertical.",
)

# %% [markdown]
# <a id="the-hard-gate-no-vintages"></a>
#
# ### 硬性门槛：没有历史版本
#
# 上述所有检查都通过了，但一个尚未检查的问题仍然决定是否过门槛。
#
# DeFi Llama 提供的是该序列**按当前认知修订后的版本**。某个协议纳入覆盖范围时，该协议的历史数据也会一并加入；某种存入
# 代币的价格来源得到修正后，使用该代币的所有历史日期也会重新计算。因此该序列会被追溯修订，而 API 无法查询它在过去某个
# 日期实际报告了什么。
#
# 回测读取的是今天对 2021 年的认知，其中包括 2021 年无人追踪的协议。由于早期版本没有保存在任何地方，无法衡量这种差异
# 有多大。上一个 Notebook 可以根据历史版本档案衡量国债收益率的修订；这里同样的问题却无从回答。
#
# 因此这不是一条注意事项，而是硬性门槛。无法证明基于追溯修订历史计算出的信号在当时也能算出来，再强的信号也无法弥补这一
# 问题。解决办法有两种：从现在起每天保存数据源快照，逐步构建历史版本档案，一年后便会有可用历史；或将所有结论限制在
# 开始保存快照之后的时期。

# %% [markdown]
# <a id="4-legal-how-the-data-was-obtained-and-what-it-is"></a>
#
# ## 4. 法律：数据如何取得、内容是什么
#
# 这是一项定性门槛：只要有一项不通过，无论其他结果如何都会阻止整合。四项信息会逐项记录，而不是计分。

# %%
legal_review = pl.DataFrame(
    {
        "question": [
            "How was the data obtained?",
            "Could it be material non-public information?",
            "What does the licence permit?",
            "What jurisdictional issues attach?",
        ],
        "finding": [
            "Aggregated from public blockchain state, readable by anyone running a node.",
            "No. On-chain balances are public the moment they are written; the aggregation adds "
            "convenience, not access.",
            "Free access with attribution requested and published rate limits; no redistribution "
            "of the raw feed as a product.",
            "Crypto regulation differs by jurisdiction, and an institution's compliance review "
            "attaches to the smart-contract exposure a strategy would take, not to the data.",
        ],
    }
)
legal_review

# %% [markdown]
# 第二行的区分最为关键，而且适用于其他数据集。信息之所以属于重大非公开信息，不是因为它难以获取，而是因为提供者无权提供。
# 停车场的卫星图像和抓取的公开网页都不容易取得，但都不是非公开信息。若有人因对公司负有义务而从公司自有系统整理数据，
# 那么无论获取成本多低，这些数据仍属于非公开信息。

# %% [markdown]
# <a id="5-commercial-what-carrying-it-costs"></a>
#
# ## 5. 商业：持有数据的成本
#
# 免费数据并非没有成本。有人要构建加载器，数据模式变化时也要有人维护；而信号所影响的资金，本可以用于其他用途。问题在于，
# 信号需要赚取多少毛收益，才能达到成本的若干倍。


# %%
def break_even_alpha(aum: float) -> dict:
    """计算两个门槛：覆盖成本所需的收益率，以及达到成本倍数所需的收益率。"""
    annual_cost = DATA_FEES + (INTEGRATION_HOURS + MAINTENANCE_HOURS) * HOURLY_RATE
    capital = aum * ALLOCATION_SHARE
    cost_recovery = annual_cost / capital * 10_000
    return {
        "aum_usd": int(aum),
        "annual_cost_usd": int(annual_cost),
        "capital_informed_usd": int(capital),
        "cost_recovery_bps": round(cost_recovery, 1),
        "target_bps": round(cost_recovery * TARGET_RETURN_ON_COST, 1),
    }


costs = pl.DataFrame([break_even_alpha(aum) for aum in (10e6, 50e6, 500e6, 5e9)])
costs

# %% [markdown]
# 表中的两列是不同的门槛，都值得列出。**成本回收收益率**是信号恰好收回自身成本的收益率。**目标收益率**则是将其乘以研究
# 预算对所资助项目的预期回报倍数后得到的门槛；项目必须超过这个门槛才值得启动，而不只是值得继续。
#
# 无论基金规模如何，成本都相同，因此资金规模越大，两个收益门槛都越低。这是另类数据决策的一般规律，也解释了为什么同一数据集
# 值得一家机构购买，却不值得另一家购买：问题从来不只是信号是否真实，而是它是否真实且足以影响相应规模的资金。
#
# 此处第一年还承担了整合所需工时，因此第二年的成本更低。表中没有计入研究时间的机会成本；这通常是更大的成本，而且不是表格
# 能直接提供的数字。

# %% [markdown]
# <a id="6-the-four-answers-together"></a>
#
# ## 6. 综合四项评估结果
#
# 将问题分开评估，是因为它们应按规则合并，而不是通过算术加权。加权得分可能让强信号抵消未通过的硬性门槛，而这正是这种
# 评估结构要避免的错误。

# %%
verdict = pl.DataFrame(
    {
        "question": ["Signal", "Data", "Legal", "Commercial"],
        "what was measured": [
            f"{len(relationships)} signal-horizon pairs; largest |t| "
            f"{relationships['t_statistic'].abs().max():.2f}; rolling correlation changes sign",
            f"{(tvl['timestamp'].max() - tvl['timestamp'].min()).days / 365.25:.1f} years, no "
            f"missing days, no missing values, {int((modern['daily_change'].abs() > EXTREME_DAILY_MOVE).sum())} "
            f"implausible move since {MODERN_ERA_START}",
            "Public on-chain state; no material non-public information; attribution requested",
            f"${(INTEGRATION_HOURS + MAINTENANCE_HOURS) * HOURLY_RATE:,} a year in engineering, "
            f"no data fees; cost recovery from "
            f"{costs['cost_recovery_bps'].min():.1f} to {costs['cost_recovery_bps'].max():.1f} bps",
        ],
        "outcome": [
            "Unproven on this sample",
            "Blocked: no vintages",
            "Clear",
            "Affordable above mid size",
        ],
        "hard gate": [False, True, True, False],
    }
)
verdict

# %% [markdown]
# 仅凭第二行就能作出决定。数据干净、许可宽松、成本低，这些都无法改变历史数据经过追溯修订且没有旧版本档案这一事实。能改变
# 结论的不是进一步分析，而是从现在起每天保存数据源快照；一年后有了时点历史和足够长的测试样本，再重新评估信号。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. 将各项问题分开，并把硬性门槛与计分项分开处理。综合得分可能让强信号抵消法律不合规或历史无法还原的问题，而这正是该框架
#    要避免的错误决策。
# 2. 统计测量过的关系数量。12 组信号与期限会产生一个最大相关系数，无论真实关系是否存在；只报告最大值而不报告数量，会把
#    筛选结果误当成发现。
# 3. 在每项统计中校正窗口重叠。按日采样的前向收益与相邻收益除了一个边界日外都重叠；筛选表与正式检验都应使用同一种
#    Newey-West 协方差进行校正。
# 4. 如果关系在现有样本中改变了符号，就还不能证明它存在。应将滚动关系图与全样本数值一起报告；样本短时，应将结果视为尚未
#    证实，而不是已经否定。
# 5. 按日期筛查历史，不要按水平值筛查。序列从峰值下跌时会再次经过较低水平，因此水平阈值会从之后回撤的中间删去日期，留下
#    缺口，随后缺口审计会将其误报为数据缺陷。
# 6. 没有历史版本档案的追溯修订序列无法支持回测，无论数据看起来多干净。解决办法是开始保存快照：成本不高，但要过一段时间
#    才能发挥作用。在此之前，应等待，而不是谨慎地继续回测。
# 7. 区分收回成本所需的收益和预算要求项目达到的收益。二者都会随信号影响的资金规模增加而下降，因此同一数据集可能值得一家
#    机构购买，却不值得另一家；不能只问信号本身是否真实。
