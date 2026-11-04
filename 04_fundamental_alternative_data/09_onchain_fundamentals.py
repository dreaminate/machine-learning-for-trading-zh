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
# <a id="on-chain-fundamentals-defi-tvl-as-alternative-data"></a>
#
# # 链上基本面：将 DeFi TVL 作为另类数据
#
# **第 4 章：基本面数据与另类数据**
# **Docker 镜像**：`ml4t`
# **对应章节**：第 4.4 节（理解另类数据）
#
# <a id="purpose"></a>
#
# ## 目的
#
# 公共区块链记录每笔交易，因此在其他市场中属于商业秘密的数量，在这里都可以直接读取：每个借贷池、交易所和金库中存入了多少
# 资金。将一条链上各协议的数值相加，就是**锁定总价值**；它是去中心化金融中最接近基本面数据的指标。
#
# 这也是一个合适的案例，用来回答本章本节关心的问题：不是“这份数据集衡量什么”，而是“是否值得将它纳入分析”。本 Notebook
# 检验一个直观假设——流入 DeFi 的资金会先于以太币价格上涨——并尝试对其进行测量。大部分工作最终是在确认现有数据能说明
# 的内容有多有限；这正是诚实评估另类数据时常见的结果，也说明为什么要先评估，再考虑整合。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# 完成本 Notebook 后，你将能够：
#
# - 定义总锁定价值（TVL），并说明它能衡量什么、不能衡量什么。
# - 加载链级 TVL 历史和相匹配的价格序列，并判断二者中哪一项决定可研究的时间窗口。
# - 以真实总量为基准展示构成比例，而不是以所选子集为基准。
# - 将指标水平转换为动量和状态特征，并说明各自使用的窗口。
# - 检验信号能否预测前向收益，并校正前向收益窗口重叠造成的影响。
# - 统计结果背后的独立观测数量，并据此判断结果是否足以支持行动。
#
# <a id="prerequisites"></a>
#
# ## 先决条件
#
# 两种数据源均可免费获取，并由同一个下载器缓存到本地，因此本 Notebook 不会访问网络：
#
# ```bash
# python data/crypto/onchain/download.py --dataset defillama
# python data/crypto/onchain/download.py --dataset coingecko
# ```
#
# <a id="cross-references"></a>
#
# ## 交叉参考
#
# - **相关内容**：[`07_macro_data_alignment`](07_macro_data_alignment.ipynb)（对宏观序列采用同样的发布日期校正规则）
# - **下游**：[`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb)（将完整尽职调查框架应用于这份数据集）
#
# <a id="key-concepts"></a>
#
# ## 核心概念
#
# - **总锁定价值（TVL）**：按当前价格计算，存入某条链上去中心化金融协议的加密资产美元价值。
# - **链 TVL**：单条区块链的总锁定价值。**协议 TVL** 则是单个应用的同类指标。
# - **前向收益**：信号观测日*之后*某一指定窗口内实现的收益。信号必须能够预测这一数值才有意义。
# - **重叠窗口**：若前向收益窗口长于采样间隔，相邻前向收益会共享大部分日期。因此，相邻观测并非独立抽样；假设它们独立的
#   检验会夸大显著性。

# %%
"""链上基本面：将 DeFi TVL 作为另类数据来源，分析其能否生成加密资产交易信号。"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import statsmodels.api as sm
from plotly.subplots import make_subplots

from data import load_coingecko_ohlcv, load_defillama_chain_tvl
from utils.style import COLORS, show_plotly_with_alt

# %% [markdown]
# 前向期限决定检验什么。30 天窗口用于检验 TVL 能否预测一个月的以太币收益，这是常见说法所采用的期限；由于该序列按日采样，
# 这也会造成第 6 部分需要校正的窗口重叠。

# %% tags=["parameters"]
CHAINS = ["Ethereum", "Solana", "BSC", "Arbitrum"]  # TVL 规模最大的四条链
FORWARD_DAYS = 30  # 检验信号的收益前向期限
MOMENTUM_DAYS = 30  # 衡量 TVL 增长率的窗口
ZSCORE_DAYS = 90  # 判断 TVL 水平是否异常的窗口
REGIME_Z = 1.0  # 划分三种状态所用的均值标准差倍数
RECENT_DAYS = 30  # 计算构成比例时使用的后向窗口

# %% [markdown]
# <a id="1-what-total-value-locked-measures"></a>
#
# ## 1. 总锁定价值衡量什么
#
# 有人将以太币存入借贷协议时，存款会留在任何人都能读取余额的智能合约中。TVL 是一条链上各协议此类余额的总和，并按当前
# 价格换算成美元。
#
# 由此定义可以推出两个重要性质，都会影响对该数值的解读。第一，TVL 是**存量**而非流量：它无法区分新资金流入和既有存款
# 升值。因此，如果某条链的原生代币价格翻倍、TVL 也翻倍，这并不表示吸引了新资金。第二，TVL **以美元计价，但底层资产以
# 加密货币持有**：即使没有人提款，价格下跌也会使 TVL 下降。
#
# 下表列出数据供应商宣传材料中常见的解读。这些都只是待检验的假设，第 6 部分会检验其中一种。
#
# | 现象 | 常见解读 |
# |---------|----------------------|
# | TVL 增长快于以太币价格 | 新资金流入，而非存款升值 |
# | TVL 下跌但价格持稳 | 资金流出；风险偏好下降 |
# | TVL 激增 | 新协议或收益机会吸引存款流入 |
# | TVL 暴跌 | 遭到攻击、发生连锁清算或出现普遍恐慌 |

# %% [markdown]
# <a id="2-the-tvl-history"></a>
#
# ## 2. TVL 历史
#
# DeFi Llama 免费发布该序列，数据可追溯到 DeFi 领域的早期。首先查看完整时间跨度很重要，因为本 Notebook 后续连接得到的
# 面板仅覆盖其中很小一部分；在阅读结果前，先了解其原因。

# %%
total_tvl = (
    load_defillama_chain_tvl("total").sort("timestamp").with_columns(tvl_bn=pl.col("tvl_usd") / 1e9)
)
print(f"Observations: {len(total_tvl):,}")
print(f"History: {total_tvl['timestamp'].min()} to {total_tvl['timestamp'].max()}")
print(f"Highest level reached: ${total_tvl['tvl_bn'].max():.0f}bn")

# %% [markdown]
# 下方单元会打印图表所标注的关键日期。峰值之后的每个日期，只有当快照延续到该日期之后才会出现：下载器会获取截至今天的
# 历史数据，因此若更新时正好创下历史新高，峰值之后便没有数据；若更新时恰好到达峰值后的最低点，谷值之后也没有数据。这两种
# 都是正常快照而非错误，所以列表会根据数据有条件地生成。

# %%
_peak = total_tvl.filter(pl.col("tvl_bn") == pl.col("tvl_bn").max())
_peak_bn, _peak_at = _peak["tvl_bn"][0], _peak["timestamp"][0]
_landmarks = [("peak", _peak_bn, _peak_at)]
_post = total_tvl.filter(pl.col("timestamp") > _peak_at)
if len(_post):
    _trough = _post.filter(pl.col("tvl_bn") == pl.col("tvl_bn").min())
    _landmarks.append(("post-peak trough", _trough["tvl_bn"][0], _trough["timestamp"][0]))
    _rec = _post.filter(pl.col("timestamp") > _trough["timestamp"][0])
    if len(_rec):
        _high = _rec.filter(pl.col("tvl_bn") == _rec["tvl_bn"].max())
        _landmarks.append(("recovery high", _high["tvl_bn"][0], _high["timestamp"][0]))
_landmarks.append(("latest", total_tvl["tvl_bn"][-1], total_tvl["timestamp"][-1]))
for _label, _bn, _at in _landmarks:
    print(f"  {_label:<18} ${_bn:>6.1f}bn on {_at}   {_bn / _peak_bn:>5.0%} of peak")
total_tvl.tail(3)

# %%
fig = px.line(
    total_tvl.to_pandas(),
    x="timestamp",
    y="tvl_bn",
    title="Total value locked across DeFi, full history",
    labels={"timestamp": "Date", "tvl_bn": "Total value locked (USD billions)"},
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=380)
show_plotly_with_alt(
    fig,
    "Line chart of total value locked across DeFi over the full published history, in billions "
    "of dollars, against a date axis.",
)

# %% [markdown]
# <a id="which-chains-hold-it"></a>
#
# ### 哪些链持有这些资产
#
# 链级序列可以拆分总量。这里加载的是规模最大的几条链；下方的构成比例以**总量**为基准，而不是让各链相互比较，从而能
# 看见其他链所持份额，而不是把它们忽略掉。
#
# 残余项汇总了所有未单独加载的链，因此会与具名链分开报告，而不会像单独一条链那样与它们排序比较。若已加载链合计持有的
# TVL 不到总量的一半，残余项就会是最长的柱；将它与各链并列排序，会让人误以为数百条链的汇总值属于一条链。

# %%
chain_tvl = {}
for chain in CHAINS:
    series = load_defillama_chain_tvl(chain).sort("timestamp")
    chain_tvl[chain] = series
    print(f"{chain}: {len(series):,} observations from {series['timestamp'].min()}")

# %%
recent_total = float(total_tvl.tail(RECENT_DAYS)["tvl_bn"].mean())
composition = pl.DataFrame(
    [
        {
            "chain": chain,
            "tvl_bn": float(series.tail(RECENT_DAYS)["tvl_usd"].mean()) / 1e9,
        }
        for chain, series in chain_tvl.items()
    ]
).sort("tvl_bn", descending=True)
composition = pl.concat(
    [
        composition,
        pl.DataFrame(
            {"chain": ["All other chains"], "tvl_bn": [recent_total - composition["tvl_bn"].sum()]}
        ),
    ]
).with_columns(share=pl.col("tvl_bn") / recent_total)

# 残余项与具名链分开报告，不与它们一起排序。
_named = composition.head(composition.height - 1).sort("share", descending=True)
_residual = composition.row(-1, named=True)
_top = _named.row(0, named=True)
print(f"Largest chain loaded:   {_top['chain']}, {_top['share']:.1%} of the total")
print(f"Other chains loaded:    {_named['share'].sum() - _top['share']:.1%} of the total")
print(f"Not loaded separately:  {_residual['share']:.1%} of the total, in one residual bar")
print(
    f"The largest chain loaded holds "
    f"{'more' if _top['share'] > 1 - _top['share'] else 'less'} than every other bar combined"
)
composition

# %%
fig = px.bar(
    composition.to_pandas(),
    x="share",
    y="chain",
    orientation="h",
    title=f"Share of total value locked by chain, {RECENT_DAYS}-day average",
    labels={"share": "Share of total value locked", "chain": ""},
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=320, xaxis_tickformat=".0%", yaxis=dict(categoryorder="total ascending"))
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of each chain's share of total value locked, averaged over the "
    "trailing window, with one bar per chain loaded and a residual bar for the chains not "
    "loaded separately. Shares are measured against the published total.",
)

# %% [markdown]
# 构成图的目的就是展示上方打印的份额。以已公布的总量而非各链之间的总和为基准，才能看见未入选链的份额；残余柱表示所选
# 范围遗漏了多少 DeFi 市场。若某条链的 TVL 超过其他所有柱之和，那么“DeFi 总量”主要由该链的序列构成，关于总量的结果
# 就不能代表整个领域。

# %% [markdown]
# <a id="3-the-price-series-and-what-bounds-the-study"></a>
#
# ## 3. 价格序列及研究窗口的边界
#
# 检验 TVL 能否预测收益，需要价格数据。CoinGecko 免费层最多提供过去 365 天的数据，因此无论 TVL 序列能追溯多远，连接后的
# 面板都只有一年。这并非无关紧要的细节，而是决定本 Notebook 能得出什么结论的约束；第 6 部分会再次讨论。
#
# 免费层还会在当天午夜的日线之上附加实时日内快照，因此最后一个日历日可能出现两行。与其他数据连接前，会先按日保留最新一行。

# %%
eth = load_coingecko_ohlcv("ethereum").unique(subset="timestamp", keep="last", maintain_order=True)
print(f"Price observations: {len(eth):,}")
print(f"Window: {eth['timestamp'].min()} to {eth['timestamp'].max()}")
print(
    f"TVL history that window discards: {(eth['timestamp'].min() - total_tvl['timestamp'].min()).days:,} days"
)

# %%
panel = (
    total_tvl.join(
        eth.rename({"price_usd": "eth_price", "volume_usd": "eth_volume"}),
        on="timestamp",
        how="inner",
    )
    .sort("timestamp")
    .select("timestamp", "tvl_bn", "eth_price", "eth_volume")
)
print(
    f"Joined panel: {len(panel):,} rows, {panel['timestamp'].min()} to {panel['timestamp'].max()}"
)
panel.tail(3)

# %%
_level_corr = float(panel.select(pl.corr("tvl_bn", "eth_price")).item())
print(f"Pearson correlation of the two levels over the joined window: {_level_corr:.2f}")

# %%
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.1,
    subplot_titles=("Total value locked", "Ether price"),
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"],
        y=panel["tvl_bn"],
        line=dict(color=COLORS["blue"]),
        fill="tozeroy",
        fillcolor="rgba(10, 22, 40, 0.15)",  # 半透明的 COLORS["blue"]
        name="TVL",
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=panel["timestamp"], y=panel["eth_price"], line=dict(color=COLORS["amber"]), name="ETH"
    ),
    row=2,
    col=1,
)
fig.update_yaxes(title_text="USD billions", row=1, col=1)
fig.update_yaxes(title_text="USD", row=2, col=1)
fig.update_layout(
    height=560,
    showlegend=False,
    title="Total value locked and the ether price over the joined window",
)
show_plotly_with_alt(
    fig,
    "Two stacked panels sharing one date axis over the joined panel's window: total value "
    "locked in billions of dollars above, the ether price in dollars below.",
)

# %% [markdown]
# 上方打印相关性，是因为 TVL 的定义决定了这种关系。TVL 是加密资产持仓的美元价值，因此它必然随这些资产的价格变化，并非
# 由某种值得检验的关系造成。要检验 TVL 能否预测价格，就必须使用不再等同于价格本身的指标；因此下方特征采用增长率和
# z-score，而不是水平值。

# %% [markdown]
# <a id="4-features"></a>
#
# ## 4. 特征
#
# 三种指标，各自的窗口都写在名称中：动量窗口内的增长率；相对于更长窗口计算的水平值 z-score，用来定义“高”或“低”；以及
# 由该 z-score 所属区间确定的状态标签。

# %%
features = panel.with_columns(
    tvl_growth=pl.col("tvl_bn").pct_change(MOMENTUM_DAYS),
    eth_return=pl.col("eth_price").pct_change(MOMENTUM_DAYS),
    tvl_zscore=(pl.col("tvl_bn") - pl.col("tvl_bn").rolling_mean(ZSCORE_DAYS))
    / pl.col("tvl_bn").rolling_std(ZSCORE_DAYS),
).with_columns(
    # z-score 窗口尚未填满的行应标记为未分类，而非中性状态；若把预热期合并到中间区间，
    # 就会将一百天的“无测量”放进一个
    # 分析随后会当作有效测量来解读的区间。
    tvl_regime=pl.when(pl.col("tvl_zscore").is_null())
    .then(pl.lit(None, dtype=pl.String))
    .when(pl.col("tvl_zscore") > REGIME_Z)
    .then(pl.lit("expansion"))
    .when(pl.col("tvl_zscore") < -REGIME_Z)
    .then(pl.lit("contraction"))
    .otherwise(pl.lit("neutral"))
)
features.select("timestamp", "tvl_bn", "tvl_growth", "tvl_zscore", "tvl_regime").tail(5)

# %% [markdown]
# <a id="5-the-forward-return"></a>
#
# ## 5. 前向收益
#
# 信号必须预测的是观测日*之后*的收益。应直接用前向窗口两端的价格计算，而不是平移后向收益：后向收益按动量窗口计算，只有
# 当动量窗口和前向期限恰好相等时，将它平移前向期限才会得到前向收益。

# %%
tested = features.with_columns(
    forward_return=pl.col("eth_price").shift(-FORWARD_DAYS) / pl.col("eth_price") - 1
).drop_nulls(["tvl_growth", "forward_return"])

print(f"Rows with both a signal and a forward return: {len(tested):,}")
print(f"Signal dates: {tested['timestamp'].min()} to {tested['timestamp'].max()}")

# %% [markdown]
# <a id="6-testing-the-hypothesis-and-counting-the-evidence"></a>
#
# ## 6. 检验假设并统计证据
#
# 最直接的初步检验是按状态计算前向收益均值并进行比较。但这也正是另类数据评估最容易出错的地方，因为表格看起来像证据，却
# 还不是证据。

# %%
by_regime = (
    tested.drop_nulls("tvl_regime")
    .group_by("tvl_regime")
    .agg(
        pl.len().alias("days"),
        pl.col("forward_return").mean().alias("mean_forward_return"),
        pl.col("forward_return").std().alias("std_forward_return"),
    )
    .sort("mean_forward_return", descending=True)
)
by_regime

# %% [markdown]
# <a id="what-those-means-are-worth"></a>
#
# ### 这些均值能说明什么
#
# 均值需要标准误，常见算法是除以行数的平方根。但这里有两处问题：相邻行共享前向窗口；某个状态下的日期也不构成一个连续区段，
# 无法用一个简单除数来描述其中的依赖关系。
#
# 能同时处理这两点的估计量，就是下方回归使用的那个。用三个状态指示变量回归前向收益且不设截距，各状态的均值就是对应系数；
# 在按时间排列的日样本上使用 Newey-West 协方差，可以计算各系数的标准误，并在实际发生重叠的地方校正这种影响。

# %%
regimes = sorted(tested.drop_nulls("tvl_regime")["tvl_regime"].unique().to_list())
labelled = tested.drop_nulls("tvl_regime").sort("timestamp")
indicators = np.column_stack(
    [(labelled["tvl_regime"] == regime).to_numpy().astype(float) for regime in regimes]
)
regime_fit = sm.OLS(labelled["forward_return"].to_numpy(), indicators).fit(
    cov_type="HAC", cov_kwds={"maxlags": FORWARD_DAYS - 1}
)
regime_means = pl.DataFrame(
    {
        "tvl_regime": regimes,
        "mean_forward_return": regime_fit.params,
        "standard_error": regime_fit.bse,
        "t_statistic": regime_fit.tvalues,
    }
).sort("mean_forward_return", descending=True)
regime_means

# %% [markdown]
# 上方每个 t 统计量都在检验某个状态的均值是否为零，但这并不是要回答的问题。假设是 TVL 能预测收益，这意味着各状态之间应有
# *差异*。检验它需要在同一个校正后协方差矩阵下对系数进行对比，拟合后的模型可以直接完成这项检验。

# %%
contrasts = []
for left in range(len(regimes)):
    for right in range(left + 1, len(regimes)):
        weights = np.zeros(len(regimes))
        weights[left], weights[right] = 1.0, -1.0
        test = regime_fit.t_test(weights)
        contrasts.append(
            {
                "comparison": f"{regimes[left]} minus {regimes[right]}",
                # `t_test` 将这些结果分别返回为数组；转换前应先调用 ravel，否则 numpy
                # 会警告将数组转换为标量，而该警告会出现在
                # 实际执行的 Notebook 输出中。
                "difference": float(np.ravel(test.effect)[0]),
                "standard_error": float(np.ravel(test.sd)[0]),
                "t_statistic": float(np.ravel(test.tvalue)[0]),
                "p_value": float(np.ravel(test.pvalue)[0]),
            }
        )
pl.DataFrame(contrasts)

# %%
fig = px.bar(
    regime_means.to_pandas(),
    x="tvl_regime",
    y="mean_forward_return",
    error_y="standard_error",
    title="Mean forward return by TVL regime, with Newey-West standard errors",
    labels={
        "tvl_regime": f"TVL regime, {ZSCORE_DAYS}-day z-score",
        "mean_forward_return": f"Mean {FORWARD_DAYS}-day forward return",
    },
    color_discrete_sequence=[COLORS["blue"]],
)
fig.update_layout(height=400, yaxis_tickformat=".0%")
show_plotly_with_alt(
    fig,
    "Bar chart of the mean forward ether return in each TVL regime, with Newey-West standard "
    "errors as error bars. The regimes are the buckets the trailing TVL z-score falls into.",
)

# %% [markdown] tags=["results"]
# 应查看对比检验表，而不是各状态的均值。本节要检验的假设是 TVL 扩张先于更高收益、收缩先于更低收益，因此检验量应是在校正
# 后的协方差下，对比收缩状态与扩张状态；估计结果并不支持这一假设。除统计量外，也值得查看三个区间的整体模式：若定义为
# “无信号”的区间呈现了极端均值，那么无论高低，这都不是 z-score 存在单调关系时应有的结果。一种解释是随机噪声被分成了
# 三类，而当前样本无法将这种解释与其他解释区分开。下方统计的独立窗口数量很少，却要检验三个对比，因此其中某一项越过阈值
# 并不能说明太多。
#
# <a id="the-same-question-as-a-regression"></a>
#
# ### 用回归检验同一问题
#
# 线性检验是用 TVL 增长率回归前向收益。未校正的 t 统计量假设每天的观测都是独立抽样，而窗口重叠使这一假设不成立；
# Newey-West 校正会根据实际存在的序列相关程度扩大标准误。滞后阶数设为比前向期限短一阶，因为重叠影响正好延伸这么远。

# %%
signal = tested["tvl_growth"].to_numpy()
outcome = tested["forward_return"].to_numpy()
design = sm.add_constant(signal)

naive = sm.OLS(outcome, design).fit()
corrected = sm.OLS(outcome, design).fit(cov_type="HAC", cov_kwds={"maxlags": FORWARD_DAYS - 1})

print(
    f"Correlation between TVL growth and the forward return: {tested.select(pl.corr('tvl_growth', 'forward_return')).item():+.3f}"
)
print(f"Slope: {naive.params[1]:+.3f}")
print(f"t-statistic assuming independent days: {naive.tvalues[1]:+.2f}")
print(f"t-statistic with the overlap corrected: {corrected.tvalues[1]:+.2f}")
print(f"Independent thirty-day windows in the sample: {len(tested) / FORWARD_DAYS:.0f}")

# %% [markdown] tags=["results"]
# 本节的结论取决于最后一行的计数。一年的日度观测，如果每个前向收益跨越一个月，实际只有少数独立窗口，而不是整整一年的
# 独立样本；无论日频行数看起来有多少，这样的样本规模都不足以证明强度如此的关系。
#
# **限制因素是价格数据源，而不是 TVL 序列。**DeFi Llama 免费提供整个领域的完整历史；免费价格数据层只提供过去一年。要扩展
# 研究，需要使用第 2 章交易所数据源提供的更长价格历史；这才是让问题能够得到回答的关键，而不是进一步修饰信号。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. TVL 是以美元计价的加密资产存量，因此按定义会随这些资产的价格变化。若要检验它能否预测价格，必须使用增长率或标准化
#    后的水平值，不能直接使用水平值。
# 2. 构成比例应以真实总量为基准。无论四条链实际占据多少市场份额，只要彼此比较，它们总会填满整张图。
# 3. 根据窗口两端的价格计算前向收益。只有后向窗口和前向期限长度相同时，平移后向收益才会得到前向收益；只要其中一个设置
#    改变，这种构造就会在不易察觉的情况下出错。
# 4. 对一个 30 天前向期限按日采样，会让每个窗口出现 30 个相互重叠的视角，因此行数不等于样本量。应使用滞后长度覆盖重叠
#    范围的 Newey-West 协方差进行校正，而不是直接除以行数；后者假设了数据未必满足的依赖结构。
# 5. 将状态分为三个区间，总会排出某种顺序。应在同一校正协方差下，以状态指示变量为系数估计各区间均值，并在图中标出标准误。
#    随后既要看统计量，也要看模式：若定义为“无信号”的区间承载了极端均值，这正是噪声被分成三类时可能出现的情况，不应只凭
#    某个 t 统计量下结论。
# 6. 另类数据研究的限制因素往往不在另类数据本身。这里免费的 TVL 历史覆盖整个领域，而免费价格历史只有过去一年，因此价格数据
#    源决定了最终能得出什么结论。
#
# **下一步**：[`11_defi_tvl_evaluation`](11_defi_tvl_evaluation.ipynb) 将本章完整的尽职调查框架——信号、质量、法律风险和成本——
# 应用于同一数据集。
