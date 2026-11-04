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
# <a id="where-a-trading-idea-meets-the-data--cross-asset-momentum-eda"></a>
#
# # 交易想法如何在数据中留下痕迹——跨资产动量探索分析
#
# **Docker 镜像**：`ml4t`
#
# **目的**：在冻结交易方案或拟合模型之前，先检验一个具体想法——在 100 只 ETF 的资产池上使用**跨资产动量**——
# 是否真的能在数据中留下痕迹。这是从*叙事*（“近期上涨的资产会继续上涨”）走向*策略*之间的探索步骤。此处采用
# 该领域信息量最大的探索分析工具：**按信号排序，再查看各组的未来收益。**
#
# <a id="the-idea-and-its-mechanism"></a>
#
# ## 想法及其作用机制
#
# 核心想法：过去一年上涨的资产，在下一个月通常会比其余资产池赚得更多，而且这一规律会跨越不同资产类别
# （股票、行业、国家、债券、商品）。在查看任何统计结果前，先说明作用机制——*交易对手是谁？他们为什么愿意
# 与我们交易？* 这一想法属于“反应滞后”策略类别：我们押注其他参与者反应较慢或落后一步，而不是押注承担风险
# 会获得补偿。
#
# - **SLOW（信息扩散缓慢）**：宏观信息在相互分割的市场间滞后传播，资金缓慢跟随趋势；这种逐步调整*就是收益*。
# - **WRONG（投资者反应有误）**：投资者对新闻反应不足、追逐近期表现，使趋势延续到基本面不再支持的阶段。
#
# 因此，这是一种 SLOW/WRONG 混合机制，也提前揭示了它的失效模式：动量会在转折点剧烈反转；并且由于所有人
# 都能读取相同的价格历史，策略优势会**衰减**。记住这一假设，后续的数据将对此作出检验。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 根据 ETF 日频数据构造月度横截面面板。
# - 构造经典的 **12-1 月动量**信号（跳过最近一个月）。
# - 执行**五分位条件收益排序**，并从*单调性、幅度和形态*三个方面解读结果。
# - 按**时期**对结果进行压力测试，以区分数据痕迹和偶然假象。
# - 获得量化结论，为本章后续内容提供依据：冻结交易方案、执行滚动前推验证，并考虑成本和有效样本量。
#
# **书中对应内容**：第 6 章 §6.1–§6.2（从想法到证据；策略分类与超额收益来源）；第 7 章（定义可交易标签，
# 以及特征与标签之间的条件关系）。
#
# **前置条件**：将 `data` 程序包加入 `PYTHONPATH`；确保 ETF Parquet 文件位于 `ML4T_DATA_PATH/etfs/market/`。
# 若缺失，可运行 `python data/etfs/market/download.py` 下载。

# %%
"""跨资产动量探索分析：从叙事到可测量的市场痕迹。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from data import load_etfs
from utils.style import COLORS, add_message_title, show_with_alt

# %% tags=["parameters"]
# 生产环境默认值；CI 中由 Papermill 注入覆盖值
LOOKBACK = 12  # 信号使用的历史收益月数
SKIP = 1  # 跳过最近一个月（“12-1”惯例）
N_QUANTILES = 5  # 五分位组数
MIN_NAMES = 30  # 纳入分析所需的单月最少合格 ETF 数量

# %% [markdown]
# <a id="1-build-the-monthly-panel"></a>
#
# ## 1. 构造月度面板
#
# 信号和结果的频率都是**月度**：每月对资产池排序，并持有一个月。这里使用每只 ETF 的月末收盘价。
# `load_etfs()` 返回的 `close` 已对拆股和分红进行调整，因此简单收益即总收益。

# %%
prices = load_etfs().select("timestamp", "symbol", "close")
monthly = (
    prices.sort("timestamp")
    .group_by_dynamic("timestamp", every="1mo", group_by="symbol")
    .agg(pl.col("close").last())
    .with_columns(pl.col("timestamp").dt.month_end())
    .sort(["symbol", "timestamp"])
)

n_days, n_symbols = prices["timestamp"].n_unique(), prices["symbol"].n_unique()
span = monthly["timestamp"]
print(f"Daily panel:   {n_days:>4} days x {n_symbols} ETFs")
print(f"Monthly panel: {span.n_unique():>4} months x {n_symbols} ETFs")
print(f"Span:          {span.min():%Y-%m} to {span.max():%Y-%m}")

# %% [markdown]
# <a id="2-the-signal-and-the-outcome"></a>
#
# ## 2. 信号与结果
#
# **信号——12-1 月动量**：从 12 个月前累计到*一个月前*的收益。刻意跳过最近一个月，是为了避开会污染原始
# 12 个月收益的短期反转现象（这一反转由*不同的机制*造成，即提供流动性；方向也与动量相反）。
#
# **结果——未来 1 个月收益**：代表实际持有下个月能获得的收益。注意这里已经有两个不同的时间尺度：12 个月
# **回看期**用于构造信号，1 个月**持有期**用于衡量结果。将两者区分开来，是策略研究框架（§6.3–§6.5）的
# 核心纪律。

# %%
monthly = monthly.with_columns(
    momentum=(pl.col("close").shift(SKIP) / pl.col("close").shift(LOOKBACK) - 1).over("symbol"),
    fwd_ret=(pl.col("close").shift(-1) / pl.col("close") - 1).over("symbol"),
)

# %% [markdown]
# <a id="3-the-simplest-test-sort-into-quintiles-look-at-forward-returns"></a>
#
# ## 3. 最简单的检验：按五分位分组，观察未来收益
#
# 每月根据动量信号对所有符合条件的 ETF 排序，再分成五个等规模组（第 1 组为过去一年表现最差的资产，第 5 组
# 为表现最佳的资产）；每组构造一个**等权组合**，并记录其*下个月*的收益。如果该机制确实留下痕迹，各组收益应
# 呈现有序关系：过去动量越高 → 未来收益越高。
#
# 每个分组都用两种方式报告：
#
# - **毛收益**：分组的原始未来收益。
# - **相对市场收益**：分组收益减去当月等权资产池收益，即其*相对*表现。这会剔除仅因持仓而获得的收益，即
#   beta，留下动量*倾斜*部分。请注意，这里是扣除了**基准收益**，并未扣除**交易成本**；本 Notebook 没有减去
#   哪怕一个基点的成本。
#
# 此处考察三方面：
#
# - **单调性**：这种关系是否在*所有*分组间都按预期排序，而非只比较最高组和最低组？
# - **幅度**：最高组减最低组的收益差是否具有经济意义？
# - **形态**：效应是平滑的（类似风险溢价），还是集中在两端（类似事件驱动）？

# %% [markdown]
# 筛选横截面数据时，仅保留信号和结果都存在、且至少有 `MIN_NAMES` 只 ETF 符合条件的月份。按
# `(timestamp, momentum, symbol)` 排序，可在信号相同时按代码打破并列，因此每次运行得到的排名都稳定。
# 随后按排名分位点 $1 + k(n-1)/5$ 划分五分位组，这相当于 pandas 对排名使用 `qcut`：各组规模保持均衡，
# 并列值也不会将两个分组合并。

# %%
elig = (
    monthly.drop_nulls(["momentum", "fwd_ret"])
    .filter(pl.len().over("timestamp") >= MIN_NAMES)
    .sort(["timestamp", "momentum", "symbol"])
)
rank = pl.col("momentum").rank("ordinal").over("timestamp")
n_names = pl.len().over("timestamp")
quintile = pl.lit(1)
for k in (1, 2, 3, 4):
    quintile = quintile + (rank > 1 + 0.2 * k * (n_names - 1)).cast(pl.Int32)
elig = elig.with_columns(quintile=quintile)
qs = list(range(1, N_QUANTILES + 1))
print(f"Cross-sectional observations: {elig.height:,} over {elig['timestamp'].n_unique()} months")

# %% [markdown]
# 每个月都为各分组构造等权组合，并以等权资产池作为基准，然后分别计算跨月平均值。这里报告的期限与设计一致：
# 每月排序一次并持有一个月，因此月收益才是恰当的计量单位。将单个月度横截面排序结果乘方到年化收益，相当于
# 假设这一优势一年中每个月都会重复出现；下文按时期拆分样本，正说明了不应作此假设。

# %%
benchmark = elig.group_by("timestamp").agg(bench=pl.col("fwd_ret").mean())
buckets = elig.group_by(["timestamp", "quintile"]).agg(ret=pl.col("fwd_ret").mean())
wide = (
    buckets.pivot(values="ret", index="timestamp", on="quintile")
    .join(benchmark, on="timestamp")
    .sort("timestamp")
)

bench_pct = benchmark["bench"].mean() * 100  # 月收益百分比
gross = [wide[str(q)].mean() * 100 for q in qs]  # 五分位组 1–5 的月收益百分比
net_bps = [(wide[str(q)] - wide["bench"]).mean() * 1e4 for q in qs]  # 扣除基准后的月收益基点数

print(f"\nBenchmark (equal-weight universe): {bench_pct:.2f}% / month")
print("Forward 1-month return by momentum quintile:")
print(
    pl.DataFrame(
        {
            "quintile": qs,
            "gross_%/mo": [round(g, 3) for g in gross],
            "net_bps/mo": [round(b, 1) for b in net_bps],
        }
    )
)

# 最高组与最低组之间的收益差，在毛收益和净收益口径下相同——基准收益会相互抵消。
long_short = (wide["5"] - wide["1"]).drop_nulls()  # 可交易的 Q5-Q1 美元中性组合
spread_bps = net_bps[-1] - net_bps[0]
ls_t = long_short.mean() / long_short.std() * np.sqrt(long_short.len())
print(f"\nTop-minus-bottom spread: {spread_bps:.0f} bps / month (same gross or net)")
print(
    f"Tradable long-short (Q5-Q1): {long_short.mean() * 1e4:.0f} bps / month, "
    f"t = {ls_t:.2f} (n = {long_short.len()}) — before costs"
)

# %%
fig, (axg, axn) = plt.subplots(1, 2, figsize=(11, 4.6))
labels = [str(q) for q in qs]

bg = axg.bar(labels, gross, color=COLORS["slate"], width=0.68)
bg[-1].set_color(COLORS["amber"])
axg.axhline(bench_pct, ls="--", lw=1, color="grey")
add_message_title(
    axg,
    "Forward 1-month return by momentum quintile, gross",
    subtitle="100-ETF universe, monthly rebalance; dashed line is the equal-weight universe",
)
axg.set_xlabel("Momentum quintile")
axg.set_ylabel("Forward 1-month return, %")
for x, v in zip(labels, gross):
    axg.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
axg.margins(y=0.16)

bn = axn.bar(labels, net_bps, color=COLORS["slate"], width=0.68)
bn[-1].set_color(COLORS["amber"])
axn.axhline(0, ls="--", lw=1, color="grey")
add_message_title(
    axn,
    "The same buckets net of the equal-weight universe",
    subtitle="Bucket return minus the universe return in the same month, in basis points",
)
axn.set_xlabel("Momentum quintile  (1 = worst  →  5 = best)")
axn.set_ylabel("Net of market, bps / month")
for x, v in zip(labels, net_bps):
    axn.text(
        x,
        v + (0.8 if v >= 0 else -0.8),
        f"{v:.0f}",
        ha="center",
        va="bottom" if v >= 0 else "top",
        fontsize=10,
    )
axn.margins(y=0.20)
show_with_alt(
    fig,
    "Two bar panels over the five momentum quintiles. The left panel plots each "
    "bucket's gross forward 1-month return in percent against a dashed line at the "
    "equal-weight universe return; the right panel plots the same buckets net of that "
    "universe, in basis points, against a dashed zero line. The top quintile is "
    "highlighted in amber in both panels and every bar is labelled with its value.",
)

# %% [markdown]
# **解读。** 从毛收益看，五个分组彼此接近，也都靠近虚线基准：资产池整体上涨时，仅仅持有资产所获得的
# beta 收益就占了它们收益的大部分。右图剔除了资产池收益，留下*倾斜收益*：较低分组的净值为负，较高分组为正，
# 排序大体上与过去的动量一致。上方表格给出各组的具体数值；图表则用于观察排序，以及各组相对基准的差距大小。
# 最高组与最低组之间的收益差，在毛收益和净收益口径下相同，因为基准收益会相互抵消；旁边还列出了多空组合的
# t 统计量——阅读收益差之前应先查看它。全样本中确实存在这一痕迹，但幅度很小；跨越二十年的一个平均值可能
# 掩盖许多变化，因此下一节将按时期拆分样本。

# %% [markdown]
# <a id="4-is-it-lumpy-but-present-or-an-artifact-split-by-era"></a>
#
# ## 4. 效应是时强时弱但持续存在，还是数据假象？按时期拆分
#
# 真实机制通常会*时强时弱，但持续存在*：按时间拆分样本后仍能观察到，只是强度并不处处相同。如果某种效应
# 完全只存在于一个时期，那就在揭示它的本质。我们将样本分成两半并重新进行排序。还要记住机制本身给出的警示：
# 随着所有人都学会读取相同的价格历史，基于信息的优势会**衰减**。

# %%
wide_era = wide.with_columns(
    era=pl.when(pl.col("timestamp") < pl.date(2016, 1, 1))
    .then(pl.lit("2006–2015"))
    .otherwise(pl.lit("2016–2025"))
)
rows = []
for era in ["2006–2015", "2016–2025"]:
    e = wide_era.filter(pl.col("era") == era)
    q1 = (e["1"] - e["bench"]).mean() * 1e4
    q5 = (e["5"] - e["bench"]).mean() * 1e4
    ls_e = (e["5"] - e["1"]).drop_nulls()
    rows.append(
        {
            "era": era,
            "Q1_net_bps": round(q1),
            "Q5_net_bps": round(q5),
            "spread_bps": round(q5 - q1),
            "ls_t": round(ls_e.mean() / ls_e.std() * np.sqrt(ls_e.len()), 2),
            "months": e.height,
        }
    )
era_tbl = pl.DataFrame(rows)
print(era_tbl)

# %%
fig, ax = plt.subplots(figsize=(9, 5))
eras = era_tbl["era"].to_list()
q1_bps, q5_bps, spreads = (
    era_tbl["Q1_net_bps"].to_list(),
    era_tbl["Q5_net_bps"].to_list(),
    era_tbl["spread_bps"].to_list(),
)
x = np.arange(len(eras))
w = 0.38
ax.bar(x - w / 2, q1_bps, w, label="Worst quintile (Q1)", color=COLORS["slate"])
ax.bar(x + w / 2, q5_bps, w, label="Best quintile (Q5)", color=COLORS["amber"])
for xi, (q1, q5, sp) in enumerate(zip(q1_bps, q5_bps, spreads)):
    ax.text(
        xi - w / 2, q1, f"{q1:.0f}", ha="center", va="bottom" if q1 >= 0 else "top", fontsize=10
    )
    ax.text(
        xi + w / 2, q5, f"{q5:.0f}", ha="center", va="bottom" if q5 >= 0 else "top", fontsize=10
    )
    ax.text(xi, max(q1, q5) + 3, f"spread {sp:.0f} bps", ha="center", va="bottom", fontsize=11)
ax.axhline(0, lw=0.8, color="grey")
ax.set_xticks(x)
ax.set_xticklabels(eras)
ax.set_ylabel("Forward 1-month return, net of market, bps / month")
add_message_title(
    ax,
    "Quintile 1 and quintile 5 net of the universe, by decade",
    subtitle="Monthly average in basis points; the labelled gap is quintile 5 minus quintile 1",
)
ax.legend(frameon=False, loc="lower right")
ax.margins(y=0.2)
show_with_alt(
    fig,
    "A grouped bar chart with one pair of bars per decade: the worst momentum quintile "
    "in slate and the best in amber, each plotted as its monthly average net of the "
    "equal-weight universe in basis points, against a zero line. Every bar is labelled "
    "with its value and the quintile 5 minus quintile 1 gap is annotated above each pair.",
)

# %% [markdown]
# **解读。** 扣除市场收益后，最高分位组与最低分位组之间的差距在第一个十年较大，在第二个十年则明显缩小；
# 两个时期的收益差都列在表格中。一种解释是：基于信息的优势会随着信息普及而衰减，这也正是 Notebook 开头所述
# 机制作出的预测。不过，目前这仍只是线索而非定论，原因有二：`ls_t` 列显示，多空组合在两个时期都未达到统计
# 显著；此外，只拆分成两个时期本身也是一种粗略划分。练习会改变时间边界，以检验这种衰减是否稳定。

# %% [markdown]
# <a id="5-one-feasibility-check-how-fast-does-the-signal-turn-over"></a>
#
# ## 5. 可行性检查：信号变化有多快？
#
# 交易成本取决于换手率，而换手率取决于排名每月变化的幅度。我们测量信号排名的月度自相关：自相关越高，
# 表明本月排名与上月排名越接近，因此交易越少。

# %% [markdown]
# Spearman 秩相关系数就是对排名计算 Pearson 相关系数。这里根据相邻月份中都出现的代码进行配对，只保留连接后
# 至少有 `MIN_NAMES` 个代码的月份对，并对各月份对的相关系数取平均。

# %%
mom = monthly.select("timestamp", "symbol", "momentum").drop_nulls("momentum")
months = mom["timestamp"].unique().sort().to_list()
month_index = {t: i for i, t in enumerate(months)}
mom = mom.with_columns(mi=pl.col("timestamp").replace_strict(month_index, return_dtype=pl.Int32))
this_month = mom.select("symbol", "momentum", "mi")
prev_month = mom.select(
    "symbol", pl.col("momentum").alias("mom_prev"), (pl.col("mi") + 1).alias("mi")
)
pairs = (
    this_month.join(prev_month, on=["symbol", "mi"])
    .filter(pl.len().over("mi") >= MIN_NAMES)
    .with_columns(
        r_curr=pl.col("momentum").rank("average").over("mi"),
        r_prev=pl.col("mom_prev").rank("average").over("mi"),
    )
)
autocorr = pairs.group_by("mi").agg(rho=pl.corr("r_curr", "r_prev"))["rho"].mean()
print(f"Mean month-over-month rank autocorrelation: {autocorr:.3f}")
print("(High → the ranking is persistent → turnover and costs are modest.)")

# %% [markdown]
# <a id="6-what-the-eda-established-and-what-comes-next"></a>
#
# ## 6. 探索分析得出了什么结论，接下来做什么
#
# 已得到的结论，以及**尚未**得到的结论：
#
# - 扣除市场收益后，这一机制留下的倾斜收益**集中在高分位组**：值得进一步构建策略，但还不足以单独据此交易。
#   上方报告的 t 统计量表明，可交易的多空组合**未达到统计显著**；而且所有结果都**尚未扣除成本**。
# - 该效应**依赖市场状态**：第二个十年的收益差远窄于第一个十年。评估必须考虑优势出现的*时间*，因此我们会
#   采用**滚动前推验证**，而不是随机打乱数据或使用全样本平均值。
# - 从上方报告的排名自相关看，信号具有**持续性**，因此换手率较低，成本不太可能完全抹去倾斜收益。但目前仍
#   未扣除哪怕一个基点的成本。
#
# 这里的内容都不是回测，而是通过可视化确认确实有*某种现象*值得建模，并据此提出一系列警示。本章余下内容会
# 将这一发现转化为严谨的评估流程：**冻结交易方案**（§6.3）、**以滚动前推方式验证并避免信息泄漏**（§6.5），
# 同时让搜索过程**可计数、可审计**（§6.7）。第 7 章接着会定义**可交易标签**，并在判断显著性前处理
# **样本重叠和有效样本量**。
