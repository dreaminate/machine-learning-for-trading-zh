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

# %% [markdown] tags=[]
# <a id="survivorship-bias-detection-and-quantification"></a>
#
# # 幸存者偏差的检测与量化
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 研究目的
#
# `01_us_equities_eda` 以一个异常现象收尾：**美国股票面板**记录了 777 个代码退出，而且这些代码全部在 2014 年
# 或之后退出。本 Notebook 将继续分析这一点，并提出一个回测真正依赖的问题：
#
# > 在面板*确实*记录退出的时间范围内，一个默默丢弃退出标的的投资组合会高估多少收益？
#
# 回答这个问题需要三个步骤，其中第二步最为关键：
#
# 1. **读取退出记录**，明确面板对退出代码掌握了什么、不知道什么。
# 2. **修复收益序列。** 调整后价格中仍包含未调整的公司行动。若不修正，它们不只是增加噪声，还会颠倒最终结果的
#    符号。
# 3. **量化偏差**，并对面板无法观测的量进行建模：持有人在最后一次报价*之后*实际收到什么。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 区分退出面板的代码与一直存续至面板最后日期的代码。
# - 区分价格面板能够观测到的内容（直到最后一次报价的价格路径）与退市研究所需的内容（终端结果），并说明两者
#   之间的缺口为何迫使研究者进行建模。
# - 根据收益特征检测未复权拆股和公司重组，并了解少数错误行如何传导到汇总结果。
# - 构建以 CRSP 为依据的退市情景，并用百分位区间表示偏差。
# - 区分*幸存者完整性*与*资产池完整性*。
#
# <a id="book-reference"></a>
#
# ## 书中对应内容
#
# 第 2 章 §2.3（数据质量框架：幸存者偏差）。
#
# <a id="prerequisites"></a>
#
# ## 前置条件
#
# - `ML4T_DATA_PATH` 下已有美国股票 Parquet 文件；数据加载器为 `data.load_us_equities`。
# - 请先阅读 `01_us_equities_eda`。

# %% tags=[]
"""幸存者偏差检测——量化美国股票面板中的偏差。"""

import pickle
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from plotly.subplots import make_subplots

from data import load_us_equities
from utils.paths import get_chapter_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% [markdown]
# <a id="declared-parameters"></a>
#
# ### 已声明参数
#
# 本章引用的蒙特卡洛偏差估计以该随机种子为基准；覆盖种子值会改变报告结果。
#
# `ANALYSIS_START` 是唯一具有实际依据的参数。§1 显示面板未记录任何 2014 年之前的退出，因此若窗口从更早时间开始，
# 前几年测得的退市率会因数据构造方式而必然为零。只有从 2014 年到面板最后日期这段时间，面板才表现得像一个实时
# 更新的资产池。
#
# `MAX_TRUSTED_RETURN` 只设单侧阈值，因为它对应的情形是：多头仓位的损失最多为全部本金，因此不合理的日收益只能是
# 过高的正收益。
# `MIN_SESSION_COVERAGE` 表示某一交易时段至少需要有多少资产池标的报价，才将其视作有效时段。§3 会用到这两个参数。

# %% tags=["parameters"]
SEED = 42
N_SIMS = 1000  # 每个情景的蒙特卡洛抽样次数
MC_BAND = (10, 90)  # 报告每个情景偏差时使用的百分位区间
ANALYSIS_START = "2014-01-01"
MAX_TRUSTED_RETURN = 1.0
MIN_SESSION_COVERAGE = 0.2

# %% tags=[]
set_global_seeds(SEED)

PALETTE = {  # 下方所有图表都从此调色板取色，绘图单元不会自行定义颜色
    "survivors": COLORS["copper"],  # 存续标的组合——有偏结果
    "universe": COLORS["blue"],  # 完整资产池——基准
    "bull": COLORS["slate"],
    "stress": COLORS["neutral"],
    "gap": COLORS["amber_light"],
    "rule": COLORS["neutral"],
}

# %% [markdown] tags=[]
# <a id="1-the-exit-record"></a>
#
# ## 1. 退出记录
#
# 如果某个代码的最后一次观测早于面板的最后日期，就说明它已经*退出*面板。其他所有代码在数据流停止时仍有报价。

# %% tags=[]
wiki = load_us_equities()

print(f"Panel shape: {wiki.shape}")
print(f"Date range: {wiki['timestamp'].min()} to {wiki['timestamp'].max()}")
print(f"Unique symbols: {wiki['symbol'].n_unique():,}")

# %% tags=[]
dataset_end = wiki["timestamp"].max()

lifespans = (
    wiki.group_by("symbol")
    .agg(
        [
            pl.col("timestamp").min().alias("first_date"),
            pl.col("timestamp").max().alias("last_date"),
            pl.len().alias("trading_days"),
        ]
    )
    .with_columns((pl.col("last_date") < dataset_end).alias("has_left"))
)

n_total = lifespans.height
n_left = lifespans.filter(pl.col("has_left")).height
n_survived = n_total - n_left

print(f"Panel final date: {dataset_end}")
print(f"Total symbols:    {n_total:,}")
print(f"Still quoted:     {n_survived:,} ({n_survived / n_total:.1%})")
print(f"Left the panel:   {n_left:,} ({n_left / n_total:.1%})")

# %% tags=[]
exits_by_year = (
    lifespans.filter(pl.col("has_left"))
    .with_columns(pl.col("last_date").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.len().alias("exits"))
    .sort("year")
)
exits_by_year

# %% [markdown] tags=[]
# <a id="the-exit-record-starts-abruptly"></a>
#
# ### 退出记录突然开始出现

# %% tags=[]
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=exits_by_year["year"].to_list(),
        y=exits_by_year["exits"].to_list(),
        marker_color=PALETTE["survivors"],
        name="Symbols leaving the panel",
    )
)
fig.update_layout(
    title="Symbols leaving the panel, by year of last observation",
    xaxis_title="Year of last observation",
    yaxis_title="Symbols",
    xaxis=dict(range=[lifespans["first_date"].min().year - 1, dataset_end.year + 1]),
    height=420,
    showlegend=False,
)
show_plotly_with_alt(
    fig,
    "A bar chart of how many symbols were last observed in each year, over an axis "
    "spanning more than five decades. The axis is empty for almost its whole length. Bars "
    "appear only in the final handful of years, rising to their tallest at the right-hand "
    "edge where the panel ends.",
)

# %% [markdown] tags=[]
# <a id="reading-the-chart"></a>
#
# ### 解读图表
#
# 这些柱形只出现在这份长达 56 年的面板最后五个日历年——从 2014 年到 2018 年 3 月数据截止。横轴其余部分都是空白。
#
# 这并不是对股票市场的描述。在面板所覆盖的整个历史时期，公司一直在被收购、私有化或破产——安然于 2002 年 1 月
# 从 NYSE 退市，但并未出现在该文件的退出记录中，因为它根本不在文件里。图表说明的是**数据采集过程**：退出信息
# 起初并未被采集，直到 2014 年前后才开始记录。
#
# 这一机制来自面板的数据来源。面板由社区维护的 Quandl WIKI 数据流构建，只包含项目运行时仍存在的代码，并将每个
# 代码的历史回溯到其 IPO。已经消失的代码从未被加入，因此其退出也从未被记录。数据流开始实时运行后，退出代码
# *才会*被记录。之后贡献者的兴趣逐渐减退，数据流最终于 2018 年 3 月停止。
#
# 这是免费公共数据需要付出的代价，并带来一个明确后果：**对于 2014 年之前的时期，面板无法告诉我们缺少了什么。**
# 偏差不是“小”，而是未知。只有从 2014 年到数据最终日期这一时间窗口，面板才像一个实时更新的资产池；因此，本
# Notebook 只对这一窗口进行测量。

# %% [markdown] tags=[]
# <a id="2-what-the-panel-cannot-tell-us"></a>
#
# ## 2. 面板无法告诉我们的信息
#
# 假设我们准确知道哪些代码退出了，为什么还要对它们的结果建模——为什么不能直接查看它们后来发生了什么？
#
# 因为面板中并没有这些信息。它只有 14 列：`symbol`、`timestamp`、原始 OHLCV、`ex-dividend`、`split_ratio`
# 和五个 `adj_*` 价格列，没有其他内容。
#
# | 所需信息 | 所在数据源 | 本面板是否包含 |
# |---|---|---|
# | 代码交易期间的价格路径 | `adj_close` | 是 |
# | 代码停止交易的*原因* | CRSP `DLSTCD`（退市代码） | **否** |
# | 持有人在最后一次报价*之后*收到的价值 | CRSP `DLRET`（退市收益） | **否** |
#
# 最后一次报价并非终端价值。公司被收购后，行情记录停止时，持有人之后仍会收到交易对价。公司清算时，持有人会
# 收到剩余价值，通常接近零，有时要到数月后才能确定。这两类支付都不会出现在价格文件中。
#
# 情况甚至比缺少一列更严重：面板无法可靠地观测代码*退出的日期*。§3 中的代码在消失前数日都停留在陈旧报价，且
# 成交量为零；同时，数据流的覆盖范围一直在萎缩。某个代码从文件中消失，可能意味着“被收购”“被清算”，也可能
# 只是“贡献者停止更新”。
#
# 因此，终端收益在这里**无法观测，必须通过建模估计**。§4 会根据 CRSP 公布的结果比例构建三个情景。这是免费面板
# 的真实代价，而非写作风格的选择：若有 CRSP 数据，终端收益会是一列数据，§4 至 §6 的分析只需执行一个 `join`。

# %% [markdown] tags=[]
# <a id="3-the-adjusted-prices-are-not-clean"></a>
#
# ## 3. 调整后价格并不干净
#
# 在开始测量之前，先做一项检查。偏差是两条复利收益序列之间的差异，因此单个错误的日收益也会传导到最终汇总值中。
# 先寻找市场不可能产生的收益。
#
# 多头仓位的损失不可能超过全部本金，因此该检查只考虑单侧：只有过大的正收益才可能不合理；若日收益超过
# `MAX_TRUSTED_RETURN`，要么是真正极端的市场事件，要么是未复权的公司行动。

# %% tags=[]
window_start = date.fromisoformat(ANALYSIS_START)
window_end = dataset_end  # 加载器返回 `date`

panel = wiki.filter(
    (pl.col("timestamp").dt.date() >= window_start) & (pl.col("timestamp").dt.date() <= window_end)
)

# 资产池：在窗口首月内有报价的代码。
first_month = window_start + timedelta(days=30)
universe = (
    panel.group_by("symbol")
    .agg(pl.col("timestamp").min().alias("first_date"))
    .filter(pl.col("first_date").dt.date() <= first_month)["symbol"]
    .to_list()
)
panel = panel.filter(pl.col("symbol").is_in(universe))

returns = (
    panel.sort(["symbol", "timestamp"])
    .with_columns(
        [
            (pl.col("adj_close") / pl.col("adj_close").shift(1).over("symbol") - 1).alias("ret"),
            pl.col("volume").shift(1).over("symbol").alias("prev_volume"),
        ]
    )
    .drop_nulls("ret")
)

print(f"Window: {window_start} to {window_end}")
print(f"Universe at start: {len(universe):,} symbols, {len(returns):,} daily returns")

# %% tags=[]
# 窗口内最大的日涨幅，并同时展示公司行动相关字段。
returns.sort("ret", descending=True).head(6).select(
    ["symbol", "timestamp", "close", "adj_close", "split_ratio", "prev_volume", "ret"]
)

# %% [markdown] tags=[]
# 这些都是复权过程漏掉的公司行动，`split_ratio` 列却没有为其中任何一项记录拆股：
#
# - **HERO**（Hercules Offshore）于 2015-11-06 走出 Chapter 11 破产重组。旧股被注销，并以相同 ticker 发行新股。
#   跳变前后的两个价格属于不同证券，因此两者之比不是收益。注意跳变前几天成交量为零：重组前的报价已经陈旧。
# - **PCO**（Pendrell）于 2017-12-05 进行了 1 拆 100 的反向拆股，但 `split_ratio` 列没有记录该事件。
# - **EXXI**（Energy XXI）破产后以相同 ticker 重新上市。
#
# 上表展示了这些价格；关键在于，每个事件都造成两个数量级的跳变，却被记录为普通交易时段。
#
# 由此可以直接得到两条规则；它们是诊断规则，而非表面修饰——规则明确表示*“不能跨越此事件计算收益”*，并将其
# 丢弃，而不是把它缩小到一个看起来合理的数值：
#
# 1. 高于 `MAX_TRUSTED_RETURN` 的日收益不可信。
# 2. 若前一交易时段的成交量为**零**，则基于该时段计算的日收益不可信——其分母是陈旧报价。
#
# 两条规则都由可观测证据触发，也都不会影响真实崩盘。GT Advanced Technologies 于 2014-10-06 申请 Chapter 11
# 破产保护，当天成交量达数百万股，股价损失了大部分价值。这是真实收益：其损失方向并非第一条规则检查的正向大幅
# 变动，且成交量也通过了第二条规则。

# %% tags=[]
returns = returns.with_columns(
    ((pl.col("ret") > MAX_TRUSTED_RETURN) | (pl.col("prev_volume") == 0)).alias("suspect")
)

n_suspect = returns.filter(pl.col("suspect")).height
n_suspect_symbols = returns.filter(pl.col("suspect"))["symbol"].n_unique()
print(f"Untrusted returns: {n_suspect:,} of {len(returns):,} ({n_suspect / len(returns):.4%})")
print(f"Symbols affected:  {n_suspect_symbols} of {len(universe):,}")

gtat = returns.filter((pl.col("symbol") == "GTAT") & (pl.col("ret") < -0.9))
print("\nControl — GTAT's Chapter 11 filing, a real crash:")
print(gtat.select(["symbol", "timestamp", "ret", "prev_volume", "suspect"]))

# %% [markdown] tags=[]
# <a id="phantom-sessions"></a>
#
# ### 虚假交易时段
#
# 还有一种伪影出现在交易日历而非价格上。少数代码——尤其是上方提到的 LFVN 和 END——会在美国市场休市日产生报价。
# 若只有资产池中极少数标的在某个时段交易，该时段就不是真正的交易时段，其横截面均值也不代表组合收益。

# %% tags=[]
session_coverage = returns.group_by("timestamp").agg(pl.len().alias("quoted")).sort("timestamp")
real_sessions = session_coverage.filter(pl.col("quoted") >= MIN_SESSION_COVERAGE * len(universe))
phantom = session_coverage.filter(pl.col("quoted") < MIN_SESSION_COVERAGE * len(universe))

print(f"Sessions kept:    {real_sessions.height:,}")
print(
    f"Phantom sessions: {phantom.height} (fewer than {MIN_SESSION_COVERAGE:.0%} of the universe quoted)"
)
phantom

# %% [markdown] tags=[]
# 其中六个是美国市场假日——马丁·路德·金纪念日、总统日、耶稣受难日、阵亡将士纪念日、独立日和劳动节；
# 2017-04-14 也是耶稣受难日。面板不应在这些日期产生任何报价。
#
# `2014-01-02` 则是另一种情况，也很好地说明了一条错误记录如何引出另一条错误记录。当天市场确实开市，但由于计算
# *收益*需要前一日报价，能够提供 2014-01-01 报价用于比较的只有 LFVN——而它在元旦也产生了报价。规则仍然会
# 将其捕捉，这正体现了基于证据而非假日历检测的价值。

# %% tags=[]
returns = returns.filter(pl.col("timestamp").is_in(real_sessions["timestamp"].to_list()))

# %% [markdown] tags=[]
# <a id="4-delisting-outcome-scenarios"></a>
#
# ## 4. 退市结果情景
#
# 终端收益——持有人在最后一次报价后收到的价值——在此不可观测（§2），因此我们对不同结果的*组成比例*进行建模，
# 而非预测某个具体个案。
#
# 每个情景都设定退出公司在三种退出类型中的比例，以及每种类型下持有人获得的收益。比例来自 CRSP 统计；收益来自
# 退市收益相关文献。
#
# **来源**
#
# - Eckbo & Lithell（2025），*Merger-Driven Listing Dynamics*，JFQA——表 A1 面板 B，包含 2010–2020 年
#   CRSP 的 2,805 条退市记录。
# - Doidge、Karolyi & Stulz（2017），*Are There Too Few Publicly Listed Firms?*
# - Shumway（1997）以及 Beaver、McNichols & Price（2007）关于退市收益的研究。
#
# **关键事实**：并购主导了美国市场的退市情况，直接破产的比例很低，因此未在此单独列为一种情景。因违规被强制
# 退市通常是由于合规问题——例如股价过低或延迟提交文件——而非公司倒闭。各情景的比例和收益在下方的 `SCENARIOS`
# 中定义，并在其后的表格中打印。
#
# **后续分析采用的一项假设。** 这些终端收益应用于*退市日*。对于收购情景，这种处理较为宽松：随着收购传闻传播，
# 股价会逐渐向报价靠拢，因此到最后一次报价时，大部分溢价已经包含在观测价格路径中。若在退出时再次加上溢价，
# 就会重复计算。§6 会量化这一假设的影响。

# %% tags=[]
SCENARIOS = {
    "Empirical 2010-2020": {
        "description": "CRSP empirical rates (Eckbo & Lithell 2025)",
        "cause_share": 0.257,  # 合规/业绩不达标
        "acquisition_share": 0.655,  # 并购，包括私有化交易
        "other_share": 0.088,  # 自愿退出与原因未知
        "cause_return": -0.60,  # 合规失败：股价已处于低位
        "acquisition_return": 0.25,  # 典型并购溢价
        "other_return": 0.0,  # 按市场价格退出
    },
    "Bull Market": {
        "description": "High M&A activity (2014-2018 pattern)",
        "cause_share": 0.18,
        "acquisition_share": 0.73,  # 并购占比峰值（2018）
        "other_share": 0.09,
        "cause_return": -0.50,
        "acquisition_return": 0.30,  # 竞价收购时溢价较高
        "other_return": 0.0,
    },
    "Stress Period": {
        "description": "Higher distress (2010, 2020 pattern)",
        "cause_share": 0.32,
        "acquisition_share": 0.53,  # 并购比例下降
        "other_share": 0.15,
        "cause_return": -0.80,
        "acquisition_return": 0.15,
        "other_return": -0.10,
    },
}

OUTCOMES = ["cause", "acquisition", "other"]
OUTCOME_LABELS = {
    "cause": "Cause (compliance)",
    "acquisition": "Acquisition (M&A)",
    "other": "Other (voluntary)",
}


def expected_terminal(params: dict) -> float:
    """计算某一情景下按比例加权的终端收益。"""
    return sum(params[f"{o}_share"] * params[f"{o}_return"] for o in OUTCOMES)


scenario_table = pl.DataFrame(
    [
        {
            "scenario": name,
            **{f"{o}_share": p[f"{o}_share"] for o in OUTCOMES},
            **{f"{o}_return": p[f"{o}_return"] for o in OUTCOMES},
            "expected_terminal": round(expected_terminal(p), 4),
        }
        for name, p in SCENARIOS.items()
    ]
)
scenario_table

# %% [markdown] tags=[]
# 下方两个面板完整定义了各类情景：公司如何退出，以及持有人在退出时获得什么。右侧面板的预期终端收益是按比例
# 加权的平均值；请注意，其中三种情景有两种为*正值*，因为并购占主导，而并购会带来溢价。

# %% tags=[]
scenario_names = list(SCENARIOS)
bar_colors = [PALETTE["universe"], PALETTE["bull"], PALETTE["stress"]]

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Share of exits by outcome", "Terminal return by outcome"),
    horizontal_spacing=0.15,
)
for i, outcome in enumerate(OUTCOMES):
    fig.add_trace(
        go.Bar(
            x=scenario_names,
            y=[SCENARIOS[s][f"{outcome}_share"] for s in scenario_names],
            name=OUTCOME_LABELS[outcome],
            marker_color=bar_colors[i],
            legendgroup=outcome,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=scenario_names,
            y=[SCENARIOS[s][f"{outcome}_return"] for s in scenario_names],
            name=OUTCOME_LABELS[outcome],
            marker_color=bar_colors[i],
            legendgroup=outcome,
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.add_trace(
    go.Scatter(
        x=scenario_names,
        y=[expected_terminal(SCENARIOS[s]) for s in scenario_names],
        mode="markers",
        marker=dict(
            color=PALETTE["survivors"], size=13, symbol="diamond", line=dict(color="white", width=1)
        ),
        name="Expected terminal (share-weighted)",
    ),
    row=1,
    col=2,
)
# 将菱形标记的数值标注放在一侧，避免被分组柱形遮挡。
for name in scenario_names:
    value = expected_terminal(SCENARIOS[name])
    fig.add_annotation(
        x=name,
        y=value,
        text=f"{value:+.1%}",
        showarrow=False,
        xshift=42,
        font=dict(size=11, color=PALETTE["survivors"]),
        bgcolor="rgba(255,255,255,0.85)",
        row=1,
        col=2,
    )
fig.add_hline(y=0, line_color=PALETTE["rule"], line_width=1, row=1, col=2)
fig.update_yaxes(title_text="Share of exits", tickformat=".0%", row=1, col=1)
fig.update_yaxes(title_text="Terminal return", tickformat=".0%", row=1, col=2)
fig.update_xaxes(tickangle=-20)
fig.update_layout(
    barmode="group",
    height=470,
    title="Delisting outcome shares and terminal returns, by scenario",
    legend=dict(orientation="h", yanchor="bottom", y=-0.42, xanchor="center", x=0.5),
)
show_plotly_with_alt(
    fig,
    "Two panels side by side, each with three scenarios along the horizontal axis and "
    "grouped bars for the three exit types. The left panel shows the share of exits of "
    "each type: acquisitions are the tallest bar in every scenario, cause delistings the "
    "second, and other exits the smallest. The right panel shows the terminal return of "
    "each type: acquisition bars sit above zero, cause bars well below it, and a diamond "
    "marks the share-weighted average for each scenario with its value labelled beside it.",
)

# %% [markdown] tags=[]
# <a id="5-the-two-portfolios"></a>
#
# ## 5. 两种投资组合
#
# 两者都采用等权配置、每日再平衡，并使用**相同口径**——持仓在每个持有时段计入组合；若某个时段没有报价，则该
# 时段收益贡献为零。两者唯一的区别是纳入哪些标的：
#
# - **有偏组合**：只包含存续标的。这是使用“当前成分股”列表构建回测所得到的结果，也是错误答案。
# - **完整资产池组合**：包含起始时所有有报价的代码。退出标的会持有到其退出时段，并按 `1 + terminal_return`
#   清算。
#
# `bias = biased − full universe`。**偏差为正表示仅存续标的组合高估了收益。**

# %% tags=[]
window_lifespans = panel.group_by("symbol").agg(pl.col("timestamp").max().alias("last_date"))
exit_threshold = window_end - timedelta(days=15)  # 为节假日休市留出缓冲

leavers = window_lifespans.filter(pl.col("last_date").dt.date() < exit_threshold)
survivors = window_lifespans.filter(pl.col("last_date").dt.date() >= exit_threshold)

print(f"Universe at start:   {len(universe):,}")
print(f"Left during window:  {leavers.height:,} ({leavers.height / len(universe):.1%})")
print(f"Survived the window: {survivors.height:,}")


# %% tags=[]
def build_panel_matrices(returns: pl.DataFrame, drop_suspect: bool) -> dict:
    """预计算两种投资组合的日收益以及退出时间表。

    `drop_suspect` 会将 §3 中标记的收益设为 null；相应代码在该交易时段没有收益，等同于该时段没有报价。

    *完整资产池在计入终端收益之前*的每时段等权收益不依赖终端收益，因此在此处只计算一次，并在所有蒙特卡洛抽样
    中重复使用。只有退出时段的收益贡献会变化。
    """
    frame = returns
    if drop_suspect:
        frame = frame.with_columns(
            pl.when(pl.col("suspect")).then(None).otherwise(pl.col("ret")).alias("ret")
        )

    wide = frame.pivot(on="symbol", index="timestamp", values="ret").sort("timestamp")
    symbols = [c for c in wide.columns if c != "timestamp"]
    sessions = wide["timestamp"].to_numpy()
    ret = wide.drop("timestamp").to_numpy()  # 未报价的代码对应 NaN

    last = dict(zip(window_lifespans["symbol"], window_lifespans["last_date"], strict=True))
    last_session = np.array([np.datetime64(last[s]) for s in symbols])
    is_survivor = np.isin(symbols, survivors["symbol"].to_numpy())

    alive = sessions[:, None] <= last_session[None, :]  # 在时点 t 仍位于面板中的代码
    held = np.vstack([np.ones((1, len(symbols)), bool), alive[:-1]])  # 在 t-1 收盘时持有
    # 只有退出标的会被清算。数据流提前几时段停止更新的存续标的并不属于退市。
    exits = (~alive) & held & ~is_survivor[None, :]

    contribution = np.nan_to_num(ret) * held  # 持有但未报价的标的收益贡献为 0
    n_held_universe = np.maximum(held.sum(1), 1)
    n_held_survivors = np.maximum(held[:, is_survivor].sum(1), 1)

    exit_session, exit_symbol = np.nonzero(exits)  # 每个退出标的对应一对位置索引

    return {
        "symbols": symbols,
        "sessions": sessions,
        "is_survivor": is_survivor,
        "n_held_universe": n_held_universe,
        # 未计入任何终端影响前的每日等权收益。
        "base_universe": contribution.sum(1) / n_held_universe,
        "base_survivors": contribution[:, is_survivor].sum(1) / n_held_survivors,
        "exit_session": exit_session,
        "exit_symbol": exit_symbol,
    }


def universe_path(m: dict, terminal: np.ndarray | float) -> np.ndarray:
    """完整资产池投资组合以 $100 为起始本金的价值路径。

    `terminal` 是每个退出标的在退出时段实现的收益；可以是逐标的数组，也可以是应用于所有退出标的的标量。
    """
    terminal_by_exit = (
        np.full(m["exit_symbol"].size, terminal)
        if np.isscalar(terminal)
        else np.asarray(terminal)[m["exit_symbol"]]
    )
    daily = m["base_universe"].copy()
    np.add.at(daily, m["exit_session"], terminal_by_exit / m["n_held_universe"][m["exit_session"]])
    return 100.0 * np.cumprod(1 + daily)


def survivor_path(m: dict) -> np.ndarray:
    """仅存续标的投资组合以 $100 为起始本金的价值路径。按定义不存在终端退出事件。"""
    return 100.0 * np.cumprod(1 + m["base_survivors"])


def total_return(path: np.ndarray) -> float:
    """以 $100 为起始本金的价值路径对应的总收益百分比。"""
    return float(path[-1]) - 100.0


# %% [markdown] tags=[]
# <a id="how-much-does-the-repair-in-3-matter"></a>
#
# ### §3 的修复有多大影响？
#
# 分别基于原始收益和修复后收益计算两种投资组合，并关闭终端收益假设，这样唯一变化因素就是上方标记的不可信数据行。

# %% tags=[]
matrices = {
    "raw": build_panel_matrices(returns, drop_suspect=False),
    "repaired": build_panel_matrices(returns, drop_suspect=True),
}

repair_rows = []
for label, mat in matrices.items():
    biased = total_return(survivor_path(mat))
    full = total_return(universe_path(mat, 0.0))
    repair_rows.append(
        {
            "returns": label,
            "survivors_only_pct": round(biased, 1),
            "full_universe_pct": round(full, 1),
            "bias_pp": round(biased - full, 1),
        }
    )
repair_table = pl.DataFrame(repair_rows)
repair_table

# %% [markdown] tags=[]
# 结论符号发生翻转：在原始序列中，仅存续标的组合看起来*跑输*完整资产池；在修复后序列中则表现为高估，这与文献
# 报告的方向一致。决定这一翻转的数据行占比已在上方打印，仅为百分之几的一小部分；这是因为每日再平衡的等权组合
# 会将每一行收益复利累积，而一项被记录为涨幅 200 倍的重组，会令一个包含 2,000 个标的的组合在单个交易时段内
# 变动两位数百分比。
#
# 这是将第 2 章关于公司行动的教训应用到本章自身分析中：幸存者偏差检查不能先于公司行动检查。下方均使用修复后
# 的序列。

# %% tags=[]
m = matrices["repaired"]
leaver_symbols = [s for s, surv in zip(m["symbols"], m["is_survivor"], strict=True) if not surv]
n_leavers = m["exit_symbol"].size

biased_path = survivor_path(m)
biased_return = total_return(biased_path)
print(f"Biased portfolio (survivors only): {biased_return:+.1f}%")
print(f"Leavers with a recorded exit session: {n_leavers:,}")

# %% [markdown] tags=[]
# <a id="6-quantify-the-bias"></a>
#
# ## 6. 量化偏差
#
# 对每个情景，根据各类结果占比为每个退出标的抽取一种结果，分配相应终端收益，并计算完整资产池组合的复利收益。
# 重复 `N_SIMS` 次，以获得偏差的百分位区间。
#
# 数百个标的的抽样相互独立，因此区间会较窄。这种窄幅只衡量**抽样**不确定性，不代表其他方面的不确定性；它无法
# 说明各类结果占比是否正确，而 §6.1 会显示真正的不确定性正位于此处。

# %% tags=[]
rng = np.random.default_rng(SEED)


def run_monte_carlo(params: dict, n_sims: int) -> np.ndarray:
    """返回偏差的百分点分布，每次模拟为退出标的抽取一组结果。"""
    shares = [params[f"{o}_share"] for o in OUTCOMES]
    payoffs = np.array([params[f"{o}_return"] for o in OUTCOMES])

    bias = np.empty(n_sims)
    for i in range(n_sims):
        drawn = rng.choice(len(OUTCOMES), size=n_leavers, p=shares)
        # `universe_path` 按代码索引终端收益，因此需将抽样结果映射回各个代码。
        terminal = np.zeros(len(m["symbols"]))
        terminal[m["exit_symbol"]] = payoffs[drawn]
        bias[i] = biased_return - total_return(universe_path(m, terminal))
    return bias


scenario_results = {}
for name, params in SCENARIOS.items():
    bias = run_monte_carlo(params, N_SIMS)
    scenario_results[name] = {
        "bias_median": float(np.median(bias)),
        "bias_low": float(np.percentile(bias, MC_BAND[0])),
        "bias_high": float(np.percentile(bias, MC_BAND[1])),
        # 图书插图脚本会按名称从下方产物读取 10–90 百分位区间，因此无论 `MC_BAND` 设置为何值，都在此计算这两个
        # 百分位数。
        "bias_p10": float(np.percentile(bias, 10)),
        "bias_p90": float(np.percentile(bias, 90)),
        # 代表性路径：为每个退出标的分配该情景的预期终端收益。
        "path": universe_path(m, expected_terminal(params)),
        "expected_cause": int(n_leavers * params["cause_share"]),
        "expected_acquisition": int(n_leavers * params["acquisition_share"]),
        "expected_other": int(n_leavers * params["other_share"]),
    }

bias_summary = pl.DataFrame(
    [
        {
            "scenario": name,
            "expected_cause": r["expected_cause"],
            "expected_acquisition": r["expected_acquisition"],
            "expected_other": r["expected_other"],
            "bias_median_pp": round(r["bias_median"], 2),
            f"bias_p{MC_BAND[0]}_pp": round(r["bias_low"], 2),
            f"bias_p{MC_BAND[1]}_pp": round(r["bias_high"], 2),
        }
        for name, r in scenario_results.items()
    ]
)
bias_summary

# %% [markdown] tags=[]
# <a id="where-the-uncertainty-actually-lives"></a>
#
# ### 不确定性实际来自哪里
#
# 偏差可能存在两种估错来源；蒙特卡洛方法量化其中一种。

# %% tags=[]
mc_width = np.mean([r["bias_high"] - r["bias_low"] for r in scenario_results.values()])
scenario_spread = max(r["bias_median"] for r in scenario_results.values()) - min(
    r["bias_median"] for r in scenario_results.values()
)
no_terminal_bias = biased_return - total_return(universe_path(m, 0.0))

display(
    Markdown(
        f"| Source of uncertainty | Magnitude |\n"
        f"|---|---:|\n"
        f"| Sampling — which leaver draws which outcome ({N_SIMS:,} draws) | {mc_width:.1f} pp |\n"
        f"| Assumption — which scenario's outcome shares are right | {scenario_spread:.1f} pp |\n"
        f"| Data quality — whether §3's repair is applied | "
        f"{abs(repair_table['bias_pp'][0] - repair_table['bias_pp'][1]):.1f} pp |\n\n"
        f"The bias with no terminal return at all is **{no_terminal_bias:+.1f} pp**, against "
        f"**{scenario_results['Empirical 2010-2020']['bias_median']:+.1f} pp** under the empirical "
        f"scenario. The entire Monte Carlo apparatus — three scenarios, {N_SIMS:,} draws each — "
        f"moves the answer by "
        f"**{abs(scenario_results['Empirical 2010-2020']['bias_median'] - no_terminal_bias):.1f} pp**. "
        f"Most of the bias is the *observed* returns of the symbols that left, not the modelled "
        f"returns of what happened to them afterwards. Spend the modelling effort accordingly."
    )
)

# %% [markdown] tags=[]
# <a id="7-summary-figure"></a>
#
# ## 7. 汇总图
#
# 左图：两种投资组合的价值路径，并用阴影标出两者差距。右图：各情景下的偏差，并显示 `MC_BAND` 声明的蒙特卡洛
# 区间。

# %% tags=[]
sessions = m["sessions"]
empirical = scenario_results["Empirical 2010-2020"]
# 仅用颜色无法区分三个深蓝色系情景，因此还需为每个情景指定不同线型。
scenario_colors = {
    "Empirical 2010-2020": PALETTE["universe"],
    "Bull Market": PALETTE["bull"],
    "Stress Period": PALETTE["stress"],
}
scenario_linestyles = {"Empirical 2010-2020": "--", "Bull Market": ":", "Stress Period": "-."}


def plot_paths(ax: plt.Axes) -> None:
    """左侧面板：比较仅存续标的组合与各情景下的完整资产池组合。"""
    ax.plot(
        sessions,
        biased_path,
        color=PALETTE["survivors"],
        linewidth=2.5,
        label=f"Survivors only: {biased_return:+.1f}%",
    )
    for name, results in scenario_results.items():
        ax.plot(
            sessions,
            results["path"],
            color=scenario_colors[name],
            linewidth=1.6,
            linestyle=scenario_linestyles[name],
            label=f"{name}: bias {results['bias_median']:+.1f} pp",
        )
    ax.fill_between(sessions, biased_path, empirical["path"], alpha=0.3, color=PALETTE["gap"])
    ax.axhline(100, color=PALETTE["rule"], linestyle=":", alpha=0.5)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value ($100 initial)")
    ax.set_title("Equal-weight portfolio: survivors only vs full universe")
    ax.legend(loc="upper left", fontsize=9)


def plot_bias(ax: plt.Axes) -> None:
    """右侧面板：显示各情景下的偏差中位数及声明的百分位区间。"""
    names = list(scenario_results)
    medians = [scenario_results[s]["bias_median"] for s in names]
    lower = [medians[i] - scenario_results[s]["bias_low"] for i, s in enumerate(names)]
    upper = [scenario_results[s]["bias_high"] - medians[i] for i, s in enumerate(names)]
    x = np.arange(len(names))

    ax.bar(
        x,
        medians,
        color=[scenario_colors[s] for s in names],
        alpha=0.85,
        edgecolor="black",
        linewidth=1.0,
    )
    ax.errorbar(
        x, medians, yerr=[lower, upper], fmt="none", color="black", capsize=7, linewidth=1.5
    )
    for i, name in enumerate(names):
        r = scenario_results[name]
        ax.annotate(
            f"{r['bias_median']:+.1f} pp",
            xy=(i, r["bias_high"]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_xlabel("Delisting outcome scenario")
    ax.set_ylabel("Survivorship bias (percentage points)")
    ax.set_title("Bias by scenario, with Monte Carlo band")


fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
plot_paths(axes[0])
plot_bias(axes[1])
fig.suptitle(
    "Survivors-only and full-universe portfolios, and the gap between them",
    fontsize=13,
    fontweight="bold",
)
show_with_alt(
    fig,
    "Two panels. The left plots equal-weight portfolio value from a hundred dollars over "
    "four years: a thick line for survivors only and three thinner dashed and dotted lines "
    "for the full universe under each scenario, all rising together, with the survivors "
    "line finishing above the others and the region between it and the empirical scenario "
    "shaded. The right plots the bias for each of the three scenarios as a bar with a "
    "whisker for the Monte Carlo band; all three bars stand above the zero line, the "
    "stress scenario tallest.",
)

# %% tags=[]
# 持久化图书插图脚本使用的图表产物（硬性规则 15）。
artifacts_dir = get_chapter_dir(2) / "output" / "book_figure_artifacts"
artifacts_dir.mkdir(parents=True, exist_ok=True)

payload = {
    "biased_dates": list(sessions),
    "biased_values": biased_path.tolist(),
    "biased_return": float(biased_return),
    "scenarios": {
        name: {
            "portfolio_timestamps": list(sessions),
            "portfolio_values": r["path"].tolist(),
            "bias_median": r["bias_median"],
            "bias_p10": r["bias_p10"],
            "bias_p90": r["bias_p90"],
        }
        for name, r in scenario_results.items()
    },
    "metadata": {
        "n_sims": int(N_SIMS),
        "start_year": int(window_start.year),
        "end_year": int(window_end.year),
        "n_stocks_at_start": int(len(universe)),
        "n_delisted": int(n_leavers),
        "delisted_pct": float(n_leavers / len(universe) * 100),
        "seed": int(SEED),
        "untrusted_returns_dropped": int(n_suspect),
        "phantom_sessions_dropped": int(phantom.height),
    },
}
with open(artifacts_dir / "figure_2_2_survivorship_bias.pkl", "wb") as f:
    pickle.dump(payload, f)
print(
    f"Persisted figure_2_2_survivorship_bias.pkl ({len(sessions)} sessions, {len(payload['scenarios'])} scenarios)"
)

# %% [markdown] tags=[]
# <a id="8-what-happened-to-the-symbols-that-left"></a>
#
# ## 8. 退出代码后来发生了什么？
#
# §4 中的情景模拟持有人在最后一次报价*之后*收到的结果。本节则查看面板实际能够观测的部分：退出代码在仍有报价
# *期间*的表现。

# %% tags=[]
# 如果某个代码的收益全部不可信，其首末价格比就无法解释。
suspect_symbols = returns.filter(pl.col("suspect"))["symbol"].unique().to_list()

leaver_stats = (
    panel.filter(pl.col("symbol").is_in(leaver_symbols))
    .sort(["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        [
            pl.col("adj_close").first().alias("first_price"),
            pl.col("adj_close").last().alias("last_price"),
            pl.len().alias("sessions"),
        ]
    )
    .with_columns(((pl.col("last_price") / pl.col("first_price") - 1) * 100).alias("total_return"))
    .filter(~pl.col("symbol").is_in(suspect_symbols))
)

survivor_stats = (
    panel.filter(pl.col("symbol").is_in(survivors["symbol"].to_list()))
    .sort(["symbol", "timestamp"])
    .group_by("symbol")
    .agg(
        [
            pl.col("adj_close").first().alias("first_price"),
            pl.col("adj_close").last().alias("last_price"),
        ]
    )
    .with_columns(((pl.col("last_price") / pl.col("first_price") - 1) * 100).alias("total_return"))
    .filter(~pl.col("symbol").is_in(suspect_symbols))
)

print(
    f"Leavers   (n={leaver_stats.height}): mean {leaver_stats['total_return'].mean():+.1f}%, "
    f"median {leaver_stats['total_return'].median():+.1f}%, "
    f"negative {leaver_stats.filter(pl.col('total_return') < 0).height / leaver_stats.height:.0%}"
)
print(
    f"Survivors (n={survivor_stats.height}): mean {survivor_stats['total_return'].mean():+.1f}%, "
    f"median {survivor_stats['total_return'].median():+.1f}%, "
    f"negative {survivor_stats.filter(pl.col('total_return') < 0).height / survivor_stats.height:.0%}"
)

# %% tags=[]
# 两组规模相差 3 倍，因此应绘制各组在每个分箱中的占比，而非计数。
bins = dict(start=-100, end=300, size=20)

fig = go.Figure()
for stats, label, color in [
    (leaver_stats, "Left the panel", PALETTE["survivors"]),
    (survivor_stats, "Survived", PALETTE["universe"]),
]:
    fig.add_trace(
        go.Histogram(
            x=stats["total_return"].to_list(),
            xbins=bins,
            histnorm="percent",
            name=f"{label} (n={stats.height:,}, median {stats['total_return'].median():+.0f}%)",
            marker_color=color,
            opacity=0.65,
        )
    )
    # 将中位数放入图例，而非添加在图中——两组中位数相差 17 个百分点，图中标注会发生重叠。
    fig.add_vline(x=stats["total_return"].median(), line_dash="dash", line_color=color)
fig.add_vline(x=0, line_color=PALETTE["rule"], line_width=1)
fig.update_layout(
    title="Total return while quoted, leavers against survivors",
    xaxis_title="Total return (%), binned",
    yaxis_title="Share of group (%)",
    xaxis=dict(range=[-100, 300]),
    barmode="overlay",
    height=440,
)
show_plotly_with_alt(
    fig,
    "Two overlapping histograms of total return while quoted, one for symbols that left "
    "the panel and one for those still quoted at the end, each as a share of its own "
    "group. Both are right-skewed with a long tail of large gains. The leavers carry more "
    "of their mass below zero and their dashed median line sits to the left of the "
    "survivors. A solid vertical line marks zero return.",
)

# %% [markdown] tags=[]
# 退出标的的观察窗口较短，而且在各自窗口内的表现低于存续标的。这就是 §6 中正向偏差的机制：将它们从资产池中
# 删除，会移除表现较弱的那部分分布。终端收益情景只会对估计值进行边际调整，而非创造偏差本身。

# %% [markdown] tags=[]
# <a id="9-detecting-bias-in-your-own-data"></a>
#
# ## 9. 检测自有数据中的偏差
#
# 两项低成本检查。第一项用于发现只包含当前成分股的资产池；第二项用于发现本面板所呈现的模式：只在部分历史时期
# 记录退出事件。


# %% tags=[]
def check_survivorship_bias(data: pl.DataFrame, symbol_col: str, date_col: str) -> dict:
    """标记经过幸存者筛选的资产池的两类特征。"""
    lifespans = data.group_by(symbol_col).agg(
        [pl.col(date_col).min().alias("first_date"), pl.col(date_col).max().alias("last_date")]
    )

    # 特征 1：几乎所有代码都在同一日期结束——看起来没有任何标的退出。
    end_dates = lifespans["last_date"].n_unique()
    all_same_end = end_dates < 10

    # 特征 2：退市比例低得不像真实资产池。
    latest_date = lifespans["last_date"].max()
    early_ends = lifespans.filter(pl.col("last_date") < latest_date).height
    delisting_rate = early_ends / lifespans.height

    # 特征 3：退出记录只覆盖面板时间跨度的一部分。
    exit_years = lifespans.filter(pl.col("last_date") < latest_date)["last_date"].dt.year()
    span_years = latest_date.year - lifespans["first_date"].min().year + 1
    exit_span_years = (exit_years.max() - exit_years.min() + 1) if len(exit_years) else 0

    return {
        "total_symbols": lifespans.height,
        "unique_end_dates": end_dates,
        "all_same_end_date": all_same_end,
        "early_ending_symbols": early_ends,
        "delisting_rate": delisting_rate,
        "panel_span_years": span_years,
        "exit_span_years": exit_span_years,
        "exits_cover_full_span": exit_span_years >= 0.8 * span_years,
        "likely_biased": all_same_end
        or delisting_rate < 0.05
        or exit_span_years < 0.8 * span_years,
    }


bias_check = check_survivorship_bias(wiki, "symbol", "timestamp")
bias_check

# %% [markdown] tags=[]
# 面板通过了前两项检查（退市比例和不同退出日期数量），但未通过第三项。仅凭退市比例无法证明面板已考虑幸存者偏差，
# 因为只记录最后几年退出事件的面板也会得到相同的比例。**应检查退市发生在什么时候。**

# %% [markdown] tags=[]
# <a id="10-universe-completeness"></a>
#
# ## 10. 资产池完整性
#
# 幸存者完整性关注退出事件是否被记录；完整性则关注相反的问题：是否记录了**新进入的标的**？即便面板记录了每次
# 退市，也仍可能漏掉所有 IPO。


# %% tags=[]
def check_universe_completeness(
    data: pl.DataFrame,
    symbol_col: str,
    date_col: str,
    expected_market_size: int = 4500,
    expected_ipo_rate: tuple[int, int] = (100, 400),
) -> dict:
    """计算年度进入/退出流，并给出覆盖范围警告。"""
    lifespans = (
        data.group_by(symbol_col)
        .agg(
            [pl.col(date_col).min().alias("first_date"), pl.col(date_col).max().alias("last_date")]
        )
        .with_columns(
            [
                pl.col("first_date").dt.year().alias("first_year"),
                pl.col("last_date").dt.year().alias("last_year"),
            ]
        )
    )
    min_year, max_year = lifespans["first_year"].min(), lifespans["last_year"].max()

    new_by_year = (
        lifespans.group_by("first_year")
        .agg(pl.len().alias("new_listings"))
        .rename({"first_year": "year"})
    )
    exits_by_year = (
        lifespans.filter(pl.col("last_year") < max_year)
        .group_by("last_year")
        .agg(pl.len().alias("delistings"))
        .rename({"last_year": "year"})
    )
    annual_flows = (
        pl.DataFrame({"year": list(range(min_year, max_year + 1))})
        .join(new_by_year, on="year", how="left")
        .join(exits_by_year, on="year", how="left")
        .with_columns(
            [
                pl.col("new_listings").fill_null(0).cast(pl.Int64),
                pl.col("delistings").fill_null(0).cast(pl.Int64),
            ]
        )
        .with_columns((pl.col("new_listings") - pl.col("delistings")).alias("net_change"))
        .sort("year")
    )

    total_symbols = lifespans.height
    middle = annual_flows.filter((pl.col("year") > min_year) & (pl.col("year") < max_year))
    recent_new = annual_flows.filter(pl.col("year") >= max_year - 2)["new_listings"].sum()
    years_with_zero_new = annual_flows.filter(pl.col("new_listings") == 0).height
    coverage_ratio = total_symbols / expected_market_size

    warnings = []
    if recent_new < 50:
        warnings.append(f"Coverage frozen: only {recent_new} new listings in the final 3 years")
    if len(middle) and middle["new_listings"].mean() < expected_ipo_rate[0]:
        warnings.append(
            f"Avg new listings ({middle['new_listings'].mean():.0f}/yr) below the expected "
            f"{expected_ipo_rate[0]}-{expected_ipo_rate[1]} range"
        )
    if coverage_ratio < 0.9:
        warnings.append(
            f"Coverage ratio {coverage_ratio:.0%} — the panel is a subset of the market"
        )

    return {
        "annual_flows": annual_flows,
        "total_symbols": total_symbols,
        "expected_market_size": expected_market_size,
        "coverage_ratio": coverage_ratio,
        "years_with_zero_new": years_with_zero_new,
        "avg_new_listings": middle["new_listings"].mean() if len(middle) else 0,
        "avg_delistings": middle["delistings"].mean() if len(middle) else 0,
        "warnings": warnings,
    }


# %% [markdown] tags=[]
# 作为参考，美国上市公司数量在 1996 年达到约 8,090 家的峰值（世界银行数据），自 2010 年以来维持在 4,000–5,000 家。
# 约 3,200 个代码的面板只是市场的一个子集，并不等于整个市场。

# %% tags=[]
completeness = check_universe_completeness(wiki, symbol_col="symbol", date_col="timestamp")

print(
    f"{completeness['total_symbols']:,} symbols vs ~{completeness['expected_market_size']:,} expected "
    f"({completeness['coverage_ratio']:.1%} coverage)"
)
print(
    f"Middle-of-panel flows: {completeness['avg_new_listings']:.0f} new listings/yr, "
    f"{completeness['avg_delistings']:.0f} delistings/yr"
)
for w in completeness["warnings"]:
    print(f"  WARNING: {w}")

# %% [markdown] tags=[]
# <a id="interpretation"></a>
#
# ### 解读
#
# 两种流动都不完整，而且缺失发生在面板时间跨度的两端：
#
# 1. **约 2014 年之前缺少退出记录**——面板是根据当时仍存续的代码快照回填构建的（§1）。
# 2. **约 2014 年之后新增标的骤减**——贡献者停止添加 IPO，数据流则在 2018 年 3 月完全停止。
# 3. **面板只是市场的子集**——约 3,200 个代码，而市场规模为 4,000–5,000 家，且偏向流动性较高的标的。
#
# 无幸存者偏差不等于数据完整，而该面板在整个时间跨度内两者都不满足。但在 2014–2018 年范围内，它*可以*用于
# 幸存者偏差研究，§6 会对此进行量化。若要研究更长时期，应使用明确记录资产池定义和退市收益的数据，例如 CRSP、
# Compustat 或商业数据供应商。

# %% [markdown] tags=[]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# **本分析做什么。** 在美国股票面板记录退出事件的唯一时间窗口内，测量仅由存续标的构成的等权组合，相对于基于
# 起始完整资产池构建的同类组合高估了多少。
#
# **本分析发现。**
#
# 1. **面板只在最后几年记录退出。** 如 §1 图表所示，这份始于 20 世纪 60 年代的面板中，所有退出都发生在 2014 年
#    之后。此前公司确实退出了，只是采集过程没有记录。这里是缺乏证据，而非不存在退出的证据；缺失信息无法恢复。
# 2. **调整后价格中包含未调整的公司行动。** 反向拆股和破产后的重组会在复用的 ticker 上造成单个交易时段内两个
#    数量级的价格跳变，这根本不是收益；`split_ratio` 列也没有记录这些事件。它们只占不到百分之一的数据行；§3
#    会列出并统计这些事件。
# 3. **这些数据行决定了最终结论的正负方向。** 未修正时，仅存续标的组合看起来*跑输*完整资产池；修正后，该组合
#    则高估收益，这与文献报告的方向一致。幸存者偏差检查不能先于公司行动检查。
# 4. **终端收益模型对估计值的影响最小。** 将所有终端收益设为零，经验情景下的偏差变化不到一个百分点。偏差来自
#    退出代码的*观测收益*，而非它们之后支付了什么。假设风险（选择哪种情景）比抽样风险（蒙特卡洛区间）高一个
#    数量级。
# 5. **无幸存者偏差不等于完整。** 面板在 2014 年后几乎没有新增上市公司，§10 会测量其市场覆盖范围。数据集即便
#    记录了每次退市，仍可能漏掉每次 IPO。
#
# **这意味着什么。** 幸存者偏差不是查询得来的事实，而是需要估计的数值，并会继承底层数据的所有缺陷。偏差方向
# 取决于退市类型构成，偏差幅度取决于退出标的的观测收益；而在此案例中，偏差的*正负号*取决于是否先检查公司行动。
# 将退市标的终端价值设为零并不代表没有偏差，只是另一个不现实的假设。
#
# **下一步**：`16_provider_comparison` 将从单个面板的内部偏差转向拼接多个供应商的数据；不同供应商的资产池和覆盖
# 定义可能并不一致。**书中对应内容**：§2.3。
