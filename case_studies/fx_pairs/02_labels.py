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
# <a id="fx-pairs-label-engineering"></a>
#
# # 外汇货币对：标签构建
#
# 本案例研究中的每个模型都要预测此处定义的标签，因此标签一旦出错，错误不会在发生时显现，而会传递给后续所有指标和回测。本 notebook 明确收益的买入价和卖出价，证明每个带标签行在同一货币对内都有完整前向窗口，测量这些行包含多少独立信息，并评估普通历史收益已经能预测什么，最后写出供评估和建模 notebook 读取的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在测量前向收益前，将连续报价的 bar 序列汇总为交易决策实际发生的日频周期。
# - 编写断言，确保前向收益窗口完整、不跨越不同金融工具，也不跨过某个工具停止报价的区间。
# - 依据前向收益结束日期而非开始日期，将诊断限定在结果已经确定的历史范围内。
# - 测量相邻两行的前向窗口有多少重叠，并将行数换算为这些行实际代表的独立观测数。
# - 测量普通历史收益已经能在多大程度上排列次日收益，以便后续特征工作有一个可超越的基准；标准误还要考虑重叠行之间的依赖性。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件和产物
#
# 第 7 章第 7.2 节。通过 `load_fx_pairs()` 读取四小时即期 bar；[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 已确认其覆盖范围。另读取 `config/setup.yaml`，其中声明投资范围、标签集合、预测期及留出集开始日期。写入 `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet` 和 `labels/fwd_ret_21d.parquet`。[`05_evaluation`](05_evaluation.ipynb) 会读取这三个文件，并从 `setup.yaml` 获取主要标签；从 [`06_linear`](06_linear.ipynb) 开始的建模 notebook 则使用主要标签进行训练。

# %%
"""外汇货币对：标签工程。"""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_fx_pairs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "fx_pairs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 这两个参数默认都未设置，并会在下方读取。`START_DATE` 将历史数据截短为从更晚日期开始；`MAX_SYMBOLS` 则只保留按字母顺序排列的前若干个货币对。设置任一参数都会缩短运行时间，但也会使面板变窄：G 节的秩相关和 E 节的横截面离散度都需要每个周期有足够宽的横截面才有意义。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的所有内容都在 `config/setup.yaml` 中声明，并在此处绑定。在单元格内手动填写预测期或边界，相当于复制了流水线其他部分从配置文件读取的值；只要其中一处被修改，两者就会发生偏离。
#
# **周期**是该市场所定义的一个交易日。现货货币从周日晚上到周五晚上连续报价；不像交易所会敲响收盘铃，这里需要通过日历决定一天何时结束、下一天何时开始。B 节会说明并应用这一规则。下方的每个预测期都按交易周期数计，而非按日历天数计。
#
# `resolve_label_horizon` 优先读取显式声明的 `labels.horizons` 条目，缺省时才使用交叉验证缓冲区。这两个字段分别声明，因为确保折之间独立的间隔未必等于结果实现所需的预测期；此处两者相同，且三个预测期都按交易周期数声明。
#
# 下方会以说明的方式打印每个值所决定的内容，而非只列名称和数值；这样读者判断这些设置是否适用于自有数据时，才能知道改变设置会产生什么影响。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
LONGEST_LABEL = max(HORIZONS, key=HORIZONS.get)
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
HOLDOUT_END = date.fromisoformat(setup["evaluation"]["holdout_end"])
CALENDAR = setup["decision"]["session_calendar"]
RANKED_RETURNS = [name for name in setup["features"]["ranked"] if name.startswith("ret_")]
LOOKBACK = max(int(name.removeprefix("ret_").removesuffix("d")) for name in RANKED_RETURNS)

print(f"{PRIMARY_LABEL} is the label every model is trained on: the spot return over the")
print(f"  next {PRIMARY_HORIZON} session{'s' * (PRIMARY_HORIZON != 1)}, matching the")
print(f"  {setup['decision']['cadence']} cadence at which positions may be changed.")
for name in LABEL_NAMES[1:]:
    print(f"{name} is written alongside it, over {HORIZONS[name]} sessions, so a later")
    print("  notebook can ask how far out the same ordering still holds.")
print(f"The {CALENDAR} calendar decides which four-hour bar belongs to which session, because")
print(f"  spot currencies quote around the clock. The holdout runs {HOLDOUT_START} to")
print(f"  {HOLDOUT_END}; no diagnostic below reads a return that finishes inside it.")
print(f"The signal Section G measures is the trailing {LOOKBACK}-session return, the longest")
print(f"  of the trailing returns setup.yaml ranks across pairs ({', '.join(RANKED_RETURNS)}).")

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# `setup.yaml::mapping` 描述的策略每天对 20 个货币对排序，买入排名靠前的，卖出排名靠后的。由此可见，问题是相对的：不是预测某个货币对会不会上涨，而是预测它最终相较其他 19 个货币对的位置。因此，预测目标是每个货币对自身的前向即期收益，模型则根据其给出的收益排序进行评判。
#
# 排序方向在此阶段尚未确定。`setup.yaml::mapping` 声明按动量排序，
# 而 `setup.yaml::features` 则声明两类读取相同的历史价格、但对影响方向意见相反的特征：
# 动量认为已发生的变动会延续，均值回归则认为偏离自身近期区间的货币对会回归，
# 两种解释使用的标签都是同一个前向收益。`03_financial_features` 会构建两类特征，
# `05_evaluation` 会按预测期测量信号的方向。因此，下文 G 节报告实际测得的方向，
# 而非预先选定一个方向再进行检查。
#
# 决策频率来自 `setup.yaml::decision`：在纽约时间下午 5 点观察价格，并于下一根 bar 开盘建立仓位，因此主要预测期固定为一个交易周期。两个变体用于检验相同关系在一周和一个月内是否仍有收益，考察的是效应消退速度和组合换手频率，而非提出第二、第三个假设。因此，G 节只使用主要标签评估基准，`05_evaluation` 则会比较三个标签。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签构建前的准备
#
# 现货外汇没有交易所收盘，因此日频 bar 是约定而非直接观测。数据提供方给出时间戳为 UTC 的四小时 bar；决策频率则按纽约时间下午 5 点换日定义，因此每天有八个小时会出现两套时钟将 bar 划分到不同日历日期的情况。`TradingCalendar` 使用 `setup.yaml::decision.session_calendar` 声明的交易场所日历，将每根四小时 bar 分配到其实际交易周期；每日收盘则取该周期的最后一根 bar，而非 UTC 午夜前的最后一根 bar。若改为按 UTC 日期汇总，就会把周日夜间的 bar 和周一周期放进同一行。
#
# 汇总前会在每个交易周期组内排序，再取最后一根 bar；因为 Polars 的 `group_by` 不保证保留输入顺序，若从周期内任意一根 bar 取每日收盘，可能静默产生错误结果。
#
# 移位前不会应用任何准入筛选，顺序很重要：若先从序列内部删除行，移位就会按剩余行计数，预测期不再按交易周期计量，窗口还会悄悄跨越被删数据。投资范围是 `setup.yaml` 声明的固定 20 个货币对列表；其中存在的选择偏差已由 `01_feasibility_analysis` 记录。
#
# 下方会逐个列出货币对，而非只作计数，并按市场实际报价方式分组：一侧为美元的货币对由银行直接报价；不含美元的货币对——即**交叉盘**——通过组合两个美元货币对报价，因此交易成本更高。在构建标签前先查看这一分组很有意义：交叉盘受两个美元价格共同影响，而非一个，所以投资范围中的交叉盘数量会影响其收益表现。


# %%
def to_daily_sessions(bars: pl.DataFrame) -> pl.DataFrame:
    """将四小时 bar 汇总为每个货币对每个交易周期一行。"""
    sessions = TradingCalendar(CALENDAR).get_sessions(pd.DatetimeIndex(bars["timestamp"]))
    return (
        bars.rename({"timestamp": "bar_ts"})
        .with_columns(pl.Series("timestamp", sessions.values).cast(pl.Date))
        .drop_nulls("timestamp")
        .group_by(["symbol", "timestamp"])
        .agg(pl.col("close").sort_by("bar_ts").last())
        .sort(["symbol", "timestamp"])
    )


bars = load_fx_pairs(frequency="4h", start_date=START_DATE, end_date=str(HOLDOUT_END))
prices = to_daily_sessions(bars.select(["symbol", "timestamp", "close"]))
if MAX_SYMBOLS is not None:
    keep = sorted(prices["symbol"].unique().to_list())[:MAX_SYMBOLS]
    prices = prices.filter(pl.col("symbol").is_in(keep))

assert prices.filter(pl.col("timestamp").dt.weekday() > 5).height == 0, "weekend session"

# 将标签所用数据的摘要记录在每个标签的 `inputs` 中：否则，若之后基于更新后的下载数据重跑，就无法区分新旧两次运行。
MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close"])

universe = sorted(prices["symbol"].unique().to_list())
against_usd, crosses = [s for s in universe if "USD" in s], [s for s in universe if "USD" not in s]
print(f"{len(universe)} pairs, {prices.height:,} pair-sessions")
print(f"Sessions {prices['timestamp'].min()} to {prices['timestamp'].max()}")
print(f"{len(against_usd)} quote against the US dollar: {', '.join(against_usd)}")
print(f"{len(crosses)} are crosses, combined from two dollar pairs and so quoted at a wider")
print(f"  spread: {', '.join(crosses)}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 三个预测期统一采用以下收益计算约定：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中，$P$ 是货币对 $i$ 在纽约时间下午 5 点的收盘价，$t+h$ 表示该货币对向后推移 $h$ 个交易周期；这是第 7.2 章采用的收盘到收盘约定。回测会在其他时点成交——`setup.yaml::decision.execution_delay` 将成交安排在下一根 bar 开盘，即本收益起算价格形成几小时之后。因此，按此标签训练的模型预测的收益略多于实际可获得的收益；这部分差异属于本 notebook 不测量的成本。
#
# 下方会在完整交易周期序列上额外编号两列；它们只有在删除任何行之前才有意义：`from_end` 从每个货币对最后一个周期向前计数，用于 D 节的边界画像；`session` 则从前向后为周期编号，使 F 节的重叠统计在过滤空值尾部和留出集后仍能按周期计数。这两列都不会写入标签 parquet 文件；输出文件只选择三列。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    """按货币对计算跨越 `horizon` 个交易周期的收盘到收盘收益。"""
    return df.with_columns(
        (pl.col("close").shift(-horizon).over("symbol") / pl.col("close") - 1).alias(name)
    )


labels_df = prices.with_columns(
    (pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")).alias("from_end"),
    pl.int_range(pl.len()).over("symbol").alias("session"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)
labels_df = labels_df.with_columns(
    pl.col("timestamp").shift(-PRIMARY_HORIZON).over("symbol").alias("_label_end")
)

print(f"Constructed {', '.join(LABEL_NAMES)}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回一个值；关键在于该值是否真的是标签声称的目标量。下方各项属性若不满足，都可能静默地产生看似合理的数值，因此每项都必须用断言检查，不能只作描述。
#
# 第一个断言确保“$h$ 个交易周期”名副其实。移位按行推进；只有货币对在面板的每个交易周期都有一行时，行数才等于周期数。若某货币对停报价两周，窗口就会在相同的行偏移下晚两周结束，却不会触发任何错误。此处没有限制窗口最多可跨越多少日历天并寄希望于阈值足够严格，而是直接断言能排除这种情况的属性：样本中的每个交易周期都能观测到每个货币对。该性质取决于数据，而非代码，因此必须在此处实际检查，而不能只作说明；若投资范围中存在退市或停牌，这项断言就会失败，此时预测期必须改用带容差的时间长度表示。
#
# 第三个断言会用另一种方式重新计算每个标签：在面板周期列表中，将每个货币对的收盘价与向后 `horizon` 个周期的收盘价连接，并要求结果与移位构造的标签完全一致，包括空值位置。若移位未按货币对分组，或跨过缺失周期，就会产生与连接结果不同的标签；因此，这项检查能确认移位计算的是其名称所指的收益，而非仅仅重述其构造方式。
#
# 下方打印的日历跨度只作描述，不起防护作用。它们显示每个预测期覆盖多少实际时间，但并非固定倍数：五周期收益可能覆盖一周或更久，具体取决于其中的周末和假日分布；与其他市场的预测期比较时，应引用这个实际跨度。

# %%
sessions_per_pair = labels_df.group_by("symbol").agg(pl.col("timestamp").n_unique().alias("n"))
n_sessions = labels_df["timestamp"].n_unique()
# 为每个货币对统一编号的面板交易周期列表。断言 3 根据此列表读取标签结束时点，而非根据货币对自身的行读取。
numbered = labels_df.join(
    labels_df.select("timestamp")
    .unique()
    .sort("timestamp")
    .with_row_index("_session_n")
    .with_columns(pl.col("_session_n").cast(pl.Int64)),
    on="timestamp",
    how="left",
)

# 1. 每个货币对在每个交易周期都有报价，因此移位 h 行就等于向前推移 h 个交易周期。
assert sessions_per_pair["n"].min() == n_sessions, "a pair is missing a session"

for label_name, horizon in HORIZONS.items():
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("symbol") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = checked.filter(pl.col("from_end") < horizon)
    labelled = checked.drop_nulls(label_name)

    # 2. 不完整的前向窗口必须为空值，不得生成收益值。
    assert tail[label_name].null_count() == tail.height, label_name

    # 3. 每个标签都应等于同一货币对在面板周期列表中向后 `horizon` 个周期的收益；此处通过连接而非构造标签所用的移位操作来计算：若窗口落在另一个货币对上，或结束于错误周期，二者就会不一致。
    ahead = numbered.select(
        "symbol",
        pl.col("_session_n") - horizon,
        pl.col("close").alias("_close_ahead"),
    ).rename({"_session_n": "_origin_n"})
    joined = numbered.join(
        ahead, left_on=["symbol", "_session_n"], right_on=["symbol", "_origin_n"], how="left"
    ).with_columns((pl.col("_close_ahead") / pl.col("close") - 1).alias("_joined"))
    disagree = joined.filter(
        ~pl.col(label_name).eq_missing(pl.col("_joined"))
        & ~((pl.col(label_name) - pl.col("_joined")).abs() < 1e-12).fill_null(False)
    )
    assert disagree.height == 0, f"{label_name}: {disagree.height} labels disagree with the join"

    # 4. 离散标签不得由空值收益推导。此处因数据类型而不适用：本 notebook 只写入连续型标签。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    print(
        f"{label_name}: {labelled.height:,} labelled, {tail.height:,} tail rows null, "
        f"windows span up to {labelled['_span'].max()} calendar days"
    )

# %% [markdown]
# 下方位置 0 表示每个货币对的最后一个交易周期。非空值比例必须恰好在最后 `horizon` 个位置降至零，并在此之前保持平坦。有效行总数无法暴露此处要捕捉的两种错误：尾部被错误填值而非置空，或较短预测期标签被较长预测期的空值范围掩盖。该图只读取行是否为空，完全不读取收益，因此覆盖整个样本：它描述的是文件内容，而非市场表现。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
markers = ("o-", "s--", "^:")

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(LABEL_NAMES, palette, markers, strict=True):
    tag = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", ms=3, c=colour, label=tag)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Sessions from the end of each pair's series")
ax.set_ylabel("Share of pairs with a non-null label")
ax.set_ylim(-0.05, 1.08)
add_message_title(
    ax,
    "Each label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False)
show_with_alt(fig, "Non-null label rate by position from the end of each pair's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 标签分布和基准率
#
# 标签的尺度是什么？它在每种市场状态下是否含义一致？从本节至 G 节的所有计算，都只使用留出集开始前的历史；判断一行是否属于该历史的日期，是其前向窗口**结束**的日期，而非起始日期。二者相差一个预测期，这正是关键：在留出集开始前一周观测到的一行，若标注 21 个交易周期收益，其实测量的是留出集内的价格变动。若按观测日期筛选，就会错误地保留该行。标签文件仍保留所有行，因为这条规则限制的是 notebook 可查看哪些内容，而非文件写入哪些内容。经过筛选保留下来的历史，就是本 notebook 下文所说的**开发窗口**；以下所有图表和统计量都基于该窗口。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 三个标签使用相同分箱和对数计数轴，绘制在同一图中。图表要支持的是分布形状而非宽度；三个离散度统计量可以反映宽度：预测期越长，相同的中心主体越分散。坐标范围窄于每个标签的全部取值，因此超出范围的行会在下方计数，而不在图中绘制。该图展示的是分布主体，不是尾部。图下方打印的偏度才反映尾部；对于一周期标签，两者表现不同：少数急剧贬值的周期落在图示范围之外，使偏度明显为负。这种不对称是日频外汇标签的特性，仅看其中心主体无法呈现。

# %%
bins = np.linspace(-0.06, 0.06, 81)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, palette, strict=True):
    series = dev[name][name]
    tag = f"{name}, std {series.std():.4f}"
    ax.hist(series.to_numpy(), bins=bins, histtype="step", lw=1.8, color=colour, label=tag)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Forward spot return")
ax.set_ylabel("Rows per bin, log scale")
ax.set_ylim(0.7, ax.get_ylim()[1] * 6)  # 留出顶部空间，避免图例遮挡最高的柱。
add_message_title(
    ax,
    "Every horizon centres on zero; the longer ones simply spread wider",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper left", frameon=False)
show_with_alt(fig, "Histograms of the three labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    frame, column = dev[name], pl.col(name)
    out = frame.filter(column < bins[0]).height, frame.filter(column > bins[-1]).height
    print(
        f"{name}: std {std[name]:.5f}, skew {frame[name].skew():+.3f}, share positive "
        f"{(frame[name] > 0).mean():.3f}, {out[0]:,} left and {out[1]:,} right of the axis"
    )
ratio = std[LONGEST_LABEL] / std[PRIMARY_LABEL]
root_h = math.sqrt(HORIZONS[LONGEST_LABEL] / PRIMARY_HORIZON)
print(f"width ratio {ratio:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 第 7.2 章要求跟踪基准率随时间的变化。对于按横截面排序的连续型标签，需要保持稳定的是模型进行排序所依据的收益差异：差异变小时，相同的秩相关只能对应更小的收益。先在每个交易周期上跨货币对计算离散度，再按年份取平均。若将一年内所有“货币对-交易周期”样本合并计算一个标准差，测量的就会是另一种量：它把面板均值随时间的变化也加入了单个时点的横截面离散度；但排名模型实际评分的只有后者。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"))
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean())
    .sort("year")
)
peak, low = (annual.sort("dispersion", descending=d).row(0, named=True) for d in (True, False))
median_dispersion = annual["dispersion"].median()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.7)
ax.axhline(median_dispersion, color=COLORS["copper"], linestyle="--", lw=1.2, label="median year")
ax.set_xticks(annual["year"].to_list()[::2])
ax.set_xlabel("Year")
ax.set_ylabel("Cross-pair std, mean over sessions")
ax.set_ylim(0, annual["dispersion"].max() * 1.25)  # 留出顶部空间，避免图例遮挡柱形。
add_message_title(
    ax,
    "Cross-pair dispersion drifts by nearly a factor of two across years",
    subtitle=f"Daily spread across pairs in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Annual mean of the daily cross-pair dispersion of the primary label.")

print(
    f"dispersion peaks at {peak['dispersion']:.2%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.2%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.2%}"
)

# %% [markdown] tags=["results"]
# 在开发窗口中，一周期标签的标准差为 0.00610，月度标签为 0.02664；二者之比为 4.37，而按预测期平方根缩放预期为 4.58。三个标签的分布都接近以零为中心，正收益占比在 0.503 至 0.504 之间，因此任务不是预测漂移，而是对围绕漂移的小幅偏差排序。日频标签的尾部并不平衡：一周期偏度为 -0.762，五周期为 -0.173，二十一周期为 +0.021；因此一周期标签的左尾比两个较长预测期的平均水平更重。排序所在的收益离散度也并不恒定：货币对间离散度在 2011 年达到峰值 0.65%，而 2019 年为 0.36%，二者比值为 1.79。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 对多周期标签若每个周期都采样，相邻各行的大部分前向窗口会重叠，因此行数会高估证据量。以下用两个不同单位进行测量：重叠衰减的速度，以及重叠行相当于多少独立行。由于同时开放的窗口数量取决于单个货币对自身序列，`effective_sample_size` 会按货币对应用第 7.2 章的平均唯一性加权。
#
# 一周期标签用于检验测量方法，而非数据本身。相邻的一周期前向收益由互不重叠的收益区间构成，因此任意一行与相邻行之间都没有窗口重叠；每个唯一性权重都必须为 1，有效观测数也必须等于行数。若加权时把锚点周期也算作已消耗，就会错误地将有效数量减半，却看起来像更精细的估计。
#
# 即使各行的窗口互不重叠，收益仍可能彼此相关，下图展示的正是这一点。一周期标签不存在窗口重叠，但其自相关在图示的各个滞后期上仍然较小而非等于零。唯一性加权只消除窗口重叠导致的重复计数，并不说明收益是否存在时间相关性；因此，G 节仍需单独校正标准误。

# %%
max_lag = HORIZONS[LONGEST_LABEL] + 4
acf = {n: panel_autocorrelation(dev[n], n, max_lag=max_lag, bar_col="session") for n in LABEL_NAMES}
lags = np.arange(1, max_lag + 1)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, palette, strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in sessions")
ax.set_ylabel("Panel autocorrelation")
ax.set_ylim(top=1.05)  # 留出顶部空间，避免滞后一期的点落在图框上边线上。
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of the three labels against lag in sessions.")

# 一个 horizon 为 h 的标签会占用其窗口内实现的 h 个收益；相邻标签晚一个周期，其窗口仍会共享其中 h-1 个收益，因此平均唯一性会趋近 1/h。
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[label_name], horizon=horizon, bar_col="session")
    at_h = "" if horizon == 1 else f", {acf[label_name][horizon - 1]:+.3f} at lag {horizon}"
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:+.3f} at lag one{at_h}"
    )

# %% [markdown] tags=["results"]
# 一周期标签在开发期有 67,080 行，对应 67,080 个有效观测；这验证的是加权方式而非数据本身，因为相邻窗口互不重叠，所以每个唯一性权重均为 1。周频标签的 67,000 行对应 13,416 个有效观测，比例为 0.2002，接近理论值 0.2000；月频标签的 66,680 行对应 3,194 个有效观测，比例为 0.0479，接近理论值 0.0476。一周期标签的滞后一期自相关为 -0.003，周频为 +0.792，月频为 +0.947；每个标签的自相关都会在各自预测期处降至零。交叉验证折所需的清除间隔由前向窗口本身决定，而非这些计数。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准下限
#
# 在构建任何特征前，先在开发窗口内用一个信号对照主要标签测量，以便下一个 notebook 的特征工作有一个可比较的基准。该信号是 `setup.yaml` 在货币对间排序所用的最长历史回看窗口内的原始收益；`03_financial_features` 将其重新构建为 `ret_126d`。它有意采用可能承载该效应的最简单形式：若工程化特征不优于原始收益，就没有带来增益；该数值正用于衡量这一点。
#
# A 节未预设信号方向，此处才会得出方向。动量预测窗口内上涨的货币对会继续上涨，对应**正**信息系数；均值回归则预测**负**系数。因此，同一个数值会因正负方向不同而支持相反解释，方向应从测量结果中读取，而非事先假设。
#
# 该系数是每个交易周期的横截面秩相关，再对交易周期取平均；排序模型正是按此量评分。若将所有“货币对-交易周期”观测合并，会把横截面问题与时间序列问题混在一起。库函数返回按时间排序的序列，而标准误计算依赖这一顺序。最小横截面宽度设为中位数的一半，而非固定数量，因此可适用于规模不同的投资范围。主要标签没有重叠窗口，但其每日系数序列仍存在序列相关，因为用于构建系数的历史窗口收益变化缓慢；因此标准误采用 HAC 校正，带宽按 Newey-West 规则确定。报告的期间数就是统计量实际使用的数量：横截面低于下限的交易周期不会产生系数，也不会纳入平均。

# %%
SIGNAL = f"ret_{LOOKBACK}d"

baseline = (
    labels_df.with_columns(
        (pl.col("close") / pl.col("close").shift(LOOKBACK).over("symbol") - 1).alias(SIGNAL)
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls([PRIMARY_LABEL, SIGNAL])
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col=SIGNAL,
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # HAC 自协方差在时间顺序被打乱后将失去意义。
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

print(
    f"Baseline: {SIGNAL} against {PRIMARY_LABEL}, {baseline.height:,} rows, "
    f"minimum cross-section {min_obs} pairs"
)
print(f"  sessions scored {stats['n_periods']:,}, mean IC {stats['mean_ic']:+.4f}")
print(
    f"  HAC t {stats['t_stat']:+.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:+.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 过去 126 个交易周期的收益对一周期标签取得平均信息系数 +0.0035，基于 3,228 个评分周期，且每个横截面至少有 10 个货币对。其符号与动量假设一致、与均值回归假设相反，但不能据此判断哪种假设正确：朴素 t 统计量为 +0.43，HAC 统计量在 8 个 Bartlett 滞后阶数下为 +0.46，均无法在 p 值 0.649 时将该系数与零区分开。此预测期下，历史收益基准仍无法确定方向，因此特征需要超越的数值为零，登记表中的两个特征族都仍有待检验。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物和审计记录
#
# 每个标签分别写入一个 parquet 文件。`write_artifact` 会在旁边生成一个名称相同、后缀为 `.digest.json` 的小型 JSON 文件，使数据文件能够自我描述；这样读者数月后仍可判断结果来自这些精确数据，还是来自更新下载后的重新运行——否则，即使两个 parquet 形状完全相同，也无法区分。
#
# 文件包含根据数据值计算的哈希，因此任一收益发生变化都会改变哈希，而仅对行重新排序则不会；还包括行数、标识行的列（此处是时间戳和货币对）、写入文件的 notebook，以及收益所依据的价格序列哈希。最后一项将标签与其数据版本绑定。
#
# 模型训练所用的折基于此处写入的标签 parquet 时间轴推导，并按 `config/setup.yaml` 声明的滚动前推窗口间隔排列，因此哪些行进入标签会决定折边界落在哪里。

# %%
for label_name in LABEL_NAMES:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 按第 7.2 章要求生成的标签定义记录，每个标签一行，依据上方计算值生成而非手动填写。

# %%
readers = dict.fromkeys(LABEL_NAMES, "05_evaluation.py, and 06_linear onward when run on it")
readers[PRIMARY_LABEL] = "05_evaluation.py, and 06_linear onward, which default to it"
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    print(
        f"\n{label_name}\n  anchor       New York 5pm close of the session at t"
        f"\n  horizon      {horizon} session{'s' * (horizon != 1)}"
        f"\n  resolution   fixed at t+h; the session close is the tie-break the calendar sets"
        f"\n  overlap      {horizon - 1} session{'s' * (horizon != 2)} shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.6f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers[label_name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，又欠缺什么
#
# 关于本阶段刚写出的文件，有两个问题；其中现有行只能回答第一个：每列包含什么、恰好为零的值有多少、极端值离分布主体有多远、是否有常量列。某个阈值被越过，只需作出解释，本身不能据此下结论。
#
# 第二个问题是覆盖率；其分母必须来自标签之外。**参照对象是 `prices`**——每个货币对实际有报价的所有交易周期，即原则上都能计算前向收益的周期集合。将一个标签与另外两个标签比较，会掩盖三者同时缺失的周期；与价格面板比较则不会。
#
# 单独一个百分比无法说明问题，因此每个标签都要先声明哪些位置可以合理缺失，再打印数值。某个货币对历史末尾的最后 `horizon` 个周期不应有前向收益，因为实现该收益的价格已超出样本末尾；而此处三个预测期相差 21 倍，因此它们造成的缺失数量应有明显差异。计数按货币对分别进行。最终核验要回答的是剩余缺口：即某个货币对自身历史区间内部、无法由预测期解释的缺失键。

# %%
expected_keys = prices.select(["symbol", "timestamp"]).unique()
print(
    f"price panel: {expected_keys.height:,} quoted (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} pairs and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select(["symbol", "timestamp", label_name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=["symbol", "timestamp"],
            expected=expected_keys,
            keys=["symbol", "timestamp"],
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (
                    HORIZONS[label_name],
                    f"{HORIZONS[label_name]}-session forward window past the end of the sample",
                )
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 最终核验
#
# **三个标签都完整，且缺失只由预测期造成**。价格面板包含 77,480 个报价键，覆盖 20 个货币对和 3,874 个交易周期。`fwd_ret_1d` 覆盖率为 99.97%，`fwd_ret_5d` 为 99.87%，`fwd_ret_21d` 为 99.46%；所有缺失键都位于货币对自身历史末尾，20 个货币对都恰好缺少其标签预测期对应的时段，没有更多缺失。**每项缺失都有明确机制解释，生成的行也都存在于价格面板中**。三个覆盖率的差异与预测期成 1:5:21 的比例，正好对应各标签预测期：持有期越长，样本末尾损失的历史就越多；从表格检查这一比例，是核对三个标签是否以相同方式构建的最低成本办法。
#
# **三个标签中都没有任何列越过分布阈值**。没有常量列、非有限值或零值集中现象；上方对这三项均进行了无条件检查，且没有触发警告。日频货币收益几乎不会恰好为零，并且具有厚尾；此处未进行 winsorize 缩尾，模型如何处理尾部属于建模阶段的选择。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **在按天测量之前，先确定每个交易日何时结束**。现货外汇没有交易所收盘，因此日频 bar 是约定而非直接观测；若按 UTC 日期而非交易场所自身的交易周期汇总，就会将每天三分之一的数据放入错误的行，此后计算的所有前向收益都会继承这一错误。
# 2. **将前向收益必须满足的性质写成断言，而非只作文字说明**。不完整窗口、跨过金融工具停止报价区间的窗口，以及跨两个不同工具计算的收益，都可能产生看似合理的数值，且不会抛出异常。
# 3. **依据收益结束日期而非起始日期，确定诊断可使用的数据**。若某行在留出集前观测到，但其结果在留出集内才实现，该行仍属于留出集。因此，可用边界应按每个工具自身的交易周期，从留出集日期向前减去预测期。
# 4. **在答案可由检查确定的预测期上验证有效样本量测量**。相邻的一周期收益互不重叠，因此有效数量应等于行数；若加权时把锚点周期也视作已使用，有效数量就会减半，看似更精细，实则是错误。
# 5. **测量前先写明相互竞争的假设各自预测什么方向**。同一个历史窗口收益会依据系数方向支持相反主张；若系数无法与零区分，就不能否定任何一种假设，留待超越的基准仍是零。
#
# **已知局限**。收盘到收盘收益并非回测所用的下一根 bar 开盘成交价格，此处没有测量二者之间的差异。投资范围是固定的 20 个货币对清单，而非按时点流动性筛选所得。基准只评估一个信号、一个回看窗口和一个预测期；`05_evaluation` 会用同一信号评估全部三个预测期。
#
# **下一步**：`03_financial_features.py` 会从同一价格序列构建动量、均值回归、波动率和美元因子列。`05_evaluation.py` 是首个读取此处所写文件的 notebook，并会用这些特征列对标签评分。
