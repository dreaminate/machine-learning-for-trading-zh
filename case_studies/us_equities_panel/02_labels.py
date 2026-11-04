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
# <a id="us-equities-panel-label-engineering"></a>
#
# # 美国股票面板：标签构造
#
# 本案例研究中的每个模型都用此处定义的标签进行训练，因此标签出错时不会立即显现，却会传递到此后的每项指标和回测。本笔记本确定买入价与卖出价及二者相隔多少交易日，检查每个带标签的行是否确实同时有这两个价格，衡量窗口重叠后各行还包含多少独立信息，在构造任何特征前先衡量案例研究已认可的信号取得的收益，并写入第 03 阶段读取的文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将未来收益写成公式，明确持仓按哪个价格开仓、按哪个价格平仓，以及两者相隔多少个交易日
# - 不凭假设，而是检验每个带标签的行是否确实有恰好相隔这么多个交易日后的价格；对没有该价格的每一行说明原因
# - 在计算收益后再应用最低价格和最低成交额筛选，避免删除某一行改变其他行向前看的距离
# - 衡量相邻行的未来窗口有多少重叠，并据此计算一份含重叠收益的文件实际包含多少个独立观测
# - 在构造特征之前，用能考虑窗口重叠的标准误，衡量案例研究已认可的信号相对于标签取得的收益
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 教材对应内容、先修要求与产物
#
# 第 7 章第 7.2 节。通过 `load_us_equities()` 读取已按拆股和分红调整的日频面板；其覆盖范围由
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确定，并读取 `config/setup.yaml`，其中声明了标签集合、预测周期和留出期边界。
# 写入 `labels/fwd_ret_1d.parquet`、`labels/fwd_ret_5d.parquet` 和
# `labels/fwd_ret_21d.parquet`；每个文件旁边都有一个小型 JSON 文件，记录该文件内容的哈希值。`03_financial_features.py` 直接读取 `fwd_ret_1d.parquet`；模型阶段则通过 `labels.variants` 读取其他周期的标签。

# %%
"""美国股票面板：标签构造。"""

import math
import warnings
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from ml4t.diagnostic.splitters.calendar import TradingCalendar

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.coverage import assert_sessions_complete
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from data import load_us_equities
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

warnings.filterwarnings("ignore")

CASE_STUDY_ID = "us_equities_panel"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# `START_DATE` 是价格历史的起点；将它向后移动，会损失的不止被移除的那些交易日。B 节的可交易性筛选需要一个月的过去成交量数据才会纳入股票，因此起点后移时，开头一段交易日不会留下任何股票。E 节的离散度和 G 节的秩相关也都需要每个交易日有足够宽的股票横截面，计算结果才有意义。

# %% tags=["parameters"]
START_DATE = "1990-01-01"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的全部内容都声明在 `config/setup.yaml` 中，并从该文件读取，因此本笔记本与后续模型阶段不会各自保存一份相同的预测周期配置。
#
# `resolve_label_horizon` 优先使用显式声明的 `labels.horizons`，缺省时回退到交叉验证缓冲区。两项字段彼此独立，因为用于保持各折独立的间隔不一定要等于结果所覆盖的预测周期；本案例中二者恰好相同，且都以交易日声明。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
END_DATE = setup["evaluation"]["holdout_end"]

# B 节的可交易性筛选。`03_financial_features` 使用相同的三个常量，并据此重新构建筛选条件。
MIN_PRICE, MIN_ADV_USD, ADV_WINDOW = 5.0, 1_000_000, 21

for name in LABEL_NAMES:
    role = "the primary label" if name == PRIMARY_LABEL else "a variant"
    plural = "s" if HORIZONS[name] > 1 else ""
    print(
        f"{name} is {role}: the return over the next {HORIZONS[name]} trading session{plural}, "
        "so a model trained on it predicts a move that far out and a strategy using it holds a "
        "position that long."
    )
print(
    f"Prices run from {START_DATE} to {END_DATE}, and every diagnostic below stops at "
    f"{HOLDOUT_START}. A return that has not finished by then belongs to the holdout, which is "
    "written into the label files and read by nothing until the case study is finished."
)
print(
    f"A stock is tradable on a session when its printed close is over ${MIN_PRICE:.0f} and its "
    f"dollar volume over the {ADV_WINDOW} sessions ending on it - all of which it has to have "
    f"traded - averaged more than ${MIN_ADV_USD:,}, which is roughly what a decile-sized "
    "position needs in order to be filled without moving the price."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 该假设是横截面的，关注的是覆盖面。单只美国股票的可预测收益不多，但面板横截面很宽；主动管理基本定律指出，即使单只股票上的优势很弱，应用于数千只股票后仍可累积为组合层面的优势。要检验的主张是：可以根据股票近期价格历史的强弱对它们排序，因此标签采用未来价格收益，使用该标签的策略则对排序结果的十分位组做多空交易。
#
# 决策频率来自 `setup.yaml`：在每日收盘时决定仓位，并于下一交易日开盘时建仓。因此，主要预测周期固定为一个交易日；它也是窗口重叠最少、独立行数最多的周期。周度和月度变体检验的是同一排序在组合换手频率降至五分之一和二十分之一时是否仍能带来收益——这是关于成本和换手的问题，而不是第二个假设。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签计算前的准备
#
# 只有在经过复权、排序且完整的价格序列上，未来窗口才有意义。`adj_close` 已按拆股和分红调整，因此跨越拆股计算收益时不会把拆股误记为价格变动；先按 `symbol`、再按 `timestamp` 排序，才能让移位表示“这只股票的下一交易日”。
#
# 可交易性筛选回答的是另一个问题，因此读取另一种价格。只有当股票的**实际收盘报价**高于 5 美元，且前一个月的日均实际成交额超过 100 万美元时，它才会在该日进入股票池：价格条件使用 `close`；流动性条件使用 `close * volume` 在 21 个交易日上的平均值。这两个数值都来自当天的市场记录，因此在作出仓位决策时均已可知。
#
# 流动性条件按交易日计数，与 C 节的未来窗口一致。平均值基于该股票自身的行计算——它未交易的日期没有成交量，也不计入它的成交额——但只有当这 21 行对应截至当日连续的 21 个交易日时，该行才符合条件。若不设此条件，停牌一个月后复牌的股票仍可能凭停牌前的成交量通过筛选，而这并不代表它目前的成交额。
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 对同一面板使用相同条件进行筛选；[`03_financial_features`](03_financial_features.ipynb) 则用同样的三个常量重新构造筛选。因此，三个阶段纳入的股票-交易日观测一致。
#
# 复权序列无法回答这个问题，因为它以供应商文件末尾为调整基准，而不是以当前行作为基准。较早日期的 `adj_close` 等于当日价格除以该日期至文件最后一个交易日之间所有拆股和分红调整因子的结果，因此每只股票最后一个交易日的 `close /
# adj_close` 等于 1，向过去看则逐渐增大。若在该序列上设置 5 美元最低价，筛选依据会包含当时尚未发生的公司行动，而不是当日股价；因此会剔除当日实际报价远高于 5 美元的股票-日期观测。被剔除的观测集中在样本早期，也正是最早几折训练数据所在的时期。
#
# 美元成交额完全不需要复权，因为二比一拆股会令价格减半、股数加倍，`close * volume` 在拆股前后保持不变。`adj_close * adj_volume` 则无法通过同一检验：`adj_volume` 只包含拆股因子，而 `adj_close` 同时包含拆股和分红调整，因此二者乘积保留了以文件末尾为基准的分红因子，会低估派息股票的实际成交额，而且日期越早，低估越严重。
#
# **先计算未来收益，再进行筛选。** 如果先删除不符合条件的行，保留行之后相邻的下一行就不再对应下一个交易日：股票跌破任一阈值后又恢复时，标签会覆盖整个期间，却被报告为单日收益。计算收益后再筛选会得到相同的合格股票池，因为筛选只删除整行，不会改变任何保留行向前看的位置。D 节会在检查完所有窗口后应用筛选。

# %%
prices = load_us_equities(start_date=START_DATE, end_date=END_DATE)
if prices.schema["timestamp"] == pl.Datetime:
    prices = prices.with_columns(pl.col("timestamp").dt.date().alias("timestamp"))
prices = prices.sort(["symbol", "timestamp"])

# 每个标签的 `inputs` 都会记录这些信息，否则无法区分基于更新后下载数据的重跑与本次运行。`adj_close` 决定标签值；实际收盘价和成交量则决定哪些行会写入。因此，成交量若被修正，产物也会随之变化。

MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close", "volume", "adj_close"])

print(f"{prices['symbol'].n_unique():,} stocks, {prices.height:,} rows")
print(f"Dates {prices['timestamp'].min()} to {prices['timestamp'].max()}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# 在统计任何预测周期之前，必须先确定档案中的哪些日期是交易日。交易日是交易所开市的日期；档案中少数日期有零散报价，但交易所当天并未开市——从未开市的日期不能用于建仓或平仓。`evaluation.calendar`（见 `config/setup.yaml`）指定交易所，`get_sessions` 则将每个日期映射到结算该日期的交易日；若日期映射到自身，说明交易所当天开市，零散报价则会映射到相邻交易日。[`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 会对同一档案执行相同检查。
#
# 按顺序为保留下来的日期编号，就能为每个日期分配一个位置；两个位置之差就是它们之间相隔的交易日数。该计数器让“向前 5 个交易日”确实表示 5 个交易日，而不是 5 行。零散报价行会在连接时删除，因此非交易日数据不会进入标签文件。本笔记本写出的文件只包含交易日日期，因此 [`utils/cv_splits.py`](../../utils/cv_splits.py) 可以按标签文件自身时间线中的位置计算隔离间隔，并得到交易日数。

# %%
dates = prices.select("timestamp").unique().sort("timestamp")
settling_session = pl.Series(
    TradingCalendar(setup["evaluation"]["calendar"])
    .get_sessions(pd.DatetimeIndex(dates["timestamp"].to_list(), tz="UTC"))
    .to_numpy()
).cast(pl.Date)
sessions = (
    dates.filter(settling_session == pl.col("timestamp"))
    .with_row_index("session")
    .with_columns(pl.col("session").cast(pl.Int64))
)

panel = prices.join(sessions, on="timestamp", how="inner").sort(["symbol", "timestamp"])

print(
    f"{sessions.height:,} of {dates.height:,} dates in the archive are "
    f"{setup['evaluation']['calendar']} sessions; the other {dates.height - sessions.height} "
    f"carry stray prints and take {prices.height - panel.height:,} rows with them"
)

# %% [markdown]
# 上述筛选只回答一个方向的问题：档案中哪些日期交易所没有开市。另一个方向的问题是，交易所**确实**开市、但档案没有报价记录的交易日；这种情况没有对应行可供检查——不会触发异常，所有查询都会成功，只是少了一天的数据。下游滚动窗口会按顺序读取输入，并把相邻元素视为连续交易日，因此这种缺失会让跨越该日的间隔被当作单日价格变动。
#
# 该档案恰好缺少一个交易日：`2017-11-08`，星期三。缺失发生在上游——原始档案中没有这一天的行；在整个档案的 1962-01-02 至 2018-03-27 期间，这是 14,156 个 NYSE 交易日中唯一缺失的一天。在这里声明该日期后，它会被明确放行；若再缺少一天，笔记本会在写入任何内容前报错。

# %%
KNOWN_ABSENT_SESSIONS = [date(2017, 11, 8)]

_session_dates = sessions["timestamp"]
_declared = assert_sessions_complete(
    _session_dates.to_list(),
    calendar=setup["evaluation"]["calendar"],
    known_absent=KNOWN_ABSENT_SESSIONS,
    source="02_labels session index",
)
print(
    f"Every {setup['evaluation']['calendar']} session between {_session_dates.min()} and "
    f"{_session_dates.max()} is in the archive except {_declared}, which is declared above"
)

# %% [markdown]
# 面板按十年分段展示其覆盖范围，以及其中会影响本笔记本后续内容的两个特征。整个样本期内，每个交易日有报价的股票数稳步增加，因此若把阈值设为固定股票数，样本初期与末期代表的要求就不同了；G 节将最低横截面规模设为中位数的一定比例。中位数股票的日成交额增长远快于股价，因此成交额筛选在样本早期最严格，在后期则几乎不起作用。对照最后两列即可看出：价格列基本持平，成交额列则不是。

# %%
panel.with_columns((pl.col("timestamp").dt.year() // 10 * 10).alias("decade")).group_by(
    "decade"
).agg(
    pl.col("timestamp").n_unique().alias("sessions"),
    pl.col("symbol").n_unique().alias("stocks"),
    (pl.len() / pl.col("timestamp").n_unique()).round(0).alias("stocks_per_session"),
    pl.col("close").median().round(2).alias("median_close"),
    (pl.col("close") * pl.col("volume")).median().round(0).alias("median_dollar_volume"),
).sort("decade")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 三个预测周期都采用同一种成交约定，只在此处定义一次：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中，$P$ 是股票 $i$ 的复权收盘价，$t+h$ 表示 $h$ 个**交易日**之后；这是第 7.2 章的收盘到收盘约定。回测采用的成交约定与此不同——`setup.yaml` 将成交设在下一交易日开盘——二者之间存在实际价差，留待 [`19_costs`](19_costs.ipynb) 通过遍历佣金和价差来评估，而不改变收益定义。
#
# 在单只股票内部向前移动 $h$ 行，**并不等于**向前移动 $h$ 个交易日。股票停牌或供应商缺少报价时，这些日期不会出现在该股票自身的行中；因此，第 $h$ 个后续行可能落在 $h$ 个交易日之后更远的位置，标签的名称虽短，实际报告的价格变动区间却更长。这种情况在该面板中很少见，也正因如此而危险：抽查时不容易碰到，却足以让数千行被错误标记的数据混入文件，下游无法将其与其他行区分开。
#
# 因此，平仓价格根本不从第 $h$ 个后续行读取，而是查找编号比当前日期大 $h$ 的交易日；`rows_sessions_ahead` 正是构造这一对应关系的函数：取该股票在该交易日的行，并将其键改为窗口起始交易日，从而通过普通连接为每一行附上平仓价。如果股票在那个确切交易日没有观测值，就没有可用于除法的价格，标签应为空值，而非近似值。中间的交易日不参与公式，也不要求必须有观测。
#
# `from_end` 从每只股票最后一个交易日向前计数，供 D 节分析边界分布。该变量和 `session` 都不会写入标签文件；每个文件只写三列。


# %%
def rows_sessions_ahead(horizon: int) -> pl.DataFrame:
    """每只股票向后第 `horizon` 个交易日对应的行，并将其键改为窗口起始交易日。"""
    return panel.select(
        "symbol",
        (pl.col("session") - horizon).alias("session"),
        pl.col("session").alias("_end_session"),
        pl.col("timestamp").alias("_label_end"),
        pl.col("adj_close").alias("_end_close"),
    )


labels_df = panel.with_columns(
    (pl.col("session").max().over("symbol") - pl.col("session")).alias("from_end")
)
for label_name, horizon in HORIZONS.items():
    labels_df = (
        labels_df.join(
            rows_sessions_ahead(horizon).select("symbol", "session", "_end_close"),
            on=["symbol", "session"],
            how="left",
        )
        .with_columns((pl.col("_end_close") / pl.col("adj_close") - 1).alias(label_name))
        .drop("_end_close")
    )

print(f"Constructed {', '.join(LABEL_NAMES)} on {panel.height:,} stock-sessions")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回某个值；关键是这个值是否真的是标签所声称的量。下列每项属性一旦不满足都会悄然失败，却留下看似合理的数值，因此都用断言检查，而不是只作说明。
#
# 第三条断言是完整核对，而不是只检查上下界。每个没有标签的行都必须恰好归因于一种原因：窗口超出该股票的最后一个交易日；股票在平仓所需的交易日没有观测；或窗口一端缺少价格。四项计数之和必须等于数据框的行数。标签跨越股票代码边界，或短周期标签被长周期标签的空值集合遮蔽，都会破坏这一恒等关系；在本面板中，后一种情况更可能发生：月度标签每只股票比日度标签多 20 个空值行。若对二者共用一次 `drop_nulls`，日度文件就会悄然被裁剪到月度文件的样本范围。

# %%
for label_name, horizon in HORIZONS.items():
    checked = labels_df.join(rows_sessions_ahead(horizon), on=["symbol", "session"], how="left")
    tail = pl.col("from_end") < horizon
    absent = ~tail & pl.col("_end_session").is_null()
    unpriced = ~tail & ~absent & (pl.col("adj_close").is_null() | pl.col("_end_close").is_null())
    causes = {
        "past the stock's last session": tail,
        "the stock did not trade on the closing session": absent,
        "no price at an end": unpriced,
    }
    labelled = checked.drop_nulls(label_name)

    # 1. 窗口超出该股票最后一个交易日时应为空值，不能生成数值。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height

    # 2. 每个带标签的窗口都必须恰好在开始后 `horizon` 个交易日结束。
    span = pl.col("_end_session") - pl.col("session")
    assert labelled.filter(span != horizon).height == 0, label_name

    # 3. 带标签行与三种空值原因的计数合计必须覆盖每一行，且每种原因恰好计数一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)

    # 4. 不得从空收益生成离散标签；本项在此因数据类型而自然成立，因为本笔记本只写连续型标签。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    print(
        f"{label_name}: {labelled.height:,} labelled, every one closing exactly {horizon} "
        f"session(s) later; unlabelled {unlabelled}"
    )

# %% [markdown]
# 下图中每只股票的最后一个交易日对应位置零。非空比例必须在最后 `horizon` 个位置内降至零，并在更早的位置保持平坦。有效行数这一单一计数无法显示本图要捕捉的两种失败：应为空值的尾部被伪造出来，或短周期标签被长周期标签的空值集合遮蔽。实际上，超过预测周期后，非空比例基本保持为 1；仍为空值的少数行是上方核对中统计的平仓交易日缺失，这种情况极少，在该图的比例下看不出来。图中只读取哪些行为空值，从不读取标签值，因此不受留出期影响；图在可交易性筛选前绘制，因为筛选会删除整行，而不是将其设为空值。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"])):
    ax.step(profile["from_end"], profile[name], where="mid", color=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Sessions from the end of each stock's series")
ax.set_ylabel("Share of stocks with a non-null label")
ax.set_ylim(-0.05, 1.08)
add_message_title(
    ax,
    "Each label's null tail is exactly as deep as its own horizon",
    subtitle="Dotted lines mark each horizon; a fabricated tail would sit flat across it",
)
ax.legend(loc="center left", frameon=False)
show_with_alt(fig, "Non-null label rate by position from the end of each stock's series.")

# %% [markdown]
# B 节声明的可交易性筛选在此应用于已通过上方断言检查窗口的数据框。`session` 来自市场自身的日期清单，不会重新编号，因此筛选删除的区段会在 F 节中保留为可见间隔，而不会首尾接续；重叠统计必须基于这一日期网格计数。

# %%
ADV_COVERED = pl.col("session") - pl.col("session").shift(ADV_WINDOW - 1) == ADV_WINDOW - 1

# 先排序：上方标签连接不保证行序；下方滚动平均和覆盖检查都会读取相邻行。
screened = labels_df.sort(["symbol", "timestamp"]).with_columns(
    (pl.col("close") * pl.col("volume")).rolling_mean(ADV_WINDOW).over("symbol").alias("adv_21d"),
    ADV_COVERED.over("symbol").alias("adv_covered"),
)
eligible = screened.filter(
    pl.col("adv_covered") & (pl.col("close") > MIN_PRICE) & (pl.col("adv_21d") > MIN_ADV_USD)
)

print(
    f"Eligible: {eligible.height:,} of {labels_df.height:,} symbol-sessions "
    f"({eligible.height / labels_df.height:.1%}), {eligible['symbol'].n_unique():,} stocks"
)
print(
    f"  {screened.filter(~pl.col('adv_covered').fill_null(False)).height:,} rows carry no "
    f"unbroken {ADV_WINDOW}-session volume window and cannot be screened on turnover at all"
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准水平
#
# 标签的取值范围有多大？在不同股票和市场状态下，它是否代表相同的含义？从本节到 G 节的所有计算，只使用未来窗口在留出期开始前**结束**的行，而不是仅要求观测日期早于留出期。若某行的观测日期在边界前几天，其结果仍可能由留出期内的价格决定；按观测日期筛选看似排除了留出期，实际上仍会让留出期价格进入诊断。标签文件本身保留所有可交易行，包括留出期行；这里限制的是本笔记本能够读取的内容，而不是它写入的内容。

# %%
dev = {}
for label_name, horizon in HORIZONS.items():
# 标签在哪个日期结束是标签本身的属性，因此应从构建标签时使用的完整序列中读取。若改为在筛选后的数据框中查找，得到的会是下一个可交易日期；这个日期更晚，并取决于决策之后发生的情况。
    ends = rows_sessions_ahead(horizon).select("symbol", "session", "_label_end")
    dev[label_name] = (
        eligible.join(ends, on=["symbol", "session"], how="left")
        .filter(pl.col("_label_end") < HOLDOUT_START)
        .drop_nulls(label_name)
    )
    frame = dev[label_name]
    print(f"{label_name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 三种标签使用相同的分箱，绘制在同一张图上，并采用对数计数轴。该图要支持的是关于分布形状、而非宽度的判断——三个离散度数值会概括宽度，并在下方打印。这里的形状特征是：预测周期越长，概率质量越从中心移向两侧尾部，而不是让主体均匀变宽。坐标轴关于零对称，且范围窄于任一标签的取值范围，因此轴外的行会在下方计数，而不在图中绘出。

# %%
bins = np.linspace(-0.30, 0.30, 121)
styles = [
    dict(color=COLORS["copper"], alpha=0.55, zorder=1),
    dict(color=COLORS["amber"], alpha=0.55, zorder=2),
    dict(color=COLORS["blue"], histtype="step", lw=2, zorder=3),
]
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, style in zip(reversed(LABEL_NAMES), styles):
    series = dev[name][name]
    ax.hist(series.to_numpy(), bins=bins, label=f"{name}, std {series.std():.3f}", **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Forward return on the adjusted close")
ax.set_ylabel("Rows per bin, log scale")
add_message_title(
    ax,
    "The longer horizons move mass out of the centre into both tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="lower center", frameon=False)
show_with_alt(fig, "Histograms of all three labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    frame, column = dev[name], pl.col(name)
    out = frame.filter(column < bins[0]).height, frame.filter(column > bins[-1]).height
    root_h = math.sqrt(HORIZONS[name] / PRIMARY_HORIZON)
    print(
        f"{name}: std {std[name]:.5f}, {std[name] / std[PRIMARY_LABEL]:.2f}x the primary label "
        f"against {root_h:.2f} under square-root-of-horizon scaling, kurtosis "
        f"{frame[name].kurtosis():.1f}, {out[0]:,} left and {out[1]:,} right of the axis"
    )

# %% [markdown]
# 第 7.2 章要求跟踪基准水平随时间的变化。对于在横截面上排序的连续型标签，必须保持稳定的是模型据以排序的收益差距：若该差距不稳定，相同的秩相关对应的收益幅度也会不同。先在每个交易日上衡量股票之间的差距，再对全年求平均；因此，图表报告的是某一天两只股票相差多远——这正是排序模型的评分依据——而非整个面板从一天到下一天变动了多少。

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
ax.set_xticks(annual["year"].to_list()[::4])
ax.set_xlabel("Year")
ax.set_ylabel("Cross-sectional std, mean over sessions")
format_pct_axis(ax)
add_message_title(
    ax,
    "Cross-sectional dispersion more than doubles from quietest year to loudest",
    subtitle=f"Daily spread across stocks in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Annual mean of the daily cross-sectional dispersion of the primary label.")

print(
    f"dispersion peaks at {peak['dispersion']:.2%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.2%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.2%}"
)

# %% [markdown] tags=["results"]
# 在开发期内，日度标签的标准差为 0.02849，周度为 0.06187，月度为 0.12338，分别是日度的 2.17 倍和 4.33 倍；平方根预测周期缩放关系给出的倍数为 2.24 和 4.58，因此较长周期的分布略窄于独立日收益所暗示的宽度。预测周期越长，尾部越薄：超额峰度从日度标签的 96.5 降至月度标签的 21.6，因为一个月的收益会平均掉主导日度尾部的单日跳跃。排序模型所处的横截面差距并不随时间稳定：横截面离散度在 2000 年达到 4.31%，而 2013 年为 1.88%，比值为 2.29；年度中位数为 2.15%。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每个交易日都对多日标签取样，会让相邻行的未来窗口大部分重叠，因此行数会夸大证据量。两个指标从不同角度回答这一问题：重叠衰减得有多快，以及计入重叠影响后这些行相当于多少样本。`effective_sample_size` 按股票应用第 7.2 章的平均唯一性权重，因为并发度是单只股票自身重叠窗口的属性。
#
# 两个指标都按 `session`——市场日期清单中的交易日编号——计数，而不是按最终保留在待测数据框中的行位置计数。若按保留行的位置计数，被删除区段两侧的行就会变成相邻行，把毫无重叠的窗口配在一起，从而报告出过高的重叠程度。
#
# 日度标签可以检验计算是否正确：相邻的单交易日未来收益由互不重叠的收益构成，因此其有效样本数必须与行数完全相等。如果窗口把作为锚点的交易日也算作已占用观测，有效样本数就会减半。

# %%
max_lag = max(HORIZONS.values()) + 4
acf = {
    name: panel_autocorrelation(dev[name], name, max_lag=max_lag, bar_col="session")
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"])):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.6, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.2)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in trading sessions")
ax.set_ylabel("Panel autocorrelation")
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon; what remains past one is not overlap",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of all three labels against lag in trading sessions.")

# 周期为 h 的标签使用其窗口内实现的 h 个收益；起始日期晚一个交易日的相邻窗口与它共享 h-1 个收益，因此平均唯一性趋近于 1/h。
for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[label_name], horizon=horizon, bar_col="session")
    at_horizon = "" if horizon == 1 else f" and {acf[label_name][horizon - 1]:.3f} at lag {horizon}"
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:.3f} at lag 1{at_horizon}"
    )

# %% [markdown] tags=["results"]
# 日度标签在开发期的 8,764,331 行对应 8,764,331 个有效观测，比值恰为 1.0000，符合窗口互不重叠时的要求。周度标签的 8,754,174 行对应 1,776,784 个有效观测，比值为 0.2030，高于完全重叠的五交易日窗口所对应的 0.2000；月度标签的 8,713,856 行对应 436,516 个有效观测，比值为 0.0501，高于 0.0476。两种变体都高于各自的参考值，因为股票退出可交易股票池会让窗口重叠提前结束。日度标签的 1 阶自相关为 -0.015，周度为 0.784，月度为 0.944；两个变体在 5 阶时降至 -0.044，在 21 阶时降至 -0.019。因此，月度标签提供的行数是按月取样的二十倍，但每行所含证据约只有其二十分之一。每折所需的剔除间隔由未来窗口本身决定，而非这些计数。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准门槛
#
# 使用主标签检验一个信号，所用样本行与本笔记本其余部分允许查看的范围相同，且不做特征工程：案例研究假设中提出的跳过最近一个月的动量，即从 12 个月前到 1 个月前的收益。`setup.yaml` 将其声明为因果处理变量，`03_financial_features` 会用 `ret_12m_skip` 这一名称重新计算。Jegadeesh 和 Titman（1993）跳过最近一个月，因为该月内的短期反转会抵消动量。在构造任何特征前先衡量这一信号的表现，才能让后续改进具有实际意义。
#
# 信息系数是每个交易日上、有报价股票的信号与标签之间的秩相关，再对各交易日求平均。这是排序模型的评分指标：它逐日检验信号排在顶部的股票是否跑赢排在底部的股票。若横截面过窄，秩相关就没有意义，这些交易日不会纳入平均；阈值设为横截面中位数的一半，而不是固定股票数，因此可迁移到规模不同的股票池。标准误经过 HAC 调整，即扩大标准误以允许 IC 序列在相邻交易日之间存在自相关；普通标准误则假设不存在这种相关性。
#
# 两个回溯点都在交易日清单上查找，与标签的终点相同，原因也一致：若在漏过某个交易日的股票行中向前数 252 行，日期会早于 12 个月前。

# %%
MOMENTUM_LOOKBACK, MOMENTUM_SKIP = 252, 21  # 12-1 动量，按交易日计


def close_sessions_back(lag: int, name: str) -> pl.DataFrame:
    """每只股票向前第 `lag` 个交易日的收盘价，并将其键改为读取该价格的交易日。"""
    return panel.select(
        "symbol", (pl.col("session") + lag).alias("session"), pl.col("adj_close").alias(name)
    )


# 与标签采用相同原因，在完整价格序列上计算：若在筛选后的数据框上回溯，日期会跨过筛选删除的交易日。
momentum = (
    panel.select("symbol", "timestamp", "session")
    .join(close_sessions_back(MOMENTUM_SKIP, "_skip"), on=["symbol", "session"], how="left")
    .join(close_sessions_back(MOMENTUM_LOOKBACK, "_start"), on=["symbol", "session"], how="left")
    .select("symbol", "timestamp", (pl.col("_skip") / pl.col("_start") - 1).alias("ret_12m_skip"))
)
baseline = (
    dev[PRIMARY_LABEL]
    .join(momentum, on=["symbol", "timestamp"], how="left")
    .drop_nulls("ret_12m_skip")
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="ret_12m_skip",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 时间顺序被打乱后，HAC 自协方差没有意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

print(
    f"Baseline: skip-month momentum against {PRIMARY_LABEL}, "
    f"{baseline.height:,} rows, minimum cross-section {min_obs:,} stocks"
)
print(
    f"  {ic.height:,} sessions carry both the signal and the label; {stats['n_periods']:,} of "
    f"them clear the minimum cross-section and are the ones averaged"
)
print(f"  mean IC {stats['mean_ic']:.4f}")
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 跳过最近一个月的动量相对于日度标签取得了 0.0105 的平均信息系数，方向为正，符合动量假设。在 6,300 个至少有一个观测的交易日中，有 5,062 个交易日的横截面包含至少 631 只有信号和标签的股票，平均值基于这些日期计算；其余 1,238 个日期都在样本早期，横截面过窄，秩相关无法说明多少信息。采用普通标准误时，t 统计量为 5.35；Newey-West 规则在此选择 9 阶滞后，远高于单交易日预测周期本身所需的 0 阶。HAC 统计量为 4.76，p 值为 2e-06。因此，特征必须超过 0.0105 的平均 IC；经校正后，该数值仍显著高于零。即使标签本身没有重叠，该校正仍会让统计量降低约十分之一——IC 序列本身存在持续性，滞后阶数规则正是在读取这种持续性。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 每个标签文件旁边都会写入一个小型 JSON 文件：`labels/<name>.digest.json`。后续阶段可用它判断刚读取的文件是否就是基于当前数据构建的，而不必重新读取数据：JSON 中存有一个标签值哈希，任何值或任何行发生变化都会改变该哈希。文件还会记录行数、用于标识每一行的列、写出该文件的笔记本，以及标签所用价格数据的哈希。最后一项可以区分基于更新后的下载数据重新运行和基于同一份数据重新运行；若无此记录，两者无法区分。
#
# 每个文件都只保留自身非空的行，因此日度标签会保留月度标签无法覆盖的行。
#
# 模型训练折会按标签分别由 `case_studies/utils/cv_window.py` 根据 `config/setup.yaml` 以及此处写出的标签 Parquet 时间线生成，因此哪些行进入这些文件，就决定了折边界的位置。

# %%
for label_name in LABEL_NAMES:
    keys = ["timestamp", "symbol"]
    record = write_artifact(
        eligible.select([*keys, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=keys,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 章要求用来完成标签定义的记录，每个标签占一行，取自上文计算出的数值，而非手工填写。

# %%
readers = {PRIMARY_LABEL: "03_financial_features.py, as the label it names directly"}
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    print(
        f"\n{label_name}\n  anchor       split- and dividend-adjusted close at t"
        f"\n  horizon      {horizon} trading session{'s' if horizon > 1 else ''}, counted on the"
        " market's calendar and not on the stock's own rows"
        f"\n  resolution   fixed at t+h; daily closes need no intraday tie-break"
        f"\n  overlap      {horizon - 1} session{'s' if horizon != 2 else ''} shared by"
        " consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers.get(label_name, 'the model stages, as a variant')}"
    )

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 核心要点
#
# 1. **在市场日期清单上计算预测周期，而不是在股票自身的行上计算。** 只有当某只股票在这五个日期上都有报价时，向前移动五行才等于向前五个交易日；若缺少报价，标签就会用较短的名称报告更长区间的价格变动。先统一为交易日编号，再查找窗口平仓交易日的收盘价；报价缺失时应生成空标签，而不是错误标签。
# 2. **先生成标签，再筛选股票池。** 若先进行可交易性筛选，向前移动时就会按保留下来的行计数，预测周期不再以交易日衡量，窗口也会悄然跨过已删除的行。之后再筛选会得到相同股票池，因为它只删除整行，不会改变任何保留行向前看的位置。
# 3. **为每个无标签行说明原因，并核对计数总和。** 窗口超出股票历史末尾、股票漏过一个交易日、标签跨越到另一只股票，这些情况都会在不报错的情况下发生。只统计有标签的行无法发现这三类问题；要求各项计数之和等于数据框行数的核对则可以。
# 4. **根据结果何时确定来限制诊断，而不是根据观测日期。** 留出期之前观测、但收益在留出期内结束的行仍属于留出期数据；因此可用边界必须按交易日从留出期边界向前减去预测周期。
# 5. **未来窗口重叠时，行数会夸大证据量。** 有效样本数给出夸大的幅度；单交易日标签可以验证计算：窗口互不重叠时，有效样本数必须保持不变。
# 6. **先衡量已知信号的收益，再构造特征。** 先检验假设已提出的基准信号，并采用能考虑标签窗口重叠的标准误，后续的改进才是结果，而不只是一个数值。
#
# **已知局限。** 收盘到收盘的标签不等于回测按下一交易日开盘成交的执行方式，本笔记本没有衡量二者的价差。窗口只检查两端，因此股票即使在 21 个交易日窗口中途无法交易，仍会保留该窗口的标签。基准仅包含一个基于价格历史的信号。
#
# **后续**：[`03_financial_features`](03_financial_features.ipynb) 将构造动量、波动率、流动性和价值特征，并筛选与这些标签连接的面板。
