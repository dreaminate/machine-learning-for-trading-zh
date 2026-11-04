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
# <a id="cme-futures-label-engineering"></a>
#
# # CME 期货：标签构建
#
# 本案例研究中的所有模型都用于预测此处定义的标签，因此标签一旦出错，错误不会在产生时显现，却会传递到之后的每项指标和每次回测。
# 本笔记本选定前向收益所用的价格序列，确定其起止日期，检查每个带标签的行后方是否都有一段连续的本产品交易时段，衡量这些行包含多少独立信息，
# 计算简单期限结构信号相对于该标签已有的表现，并写入后续阶段读取的两个标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 在期货面板的两种价格序列中作出选择，并说明它们分别回答什么问题
# - 用构成前向收益的两个价格来写出收益定义，再检查（而非假定）每个标签窗口是否覆盖了本产品连续的交易时段
# - 根据标签结果已知的日期而非信号观测日期进行筛选，避免诊断读到留出测试期
# - 衡量逐时段采样的标签存在多少重复信息，并把行数换算为其对应的独立观测数
# - 在考虑这种重复性的标准误下，衡量简单期限结构信号相对于标签已有的表现
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 教材对应内容、前置要求和产物
#
# 第 7 章第 7.2 节。本笔记本通过 `load_cme_futures()` 读取经展期调整的日结算面板；其覆盖范围由
# [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确定。`config/setup.yaml` 声明资产池、标签集合、预测期限，以及留出测试期的开始日期。
# 本笔记本写入 `labels/fwd_ret_5d.parquet` 和 `labels/fwd_ret_21d.parquet`。[`04_model_based_features`](04_model_based_features.ipynb) 和 [`05_evaluation`](05_evaluation.ipynb) 都会读取主要标签文件，
# 用来评估各自构建的特征；模型笔记本则通过 `utils/modeling.py` 读取两个文件。它们都以标签文件自身的时间轴而非价格序列来安排交叉验证折，
# 因此哪些行进入这些文件会决定折边界的位置。

# %%
"""CME 期货：标签构建。"""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_cme_futures
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "cme_futures"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 两个参数默认都未设置，且会在下方读取。`START_DATE` 将历史数据截到较晚的起点；`MAX_PRODUCTS` 则只保留按字母顺序排列的前若干种产品。
# 任一设置都会缩短运行时间，但代价是面板变薄：第 G 节的秩相关和第 E 节的截面离散度，都需要每个时段有足够宽的截面才有意义。

# %% tags=["parameters"]
MAX_PRODUCTS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签定义的所有内容都在 `config/setup.yaml` 中声明，并在此处绑定。若在单元格里手工填写预测期限或边界，就会重复保存一份流水线从该文件读取的值；
# 两份值只要有一份被修改，就会发生不一致。
#
# `resolve_label_horizon` 优先采用明确声明的 `labels.horizons`，缺省时回退到交叉验证缓冲区。两项设置彼此独立，因为保证各折相互独立所需的间隔，
# 不一定等于结果完成解析所需的预测期限；此处二者相同，且都按交易时段数声明。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
VARIANT_LABEL = LABEL_NAMES[1]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Dd"))
    for name in LABEL_NAMES
}
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
# 有两个交易时段有一个清算场所提供了结算文件，而另一个没有；`setup.yaml` 声明了是哪两个时段以及原因。
# 在此处将它们剔除，可以避免前向收益跨越资产池中一半产品都没有结算价的日期。
EXCLUDED_SESSIONS = [
    date.fromisoformat(str(d)) for d in setup["universe"].get("excluded_sessions", [])
]
GROUPS = setup["universe"]["product_groups"]
SECTORS = {product: sector for sector, ps in GROUPS.items() for product in ps}
REBALANCE_STEP = setup["labels"]["rebalance_step"]

print(
    f"{PRIMARY_LABEL} is the primary label - the return over the next {PRIMARY_HORIZON}"
    f" trading sessions, and what every model here is trained to predict. {VARIANT_LABEL} is"
    f" the one variant, the same return over {HORIZONS[VARIANT_LABEL]} sessions.\nBoth are"
    f" traded off the same weekly rebalancing schedule, and the longer horizon is traded"
    f" less often: the backtest advances {REBALANCE_STEP[PRIMARY_LABEL]} slot per trade on"
    f" the primary and {REBALANCE_STEP[VARIANT_LABEL]} on the variant, so the variant"
    f" rebalances a third as often.\nSessions from"
    f" {HOLDOUT_START} on are the held-out test period, and a label belongs to it as soon as"
    f" its outcome falls there, so that is the boundary every diagnostic below stops at.\n"
    f"The universe is the fixed list of {len(SECTORS)} products the file declares, in"
    f" {len(GROUPS)} sectors."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 该假设是截面的，关注每条期货曲线的形态。每种产品由一系列不同到期日的合约组成，价格水平也各不相同；**近月合约**是最接近到期、
# 也是本策略交易的合约。若近月价格高于下一个交割月，曲线向下倾斜，表示持有该产品需要付出成本——这称为 **backwardation**；
# 若近月价格低于下一个交割月，曲线向上倾斜，持仓会带来成本——这称为 **contango**。这里的假设是，在接下来的一周内，
# 处于 backwardation 的产品表现优于处于 contango 的产品；比较采用产品间排序，而非孤立评估。因此，标签是近月合约的前向价格收益，
# 使用该标签的策略在 30 种产品中做多排名靠前者、做空排名靠后者。
#
# 决策频率由 `setup.yaml` 决定：观察周五结算价，并在周一开盘时建立相应仓位。因此主要预测期限为一个交易周。另一个变体将结果期限从 5 个时段延长到 21 个，
# 检验同一曲线信号是否仍有收益；这考察的是信号能维持信息性的时间，以及交易它的成本，而不是提出第二个假设。两个期限都按相同的周度日程交易，
# 但调仓间隔不同。标签按每个交易时段采样，而非只在周五采样：行数因此增加到 5 倍，但会产生重叠；第 F 节会衡量这些行实际提供多少信息。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签构建前的准备
#
# **两种价格序列各有用途，选错正是这份数据容易犯的错误。** 每行同时包含实际成交结算价（`raw_close`）和连续展期、比率调整后的价格水平
# （`adj_close`）。前向收益必须使用回溯调整后的序列：比率回溯调整会缩放展期前的历史数据，使从一个合约换到下一个合约时不会被计为价格变动；
# 若用原始序列跨展期日计算收益，就会把近月与远月之间的基差误报为利润。即时期限结构指标——第 G 节的 carry 信号，以及
# [`03_financial_features`](03_financial_features.ipynb) 中的所有曲线特征——则使用 `raw_close`，因为对两个*已调整*合约作差，
# 衡量的是它们累计的展期历史，而非当前曲线。第 2 章的 [`06_futures_continuous`](../../02_financial_data_universe/06_futures_continuous.ipynb) 构建了回溯调整后的序列。
#
# 加载器按 `position` 为每种产品返回三份合约：0 是近月，1 和 2 是曲线上的后两个合约。这里只给近月合约打标签，因为策略交易的正是它；
# 因此在此处而非之后将其分离：`position` 是行标识的一部分，保留一个期限只会移除其他期限对应的整条序列，而非从某条序列中间删行。前向位移之前不运行资格筛选，
# 这个顺序很重要：若先从序列中间删除行，位移就会按剩余行计数，预测期限不再对应交易时段数，窗口还会在不知不觉中跨过被删掉的日期。

# %%
bars = load_cme_futures(products=sorted(SECTORS)).rename(
    {"session_date": "timestamp", "tenor": "position"}
)
bars = bars.filter(~pl.col("timestamp").is_in(EXCLUDED_SESSIONS))
if START_DATE is not None:
    bars = bars.filter(pl.col("timestamp") >= date.fromisoformat(START_DATE))
if MAX_PRODUCTS is not None:
    keep = sorted(bars["product"].unique().to_list())[:MAX_PRODUCTS]
    bars = bars.filter(pl.col("product").is_in(keep))
bars = bars.sort(["product", "position", "timestamp"]).with_columns(
    pl.col("product").replace_strict(SECTORS).alias("sector")
)
front = bars.filter(pl.col("position") == 0)

# 该值会记录在每个标签的 `inputs` 中；否则，对刷新后下载的数据重新运行，就无法与本次运行区分。
MARKET_DATA_DIGEST = value_digest(front, ["product", "position", "timestamp", "adj_close"])

print(f"{front['product'].n_unique()} products, {front.height:,} front-contract sessions")
print(f"Sessions {front['timestamp'].min()} to {front['timestamp'].max()}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# 下表列出这 30 种产品，并按交易所和策略采用的分组方式排列。标签必须能够跨板块比较：排序模型只看到一列目标值，
# 并不知道国债和一桶原油的价格变动尺度不同。第 E 节会衡量这些尺度相差多少。
#
# 表中有两点与后续内容有关。除股指板块外，其他板块的 `earliest_start` 和 `latest_start` 一致；股指中有一种产品比另外三种晚六年半加入面板，
# 因此该产品参与的每个验证折都包含更短的历史，这也是股指板块的 `fewest_sessions` 与 `most_sessions` 差距最大的原因。其他板块该差距为一到两个时段，
# 但不同板块的总体时段数相差超过 100，这是因为谷物、畜牧业和金融产品遵循的交易所假期不同。不存在可供所有产品共用的日历来计算预测期限，
# 因此下方的期限按每种产品自己的结算记录计算；第 D 节会检验这一做法是否成立。

# %%
universe = (
    front.group_by("sector", "product")
    .agg(pl.col("timestamp").min().alias("start"), pl.len().alias("sessions"))
    .group_by("sector")
    .agg(
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("start").min().alias("earliest_start"),
        pl.col("start").max().alias("latest_start"),
        pl.col("sessions").min().alias("fewest_sessions"),
        pl.col("sessions").max().alias("most_sessions"),
    )
    .sort("sector")
)
with pl.Config(tbl_rows=universe.height, tbl_width_chars=170, fmt_str_lengths=40):
    display(universe)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 标签说明仓位在哪两个价格之间开仓和平仓。两个预测期限共用以下定义：
#
# $$r^{(h)}_{p,t} = \frac{A_{p,t+h}}{A_{p,t}} - 1$$
#
# 其中 $A$ 是产品 $p$ 的近月合约经比率回溯调整的结算价，$t+h$ 表示向前数 $h$ 个**该产品的交易时段**。第 7.2 节将其称为收盘到收盘：
# 两端都是结算价，并将开仓与平仓都视为发生在各自交易时段的同一时刻。`setup.yaml` 将策略实际执行时间设为下一个周一开盘，
# 因此标签衡量的是策略试图捕捉的价格变动，而不是在不同价格成交后实际得到的收益。
#
# 分母通过保护处理，而非截断处理。结算价可能为非正数——本面板中有一份远月原油合约在 2020-04-20 的结算价低于零——若将分母截到一个很小的正数，
# 就会人为制造出巨大收益；正确处理方式应是承认该数值未定义。本笔记本打标签的近月合约从未出现非正结算价；第 D 节通过核对来证明这一点，而非直接断言。
#
# 此处先在完整时段序列上生成两个记账列，因为它们只在删除行之前才有意义：`from_end` 从每种产品的最后一个时段开始倒数，供第 D 节的边界概况使用；
# `session` 则按正向为时段编号，使第 F 节的重叠统计在过滤掉 null 尾部和留出集后仍按交易时段计数。两个列都不会写入标签 parquet 文件；文件只选择四列。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    """跨 `horizon` 个交易时段的收盘到收盘收益；若窗口跨越缺口，则为 null。"""
    base = pl.when(pl.col("adj_close") > 0).then(pl.col("adj_close"))
    holes_ahead = pl.col("_holes").shift(-horizon).over("product") - pl.col("_holes")
    return df.with_columns(
        pl.when(holes_ahead == 0)
        .then(pl.col("adj_close").shift(-horizon).over("product") / base - 1)
        .otherwise(None)
        .alias(name)
    )


# 若相邻交易时段的间隔超过长周末加交易所假期的时长，就表示产品序列中存在缺口，而非日历效应。`_holes` 对缺口累计计数，
# 因此只需比较窗口两端的计数差，就能判断窗口是否跨过缺口。
MAX_SESSION_GAP_DAYS = 5
spacing = (pl.col("timestamp") - pl.col("timestamp").shift(1).over("product")).dt.total_days()

labels_df = front.with_columns(
    (pl.len().over("product") - 1 - pl.int_range(pl.len()).over("product")).alias("from_end"),
    pl.int_range(pl.len()).over("product").alias("session"),
    (spacing > MAX_SESSION_GAP_DAYS).fill_null(False).cum_sum().over("product").alias("_holes"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)

print(f"Constructed {', '.join(LABEL_NAMES)}")
gaps = labels_df.group_by("product").agg(pl.col("_holes").max()).filter(pl.col("_holes") > 0)
print(f"{gaps['_holes'].sum()} holes above {MAX_SESSION_GAP_DAYS} days, in {gaps.height} products")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# shift 总会返回一个值；关键在于该值是否真是标签所声明的量。下列任一属性失效时都不会报错，却会留下看似合理的数值，因此每一项都用断言验证，而非只作描述。
#
# 第二个断言是完整核对，而非设定上限。每个没有标签的行都必须且只能归因于一种原因：产品序列尾部、前向窗口内部缺口，或锚点处结算价非正；
# 四类计数之和必须等于数据框行数。若标签跨越产品边界，或短期限标签被长期限标签的 null 集合掩盖，这一等式就会被破坏。
#
# 第三个断言限制了一个窗口可以覆盖的日历跨度，这让缺口规则可被证伪，而不只是定义：按每周 5 个交易日换算，$h$ 个交易时段约跨越 $7h/5$ 个日历日；
# 再为交易所假期留出一周余量。该规则只在一次事件中触发：2012 年 2 月，三种畜牧业产品曾中断 10 天；若没有此规则，
# 该处的月度标签会跨越比任何假期规律都更长的天数。

# %%
for label_name, horizon in HORIZONS.items():
    checked = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("product") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = pl.col("from_end") < horizon
    holed = pl.col("_holes").shift(-horizon).over("product") != pl.col("_holes")
    unpriced = ~tail & ~holed & (pl.col("adj_close") <= 0)
    causes = {"tail": tail, "hole in window": ~tail & holed, "no anchor price": unpriced}
    # 1. 不完整的前向窗口必须为 null，不能填入数值。
    assert checked.filter(tail)[label_name].null_count() == checked.filter(tail).height

    # 2. 带标签的行数加上三种原因对应的行数，必须恰好覆盖所有行，且每行只能归入一种原因。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    labelled = checked.drop_nulls(label_name)
    assert labelled.height + sum(counts.values()) == checked.height, (label_name, counts)

    # 3. 带标签的窗口所跨日历天数，不得超过单靠假期所能解释的范围。
    tolerance = math.ceil(horizon * 7 / 5) + 7
    assert labelled.filter(pl.col("_span") > tolerance).height == 0, label_name

    # 4. 离散标签不得由 null 收益推导——本笔记本只写入连续型标签，因此按数据类型此项自然满足。
    assert labels_df.schema[label_name] == pl.Float64, label_name

    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    print(
        f"{label_name}: {labelled.height:,} labelled, spans up to {labelled['_span'].max()}d "
        f"against a {tolerance}d tolerance; unlabelled {unlabelled}"
    )

# %% [markdown]
# 四个断言都将每种产品的结算记录视为其交易日历。面板记录的是结算价而非开市时段，因此这只是一个推断，值得用数据检验：
# 若产品在某日有交易但文件中没有该日数据，跨过此日的每个窗口都会比预测期限多覆盖一个交易时段。
#
# 面板本身提供了证据。若一个板块中的某种产品在某日有结算价，就表示该板块市场开市；同一板块另一产品当日无数据，便说明它缺少结算记录，
# 而非因假期休市。统计这些日期以及跨过它们的带标签窗口，就能限定预测期限可能偏离多少；若数量大到足以影响结论，就必须重建面板后才能信任标签。
# 整个板块共同休市时，此检验无法发现；上方的日历跨度断言可以捕捉持续较长的休市。

# %%
grid = front.select("timestamp").unique().sort("timestamp").with_row_index("_grid")
marks = (
    front.group_by("product", "sector")
    .agg(pl.col("timestamp").min().alias("_from"), pl.col("timestamp").max().alias("_to"))
    .join(front.select("sector", "timestamp").unique(), on="sector")
    .filter(pl.col("timestamp").is_between(pl.col("_from"), pl.col("_to")))
    .join(front.select("product", "timestamp"), on=["product", "timestamp"], how="anti")
    .join(grid, on="timestamp")
    .select("product", pl.col("_grid").alias("_absent"))
)
positioned = labels_df.join(grid, on="timestamp").sort("product", "timestamp")

print(
    f"{marks.height} product-sessions have no settlement on a date another product in the "
    f"same sector settled, over {front.height:,} rows"
)
for label_name, horizon in HORIZONS.items():
    spanning = (
        positioned.with_columns(pl.col("_grid").shift(-horizon).over("product").alias("_end"))
        .drop_nulls(label_name)
        .join(marks, on="product")
        .filter(pl.col("_absent").is_between(pl.col("_grid") + 1, pl.col("_end")))
        .select("product", "timestamp")
        .unique()
    )
    print(f"  {label_name}: {spanning.height} labelled windows run across one of them")

# %% [markdown]
# 下方位置 0 表示每种产品的最后一个时段，位置 1 是前一个时段，依此向前倒数。在最后恰好 `horizon` 个位置，带标签产品的比例必须为零；
# 在更早的位置则必须为一。此处可以一眼看到两种有效行计数看似正常、实际却失败的情况：尾部被虚构值填充而非置空，使图形左端不再贴着零；
# 以及短期限标签被更长期限标签的 null 集合掩盖，使短标签的断崖被推到更长的期限。图只读取标签是否为 null，从不读取标签值，因此会在整个面板上绘制，
# 而非仅绘制开发期。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(name).is_not_null().mean().alias(name) for name in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(
    LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), ("o-", "s--"), strict=True
):
    tag = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", ms=3, c=colour, label=tag)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Sessions from the end of each product's series")
ax.set_ylabel("Share of products with a non-null label")
ax.set_ylim(-0.05, 1.08)
add_message_title(
    ax,
    "Each label nulls exactly its own horizon of trailing sessions",
    subtitle="Dotted lines mark each label's horizon; all thirty products, whole panel",
)
ax.legend(loc="center left", frameon=False)
show_with_alt(fig, "Non-null label rate by position from the end of each product's series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 标签分布与基准发生率
#
# 标签的尺度如何？在不同产品和不同市场状态下，它表达的含义是否相同？从这里到第 G 节，所有测量都基于**开发窗口**：留出测试期之前的交易时段，
# 且只使用在测试期开始时已经解析完标签的时段。第二个条件很容易处理错。若按行的观测日期筛选，就会保留 2023 年末观测到、
# 但五或二十一个交易时段后的结果落在 2024 年的行；这样诊断实际上读取了留出期价格，却看起来像是没有读取。此处依据 `_label_end` 筛选，
# 即标签自身窗口结束的日期，也就是该产品内观测日期向后移动相应标签期限后的日期。
#
# 标签文件本身保留所有行，包括留出集行；受限的是本笔记本可以查看的内容，而非后续阶段收到的数据。

# %%
dev = {
    name: labels_df.with_columns(
        pl.col("timestamp").shift(-horizon).over("product").alias("_label_end")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for label_name, frame in dev.items():
    print(
        f"{label_name}: {frame.height:,} development rows, last one observed "
        f"{frame['timestamp'].max()} and resolved {frame['_label_end'].max()}"
    )

# %% [markdown]
# 两种标签绘制在同一坐标轴上，使用相同分箱，计数轴为对数刻度。期限越长，收益分布必然越宽；真正值得考察的是宽度如何增加：
# 仅看两个分布的宽度，无法判断月度标签是均匀扩展主体部分，还是把额外概率质量堆到尾部；而尾部决定少数几个极端样本会把平方误差模型拉偏多少。
# 坐标轴以零为中心，范围窄于两种标签各自的取值范围，因此超出范围的行会在下方计数而非绘出；对数计数轴则让尾部分箱在中心含有一万行时仍清晰可读。

# %%
bins = np.linspace(-0.20, 0.20, 81)
styles = {
    VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.6, zorder=1),
    PRIMARY_LABEL: dict(color=COLORS["blue"], histtype="step", lw=2, zorder=2),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in (VARIANT_LABEL, PRIMARY_LABEL):
    series = dev[name][name]
    tag = f"{name}, std {series.std():.3f}, kurtosis {series.kurtosis():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=tag, **styles[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Forward return on the adjusted front contract")
ax.set_ylabel("Rows per bin, log scale")
add_message_title(
    ax,
    "The monthly label moves mass out of the centre into both tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="lower center", frameon=False)
show_with_alt(fig, "Histograms of both labels on identical bins and a log count axis.")

std = {name: dev[name][name].std() for name in LABEL_NAMES}
for name in LABEL_NAMES:
    outside = dev[name].filter(pl.col(name).abs() > bins[-1]).height
    print(
        f"{name}: std {std[name]:.5f}, kurtosis {dev[name][name].kurtosis():.2f}, "
        f"{outside:,} rows beyond the axis"
    )
root_h = math.sqrt(HORIZONS[VARIANT_LABEL] / PRIMARY_HORIZON)
ratio = std[VARIANT_LABEL] / std[PRIMARY_LABEL]
print(f"width ratio {ratio:.2f} against {root_h:.2f} under square-root-of-horizon scaling")

# %% [markdown]
# 第 7.2 节要求跟踪基准发生率随时间的变化。对于跨截面排序的连续型标签，需要保持稳定的是模型据以排序的截面离散度：
# 若它不稳定，相同的秩相关就对应不同幅度的收益。因此，先在每个交易时段内跨产品衡量离散度，再按年对这些日度离散度取平均，
# 从而排除整个面板从一个时段到下一个时段的整体变动——排序模型看不到这一量。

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
ax.set_ylabel("Cross-product std, mean over sessions")
add_message_title(
    ax,
    "Cross-product dispersion nearly doubles from quietest year to loudest",
    subtitle=f"Daily spread across products in {PRIMARY_LABEL}, averaged over each year",
)
ax.legend(loc="upper left", frameon=False)
show_with_alt(fig, "Annual mean of the daily cross-product dispersion of the primary label.")

print(
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} against "
    f"{low['dispersion']:.1%} in {low['year']:.0f}, a ratio of "
    f"{peak['dispersion'] / low['dispersion']:.2f}; median year {median_dispersion:.1%}"
)

# %% [markdown]
# 在每个板块内部衡量同一离散度，也说明为什么不能将所有产品合并到单一尺度后拟合。能源和美国国债使用同一标签列，但该列在两个板块中的取值宽度不可比；
# 因此，在合并面板上拟合的平方误差模型会把大部分容量用在波动幅度更大的板块上，并把国债中的大幅变动视为噪声。这正是要在产品间进行排序——
# 策略也正是据此交易——以及采用 `03_financial_features` 所用板块内归一化的理由。

# %%
sector_std = (
    dev[PRIMARY_LABEL]
    .group_by("sector")
    .agg(pl.col(PRIMARY_LABEL).std().alias("std"))
    .with_columns(pl.col("sector").str.replace_all("_", " ").str.to_titlecase().alias("label"))
    .sort("std")
)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.barh(sector_std["label"], sector_std["std"], color=COLORS["blue"], height=0.65)
ax.set_xlabel(f"Standard deviation of {PRIMARY_LABEL}, development window")
add_message_title(
    ax,
    "One shared target is far wider in energy than in treasuries",
    subtitle="Standard deviation of the label within each sector, development window",
)
show_with_alt(fig, "Standard deviation of the primary label by product sector.")

narrow, wide = sector_std.row(0, named=True), sector_std.row(-1, named=True)
print(
    f"on one shared label the standard deviation runs from {narrow['std']:.6f} in "
    f"{narrow['sector']} to {wide['std']:.6f} in {wide['sector']}, a factor of "
    f"{wide['std'] / narrow['std']:.1f}"
)

# %% [markdown] tags=["results"]
# 在开发窗口中，周频标签的标准差为 0.03138，月频标签为 0.06407，比值为 2.04，与平方根期限缩放推算的 2.05 接近。
# 同一目标列体现出两种尺度差异：跨产品的日度离散度在 2020 年达到 3.9%，而中位年份为 2.7%；板块内部的周频标签标准差从国债的 0.008213
# 到能源的 0.055872 不等，最宽板块是最窄板块的 6.8 倍。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 每个交易时段都会生成一个标签，但五时段收益覆盖五个时段，因此今天和明天的标签共享其中四个日度变动。输入重叠的行并非相互独立的证据；
# 若统计量将它们视为独立样本，就会低估自身的不确定性。下方两项度量用于衡量这种重叠程度。
#
# 第一项是标签与其自身滞后值之间的自相关。若相邻两行之间唯一的联系是窗口重叠部分，那么相关性应呈线性下降，
# 并在不再共享数据的滞后处——即标签自身的预测期限——降至零。此滞后之后仍存在的相关性，表示产品收益确实具有自预测性，是另一种现象。
#
# 第二项将行数换算为独立观测数。第 7.2 节按每行前向窗口中未被任何其他标签窗口覆盖的比例加权，即其平均唯一性，再将权重求和。
# 每个交易时段都生成一个五时段标签，因此它与两侧相邻标签各共享五个变动中的四个；每行权重趋近于五分之一，总和也趋近于总行数的五分之一。
# `effective_sample_size` 按产品分别计算，因为只有同一产品的窗口才会相互重叠。
#
# 两项度量都基于 `session` 计算；它按完整序列为每种产品的结算时段依次编号，而不是按进入开发窗口的行在筛选后的位置编号。
# 开发窗口会缺少被缺口规则置空的行，以及末尾完全没有前向窗口的行；若按剩余行的位置计数，就会把缺口两侧的行误认为相邻，
# 从而配对实际上没有共享数据的窗口。
#
# 这两个数值都不决定**清除间隔**：它是训练折与其后的验证折之间丢弃的一段交易时段，确保模型评分窗口内不会出现训练行对应的已实现结果。
# 按构造，该间隔等于标签的预测期限。这两项度量说明的是剩余训练行实际包含多少证据。

# %%
max_lag = HORIZONS[VARIANT_LABEL] + 4
acf = {
    name: panel_autocorrelation(
        dev[name], name, max_lag=max_lag, bar_col="session", entity_col="product"
    )
    for name in LABEL_NAMES
}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, max_lag + 1)
for name, colour in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, c=colour, lw=1.8, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in trading sessions")
ax.set_ylabel("Panel autocorrelation")
add_message_title(
    ax,
    "The overlap in each label decays to zero at its own horizon",
    subtitle="Dotted lines mark each horizon, the lag beyond which no window is shared",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of both labels against lag in trading sessions.")

for label_name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(
        dev[label_name], horizon=horizon, bar_col="session", entity_col="product"
    )
    print(
        f"{label_name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f} against "
        f"{1 / horizon:.4f} for windows overlapping this fully; autocorrelation "
        f"{acf[label_name][0]:.3f} at lag one, {acf[label_name][horizon - 1]:.3f} at its horizon"
    )

# %% [markdown] tags=["results"]
# 周频标签在开发窗口有 97,921 行，对应 19,611 个有效观测；比值为 0.2003，而完全重叠的五时段窗口对应 0.2000。月频标签有 97,393 行，
# 对应 4,669 个有效观测，比值为 0.0479，而参考值为 0.0476。两者都略高于参考值，因为每种产品的序列各有两端：端部窗口重叠的邻居比内部窗口少，
# 而参考值假设每个窗口都完整。周频标签的自相关从滞后 1 时的 0.797 降到滞后 5 时的 −0.004；月频标签则从滞后 1 时的 0.950 降到滞后 21 时的 −0.013——
# 两者都沿直线在自身预测期限处降至零，之后不再有相关性。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基线门槛
#
# 在构建任何特征之前，先用一个信号对照主要标签进行度量，为之后的改进提供基准。该信号就是第 A 节假设中提到的 **carry**：
# 近月合约相对于下一个交割月的价格差，占近月价格的比例：
#
# $$c_{p,t} = \frac{F^{(0)}_{p,t} - F^{(1)}_{p,t}}{F^{(0)}_{p,t}}$$
#
# 上标表示 `position`，因此 $F^{(0)}$ 是近月合约，$F^{(1)}$ 是下一个交割月；两者都使用**原始**结算价，因为对两个回溯调整后的序列作差，
# 衡量的是累计展期历史，而非当前曲线。该指标在 backwardation 时为正，在 contango 时为负。
# [`03_financial_features`](03_financial_features.ipynb) 会构建相同的价差，并将其作为 `carry_pct` 特征，尺度为原来的 12 倍。
# 乘以正数常量不会改变任何时段内的排序，因此不会影响下方分数；但两个笔记本打印的数值量级不同。
#
# 该分数是**信息系数**：每个交易时段内，计算信号与标签在有报价产品间的秩相关，再对所有时段取平均。策略本身就是在每个时段内排序，
# 因此这种评分方式衡量的是排序模型需要回答的问题。只有某个时段有报价的产品数达到通常产品数的一半时，才对该时段评分——使用比例而非固定数量，
# 可让规则适用于不同规模的资产池；低于该门槛的时段不计入平均值。
#
# 该平均值的标准误经过 HAC 调整，即采用异方差与自相关稳健的 Newey-West 估计量；当相邻观测包含相同信息时，它会扩大误差区间。
# 第 F 节测量的重叠现象正是这里需要调整的原因。五时段标签的连续五个交易时段，大体上是同一周收益被观察了五次；
# 普通标准误却把它们视为五次独立观测。下方同时打印两种统计量，使调整幅度一目了然。

# %%
second = bars.filter(pl.col("position") == 1).select(
    ["product", "timestamp", pl.col("raw_close").alias("_next_close")]
)
baseline = (
    dev[PRIMARY_LABEL]
    .join(second, on=["product", "timestamp"], how="inner")
    .with_columns(
        pl.when(pl.col("raw_close") > 0)
        .then((pl.col("raw_close") - pl.col("_next_close")) / pl.col("raw_close"))
        .alias("carry")
    )
    .drop_nulls("carry")
)
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="carry",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="product",
    min_obs=min_obs,
).sort("timestamp")  # HAC 自协方差按其他顺序计算将失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

print(
    f"Carry against {PRIMARY_LABEL} on {baseline.height:,} of the "
    f"{dev[PRIMARY_LABEL].height:,} development rows; the rest have no second contract quoted"
    f"\n  {stats['n_periods']:,} of {ic.height:,} sessions scored, the others below the "
    f"{min_obs}-product floor; mean IC {stats['mean_ic']:.4f}"
    f"\n  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# carry 对周频标签的平均信息系数为 0.0069，与 backwardation 假设一致；在 3,350 个开发期交易时段中，有 3,337 个时段至少有 14 种产品报价。
# 按普通标准误计算，t 统计量为 1.61；Newey-West 规则在此选取 8 个滞后阶数，高于单由预测期限要求的 4 阶；HAC 统计量为 0.87，p 值为 0.387。
# 因此，任何特征需要超越的基线是平均 IC 0.0069，而现有证据无法将其与零区分开来。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 每个标签都写入独立的 parquet 文件，并在旁边写一个小型 JSON 文件，称为 **digest sidecar**。它的作用是让存储产物无需打开 parquet
# 就能回答“这是否与上次的数据相同”，并说明数据来源。文件中会记录数值哈希（值有任何变化都会改变，但仅仅重排行不会）、行数、
# 用于标识行的列、写入该文件的笔记本，以及 `inputs` 下构建标签所用价格数据的哈希。最后一个字段可区分基于同一下载重新运行，
# 与基于刷新后的下载重新运行；否则两者无法从记录中看出差异。
#
# 行由日期、产品和 `position` 标识。两个文件中的 `position` 都恒为 0，但仍保留在键中，因为它能说明标签对应近月合约，而非远月合约。

# %%
for label_name in LABEL_NAMES:
    keys = ["timestamp", "product", "position"]
    record = write_artifact(
        labels_df.select([*keys, label_name]).drop_nulls(),
        LABELS_DIR / f"{label_name}.parquet",
        keys=keys,
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{label_name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 这是第 7.2 节要求的标签定义收尾记录，每个标签一行，取自上方计算结果，而非手工填写。`consumed by` 列记录标签的下游去向：
# `04_model_based_features` 和 `05_evaluation` 都会用主要标签评估其构建的特征；模型笔记本则通过 `utils/modeling.py` 读取两个标签文件，
# 每个标签对应一次训练运行。

# %%
readers = {
    PRIMARY_LABEL: "04_model_based_features.py and 05_evaluation.py, then the model notebooks",
    VARIANT_LABEL: "the model notebooks through utils/modeling.py, as the second label",
}
print("\nLabel audit record")
for label_name, horizon in HORIZONS.items():
    frame = dev[label_name]
    print(
        f"\n{label_name}\n  anchor       ratio-adjusted front-contract settlement at t"
        f"\n  horizon      {horizon} trading sessions on the product's own calendar"
        f"\n  resolution   fixed at t+h; daily settlements need no intraday tie-break"
        f"\n  overlap      {horizon - 1} sessions shared by consecutive rows"
        f"\n  base rate    mean {frame[label_name].mean():+.5f}, std {frame[label_name].std():.5f}"
        f"\n  consumed by  {readers[label_name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，又缺少什么
#
# 对本阶段刚写入的文件有两个问题，而其中的行只回答了一个。第一个问题是各列包含什么：null 值、恰好为零的比例、极端值离主体有多远、是否有常量列。
# 跨过某个阈值只意味着需要解释，本身并不能得出结论。
#
# 第二个问题是覆盖率，它需要一个独立于标签本身的分母。**基准集合是 `front`**——即每种产品的近月合约实际有结算价的所有时段，
# 也是理论上可以计算前向收益的时段集合。将一个标签与另一个比较，会掩盖两者同时缺失的时段；将标签与结算面板比较则不会掩盖这些时段。
#
# 单独一个百分比不能说明问题，因此每个标签都先声明在哪些位置应当缺失，再打印数值。产品历史末尾的 `horizon` 个结算时段没有可用标签，
# 因为解析该标签所需的价格已超出样本末尾。计数按 `(product, position)` 进行，而不是按产品进行，因为行标识包含这两项；否则会将两段序列合并为一段。
# 最后要核查的是剩余缺失：合约自身历史范围内，无法由预测期限解释的缺失键。

# %%
LABEL_KEY = ["product", "position", "timestamp"]
expected_keys = front.select(LABEL_KEY).unique()
print(
    f"settlement panel: {expected_keys.height:,} (product, position, session) keys across "
    f"{expected_keys['product'].n_unique()} products and "
    f"{expected_keys['timestamp'].n_unique()} sessions\n"
)
for label_name in LABEL_NAMES:
    written = labels_df.select([*LABEL_KEY, label_name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=label_name,
            key_columns=LABEL_KEY,
            expected=expected_keys,
            keys=LABEL_KEY,
            entity=["product", "position"],
            session="timestamp",
            expected_missing={
                "trailing": (
                    HORIZONS[label_name],
                    f"{HORIZONS[label_name]}-settlement forward window past the end of the sample",
                )
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 核验结论
#
# **两个标签均已完整生成，缺失量恰好等于预测期限。** 结算面板包含 30 种产品、3,872 个时段的近月合约键，共 113,476 个。`fwd_ret_5d` 覆盖率达到 99.85%，
# `fwd_ret_21d` 达到 99.39%；30 种产品在样本末尾都恰好缺少各自预测期限对应的行数——短周期合计 150 个键，长周期合计 630 个键；没有任何产品缺失得更多。
# 输出中没有结算面板不存在的记录。
#
# **五个结算时段的预测期限下有 15 个残余键，二十一个结算时段下有 63 个；两种期限涉及的是同三种产品。** 这些键位于产品自身的样本范围内，
# 每种产品缺失的行数都恰好等于一个预测期限：短周期为 5 个结算时段，长周期为 21 个。当前向窗口跨过产品结算时段的断档时，就会出现这种情况——
# 窗口不完整，因此不生成标签，也不跨越缺口计算。涉及 30 种产品中的 3 种，在长周期下占面板的 0.06%，因此不会改变任何折或排序；仍将其列出，
# 因为不报告的残余缺失，就无法留意它是否在增加。
#
# **两个标签都没有任何列越过分布阈值。** 两者都不是常量列，也不含非有限值，且都没有在零点集中。期货前向收益几乎不会恰好为零，
# 并且具有厚尾；这里没有对数据进行缩尾处理。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在期货面板中，动笔前先决定哪种价格序列能回答哪个问题。** 收益必须基于展期调整序列，否则一次展期就会被记作利润；曲线指标必须基于原始序列，
#    否则测到的就是累计展期历史。两种序列看起来可以互换，实际上并不能。
# 2. **要核算每一行为什么没有标签，而不是只统计有标签的行。** 序列末端的不完整窗口、窗口内部的断档，以及从一个产品末尾延伸到下一个产品的窗口，
#    都可能悄然产生看似合理的数值而不触发任何异常；只有核对各类行数之和确实等于整个数据框的总行数，才能发现这些问题。
# 3. **判断诊断可以使用哪些数据，要依据结果已知的日期，而不是信号被观察到的日期。** 在测试期之前观察到、但结果在测试期内才确定的行属于测试期；
#    因此，可用边界应从测试边界向前扣除一个预测期限，并按每种产品自身的时段计数。
# 4. **前向窗口重叠时，行数会夸大证据量。** 有效样本数说明夸大了多少；它不决定各折之间的清除间隔，前向窗口才决定该间隔。
# 5. **拟合前要确认同一个目标列在各处含义一致。** 这个标签在不同板块间的分布跨度达到七倍，因此应在产品之间排序，而不是对合并后的尺度做回归。
#
# **已知局限。** 收盘到收盘收益不同于回测在周一开盘时成交的收益，这里没有衡量两者的差距。资产池采用固定的 30 种产品列表，
# 而非按时点应用流动性筛选。窗口完整性检查以各产品自身的结算记录代替其交易日历；第 D 节对这一做法给出了边界，但无法确认：
# 如果某次缺失是整个产品板块共同经历的，那么除非持续时间超过日历跨度断言所容许的范围，否则就无法将其与假期区分开来。基线只有一个信号，
# 仅由最近的两个合约构造。
#
# **下一步**：[`03_financial_features`](03_financial_features.ipynb) 将基于同一结算面板构建 carry、动量、季节性和复合特征；
# [`05_evaluation`](05_evaluation.ipynb) 则会首次将这些特征与本文件写入的主要标签结合起来。
