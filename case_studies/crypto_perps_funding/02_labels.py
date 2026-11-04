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
# <a id="crypto-perpetuals-label-engineering"></a>
#
# # 加密货币永续合约：标签工程
#
# 本案例研究中的每个模型都使用此处定义的标签进行训练，因此标签中的错误在产生时不会显现，却会传递到之后的每个指标和回测中。本 notebook 会固定执行约定，验证每个有标签的行都具有完整的前向窗口，衡量这些行包含多少独立信息，确定最简单的信号相对于标签已有怎样的表现，并写入本案例研究其余部分用于训练的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 将数据提供方以 bar 开盘时间标记的时间戳，移到该 bar 实际已知的时点，并从这个边界定义前向收益
# - 在计算收益所依据的价格序列上测量前向窗口，避免预测变量中的数据缺口决定标签是否存在
# - 通过断言而非描述，确认每个有标签的行在单个 symbol 内都有无缺口的窗口，并说明所有无标签行的原因
# - 只对留出期开始时结果已经确定的行计算诊断指标；这与留出期之前观测到的行并不相同
# - 通过衰减曲线和有效行数两种方式，衡量有重叠的前向窗口包含多少独立信息
# - 在能够处理相邻测量值依赖性的标准误下，衡量已声明的最简单信号相对于标签的表现
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中参考、前置条件与产物
#
# 第 7 章第 7.2 节。通过 `load_crypto_perps()` 读取 Binance 每八小时的永续合约 bar；其覆盖范围由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确定。还会读取 `config/setup.yaml`，其中声明标签集合、预测期和留出边界。写入 `labels/fwd_ret_8h.parquet`、`labels/fwd_ret_24h.parquet`、`labels/fwd_dir_8h.parquet` 和 `labels/fwd_dir_8h_3c.parquet`。
#
# `04_model_based_features.py` 直接读取主标签文件；`05_evaluation.py` 和建模 notebook 通过 `utils/modeling.py::load_modeling_dataset` 读取。所有这些 notebook 使用的滚动前推折，都由 `case_studies/utils/cv_window.py` 根据同一文件的时间线生成。

# %%
"""加密货币永续合约资金费率：标签工程。"""

from datetime import UTC, datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.feature_engineering import rolling_zscore
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_crypto_perps
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "crypto_perps_funding"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 这两个参数默认都不设置，下方代码会读取二者。`START_DATE` 将历史截短为从较晚日期开始；`MAX_SYMBOLS` 只保留按字母顺序排列的前几个 symbol。任一参数都会缩短运行时间，但也会使第 G 节秩相关诊断的横截面变窄。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签定义所需的全部内容都声明在 `config/setup.yaml` 中，并在此绑定到变量。在单元中手工输入预测期或边界，就等于复制一份流水线其他部分从该文件读取的值；任一处首次修改时，两份值就可能不一致。
#
# `resolve_label_horizon` 优先使用显式声明的 `labels.horizons`，若没有则回退到交叉验证缓冲区。这两个字段分开设置，因为保持各折相互独立所需的间隔，不一定等于结果确定所需的预测期；本例中二者相同，且均以小时声明。除以 bar 的时长后，每个值都会变成结算周期数，这也是移位操作所计数的单位。在此网格上，一天包含三个结算周期；第 G 节的两个平滑窗口也按天计数，原因相同：若交易所改变结算频率，这种表达仍然适用。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
BAR_HOURS = setup["features"]["bar_hours"]
PER_DAY = 24 // BAR_HOURS

PRIMARY_LABEL = setup["labels"]["primary"]
VARIANT_LABEL = setup["labels"]["variants"][0]
RETURN_LABELS = [PRIMARY_LABEL, VARIANT_LABEL]
BINARY_LABEL, THREE_CLASS_LABEL = setup["labels"]["variants"][1:]
ALL_LABELS = [*RETURN_LABELS, BINARY_LABEL, THREE_CLASS_LABEL]
HORIZONS = {
    name: int(resolve_label_horizon(CASE_STUDY_ID, name, setup).rstrip("Hh")) // BAR_HOURS
    for name in RETURN_LABELS
}
window = setup["evaluation"]
HOLDOUT_START = datetime.fromisoformat(window["holdout_start"]).replace(tzinfo=UTC)
WINDOW_END = datetime.fromisoformat(window["holdout_end"]).replace(tzinfo=UTC) + timedelta(days=1)

for name, horizon in HORIZONS.items():
    print(
        f"{name}: the return over {horizon} settlement period(s) of {BAR_HOURS} hours each, so "
        f"{horizon * BAR_HOURS} hours of price must follow a row before it can carry this label."
    )
print(
    f"{BINARY_LABEL} and {THREE_CLASS_LABEL} discretise {PRIMARY_LABEL}, the primary label a "
    f"stage trains on unless it names another, so all three resolve at the same time."
)
print(
    f"The holdout runs from {HOLDOUT_START.date()}; a row enters a diagnostic here only where its "
    f"own forward window closes before that date."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 永续期货是一种没有到期日的衍生品合约。它的价格不会像有交割日的合约那样因到期而被拉回现货价格，因此交易所改为要求一方按固定间隔向另一方支付费用：每八小时，持有拥挤一侧合约的人向另一侧持仓者付款。这笔支付称为资金费率，其大小跟随*溢价指数*变化；溢价指数表示永续合约交易价格与标的资产交易价格之间的差距。
#
# 研究假设是，溢价衡量市场拥挤程度，并会均值回归。当溢价指数远高于近期水平时，多头正在为持有该合约付费；预期永续合约价格相对于投资范围中的其他合约会走弱。因此，标签定义为永续合约本身的前向价格收益，并在不同 symbol 之间排序，而非单独评判。
#
# 决策频率由市场自身的结算节奏决定。Binance 每八小时结算一次资金费率，溢价指数也按这一网格发布，策略可以在每次结算时执行决策，因此主预测期固定为一个周期。另一个标签考察同一关系在三个周期后是否仍有收益。这是在问拥挤状态需要多久才会消退、策略需要多频繁交易，而非提出第二个研究假设。
#
# 需要明确的是，标签并不是资金费率支付。溢价指数可以预测资金费率，但二者并不相同，因为实际费率还包含利息部分，并受到交易所设定的上下限约束。赚取资金费率的策略需要基于资金费率序列另行构建，本标签无法衡量这种策略。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签构建前的准备
#
# 一个序列就包含标签所需的全部数据。`load_crypto_perps` 返回每八小时的永续合约 bar，并在同一结算网格上附带已发布的溢价指数，因此计算收益所需的价格和第 G 节排序所用的预测变量，都是同一数据框中的列。`03_financial_features` 也通过这一调用构建所有特征。
#
# 前向窗口只有在时间戳含义符合标签假设的序列上才有意义。Binance 为每行标记的是 bar **开盘**时间，因此标记为午夜的行，记录的是八小时后才会知道的收盘价和溢价指数。因此，在执行任何移位或筛选之前，先把时间序列向前移动一个 bar 的时长；转换后得到的 `timestamp` 就是完整 bar 的收盘价和溢价指数同时可用的边界。若按数据提供方的原始时钟构建标签，就会把预测变量与已经发生过的收益配在一起。
#
# 移位前不执行资格筛选，这一顺序很重要：先删除行会使移位按剩余行数计数，预测期就不再以结算周期衡量，窗口还会在不知情的情况下跨过被删掉的数据。相同的理由也决定了窗口应在哪个序列上测量。本标签是永续合约的前向收益，因此窗口是否完整取决于永续合约自身的 bar。若在已连接溢价指数的数据框上测量，某次结算缺失的指数就会使原本两端价格都存在的标签变为空值——有些合约交易时点没有指数数据，因此两者的行集合并不相同。
#
# 投资范围是固定的 19 个 symbol 研究面板，而非根据时点流动性排序得到的范围；`01_feasibility_analysis` 已记录这一选择偏差，本 notebook 也继承了它。

# %% [markdown]
# 结算网格通过断言确认，而非直接假定。下方标签通过比较移位后的时间戳与 `t` 加上预测期来构建，因此网格外的时间戳会把本来定义明确的标签置空。还会检查重复键，因为重复键会使行数增加，并导致后续每次移位都在错误的两根 bar 之间计算。第三项断言使第 D 节可以仅根据窗口解释无标签行：交易所发布的 bar 总是带有收盘价，因此不会有行因自身时间戳缺少价格而无标签。

# %%
available_at = (pl.col("timestamp") + pl.duration(hours=BAR_HOURS)).alias("timestamp")
bars = (
    load_crypto_perps(frequency=f"{BAR_HOURS}h", start_date=START_DATE)
    .with_columns(available_at)
    .filter(pl.col("timestamp") < WINDOW_END)
    .sort(["symbol", "timestamp"])
)
if MAX_SYMBOLS is not None:
    bars = bars.filter(pl.col("symbol").is_in(sorted(bars["symbol"].unique())[:MAX_SYMBOLS]))

stamps = bars["timestamp"].dt.hour().unique().sort().to_list()
assert stamps == list(range(0, 24, BAR_HOURS)), f"off-grid stamps {stamps}"
assert bars.select(["timestamp", "symbol"]).is_duplicated().sum() == 0, "repeated key"
assert bars["close"].null_count() == 0, "a published bar with no close"

MARKET_DATA_DIGEST = value_digest(bars, ["symbol", "timestamp", "close"])

print(
    f"{bars['symbol'].n_unique()} symbols, {bars.height:,} bars on the availability clock, "
    f"{bars['timestamp'].min()} to {bars['timestamp'].max()}"
)
no_premium = bars["premium_index_close"].null_count()
print(f"Bars that quote a price with no premium index published alongside them: {no_premium}")
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构建
#
# 两种预测期都采用同一执行约定，只定义一次：
#
# $$r^{(h)}_{i,t} = \frac{C_{i,t+h}}{C_{i,t}} - 1$$
#
# 其中，$C$ 是下标所示时点已完成 bar 的永续合约收盘价；对 symbol $i$ 而言，$t+h$ 表示向后 $h$ 个结算周期。此处采用第 7.2 章的收盘价到收盘价约定，窗口两端都是市场实际报出的价格。由于结算网格是精确的，终点必须落在 `t` 加上预测期的位置；若下一条时间戳不满足这一条件，该行就保持为空值，不跨越缺口生成标签。
#
# 同样的网格精度也使 `slot` 有明确定义：上方断言已确认所有时间戳都位于网格上，因此从某个 symbol 首个 bar 开始经过的小时数可以被周期整除。这样，`slot` 表示该行所在的结算时点，而非幸存数据行中的位置。第 F 节按它统计窗口重叠，第 D 节据此统计缺失的结算时点。`slot` 和 `from_end` 是工作列；标签文件只保留时间戳、symbol 和标签。
#
# 上方记录的数据摘要会成为每个标签 `inputs` 项的值。它覆盖键列和该公式读取的唯一价格列，因此可以区分基于更新后下载数据的重跑与基于同一数据的重跑。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    """计算跨越 `horizon` 个结算周期的收盘价到收盘价收益；若网格有缺口则返回空值。"""
    span = pl.col("timestamp") + pl.duration(hours=BAR_HOURS * horizon)
    return df.with_columns(
        pl.col("timestamp").shift(-horizon).over("symbol").alias("_label_end"),
        pl.col("close").shift(-horizon).over("symbol").alias("_close_end"),
    ).with_columns(
        pl.when(pl.col("_label_end") == span)
        .then(pl.col("_close_end") / pl.col("close") - 1)
        .otherwise(None)
        .alias(name)
    )


from_end = pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")
elapsed = pl.col("timestamp") - pl.col("timestamp").min().over("symbol")
slot = (elapsed.dt.total_hours() // BAR_HOURS).cast(pl.Int64)
labels_df = bars.with_columns(from_end.alias("from_end"), slot.alias("slot"))
for name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, name).drop(["_label_end", "_close_end"])
labels_df = labels_df.with_columns(
    pl.col("timestamp").shift(-HORIZONS[PRIMARY_LABEL]).over("symbol").alias("_label_end")
)

# %% [markdown]
# 两个方向标签是对同一个收益进行离散化得到的。Polars 比较运算会传播空值，因此将 `ret > 0` 转为整数会使无标签行仍保持无标签。`when(ret > 0).then(1).otherwise(0)` 则不同：空值谓词不为真，因此会进入 `otherwise` 分支，完全没有前向窗口的行就会被伪造为“下跌”类别。
#
# 三分类标签按开发样本的三分位数切分。将两个固定阈值应用于所有行，会使整个样本中的类别按构造保持均衡，因此这种均衡不是有关标签的证据；第 E 节的逐年图会显示切分行为，已知局限部分则记录按折单独校准会带来的变化。

# %%
dev_primary = labels_df.filter(pl.col("_label_end") < HOLDOUT_START).drop_nulls(PRIMARY_LABEL)
p33 = dev_primary[PRIMARY_LABEL].quantile(0.33)
p67 = dev_primary[PRIMARY_LABEL].quantile(0.67)

labels_df = labels_df.with_columns(
    (pl.col(PRIMARY_LABEL) > 0).cast(pl.Int8).alias(BINARY_LABEL),
    pl.when(pl.col(PRIMARY_LABEL).is_null())
    .then(None)
    .when(pl.col(PRIMARY_LABEL) > p67)
    .then(1)
    .when(pl.col(PRIMARY_LABEL) < p33)
    .then(-1)
    .otherwise(0)
    .cast(pl.Int8)
    .alias(THREE_CLASS_LABEL),
)
print(f"Constructed {', '.join(ALL_LABELS)}")
print(f"Development terciles: {p33:.6f} and {p67:.6f}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 移位操作总会返回某个结果；关键是该结果是否真的是标签所声称的量。下列每种性质一旦不满足，都可能静默地产生看似合理的数值，因此逐项使用断言核验，而不只作描述。
#
# 第三个断言是完整核对，而非只检查上限。每个无标签行都必须且只能归因于一个原因：该 symbol 序列的尾部，或其内部结算网格缺失。带标签的行数加上这两类计数，必须等于数据框行数。若标签跨越 symbol 边界，或较短标签被较长标签的空值集合掩盖，就会破坏这一等式。

# %%
for name, horizon in HORIZONS.items():
    span = pl.col("timestamp") + pl.duration(hours=BAR_HOURS * horizon)
    checked = forward_return(labels_df.drop("_label_end"), horizon, "_check")
    tail = pl.col("from_end") < horizon
    landed = pl.col("_label_end") == span
    causes = {"tail": tail, "grid hole": ~tail & ~landed}
    # 1. 前向窗口不完整时必须为空值，不能生成数值。
    assert checked.filter(tail)["_check"].null_count() == checked.filter(tail).height
    # 2. 每个有标签的窗口都必须在结算网格上恰好跨越其预测期。
    assert checked.drop_nulls("_check").filter(~landed).height == 0
    # 3. 有标签行加上两类缺失原因必须恰好覆盖所有行，且每个原因只计一次。
    counts = {cause: checked.filter(cond).height for cause, cond in causes.items()}
    labelled = checked["_check"].count()
    assert labelled + sum(counts.values()) == checked.height, (name, counts)
    unlabelled = ", ".join(f"{n:,} {cause}" for cause, n in counts.items())
    print(f"{name}: {labelled:,} labelled; unlabelled {unlabelled}")

# 4. 收益为空值时，不得生成离散标签。
nulls = {n: labels_df[n].null_count() for n in ALL_LABELS}
assert nulls[BINARY_LABEL] == nulls[THREE_CLASS_LABEL] == nulls[PRIMARY_LABEL], nulls
print(f"Both direction labels null exactly where {PRIMARY_LABEL} does")

# %% [markdown]
# 下方位置 0 表示每个 symbol 的最后一个可用 bar。非空值比例必须恰好在最后 `horizon` 个位置降至零，并在其前保持平坦。只统计有效行数无法发现这里要捕捉的两种错误：尾部被错误地赋值，而非置空；或较短标签被较长标签的空值集合掩盖。图中预测期之外的每个位置，非空比例都为 1：第 D 节统计的网格缺口太少，不会落入任一 symbol 的这几个末尾位置，因此只会出现在该节的计数中。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in RETURN_LABELS])
    .sort("from_end")
)
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour, fmt in zip(
    RETURN_LABELS, (COLORS["blue"], COLORS["amber"]), ("o-", "s--"), strict=True
):
    label = f"{name}, h={HORIZONS[name]}"
    ax.plot(profile["from_end"], profile[name], fmt, ds="steps-mid", color=colour, label=label)
    ax.axvline(HORIZONS[name] - 0.5, color=colour, linestyle=":", lw=1)
ax.set_xlabel("Settlement periods from the end of each symbol's series")
ax.set_ylabel("Share of symbols with a non-null label")
ax.set_ylim(-0.05, 1.08)
note = "Dotted lines mark each horizon; a fabricated tail would sit flat across it"
add_message_title(ax, "Each label nulls exactly its own horizon of trailing periods", subtitle=note)
ax.legend(loc="center right", frameon=False)
show_with_alt(fig, "Non-null label rate by position from the end of each series.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布与基准比例
#
# 标签的尺度是什么？在不同市场状态下，它的含义是否相同？从此处到第 G 节的所有计算都只使用开发窗口，并按标签的**终点**而非观测日期截断：留出期前不久观测到的行，其结果仍可能在留出期内才确定，因此按观测日期筛选会纳入结果尚未知晓的行。标签文件保留所有行，因为这一限制约束的是本 notebook 查看哪些数据，而非写入哪些数据。

# %%
dev = {
    name: forward_return(labels_df.drop("_label_end"), horizon, "_check")
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls(name)
    for name, horizon in HORIZONS.items()
}
for name, frame in dev.items():
    print(f"{name}: {frame.height:,} development rows through {frame['timestamp'].max()}")

# %% [markdown]
# 两个收益标签使用相同分箱绘制在同一坐标轴上，计数轴为对数尺度。关键差异不在宽度——两个离散程度统计量就能表达这一点——而在分布形状：较长预测期在坐标轴右侧之外的质量远多于左侧之外，这种不对称会由偏度体现，单看矩统计表则看不出来。横轴以零对称，范围窄于任一标签的取值范围，因此轴外左右两侧的行数会在下方统计，而不在图中绘制。

# %%
bins = np.linspace(-0.45, 0.45, 91)
styles = {
    VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.6, zorder=1),
    PRIMARY_LABEL: dict(color=COLORS["blue"], histtype="step", lw=2, zorder=2),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name in (PRIMARY_LABEL, VARIANT_LABEL):
    series = dev[name][name]
    label = f"{name}, std {series.std():.3f}, skew {series.skew():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=label, **styles[name])
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("Forward return")
ax.set_ylabel("Rows per bin, log scale")
note = "Identical bins, development window; rows beyond the axis are counted below"
add_message_title(ax, "The longer horizon fattens both tails, not just the width", subtitle=note)
ax.legend(loc="upper left", frameon=False)
show_with_alt(fig, "Histograms of both labels on identical bins and a log count axis.")

for name in RETURN_LABELS:
    col, series = pl.col(name), dev[name][name]
    lo, hi = dev[name].filter(col < bins[0]).height, dev[name].filter(col > bins[-1]).height
    print(f"{name}: std {series.std():.5f}, skew {series.skew():.2f}, {lo} left {hi} right of axis")

# %% [markdown]
# 第 7.2 章要求跟踪基准比例随时间的变化；对于离散标签，这意味着逐期查看各类别占比。这里的两个切分阈值是固定常数，因此不同年份之间变化的是底层收益的波动性，并由中间类别吸收。

# %%
annual = (
    dev[PRIMARY_LABEL]
    .with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by(["year", THREE_CLASS_LABEL])
    .agg(pl.len().alias("n"))
    .with_columns((pl.col("n") / pl.col("n").sum().over("year")).alias("fraction"))
    .sort("year")
)
years = annual["year"].unique().sort().to_list()
classes = {
    -1: ("down", COLORS["blue"]),
    0: ("middle", COLORS["neutral"]),
    1: ("up", COLORS["amber"]),
}

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
for offset, (cls, (cls_name, colour)) in enumerate(classes.items()):
    rows = annual.filter(pl.col(THREE_CLASS_LABEL) == cls).sort("year")
    x = np.arange(len(years)) + (offset - 1) * 0.27
    ax.bar(x, rows["fraction"].to_numpy(), 0.27, color=colour, label=cls_name)
ax.axhline(1 / 3, color=COLORS["copper"], linestyle="--", lw=1.2, label="pooled share")
ax.set_xticks(np.arange(len(years)), [str(year) for year in years])
ax.set_xlabel("Year")
ax.set_ylabel("Share of rows in each class")
note = "Development window; the cuts are the pooled terciles, so only the mix moves"
add_message_title(ax, "A fixed cut lets the class mix drift with volatility", subtitle=note)
ax.legend(loc="upper left", frameon=False, ncols=4)
show_with_alt(fig, "Class shares of the three-class label, year by year.")

middle = annual.filter(pl.col(THREE_CLASS_LABEL) == 0)["fraction"]
print(f"{THREE_CLASS_LABEL} middle share runs {middle.min():.3f} to {middle.max():.3f} by year")

# %% [markdown] tags=["results"]
# 在开发窗口中，八小时标签的标准差为 0.03417，偏度为 1.31。二十四小时标签的尺度为 0.06424，接近其预测期所暗示的平方根 3 倍；但偏度达到 8.20，新增质量集中在单侧。三分类标签按构造在合并样本中保持均衡，但逐年并不均衡：在四个开发年份中，中间类别占比从 0.229 变到 0.448。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 对多周期标签每个周期都取样，会使相邻行共享大部分前向窗口，因此行数会高估证据量。以下两个指标分别用不同单位回答这一问题：窗口重叠衰减得多快，以及计入重叠后这些行相当于多少有效观测。`effective_sample_size` 按 symbol 应用第 7.2 章的平均唯一性加权，因为并发性取决于单个 symbol 自身窗口的重叠情况。
#
# 一个周期的标签用于检验测量方法，而非数据本身。相邻的一周期前向收益由互不重叠的收益区间构成，因此没有任何一行与邻行共享窗口内容；每行的唯一性权重必须为 1，有效观测数也必须等于行数。若加权时把锚点 bar 也计作已占用，结果会被减半，看上去反而像一次“改进”。
#
# 区间互不重叠并不代表观测独立，下图展示了这一点：一个周期的标签与其他行没有共享窗口，但它的自相关仍不为零。平均唯一性会折减窗口重叠的影响，却不处理序列依赖，因此此处没有任何指标对后者作折减；按预测期设置的交叉验证间隔也不会处理它。
#
# 两项统计都按 `slot` 计数，即每行所在的结算时点，因此第 D 节统计的缺口在这里仍作为缺口处理：只有当两个结算时点恰好相隔相应滞后阶数时，才将其纳入自相关；窗口唯一性也只在窗口实际覆盖的结算时点上加权。这也解释了为何变体标签的比例略高于 1/h，而非精确到小数点后四位相等——缺口会提前结束重叠，因此缺口两侧的行保留了一些完整重叠窗口本会共享掉的证据。

# %%
max_lag = HORIZONS[VARIANT_LABEL] + 4
acf = {n: panel_autocorrelation(dev[n], n, max_lag=max_lag, bar_col="slot") for n in RETURN_LABELS}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, colour in zip(RETURN_LABELS, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.plot(np.arange(1, max_lag + 1), acf[name], marker="o", color=colour, lw=2, label=name)
    ax.axvline(HORIZONS[name], color=colour, linestyle=":", lw=1.5)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Lag in settlement periods")
ax.set_ylabel("Panel autocorrelation")
note = "Dotted lines mark each label's horizon; demeaned within symbol, then pooled"
add_message_title(ax, "Overlap drives the autocorrelation and ends at the horizon", subtitle=note)
ax.legend(loc="upper right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of both labels against lag in periods.")

for name, horizon in HORIZONS.items():
    n_rows, n_eff = effective_sample_size(dev[name], horizon=horizon, bar_col="slot")
    print(
        f"{name}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.3f} against "
        f"{1 / horizon:.3f} for windows overlapping this fully; autocorrelation "
        f"{acf[name][0]:.3f} at lag one, {acf[name][horizon - 1]:.3f} at its horizon"
    )

# %% [markdown] tags=["results"]
# 八小时标签在开发期有 66,604 行，对应 66,604 个有效观测：一个周期的预测窗口彼此不重叠，因此这一结果验证的是加权方法，而非数据本身。二十四小时标签有 66,550 行，对应 22,201 个有效观测；比例为 0.334，接近三个周期窗口完全重叠时的理论比例 0.333；其自相关从滞后 1 阶的 0.673 降至滞后 3 阶的 -0.020。交叉验证折所需的清除间隔由前向窗口本身决定，而不是由这个计数决定。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准信号底线
#
# 在开发窗口上，用一个信号对照主标签，不做特征工程：使用 `setup.yaml` 指定为处理变量的溢价指数滚动 z-score；`03_financial_features` 也会用此处调用的同一辅助函数重新计算该指标。在构建特征之前，先测量已声明的最简单信号能够取得怎样的表现，后续改进才有参照意义。
#
# 信息系数是在每次结算时计算横截面秩相关，再对各结算时点取平均；排序模型正是按这一指标评分。标准误计算依赖时间顺序，因此库调用会按时间排列输出。横截面最低门槛取中位数的一半，而非固定数量，所以在规模不同的投资范围中含义一致；低于门槛的结算时点不计算相关性——打印出的计数是实际纳入统计的结算数，而非窗口中的总数。
#
# 标准误使用一天结算周期长度的 Newey-West 修正。若仅依据预测期确定带宽，带宽会是零，也就不会进行修正：主标签窗口虽不重叠，但其 IC 序列仍有序列依赖，因为生成该序列的溢价 z-score 变化缓慢。

# %%
ZSCORE_BARS = setup["features"]["windows"]["premium_zscore"]["14d"]
TREATMENT = setup["causal"]["treatment"]
ZSCORE_CLIP = setup["features"]["clip"]["zscore"]

baseline = (
    labels_df.with_columns(
        rolling_zscore("premium_index_close", ZSCORE_BARS, "symbol")
        .clip(-ZSCORE_CLIP, ZSCORE_CLIP)
        .alias("premium_z")
    )
    .filter(pl.col("_label_end") < HOLDOUT_START)
    .drop_nulls([PRIMARY_LABEL, "premium_z"])
)
median_cross_section = int(baseline.group_by("timestamp").len()["len"].median())
ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="premium_z",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=median_cross_section // 2,
).sort("timestamp")  # 若时间顺序被打乱，HAC 自协方差就失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", maxlags=PER_DAY)

print(
    f"Baseline: {ZSCORE_BARS}-period premium z-score, the feature {TREATMENT}, against "
    f"{PRIMARY_LABEL}: {baseline.height:,} rows, median cross-section {median_cross_section}"
)
print(
    f"  settlements scored {stats['n_periods']:,} of {ic.height:,} in the window; the rest had "
    f"fewer than {median_cross_section // 2} symbols quoting and carry no correlation"
)
print(f"  mean IC {stats['mean_ic']:.4f}")
print(
    f"  HAC t {stats['t_stat']:.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown]
# 平均值无法说明这种关系是贯穿整个窗口，还是集中在某个阶段；只有后一种情况会使基准表现成为单一市场状态的产物。下方平滑窗口为 30 天的结算周期。

# %%
IC_SMOOTHING = 30 * PER_DAY
smooth = pl.col("ic").rolling_mean(IC_SMOOTHING, min_samples=IC_SMOOTHING // 3).alias("ic_smooth")
rolling_ic = ic.with_columns(smooth).drop_nulls("ic_smooth")
mean_ic = stats["mean_ic"]

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.plot(
    rolling_ic["timestamp"].to_list(),
    rolling_ic["ic_smooth"].to_numpy(),
    color=COLORS["blue"],
    label="thirty-day rolling mean",
)
ax.axhline(mean_ic, color=COLORS["amber"], linestyle="--", label=f"development mean {mean_ic:+.3f}")
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set_xlabel("Settlement date")
ax.set_ylabel("Cross-sectional rank IC")
note = "Rolling mean of the per-settlement IC over the development window"
add_message_title(ax, "Premium reversal runs through the whole window, unevenly", subtitle=note)
ax.legend(loc="upper right", frameon=True, framealpha=0.9)
show_with_alt(fig, "Rolling mean of the per-settlement rank IC over the window.")

# %% [markdown] tags=["results"]
# 溢价 z-score 对八小时标签的平均 IC 为 -0.0352，负值与反转信号的含义一致。使用朴素标准误时，t 统计量为 -7.90；使用三个 Newey-West 滞后阶数后为 -7.92。二者相近，是因为此带宽下修正幅度较小。特征需要在此基准上取得改进：该结果来自 3,655 个横截面达到至少 8 个 symbol 的结算时点，而投资范围的横截面中位数为 16 个 symbol。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 每个标签写入各自的 parquet 文件，notebook 还会在旁边写入一个小型 JSON 文件，说明该 parquet 包含什么。这样事后仍能识别标签文件：即使两个运行产生的文件形状和大小相同，也能区分其中数值是否不同。记录内容包括写入值的摘要（任一数值变化都会改变摘要）、行数、标识每行的列、写入该文件的 notebook，以及标签所用价格数据的摘要；最后一项将标签与对应的数据版本关联起来。
#
# `case_studies/utils/cv_window.py` 会针对每个标签，根据 `config/setup.yaml` 及此处写入 parquet 的时间线生成训练模型所用的滚动前推折。因此，写入这些文件的具体行决定了各折的边界。

# %%
for name in ALL_LABELS:
    record = write_artifact(
        labels_df.select(["timestamp", "symbol", name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=["timestamp", "symbol"],
        written_by="02_labels",
        inputs={"market_data": MARKET_DATA_DIGEST},
    )
    print(f"{name}.parquet: {record['n_rows']:,} rows, digest {record['digest']}")

# %% [markdown]
# 第 7.2 章要求用一条审计记录闭合标签定义，每个标签一行；记录由上方计算值生成，而非手工填写。

# %%
base_rates = {
    PRIMARY_LABEL: f"mean {dev[PRIMARY_LABEL][PRIMARY_LABEL].mean():+.5f}",
    VARIANT_LABEL: f"mean {dev[VARIANT_LABEL][VARIANT_LABEL].mean():+.5f}",
    BINARY_LABEL: f"up share {dev[PRIMARY_LABEL][BINARY_LABEL].mean():.4f}",
    THREE_CLASS_LABEL: f"cut at {p33:.6f} and {p67:.6f} on the pooled development sample",
}
readers = dict.fromkeys(
    ALL_LABELS, "the modelling notebooks, as a variant declared in `setup.yaml`"
)
readers[PRIMARY_LABEL] = "04_model_based_features.py, 05_evaluation.py and the modelling notebooks"
print("\nLabel audit record")
for name, base in base_rates.items():
    horizon = HORIZONS.get(name, HORIZONS[PRIMARY_LABEL])
    print(
        f"\n{name}\n  anchor       perpetual close of the bar completing at t"
        f"\n  horizon      {horizon} settlement periods, {horizon * BAR_HOURS} hours"
        f"\n  resolution   fixed at t+h; a timestamp names the boundary at which its own bar"
        f"\n               closed, so no intraday tie-break arises"
        f"\n  overlap      {horizon - 1} periods shared by consecutive rows"
        f"\n  base rate    {base}\n  consumed by  {readers[name]}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，以及还需核对什么
#
# 对本阶段刚写入的文件有两个问题，而其中的行只回答了一个。第一个问题是各列的内容：空值有多少、恰为零的值占多少、极端值离主体分布有多远，以及是否有常量列。数值越过阈值后需要作出解释，但阈值本身不能决定结论：收益中有一半为零是缺陷，而均衡的方向标签本就应有约一半为零。
#
# 第二个问题是覆盖率，需要一个独立于标签本身的分母。**参照集合是 `bars`**——永续合约实际交易过的每个结算时点，也就是理论上可以计算前向收益的集合。若只将某个标签与另外三个比较，四个标签同时缺失的时点就会被掩盖；与 bar 面板比较则不会。
#
# 单独一个百分比无法决定结论，因此在打印数值前，应先明确每个标签在哪些位置本来就应缺失。某个 symbol 历史最后 `horizon` 个结算周期不应有前向收益，因为使收益确定的价格已经超出窗口末端。两个离散标签都是主收益的函数，因此应与主标签具有完全相同的预测期；表格应显示三者缺失数相同，而非把它当作巧合。缺失行数按 symbol 统计，因此样本中途上市的永续合约只按自身结算周期计数。最终核验要确认的是剩余缺失：位于某个 symbol 自身有效区间内，无法由预测期解释的键。

# %%
LABEL_HORIZONS = {
    **HORIZONS,
    BINARY_LABEL: HORIZONS[PRIMARY_LABEL],
    THREE_CLASS_LABEL: HORIZONS[PRIMARY_LABEL],
}
expected_keys = bars.select(["symbol", "timestamp"]).unique()
print(
    f"bar panel: {expected_keys.height:,} traded (symbol, period) keys across "
    f"{expected_keys['symbol'].n_unique()} perpetuals and "
    f"{expected_keys['timestamp'].n_unique()} settlement periods\n"
)
for name in ALL_LABELS:
    written = labels_df.select(["symbol", "timestamp", name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=name,
            key_columns=["symbol", "timestamp"],
            expected=expected_keys,
            keys=["symbol", "timestamp"],
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (
                    LABEL_HORIZONS[name],
                    f"{LABEL_HORIZONS[name]}-period forward window past the end of the window",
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
# **四个标签都完整；两个离散标签继承了主标签的尾部缺失情况。**bar 面板包含 108,298 个已交易键，覆盖 19 个永续合约和 6,575 个八小时结算周期。`fwd_ret_8h` 覆盖率为 99.98%，`fwd_ret_24h` 为 99.93%；19 个永续合约都恰好在窗口末尾各缺少其标签预测期对应的时段——分别为 1 个周期和 3 个周期，没有合约缺失更多。`fwd_dir_8h` 和 `fwd_dir_8h_3c` 与 `fwd_ret_8h` 缺少同样的 27 个键；作为主收益的函数，它们本应如此。应从表格中核对这一点，而不是想当然：如果离散化过程额外丢失了行，这里的数值就会不同。
#
# **剩余缺失在八小时预测期为 8 个键，在日频预测期为 24 个键；两次都是同样的 4 个永续合约。**这些缺失位于各 symbol 自身历史区间内，且恰好距离区间端点为预测期的两倍，意味着相应永续合约的 bar 覆盖有两处缺口，每处都损失一个前向窗口。它们仅占面板的 0.02%，不会改变交叉验证折或排序；在此打印出来，是为了持续跟踪这一比例。
#
# **四个标签都没有任何列越过分布阈值。**没有常量列，也没有非有限值。方向标签中正类比例接近一半，符合均衡指标的预期；零值占比上限用于捕捉主要由零值构成的*收益*，因此有意设得较宽，不会对本来就应有约一半零值的方向标签触发。两个收益标签都具有永续合约八小时收益的厚尾特征，此处没有进行 winsorize 缩尾处理。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **首先将数据提供方的时间戳转换为数据实际可知的时点。**若 bar 使用开盘时间标记，就会包含交易时尚不可知的收益，之后的每次移位都会继承这一错误。
# 2. **在收益所依据的序列上测量前向窗口。**若在已经连接预测变量的数据框上构建标签，标签就会继承预测变量的数据缺口；预测变量缺失的结算时点会使一个两端价格都存在的标签变为空值。某行是否能够生成标签只取决于价格；该行能否用于预测取决于预测变量，后者要在稍后连接数据时判断。
# 3. **用断言检查前向窗口，并解释每个无标签行。**窗口不完整、网格存在缺口、标签跨越 symbol 边界，都可能不报错却留下看似合理的数值；因此，必须通过能够核平的对账，捕捉单看行数时发现不了的问题。
# 4. **按标签终点截断诊断样本。**若某行在留出期前观测到、但其结果在留出期内才确定，它就属于留出集行。因此，可用边界应从留出边界向前减去预测期，并按市场自身的结算网格计算。
# 5. **前向窗口重叠时，行数会高估证据量；有效样本数显示了高估程度。**先用结果可凭检查确定的预测期验证测量方法：相邻的一周期收益互不重叠，因此有效样本数必须等于行数；若加权把锚点 bar 也计为已使用，有效数则会被减半。
# 6. **在考虑序列依赖性的标准误下，测量假设所指信号已有的表现。**对存在序列依赖的 IC 使用朴素 t 统计量，会把相关的结算时点当成独立证据；若周期数还包含该统计量从未评分的结算时点，就会再次高估证据量。
#
# **已知局限。**标签是价格收益，不是资金费率现金流，因此此处没有衡量套息策略。投资范围是固定的 19-symbol 面板，而非基于时点流动性的排序。三分类阈值是根据整个开发样本拟合的两个常数，第 E 节的逐年图展示了这种影响；若在每个训练折内部估计阈值，行的类别归属会变化，但本 notebook 没有这样做。基准仅包含一个信号和一个回看窗口。
#
# **下一步**：`03_financial_features.py` 使用同一组 bar 构建特征面板；这些特征与本 notebook 的标签首次在 `04_model_based_features.py` 中连接，该文件还会在此基础上增加 GJR-GARCH 和 HMM 市场状态特征。
