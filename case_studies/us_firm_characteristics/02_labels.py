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
# <a id="us-firm-characteristics-label-engineering"></a>
#
# # 美国公司特征：标签工程
#
# 本案例中的每个模型都使用此处定义的标签进行训练，因此标签一旦出错，错误不会在产生处显现，却会传递到后续的每项指标和每次回测。本笔记本明确标签的定义及其可知时间，依据数据检查面板配对方式是否符合数据提供方的说明，衡量各行包含多少独立信息，并评估本研究已指定的最简单信号相对于该标签的表现，最后写出后续流程所依赖的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 从数据中判断预先构建的研究面板已将哪一个月的收益配给每一行，而不是直接相信数据提供方的说明。
# - 检查标签是否只在结果从未观测到的那些行中缺失；仅统计带有标签的行数无法回答这一问题。
# - 判断将公司划分为类别的规则是否需要在每个训练期内重新估计，还是其构造方式本身已将后续数据排除在外。
# - 衡量下一行标签重复了多少上一行的结果，并将行数换算为相应的独立观测数量。
# - 衡量本研究已指定的信号相对于标签取得的表现，使后续构造的特征能够与一个在其出现前就已确定的数值比较。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件和产物
#
# 第 7 章第 7.2 节。通过 `load_firm_characteristics()` 读取 Chen-Pelger-Zhu 面板；该面板的宽度和成本可行性由 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 确立；同时读取声明标签集合、缓冲期和留出边界的 `config/setup.yaml`。写入 `labels/prices.parquet`（回测会读取它为头寸定价）、每个已声明标签各自的 parquet 文件、描述各文件内容的小型 JSON 记录，以及 `config/cv_config.json`（记录这些标签所对应折边界的正式文件）。

# %%
"""美国公司特征：标签工程。"""

import json
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from matplotlib.ticker import PercentFormatter
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.artifact_specs import resolve_label_buffer, resolve_label_horizon
from utils.cv_splits import generate_cv_splits
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_STUDY_ID = "us_firm_characteristics"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 下面读取的两个参数限定了研究窗口。数据发布的起点比此处使用的窗口早二十年；`setup.yaml` 声明的各折需要在首个验证年份之前先有十年训练数据，而此窗口为此留出了空间，同时避免回溯到横截面规模只有后期一半的时期。

# %% tags=["parameters"]
START_DATE = "1990-01-01"
END_DATE = "2016-12-31"

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签的所有定义都在 `config/setup.yaml` 中声明，并在此处绑定。若在单元格中另行填写预测期或边界，就会复制一份流程其他部分从该文件读取的值；二者只要有一处被编辑，副本就会发生偏离。
#
# 此面板容易让人混淆三个已声明的时长。`labels.buffer` 是训练窗口与其后验证窗口之间留下的间隔。`labels.horizons` 表示标签结果在其自身时间戳之后经过多久才确定，拆分器据此封住最后一个验证折的截止边界。标签所衡量的区间长度又是第三种时长，也是 Newey-West 滞后和有效样本量的计量单位。这里缓冲期为一个月；数据发布按收益实际发生的月份为每行标记日期，因此结果预测期为零；标签区间则为一个月，也就是该缓冲期所针对的长度。第 D 节会检验第二项所依赖的时间对齐。

# %%
SETUP = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *SETUP["labels"].get("variants", [])]
WINSORIZED_LABEL, CLASS_LABEL = LABEL_NAMES[1], LABEL_NAMES[2]
OUTCOME_HORIZON = resolve_label_horizon(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
LABEL_SPAN_MONTHS = int(str(LABEL_BUFFER).rstrip("Mm"))
HOLDOUT_START = date.fromisoformat(str(SETUP["evaluation"]["holdout_start"]))
BASELINE_SIGNAL = SETUP["causal"]["treatment"]
KEYS = ["timestamp", "symbol"]

print(
    f"Labels: {LABEL_NAMES}, primary {PRIMARY_LABEL}, span {LABEL_SPAN_MONTHS} month, "
    f"buffer {LABEL_BUFFER}, outcome horizon {OUTCOME_HORIZON}\n"
    f"Study window {START_DATE} to {END_DATE}, holdout opens {HOLDOUT_START}"
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 这是一个横截面假设：公司在会计比率、价格指标和换手率代理变量上存在差异；主张是，在随后一个月内，这些指标排名靠前的公司收益高于排名靠后的公司。排名是相对于当月交易的其他公司而言，并非孤立评估。因此，标签是一家公司的月度总收益，使用它的策略是在横截面上构建多空组合。
#
# 决策频率来自 `setup.yaml`：组合在月末收盘时设定，并在下一个开盘时执行，因此一个月既是头寸的持有区间，也是结果的衡量区间。会计变量每年 6 月末更新一次，基于价格的变量则在每个月末更新，这使月度调仓成为该数据发布所支持的最快频率。
#
# 两种变体是对同一月度结果作变换，并未另行定义结果。之所以设置缩尾收益，是因为个股月度横截面中会出现数百个百分点的收益；若使用这些收益拟合平方误差损失，模型容量就会耗费在这些极端值上。分类标签则将同一收益转化为排名问题：
# - 这家公司是否处于本月表现较好的一半？
# 与收益幅度相比，这一排名更接近多空组合的实际决策依据。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签生成前的准备
#
# **面板已经对齐，而此数据集容易引发的错误是再次对齐。** Chen、Pelger 和 Zhu 将每行发布为一对数据：公司在一个月末具有的特征，以及该公司随后一个月取得的收益。每行按收益实际发生的月份标记日期，因此模型读取的信息比所预测的结果早一个月；若再将 `ret` 向前移一格，就会把公司的特征与两个月后取得的收益配在一起。第 D 节会从数据中读出这种对齐关系，而不是在此处直接假定。
#
# 不再对其他数据作变换。数据提供方已经对特征作横截面排名变换，收益则是原始月度总收益。股票池由数据提供方的完整性规则决定：只有每项特征均可用的公司月份才会保留。该筛选在运行本笔记本之前完成，因此本笔记本和阶段 03 都不会再删除其他行。
#
# 如果标签是通过移动价格序列生成，而不是直接读取某一列，那么这两个步骤的顺序很重要；顺序错误时不易察觉。移动操作按行计数，因此若先删除不合格行，移动时就会跨过被删的那些行：标称一个月的标签实际上会跨越整个缺口，但看起来仍像完整的一列。先生成标签再应用筛选，或将预测期表示为时间长度使缺口对应空值，都可以避免这一问题。

# %%
window = pl.col("timestamp").is_between(
    pl.lit(START_DATE).str.to_date(), pl.lit(END_DATE).str.to_date()
)
firm_chars = load_firm_characteristics(split="all").filter(window).sort(["symbol", "timestamp"])
CHARACTERISTICS = [c for c in firm_chars.columns if c not in {*KEYS, "ret", "split"}]

# 下文写入的每个产物都会将此值记录在 `inputs` 中，否则无法区分针对刷新后数据发布重新运行的结果和本次结果。
MARKET_DATA_DIGEST = value_digest(firm_chars, [*KEYS, "ret"])

print(f"{firm_chars['symbol'].n_unique():,} firms, {firm_chars.height:,} firm-months")
print(
    f"Month-ends {firm_chars['timestamp'].min()} to {firm_chars['timestamp'].max()}, "
    f"{len(CHARACTERISTICS)} characteristics, {firm_chars['ret'].null_count()} rows without a return"
)
print(f"market_data digest: {MARKET_DATA_DIGEST}")

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 标签构造
#
# 三种标签共用一种交易执行口径，在此定义一次：
#
# $$r_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1$$
#
# 其中 $P_{i,t}$ 是公司 $i$ 在月份 $t$ 的月末调整收盘价，带有 $r_{i,t}$ 的那一行也带有在 $t-1$ 月末观测到的特征。这就是第 7.2 节的收盘到收盘口径，决策在两个收盘价中较早的那个时点作出。使用该标签的策略则按 `setup.yaml` 的声明，在下一个开盘时成交，因此标签没有计入决策收盘至该开盘之间隔夜发生的价格变动。此数据发布无法衡量这段差异——它没有提供开盘价——所以这里将其作为标签收益与实际交易收益之间已知的差异保留，而不作修正。
#
# 收益 $r_{i,t}$ 由数据提供方计算，因此标签库没有可供移动的内容，本笔记本也不会调用该库：`fixed_time_horizon_labels` 会用价格列除以其滞后值，而本次数据发布没有价格列。两个变体都是对主标签作横截面变换，且均在单个月内计算。
#
# **两个阈值都从各自适用月份的横截面中读取**，因此符合时点要求。第 7.2 节在此作了区分：根据单个月份内交易公司的横截面计算百分位数，只使用该月收盘时已有的信息；沿时间轴计算百分位数则会读取后续月份，必须在训练折内拟合。按中位数划分也会在构造上使类别占比接近一半；第 E 节会对其进行测量，而不是作此假定。
#
# 标签在标记该行的月末时点确定，因为该行报告的是截至该月末取得的收益。标签的确定日期决定了何时可以查看它：结果落在 `evaluation.holdout_start` 当天或之后的行属于最终测试留出期，因此会写入标签文件，但不参与下方的任何测量。文件会保留所有行，因为后续阶段需要用留出月份进行评分。
#
# `month` 列为面板自己的月末网格编号。第 D 节和第 F 节依据此编号计数，而不是依据行间位置，因此不会把公司缺席某个月前后的两行误认为相邻观测。

# %%
month_ends = firm_chars.select("timestamp").unique().sort("timestamp").with_row_index("month")
bounds = firm_chars.group_by("timestamp").agg(
    pl.col("ret").median().alias("_median"),
    pl.col("ret").quantile(0.01).alias("_lo"),
    pl.col("ret").quantile(0.99).alias("_hi"),
)
labels_df = (
    firm_chars.join(month_ends, on="timestamp", how="left")
    .join(bounds, on="timestamp", how="left")
    .with_columns(
        pl.col("timestamp").alias("_label_end"),
        pl.col("ret").alias(PRIMARY_LABEL),
        pl.col("ret").clip(pl.col("_lo"), pl.col("_hi")).alias(WINSORIZED_LABEL),
        pl.when(pl.col("ret").is_not_null())
        .then(pl.col("ret") > pl.col("_median"))
        .cast(pl.Int32)
        .alias(CLASS_LABEL),
    )
)
dev = labels_df.filter(pl.col("_label_end") < HOLDOUT_START)
print(
    f"Constructed {', '.join(LABEL_NAMES)} on {labels_df.height:,} firm-months, "
    f"{dev.height:,} of them development rows through {dev['timestamp'].max()}: "
    f"{dev['timestamp'].n_unique()} month-ends, {dev['symbol'].n_unique():,} firms"
)

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# 总能得到长度正确的一列；问题在于其中的值是否真是标签所声称的量。这里收益由数据提供方计算，因此本笔记本不移动任何数据，也没有需要自行验证的窗口。主标签只是换了名称的 `ret`，缩尾标签是按各自月份百分位数裁剪后的 `ret`，分类标签也只在 `ret` 有值时定义。断言其中任何一项都只是在重述构造该列的表达式，而该表达式本身不会失败，因此三者均不作此类断言。
#
# 可能出错的是两次按月连接：任一连接中的月末重复，都会在不报错的情况下扩增面板行数，因此这里对此作断言。数据提供方对特征和收益的配对是否符合第 B 节的描述，是数据发布本身的属性，而非这段代码的属性；下一个单元格会从数据中读出配对情况。

# %%
# 每家公司每月只有一行，因此两次按月连接都没有扩增面板。
assert labels_df.select(pl.struct(KEYS).n_unique()).item() == labels_df.height

clipped = labels_df.filter(pl.col(PRIMARY_LABEL) != pl.col(WINSORIZED_LABEL)).height
skipped = labels_df.select((pl.col("month").diff().over("symbol") > 1).sum()).item()
print(
    f"{clipped:,} of {labels_df.height:,} returns clipped by their own month's percentiles; "
    f"{skipped:,} places where a firm skips a month-end inside its own history"
)

# %% [markdown]
# 下游所有数值都建立在第 B 节关于数据对齐的主张之上，而这一关系可以从数据发布本身读出。`ST_REV` 是短期反转特征：截至特征观测日，公司最近一个月收益在公司间的排名。因此，`ST_REV` 与标签之间的秩相关可以检验这些特征是在收益实现之后的哪一行记录的，而且只有一种滞后期能够承载这种相关。配对仅限于相隔一个月末的行，因此缺席一个月的公司不会贡献配对。

# %%
step = pl.col("month").diff().over("symbol")
alignment = dev.with_columns(
    pl.when(step == 1).then(pl.col(PRIMARY_LABEL).shift(1).over("symbol")).alias("_previous"),
    pl.when(step.shift(-1).over("symbol") == 1)
    .then(pl.col(PRIMARY_LABEL).shift(-1).over("symbol"))
    .alias("_next"),
)
for described, column in (
    ("the previous month's", "_previous"),
    ("this row's own", PRIMARY_LABEL),
    ("the next month's", "_next"),
):
    paired = alignment.drop_nulls(["ST_REV", column])
    value = paired.select(pl.corr("ST_REV", column, method="spearman")).item()
    print(f"ST_REV against {described:>21} return: rank correlation {value:+.3f}")

# %% [markdown]
# 下图中的位置零是每家公司在面板中的最后一个月。那里必须存在所有标签，因为该月报告的结果是在写入该行之前取得的。灰线表示同一面板向前移动一期后的结果；该图正是为了显示这种错误：只统计有效行数的标量会把两种形状都报告为完整。
#
# 横轴依据面板自身网格统计月末数，而不是统计行数，因此缺席一个月的公司会被视为相隔两个而非一个月末。

# %%
profile = (
    labels_df.with_columns(
        (pl.col("month").max().over("symbol") - pl.col("month")).alias("from_end"),
        pl.col(PRIMARY_LABEL).shift(-LABEL_SPAN_MONTHS).over("symbol").alias("_shifted"),
    )
    .filter(pl.col("from_end") <= LABEL_SPAN_MONTHS + 4)
    .group_by("from_end")
    .agg(pl.col(c).is_not_null().mean() for c in [*LABEL_NAMES, "_shifted"])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
back = profile["from_end"]
markers = zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"], COLORS["copper"]), "os^", strict=True)
for name, color, marker in markers:
    ax.plot(back, profile[name], marker, ms=8, mfc="none", c=color, label=name)
ax.plot(
    back, profile["_shifted"], "--", ds="steps-mid", lw=1.4, c=COLORS["neutral"], label="shifted"
)
ax.set(
    xlabel="Month-ends back from each firm's last month in the panel",
    ylabel="Share of firms carrying a label",
    ylim=(-0.08, 1.12),
)
add_message_title(
    ax,
    "Every firm's last month in the panel carries a label",
    subtitle="All three labels sit on one another; one forward shift empties position zero",
)
ax.legend(loc="lower right", frameon=False, ncol=2)
show_with_alt(fig, "Non-null label rate by month-ends back from each firm's last observation.")

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布和基准比例
#
# 标签的量级是多少？在不同市场阶段，它是否具有相同含义？
#
# 两个连续标签绘制在同一坐标轴上，使用相同分箱和对数计数轴。图要支持的主张涉及分布形状，而非宽度——标准差才反映宽度。这里，两条序列在主体部分无法区分，只在尾部出现分离：缩尾标签止于所有月份中最宽的边界，原始标签则继续延伸。坐标轴必须超出该最宽边界，否则图形恰好会在两个标签分离处被截断；不过，它仍远小于原始标签的最大收益，超出坐标轴范围的行会在下方计数，而不在图中绘出。

# %%
bins = np.linspace(-1.0, 2.0, 91)
histograms = {
    PRIMARY_LABEL: dict(color=COLORS["neutral"], histtype="step", lw=2, zorder=2),
    WINSORIZED_LABEL: dict(color=COLORS["amber"], alpha=0.8, zorder=1),
}
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for name, style in histograms.items():
    series = dev[name]
    tag = f"{name}, std {series.std():.3f}, kurtosis {series.kurtosis():.1f}"
    ax.hist(series.to_numpy(), bins=bins, label=tag, **style)
ax.axvline(0, color=COLORS["neutral"], linestyle="--", lw=0.8)
ax.set(xlabel="One-month total return", ylabel="Firm-months per bin, log scale", yscale="log")
ax.xaxis.set_major_formatter(PercentFormatter(1.0))
add_message_title(
    ax,
    "Winsorizing at the monthly percentiles pulls in only the tails",
    subtitle="Identical bins, development window; rows beyond the axis are counted below",
)
ax.legend(loc="upper right", frameon=False, fontsize=8)
show_with_alt(fig, "Histograms of the raw and winsorized labels on identical bins, log counts.")

for name in (PRIMARY_LABEL, WINSORIZED_LABEL):
    series, drawn = dev[name], dev[name].is_between(bins[0], bins[-1]).sum()
    print(
        f"{name}: mean {series.mean():+.5f}, std {series.std():.5f}, "
        f"kurtosis {series.kurtosis():.2f}, range {series.min():.3f} to {series.max():.3f}, "
        f"{series.len() - drawn:,} rows beyond the axis"
    )

# %% [markdown]
# 第 7.2 节要求跟踪标签量级和基准比例随时间的变化。对于连续标签，需要保持的是模型用于排序的横截面收益差异：差异缩小时，同样的秩相关所对应的收益会更少。先在每个月末计算公司间的收益差异，再按年取平均；若将一年内所有公司月份合并计算一个标准差，就会把市场自身逐月变动与公司间的收益差异混在一起，而排序模型只按后者评分。对于分类标签，所需指标是处于上层类别的公司占比，下方面板展示中位数划分是否达到了预期的类别平衡。

# %%
monthly = dev.group_by("timestamp").agg(
    pl.col(PRIMARY_LABEL).std().alias("dispersion"),
    pl.col(CLASS_LABEL).mean().alias("upper_share"),
    (pl.col("ret") == pl.col("_median")).mean().alias("tied"),
)
annual = (
    monthly.group_by(pl.col("timestamp").dt.year().alias("year"))
    .agg(pl.col("dispersion").mean(), pl.col("upper_share").mean())
    .sort("year")
)
fig, axes = plt.subplots(2, 1, sharex=True, figsize=FIGSIZE["dual_v"])
panels = (
    ("dispersion", COLORS["blue"], annual["dispersion"].median(), "Cross-firm return std"),
    ("upper_share", COLORS["amber"], 0.5, "Share in the upper class"),
)
for ax, (column, color, reference, ylabel) in zip(axes, panels, strict=True):
    ax.plot(annual["year"], annual[column], "o-", ms=4, lw=1.8, c=color)
    ax.axhline(reference, color=COLORS["neutral"], ls="--", lw=1.1)
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
# 下方面板的纵轴范围依据实际绘制的序列设定，并以均分点为中心对称展开。
# 居中处理使偏离均衡的距离易于辨读；若改用月度取值范围设定边界，面板大部分区域会空白，年度序列也会被压扁。
reach = (annual["upper_share"] - 0.5).abs().max() * 1.3
axes[1].set(ylim=(0.5 - reach, 0.5 + reach), xlabel="Year")
add_message_title(
    axes[0],
    "Dispersion shifts across regimes while the median split stays balanced",
    subtitle="Annual means of the monthly cross-section; dashed lines mark the typical year's "
    "dispersion and an even split",
)
show_with_alt(fig, "Annual mean cross-firm return dispersion above, upper-class share below.")

peak, trough = (annual.sort("dispersion", descending=d).row(0, named=True) for d in (True, False))
print(
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} against "
    f"{trough['dispersion']:.1%} in {trough['year']:.0f}; median year "
    f"{annual['dispersion'].median():.1%}\n"
    f"upper class runs {monthly['upper_share'].min():.3f} to {monthly['upper_share'].max():.3f} "
    f"per month, mean {monthly['upper_share'].mean():.3f}; the shortfall is returns tied at the "
    f"median, up to {monthly['tied'].max():.3f} of a month's firms"
)

# %% [markdown] tags=["results"]
# 在开发窗口中，原始标签的标准差为 0.17430，峰度为 335.36；缩尾变体分别为 0.14850 和 6.47。按每月自身的百分位数裁剪会影响五十分之一的行，并消除几乎全部四阶矩。公司间收益差异并不稳定：2000 年达到峰值 22.4%，2013 年为 11.8%，年度中位数为 15.3%。分类标签的基准比例每月在 0.438 至 0.500 之间，均值为 0.498。低于均分的部分来自收益恰好等于当月中位数的公司；这类公司每月最多占 0.084。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 重叠与有效样本量
#
# 如果标签的采样频率高于其衡量区间的频率，相邻行就会报告同一价格路径中彼此重叠的区段，行数所表示的证据量也就超过数据实际承载的证据。这里每家公司每月观测一次，每个标签也衡量一个月，因此相邻标签对应的收益没有任何重叠。两个指标从不同角度反映这一点：自相关曲线，以及按其他行覆盖本行窗口的比例折减后得到的行数，也就是第 7.2 节的平均唯一性加权。
#
# 两者都读取 `month`，即每行在面板自身月末网格中的位置，而不是该行在当前数据行中的位置。否则，公司缺席某个月时，缺口两侧的行会被当作相邻行，其窗口事实上却没有任何重叠。

# %%
MAX_LAG = 12
acf = {n: panel_autocorrelation(dev, n, max_lag=MAX_LAG, bar_col="month") for n in LABEL_NAMES}

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
lags = np.arange(1, MAX_LAG + 1)
palette = (COLORS["blue"], COLORS["amber"], COLORS["copper"])
for name, color in zip(LABEL_NAMES, palette, strict=True):
    ax.plot(lags, acf[name], "o-", ms=3, lw=1.6, c=color, label=name)
ax.axhline(0, color=COLORS["neutral"], lw=0.8)
ax.set(xlabel="Lag in month-ends", ylabel="Panel autocorrelation")
add_message_title(
    ax,
    "Monthly labels carry weak reversal rather than an overlap decay",
    subtitle="Consecutive labels share no return interval, so every lag drawn is already "
    "overlap-free",
)
ax.legend(loc="lower right", frameon=False)
show_with_alt(fig, "Panel autocorrelation of all three labels against lag in month-ends.")

# 预测期为 h 的标签使用其窗口内实现的 h 个收益；下一个时期的相邻标签会与它共享其中 h−1 个收益。因此，预测期为一个时期时，两者完全没有重叠。
n_rows, n_eff = effective_sample_size(dev, horizon=LABEL_SPAN_MONTHS, bar_col="month")
assert n_eff == n_rows, "a one-month label overlaps nothing, so every row must weigh one"
print(
    f"{PRIMARY_LABEL}: N={n_rows:,}, N_eff={n_eff:,.0f}, ratio {n_eff / n_rows:.4f}; "
    f"autocorrelation {acf[PRIMARY_LABEL][0]:+.4f} at lag one, "
    f"{acf[PRIMARY_LABEL][-1]:+.4f} at lag {MAX_LAG}"
)

# %% [markdown] tags=["results"]
# 开发窗口的 780,882 个公司月份对应 780,882 个有效观测：按月采样的一个月标签与相邻标签不共享任何收益区间，因此平均唯一性为 1，比例为 1.0000。剩余的自相关来自收益过程，而非标签构造：一个月时为 −0.0227，十二个月时为 −0.0045；短期反转 `ST_REV` 已将这种信息作为特征携带。折所需的清除间隔由前瞻窗口决定，这里为一个月。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准下限
#
# 这里只使用一个信号，不作特征工程；仅在开发月份内对照主标签衡量。它是 `setup.yaml` 指定、由 `09_causal_dml.py` 估计其效应的原始动量特征，并完全按数据提供方的排名使用。下一笔记本构造的特征必须超过这一数值；只有在特征出现之前固定的数值才具有可比意义。
#
# 信息系数是同一个月内各交易公司之间信号与结果的秩相关，先按月末逐月计算，再取平均。这是评价排序模型所用的量；若将所有公司月份合并为一个相关系数，回答的就是另一个问题，它会把公司彼此之间的排名与市场逐月变动混在一起。库函数按时间顺序返回该序列，下方的标准误计算依赖这一顺序。
#
# 横截面过窄的月份会产生噪声过大的秩相关，不适合纳入平均，因此低于最低公司数的月份会被排除。最低公司数设为月度公司数中位数的一半，而不是固定数值，因此同一规则也适用于规模不同的股票池。标准误采用 Newey-West 调整，以允许某月信息系数与下月相关；统计结果报告的计数，是实际纳入计算的月末数。

# %%
baseline = dev.drop_nulls([BASELINE_SIGNAL, PRIMARY_LABEL])
min_obs = int(baseline.group_by("timestamp").len()["len"].median() // 2)

ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col=BASELINE_SIGNAL,
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 时间顺序被打乱后，HAC 自协方差就失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=LABEL_SPAN_MONTHS)

# `ic` 每个月末都保留一行，不论横截面大小；低于 `min_obs` 时相关系数为空值。统计量会剔除这些行，因此报告的是其自身实际使用的计数。
print(
    f"Baseline: {BASELINE_SIGNAL} against {PRIMARY_LABEL}, minimum cross-section {min_obs} firms\n"
    f"  month-ends entering the statistic {stats['n_periods']:,} "
    f"of {dev['timestamp'].n_unique()}\n"
    f"  mean IC {stats['mean_ic']:+.5f}, HAC standard error {stats['hac_se']:.5f}\n"
    f"  HAC t {stats['t_stat']:+.2f} on {stats['effective_lags']} Bartlett lags, "
    f"naive t {stats['naive_t_stat']:+.2f}, p {stats['p_value']:.3g}"
)

# %% [markdown] tags=["results"]
# 在全部 312 个开发期月末上，原始动量相对于月度标签的平均信息系数为 +0.04398；横截面至少包含 1,293 家公司。按朴素标准误计算，t 统计量为 +6.89；此处 Newey-West 规则选取 5 个滞后期，多于一个月预测期本身所需的零个滞后期。HAC 统计量为 +6.14，标准误为 0.00716。因此，特征不是与零比较，而是要优于数据已经显著区别于零的 0.04398 平均信息系数；这一基准在任何特征出现前就在此固定。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物与审计记录
#
# 此处写入的每个文件旁边都会保存一份简短的 JSON 记录。后续读者无需打开文件，就能区分文件的不同版本，并查看其内容来源。记录包含摘要——根据文件值计算的短字符串，任一值改变都会使其变化——以及行数、标识行的列、写入文件的笔记本，还有文件所依据的每个文件或数据集的摘要。最后一项会将标签追溯到其所用的数据发布；若没有这项记录，针对刷新后的下载重新运行，看起来就会与使用同一份下载重新运行完全相同。
#
# 首先写出特征面板，因为回测据此为本案例的头寸定价，而且三个标签都从其 `ret` 列派生；两个变体还会记录主标签的摘要，因为它们正是对主标签作变换。

# %%
prices = write_artifact(
    firm_chars.select([*KEYS, "ret", *CHARACTERISTICS]),
    LABELS_DIR / "prices.parquet",
    keys=KEYS,
    written_by="02_labels",
    inputs={"market_data": MARKET_DATA_DIGEST},
)
print(f"prices.parquet: {prices['n_rows']:,} rows, digest {prices['digest']}")

records: dict[str, dict] = {}
for name in LABEL_NAMES:
    derived = {} if name == PRIMARY_LABEL else {PRIMARY_LABEL: records[PRIMARY_LABEL]["digest"]}
    records[name] = write_artifact(
        labels_df.select([*KEYS, name]).drop_nulls(),
        LABELS_DIR / f"{name}.parquet",
        keys=KEYS,
        written_by="02_labels",
        inputs={"prices": prices["digest"], **derived},
    )
    print(f"{name}.parquet: {records[name]['n_rows']:,} rows, digest {records[name]['digest']}")

# %% [markdown]
# 模型阶段使用的训练期和验证期由 `case_studies/utils/cv_window.py` 按标签分别计算，依据是 `config/setup.yaml` 和上方写出的标签文件日期范围；因此，哪些行进入该文件，决定了各时期边界的位置。所有需要这些时期的阶段都会用相同方式推导，而不是读取某个早先笔记本碰巧写出的文件，所以它们不依赖流程的运行顺序。下方单元格会再次运行生成器，并将结果保存到 `config/cv_config.json`，作为这些标签所对应折结构的正式记录，使其变化能够显示在差异中。
#
# 生成器接收的两个时长就是上文区分的两项。`label_buffer` 设置训练窗口与验证窗口之间的间隔。`outcome_horizon` 表示结果在最后一个验证日期之后还要经过多久才确定，并据此决定留出集开始前必须从最后一折中让出多少时间；这里为零，因为每行收益在该行标记的时间戳实现。

# %%
splits = generate_cv_splits(
    labels_df.select("timestamp"),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
    outcome_horizon=OUTCOME_HORIZON,
)
assert len(splits) == int(SETUP["evaluation"]["n_splits"])
assert max(split["val_end"] for split in splits).date() < HOLDOUT_START

BLOCKS = ("train_start", "train_end", "val_start", "val_end")
cv_config = {
    "case_study_id": CASE_STUDY_ID,
    "n_splits": len(splits),
    "train_size": str(SETUP["evaluation"]["train_size"]),
    "val_size": str(SETUP["evaluation"]["val_size"]),
    "holdout_start": HOLDOUT_START.isoformat(),
    "holdout_end": str(SETUP["evaluation"]["holdout_end"]),
    "splits": [
        {"fold": int(split["fold"]), "label_buffer": LABEL_BUFFER}
        | {key: split[key].date().isoformat() for key in BLOCKS}
        for split in splits
    ],
}
cv_path = CASE_DIR / "config" / "cv_config.json"
cv_path.write_text(json.dumps(cv_config, indent=2) + "\n")
last_val = max(split["val_end"] for split in splits).date()
print(f"Saved {display_path(cv_path)}: {len(splits)} folds, validation through {last_val}")

# %% [markdown]
# 第 7.2 节要求用此记录结束标签定义，每个标签一行，并根据上面计算出的数值生成，而非手工填写。

# %%
shared = "cv_window.py, for this label's training and validation periods; the model stages"
readers = {PRIMARY_LABEL: f"{shared}; 03_financial_features.py, to check firm identities match"}
print("\nLabel audit record")
for name in LABEL_NAMES:
    series = dev[name]
    base_rate = (
        f"upper class {series.mean():.3f} of firms"
        if name == CLASS_LABEL
        else f"mean {series.mean():+.5f}, std {series.std():.5f}"
    )
    print(
        f"\n{name}\n  anchor       the adjusted close of the month before the one dating the row"
        f"\n  span         {LABEL_SPAN_MONTHS} month, the month the row is dated by"
        f"\n  resolution   fixed at that month's close, the timestamp the row itself carries;"
        f" monthly bars need no intraday tie-break"
        f"\n  overlap      {LABEL_SPAN_MONTHS - 1} months shared by consecutive rows"
        f"\n  base rate    {base_rate}"
        f"\n  consumed by  {readers.get(name, shared)}"
    )

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，以及应覆盖哪些行
#
# 关于本阶段刚写出的文件有两个问题，而其中的行只能回答一个。第一，列中包含什么：空值有多少、恰好为零的值有多少、极端值离主体分布有多远，以及是否存在常量列。越过阈值只意味着需要补充说明，本身并不能定论：缩尾收益本来就*应该*在边界处聚集，类别标签也本来就会集中。
#
# 第二个问题是覆盖率，需要一个不是标签本身的分母。**参照集合是 `firm_chars`**，也就是面板包含的全部公司月份；理论上，标签可以为其中每一行生成。将一个标签与另外两个比较，会掩盖三个标签同时缺失的月份；将标签与面板比较则不会。
#
# 此处各标签允许缺少多少值，既容易说明，要求也格外严格：**结果预测期为零。** 每行按收益实际发生的月份标记，而不是按结果尚未实现的月份标记，因此不存在延伸到样本末尾之外的前瞻窗口，也不需要等待窗口填满的预热期。对于面板中每个带有收益的公司月份，每个标签都应有一个值；任何缺失值要么来自源数据中的空收益，要么由本阶段造成。

# %%
expected_keys = firm_chars.select(KEYS).unique()
print(
    f"panel: {expected_keys.height:,} (firm, month) keys across "
    f"{expected_keys['symbol'].n_unique()} firms and "
    f"{expected_keys['timestamp'].n_unique()} months\n"
)
for name in LABEL_NAMES:
    written = labels_df.select([*KEYS, name]).drop_nulls()
    render_quality_report(
        quality_report(
            written,
            name=name,
            key_columns=KEYS,
            expected=expected_keys,
            keys=KEYS,
            entity="symbol",
            session="timestamp",
            expected_missing={
                "trailing": (0, "the outcome horizon is zero, so nothing runs off the end")
            },
        )
    )
    print()

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **三个标签都与面板完全覆盖：每个文件中均为 804,530/804,530 个公司月份，没有缺失，也没有意外多出的行。** 这正是结果预测期为零所预期的数量；它值得准确打印出来，因为本来就应当得到这个结果。本书其他案例研究的预测期都会在样本末尾损失观测，并在开始处需要预热；本案例按收益实际发生的月份为每行标记日期，因此没有延伸到样本末尾之外的前瞻窗口，也不需要等待窗口填满。这里若缺少任何一个键，就意味着源数据中的收益为空，或本阶段丢弃了某行；但实际没有这两种情况。
#
# **三个标签中没有任何列越过分布阈值。** 没有常量列，也没有非有限值。缩尾变体由主标签变换而来，键集合与主标签完全一致；相同的覆盖率对此作了验证，而非仅作假定——若变换自身丢了行，计数就会不同。缩尾变体按上方声明的边界进行裁剪，因此其尾部按构造就比原始收益更窄；类别标签因离散化而集中，而零值占比上限设得足够宽松，没有触发。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **先从数据中读取预先构建面板的对齐方式，再据此开展分析。** 将复述过去收益的特征与各个候选滞后期的标签相关起来，可以判断特征记录在公司哪一行结果之前；再次移动已经移动过的面板会产生不易察觉的错误。
# 2. **断言标签只在结果已观测到的位置存在。** 有效行数会把人为制造的尾部与完整数据报告成同一个数字；按每个实体自身的最后一期检查空值率才能区分二者。
# 3. **按某一期交易公司计算的阈值可一次应用于整个样本；沿时间轴计算的阈值则必须在每个训练期内重新估计。** 单月自身的中位数和百分位数只使用该月已有的信息，因此后续月份无法通过这些阈值影响该行。
# 4. **只有前瞻窗口发生重叠时，行数才会夸大证据量。** 每行标签每隔一个衡量期观测一次，可使各行完全独立，因此有效样本量应等于行数本身。这个结果值得核查，因为它是能预先确定答案的情形。
# 5. **应使用设计中指定的信号作为比较基准，而不是选择可用信号中最强的一个。** 后续特征需要超过的数值，只有在特征出现前就已固定，才具有意义。
#
# **已知局限。** 数据发布经过匿名化，且公司轴标识只在每个已发布区块内保持一致，因此这里无法将其与具名证券或公司行动记录核对。收益由数据提供方计算，因此退市处理和股息再投资口径是沿用的，并未核查。标签衡量收盘到收盘的收益，而策略在下一个开盘时成交；本次数据发布没有开盘价，无法衡量二者差异。用于比较的信号只是数据发布所含数十项特征中的一项。
#
# **下一步**：`03_financial_features.py` 会从这些特征构造价值、质量、投资、动量和风险特征，以及它们的综合项和交互项；`04_evaluation.py` 会使用这些标签评估相应特征。
