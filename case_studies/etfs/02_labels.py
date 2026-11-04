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
# <a id="etfs-label-engineering"></a>
#
# # ETF：标签构建
#
# 本案例研究中的每个模型都以该标签为预测目标。标签出错时不会在此处产生警告，却会改变后续所有结果。因此，本 Notebook 定义标签、检查定义、设定特征必须超过的基准，并写出案例研究后续各阶段用于训练和评分的标签文件。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用公式定义前向收益标签：从哪个时点的价格到哪个时点的价格。
# - 检查每个有标签的行是否都在同一标的内拥有完整的前向窗口。
# - 衡量存在重叠的标签包含多少独立信息，并按标签结算日期而非观测日期限制诊断范围，确保其不触及留出集。
# - 在特征工程使用的同一批数据行上，测量一个未经特征加工的信号相对于标签的表现，从而先固定基准，再与后续工作比较。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中位置、前置条件和产物
#
# 第 7 章第 7.2 节。通过 `load_etfs()` 读取拆股和分红调整后的日线（已在 [`01_feasibility_analysis`](01_feasibility_analysis.ipynb) 中验证），并读取声明标签集、预测周期和留出边界的 `config/setup.yaml`。写入 `labels/fwd_ret_21d.parquet` 和 `labels/fwd_ret_5d.parquet`。首先打开这些文件的是 [`05_evaluation`](05_evaluation.ipynb)，它会针对主标签为工程化特征评分；从 `06_linear.py` 起的模型 Notebook 会加载各自训练所用的标签，交叉验证折则根据该标签文件自身的时间线划分。

# %%
"""ETF：标签构建。"""

import math
from datetime import date

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import yaml
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import quality_report, render_quality_report
from case_studies.utils.label_diagnostics import effective_sample_size, panel_autocorrelation
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_etfs
from utils.artifact_specs import resolve_label_horizon
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("etfs")
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# `MAX_SYMBOLS` 和 `START_DATE` 用于缩小标的范围和历史区间，以缩短运行时间；此处两者均未设置。`MIN_SYMBOLS_FOR_DISPERSION` 设定 E 节计算标准差所需的最小横截面标的数。

# %% tags=["parameters"]
MAX_SYMBOLS = None
START_DATE = None
MIN_SYMBOLS_FOR_DISPERSION = 10

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 定义标签的所有数值都来自 `config/setup.yaml`：标签集、预测周期和留出边界。若案例研究声明了 `labels.horizons`，`resolve_label_horizon` 就从中读取；否则回退到交叉验证缓冲区，而此处二者数值相同。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())

PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_NAMES = [PRIMARY_LABEL, *setup["labels"].get("variants", [])]
HORIZONS = {n: int(resolve_label_horizon("etfs", n, setup).rstrip("Dd")) for n in LABEL_NAMES}
HOLDOUT_START = date.fromisoformat(setup["evaluation"]["holdout_start"])
PRIMARY_HORIZON = HORIZONS[PRIMARY_LABEL]
VARIANT_LABEL = LABEL_NAMES[1]

print(
    f"The primary label {PRIMARY_LABEL} is a forward return over {PRIMARY_HORIZON} trading "
    "sessions - the horizon a monthly hold spans, and the one every model here is trained on."
    f"\nThe variant {VARIANT_LABEL} is the same construction over {HORIZONS[VARIANT_LABEL]} "
    "sessions, which is what a weekly hold would need."
    f"\nEverything from {HOLDOUT_START} onward is left for the final test. A row belongs to the "
    "development window only when its forward window closes before that date, not merely when "
    "it is observed before it."
)

# %% [markdown]
# <a id="a-the-learning-task"></a>
#
# ## A. 学习任务
#
# 该假设是横截面的：在固定的高流动性 ETF 范围内，过去两个季度上涨的基金，在接下来的一个月是否会继续排在未上涨基金之前。标签本身是每只 ETF 在与月度持有期相同窗口内的前向收益；使假设具有相对性的，是标签的评分方式：在同一日期对报价 ETF 计算秩相关，而非依据任一基金达到的收益水平。
# `setup.yaml` 将决策频率设为月底收盘，并于下一交易日开盘执行，因此主预测周期为一个交易月。周频变体则检验同一假设在较短持有期内是否仍然有效，这涉及换手和成本。
#
# 标签按每个交易时段采样，而不只在月末采样。这样可以多得到约一个数量级的行数，但相邻行的前向窗口会重叠；F 节会衡量其中有多少独立信息。

# %% [markdown]
# <a id="b-preparation-before-the-label"></a>
#
# ## B. 标签计算前的数据准备
#
# 只有价格序列经过调整、排序且完整时，前向窗口才有意义；先按 `symbol` 再按 `timestamp` 排序，才能让 shift 表示“该 ETF 的下一交易时段”。
#
# 标签在完整价格历史上构建，之后才应用 `eligibility.csv` 中的资格规则——用于 G 节基准信号以及 `03_financial_features` 中可训练面板。这个顺序确保预测周期按交易时段计：$h$ 行 shift 会按照所作用数据框中的行数计数，因此必须在仍保留每个交易时段的数据框上执行。
#
# 面板是不平衡的，这一点从 E 节开始很重要：其中数只 ETF 在历史区间开始后才上市，因此某日期有报价的标的数量并不等于整个标的范围的大小。下方的所有横截面量——包括单日离散程度和秩相关——都根据当天实际有报价的标的计算，并且只有达到一定数量才有意义。
#
# 下方打印的*摘要*是标签所基于价格数据的哈希，计算范围包括该单元读取的 symbol、timestamp 和 close 列。H 节会将其与每个标签文件并列写出，使已保存标签能够追溯到对应的数据下载。

# %%
prices = load_etfs().select(["symbol", "timestamp", "close"]).sort(["symbol", "timestamp"])

if START_DATE is not None:
    prices = prices.filter(pl.col("timestamp") >= date.fromisoformat(START_DATE))
if MAX_SYMBOLS is not None:
    prices = prices.filter(
        pl.col("symbol").is_in(sorted(prices["symbol"].unique().to_list())[:MAX_SYMBOLS])
    )

MARKET_DATA_DIGEST = value_digest(prices, ["symbol", "timestamp", "close"])

per_session = prices.group_by("timestamp").len().sort("timestamp")

print(
    f"{prices['symbol'].n_unique()} ETFs, {len(prices):,} rows, sessions "
    f"{prices['timestamp'].min()} to {prices['timestamp'].max()}"
    f"\n{per_session['len'].item(0)} of them quote on the first session and "
    f"{per_session['len'].item(-1)} on the last, so the cross-section fills in over the history"
    f"\nmarket_data digest: {MARKET_DATA_DIGEST}"
)

# %% [markdown]
# <a id="c-label-construction"></a>
#
# ## C. 构建标签
#
# 以下为两个预测周期共用的一种执行约定：
#
# $$r^{(h)}_{i,t} = \frac{P_{i,t+h}}{P_{i,t}} - 1$$
#
# 其中，$P$ 为复权收盘价，$t+h$ 表示标的 $i$ 之后第 $h$ 个**交易时段**。这是第 7.2 节的收盘到收盘约定。两个标签分别写入 `fwd_ret_21d` 和 `fwd_ret_5d` 列，共用同一个锚点，只在 $h$ 上不同。
#
# 在丢弃任何行之前，会在完整价格序列上同时生成两个记账列：`from_end` 从每个标的最后一个交易时段向前计数，供 D 节使用；`session` 为 K 线向前编号，供 F 节使用。两者都不会写入标签 parquet 文件。


# %%
def forward_return(df: pl.DataFrame, horizon: int, name: str) -> pl.DataFrame:
    """按标的计算从收盘到收盘、跨越 `horizon` 个交易时段的前向收益。"""
    return df.with_columns(
        (pl.col("close").shift(-horizon).over("symbol") / pl.col("close") - 1).alias(name)
    )


labels_df = prices.with_columns(
    (pl.len().over("symbol") - 1 - pl.int_range(pl.len()).over("symbol")).alias("from_end"),
    pl.int_range(pl.len()).over("symbol").alias("session"),
)
for label_name, horizon in HORIZONS.items():
    labels_df = forward_return(labels_df, horizon, label_name)

print(f"Constructed {', '.join(LABEL_NAMES)}")

# %% [markdown]
# <a id="d-window-validity"></a>
#
# ## D. 窗口有效性
#
# shift 总会返回某个值；关键是它是否真的是标签所声称的量。以下四项性质都必须成立，而且每项在失败时都不会自动报错，因此下方单元通过 `assert` 检查：
#
# 1. 前向窗口不完整的行必须为空，不能有值。
# 2. 任何有标签的窗口都不能跨越数据缺口。容差由实际日历推导，而非调参得到：每周 5 个交易日时，$h$ 个交易时段约覆盖 $7h/5$ 个日历日，另加一周以容纳交易所假期。
# 3. 标签不能从一个标的跨到下一个标的。带标签的行数应等于 K 线行数减去每个标的的 $h$ 行；只有当每个窗口都在其起始标的内部结束时，这一关系才成立。
# 4. 离散标签不能由空收益生成。这里两个标签都是连续值，因此此项检查的是它们的数据类型。
#
# 性质 2 按日历日测量窗口，因此能发现一周或更长的数据缺口，但无法发现单个交易时段缺失。若要精确统计交易时段数，需要交易所日历。

# %%
for label_name, horizon in HORIZONS.items():
    tol = math.ceil(horizon * 7 / 5) + 7
    # 为性质 2 计算前向窗口实际跨越的日历日数。
    spanned = labels_df.with_columns(
        (pl.col("timestamp").shift(-horizon).over("symbol") - pl.col("timestamp"))
        .dt.total_days()
        .alias("_span")
    )
    tail = spanned.filter(pl.col("from_end") < horizon)
    labelled = spanned.drop_nulls(label_name)

    # 1.
    assert tail[label_name].null_count() == tail.height, f"{label_name}: valued incomplete window"
    # 2.
    assert labelled.filter(pl.col("_span") > tol).height == 0, f"{label_name}: window gap"
    # 3.
    assert labelled.height == len(prices) - horizon * prices["symbol"].n_unique(), (
        f"{label_name}: label crosses a symbol boundary"
    )
    # 4.
    assert labels_df.schema[label_name] == pl.Float64, f"{label_name}: unexpected dtype"

    spans = labelled["_span"]
    print(
        f"{label_name}: {labelled.height:,} labelled rows, spans {spans.min()}-{spans.max()}d "
        f"against a {tol}d tolerance, {tail.height:,} tail rows null"
    )

# %% [markdown]
# 断言会在失败时停止运行，但不会显示每个标签具体在哪里结束；下图会展示这一点。将各标的最后一个交易时段记为位置零，带标签的标的比例会在最后 `horizon` 个位置内恰好降至零，而在此前保持为 1。

# %%
profile = (
    labels_df.filter(pl.col("from_end") <= max(HORIZONS.values()) + 3)
    .group_by("from_end")
    .agg([pl.col(n).is_not_null().mean().alias(n) for n in LABEL_NAMES])
    .sort("from_end")
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for label_name, color in zip(LABEL_NAMES, (COLORS["blue"], COLORS["amber"]), strict=True):
    ax.step(
        profile["from_end"],
        profile[label_name],
        where="mid",
        color=color,
        linewidth=2,
        label=f"{label_name} (h={HORIZONS[label_name]})",
    )
ax.set_xlabel("Sessions from the end of each symbol's series")
ax.set_ylabel("Share of symbols with a non-null label")
ax.set_ylim(-0.05, 1.08)
add_message_title(
    ax,
    "Each label goes null over exactly its own horizon of tail sessions",
    subtitle="Position 0 is each symbol's last session, so time runs right to left",
)
ax.legend(loc="center left", frameon=False)
show_with_alt(
    fig,
    "Two step curves against sessions counted back from the end of each symbol's series. The "
    "share of symbols carrying a non-null label is zero at the tail and jumps to one at "
    "position 5 for the 5-session label and at position 21 for the 21-session label, so each "
    "goes null over exactly as many tail sessions as its own horizon.",
)

# %% [markdown]
# <a id="e-distribution-and-base-rate"></a>
#
# ## E. 分布和基准比例
#
# 标签的数值尺度是什么？它随时间是否足够稳定，使模型在一种状态下拟合后，在另一种状态下仍测量同一数量？从本节到 G 节的所有计算都只使用**开发窗口**，并按标签结算日期而非观测日期进行切分。在留出集开始前一周观测到的行，其前向窗口可能在留出集内结束，因此该行属于留出集；若按观测日期筛选，它就会被错误地保留下来。标签文件本身保留所有行，只有诊断计算受此限制。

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
# 两个标签以相同分箱绘制在同一坐标轴上，因此可直接比较其形状。需要关注的是：跨越 $h$ 个交易时段的标签，其宽度应约为单时段标签的 $\sqrt{h}$ 倍；图例中列出了各自的标准差。

# %%
bins = np.linspace(-0.20, 0.20, 61)
std = {n: dev[n][n].std() for n in LABEL_NAMES}
ratio = std[PRIMARY_LABEL] / std[VARIANT_LABEL]
theory = math.sqrt(PRIMARY_HORIZON / HORIZONS[VARIANT_LABEL])

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
fills = {VARIANT_LABEL: dict(color=COLORS["amber"], alpha=0.55)}
fills[PRIMARY_LABEL] = dict(color=COLORS["blue"], histtype="step", linewidth=2)
for label_name in (VARIANT_LABEL, PRIMARY_LABEL):
    ax.hist(
        dev[label_name][label_name].to_numpy(),
        bins=bins,
        density=True,
        label=f"{label_name} (std {std[label_name]:.3f})",
        **fills[label_name],
    )
ax.axvline(0, color=COLORS["neutral"], linestyle="--", linewidth=0.8)
ax.set_xlabel("Forward return; the bins span -20% to +20% and a thin tail falls outside")
ax.set_ylabel("Density")
add_message_title(
    ax,
    "Both labels scale with the square root of their horizon",
    subtitle="Identical bins, development window; each label's standard deviation is in the legend",
)
ax.legend(loc="upper left", frameon=False)
show_with_alt(
    fig,
    "Two forward-return distributions on identical bins, centred on zero. The 5-session label "
    "is a tall narrow filled histogram peaking near density 26, and the 21-session label a "
    "lower, much wider outline peaking near 13 and still visible at plus and minus 0.15.",
)

# %% [markdown]
# 第二个稳定性问题涉及模型进行排序的收益离散程度。横截面模型根据其对某日标的排序质量评分，因此该排序获得的收益取决于标的当日的收益差距：离散程度扩大一倍时，相同的信息系数会带来两倍收益。
#
# 先在每个日期内跨标的测量离散程度，再对全年各日数值取平均。

# %%
daily_dispersion = (
    dev[PRIMARY_LABEL]
    .group_by("timestamp")
    .agg(pl.col(PRIMARY_LABEL).std().alias("dispersion"), pl.len().alias("n_symbols"))
    .filter(pl.col("n_symbols") >= MIN_SYMBOLS_FOR_DISPERSION)
)
annual = (
    daily_dispersion.with_columns(pl.col("timestamp").dt.year().alias("year"))
    .group_by("year")
    .agg(pl.col("dispersion").mean().alias("dispersion"))
    .sort("year")
)
peak = annual.sort("dispersion", descending=True).row(0, named=True)
median_disp = annual["dispersion"].median()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.bar(annual["year"], annual["dispersion"], color=COLORS["blue"], width=0.7)
ax.axhline(median_disp, color=COLORS["copper"], linestyle="--", linewidth=1.2, label="median year")
ax.set_xticks(annual["year"].to_list()[::2])  # 使用整数年份刻度，而非浮点轴
ax.set_xlabel("Year")
ax.set_ylabel("Mean daily cross-sectional std")
add_message_title(
    ax,
    "Cross-sectional dispersion is far from constant",
    subtitle="Spread across symbols within a date, averaged over the year",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(
    fig,
    "One bar per year of the mean daily cross-sectional standard deviation, against a dashed "
    "line at the median year near 0.039. The bars run from about 0.030 to 0.067, with the two "
    "tallest in 2008 and 2020 and no trend between them.",
)

print(
    f"scale: std ratio {ratio:.2f} against {theory:.2f} under root-horizon scaling; "
    f"dispersion peaks at {peak['dispersion']:.1%} in {peak['year']:.0f} "
    f"against a {median_disp:.1%} median year"
)

# %% [markdown] tags=["results"]
# 在开发窗口内，月频标签的标准差为 0.0612，周频标签为 0.0311，二者之比为 1.97，接近按预测周期平方根缩放得到的 2.05。横截面离散程度并不恒定：2008 年达到 6.7% 的峰值，而年度中位数为 3.9%。

# %% [markdown]
# <a id="f-overlap-and-effective-sample-size"></a>
#
# ## F. 窗口重叠与有效样本量
#
# 对跨多个交易时段的标签进行日频采样，会使相邻行共享大部分前向窗口，因此行数会高估样本实际包含的信息量。下方进行两项测量：重叠衰减的速度，以及考虑重叠后行数所对应的有效信息量。`effective_sample_size` 按单个标的分别应用第 7.2 节的平均唯一性权重，因为只有同一标的自身的窗口会相互重叠。
#
# 跨越 $h$ 个交易时段的标签由其窗口内实现的 $h$ 个收益组成；晚一个交易时段计算的标签会与之共享其中 $h-1$ 个收益。因此，平均唯一性趋近于 $1/h$，有效样本量趋近于 $N/h$。
#
# 两项测量都按 `session` 计算滞后，这是标签构建所依据的网格；不按进入 `dev` 的行位置计算。K 线缺失时，保留下来的行会跨过该缺口闭合窗口，从而使没有共享任何收益的两个窗口被误计为只相隔一个交易时段。

# %% [markdown]
# 下图汇总整个面板，展示窗口重叠衰减的速度，使结果反映标签本身，而非某一只 ETF。

# %%
max_lag = PRIMARY_HORIZON + 4
acf = panel_autocorrelation(dev[PRIMARY_LABEL], PRIMARY_LABEL, max_lag=max_lag, bar_col="session")
n_rows, n_eff = effective_sample_size(
    dev[PRIMARY_LABEL], horizon=PRIMARY_HORIZON, bar_col="session"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ax.bar(np.arange(1, max_lag + 1), acf, color=COLORS["blue"], width=0.7)
ax.axhline(0, color=COLORS["neutral"], linewidth=0.8)
ax.axvline(
    PRIMARY_HORIZON,
    color=COLORS["copper"],
    linestyle=":",
    linewidth=1.5,
    label=f"lag {PRIMARY_HORIZON} = horizon",
)
ax.set_xlabel("Lag (trading sessions)")
ax.set_ylabel("Panel autocorrelation")
add_message_title(
    ax,
    "Overlap decays to zero by the horizon",
    subtitle=f"{PRIMARY_LABEL} pooled across the panel, development window",
)
ax.legend(loc="upper right", frameon=False)
show_with_alt(
    fig,
    "Bars of panel autocorrelation against lag in trading sessions, falling almost in a "
    "straight line from about 0.94 at lag 1 to zero at lag 21, where a dotted vertical line "
    "marks the label horizon. Beyond that lag the bars sit at zero.",
)

print(
    f"{PRIMARY_LABEL}: N={n_rows:,} N_eff={n_eff:,.0f} ({n_eff / n_rows:.2%} of N, against "
    f"{1 / PRIMARY_HORIZON:.2%} for windows that overlap as fully as this one)"
)
print(f"  autocorrelation at lag one {acf[0]:.3f}, at the horizon {acf[PRIMARY_HORIZON - 1]:.3f}")

# %% [markdown] tags=["results"]
# 月频标签在开发窗口内有 418,362 行，对应 20,017 个有效观测，占总行数的 4.78%；对于重叠程度如此高的窗口，理论比例为 4.76%。面板自相关从滞后 1 时段的 0.942 降至完整预测周期处的 -0.019。

# %% [markdown]
# <a id="g-baseline-floor"></a>
#
# ## G. 基准下限
#
# 在开发窗口内，使用一个信号对主标签进行评估：假设中提到的原始动量，不做任何特征工程。先测量它，才能使后续改进比较保持诚实，因为每个工程化特征都要与一个在其产生之前已经固定的数值比较。
#
# 该信号采用与后续所有特征相同的方式评分。IC 是横截面秩相关——即某日期动量对 ETF 的排序与这些 ETF 最终前向收益排序之间的相关性——先逐日计算，再跨日期求平均。标准误经过 HAC 调整，因为 IC 序列继承了标签窗口的重叠，相关日期不能算作独立证据。

# %% [markdown]
# 基准信号与特征使用相同的数据行进行测量：`03_financial_features` 只保留 `(symbol, year)` 对出现在 `eligibility.csv` 中的特征行，因此此处也执行相同的半连接。

# %%
LOOKBACK = 126  # 两个季度，即假设中指定的动量窗口

eligibility = pl.read_csv(CASE_DIR / "eligibility.csv").select(
    "symbol", pl.col("eligible_year").alias("_year")
)
baseline = (
    dev[PRIMARY_LABEL]
    .with_columns(
        (pl.col("close") / pl.col("close").shift(LOOKBACK).over("symbol") - 1).alias("momentum")
    )
    .drop_nulls("momentum")
    .with_columns(pl.col("timestamp").dt.year().alias("_year"))
    .join(eligibility, on=["symbol", "_year"], how="semi")
    .drop("_year")
)

# %% [markdown]
# 某日符合资格的 ETF 数量决定该日能否评分：少数标的之间的秩相关只是噪声，因此少于下方最小数量的日期不会计入 IC 序列。下限设为横截面中位数的一半，而非固定数量，以便在不同规模的标的范围中含义一致。图中展示规则在每个日期留下多少只 ETF 可供排序，以及哪些日期未达下限。

# %%
eligible_per_date = baseline.group_by("timestamp").len().sort("timestamp")
min_obs = int(eligible_per_date["len"].median() // 2)
scored = eligible_per_date.filter(pl.col("len") >= min_obs)

dates = eligible_per_date["timestamp"].to_numpy()
counts = eligible_per_date["len"].to_numpy()

fig, ax = plt.subplots(figsize=FIGSIZE["single_wide"])
ax.step(dates, counts, where="post", color=COLORS["blue"], linewidth=2, label="eligible ETFs")
ax.axhline(
    min_obs, color=COLORS["copper"], linestyle="--", linewidth=1.2, label=f"minimum, {min_obs}"
)
ax.fill_between(
    dates, 0, min_obs, where=counts < min_obs, color=COLORS["copper"], alpha=0.3, step="post"
)
ax.set_ylim(0, None)
ax.set_xlabel("Date")
ax.set_ylabel("Eligible ETFs quoting")
# 这里进行计算而非断言：当前资格筛选下没有日期低于下限，因此若将副标题写成固定值，就会承诺绘制图中实际不存在的阴影区域。
_short = int((counts < min_obs).sum())
add_message_title(
    ax,
    "The eligible cross-section more than doubles over the sample",
    subtitle=(
        f"{_short} dates fall below the minimum and contribute nothing to the IC series"
        if _short
        else "Every date carrying an eligible cross-section clears the minimum and is scored"
    ),
)
ax.legend(loc="lower right", frameon=False)
show_with_alt(
    fig,
    "A step line of eligible ETFs quoting on each date, rising from about 47 at the start of "
    "2007 to about 96 by 2018 and flat afterwards, against a dashed line at the minimum of 44. "
    "The line is above the minimum on every date it covers.",
)

print(
    f"{eligible_per_date.height:,} dates carry an eligible cross-section; {scored.height:,} of "
    f"them reach {min_obs} ETFs and are scored, from {scored['timestamp'].min()} to "
    f"{scored['timestamp'].max()}"
)

# %%
ic = cross_sectional_ic_series(
    baseline,
    baseline,
    pred_col="momentum",
    ret_col=PRIMARY_LABEL,
    date_col="timestamp",
    entity_col="symbol",
    min_obs=min_obs,
).sort("timestamp")  # 若时间顺序被打乱，HAC 自协方差将失去意义
stats = compute_ic_hac_stats(ic, ic_col="ic", label_horizon=PRIMARY_HORIZON)

print(
    f"Baseline: {LOOKBACK}-session momentum vs {PRIMARY_LABEL}, min cross-section {min_obs}, "
    f"eligible panel {baseline.height:,} rows"
)
print(
    f"  mean IC {stats['mean_ic']:.4f} over the {stats['n_periods']:,} scored dates, "
    f"{ic.height - stats['n_periods']:,} of the {ic.height:,} left out as too thin"
)
print(
    f"  HAC t {stats['t_stat']:.2f} (Bartlett, {stats['effective_lags']} lags), "
    f"naive t {stats['naive_t_stat']:.2f}, p {stats['p_value']:.3f}"
)

# %% [markdown] tags=["results"]
# 在时点合格面板上——`03_financial_features` 在该面板上构建特征，`05_evaluation` 也在该面板上评分——原始动量对月频标签的平均 IC 为 0.0266，基于达到 44 只 ETF 下限的 4,257 个日期计算。现在每个包含合格横截面的日期都达到该下限，因此序列从首次可测量动量的日期开始评分。朴素标准误将该 IC 对应的 t 统计量估为 5.06；HAC 标准误给出 1.44，p 值为 0.150。特征必须超过第二个数值，而该信号没有做到：两个 t 统计量之间的差异来自相邻月度窗口重叠，而非额外证据。

# %% [markdown]
# <a id="h-artifacts-and-the-audit-record"></a>
#
# ## H. 产物和审计记录
#
# 每个标签写入 `labels/<name>.parquet`，旁边配有一个小型 JSON 文件，记录标签的*摘要*（内容哈希）、行数、键列，以及生成该标签所用价格数据的摘要。若使用不同下载数据运行两次，会写入相同文件名但产生不同摘要，因此已保存的标签能够追溯到其数据来源。
#
# 建模阶段使用的交叉验证折根据此文件的时间线推导，因此哪些行写入该文件，也决定了各折边界的位置。
#
# 第 7.2 节要求通过记录决策事项来完成标签定义：锚点价格、预测周期、结果结算时间、相邻行共享的前向窗口比例，以及基准比例。下表每个标签占一行，最后一列注明首先打开该文件的 Notebook：月频标签由 `05_evaluation` 打开并用于特征评分；周频变体则由潜在因子 Notebook 首先打开，它也是模型训练使用的第二个标签。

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

# %%
audit = pl.DataFrame(
    [
        {
            "label": label_name,
            "anchor": "adjusted close at t",
            "horizon": f"{horizon} sessions",
            "resolves": f"close of session t+{horizon}",
            "overlap": f"{horizon - 1} sessions",
            "mean": round(dev[label_name][label_name].mean(), 4),
            "std": round(dev[label_name][label_name].std(), 4),
            "first reader": "05_evaluation" if label_name == PRIMARY_LABEL else "11a_pca",
        }
        for label_name, horizon in HORIZONS.items()
    ]
)
audit

# %% [markdown]
# <a id="what-the-labels-hold-and-what-they-owe"></a>
#
# ## 标签包含什么，以及它们应覆盖什么
#
# 对刚写出的文件有两个问题，单凭其中的数据行无法回答。第一个问题是各列的分布情况：空值、恰好为零的比例、极值与主体分布的距离，以及是否存在常数列。若某项指标越过阈值，需要作出解释；阈值本身不会自动得出结论。
#
# 第二个问题是覆盖率，需要使用标签之外的分母。**参考基准是 `prices`**：即标的范围内 ETF 实际发生交易的所有时段，也是理论上可计算前向收益的全部时段。将一个标签与另一个标签比较，会掩盖二者同时缺失的时段；与价格面板比较则不会。
#
# 单凭百分比无法作出判断，因此每个标签都会先声明其合理缺失的范围，再打印覆盖率数值。在某标的历史记录最后 `horizon` 个交易时段内，前向收益本来就不应有值，因为用于结算标签的价格已超出样本末尾。该范围按标的分别计算，因此晚上市或早退市的基金只依据自身日期判定。最终审核要检查的是剩余缺口：在标的自身有效区间内缺失、且无法用预测周期解释的键。

# %%
expected_keys = prices.select(["symbol", "timestamp"]).unique()
print(
    f"price panel: {expected_keys.height:,} traded (symbol, session) keys across "
    f"{expected_keys['symbol'].n_unique()} funds and "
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
# ### 验收
#
# **两个标签都完整，覆盖缺口完全由预测周期造成。** 价格面板包含 100 只基金、5,031 个交易时段，共有 470,662 个实际交易键。`fwd_ret_21d` 覆盖其中的 99.55%，`fwd_ret_5d` 覆盖 99.89%；所有缺失键都位于基金最后一个交易时段之后，100 只基金各自缺失的时段数恰好等于对应标签周期（21 或 5），没有任何基金超出该范围。**所有缺失都有机制可解释，也没有生成面板中不存在的数据。** 两个覆盖率不同，是因为较长预测周期会按比例多损失样本末尾的历史；这是选择预测周期所付出的代价，而非数据本身的问题。
#
# **两个标签均没有任何列越过分布阈值。** 二者都不是常数列，没有非有限值，也没有集中在零附近的情况——这些条件都已在上方无条件标记，但均未出现。日频前向股票收益几乎不会恰好为零，而且具有厚尾；这两个标签正体现了这一点。此处未进行缩尾处理，模型阶段会自行决定如何处理尾部。
#
# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **用可交易价格的公式定义标签：**从哪个时点的哪种价格，到哪个时点的哪种价格。这样才能与实际负责成交的回测流程核对。
# 2. **用断言检查前向窗口。** D 节中的每项性质若不成立，都可能不报错却留下看似合理的数值：本应为空的尾部被填入数据、窗口跨越数据缺口，或标签跨越两个标的。
# 3. **按标签结算时间切分开发窗口。** 留出集开始前观测到、但在留出集内才结算的行属于留出集；按观测日期筛选会错误地将其保留在开发集内。
# 4. **计算行中实际包含的信息量。** 重叠窗口使行数无法准确代表证据量；有效样本量衡量扣除重叠后还剩多少信息。折之间的清洗间隔是另一项量，由前向窗口决定：$N_{eff}$ 会随采样密度和面板长度变化，而间隔始终等于预测周期。
# 5. **在构建特征前、并在与特征评分相同的行上确定基准下限。** 若基准在比特征覆盖范围更广的标的集合上测量，下限就会设错；横截面太小、无法排序的日期也不应计入任一方。
#
# **已知限制。** 收盘到收盘收益不同于回测中的下一开盘执行，本 Notebook 未测量两者差距；标的范围是固定的回溯列表，带有 `01_feasibility_analysis` 所记录的幸存者偏差；基准仅包含一个信号和一个回看周期。
#
# **下一步**：`03_financial_features.py` 会在相同的合格面板上构建特征矩阵；`05_evaluation.py` 是第一个打开这些标签文件的 Notebook，并会针对主标签为这些特征评分。
