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
# <a id="us-firm-characteristics-feature-engineering"></a>
#
# # 美国公司特征：特征工程
#
# 本笔记本为横截面因子研究组装模型矩阵。输入是 Chen-Pelger-Zhu 发布的特征面板，该面板已完成横截面排名变换；输出为 `features/financial.parquet`，其键使用持续有效的匿名公司轴标识，而 `02_labels` 也以此标识为标签的键。
#
# 由于输入特征已经排名，本笔记本不拟合任何模型，也不回看历史。它新增的每一列都是*同一行*其他列的函数。因此，第 D 节的时点约束格外有力，也很容易验证：排除留出期后重建面板，所有留出期之前的值都会完全一致；第 D.3 节会对此作断言。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 阅读特征登记表，了解各特征家族预计承载哪些信息，以及这些信息何时可知。
# - 区分数据提供方的更新口径和本笔记本计算的窗口，并且只审计本笔记本能够审计的部分。
# - 构建综合特征和交互特征，不引入拟合变换。
# - 通过重建并比较来验证时点约束，而不是只在说明文字中作出断言。
# - 生成带有摘要侧车文件的键控产物，供下一阶段读取。
#
# <a id="book-reference-prerequisites-and-artifacts"></a>
#
# ## 书中对应内容、前置条件和产物
#
# 第 8 章第 8.4 节（情境特征与慢变特征）。
#
# | | |
# |---|---|
# | 前置内容 | [`02_labels`](02_labels.ipynb)——标签面板及其公司身份 |
# | 读取 | `load_firm_characteristics()`；仅在核对键时读取 `labels/fwd_ret_1m.parquet` |
# | 写入 | `features/financial.parquet` + `financial.parquet.digest.json` |
# | 读取方 | [`04_evaluation`](04_evaluation.ipynb) 及其下游建模阶段 |
#
# 特征*筛选*——信息系数、HAC 不确定性和错误发现控制——不在此处进行，而由 `04_evaluation` 负责。该阶段会围绕相关性，综合三方面为每个特征作出判断：考虑月度重叠后相关性的置信程度、相关性符号能否在滚动前推各折间保持一致，以及同时检验了多少项特征。若在此处将裸相关系数作为构造过程的附加结果，它不包含这些信息。

# %%
"""美国公司特征：特征工程。"""

from datetime import date

import polars as pl
import yaml

from case_studies.utils.artifact_digest import value_digest, write_artifact
from case_studies.utils.artifact_quality import (
    label_universe,
    quality_report,
    render_quality_report,
)
from case_studies.utils.feature_engineering import (
    assert_values_agree,
    families_from_config,
    plot_coverage_through_time,
    plot_cross_sectional_dispersion,
    plot_feature_distributions,
    plot_persistence,
    plot_redundancy_clusters,
    plot_timing_contract,
    register_frame,
    warmup_audit,
)
from case_studies.utils.warning_policy import apply_notebook_warning_policy
from data import load_firm_characteristics
from utils.paths import display_path, get_case_study_dir

apply_notebook_warning_policy()

CASE_DIR = get_case_study_dir("us_firm_characteristics")
FEATURES_DIR = CASE_DIR / "features"
LABELS_DIR = CASE_DIR / "labels"

# %% [markdown]
# 正式运行时两个日期参数都设为 `None`，并从 `setup.yaml` 读取时间窗口；CI 会覆盖日期以缩短窗口。这里不设置公司数上限：下方每个家族都依赖横截面，限制横截面会改变排名，而非只缩短运行时间。

# %% tags=["parameters"]
START_DATE = None
END_DATE = None

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 窗口、登记表、标签名称和留出边界都在 `config/setup.yaml` 中声明，并在此处绑定。若在笔记本中重新填写窗口，就会为一个登记表、预热审计和时点图都必须遵循的决策引入第二个事实来源。

# %%
setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
FAMILIES = families_from_config(setup)
WINDOW = setup["features"]["window"]
PRIMARY_LABEL = setup["labels"]["primary"]
HOLDOUT_START = date.fromisoformat(str(setup["evaluation"]["holdout_start"]))
PERIODS_PER_YEAR = setup["evaluation"]["periods_per_year"]

WINDOW_START = date.fromisoformat(START_DATE) if START_DATE else WINDOW["start"]
WINDOW_END = date.fromisoformat(END_DATE) if END_DATE else WINDOW["end"]

# 面板键，以及每项按日期计算的统计量所使用的分组维度。
ENTITY = "symbol"
PANEL_KEY = ["symbol", "timestamp"]

# 两项特征的排名若如此接近，就会在 F5 中被视作同一份证据。
# 这只是帮助阅读树状图的工具，而非筛选规则：此层级不会删除任何特征，这里不会，其他任何地方也不会。`04_evaluation` 会根据自己的相关矩阵决定保留哪些特征。
REDUNDANCY_CUT = 0.7

# 下方每张表都应完整阅读。Polars 默认只显示十行，并将字符串单元格截断到 32 个字符，这会隐藏登记表中的三个家族并截短最长的失效模式，因此这两个显示上限都按登记表实际内容设置。
WIDEST_REGISTER_CELL = max(len(str(v)) for row in register_frame(FAMILIES).iter_rows() for v in row)
pl.Config.set_tbl_rows(max(50, len(FAMILIES)))
pl.Config.set_fmt_str_lengths(WIDEST_REGISTER_CELL)

print(f"Feature window: {WINDOW_START} to {WINDOW_END}, both months included.")
print(f"Register: {len(FAMILIES)} families - the whole of what the matrix may contain.")
print(f"Primary label: {PRIMARY_LABEL}, the one-month forward return Section E keys against.")
print(f"Holdout: {HOLDOUT_START} onward. In the artifact, and in D and E's integrity checks.")
print("  Section F, where a reader forms a view of the feature set, reads only what precedes it.")
print(f"Decision dates per year: {PERIODS_PER_YEAR}, which is how far F6 runs its lag axis.")

# %% [markdown]
# <a id="a-what-the-thesis-says-should-carry-information"></a>
#
# ## A. 理论认为哪些因素应承载信息
#
# 该理论关注横截面，并包含六项主张：在数据每月覆盖的数千家公司中，相对于基本面估值较低、盈利能力较强、资产扩张没那么激进、并呈现趋势的公司，后续收益更高；这一排序还要结合风险和流动性状态来解读，以判断其中多少部分可以交易。
#
# 下方登记表在 `config/setup.yaml::features.families` 中声明，而不写在此处；理由与标签名称和留出边界相同：它定义了特征集*是什么*，而只保存在笔记本中的声明无法被测试、后续阶段或比较两次运行差异的人读取。
#
# 登记表分为两部分。第一部分说明各家族**何时**可知，决定特征能否使用；第二部分说明特征**为何**应承载信息，这是后续流程要检验的主张。
#
# 这里的一个**bar**就是一个月，因为面板是月度数据：回看 12 个 bar 即一年窗口；滞后 6 个 bar 表示从数值所描述的时期到允许读取它的决策时点之间相隔六个月。这两列中，决定是否存在前视信息的是 `lag`，其定义有完整来源依据——数据发布说明了更新口径，例如年频变量在 12 月财年末之后，于次年 6 月末发布。`lookback` 的来源依据则不完整：数据发布未说明每项特征各自的估计窗口。若某项特征名称中注明自身窗口，就采用该窗口（`r36_13` 表示回看第 36 至第 13 个月）；否则登记表中的窗口长度就是一次数据提供方观测的跨度。第 B 节说明由此产生的含义，第 D 节只审计本笔记本能够审计的部分。

# %%
register_frame(FAMILIES).select(
    ["family", "role", "inputs", "lookback (bars)", "lag (bars)", "frame", "representation"]
)

# %% [markdown]
# 第二部分是具体的假设。`driver hypothesis` 说明该家族预计会对后续收益作出什么判断；`failure mode` 则说明该判断最可能在哪些情况下出错。它们都在任何测量之前写在此处，以便后续阶段若未发现信息，仍有明确的替代解释可供权衡，而不只是面对一个需要解释的空结果。

# %%
register_frame(FAMILIES).select(["family", "driver hypothesis", "failure mode"])

# %% [markdown]
# <a id="b-inputs-and-their-observability"></a>
#
# ## B. 输入及其可观测性
#
# `load_firm_characteristics(split="all")` 返回已发布的面板：每家公司月份一行，包含 46 项特征、已实现收益和作者提供的拆分标签。本笔记本只使用 46 项特征和面板键，不使用 `ret`——标签面板由 `02_labels` 构建；在此读取已实现收益会把结果泄漏到特征矩阵中。
#
# **公司身份是承载关键关系的输入，必须正确恢复。** 数据发布包含三个三维数组区块，维度依次为日期、公司和特征；在每个区块内，公司轴固定，因此轴上位置 *j* 在各日期都对应同一家公司。`symbol` 保存的就是该位置；由于归档文件没有提供区块之间的映射，每个区块的位置编号都会偏移。`02_labels` 也以此身份为标签设键。
#
# 公司身份并不是某行在当月横截面中的位置。只有收益存在时，公司才会出现在当月数据中；因此，将数组摊平成每家公司月份一行的面板后，各月份的行数不同，公司进入或退出时位置编号也会重新排列。若以该位置为矩阵的键，它看起来像标识符，却无法连接到标签，而且过程不会报错——因此第 E 节会断言该连接与标签面板一致。
#
# **对于已排名发布的面板，“可观测性”意味着什么。** 数据提供方在发布面板前计算了各特征的窗口，并应用自身的发布口径；而且只发布完整样本。由此产生两项后果，也限制了第 D 节能够得出的结论。滚动窗口产生的前导空值已由上游删除，因此本面板无法为登记表中的窗口提供证据。本笔记本也不需要另行规定已发布列的空值处理方式，因为这些列没有空值——第 E 节会通过断言验证这一点，而非预先假定。

# %%
firm_chars = load_firm_characteristics(split="all").with_columns(pl.col("timestamp").cast(pl.Date))
firm_chars = firm_chars.filter(
    pl.col("timestamp").is_between(pl.lit(WINDOW_START), pl.lit(WINDOW_END))
)

CONSUMED = ["timestamp", "symbol", "ret", "split"]
RELEASED = [c for c in firm_chars.columns if c not in CONSUMED]

print(f"Loaded {len(firm_chars):,} firm-months over {firm_chars['timestamp'].n_unique()} months")
print(f"Period {firm_chars['timestamp'].min()} to {firm_chars['timestamp'].max()}")
print(f"Persistent anonymous firms: {firm_chars['symbol'].n_unique():,}")
print(f"Released characteristics consumed: {len(RELEASED)}")

# %% [markdown]
# <a id="what-the-released-panel-actually-contains"></a>
#
# ### 已发布面板的实际内容
#
# 下表列出了全部输入：数据发布提供的每项特征，以及登记表模式将其归属的家族。这里使用的是数据提供方自己的缩写；本笔记本后续会单独使用其中若干项，值得先了解它们的含义。
#
# `BEME` 是账面权益与市场权益之比，是经典的低估值指标；市场定价低于公司账面资产价值时，该值较高。`CF2P` 是现金流与价格之比，`E2P` 是收益与价格之比，它们从两条不同的会计项目考察同一个问题。`PROF` 是毛利率，`ROE` 是净资产收益率，分别衡量公司利用所持资产创造收益的能力。`LME` 是市场权益对数，表示规模。`IdioVol` 是公司收益中无法由市场暴露解释部分的波动率。`r12_2` 是从 12 个月前到 2 个月前的累计收益，`r12_7` 则是从 12 个月前到 7 个月前的累计收益：两者都约衡量一年期动量，并跳过最近一个月，因为近期收益更容易反转而非延续。

# %%
MEMBERS = {family.name: [c for c in RELEASED if family.matches(c)] for family in FAMILIES}

pl.DataFrame(
    [
        {"family": name, "n": len(columns), "the release's names": ", ".join(sorted(columns))}
        for name, columns in MEMBERS.items()
        if columns
    ]
)

# %% [markdown]
# <a id="c-feature-construction"></a>
#
# ## C. 特征构造
#
# 分为三个小节；它们都不拟合参数，也不读取其他行。

# %% [markdown]
# <a id="c1-the-released-characteristics-carried-through-unchanged"></a>
#
# ### C.1 原样保留已发布特征
#
# 46 项特征在发布前已完成横截面排名变换，并映射到登记表中 `representation` 所记录的对称区间；第 E 节会列出它们实际覆盖的范围。这里按原样保留这些特征。再次排名会对已排名的量重复进行横截面变换；对有界排名计算滚动 z-score，得到的也只是排名的统计量，而非公司的统计量。

# %%
features = firm_chars.select(PANEL_KEY + RELEASED)
print(f"Released characteristics carried through: {len(RELEASED)}")

# %% [markdown]
# <a id="c2-within-family-and-cross-family-composites"></a>
#
# ### C.2 家族内及跨家族综合特征
#
# 七个等权均值：每个会计特征家族各一个、两个 12 个月动量特征的均值一个，以及三个跨家族配对均值。对排名取平均可以抵消特征自身的噪声，同时保留各成员的量级，因此综合特征可与参与平均的列进行比较。
#
# 每行的均值除以该行实际存在的成员数，而非家族总成员数，因此只有所有成员都为空时综合特征才为空。本次数据发布的面板完整，这一区别不会影响结果；如此编写是为了让同一段代码在其他不完整发布中仍计算综合值，而非只取碰巧已发布的成员。


# %%
def family_mean(df: pl.DataFrame, columns: list[str], alias: str) -> pl.DataFrame:
    """按行对 *columns* 求均值，并以该行非空成员的数量作为分母。"""
    present = [c for c in columns if c in df.columns]
    total = pl.sum_horizontal(pl.col(c) for c in present)
    count = pl.sum_horizontal(pl.col(c).is_not_null().cast(pl.Int32) for c in present)
    return df.with_columns(
        pl.when(count > 0).then(total / count).otherwise(None).alias(alias),
    )


# %%
MOMENTUM_12M = [c for c in ("r12_2", "r12_7") if c in RELEASED]

features = family_mean(features, MEMBERS["value"], "composite_value")
features = family_mean(features, MEMBERS["quality"], "composite_quality")
features = family_mean(features, MEMBERS["investment"], "composite_investment")
features = family_mean(features, MOMENTUM_12M, "composite_momentum")

features = features.with_columns(
    ((pl.col("composite_value") + pl.col("composite_quality")) / 2).alias(
        "composite_value_quality"
    ),
    ((pl.col("composite_value") + pl.col("composite_momentum")) / 2).alias(
        "composite_value_momentum"
    ),
    ((pl.col("composite_quality") + pl.col("composite_momentum")) / 2).alias(
        "composite_quality_momentum"
    ),
)

COMPOSITES = [c for c in features.columns if c.startswith("composite_")]
print(f"Composites: {len(COMPOSITES)} - {', '.join(COMPOSITES)}")

# %% [markdown]
# <a id="c3-interactions"></a>
#
# ### C.3 交互特征
#
# 四个交互项都由两项特征排名相乘，用来表达条件关系而非加法关系：公司盈利能力较强时，低估值可能更有意义；特质波动率较高时，动量的含义也可能不同。由于各成员都以零为中心，乘积表达了两者是否*一致*——排名在横截面中同处一侧时乘积为正，位于两侧时为负；两端极值都会产生较大的乘积，这正是登记表中记录的失效模式。

# %%
features = features.with_columns(
    (pl.col("BEME") * pl.col("PROF")).alias("interaction_value_x_quality"),
    (pl.col("BEME") * pl.col("ROE")).alias("interaction_value_x_roe"),
    (pl.col("r12_2") * pl.col("IdioVol")).alias("interaction_momentum_x_ivol"),
    (pl.col("LME") * pl.col("BEME")).alias("interaction_size_x_value"),
)

INTERACTIONS = [c for c in features.columns if c.startswith("interaction_")]
CONSTRUCTED = COMPOSITES + INTERACTIONS
FEATURE_COLS = RELEASED + CONSTRUCTED
print(f"Interactions: {len(INTERACTIONS)}")
print(
    f"Feature matrix: {len(FEATURE_COLS)} columns ({len(RELEASED)} released, "
    f"{len(CONSTRUCTED)} constructed)"
)

# %% [markdown]
# <a id="d-the-timing-contract"></a>
#
# ## D. 时点约束

# %% [markdown]
# <a id="d1-every-operation-and-the-window-it-sees"></a>
#
# ### D.1 每项操作及其读取的窗口
#
# | 操作 | 位置 | 读取的行 | 窗口 |
# |---|---|---|---|
# | 窗口筛选 | B | 当前行 | 无 |
# | 保留已发布特征 | C.1 | 当前行 | 无 |
# | 家族均值 | C.2 | 当前行及成员列 | 无 |
# | 两项排名相乘 | C.3 | 当前行 | 无 |
#
# 没有任何特征通过滚动、扩展、排名或横截面汇总生成：矩阵中的每个值都只依赖其所在行。第 E 和第 F 节确实按时间戳分组，用于统计覆盖率和计算图表中的月内百分位数，但这些计算结果不会写入产物。数据提供方使用的窗口在上游计算，并记录在登记表中；下方图表会将其画出，使模型矩阵的读者了解每列覆盖的区间，尽管这些区间并非在此处计算。

# %%
plot_timing_contract(
    FAMILIES,
    bar_unit="months",
    title="Accounting families become knowable six months after their period",
    subtitle=("Register lookback and lag, in months; zero is the decision date"),
    alt=(
        "Horizontal bars, one per register family, spanning the months each family's window "
        "reads and ending at a gap equal to the months before it becomes knowable. Thirteen "
        "bars. Seven stop six months short of the decision timestamp, their gap drawn hatched: "
        "value, quality, investment, other, composite accounting, composite investment and "
        "interaction accounting. Six reach the decision: momentum, risk, composite momentum, "
        "interaction momentum, and the two mixed groups, which pair an accounting member with "
        "a price member and so span 18 months with no gap. Momentum spans the longest window "
        "at 36 months; the investment rows span 24."
    ),
)

# %% [markdown]
# <a id="d2-warmup-asserted"></a>
#
# ### D.2 预热期断言
#
# `warmup_audit` 会根据每个构造列的窗口跨度检查其预热期；若该列过早出现值，或整列为空，就会报错。
#
# **这项审计能覆盖什么、不能覆盖什么。** 已发布特征为完整样本：数据提供方在发布前已删除预热期空值，因此若按登记表中的回看期检查这些特征，每一项都会失败；这样的检查测量的是数据提供方的筛选，而非本笔记本的构造过程。因此它们不纳入审计。构造列仅由所在行计算，不具有自身窗口，所以声明的预热下限为零；对这些列触发的分支是检查整列为空——而错误填写成员清单就会造成这种情况。
#
# 这里实际可能出错的是成员清单，两条断言会检查它。登记表的模式必须将已发布列完整划分，每列恰好归属一次且每个家族非空；模式写错就会违反该条件。每个综合特征也必须等于其声明成员的均值，并通过另一条路径重新计算；`family_mean` 出错就会被发现。面板完整并不能保证这两项条件成立，因此检查不会自动通过。

# %%
census = warmup_audit(features, dict.fromkeys(CONSTRUCTED, 0), entity=ENTITY)
print(census)

# 共七个综合特征，不仅包括直接由已发布列构造的四个：三个跨家族综合特征对两个其他综合特征取均值，因此其声明成员列表就是这两个综合特征。
COMPOSED_OF = {
    "composite_value": MEMBERS["value"],
    "composite_quality": MEMBERS["quality"],
    "composite_investment": MEMBERS["investment"],
    "composite_momentum": MOMENTUM_12M,
    "composite_value_quality": ["composite_value", "composite_quality"],
    "composite_value_momentum": ["composite_value", "composite_momentum"],
    "composite_quality_momentum": ["composite_quality", "composite_momentum"],
}
assert set(COMPOSED_OF) == set(COMPOSITES), (
    f"composites built but not audited: {sorted(set(COMPOSITES) - set(COMPOSED_OF))}"
)

# 1. 登记表完整划分已发布列：每列恰好归属一次，且没有空家族。
claimed = [c for family in FAMILIES for c in RELEASED if family.matches(c)]
assert sorted(claimed) == sorted(RELEASED), (
    "the register does not claim the released columns exactly once: "
    f"{sorted(set(claimed) ^ set(RELEASED))} claimed twice or not at all"
)
resolved = {f.name: [c for c in FEATURE_COLS if f.matches(c)] for f in FAMILIES}
empty = sorted(name for name, cols in resolved.items() if not cols)
assert not empty, f"register families that claim no column in the matrix: {empty}"

# 2. 通过独立计算，检查每个综合特征是否等于其声明成员的均值。
for name, members in COMPOSED_OF.items():
    independent = features.select(members).mean_horizontal()
    gap = (features[name] - independent).abs().max()
    assert gap is not None and gap < 1e-12, (
        f"{name} does not equal the mean of {members}: max gap {gap}"
    )
print(f"Register claims all {len(RELEASED)} released columns exactly once")
print(f"All {len(COMPOSED_OF)} composites equal the mean of their declared members")

# %% [markdown]
# <a id="d3-rebuild-without-the-holdout-and-compare"></a>
#
# ### D.3 排除留出期后重建并比较
#
# 对前视偏差最有力的检验，不是说明没有拟合变换，而是证明排除留出期后结果保持不变。仅用留出期之前的行重建面板，再将每个值与完整构建结果截取到相同行集后逐项比较。滚动历史统计量只读取当前行自身的历史，行内统计量只读取当前行，因此二者都应保持不变；若存在在整列上拟合的参数，比较结果则会不同，即使没人记得特别标记它也能发现。

# %%
def build(panel: pl.DataFrame) -> pl.DataFrame:
    """对 *panel* 运行 C.1 至 C.3，使重建和初次构建使用相同的代码路径。"""
    out = panel.select(PANEL_KEY + RELEASED)
    out = family_mean(out, MEMBERS["value"], "composite_value")
    out = family_mean(out, MEMBERS["quality"], "composite_quality")
    out = family_mean(out, MEMBERS["investment"], "composite_investment")
    out = family_mean(out, MOMENTUM_12M, "composite_momentum")
    out = out.with_columns(
        ((pl.col("composite_value") + pl.col("composite_quality")) / 2).alias(
            "composite_value_quality"
        ),
        ((pl.col("composite_value") + pl.col("composite_momentum")) / 2).alias(
            "composite_value_momentum"
        ),
        ((pl.col("composite_quality") + pl.col("composite_momentum")) / 2).alias(
            "composite_quality_momentum"
        ),
    )
    return out.with_columns(
        (pl.col("BEME") * pl.col("PROF")).alias("interaction_value_x_quality"),
        (pl.col("BEME") * pl.col("ROE")).alias("interaction_value_x_roe"),
        (pl.col("r12_2") * pl.col("IdioVol")).alias("interaction_momentum_x_ivol"),
        (pl.col("LME") * pl.col("BEME")).alias("interaction_size_x_value"),
    )


# %%
agreement = assert_values_agree(
    features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START)),
    build(firm_chars.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START))),
    columns=FEATURE_COLS,
    keys=PANEL_KEY,
)
print(
    f"Compared {len(FEATURE_COLS)} columns over "
    f"{agreement['rows compared'].max():,} pre-holdout rows."
)
print(f"Largest disagreement in any of them: {agreement['max abs difference'].max():g}")
print(
    f"Values present on one side and null on the other: {agreement['null only on one side'].sum()}"
)

# %% [markdown]
# <a id="e-matrix-assembly-and-coverage"></a>
#
# ## E. 矩阵组装与覆盖率
#
# 面板键为 `symbol` + `timestamp`，并会断言其唯一性。已发布面板中的两列因明确原因被排除：
#
# | 排除列 | 原因 |
# |---|---|
# | `ret` | 已实现收益，即结果变量；由 `02_labels` 负责 |
# | `split` | 作者自行划分的训练/测试分区；本研究的 `evaluation` 区块取代了它 |
#
# **空值策略只定义一次，并在此应用。** 数据发布提供完整样本，因此策略是断言完整性，而不是另行施加筛选规则：时间窗口内每项已发布特征都必须有值；只要成员列有值，相应构造列也必须有值。不会丢弃任何行，因此产物所包含的行集就是数据发布提供的行集；一旦这一点不再成立，下方断言会明确报出。

# %%
assert features.select(PANEL_KEY).n_unique() == len(features), "panel key is not unique"

null_counts = {c: features[c].null_count() for c in FEATURE_COLS}
populated = {c: n for c, n in null_counts.items() if n}
assert not populated, f"released panel is not complete: {populated}"

labels = (
    pl.read_parquet(LABELS_DIR / f"{PRIMARY_LABEL}.parquet")
    .select(PANEL_KEY)
    .filter(pl.col("timestamp").is_between(pl.lit(WINDOW_START), pl.lit(WINDOW_END)))
)
joined = features.select(PANEL_KEY).join(labels, on=PANEL_KEY, how="inner")
assert joined.height == len(features) == labels.height, (
    f"feature and label identities do not align one to one: {len(features):,} features, "
    f"{labels.height:,} labels, {joined.height:,} joined - the two panels are keyed on "
    "different firm identities"
)

coverage = (
    features.group_by("timestamp")
    .agg(
        [
            pl.mean_horizontal(pl.col(c).is_not_null() for c in members).mean().alias(family)
            for family, members in MEMBERS.items()
            if members
        ]
        + [
            pl.mean_horizontal(pl.col(c).is_not_null() for c in COMPOSITES)
            .mean()
            .alias("composite"),
            pl.mean_horizontal(pl.col(c).is_not_null() for c in INTERACTIONS)
            .mean()
            .alias("interaction"),
        ]
    )
    .sort("timestamp")
)

plot_coverage_through_time(
    coverage,
    title="Every family is complete in every month the release publishes",
    subtitle=("Non-null share per family per month; watch for any dip below one"),
    alt=(
        "Non-null share per feature family plotted monthly. All eight families sit flat at "
        "1.0 across the whole window, with no dips."
    ),
)

# %% [markdown] tags=["results"]
# <a id="e-what-the-matrix-contains"></a>
#
# ### E. 矩阵内容
#
# 下方单元格展示将要写入的矩阵：行数、键、每月横截面规模，以及各登记表家族的列数。

# %%
per_month = features.group_by("timestamp").len()["len"]
print(f"Rows: {len(features):,}   key: {' + '.join(PANEL_KEY)}")
print(f"Firms: {features['symbol'].n_unique():,}   months: {features['timestamp'].n_unique()}")
print(
    f"Cross-section per month: min {per_month.min():,}  median {int(per_month.median()):,}  "
    f"max {per_month.max():,}"
)
print(f"Features: {len(FEATURE_COLS)}")
released_min = min(features[c].min() for c in RELEASED)
released_max = max(features[c].max() for c in RELEASED)
print(f"Released characteristics span [{released_min:.3f}, {released_max:.3f}]")

register_frame(FAMILIES, columns=FEATURE_COLS).select(
    ["family", "columns", "role", "representation"]
)

# %% [markdown]
# <a id="f-what-the-features-look-like"></a>
#
# ## F. 特征概览
#
# 从四个角度作描述：分布形状、随时间变化的离散程度、冗余性和持续性。这些视图都不报告信息系数——预测能力由 `04_evaluation` 评估，并结合折间稳定性和错误发现控制。这里要确认的是：各列的形状是否符合登记表描述，以及它们是否足够独立、稳定，值得进入后续筛选。
#
# **下方所有视图都只读取开发期行。** 第 E 节写出完整面板，是因为产物必须包含留出期行，供后续阶段评分。本节不同：读者会据此判断哪些特征值得保留；无论是否附带指标，对特征集作判断都属于筛选。因此，这些判断只基于边界之前的行。
#
# 下方的聚类分配是**描述性的、局部的**：它只用于本笔记本；`04_evaluation` 会自行构建成对 Spearman 矩阵，并逐项筛查特征，而不是每个簇只取一个代表。此视图用于在各列评分前，让读者了解矩阵中实际包含多少种不同的排序。计算使用开发期面板中以固定随机种子抽取的 200,000 行，而非全量数据；这足以将相关系数精确到小数点后两位，同时让所有列的完整两两秩相关矩阵仍处于可承受的计算范围。
#
# 阅读树状图时，应关注分支在哪里汇合，而非颜色：连接两列的分支若在虚线切分右侧汇合，这两列就属于同一个簇。图后的单元格会列出关键成员关系，每个综合特征一行。

# %%
development = features.filter(pl.col("timestamp") < pl.lit(HOLDOUT_START))
print(
    f"Section F reads {len(development):,} of {len(features):,} rows "
    f"({development['timestamp'].max()} is the last, holdout starts {HOLDOUT_START})"
)

# %%
plot_feature_distributions(
    development,
    MEMBERS["value"],
    title="The released ranks are uniform on the provider's interval, not bell-shaped",
    subtitle="Value family, pooled across development months; tails clipped at 0.5%",
    alt=(
        "Six histograms, one per value characteristic. Each is flat across the interval "
        "minus 0.5 to 0.5 rather than peaked in the middle, which is what a cross-sectional "
        "rank transform produces."
    ),
)

# %%
plot_cross_sectional_dispersion(
    development,
    "composite_value",
    title="Spread in the value composite is stable across three decades",
    subtitle="10th-90th percentile band with the median, taken within each month",
    alt=(
        "A band between the 10th and 90th percentile of the value composite computed within "
        "each month, with the median through it. The band holds a near-constant width across "
        "the window."
    ),
)

# %%
clusters = plot_redundancy_clusters(
    development,
    FEATURE_COLS,
    cut=REDUNDANCY_CUT,
    title="Only the momentum composite clusters with all the columns it averages",
    subtitle=(
        r"Distance is $1-|\rho_s|$ over Spearman ranks, so the dashed cut at "
        rf"{1 - REDUNDANCY_CUT:.1f} is $|\rho_s|={REDUNDANCY_CUT}$"
    ),
    alt=(
        "A dendrogram over every column of the matrix, drawn from a distance of 1.0 on the left "
        "down to 0.0 on the right, with each column named along the right edge. A dashed "
        "vertical line marks the cut. Two columns belong to the same cluster when the branch "
        "joining them meets to the right of that line; most branches meet well to the left of "
        "it, so most columns stand alone. One of the two largest groups to the right of the cut "
        "holds the momentum composite together with the two return characteristics it averages "
        "and the two cross-family composites built from it. The cell below counts the clusters and "
        "lists, for each composite, which of its own members ended up beside it."
    ),
)

# %%
decision_dates = development["timestamp"].unique().sort().to_list()
plot_persistence(
    development,
    ["composite_value", "composite_quality", "r12_2"],
    entity=ENTITY,
    max_lag=PERIODS_PER_YEAR,
    decision_dates=decision_dates,
    title="Accounting composites persist at 12 months; momentum has reversed",
    subtitle=("Left: per-firm autocorrelation by lag. Right: month-to-month rank correlation"),
    alt=(
        "Two panels. On the left, autocorrelation against lag in months for two accounting "
        "composites and 12-month momentum; the accounting series decay slowly and momentum "
        "decays faster. On the right, month-to-month rank correlation for the same three."
    ),
)

# %% [markdown] tags=["results"]
# <a id="f-redundancy-as-numbers"></a>
#
# ### F. 冗余度的数量统计
#
# 树状图展示结构但不显示数量，因此这里补充统计：将高度一致的特征合并阅读后，矩阵分成多少组；以及综合特征所平均的成员列中，有多少列最终与该综合特征落入同一组。两项统计都只基于开发期数据。
#
# 这里采用平均连接法，因此一个组的定义是：该组到相邻对象的*平均*距离低于切分阈值。由此，两列即使自身相关系数未达到 0.7，也可能属于同一组；所以下方报告的是给定切分下的聚类数量，而非两两相关系数阈值的计数。

# %%
n_clusters = len(set(clusters.values()))
largest = max(sum(1 for v in clusters.values() if v == c) for c in set(clusters.values()))
shared = sum(1 for c in set(clusters.values()) if sum(1 for v in clusters.values() if v == c) > 1)
print(
    f"Average-linkage clusters cut at distance {1 - REDUNDANCY_CUT:.1f}: "
    f"{n_clusters} over {len(FEATURE_COLS)} columns"
)
print(f"Clusters holding more than one column: {shared}; the largest holds {largest}")

for name, members in COMPOSED_OF.items():
    together = sorted(m for m in members if clusters[m] == clusters[name])
    print(f"  {name}: {len(together)} of {len(members)} members in its cluster - {together}")

# %% [markdown]
# <a id="g-emit"></a>
#
# ## G. 写出产物
#
# 矩阵由 `write_artifact` 写出，并在 parquet 文件旁生成摘要侧车文件。侧车记录面板键、写入文件的笔记本，以及仅基于实际使用列和时间窗口计算的输入面板摘要；因此后续阶段可以核对所读矩阵是否确实由其预期的数据构建。
#
# | 产物 | 读取方 |
# |---|---|
# | `features/financial.parquet` | [`04_evaluation`](04_evaluation.ipynb)：筛选各列，并为每项特征作出判断；其下游的建模阶段也会读取 |
# | `features/financial.parquet.digest.json` | 供读者或维护者手动核对下游结果使用的是哪个版本的矩阵 |

# %%
matrix = features.select(PANEL_KEY + FEATURE_COLS).sort(PANEL_KEY)

record = write_artifact(
    matrix,
    FEATURES_DIR / "financial.parquet",
    keys=PANEL_KEY,
    written_by="case_studies/us_firm_characteristics/03_financial_features.py",
    inputs={
        "load_firm_characteristics": value_digest(
            firm_chars.select(PANEL_KEY + RELEASED).sort(PANEL_KEY)
        ),
    },
)

print(f"Wrote {display_path(FEATURES_DIR / 'financial.parquet')}")
print(f"  rows {record['n_rows']:,}   digest {record['digest']}")

# %% [markdown]
# <a id="what-the-matrix-holds-and-what-it-owes"></a>
#
# ## 矩阵包含什么，以及应覆盖哪些行
#
# 对本阶段刚写出的文件有两个问题。第一，各列包含什么：空值有多少、恰好为零的值有多少、极端值离主体分布有多远，以及是否存在常量列。越过阈值只意味着需要补充说明，本身并不能定论：只被部分公司报告的特征较稀疏，是因为申报本来就可选；若没有公司报告该特征，则属于缺陷。
#
# 第二个问题无法通过空值计数回答。**覆盖率以标签声明的键为参照，而不是以此矩阵碰巧包含的行为参照。** 某个带有标签、却没有对应特征行的 `(symbol, timestamp)`，是无法要求任何模型进行评分的样本；在模型拟合之前，它已经从所有家族中同时丢失。
#
# 此处的覆盖要求与阶段 02 一样严格，原因也相同。**该矩阵是附加了已发布特征的公司月份面板**，而非价格序列上的一组历史回看窗口，因此不需要预热，也不会在样本末尾损失数据：公司月份可能有特征发布，也可能没有，但无论如何该行都应存在。标签声明的每个键都必须对应一行；若有缺失，就是本阶段造成的。

# %%
report = quality_report(
    matrix,
    name="financial features",
    key_columns=PANEL_KEY,
    expected=label_universe(CASE_DIR, keys=PANEL_KEY),
    keys=PANEL_KEY,
    entity="symbol",
    session="timestamp",
)
render_quality_report(report)

# %% [markdown]
# <a id="sign-off"></a>
#
# ### 验收结论
#
# **矩阵与标签股票池完全一致：804,530/804,530 个公司月份，没有缺失，也没有意外多出的行。** 这是本笔记本能够作出的三项声明中最严格的一项，也是它唯一有资格作出的声明，因为此处没有预热过程。矩阵是附有已发布特征的公司月份面板，而不是价格序列上的历史回看窗口，因此没有窗口需要填满，也没有前瞻收益会延伸到样本末尾之外：公司月份可能有特征发布，也可能没有，但无论如何该行都应存在。
#
# 这里若缺少任何一个键，就意味着本阶段丢弃了某行；实际没有缺失。此矩阵中的变化发生在行*内部*：某些特征只由部分公司报告，因申报是可选的而显得稀疏；下方概览中的空值比例会指出哪些特征如此。这些才是模型阶段需要处理的数值问题，与面板是否完整是不同的问题；面板本身是完整的。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. 数据面板若以横截面排名形式提供，时点问题就已经上移到数据发布阶段。此处的构造过程既不拟合模型，也不读取其他行，因此可以通过排除留出期后重建并比较数值来验证时点约束，而不是只用文字说明。
# 2. 明确审计能够覆盖的范围。数据提供方发布完整样本，因此其预热空值已经被删除；此处任何断言都无法恢复登记表中记录的窗口信息。明确说明这一限制，比作出一个因没有可检测内容而自动通过的断言更有价值。
# 3. 只有按声明的成员列表求平均，综合特征才真正是综合特征。第 D.2 节通过另一条路径根据声明成员重新计算各综合项，并断言登记表的模式恰好覆盖每个已发布列一次，从而验证这一点。应选择在当前数据上可能失败的检查：如果面板处处没有空值，那么无论综合特征包含什么，空值检查都会通过。
# 4. 若数据发布已经保证完整样本，空值策略应是断言这一保证，而不是在其上再叠加规则。按数据框碰巧列出的前几列删除行，是没有人选择的筛选方式；在数据发生变化之前，它都不会显现。
# 5. 公司身份是产物契约的一部分，而非实现细节。将数组摊平成面板后，有两个位置都像标识符：固定公司轴确实是标识符；筛选后横截面中的行位置则不是。因此，第 E 节会断言特征与标签一一对应，而不是假定它们匹配。
#
# **已知局限。** 登记表中的回看期代表数据提供方说明的发布口径，以及部分特征名称中注明的窗口；它们不是逐项特征的估计窗口，因为数据发布未提供此类窗口。`other` 家族是没有单一理论主张的剩余分组，因此对它作家族层面的解读，不如对五个具名家族那样有意义。
#
# **下一步**：[`04_evaluation`](04_evaluation.ipynb) 会对这些特征进行筛选，并处理 HAC 不确定性、折级符号稳定性和错误发现控制。
