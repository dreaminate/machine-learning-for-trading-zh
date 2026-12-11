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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# <a id="feature-evaluation---cme-futures"></a>
#
# # CME 期货：特征评估
#
# 对上游两个笔记本构建的所有候选特征进行一轮筛查，并与本案例试图预测的前向收益对照。对每个特征依次提出三个问题：作出决策时，能否信任该值？
# 它对下周收益的排序是否优于随机结果？在前向验证的每一年中，这种排序是否都一致，还是仅由某个表现好的周期带动？
#
# 每个特征的答案会汇总为一条记录。本笔记本不作任何选择：不拟合模型，不挑选训练笔记本将使用的特征集，也不判断基于这些特征构建的策略能否盈利。
# 第 7 章明确指出，逐一筛查特征是必要条件，但并非充分条件。
#
# **读取内容**：`features/financial.parquet`（由 `03_financial_features` 构建）、`features/model_based.parquet`（由 `04_model_based_features` 构建）、
# `labels/` 下的前向收益标签（由 `02_labels` 构建），以及 `config/setup.yaml` 中的标签名称、前向验证划分和留出集起始日期。
#
# **写入内容**：`evaluation/triage_ledger.parquet`，每个特征一行，记录其决策及支持证据；以及 `evaluation/ic_timeseries.parquet`，本笔记本图表所用的逐日期相关系数序列。
#
# **学习目标**：
#
# - 衡量特征对下周收益的排序效果：对每个决策日期有报价的产品，计算特征排名与收益排名之间的相关性，再对各日期的相关性取平均。
# - 考虑相邻日期的价格窗口存在重叠、日度测量并非相互独立且有效样本数少于表面数量，对该平均值扩宽误差区间。
# - 使用 Benjamini-Hochberg 方法控制已公布发现中的误报比例，以校正同时检验所有候选特征而非单个特征的情况。
# - 按前向验证年份拆分特征结果，区分整个样本期内都有效的特征与仅由单个周期带动的特征。
# - 为每个特征记录保留、复查或剔除的决定——教材将其称为 PROCEED、REVISE 和 STOP——以及作出该决定的证据。
#
# **教材对应内容**：第 7 章第 7.3 节（单变量特征—标签评估）和第 7.4 节（搜索核算与多重检验）。第 8.6 节讨论组合特征后控制搜索，而非逐一筛查。
#
# **前置要求**：先运行 `03_financial_features` 和 `04_model_based_features`。

# %%
"""CME 期货特征评估。

筛查金融特征和模型派生特征与主要前向收益标签的关系，并为每个特征写入一条初筛记录。
"""

import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import (
    compute_ic_hac_stats,
    compute_ic_uncertainty,
    cross_sectional_ic_series,
)
from plotly.subplots import make_subplots

from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import load_setup_config, resolve_label_buffer
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import display_path, get_case_study_dir
from utils.style import COLORS, GRAY_FILLS, show_plotly_with_alt

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 标签、前向预测期限和留出集起始日期均从 `config/setup.yaml` 读取，训练笔记本也读取该文件，因此预测哪种收益不会出现不一致。下方阈值由本笔记本选择，
# 每项只在一处设定，不会在正文或图标题中重复数值，因为重复写阈值会产生两个事实来源。各阈值的用途如下：
#
# - **覆盖率**和**陈旧率**是两项正确性门槛。特征在大多数待筛行上都必须有值，而且多数情况下不能只是重复上一时段的数值。缺失过多的特征无法排序，
#   很少变化的特征则无法区分本周与上周的产品。
# - **错误发现率水平**是本笔记本愿意容忍的比例：被判为显著的特征中，有多少可能其实是噪声。
# - **探索门槛**由两个条件构成。某特征即使单独检验不显著，只要在大多数验证年份中方向一致，且平均相关性超过下限，仍会被保留供进一步考察。
#   秩相关无单位，不能换算成收益；因此这个下限是一个判断标准，用于决定相关性弱到什么程度时，仍值得放入需要支付佣金、买卖价差和展期滑点的策略中。
#   这是明确作出的选择，而非估计结果；第 6 节会说明由此产生的影响。
# - **冗余阈值**规定相关性达到多少后，应将两个特征报告为同一项证据，而非两项。
# - **最小截面规模**规定某日期至少要有多少产品同时具有特征值和标签，才使用该日期的相关性。仅在少数产品上计算秩相关，大多得到的是噪声。
#   该门槛不会超过实际加载的资产池规模，因此缩小资产池时门槛也会相应降低，而不会悄然丢弃所有日期。
# - **极值上限**规定质量门槛将哪些数值视为不可能，而非只是偏大：若周度期货收益超过收益上限，说明将连续合约拼接成一条价格序列的回溯调整失败，而不是市场发生了这种变动。

# %%
CASE_STUDY_ID = "cme_futures"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

SETUP = load_setup_config(CASE_STUDY_ID)
eval_config = SETUP["evaluation"]
SECTORS = {
    product: sector
    for sector, products in SETUP["universe"]["product_groups"].items()
    for product in products
}

PRIMARY_LABEL = SETUP["labels"]["primary"]
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, PRIMARY_LABEL, SETUP)
assert LABEL_BUFFER, f"No label buffer configured for {PRIMARY_LABEL}"


def horizon_sessions(buffer_spec: str) -> int:
    """根据 `setup.yaml` 中的缓冲区设置，标签向前延伸的时段数。"""
    return int(re.match(r"^(\d+)", buffer_spec).group(1))


PRIMARY_HORIZON = horizon_sessions(LABEL_BUFFER)
# 序列相关校正的带宽取标签期限，因为这是逐日采样的前向收益所产生的重叠范围。此处从配置派生而非手工输入，以免校正设置与标签期限不一致。
HAC_MAXLAGS = PRIMARY_HORIZON
# 本案例声明的所有前向收益，主要标签排在首位，用于期限剖面。
LABEL_HORIZONS = {PRIMARY_LABEL: PRIMARY_HORIZON} | {
    name: horizon_sessions(spec) for name, spec in SETUP["labels"]["variant_buffers"].items()
}

FDR_ALPHA = 0.05  # Benjamini-Hochberg 显著性水平
NAIVE_T = 1.96  # 双侧正态临界值，两个显著性层级都以此为参照
REDUNDANCY_CUT = 0.7  # |rho| 高于此值时，将两个特征视为同一项证据
MIN_SIGN_CONSISTENCY = 0.60  # 探索路径要求的跨折方向一致性
IC_THRESHOLD = 0.008  # 周频期限下探索路径要求的 |IC|
N_QUANTILES = 5
MIN_COVERAGE = 0.70  # 正确性门槛要求的非 null 比例
MAX_STALENESS = 0.50  # 正确性门槛允许的与前一日期相同的比例上限
MAX_ABS_RETURN = 1.0  # 周度期货收益超过此值即视为回溯调整失败
MAX_ABS_FEATURE = 1e6  # 特征绝对值超过此值表示构造失败，而非有效数值
CROSS_SECTION_TARGET = 10  # 某日期使用秩相关前必须具备的产品数
MIN_IC_DATES = 20  # 汇总特征 IC 序列所需的最少日期数
MIN_FOLD_DATES = 5  # 读取某折平均 IC 前，该折必须贡献的最少日期数
LEADING_FOR_SERIES = 3  # IC 时序图按 |IC| 绘制的特征数
ROLLING_DAYS = 126  # IC 序列滚动均值的窗口，约半年
RANKED_SHOWN = 25  # 排序图绘制的特征数
FOLDS_SHOWN = 12  # 折稳定性图绘制的特征数
HORIZON_SHOWN = 8  # 期限剖面图绘制的特征数
SHAPE_SHOWN = 6  # 分位数剖面图绘制的特征数
TOP_PAIRS = 15  # 冗余图排序的高相关特征对数量

# %% [markdown]
# <a id="the-data-this-screen-runs-on"></a>
#
# ## 本次筛查使用的数据
#
# 将三个上游产物合并为一张表，每种产品、每个时段一行：来自 `features/financial.parquet` 的价格特征、来自 `features/model_based.parquet` 的模型特征，
# 以及来自 `labels/` 的前向收益。每个候选特征占一列，标签是所有特征共同对照的列。
#
# **每种产品只保留一个合约。** 期货产品并非以单一工具进行交易。交易所每天会挂牌同一标的的多个交割月份，流水线跟踪其中三个：*近月合约*（最接近交割且交易最活跃），
# 以及其后的第一个和第二个*远月合约*。本次筛查只保留近月合约。同一产品的三个合约只是同一市场的三种视角；若全部纳入，每个日期会有约 90 个实体，
# 而独立实体只有 30 个。近似重复行之间的相关性看起来会比实际更可靠。
#
# **留出集保持未读取状态。** 下方计算结果会影响后续笔记本使用哪些特征，这本身就是一种筛选。`config/setup.yaml` 指定留出集起始日期；本次所有统计都不加载该日期及之后的行，
# 因而最终结果只在留出集上确认或否证一次时，留出数据仍未被触碰。
#
# **模型特征所对应的行。** `model_based.parquet` 每个 `(timestamp, product, position)` 一行，且不含 `fold` 列。文件中的两类拟合特征都按 `setup.yaml` 声明的计划重新估计，
# 因此每个日期上的值都由严格早于该日期的时段估计得到——`04_model_based_features` 的 A 节解释了为什么单靠前向验证周期无法做到这一点——同一值无论在哪处读取都是样本外值。
# 因此无需在不同版本之间选择，也无需按 fold 编号筛选。
#
# 筛查仍只使用五个验证窗口的并集，而非留出集之前的全部时段；价格特征也在相同的行上衡量。全时段计算的相关性无法与仅在验证窗口计算的相关性比较，
# 若将两者混在一起排序，结果就会同等反映窗口差异和特征差异；而特征背后的估计过程读取过训练时段，这正是筛查不可报告的那一部分。

# %%
features = pl.read_parquet(CASE_DIR / "features" / "financial.parquet").filter(
    pl.col("position") == 0
)
temporal = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet").filter(
    pl.col("position") == 0
)
label_df = pl.read_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet").filter(
    pl.col("position") == 0
)
label_col = [c for c in label_df.columns if c not in ("timestamp", "product", "position")][0]

HOLDOUT_START = date(*map(int, eval_config["holdout_start"].split("-")))

# position 全程固定为 0，但仍保留在键中，以确保下方每次连接都使用产物写入时采用的这三列。
JOIN_COLS = ["timestamp", "product", "position"]
DATE_COL = "timestamp"

# %% [markdown]
# <a id="the-universe"></a>
#
# ### 资产池
#
# 这 30 种产品按交易所和交易台的分组方式列出，筛查会将它们相互排序。下方统计中的“截面”就是指这个范围：在某个时段，每种产品贡献一个特征值和一个前向收益，
# 相关性则基于该表中的行计算。
#
# 其中两点会影响后续结果。各板块包含的产品数量不同，因此不论经济含义如何，产品较多的板块对截面排序的影响会大于产品较少的板块。另外，各产品的首个交易时段不同，
# 所以面板早期参与排序的产品少于后期。

# %%
universe = (
    label_df.with_columns(pl.col("product").replace_strict(SECTORS).alias("sector"))
    .group_by("sector", "product")
    .agg(pl.col(DATE_COL).min().alias("start"))
    .group_by("sector")
    .agg(
        pl.len().alias("n_products"),
        pl.col("product").sort().str.join(" ").alias("products"),
        pl.col("start").min().alias("earliest_start"),
        pl.col("start").max().alias("latest_start"),
    )
    .sort("sector")
)
with pl.Config(tbl_rows=universe.height, tbl_width_chars=170, fmt_str_lengths=40):
    display(universe)

# %% [markdown]
# <a id="the-walk-forward-folds"></a>
#
# ### 前向验证折
#
# *前向验证*是将样本划分为连续区块，每块包含较早的训练窗口和较晚的验证窗口；训练窗口不会延伸到验证窗口，因此特征总是在估计器未见过的日期上接受评估。
# 边界由 `generate_cv_splits` 从 `config/setup.yaml` 读取；流水线中的其他笔记本也会调用同一函数。此处直接派生边界而非复制，因此下方打印的周期也与
# `04_model_based_features` 用于筛查的周期相同。
#
# 训练窗口结束与验证窗口开始之间的间隔就是标签期限。若没有该间隔，最后几个训练日期对应的收益会在验证期开始后才确定，估计器就会提前见到它即将接受检验的结果。
# 同样的理由也要求每个验证窗口都在留出集开始前结束：最后一个验证日期作出的决策，其收益必须在留出期开始前确定，因此最终一折的最后几个时段会被舍弃。

# %%
splits = generate_cv_splits(
    label_df.select(DATE_COL).unique().sort(DATE_COL),
    case_study_id=CASE_STUDY_ID,
    label_buffer=LABEL_BUFFER,
)


def _as_date(value) -> date:
    return pd.Timestamp(value).date()


display(
    pl.DataFrame(
        [
            {
                "fold": split["fold"],
                "train_start": _as_date(split["train_start"]),
                "train_end": _as_date(split["train_end"]),
                "val_start": _as_date(split["val_start"]),
                "val_end": _as_date(split["val_end"]),
            }
            for split in splits
        ]
    ).sort("fold")
)

# %% [markdown]
# <a id="checking-the-artifact-is-keyed-the-way-this-notebook-believes-it-is"></a>
#
# ### 检查产物的键是否符合本笔记本的预期
#
# 在旧版产物中，本节确实需要处理这些事项：隐马尔可夫模型按折拟合，因此某日期的值会因读取它的折不同而改变；每个拟合特征列都必须从自身所在折的验证窗口中提取，
# 而未拟合的特征列则要断言在各折间完全相同，并且只读取一次。
#
# 转换后，这些处理都不再需要。每个拟合特征列现在都按重新拟合计划生成，因此无论在哪里读取都是样本外值；产物也按每个键只保留一行。
# 剩下的工作是检查当前文件是否确实如此：若其中存在 `fold` 列或重复键，就说明写入逻辑已改变而本单元格尚未同步。

# %%
assert "fold" not in temporal.columns, (
    "model_based.parquet carries a fold column; this notebook reads the fold-free artifact "
    "04_model_based_features writes and would count a session once per fold"
)
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "model_based.parquet is not one row per (timestamp, product, position)"
)
# 原样写出的产物。下方质量门槛读取它，而非筛查用的数据框，因为训练笔记本会读取产物的每一行，而筛查数据框只保留验证窗口。
temporal_artifact = temporal
temporal_feature_cols = [c for c in temporal.columns if c not in JOIN_COLS]
val_windows = {
    int(sp["fold"]): (_as_date(sp["val_start"]), _as_date(sp["val_end"])) for sp in splits
}
IN_VALIDATION = pl.any_horizontal(
    [(pl.col(DATE_COL) >= start) & (pl.col(DATE_COL) <= end) for start, end in val_windows.values()]
)
print(
    f"Model-based artifact: {len(temporal):,} rows on {JOIN_COLS}, "
    f"{temporal[DATE_COL].min()} to {temporal[DATE_COL].max()}, no fold column."
)


# %% [markdown]
# <a id="assembling-the-table"></a>
#
# ### 组装表格
#
# 删除 `ls_signal` 和 `risk_adj_score`：它们是本案例自身的复合交易信号，由下游相邻的多个特征列构建；在此对其评分衡量的是组合结果，而非组合所用的候选输入。

# %%
COMPOSITE_COLS = ["ls_signal", "risk_adj_score"]
METADATA_COLS = {*JOIN_COLS, *COMPOSITE_COLS}
financial_cols = [c for c in features.columns if c not in METADATA_COLS]
temporal_cols = [c for c in temporal.columns if c not in JOIN_COLS]
all_feature_cols = financial_cols + temporal_cols

eval_panel = (
    features.drop(COMPOSITE_COLS, strict=False)
    .join(temporal, on=JOIN_COLS, how="left")
    .join(label_df, on=JOIN_COLS, how="inner")
    # 先排除留出集，再保留验证窗口；所有筛查都读取这一范围。
    .filter(pl.col(DATE_COL) < HOLDOUT_START)
    .filter(IN_VALIDATION)
)
assert eval_panel[DATE_COL].max() < HOLDOUT_START

# 开发运行时可缩小资产池以加快速度。保持为零时会保留全部产品。
# `top_entities` 在并列时按产品代码打破平局，而本地排序没有这样做：在补齐后的网格中，每个产品若覆盖整个窗口，行数都相同，胜出产品就取决于数据框顺序。
# 两个调用方缩小同一面板且取相同数量时，必须选出相同资产池；否则一个调用方保留的产品在另一个调用方中会连接到空特征，运行虽然正常完成，答案却是错误的。
if MAX_SYMBOLS > 0:
    kept = top_entities(eval_panel, MAX_SYMBOLS, entity_col="product")
    eval_panel = eval_panel.filter(pl.col("product").is_in(kept))

n_rows = len(eval_panel)
n_symbols = eval_panel["product"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
# 只在少数产品上计算秩相关，大多得到的是噪声，因此一个日期必须包含足够大的截面才会计入。将门槛限制在实际加载的资产池规模以内，
# 可以让缩小资产池的运行仍然能衡量结果，而不至于丢弃所有日期。
MIN_CROSS_SECTION = min(CROSS_SECTION_TARGET, n_symbols)

print(f"Screening {len(all_feature_cols)} features against {label_col}")
print(
    f"  {n_rows:,} product-sessions, {n_symbols} products, {n_dates} sessions, "
    f"{eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}"
)
print(f"  {len(financial_cols)} price-derived, {len(temporal_cols)} model-derived")
print(f"  a session counts once at least {MIN_CROSS_SECTION} products carry both columns")

# %% [markdown]
# <a id="what-each-folds-training-window-can-actually-supply"></a>
#
# ### 各折训练窗口实际能提供什么
#
# 某个特征可能已列入声明集合，也出现在每个模型的记录规格中，但在某折用于训练的行里仍可能几乎全为空。预热期较长的特征必然会出现这种情况：
# 一年滚动统计需要积累一年数据才能生成；由拟合模型派生的特征，也要等历史数据足够拟合模型后才能产生。
#
# 下游不会因此报错。插补器会用训练集的中位数填补缺失值，缩放器再将该中位数标准化为零，模型仍会继续拟合；这个列虽然存在，却没有作用，
# 在登记表里也与包含真实变化的列无法区分。只有特征在*所有*训练行中都缺失时才会报错；这是一条很狭窄的逃生通道，而非安全网：覆盖率为零时才触发，
# 覆盖率为百分之一时不会。
#
# 因此，在拟合任何模型之前，此处会报告声明集合两部分的可用率。它们都从原样写出的产物中读取，而非从上方只保留验证窗口的筛查表读取；
# 因为此处关注的正是训练行。对于模型派生列，各周期可用率如今的差异只来自训练窗口不同，而非来自不同拟合结果。
#
# **此表不会修复任何问题，也无意如此。** 当某折声明的特征几乎不存在时，是否仍应拟合该折，关系到本案例要传达什么；应由读者查看数字后作出判断，
# 而非让笔记本悄悄插补后继续运行。

# %%
train_windows = {
    int(split["fold"]): (_as_date(split["train_start"]), _as_date(split["train_end"]))
    for split in splits
}


def _coverage_rows(
    frame: pl.DataFrame, columns: list[str], source: str, fold_id: int
) -> list[dict]:
    height = frame.height
    return [
        {
            "fold": fold_id,
            "source": source,
            "feature": column,
            "train_rows": height,
            "non_null_pct": (frame.get_column(column).drop_nulls().len() / height * 100)
            if height
            else 0.0,
        }
        for column in columns
    ]


fold_coverage_rows: list[dict] = []
for fold_id, (start, end) in sorted(train_windows.items()):
    in_window = pl.col(DATE_COL).is_between(start, end)
    fold_coverage_rows += _coverage_rows(
        features.filter(in_window), financial_cols, "price-derived", fold_id
    )
    fold_coverage_rows += _coverage_rows(
        temporal_artifact.filter(in_window),
        temporal_feature_cols,
        "model-derived",
        fold_id,
    )
fold_coverage = pl.DataFrame(fold_coverage_rows)

SPARSE_PCT = 5.0
sparse = fold_coverage.filter(pl.col("non_null_pct") < SPARSE_PCT).sort("fold", "feature")
print(f"{fold_coverage.height} (fold, feature) pairs across {len(train_windows)} folds")
print(f"{sparse.height} are below {SPARSE_PCT:.0f}% non-null in their fold's training window")

# %% tags=["results"]
# 展示各折中几乎没有数据的特征，以及跨折变化最大的列在每折中的可用率。此处缺失的特征会被插补，而不会使流程拒绝拟合。
fold_coverage.filter(
    pl.col("feature").is_in(sparse.get_column("feature").unique().to_list())
).pivot(on="fold", index=["source", "feature"], values="non_null_pct").sort("source", "feature")

# %% [markdown]
# <a id="0-data-quality-gate"></a>
#
# ## 0. 数据质量门槛
#
# 在判断特征是否具有预测力之前，先确认数值本身有效：不能有无穷值、完全缺失的列，也不能有大到只能由构造错误导致的收益。本门槛捕捉的是静默错误。
# 衍生特征中的除零错误，或将相邻交割月拼接成连续价格序列时的复权断裂，都不会在此处报错；它们可能到几本笔记本之后，才以无法解释的亏损或模型拒绝拟合的形式显现。
#
# **该门槛有意读取比下方筛查更多的行。** 筛查用于作出选择，因此仅在每个候选特征都有值的验证窗口上运行。本门槛检查产物整体是否可靠；
# 而训练笔记本会读取各折的整个训练窗口，最早可追溯至面板起点，因此其中的错误值无论本笔记本是否筛查，都会进入模型。质量检查遂覆盖留出集之前的整个区间。
# 之所以在留出集之前停止，有两个原因：检查计数会打印出来，读取留出行会把留出集信息写入本笔记本输出；此外，该门槛可以中止运行，若读取了无权查看的数据，
# 笔记本是否执行就会取决于这些数据。

# %%
sealed_features = features.filter(pl.col(DATE_COL) < HOLDOUT_START)
# 这里读取带 fold 信息的产物，而非已解析的表格，原因如上方说明：训练笔记本可以读取每一折的对应值。
sealed_temporal = temporal_artifact.filter(pl.col(DATE_COL) < HOLDOUT_START)
sealed_labels = label_df.filter(pl.col(DATE_COL) < HOLDOUT_START)

print("Price-derived features and the label:")
quality_result = validate_modeling_inputs(
    features_df=sealed_features,
    label_df=sealed_labels,
    feature_cols=[c for c in features.columns if c not in set(JOIN_COLS)],
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="product",
    max_abs_return=MAX_ABS_RETURN,
    max_abs_feature=MAX_ABS_FEATURE,
    fail_on_critical=True,
)

print("Model-derived features, every session before the holdout, and the label:")
temporal_quality = validate_modeling_inputs(
    features_df=sealed_temporal,
    label_df=sealed_labels,
    feature_cols=temporal_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="product",
    max_abs_return=MAX_ABS_RETURN,
    max_abs_feature=MAX_ABS_FEATURE,
    fail_on_critical=True,
)

# %% [markdown]
# <a id="1-can-the-value-be-trusted-at-decision-time"></a>
#
# ## 1. 决策时点能否信任该值？
#
# 每个特征检查两项性质，二者都关注该列是否具备排序条件，而非是否具有预测力。
#
# **覆盖率**是特征有值的行所占比例。某产品在某日没有特征值，就无法参与该日排序；因此稀疏特征排序的资产池子集不断变化，其相关性不能与基于完整截面的相关性直接比较。
#
# **陈旧率**是特征值与同一产品前一时段相同的行所占比例。很少变化的特征，会用近乎相同的顺序排列本周和上周的产品；看似预测了什么，其实预测力来自持续性。
# 变化缓慢不等于失效——季度指标在发布间隔内保持平稳是正常的——但在按周决策的频率下，几乎不动的列无法区分相邻两周。
#
# 任一项未通过，该特征就记为 STOP，不再参与后续筛查。
#
# 教材要求在流水线的此处执行四项正确性检查，这里检查其中两项。另外两项——特征时间戳是否对应其信息实际可用的时点，以及特征和标签是否限定在相同的合格行上——
# 已在 `03_financial_features` 和 `04_model_based_features` 构建列时处理，无法从它们写出的产物中重新推导。
#
# 两项都在验证窗口上衡量，因此按折拟合的特征会在样本外的行上接受评价，而不是在特征尚不存在的区间上评价。

# %%
coverage = {}
staleness = {}
for feat in all_feature_cols:
    coverage[feat] = eval_panel[feat].drop_nulls().len() / n_rows
    ordered = eval_panel.select(["product", DATE_COL, feat]).sort(["product", DATE_COL])
    unchanged = ordered.with_columns(
        (pl.col(feat) == pl.col(feat).shift(1).over("product")).alias("unchanged")
    )["unchanged"].sum()
    # 每种产品的首行没有前一时段，因此不计入分母。
    staleness[feat] = float(unchanged) / max(n_rows - n_symbols, 1)

correctness = {
    feat: coverage[feat] >= MIN_COVERAGE and staleness[feat] <= MAX_STALENESS
    for feat in all_feature_cols
}

n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
print(f"Correctness gate: {n_pass} pass, {n_fail} fail")

if n_fail > 0:
    fail_df = (
        pl.DataFrame(
            {
                "feature": [f for f, ok in correctness.items() if not ok],
                "coverage": [coverage[f] for f, ok in correctness.items() if not ok],
                "staleness": [staleness[f] for f, ok in correctness.items() if not ok],
            }
        )
        .with_columns(
            pl.when(pl.col("coverage") < MIN_COVERAGE)
            .then(pl.lit("coverage"))
            .otherwise(pl.lit("staleness"))
            .alias("failed_on")
        )
        .sort(["failed_on", "feature"])
    )
    with pl.Config(tbl_rows=fail_df.height, fmt_str_lengths=40):
        display(fail_df)

# %% [markdown]
# <a id="2-does-the-feature-sort-next-weeks-returns"></a>
#
# ## 2. 特征能否对下周收益进行有效排序？
#
# 衡量指标为**信息系数**（IC）：每个时段内，按特征给产品排序，再按这些产品随后取得的收益排序，并计算两种排序之间的相关性。
# 每个时段会得到一个数值，本节汇总的就是这组数值。采用排序而非原始值，是因为多空组合依据产品顺序行动，而非产品之间的距离；同时也避免单个异常大的期货收益主导统计量。
#
# 该序列由 `cross_sectional_ic_series` 计算；它同时按时段和产品配对特征与标签，因此每个时段的相关性只基于该时段的截面。若某时段同时拥有两列数值的产品太少，
# 或该时段所有产品的特征值相同，就会丢弃该时段，因为相关性要求被排序对象之间的特征值存在变化。
#
# <a id="why-the-average-of-that-series-needs-a-wider-error-bar-than-it-looks-like-it-needs"></a>
#
# ### 为什么该序列的平均值需要更宽的误差区间
#
# 标签向前跨越多个时段，并且每个时段都计算一次，因此相邻两项观测使用的价格窗口几乎完全重叠，接近于同一测量做了两次。
# 若标准误将它们视为独立观测，就会高估样本所含信息量。Newey-West 标准误正是为此进行校正：估计该序列在所选带宽范围内各滞后阶数上的自相关，并据此扩大误差区间：
#
# $$N_{\text{eff}} \approx \frac{N}{1 + 2\sum_{k=1}^{q} w_k \hat{\rho}_k}$$
#
# 其中 $w_k$ 是 Bartlett 核权重，$\hat{\rho}_k$ 是估计得到的自相关系数。若标签覆盖 $h$ 个重叠时段，有效样本量约为 $N / h$，
# 因此未校正的标准误会比真实值低约 $\sqrt{h}$。带宽取标签期限，并从同一配置项读取，因此二者不会出现不一致。
#
# 下方打印的三个计数与误差区间不是同一量：它们表示在不同校正方式下，有多少特征超过固定 t 统计量阈值。校正越严格，计数会下降，但下降幅度并非与校正程度成正比。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

ic_results = {}
ic_timeseries = {}
for feat in evaluable_features:
    valid = eval_panel.select([DATE_COL, "product", feat, label_col]).drop_nulls()
    ic_df = (
        cross_sectional_ic_series(
            valid.select([DATE_COL, "product", feat]),
            valid.select([DATE_COL, "product", label_col]),
            pred_col=feat,
            ret_col=label_col,
            date_col=DATE_COL,
            entity_col="product",
            method="spearman",
            min_obs=MIN_CROSS_SECTION,
        )
        # 截面过稀的时段会返回 null IC；若某时段所有产品的特征值相同，则会返回 NaN，而 drop_nulls 不会将其移除。
        .drop_nulls("ic")
        .filter(pl.col("ic").is_not_nan())
        .sort(DATE_COL)
    )
    if len(ic_df) >= MIN_IC_DATES:
        # 估计器按照序列的存储顺序读取数据，因此调用方负责排序，并在此处显式保留该步骤。
        ic_results[feat] = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
        ic_timeseries[feat] = ic_df

print(f"Measured an IC series for {len(ic_results)} of {len(evaluable_features)} features")

# %% [markdown]
# <a id="is-it-the-same-in-every-validation-year"></a>
#
# ### 每个验证年份的结果都一致吗？
#
# 某特征的 IC 在一折中为正、下一折中为负，那么它的平均值并不能描述样本中的任何一个周期。对此的衡量指标是**符号一致性**：验证窗口中，平均 IC 与该特征总体均值方向相同的比例。
#
# 与特征*自身*的方向一致才是重点。每个窗口都为负的特征，与每个窗口都为正的特征同样稳定、同样可用——多空组合可以做空它。该面板中最强的相关关系为负，
# 因此，若规则只计算与正方向的一致程度，那么无论阈值如何设置，这些特征都无法被提升。


# %%
def fold_mean_ics(ts: pl.DataFrame) -> list[float]:
    """计算 IC 序列在每折验证窗口内的均值。"""
    out = []
    for split in splits:
        window = ts.filter(
            (pl.col(DATE_COL) >= _as_date(split["val_start"]))
            & (pl.col(DATE_COL) <= _as_date(split["val_end"]))
        )
        if len(window) >= MIN_FOLD_DATES:
            out.append(window["ic"].mean())
    return out


fold_stats = {}
for feat in ic_results:
    fold_ics = fold_mean_ics(ic_timeseries[feat])
    if fold_ics:
        pooled_sign = np.sign(ic_results[feat]["mean_ic"])
        agreeing = sum(1 for ic in fold_ics if np.sign(ic) == pooled_sign and pooled_sign != 0)
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": agreeing / len(fold_ics),
            "worst_fold_ic": min(fold_ics),
            "best_fold_ic": max(fold_ics),
            "median_fold_ic": float(np.median(fold_ics)),
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= MIN_SIGN_CONSISTENCY)
print(
    f"{n_consistent} features keep their own sign in at least "
    f"{MIN_SIGN_CONSISTENCY:.0%} of the validation windows"
)

# %% [markdown]
# <a id="3-correcting-for-having-tested-every-feature-at-once"></a>
#
# ## 3. 校正同时检验所有特征的影响
#
# 显著性水平为 5%，意味着即使没有任何特征包含信息，每 20 次检验中也会有一次因噪声而通过。进行几十项检验时，即使没有有效特征，也预期会出现少数表面上的发现。
# Benjamini-Hochberg 方法控制**错误发现率**：在本笔记本宣布显著的特征中，预期属于噪声的比例不超过配置水平。该方法按 p 值排序，并按排序名次与逐渐放宽的阈值比较；
# 这比要求完全没有假阳性更宽松，因此适用于产出待进一步调查的候选名单，而非单独作出一个结论。
#
# **必须说明搜索了哪些内容，否则校正后的 p 值没有意义。** 此处的搜索集合是两个上游笔记本写出的全部列，每列都针对同一标签筛查一次。
# 价格派生列包括 `03_financial_features` 构建的期限结构、carry、动量、波动率、技术和日历特征族；模型派生列则是 `04_model_based_features` 中的三个特征族。
# 两个笔记本都没有通过扫描参数网格来搜索与该标签的相关性，因此候选集合本身不是搜索的产物；下方的计数才是正确的分母。本校正看不到跨预测期限的搜索，
# 第 3.4 节会揭示这一点。
#
# 下方打印三个层级。**未校正**忽略上述两项问题。**Newey-West** 考虑标签窗口重叠，但不考虑检验次数。**错误发现率校正**则同时考虑二者。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

# 构建评估汇总表
eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": ["temporal" if f in temporal_cols else "financial" for f in feature_names],
        "ic_mean": [ic_results[f]["mean_ic"] for f in feature_names],
        "hac_se": [ic_results[f]["hac_se"] for f in feature_names],
        "hac_t": [ic_results[f]["t_stat"] for f in feature_names],
        "hac_p": p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
        "naive_t": [ic_results[f]["naive_t_stat"] for f in feature_names],
    },
    schema_overrides={
        "ic_mean": pl.Float64,
        "hac_se": pl.Float64,
        "hac_t": pl.Float64,
        "hac_p": pl.Float64,
        "fdr_p": pl.Float64,
        "fdr_sig": pl.Boolean,
        "naive_t": pl.Float64,
    },
).sort(pl.col("ic_mean").cast(pl.Float64, strict=False).abs(), descending=True)

# 未校正层级读取未校正的 t 统计量；上方 `p_values` 保存的是 Newey-West 校正后的 p 值，若在此读取它，就会使两个层级成为同一种检验。
n_significant_naive = sum(1 for f in feature_names if abs(ic_results[f]["naive_t_stat"]) > NAIVE_T)
n_significant_hac = sum(1 for f in feature_names if abs(ic_results[f]["t_stat"]) > NAIVE_T)
n_significant_fdr = int(fdr_result["n_rejected"])


def shrinkage(numerator: int, denominator: int) -> str:
    """未校正检验宣布的特征数是校正后多少倍，或说明为何无法计算该比率。"""
    if denominator == 0:
        return "undefined - the corrected test announces nothing"
    return f"{numerator / denominator:.2f}x"


print(f"Searched set: {len(feature_names)} features, one label")
print(f"  uncorrected, |t| > {NAIVE_T}:      {n_significant_naive}")
print(f"  Newey-West, |t| > {NAIVE_T}:       {n_significant_hac}")
print(f"  false-discovery, q < {FDR_ALPHA}:   {n_significant_fdr}")
print(f"  uncorrected / Newey-West:      {shrinkage(n_significant_naive, n_significant_hac)}")
print(f"  uncorrected / false-discovery: {shrinkage(n_significant_naive, n_significant_fdr)}")

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 平均值背后的序列
#
# 上方每个数值都是逐时段 IC 序列的单行摘要，而摘要会掩盖两种看起来同样不错的平均值来源：一种关联只存在于单个阶段，前后序列都很平；
# 另一种序列在验证窗口间改变符号，平均后得到的值却没有任何周期实际达到。因此，对于绝对平均值最大的特征，先绘出序列，再将其压缩为摘要。
#
# 细线是逐时段 IC，在该纵轴尺度下大多表现为噪声；粗线是约半年窗口的滚动均值，可使阶段性表现显现出来。水平线表示全样本平均值及其 Newey-West 置信区间——
# 区间刻画平均值的不确定性，而非序列本身的分布；图表正是要显示二者的区别。

# %%
series_features = eval_summary.head(LEADING_FOR_SERIES)["feature"].to_list()

fig = make_subplots(
    rows=len(series_features), cols=1, shared_xaxes=True, subplot_titles=series_features
)
for row, feat in enumerate(series_features, start=1):
    series = ic_timeseries[feat].sort(DATE_COL)
    bands = compute_ic_uncertainty(series, horizon=HAC_MAXLAGS, ic_col="ic")
    dates = series[DATE_COL].to_list()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].to_list(),
            mode="lines",
            line=dict(color=GRAY_FILLS["muted"], width=0.6),
            name="One session",
            legendgroup="session",
            showlegend=row == 1,
        ),
        row=row,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=series["ic"].rolling_mean(ROLLING_DAYS, min_samples=ROLLING_DAYS).to_list(),
            mode="lines",
            line=dict(color=COLORS["blue"], width=1.4),
            name="Rolling mean",
            legendgroup="rolling",
            showlegend=row == 1,
        ),
        row=row,
        col=1,
    )
    for value, dash, label, group in (
        (bands["mean_ic"], "solid", "Full-sample average", "mean"),
        (bands["ci_hac_lower"], "dot", "Its Newey-West interval", "band"),
        (bands["ci_hac_upper"], "dot", None, None),
    ):
        fig.add_hline(y=value, line=dict(color=COLORS["amber"], width=1, dash=dash), row=row, col=1)
        if label and row == 1:
            fig.add_trace(
                go.Scatter(
                    x=[dates[0]],
                    y=[value],
                    mode="lines",
                    line=dict(color=COLORS["amber"], width=1, dash=dash),
                    name=label,
                    legendgroup=group,
                ),
                row=row,
                col=1,
            )
    fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8), row=row, col=1)
fig.update_yaxes(title_text="Rank correlation")
fig.update_layout(
    template="ml4t",
    height=200 * len(series_features) + 140,
    width=900,
    title_text="The daily IC swings far wider than the mean it averages to",
    legend=dict(orientation="h", y=-0.12),
)
show_plotly_with_alt(
    fig,
    "One stacked time-series panel per feature. In each, the per-session rank correlation is a "
    "pale line filling most of the vertical range, swinging between roughly plus and minus 0.5 "
    "from one session to the next. Over it sit a dark rolling mean that stays within a narrow "
    "band near zero, a flat full-sample average line, and a dashed Newey-West interval around "
    "that average. The session-by-session scatter is an order of magnitude wider than the mean "
    "it averages to, which is the comparison the figure is making.",
)

# %% [markdown]
# <a id="every-feature-ranked-with-the-correction-attached"></a>
#
# ### 全部特征的排序及其校正结果
#
# 条形表示平均 IC，并按大小排序；每个条形旁的数值是其 Newey-West t 统计量。本节及下一节中，颜色始终表示同一件事：该特征是否通过错误发现率控制。
# 二者要结合起来看：条形可能很长，却仍未着色，说明该关联相对其他特征较强，但相对于自身的不确定性仍不够显著。

# %%
top = eval_summary.head(min(RANKED_SHOWN, len(eval_summary))).sort("ic_mean")

SURVIVES, DOES_NOT = COLORS["blue"], GRAY_FILLS["muted"]

fig = go.Figure(
    go.Bar(
        x=top["ic_mean"].to_list(),
        y=top["feature"].to_list(),
        orientation="h",
        marker_color=[SURVIVES if sig else DOES_NOT for sig in top["fdr_sig"].to_list()],
        text=[f"t={value:.1f}" for value in top["hac_t"].to_list()],
        textposition="outside",
        showlegend=False,
    )
)
for colour, label in ((SURVIVES, "Clears false-discovery control"), (DOES_NOT, "Does not")):
    fig.add_trace(go.Bar(x=[None], y=[None], orientation="h", marker_color=colour, name=label))
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
# t 统计量标注在条形末端之外，因此坐标轴范围必须超出最长条形，否则最左侧标签会与特征名称重叠。
ic_span = max(abs(value) for value in top["ic_mean"].to_list()) * 1.35
fig.update_layout(
    template="ml4t",
    height=620,
    width=900,
    title_text="Mean rank correlation with the forward return, by feature",
    xaxis_title="Mean cross-sectional rank correlation with the forward return",
    xaxis_range=[-ic_span, ic_span],
    yaxis_title="Feature",
    margin=dict(l=170),
    legend=dict(orientation="h", y=-0.14),
)
show_plotly_with_alt(
    fig,
    "Horizontal bar chart of the mean cross-sectional rank correlation with the forward return, "
    "one bar per feature, sorted from the most positive at the top through zero to the most "
    "negative at the bottom, with each bar annotated by its t-statistic. The volatility family "
    "occupies the positive end, with carry_21d among it; mom_accel_long sits alone at the "
    "negative end, with the carry-momentum features above it. Every bar is small, within a few "
    "hundredths of zero. Bars are shaded by whether they clear false-discovery control, and "
    "the whole chart is in the colour that does not.",
)

# %% [markdown]
# <a id="the-same-features-one-window-at-a-time"></a>
#
# ### 分别查看各窗口中的同一组特征
#
# 上方的平均值基于整个样本区间。这里展示同一指标在各验证窗口内分别计算的结果：每个窗口一个点，并标出中位数。若某特征的点都在零的一侧，整体平均值就能描述它；
# 若这些点跨越零，平均值就折中了相互矛盾的周期。点和标记由符号一致性筛查所用的同一函数生成，因此标记值始终是旁边所绘窗口值的中位数。

# %%
fold_features = [f for f in eval_summary["feature"].to_list() if f in fold_stats][:FOLDS_SHOWN]
fig = go.Figure()
for feat in fold_features:
    per_fold = fold_mean_ics(ic_timeseries[feat])
    fig.add_trace(
        go.Scatter(
            x=per_fold,
            y=[feat] * len(per_fold),
            mode="markers",
            marker=dict(color=GRAY_FILLS["muted"], size=7),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[fold_stats[feat]["median_fold_ic"]],
            y=[feat],
            mode="markers",
            marker=dict(color=COLORS["amber"], size=11, symbol="diamond"),
            showlegend=False,
        )
    )
fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
fig.update_layout(
    template="ml4t",
    height=520,
    width=900,
    title_text="Each leading feature's mean rank correlation, window by window",
    xaxis_title="Mean rank correlation within one validation window (diamond marks the middle one)",
    margin=dict(l=170),
)
show_plotly_with_alt(
    fig,
    "Dot plot with one row per leading feature. Each row shows the feature's mean rank "
    "correlation in each validation window as a small grey dot, with an amber diamond marking "
    "the middle window. A vertical rule marks zero. Eight of the twelve rows have one dot on "
    "the far side of that rule and carry_momentum_5d has two, so the feature's direction "
    "reverses in some window; three rows, ret_252d, carry_21d and mom_accel_long, keep every "
    "dot on one side. Within a row the dots are spread across much of the "
    "chart's width, so the disagreement between windows is the dominant feature of the "
    "picture rather than the position of any one of them.",
)

# %% [markdown]
# <a id="what-the-overlap-correction-costs"></a>
#
# ### 重叠校正带来的变化
#
# 每个特征一个点，横纵坐标分别是校正前和校正后的 t 统计量。虚线表示二者相等。上半区中位于虚线下方的点，或下半区中位于虚线上方的点，
# 都表示把重叠观测视为独立时高估了该特征的证据强度。

# %%
fig = go.Figure(
    go.Scatter(
        x=eval_summary["naive_t"].to_list(),
        y=eval_summary["hac_t"].to_list(),
        mode="markers",
        marker=dict(
            color=[SURVIVES if s else DOES_NOT for s in eval_summary["fdr_sig"].to_list()],
            size=7,
        ),
        text=eval_summary["feature"].to_list(),
        showlegend=False,
    )
)
max_t = (
    max(
        eval_summary["naive_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
        eval_summary["hac_t"].cast(pl.Float64, strict=False).abs().max() or 1.0,
    )
    * 1.1
)
fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line=dict(dash="dash", color=GRAY_FILLS["border"]),
        showlegend=False,
    )
)
fig.update_layout(
    template="ml4t",
    height=480,
    width=760,
    title_text="Overlapping labels pull every t-statistic toward zero",
    xaxis_title="t-statistic treating each session as independent",
    yaxis_title="t-statistic after the Newey-West correction",
)
show_plotly_with_alt(
    fig,
    "Scatter plot of each feature's t-statistic after the Newey-West correction against the "
    "same t-statistic computed as if sessions were independent, with a dashed 45-degree "
    "reference line. Every point sits between that line and the horizontal axis rather than on "
    "it, so each corrected value is smaller in magnitude than the uncorrected one, and the gap "
    "widens with distance from the origin. Points are shaded by whether the feature clears "
    "false-discovery control, and all of them are in the colour that does not.",
)

# %% [markdown]
# 校正会将点推向横轴，这正是 IC 序列存在正自相关时应有的效果：同一证据不再被重复计数。错误发现率控制随后再根据特征检验数量施加第二项惩罚，
# 使用保留色绘出的特征才同时通过两项校正。

# %% [markdown]
# <a id="the-same-features-against-the-other-forward-horizon"></a>
#
# ### 用另一个前向期限评估同一组特征
#
# 上方所有内容都只读取一个标签。本案例还构建了一个更长期限的前向收益；两者的差异会影响策略如何使用特征：若某种关联在周频期限存在、到月频期限已消失，
# 无论其平均值如何，都无法据此持有一个月。在每个已声明的期限上重复测量，也能显示搜索规模——筛查两个期限后只报告较优者，就是上方错误发现率校正无法识别的搜索，
# 因为它只收到一组 p 值。
#
# 每个期限都按自身的时序边界避开留出集。较长的前向收益较晚才确定，因此某个时段对周频标签而言稳妥地位于开发期内，但对月频标签而言，其结果可能在留出期内才实现。
# 因此，对每种期限都要分别剔除距离留出集起点不足一个该期限的时段。
#
# 计数按照每种*产品*自身的交易时段进行，而非按照整个市场的交易时段。这里各产品使用不同日历：股指合约在该窗口内有 2,170 个时段，谷物合约则超过 3,750 个；
# 因此市场的 21 个时段可能远少于某种产品自身的 21 个时段，按市场日历封存的一行，其结果仍可能落入留出集。按产品自身计数才能让封存对所有产品含义一致。
#
# 每个特征、每个期限报告两个量。**平均 IC**表示相关性的水平。**IC 信息比率**是该平均值除以其在验证窗口之间的变化幅度，可视为按单位不稳定性衡量同一指标。
# 信息比率有意按窗口而非时段计算：较长期限下相邻时段的重叠程度更高，按时段计算会因此抬高较长期限的比率，而这与特征本身无关。

# %%
leaders = eval_summary.head(HORIZON_SHOWN)["feature"].to_list()
horizon_rows = []
for variant_label, variant_horizon in LABEL_HORIZONS.items():
    variant = (
        pl.read_parquet(CASE_DIR / "labels" / f"{variant_label}.parquet")
        .filter(pl.col("position") == 0)
        .select([*JOIN_COLS, variant_label])
    )
    # 标签期限按产品自身的交易时段推进，而各产品交易时段并不相同：RTY 在该窗口内有 2,170 个时段，谷物则超过 3,750 个。
    # 因此若按全市场日历计算期限，对跳过部分时段的产品就会少算；留下的那行，其结果可能在留出集内才确定。于是每行都在所属产品的序列中查找结果确定时段，
    # 且只有该时段早于留出集时才保留该行。
    sealed = (
        variant.sort(["product", DATE_COL])
        .with_columns(pl.col(DATE_COL).shift(-variant_horizon).over("product").alias("_settles"))
        .filter(pl.col("_settles").is_not_null() & (pl.col("_settles") < HOLDOUT_START))
        .drop("_settles")
    )
    joined = eval_panel.select([*JOIN_COLS, *leaders]).join(sealed, on=JOIN_COLS, how="inner")
    assert joined.is_empty() or joined[DATE_COL].max() < HOLDOUT_START
    for feat in leaders:
        valid = joined.select([DATE_COL, "product", feat, variant_label]).drop_nulls()
        series = (
            cross_sectional_ic_series(
                valid.select([DATE_COL, "product", feat]),
                valid.select([DATE_COL, "product", variant_label]),
                pred_col=feat,
                ret_col=variant_label,
                date_col=DATE_COL,
                entity_col="product",
                method="spearman",
                min_obs=MIN_CROSS_SECTION,
            )
            .drop_nulls("ic")
            .filter(pl.col("ic").is_not_nan())
            .sort(DATE_COL)
        )
        if len(series) < MIN_IC_DATES:
            continue
        window_means = fold_mean_ics(series)
        dispersion = float(np.std(window_means, ddof=1)) if len(window_means) > 1 else float("nan")
        horizon_rows.append(
            {
                "feature": feat,
                "horizon": variant_horizon,
                "ic_mean": float(series["ic"].mean()),
                "icir": float(np.mean(window_means)) / dispersion if dispersion else float("nan"),
            }
        )

horizon_ic = pl.DataFrame(horizon_rows)
print(
    f"Horizon profile: {len(leaders)} features across "
    f"{horizon_ic['horizon'].n_unique()} declared forward horizons"
)

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=("Average rank correlation", "Average divided by its spread across windows"),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feat in leaders:
    profile = horizon_ic.filter(pl.col("feature") == feat).sort("horizon")
    if not len(profile):
        continue
    at_primary = profile.filter(pl.col("horizon") == PRIMARY_HORIZON)
    if not len(at_primary):
        continue
    positive = float(at_primary["ic_mean"][0]) > 0
    group = "Positive at the primary horizon" if positive else "Negative at the primary horizon"
    line = dict(color=COLORS["blue"] if positive else COLORS["copper"], width=1.6)
    for column, column_index in (("ic_mean", 1), ("icir", 2)):
        fig.add_trace(
            go.Scatter(
                x=profile["horizon"].to_list(),
                y=profile[column].to_list(),
                mode="lines+markers",
                line=line,
                opacity=0.85,
                name=group,
                legendgroup=group,
                showlegend=column_index == 1 and group not in shown_direction,
                hovertext=feat,
            ),
            row=1,
            col=column_index,
        )
    shown_direction.add(group)
fig.add_hline(y=0, line=dict(color=GRAY_FILLS["border"], width=0.8))
fig.update_layout(
    template="ml4t",
    height=460,
    width=980,
    title_text="Every leading feature keeps its direction at the longer horizon",
    legend=dict(orientation="h", y=-0.22),
)
for column_index in (1, 2):
    fig.update_xaxes(
        title_text="Forward horizon (sessions)",
        tickmode="array",
        tickvals=sorted(LABEL_HORIZONS.values()),
        row=1,
        col=column_index,
    )
fig.update_yaxes(title_text="Mean rank correlation", row=1, col=1)
fig.update_yaxes(title_text="Mean divided by its spread across windows", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two side-by-side slope panels, each with one line per leading feature joining its value at "
    "the 5-session horizon to its value at the 21-session horizon. Lines are coloured by their "
    "sign at the primary horizon. In the left panel, measuring the mean rank correlation, the "
    "positive and negative groups stay cleanly on their own sides of zero at both horizons and "
    "no line crosses over. The right panel divides each mean by its spread across windows; the "
    "same separation holds there, and every line moves toward zero from the shorter horizon "
    "to the longer.",
)

# %% [markdown]
# <a id="4-what-shape-is-the-relationship"></a>
#
# ## 4. 这种关系呈现什么形态？
#
# 相关性说明特征与收益共同变化，却不能说明二者关系是否可以由模型用一条直线表达。本节按特征将产品分成五档，并从最低档到最高档读取各档平均收益。
# 若收益从头到尾持续上升或下降，一个系数就能表示这种关系；若在中间转向，则说明存在信息，但线性模型无法捕捉，后续笔记本中的树模型或许可以。
#
# **每个时段内部单独分档，且每个时段权重相同。** 旁边的相关性是在某日对产品相互排序，因此收益剖面也必须采用相同方式构建。
# 若在整个面板的所有行上只分一次档，就会把不同年份的观测放在一起排序，让特征随时间的变化代替其跨产品的差异；这回答的是另一个问题，也可能与旁边的相关性相矛盾，
# 而笔记本中没有任何办法调和这种矛盾。
#
# 每档绘制两个汇总值。**均值**表示持有该档所有产品的组合会取得什么收益；**中位数**代表典型产品。二者不一致时，差异来自少数大额收益，而非关系形态；
# 秩相关更接近中位数所反映的情况。

# %% [markdown]
# 图中优先展示通过错误发现率控制的特征，其余位置再展示绝对相关性最大的特征，因此即使通过校正的特征很少，图表仍然有信息量。

# %%
fdr_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()
top_features_for_shape = (
    fdr_shape + [f for f in eval_summary["feature"].to_list() if f not in fdr_shape]
)[:SHAPE_SHOWN]

QUANTILE_LABELS = [f"Q{i + 1}" for i in range(N_QUANTILES)]

monotonicity_scores = {}
quantile_spreads = {}
for feat in top_features_for_shape:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_CROSS_SECTION,
    )
    if profile is None or profile.periods_used < MIN_IC_DATES:
        continue
    quantile_spreads[feat] = {
        "q_means": profile.means,
        "q_medians": profile.medians,
        "spread": profile.spread,
    }
    # 记录的形态得分是分桶位置与平均收益之间的秩相关：剖面一路上升时为 1，一路下降时为 -1，在中间转向时接近零。
    monotonicity_scores[feat] = profile.monotonicity

# %%
if quantile_spreads:
    n_show = min(SHAPE_SHOWN, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    n_rows_fig = (n_show + 2) // 3
    fig = make_subplots(rows=n_rows_fig, cols=3, subplot_titles=feats_to_show, shared_yaxes=True)
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, 3)
        fig.add_trace(
            go.Bar(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_means"],
                marker_color=COLORS["blue"],
                name="mean",
                legendgroup="mean",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
        fig.add_trace(
            go.Scatter(
                x=QUANTILE_LABELS,
                y=quantile_spreads[feat]["q_medians"],
                mode="markers",
                marker=dict(color=COLORS["amber"], size=9, symbol="diamond"),
                name="median",
                legendgroup="median",
                showlegend=idx == 0,
            ),
            row=r + 1,
            col=c + 1,
        )
    # 所有面板共用一个 y 轴范围：并排绘制是为了比较其高度，若分别自动缩放就会破坏这一点。
    span = max(
        abs(value)
        for feat in feats_to_show
        for key in ("q_means", "q_medians")
        for value in quantile_spreads[feat][key]
    )
    fig.update_yaxes(range=[-1.15 * span, 1.15 * span])
    fig.update_yaxes(title_text="Mean forward return", col=1)
    fig.update_layout(
        template="ml4t",
        height=260 * n_rows_fig + 60,
        width=900,
        title_text="Each profile runs in the direction its own correlation gives it",
        legend=dict(orientation="h", y=-0.08),
    )
    show_plotly_with_alt(
        fig,
        "A grid of small bar charts, one per feature, each showing mean forward return across "
        "the five quintiles of that feature from Q1 to Q5, with a diamond marking the median "
        "beside every bar. All panels share one vertical scale. The four volatility features "
        "and dist_from_6m_low rise from Q1 to a peak at Q4 and ease at Q5, and mom_accel_long "
        "steps down, high in Q1 and Q2 and near zero from Q3 on, each matching the sign of its "
        "own rank correlation. The medians mostly track the means; the Q4 bars of vol_63d and "
        "dist_from_6m_low run past their markers.",
    )

# %% [markdown]
# 从这些面板中应读出三点：收益剖面是一路上升/下降还是中途转向，这决定了单一系数能否表示它；收益是否沿相关性所暗示的方向变化。二者通常一致，
# 因为都在时段内构造，但它们是不同统计量——若剖面两端平坦、中间转向，平均值可能朝任一方向，因此二者不一致时应进一步调查，而不是直接接受结果。
# 还要看中位数标记是否跟随条形：若跟随，关系形态属于典型产品；若条形显著超出标记，则该档的均值由少数大额收益拉动。
#
# 收益剖面升至第四档、第五档又回落一部分的情况很常见，值得与平坦关系区分开。信息确实存在，但线性模型只能对各档排序拟合一个系数，因而会把这种反转平均掉；
# 树模型则可以单独捕捉最高档。

# %% [markdown]
# <a id="5-which-candidates-are-the-same-evidence-twice"></a>
#
# ## 5. 哪些候选特征重复表达了同一证据？
#
# 两个名称不同、但数值几乎相同的特征并不包含双倍信息；筛查若分别检验它们却会计为两项发现，而同时拟合二者的模型会把一个效应分摊到两个彼此抵消的系数上。
# 本节对此做两件事：按特征的构造来源分组，并列出相关性足够高、应作为同一项证据看待的特征对。
#
# 分组依据是名称，因为名称在上游按构造来源指定：期限结构特征的列名带有期限结构前缀。这样分组成本低，但有一个脆弱点——若上游重命名某列，它就会被归入兜底类别；
# 因此值得查看兜底类别，而不能直接跳过。
#
# 各特征族的构造来源如下：
#
# - **carry**——最接近交割的合约与其后一个合约之间的价差，以及价差的变化。若近月合约价格高于远月合约，多头随交割临近而向后展期时会转入价格更低的合约，
#   该合约价格随后向现货价格收敛；价差大小是衡量这项收益的标准指标。此类特征还包括三个合约价格梯级的曲率，用于判断价差是均匀扩大还是呈弯曲形态。
# - **动量**——不同回看窗口内的历史收益及其变化率。
# - **波动率**——产品自身收益的实际变异程度，包含多个回看窗口及其比值。
# - **夏普比率**——某一历史窗口的收益除以同一窗口内的波动率。
# - **技术指标**——相对强弱指数、价格偏离移动平均线的距离、以及距离滚动高点或低点的程度等图表指标。
# - **日历**——时段在一年或展期周期中的位置。
# - **temporal_arima**、**temporal_regime**、**temporal_fft**——三个模型派生特征族：时序模型拟合后的预测及误差、处于某个拟合市场状态的概率，以及从价格序列频率成分中提取的量。


# %%
def assign_feature_family(name: str) -> str:
    """将特征名称映射到其构造来源对应的特征族。"""
    if any(k in name for k in ["carry", "curvature"]):
        return "carry"
    if name.startswith("ret_") or "mom" in name.lower():
        return "momentum"
    if name.startswith("vol_") or name in ("vr_63d",):
        return "volatility"
    if "sharpe" in name:
        return "sharpe"
    if any(name.startswith(p) for p in ["rsi", "ma_ratio", "dist_from", "ts_mom"]):
        return "technical"
    if any(k in name for k in ["month_", "quarter", "roll_", "season", "day_of_year"]):
        return "calendar"
    if any(k in name for k in ["rank", "composite", "ls_signal", "risk_adj"]):
        return "cross_sectional"
    return "other"


families = {feat: assign_feature_family(feat) for feat in all_feature_cols}

# 模型派生列则按生成它们的估计器分组，因为它们共有的是模型，而非底层价格指标。
for feat in temporal_cols:
    if "regime" in feat.lower() or "hmm" in feat.lower():
        families[feat] = "temporal_regime"
    elif "fft" in feat.lower() or "spectral" in feat.lower():
        families[feat] = "temporal_fft"
    elif "arima" in feat.lower():
        families[feat] = "temporal_arima"
    else:
        families[feat] = "temporal_other"

# %% [markdown]
# 两两相关性只基于部分时段计算，而非使用全部时段。该指标衡量两个特征列之间的相关性，在样本期内变化缓慢，因此只用数百个时段就能达到与全样本相近的估计效果，
# 而计算成本只是整个面板完整两两相关矩阵的一小部分。

# %%
CORRELATION_SAMPLE_SESSIONS = 200
sample_step = max(1, n_dates // CORRELATION_SAMPLE_SESSIONS)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
corr_matrix = (
    eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates))
    .select(evaluable_features)
    .to_pandas()
    .corr(method="spearman")
)

high_corr_pairs = [
    (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
    for i in range(len(corr_matrix))
    for j in range(i + 1, len(corr_matrix))
    if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT
]
print(
    f"{len(high_corr_pairs)} feature pairs correlate above {REDUNDANCY_CUT:.2f}, "
    f"out of {len(evaluable_features) * (len(evaluable_features) - 1) // 2} pairs"
)

# %% [markdown]
# <a id="which-families-the-candidates-fall-into"></a>
#
# ### 候选特征所属的特征族
#
# 每个特征族一行：该族贡献的特征数、平均相关性强度，以及通过错误发现率控制的特征数。平均绝对相关性显示哪些特征族值得关注；带符号的平均值则显示该族总体方向一致还是相互抵消。

# %%
fdr_sig_features = set(eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list())
fam_df = (
    pl.DataFrame(
        [
            {
                "feature": feat,
                "family": families.get(feat, "other"),
                "ic": ic_results[feat]["mean_ic"],
                "fdr_sig": feat in fdr_sig_features,
            }
            for feat in ic_results
        ]
    )
    .group_by("family")
    .agg(
        pl.len().alias("n_features"),
        pl.col("ic").abs().mean().alias("avg_abs_ic"),
        pl.col("ic").mean().alias("avg_ic"),
        pl.col("fdr_sig").sum().alias("n_fdr_sig"),
    )
    .sort("avg_abs_ic", descending=True)
)
with pl.Config(tbl_rows=fam_df.height):
    display(fam_df)

# %% [markdown]
# <a id="the-strongest-pairs"></a>
#
# ### 相关性最强的特征对
#
# 对如此多的特征绘制完整相关矩阵会让刻度标签小到无法阅读，且大部分区域都是空白。需要判断的是哪些特征对重复计为同一项证据，因此改为对相关性最强的特征对排序。
# 超过阈值的数量会打印在标题之外，避免数量变化后标题内容过时。

# %%
ranked_pairs = sorted(high_corr_pairs, key=lambda item: -abs(item[2]))[:TOP_PAIRS]
if ranked_pairs:
    # 坐标轴以零为起点，并只延伸到特征对实际达到的范围；这样即使所有特征对的相关系数同号，也不会让半条坐标轴空着。
    rhos = [rho for _, _, rho in ranked_pairs]
    pair_range = [min(0.0, min(rhos)) - 0.05, max(0.0, max(rhos)) + 0.05]
    fig = go.Figure(
        go.Bar(
            x=[rho for _, _, rho in ranked_pairs][::-1],
            y=[f"{a} / {b}" for a, b, _ in ranked_pairs][::-1],
            orientation="h",
            marker_color=[
                COLORS["blue"] if rho > 0 else COLORS["copper"] for _, _, rho in ranked_pairs
            ][::-1],
            showlegend=False,
        )
    )
    fig.add_vline(x=0, line=dict(color=GRAY_FILLS["border"], width=1))
    fig.update_layout(
        template="ml4t",
        height=520,
        width=900,
        title_text="The strongest pairs are near-duplicates, not merely related",
        xaxis_title="Pairwise Spearman correlation",
        xaxis_range=pair_range,
        yaxis_title="Feature pair",
        margin=dict(l=260),
    )
    show_plotly_with_alt(
        fig,
        "Horizontal bar chart of pairwise Spearman correlation, one bar per feature pair, "
        "sorted from the most correlated at the top. Every bar but one reaches past 0.9 to the "
        "right and the strongest approaches 1.0; the exception, fft_spectral_entropy against "
        "fft_energy_126d, reaches past minus 0.9 to the left. The bars shorten only slightly "
        "down the list, so the chart is a nearly flat block rather than a decaying one. The pair labels show why: "
        "most are the same quantity at two windows or a level beside its own rank.",
    )

# %% [markdown] tags=["results"]
# **在这些验证窗口中，carry 的水平和变化方向相反。** 经典 carry 解释认为近月比远月贵得越多，滚动持有多头的收益越高，因此排名通常做多高值。水平特征符合这一方向：21 个时段平均的 `carry_21d` 拥有最大的 Newey-West t 值，五个窗口符号一致；`carry_pct` 和 `carry_rank` 同向但更弱。`carry_momentum_5d` 和 `carry_momentum_21d` 却为负，近期 carry 上升的品种下一周表现更差。家族内取平均时，两种方向几乎抵消。
#
# 现有证据允许两种解释：变化体现了独立于 carry 溢价的短期反转，或体现 carry 水平自身的短期均值回归。单变量、单期限的相关筛选无法区分，需由同时包含两类列的模型进一步检验。将两者并列时必须保留符号，所以排名图展示带符号的结果。

# %% [markdown]
# <a id="6-one-decision-per-feature"></a>
#
# ## 6. 每个特征一项决定
#
# 按下方规则指定教材表 7.2 中的三种结果。
#
# | 决策 | 条件 | 路径 |
# |----------|----------|-------|
# | **STOP** | 未通过覆盖率或陈旧率门槛 | - |
# | **PROCEED** | 通过错误发现率控制 | 确认 |
# | **PROCEED** | 足够多的验证窗口中方向与总体方向一致，*且*平均相关性超过下限 | 探索 |
# | **REVISE** | 其他所有情况 | - |
#
# **通往 PROCEED 的两条路径是二选一，而非需要同时满足的条件。** 特征只需符合其中一条，因此达到 PROCEED 的特征数可能多于通过错误发现率控制的数量，
# 两类特征不能互换看待。每行的 `note` 列记录触发了哪条路径；若只读决策而不看该列，就会把已确认和未确认的特征当作同一种发现。
#
# **探索路径是筛选器，不是检验。** 第 7.4 节区分两种流程：探索流程根据稳定性而非峰值显著性提升候选，确认流程则不同。这里采用的是前者。
# 这是因为在 30 种产品的周频截面上，错误发现率控制通常一个特征也无法通过；若筛查返回空候选名单，建模笔记本就无法据此判断哪些候选值得消耗计算资源。
# 相关性下限是一个判断标准：关联弱到什么程度时，仍值得纳入需承担 `config/setup.yaml` 所声明回测成本的策略——佣金、买卖价差和展期滑点。
# 秩相关无法换算为收益，因此不能根据这些成本计算出该下限；这正是下限需要明确给出而不能推导的原因，也说明通过此路径进入 PROCEED 的特征尚未得到确认。
#
# **REVISE 表示尚未排除。** 它既不是较弱的 PROCEED，也不是拒绝：它表示本次筛查未发现该特征独立有效的证据；一个特征单独使用可能无效，与其他特征组合时却可能有用。
# 只有 STOP 表示该列本身不可用。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", "correctness_fail")
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_features
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= MIN_SIGN_CONSISTENCY and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# <a id="the-record-this-notebook-hands-on"></a>
#
# ### 本笔记本交付的记录
#
# 每个候选特征一行，记录决策及作出该决策所依据的全部内容，使读者无需重新运行筛查即可对规则提出异议。`20_strategy_synthesis/02_feature_evaluation` 会读取全部九个案例的该文件，
# 并比较各案例发现了多少内容。
#
# 逐时段相关系数序列以长表形式一并写出。它是上方各标量所汇总的原始数据，也是第 3 节图表的来源。

# %%
ledger_rows = []
for feat in all_feature_cols:
    decision, note = triage[feat]
    row = {
        "feature": feat,
        "family": families.get(feat, "other"),
        "source": "temporal" if feat in temporal_cols else "financial",
        "ic_mean": ic_results.get(feat, {}).get("mean_ic"),
        "hac_t": ic_results.get(feat, {}).get("t_stat"),
        "hac_p": ic_results.get(feat, {}).get("p_value"),
        "fdr_p": None,
        "fdr_sig": False,
        "sign_consistency": fold_stats.get(feat, {}).get("sign_consistency"),
        "worst_fold_ic": fold_stats.get(feat, {}).get("worst_fold_ic"),
        "monotonicity": monotonicity_scores.get(feat),
        "coverage": coverage[feat],
        "staleness": staleness[feat],
        "decision": decision,
        "note": note,
    }
    match = eval_summary.filter(pl.col("feature") == feat)
    if len(match) > 0:
        row["fdr_p"] = match["fdr_p"][0]
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

ic_ts_all = pl.concat(
    [ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()]
)
ic_ts_all.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

print(f"Wrote {display_path(EVAL_DIR / 'triage_ledger.parquet')}, {triage_ledger.height} rows")
print(f"Wrote {display_path(EVAL_DIR / 'ic_timeseries.parquet')}, {ic_ts_all.height} rows")

# %% [markdown]
# <a id="how-the-decisions-divide-and-by-which-route"></a>
#
# ### 各类决定的数量及其进入路径

# %%
decision_summary = (
    triage_ledger.group_by("decision", "note")
    .agg(pl.len().alias("n_features"))
    .sort(["decision", "n_features"], descending=[False, True])
)
with pl.Config(tbl_rows=decision_summary.height, fmt_str_lengths=40):
    display(decision_summary)

# %% [markdown] tags=["results"]
# **筛选的结论及其限度。** 此处没有特征通过错误发现率控制。三十个品种的单日秩相关信息有限，周标签互相重叠使交易日也不独立，均值背后的有效样本仅占名义时段数的一部分。因此要通过多重比较校正，关联必须很强。
#
# **进入 PROCEED 的特征全部走探索路径。** 五个验证窗口的符号一致率只有六种取值，门槛是三个窗口同向，纯噪声也约有一半机会达到。它只能排除局限于单次事件的相关性，因此记录每行的进入路径，避免把探索候选误读成已确认发现。
#
# 本笔记本不对整个案例作最终判断。逐一筛查特征是必要条件，但不是充分条件；这些特征能否交易，要由后续几本笔记本中的回测决定。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **在 p 值旁注明搜索规模。** 上方三个计数相差很大，这种差距正是同时检验所有特征而非只检验一个特征的代价。若不说明产生显著性结论的搜索范围，
#    该结论便无法解读；因此这里直接打印搜索集合，而非只作描述。
# 2. **在特征处于样本外的范围内衡量关联。** 按折拟合的特征仅在自身验证窗口内是样本外的。若在整个开发期内衡量，其覆盖率取决于各折恰好覆盖了开发期的多少；
#    正确性门槛会把这一设计属性误判为列有问题。让所有候选特征在同一组行上接受筛查，也能确保排序比较的是特征，而非窗口。
# 3. **依据特征自身的方向判断稳定性。** 每个窗口都为负的特征与每个窗口都为正的特征同样可用；若规则只统计正方向窗口，无论阈值如何设置，稳定的反向预测因子都无法被提升。
# 4. **按与相关性排序相同的方式分桶。** 若对合并后的整个面板分位分桶，而非在每个时段内部进行分桶，回答的将是特征随时间变化的问题；旁边的相关性回答的却是特征跨产品变化的问题。
#    两项结果可能看起来相互印证，实际上却彼此矛盾。
# 5. **在案例声明的每个预测期限上重复衡量。** 筛查两个期限后只报告较优者，相当于进行了多重检验校正未覆盖、也无法发现的一项搜索。
# 6. **弄清此处各项决定代表什么。** 只有 STOP 表示该列不可用；通过确认路径进入 PROCEED 才算发现，通过探索路径进入 PROCEED 只是候选；REVISE 既不代表认可，也不代表拒绝。
#
# **已知局限。** 该筛查是单变量的，因此看不到只有与其他特征组合后才包含信息的特征。它详细评估一个标签，对另一个标签则只在期限剖面中读取。五个窗口上的符号一致性是粗略统计量。
# 探索路径中的相关性下限是基于成本作出的判断，而非从数据估计所得，因此这是最值得质疑的一项规则。
#
# **读取方。** `20_strategy_synthesis/02_feature_evaluation`（第 20 章）会加载全部九个案例的台账，并比较各自的发现。本笔记本之后的建模笔记本从第 11 章的
# [`06_linear`](06_linear.ipynb) 开始，会通过 `load_modeling_dataset` 加载完整特征集，并结合具体模型自行筛选；它们不会读取此台账。这里的决定记录的是单变量筛查能够确立什么，
# 而非应用于下游的过滤条件。
