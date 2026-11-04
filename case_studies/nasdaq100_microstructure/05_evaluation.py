# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: ipynb,py:percent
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
# <a id="feature-evaluation-nasdaq-100-microstructure"></a>
#
# # 特征评估：NASDAQ-100 微观结构
#
# 本案例研究构造的每个候选特征都会在此逐一与 `setup.yaml::labels.primary` 中声明的前向中间价收益对照评估，并记录相应决定及依据。
# 逐一评估就是本练习的范围：它回答哪些候选特征自身包含与标签相关的信息，而不是回答模型应使用哪些特征组合进行训练。
#
# **书籍对应内容**：§7.3（单变量特征-标签评估）和 §7.4（搜索统计与多重检验）。§8.6 是搜索控制的补充参考。
#
# **学习目标**：
# - 从日内面板中删除所有前向收益只会在后续保留作最终测试的时段内实现的 bar，确保本页的诊断不会读取预留时段
# - 衡量各候选特征对资产排序的强度，以及考虑同时检验的候选数量后还剩下多少证据
# - 判断某特征是否缺失过多，或过于频繁地重复前一根 bar 的数值，以至于不值得检验
# - 查看前向收益是否随资产排名从低到高稳步上升，并找出重复承载同一证据的特征对
# - 为每个候选特征记录 PROCEED、REVISE 或 STOP 决定及其依据，写入之后的笔记本可审计的文件
#
# **读取内容**：
# - `features/financial.parquet`、`features/model_based.parquet`（候选特征集）
# - `labels/<primary>.parquet` 及声明的前向收益变体，用于绘制期限画像
# - `config/setup.yaml`（留出边界、标签期限、折数）
#
# **写入内容**：
# - `evaluation/triage_ledger.parquet`：每个特征一行，并记录分流决定
# - `evaluation/ic_timeseries.parquet`：长格式 IC 时间序列，供下方 IC 随时间变化图绘制
#
# **交叉引用**：
# - **上游**：[`03_financial_features`](03_financial_features.ipynb)、
#   [`04_model_based_features`](04_model_based_features.ipynb)、
#   [`02_labels`](02_labels.ipynb)
# - **下游**：`20_strategy_synthesis/02_feature_evaluation.py` 会读取每个案例研究的分流台账并汇总。它是这两个产物的唯一读取方；没有笔记本会根据这些决定缩小特征集，
#   因此此处记录的 STOP 是对特征的判断，而不是替读取方应用的过滤器。

# %%
"""特征评估：NASDAQ-100 微观结构

以声明的前向收益标签为目标，对金融特征集和基于模型的特征集进行单变量筛查，并生成逐特征分流决定。
"""

import re
from datetime import datetime

import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import t as student_t

from case_studies.utils.feature_engineering import quantile_profile
from utils.cv_splits import generate_cv_splits
from utils.data_quality import top_entities, validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.style import COLORS, GRAY_FILLS, show_plotly_with_alt


def _normalize_symbol_column(df: pl.DataFrame) -> pl.DataFrame:
    if "symbol" in df.columns:
        return df
    msg = f"Expected symbol-like column in frame, found columns={df.columns}"
    raise KeyError(msg)


# %% [markdown]
# 此处开放一个参数，供希望更快遍历面板的读者使用。`MAX_SYMBOLS` 只保留报价最频繁的相应数量的标的；生产值 0 表示保留整个候选范围。
# 下方的每项横截面统计都基于同一时间戳上有数据的标的计算，因此缩小候选范围会收窄每个横截面，数值也会随之变化。

# %% tags=["parameters"]
MAX_SYMBOLS = 0

# %%
CASE_STUDY_ID = "nasdaq100_microstructure"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_WRITE_DIR = EVAL_DIR.resolve(strict=False) if EVAL_DIR.is_symlink() else EVAL_DIR
EVAL_WRITE_DIR.mkdir(parents=True, exist_ok=True)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"


# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 第一组常量描述案例研究，并从 `config/setup.yaml` 读取：哪个前向收益是主标签、它向前看多远、预留测试期从何处开始，以及流程使用多少个逐步向前验证折。
# 读取配置而非在此输入常量，意味着声明的设置变更后，本笔记本也会同步使用新值。
#
# 第二组属于本筛查本身，将在下文说明。


# %%
def horizon_minutes(spec: str) -> int:
    """将 `15min` 这类 `setup.yaml` 时长转换为分钟数。"""
    match = re.fullmatch(r"(\d+)min", str(spec).strip())
    if match is None:
        msg = f"Label buffer {spec!r} is not expressed in minutes"
        raise ValueError(msg)
    return int(match.group(1))


with open(CASE_DIR / "config" / "setup.yaml") as f:
    setup = yaml.safe_load(f)
cv_config = setup["evaluation"]

# 面板采用一分钟网格，因此以分钟表示的时长就是对应的 bar 数。
#
# 此处的标签期限与 purge 缓冲是不同的数值，二者都需要。标签读取的报价比其声明的期限多一根 bar——入场腿使用决策后的下一根 bar 定价——
# 因此 `labels.horizons` 表示收益衡量的期限，`labels.buffer` 表示需要为该标签预留的缓冲。若按 purge 缓冲对 IC 抽样，观测间隔会超过标签实际覆盖的区间；
# 若只按期限 purge，则最后一根 bar 的结果仍会落入留出窗口。
PRIMARY_LABEL = setup["labels"]["primary"]
LABEL_HORIZON = horizon_minutes(setup["labels"]["horizons"][PRIMARY_LABEL])
LABEL_PURGE = horizon_minutes(setup["labels"]["buffer"])
# 本案例研究提供的连续前向收益标签，主标签排在第一位。这里排除分类标签变体：对二元标签计算秩 IC 回答的是另一个问题，不应出现在期限画像中。
LABEL_HORIZONS = {
    name: horizon_minutes(spec)
    for name, spec in [
        (PRIMARY_LABEL, setup["labels"]["horizons"][PRIMARY_LABEL]),
        *sorted(setup["labels"]["horizons"].items()),
    ]
    if name.startswith("fwd_ret")
}
HOLDOUT_START = datetime.fromisoformat(str(cv_config["holdout_start"]))
N_FOLDS = int(cv_config["n_splits"])

# 每个标签期限保留一个 IC 观测：在一分钟网格、15 根 bar 期限下，相邻横截面 IC 原本会在其各自 15 根 bar 中重叠 14 根。
IC_SAMPLE_STEP = LABEL_HORIZON
# Newey-West 带宽覆盖一个完整 NYSE 常规交易时段内的 IC 观测（交易日历在 `setup.yaml::evaluation.calendar` 中声明）。
# 带宽由抽样步长推导，而非手动填写，确保两者不会偏离。
SESSION_MINUTES = 390
HAC_MAXLAGS = SESSION_MINUTES // IC_SAMPLE_STEP


# %% [markdown]
# <a id="what-the-screens-own-settings-decide"></a>
#
# ### 筛查自身的参数决定什么
#
# 这些参数都不从案例研究配置中读取。它们是关于哪些特征值得带入模型的判断；使用自有数据的读者应考虑调整它们。
#
# `COVERAGE_MIN` 是特征必须有值的 bar 占比下限。低于该值时，会有过多标的从过多横截面中消失，秩相关描述的就会是哪些标的碰巧有值，而不是整个候选范围。
#
# `STALENESS_MAX` 是特征重复前一根 bar 数值的占比上限。若超过一半的 bar 都在重复，特征大多数时候就没有提供排序信息。
#
# `FDR_ALPHA` 有双重用途：它是校正后允许被拒绝特征中假发现所占的比例，也是进行校正前判断单个 p 值是否显著的水平。
#
# `SIGN_CONSISTENCY_MIN` 是方向必须一致的折占比。根据上方声明的折数，该占比只可能为 0、1/2 或 1，因此设在 1/2 和 1 之间的任一阈值都表示相同要求：两个折都一致，或都不一致。
#
# `MONOTONICITY_MIN` 将“分位数组合的收益稳步上升”具体化为一个数值：五分位组编号与组内平均收益之间的秩相关。
#
# `REDUNDANCY_CUT` 规定两个特征对候选范围的排序必须相似到什么程度，才将它们视为一份证据而非两份。
#
# `IC_THRESHOLD` 是末尾分流规则中探索路径的效应量门槛。包含约百个标的的十五分钟横截面既宽又嘈杂，而这里可用信号的平均 IC 量级为千分之几；
# 门槛按这一量级作判断设定，而非由检验推导。超过门槛的候选数量会与分流计数一起报告，而非预先假定。
#
# `MIN_PERIODS_DEFAULT` 是值得计算秩相关的最小横截面规模。`setup.yaml::universe` 声明的候选范围约有百个标的，因此 10 是较低的门槛，
# 只会影响最稀疏的时间戳；若 `MAX_SYMBOLS` 缩小面板，该门槛会降至候选范围的标的数。

# %%
COVERAGE_MIN = 0.70
STALENESS_MAX = 0.50
FDR_ALPHA = 0.05
SIGN_CONSISTENCY_MIN = 0.60
MONOTONICITY_MIN = 0.80
REDUNDANCY_CUT = 0.70
IC_THRESHOLD = 0.003
MIN_PERIODS_DEFAULT = 10

# %% [markdown]
# <a id="0-the-panel-and-holding-the-test-period-back"></a>
#
# ## 0. 面板与留出测试期
#
# 加载金融特征、基于模型的特征和主标签，并按 `(timestamp, symbol)` 关联。
#
# **留出内容。** `setup.yaml::evaluation.holdout_start` 标记本案例研究预留用于最终测试的时段起点，该测试在后续几个笔记本中进行。
# 本页所有计算都只使用该时段之前的数据；划分边界依据的是*标签何时已知*，而不是特征何时被观测到：bar 的前向收益只有在该 bar 之后经过 `LABEL_PURGE` 分钟才会结算——
# 该时长等于预测期限再加上用于计算入场价格的那根 bar。因此，只有当前向收益的结算时间严格早于边界时，bar 才会留在面板中。边界之前最后 `LABEL_PURGE` 分钟的 bar 也一并删除，
# 因为它们的收益是根据预留时段内的价格变动计算的。
#
# 该过滤条件会下推到惰性扫描，因此预留行根本不会被物化，下方任何统计——无论覆盖率筛查、分位数画像还是冗余相关性——都无法读取这些数据。

# %% [markdown]
# 首先解析逐步向前验证折，因为之后所有内容都限制在这些折定义的窗口内。`generate_cv_splits` 从 `setup.yaml` 读取折数和窗口长度，
# 并根据标签帧自身的时间戳推导边界；`04_model_based_features` 使用同一个函数和同一组参数推导其折，因此下方关联的两侧中，同一折编号代表同一时间窗口。

# %%
features_path = CASE_DIR / "features" / "financial.parquet"
temporal_path = CASE_DIR / "features" / "model_based.parquet"
label_path = CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet"

splits = generate_cv_splits(
    pl.scan_parquet(label_path).select(DATE_COL).unique().sort(DATE_COL).collect(),
    case_study_id=CASE_STUDY_ID,
    label_buffer=setup["labels"]["buffer"],
)

financial_cols = [
    c for c in pl.read_parquet_schema(features_path) if c not in ("timestamp", "symbol")
]
temporal_cols = [
    c for c in pl.read_parquet_schema(temporal_path) if c not in ("timestamp", "symbol", "fold")
]
all_feature_cols = financial_cols + temporal_cols

# %% [markdown]
# 在收集任何数据之前，先过滤这三项扫描结果：若读者指定缩小候选范围，则先按该范围过滤；随后只保留前向收益在预留时段开始前结算的 bar。

# %%
symbol_filter = None
if MAX_SYMBOLS > 0:
    # `top_entities` 是缩小面板实体轴的统一规则；在此调用它，而非本地排序，才能使缩减版 05 读取缩减版 04 写出的同一候选范围。
    # 此面板中的行数会并列——整个窗口内持续有报价的每个标的都位于相同的填充分钟网格上——对相同计数进行降序排序会沿用 group-by 的顺序，而该顺序在不同运行间不稳定。
    # 共享规则会按标的名称打破平局。
    top_syms = top_entities(pl.scan_parquet(features_path), MAX_SYMBOLS)
    symbol_filter = pl.col("symbol").is_in(pl.Series("symbol", top_syms).implode())

features = pl.scan_parquet(features_path)
temporal = pl.scan_parquet(temporal_path)
label_df = pl.scan_parquet(label_path)

if symbol_filter is not None:
    features = features.filter(symbol_filter)
    temporal = temporal.filter(symbol_filter)
    label_df = label_df.filter(symbol_filter)

label_endpoint = pl.col(DATE_COL) + pl.duration(minutes=LABEL_PURGE)
before_holdout = label_endpoint < HOLDOUT_START
features = _normalize_symbol_column(features.filter(before_holdout).collect())
temporal = _normalize_symbol_column(temporal.filter(before_holdout).collect())
label_df = _normalize_symbol_column(label_df.filter(before_holdout).collect())

# %% [markdown]
# **限制在验证窗口内。** `model_based.parquet` 对每个 `(timestamp, symbol)` 只保留一行，不包含折列；其背后的估计器每根 bar 都重新拟合，而非每折拟合一次。
# `04_model_based_features` 的 A 节论证了这一点，E 节也据此写出产物。因此无需再解析折维度，也不会出现一根 bar 对应两个值的情况。
#
# 仍然需要进行时间窗口限制。本笔记本依据结果筛查特征；若在训练区间上筛查，就会评估特征对其自身被选中的历史数据拟合得有多好。
# 因此将面板裁切为所有逐步向前验证窗口的并集。`generate_cv_splits` 返回的折中不包含覆盖留出期的再训练折，因此同一裁切会将留出期排除在外，
# 且上方已经应用了 `before_holdout` 过滤。
#
# 下方断言会检查产物是否确实按本笔记本预期的键索引。按构造每根 bar 只有一个值——若有折列，就意味着同一根 bar 携带了两个重拟合值——
# 因此一旦这里出现重复键，就说明写入方已改变而本单元尚未同步。

# %%
assert "fold" not in temporal.columns, (
    "model_based.parquet carries a fold column; this notebook reads the fold-free artifact "
    "04_model_based_features writes and would double-count every bar"
)
_ts_dtype = temporal.schema[DATE_COL]
IN_VALIDATION = pl.any_horizontal(
    [
        (pl.col(DATE_COL) >= pl.lit(s["val_start"]).cast(_ts_dtype))
        & (pl.col(DATE_COL) <= pl.lit(s["val_end"]).cast(_ts_dtype))
        for s in splits
    ]
)
temporal = temporal.filter(IN_VALIDATION)
assert temporal.select(JOIN_COLS).is_duplicated().sum() == 0, (
    "model_based.parquet is not one row per (timestamp, symbol)"
)

label_col = [c for c in label_df.columns if c not in ("timestamp", "symbol")][0]

# %% [markdown]
# 三个数据帧按 `(timestamp, symbol)` 关联，组成下方所有诊断使用的面板；两条断言验证本笔记本其他部分依赖的性质：没有任何行的标签结算时间进入预留时段，
# 并且每个 bar 与标的组合都只出现一次。两项性质都在组装后的面板上检查，而不只从过滤条件推断，因为重复键不会在其他地方报错，
# 却会悄然让某个决策时点在每个横截面中被重复加权。

# %%
eval_panel = features.join(temporal, on=JOIN_COLS, how="left")
eval_panel = eval_panel.join(label_df, on=JOIN_COLS, how="inner")
del features, temporal, label_df

assert eval_panel.select(label_endpoint.max()).item() < HOLDOUT_START
assert eval_panel.select(pl.struct(JOIN_COLS).n_unique()).item() == len(eval_panel)

# %% [markdown]
# **所有候选特征都在同一批 bar 上筛查。** `03_financial_features` 构造的特征定义在每根 bar 上；基于模型的特征块则裁切为上方验证窗口的并集，
# 因而不会覆盖模型训练区间。若按预留期之前的整个时段衡量，第二组特征在窗口未覆盖的位置会看起来像缺失，下面的覆盖筛查就会把有意限制误判为特征故障。
# `IN_VALIDATION` 是上方使用的同一条件，此处将其应用于关联后的面板，使两组特征都在相同行上结束——只有这样两者的秩相关才可比较。

# %%
n_before_windows = len(eval_panel)
eval_panel = eval_panel.filter(IN_VALIDATION)
print(
    f"Narrowed to the union of the validation windows: {n_before_windows:,} -> "
    f"{len(eval_panel):,} rows"
)

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_PERIODS = min(MIN_PERIODS_DEFAULT, n_symbols)
print(f"Panel: {n_rows:,} rows, {n_symbols} symbols, {n_dates:,} timestamps")
print(
    f"Spanning {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()},"
    f" with every label settled before {HOLDOUT_START.date()}"
)
print(
    f"Features: {len(financial_cols)} financial + {len(temporal_cols)} model-based"
    f" = {len(all_feature_cols)} total"
)
print(f"Label: {label_col}")

# %% [markdown]
# <a id="what-is-in-the-candidate-set"></a>
#
# ### 候选集包含什么
#
# 八十多列只是一个数量，读者无法仅凭这一数字判断筛查结果。候选集按**特征族**组织，每个特征族包含一组检验市场同一假设的列。
#
# 基于价格和报价构造的特征，其特征族信息记录在 `setup.yaml::features.families`：每行对应一个特征族，并列出匹配其列名的模式、特征族的作用、回看长度及发布延迟。
# 读取该声明中的分组，而不是重新编写查找表，可确保特征族只有一份定义；它还会将特征与对应的横截面 z 分数配对，因为声明规定每个特征族都以两种尺度表示。
# 因此，`rel_spread_15m` 与 `rel_spread_15m_xs` 是同一个假设的两种测量方式，而非两个假设。
#
# 基于模型的特征在该声明中没有对应行，因为它们按生成它们的估计器分组，而非按市场量分组。它们根据列名分配特征族，并且优先分配：
# 其中若干特征基于已实现波动率构造，名称也可能被价格和报价特征的模式匹配；若不优先分配，就会把频谱估计器错误归入生成其输入的波动率特征族。
#
# 声明中的模式是针对列名的 glob，其中 `*` 匹配任意后缀。这样，一个模式就能同时匹配水平值列及其派生的横截面 z 分数列。

# %%
DECLARED_FAMILIES = [
    (family["name"], re.compile("^(?:" + family["pattern"].replace("*", ".*") + ")$"))
    for family in setup["features"]["families"]
]
DECLARED_ROLE = {family["name"]: family["role"] for family in setup["features"]["families"]}
DECLARED_LAG = {family["name"]: family["lag"] for family in setup["features"]["families"]}


def declared_family(feat: str) -> str | None:
    """若有，则返回 `setup.yaml` 中通过模式匹配该列的特征族。"""
    base = feat[: -len("_xs")] if feat.endswith("_xs") else feat
    for name, pattern in DECLARED_FAMILIES:
        if pattern.match(feat) or pattern.match(base):
            return name
    return None


def model_based_family(feat: str) -> str:
    """根据 `04_model_based_features` 写出的列名确定估计器特征族。"""
    lowered = feat.lower()
    if "har" in lowered:
        return "temporal_har"
    if any(k in lowered for k in ("spectral", "fft", "freq", "period", "entropy")):
        return "temporal_fft"
    if "sig" in lowered:
        return "temporal_signature"
    return "temporal_other"


families = {}
for feat in all_feature_cols:
    if feat in temporal_cols:
        families[feat] = model_based_family(feat)
    else:
        families[feat] = declared_family(feat) or "other"

unclaimed = sorted(f for f, fam in families.items() if fam == "other")
if unclaimed:
    print(f"Features matched by no declared family: {unclaimed}")

# %% [markdown]
# 下表按领域分组展示候选集：每个特征族贡献多少列，其中有多少是横截面 z 分数而非水平值、该特征族的作用，以及发布延迟多少根 bar。
# 页面上应最先查看发布延迟：若特征延迟一根 bar 发布，那么该值在对应 bar 上尚不可读，只有到下一根 bar 才能读取；这确保下方相关性不是对未来的度量。
# 基于模型的特征族在声明中没有对应行，因此没有可读取的延迟值。

# %%
family_rows = [
    {
        "family": fam,
        "columns": sum(1 for f, g in families.items() if g == fam),
        "of which z-scores": sum(1 for f, g in families.items() if g == fam and f.endswith("_xs")),
        "role": DECLARED_ROLE.get(fam, "model output"),
        "published late (bars)": DECLARED_LAG.get(fam),
    }
    for fam in sorted(set(families.values()))
]
display(pl.DataFrame(family_rows).sort("columns", descending=True))

# %% [markdown]
# <a id="artifact-quality-gate"></a>
#
# ## 产物质量门槛
#
# 在评估特征的预测能力之前，先检查面板是否含有会使预测失去意义的缺陷，不论相关性数值如何：无穷值、显然是构造错误的超大数值、完全没有取值的列，
# 以及超出该期限内该金融工具可能变动范围的前向收益。标签的边界设为十五分钟内翻倍；没有任何 NASDAQ-100 成分股能在未被交易所停牌前达到这一幅度。
#
# 此项检查运行在组装后的面板上，因此同时检查基于模型的列和金融特征列，并且使用下方筛查实际采用的同一批行。发现严重问题时会直接报错，而非仅打印提示，
# 因为这里发现的是上游产物的缺陷，不应由本笔记本自行绕过。
#
# 这与后续逐特征覆盖率和陈旧度筛查回答的问题不同：此处检查数值是否有效，后两者检查特征是否存在，以及变化是否足以进行排序。

# %%
_ = validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=label_col,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=1.0,
    fail_on_critical=True,
)

# %% [markdown]
# <a id="1-correctness-screens"></a>
#
# ## 1. 正确性筛查
#
# 每个特征检查两个问题，判断它是否处于可用于排序的状态。**覆盖率**是有值的 bar 占比：若特征在三分之一的面板中缺失，
# 横截面就会由碰巧有值的标的组成。**陈旧度**是重复前一根 bar 数值的 bar 占比；在日内数据中，这通常表示报价停止更新，但订单簿已经发生变化。
#
# 书中 §7.3 对候选特征集提出四项正确性问题，此处回答其中两项。其余两项——特征的时间戳和延迟是否对应 bar 收盘时已可用的信息，以及特征是否与标签使用相同的合格行掩码——
# 会在特征构造阶段依据上表所列的发布延迟回答。
#
# **门槛**：覆盖率达到 `COVERAGE_MIN` 且陈旧度不超过 `STALENESS_MAX` 时，特征才通过。高陈旧度需要谨慎解读。
# 此筛查只统计重复，无法判断重复的原因，因此每个交易时段前半小时为真的标记，以及记录频谱中哪种频率占主导的离散索引，
# 都会与冻结报价一样被记为陈旧。无论原因如何，超过上限的特征都会被移出候选集；因此该筛查也会删除那些本来就设计为重复的特征。

# %%
coverage = {}
for feat in all_feature_cols:
    n_valid = eval_panel[feat].drop_nulls().len()
    coverage[feat] = n_valid / n_rows if n_rows > 0 else 0.0

# 每个标的都会因偏移损失一次比较，因此分母需要相应调整。
sorted_panel = eval_panel.sort(JOIN_COLS)
stale_exprs = [
    (pl.col(f) == pl.col(f).shift(1).over("symbol")).alias(f"_stale_{f}") for f in all_feature_cols
]
stale_df = sorted_panel.select(stale_exprs)
staleness = {
    f: float(stale_df[f"_stale_{f}"].sum()) / max(n_rows - n_symbols, 1) for f in all_feature_cols
}
del stale_df, sorted_panel

# %% [markdown]
# 门槛会记录特征具体未通过哪项检查，而不只是记录未通过；失败原因也会写入文末的台账。

# %%
correctness = {}
failure_reason = {}
for feat in all_feature_cols:
    cov_ok = coverage[feat] >= COVERAGE_MIN
    stale_ok = staleness[feat] <= STALENESS_MAX
    correctness[feat] = cov_ok and stale_ok
    if not cov_ok:
        failure_reason[feat] = "coverage_below_minimum"
    elif not stale_ok:
        failure_reason[feat] = "repeats_too_often"

n_pass = sum(correctness.values())
n_fail = len(correctness) - n_pass
print(f"Gate: coverage >= {COVERAGE_MIN:.0%}, staleness <= {STALENESS_MAX:.0%}")
print(f"Correctness gate: {n_pass} PASS, {n_fail} FAIL")

if n_fail > 0:
    display(
        pl.DataFrame(
            {
                "feature": list(failure_reason),
                "coverage": [coverage[f] for f in failure_reason],
                "staleness": [staleness[f] for f in failure_reason],
                "reason": list(failure_reason.values()),
            }
        )
    )

# %% [markdown]
# <a id="2-univariate-association"></a>
#
# ## 2. 单变量关联
#
# **信息系数**（IC）是特征与前向收益之间的秩相关，计算范围是*同一时间戳上有报价的资产*：它判断特征排名最高的标的后来是否取得最高收益，
# 但不说明整个市场是否上涨。每个抽样时间戳计算一个相关系数，组成时间序列后再取平均。
#
# 如果没有标准误，序列均值的意义有限；常用标准误假定每个观测都带来新信息。日内 IC 的相邻观测并非如此：邻近横截面预测的是互相重叠的同一段前向收益。
# Newey-West 标准误放宽了这一假定，允许每个观测与其之前的 `HAC_MAXLAGS` 个观测相关；此处该滞后范围相当于一个交易时段。
# 序列传入估计器前会先按时间排序，因为在任意行顺序上计算的滞后结构毫无意义。
#
# **抽样。** 面板按一分钟采样，而标签向前看十五分钟，因此相隔一分钟的横截面共享其预测区间中的十四分钟，得到的 IC 几乎是彼此的副本。
# 每个标签期限保留一个时间戳后，观测区间仅有很少重叠。这是流程中唯一没有在每个决策时点计算 IC 的地方，原因正是窗口重叠。
#
# **这种抽样不会做到什么。** `gather_every` 按步长遍历排序后的唯一时间戳列表，但步长不会在每个交易时段开盘时重置，因此保留的时间戳在不同交易时段中处于不同位置。
# 观测在一天内均匀分布，但不会与交易时段对齐。

# %%
evaluable_features = [f for f in all_feature_cols if correctness[f]]

all_timestamps = eval_panel[DATE_COL].unique().sort()
sample_ts = all_timestamps.gather_every(IC_SAMPLE_STEP)
eval_sampled = eval_panel.join(sample_ts.to_frame(), on=DATE_COL, how="semi")
print(
    f"Evaluating {len(evaluable_features)} features on {len(sample_ts):,}"
    f" sampled timestamps ({len(eval_sampled):,} rows)"
)

# %% [markdown]
# 某些候选特征在同一时间戳对所有标的取值相同：bar 处于交易时段的哪个位置由时钟决定，而非由资产决定。它们仍可作为模型的条件变量，
# 但对一组相同数值计算相关性没有定义，因此此处会识别并排除它们，而不是将缺失结果留在排序中。

# %%
cs_std_df = eval_sampled.group_by(DATE_COL).agg(
    [pl.col(f).std().alias(f) for f in evaluable_features]
)
date_level_features = set()
for feat in evaluable_features:
    mean_std = cs_std_df[feat].drop_nulls().mean()
    if mean_std is not None and mean_std < 1e-10:
        date_level_features.add(feat)

if date_level_features:
    print(f"Identical across the cross-section, so not ranked: {sorted(date_level_features)}")

# %% [markdown]
# 所有相关性都会在一次计算中完成：将抽样面板按时间戳分组，并在每组内为每个特征计算一个秩相关，即可一次得到完整的“特征×时间戳”表。
# 先删除有报价标的少于 `MIN_PERIODS` 的时间戳，因为只基于少数资产的秩相关大多是噪声。

# %%
cs_features = [f for f in evaluable_features if f not in date_level_features]

ts_counts = eval_sampled.group_by(DATE_COL).len().filter(pl.col("len") >= MIN_PERIODS)
eval_sub = eval_sampled.join(ts_counts.select(DATE_COL), on=DATE_COL, how="semi")

ic_wide = (
    eval_sub.group_by(DATE_COL)
    .agg(
        [pl.corr(f, label_col, method="spearman").alias(f) for f in cs_features]
        + [pl.len().alias("n_obs")]
    )
    .sort(DATE_COL)
)

print(f"IC computed: {len(cs_features)} features across {len(ic_wide):,} timestamps")

# %% [markdown]
# 将宽表拆成每个特征一条序列，再分别传给 Newey-West 估计器。
#
# 若某特征在一个横截面中对所有标的都取同一数值，就无法计算秩相关；Polars 会将结果报告为 `NaN`，而非缺失值。`NaN` 不是 IC 观测，而且会向后传播：
# 若保留它，序列的均值、滚动窗口和置信区间都会变为 `NaN`。`is_finite` 过滤会同时移除这些值和真正的 null。若某特征剩余的可用观测少于 20 个，则完全不参与排序。

# %%
ic_results = {}
ic_timeseries = {}
for feat in cs_features:
    ic_df = ic_wide.select([DATE_COL, pl.col(feat).alias("ic"), "n_obs"]).filter(
        pl.col("ic").is_finite()
    )
    if len(ic_df) < 20:
        continue
    hac_stats = compute_ic_hac_stats(ic_df, ic_col="ic", maxlags=HAC_MAXLAGS)
    ic_results[feat] = hac_stats
    ic_timeseries[feat] = ic_df

print(f"Newey-West statistics for {len(ic_results)} features ranked across the cross-section")
print(f"Not ranked, identical across the cross-section: {len(date_level_features)}")

# %% [markdown]
# <a id="the-ic-series-itself"></a>
#
# ### IC 序列本身
#
# 平均 IC 是对整个序列的单值概括，但判断特征是否可用的两种模式只能从序列本身看出：一种是关联完全由某个单独阶段带来，另一种是关联在中途变号。
# 左图绘出领先特征逐时间戳的 IC，并叠加滚动均值。
#
# 右图对领先特征在同一坐标轴上展示均值的三种区间。**朴素**区间假设每个观测相互独立。**Newey-West** 区间允许每个观测与其之前一个交易时段的观测相关。
# **区块自助法**区间通过重采样序列中的连续片段得到，不假定方差公式或分布形状。三者不一致时，朴素区间最乐观。
#
# 此处绘制的序列就是本笔记本末尾写入 `evaluation/ic_timeseries.parquet` 的序列：本图是它的第一个读取方；若读者想按其他粒度查看，也可读取文件中的相同数值。

# %%
# 一个交易周的 IC 观测数量，按每个标签期限保留一个观测计算。
IC_ROLLING_WINDOW = 5 * SESSION_MINUTES // IC_SAMPLE_STEP
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[:8]
# `compute_ic_uncertainty` 将滞后阶设为 `horizon - 1`、自助法区块长度设为 `horizon`；二者都按传入序列中的观测数计量，
# 因此传入比 `HAC_MAXLAGS` 多 1 的值，会使区间带宽与上表使用的带宽相同。
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=HAC_MAXLAGS + 1, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
print(f"Leading feature by absolute mean IC: {leader}")


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    """根据一对区间边界生成 Plotly 非对称误差线。"""
    return {
        "type": "data",
        "symmetric": False,
        "array": [
            ic_uncertainty[name][upper] - ic_uncertainty[name]["mean_ic"] for name in features
        ],
        "arrayminus": [
            ic_uncertainty[name]["mean_ic"] - ic_uncertainty[name][lower] for name in features
        ],
    }


# %%
if leader:
    leader_series = ic_timeseries[leader].with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling")
    )
    interval_features = list(reversed(leaders))
    interval_means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.58, 0.42],
        subplot_titles=(
            "Intraday IC of the leading feature, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.18,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["ic"],
            mode="lines",
            line={"color": COLORS["neutral"], "width": 0.4},
            opacity=0.35,
            name="Cross-sectional IC",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["rolling"],
            mode="lines",
            line={"color": COLORS["blue"], "width": 2},
            name="Rolling mean over one trading week",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_hline(
        y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 1, "opacity": 0.0},
            error_x=interval_arms(interval_features, "ci_naive_lower", "ci_naive_upper")
            | {"color": GRAY_FILLS["tertiary"], "thickness": 11, "width": 0},
            name="Naive interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=interval_means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 9},
            error_x=interval_arms(interval_features, "ci_hac_lower", "ci_hac_upper")
            | {"color": COLORS["blue"], "thickness": 1.5},
            name="Newey-West interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[ic_uncertainty[name][bound] for name in interval_features for bound in BOOT_BOUNDS],
            y=[name for name in interval_features for _ in BOOT_BOUNDS],
            mode="markers",
            marker={"color": COLORS["copper"], "size": 8, "symbol": "line-ns-open"},
            name="Block-bootstrap bounds",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_vline(
        x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=2
    )
    fig.update_layout(
        title="The mean IC is small because the series it averages swings across zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 210},
        legend={"orientation": "h", "y": -0.2},
    )
    fig.update_yaxes(title_text="Cross-sectional Spearman IC", row=1, col=1)
    fig.update_xaxes(title_text="Development period", row=1, col=1)
    fig.update_xaxes(title_text="Mean IC, 95% intervals", row=1, col=2)
    show_plotly_with_alt(
        fig,
        "Two panels: the leading feature's cross-sectional information coefficient plotted through the development period with block-bootstrap bounds around it, and beside it the mean IC of each feature with its 95% interval.",
    )

# %% [markdown]
# <a id="fold-level-stability"></a>
#
# ### 折级稳定性
#
# 对整个时期取平均会掩盖关联是始终存在，还是只出现在某一段。将 IC 序列按逐步向前验证折拆分，并分别计算折内均值，就能看出区别。
# 若一个特征在不同折中的均值方向相反，那么无论合并序列上的 t 统计量多大，它都不可靠。
#
# `N_FOLDS` 个折在 `setup.yaml::evaluation.n_splits` 中声明；各折方向一致的占比只能取 0、1/2 或 1，对两个数值计算四分位距没有报告价值。
# 因此图中直接展示各折均值，并标出中位数和两个数值中较低者。
#
# **一致性如何计分，以及这会排除什么。** 该分数统计 IC 为*正*的折数，而不是方向与特征整体方向一致的折数。
# 因此，一个在各折都稳定为负的特征会得 0 分，无法通过晋级规则的稳定性路径，不论它有多稳定。
# 若筛查中许多最大关联都是负值，这就实质限制了该路径能够晋级的特征；文末会将其列为局限。
#
# 每个折都在特征进行样本外重拟合所对应的窗口上评分，因此方向一致性是在解析该面板时采用的同一组折上测量的。

# %%
fold_boundaries = [
    (
        pl.lit(split["val_start"]).cast(_ts_dtype),
        pl.lit(split["val_end"]).cast(_ts_dtype),
    )
    for split in splits
]

fold_stats = {}
for feat in ic_results:
    fold_ics = []
    ts = ic_timeseries[feat]
    for fold_start, fold_end in fold_boundaries:
        fold_ic = ts.filter((pl.col(DATE_COL) >= fold_start) & (pl.col(DATE_COL) <= fold_end))
        if len(fold_ic) >= 5:
            fold_ics.append(float(fold_ic["ic"].mean()))

    if fold_ics:
        # 该指标以特征自身的整体方向为参照，而不是统一以“正”为参照。
# 它用于晋级路径时会与平均 IC 绝对值门槛一同检查方向一致性，因此也能接受对标的进行反向排序的特征；
        # 若只统计正 IC 折，该特征无论方向多稳定都会得零分，永远无法通过该路径。最差折也按同一规则确定——取最偏离特征自身方向的折；
        # 对反向特征而言，这对应原始 IC 中代数值最大的折。
        direction = 1.0 if (ic_results[feat]["mean_ic"] or 0.0) >= 0 else -1.0
        signed = [ic * direction for ic in fold_ics]
        fold_stats[feat] = {
            "n_folds": len(fold_ics),
            "sign_consistency": sum(1 for s in signed if s > 0) / len(fold_ics),
            "worst_fold_ic": fold_ics[int(np.argmin(signed))],
            "best_fold_ic": fold_ics[int(np.argmax(signed))],
            "median_fold_ic": float(np.median(fold_ics)),
            "fold_ics": fold_ics,
        }

n_consistent = sum(1 for s in fold_stats.values() if s["sign_consistency"] >= SIGN_CONSISTENCY_MIN)
print(
    f"Fold stability: {n_consistent}/{len(fold_stats)} features holding one direction in"
    f" >= {SIGN_CONSISTENCY_MIN:.0%} of folds"
)

# %%
stability_features = [name for name in reversed(leaders) if name in fold_stats]
if stability_features:
    fig = go.Figure()
    _ = fig.add_trace(
        go.Scatter(
            x=[value for name in stability_features for value in fold_stats[name]["fold_ics"]],
            y=[name for name in stability_features for _ in fold_stats[name]["fold_ics"]],
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 9, "opacity": 0.6},
            name="Fold mean IC",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["median_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={"color": COLORS["blue"], "size": 13, "symbol": "diamond"},
            name="Median fold",
        )
    )
    _ = fig.add_trace(
        go.Scatter(
            x=[fold_stats[name]["worst_fold_ic"] for name in stability_features],
            y=stability_features,
            mode="markers",
            marker={
                "color": COLORS["negative"],
                "size": 12,
                "symbol": "x-thin",
                "line": {"width": 2, "color": COLORS["negative"]},
            },
            name="Lowest fold",
        )
    )
    _ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
    fig.update_layout(
        title="The pooled mean IC hides how differently the two folds see a feature",
        xaxis_title="Mean cross-sectional IC within the fold",
        height=480,
        width=1000,
        margin={"l": 210},
        legend={"orientation": "h", "y": -0.18},
    )
    show_plotly_with_alt(
        fig,
        "Each feature's mean information coefficient in its median fold against the same measure in its weakest fold, showing how far apart the two folds place the same feature.",
    )

# %% [markdown]
# <a id="3-search-accounting-and-multiple-testing"></a>
#
# ## 3. 搜索统计与多重检验
#
# **检验集合。** p 值只有结合产生它的检验集合才有意义，因此在应用校正前就先声明集合。它由两部分组成：`03_financial_features` 根据
# `setup.yaml::features.windows` 中的窗口登记表生成的金融特征，包括每个特征族声明的水平值和横截面 z 分数两种表达；以及
# `04_model_based_features` 根据各估计器特征族生成的基于模型的特征。特征生成过程不依赖标签：集合中的特征都不是看过 IC 后才挑选的，
# 无论本笔记本得到什么结果，该集合都保持不变。此处只筛查主标签；其他已声明期限会作为下方的敏感性检查，而非独立检验。
#
# **校正。** 对每个能够计算横截面 IC 的特征统一使用 `FDR_ALPHA` 水平的 Benjamini-Hochberg 校正。
# 若对每个候选特征都采用相同的名义检验水平，预期假阳性数量会随候选数量成比例增加：在当前特征数量和 `FDR_ALPHA` 下，即使没有任何特征携带信息，
# 仍会有几个被判为显著。Benjamini-Hochberg 则控制其拒绝的特征中预期假发现比例。下方三个计数旁会打印未校正规则下的预期数量，以便看出校正幅度。

# %%
feature_names = list(ic_results.keys())
p_values = [ic_results[f]["p_value"] for f in feature_names]

fdr_result = benjamini_hochberg_fdr(p_values, alpha=FDR_ALPHA, return_details=True)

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

# %% [markdown]
# 接下来会报告三个“显著”数量，它们必须是三个不同的量。`compute_ic_hac_stats` 同时返回 Newey-West p 值和未校正 t 统计量，
# 因此此处会根据该 t 统计量重新计算未校正 p 值；若把其返回的 p 值误当成未校正值，就会变成将一个量与自身比较。

# %%
naive_p_values = [
    float(2 * student_t.sf(abs(ic_results[f]["naive_t_stat"]), df=ic_results[f]["n_periods"] - 1))
    for f in feature_names
]
n_searched = len(feature_names)
expected_false_positives = FDR_ALPHA * n_searched

n_significant_naive = sum(1 for p in naive_p_values if p < FDR_ALPHA)
n_significant_hac = sum(1 for p in p_values if p < FDR_ALPHA)
n_significant_fdr = int(fdr_result["n_rejected"])


def per_surviving_feature(unadjusted_count: int, adjusted_count: int) -> str:
    """未校正规则的拒绝数除以校正规则保留的拒绝数。

    若校正规则没有拒绝任何项目，则该比值未定义：用 1 替代零分母会在比值不存在时报告一个有限数值，使读者无法区分替代值和实际测量值。
    """
    if adjusted_count == 0:
        return "undefined (the adjusted rule rejected nothing)"
    return f"{unadjusted_count / adjusted_count:.2f} per surviving feature"


strongest = eval_summary.row(0, named=True) if len(eval_summary) else None

# %% tags=["results"]
print(
    f"Of {len(all_feature_cols)} candidate features, {n_pass} cleared the correctness screen"
    f" and {n_searched} produced a cross-sectional IC against {label_col}."
)
print(
    f"The unadjusted rule would be expected to call {expected_false_positives:.1f} of them"
    f" significant with nothing there at all."
)
print(f"  Called significant, unadjusted: {n_significant_naive}")
print(f"  Called significant, Newey-West: {n_significant_hac}")
print(f"  Called significant, BH-FDR:     {n_significant_fdr}")
print(
    "  Unadjusted rejections against Newey-West: "
    f"{per_surviving_feature(n_significant_naive, n_significant_hac)}"
)
print(
    "  Unadjusted rejections against BH-FDR:     "
    f"{per_surviving_feature(n_significant_naive, n_significant_fdr)}"
)
if strongest is not None:
    print(
        f"Largest association in the set: {strongest['feature']} at a mean IC of"
        f" {strongest['ic_mean']:+.4f} (Newey-West t {strongest['hac_t']:+.2f},"
        f" unadjusted t {strongest['naive_t']:+.2f})."
    )

# %% [markdown]
# <a id="ranking-with-the-inference-adjustment-visible"></a>
#
# ### 展示推断校正后的排序
#
# 左图按平均 IC 的绝对值排列领先特征，并按是否通过假发现校正为条形着色，使单项显著性与全集合决定保持可区分。
# 右图为每个检验特征绘出 Newey-West t 统计量及其未校正对应值：若点相对对角线向零靠近，说明该特征表面上的显著性来自 IC 序列相邻观测之间的相关性，
# 而非关联强度本身。
#
# 需要关注的是这些点与对角线的接近程度。按标签期限抽样已经去除了 Newey-West 校正要处理的大部分窗口重叠，因此该校正能做的有限，上方打印的两个计数也较接近；
# 真正缩小候选集的是假发现校正，而非滞后校正。
#
# 条形采用水平布局。特征名称如此之多，竖排坐标轴无法清晰阅读。

# %%
RANKED_FEATURES = 25
top = eval_summary.head(min(RANKED_FEATURES, len(eval_summary))).reverse()

fig = make_subplots(
    rows=1,
    cols=2,
    column_widths=[0.52, 0.48],
    subplot_titles=[
        "Mean IC of the leading features",
        "Newey-West against unadjusted t-statistics",
    ],
    horizontal_spacing=0.2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = top.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Bar(
            x=arm["ic_mean"].to_list(),
            y=arm["feature"].to_list(),
            orientation="h",
            marker_color=color,
            name=name,
            legendgroup=name,
        ),
        row=1,
        col=1,
    )
_ = fig.add_vline(
    x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
)

max_t = (
    max(
        float(eval_summary["naive_t"].abs().max() or 1.0),
        float(eval_summary["hac_t"].abs().max() or 1.0),
    )
    * 1.1
)
_ = fig.add_trace(
    go.Scatter(
        x=[-max_t, max_t],
        y=[-max_t, max_t],
        mode="lines",
        line={"dash": "dash", "color": COLORS["neutral"], "width": 1},
        name="No adjustment",
        showlegend=False,
    ),
    row=1,
    col=2,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = eval_summary.filter(pl.col("fdr_sig").fill_null(False) == cleared)
    if not len(arm):
        continue
    _ = fig.add_trace(
        go.Scatter(
            x=arm["naive_t"].to_list(),
            y=arm["hac_t"].to_list(),
            mode="markers",
            marker={"color": color, "size": 7, "opacity": 0.8},
            text=arm["feature"].to_list(),
            name=name,
            legendgroup=name,
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    title="The lag correction barely moves the t-statistics; the FDR cut does the work",
    height=620,
    width=1150,
    margin={"l": 210},
    legend={"orientation": "h", "y": -0.14},
)
# 两条迹线按结果类别拆分了排序，因此必须重新指定 y 轴顺序；否则类别会按迹线顺序排列，图中本要展示的排名就会丢失。
fig.update_yaxes(categoryorder="array", categoryarray=top["feature"].to_list(), row=1, col=1)
fig.update_xaxes(title_text="Mean cross-sectional Spearman IC", row=1, col=1)
fig.update_xaxes(title_text="Unadjusted t", row=1, col=2)
fig.update_yaxes(title_text="Newey-West t", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels: each feature's mean cross-sectional information coefficient, and its unadjusted t-statistic against its Newey-West t-statistic, with the points sitting close to the diagonal.",
)

# %% [markdown]
# <a id="the-same-features-against-the-other-declared-horizons"></a>
#
# ### 同一组特征在其他声明期限上的表现
#
# 上方筛查使用一个标签。本案例研究在 `setup.yaml::labels` 中声明了三个连续前向收益；信号能在多远的期限内保持信息量，决定了基于该信号的头寸可以持有多久：
# 只在最短期限内存在的关联，无法支撑持有到最长期限的头寸。
#
# 右图将每个平均 IC 除以其自身序列的标准差，因此关联虽小但稳定的特征不会被关联更大但波动更强的特征掩盖。
#
# 使用每个期限前，都会按其自身边界截断数据，因为期限越长，前向收益结算越晚：一根 bar 的 15 分钟标签可能在预留期开始前已结算，但其 60 分钟标签仍可能在预留期内结算。
#
# **注意。** 抽样步长等于一个主标签期限，因此对较长期限而言，IC 序列中的相邻观测仍然重叠。较长期限的有效独立观测数因此少于计数所显示的数量，
# 右图中的比率比左图中的均值更受此影响。应比较不同期限间的排序，而不是解读任一图上的绝对水平。

# %%
horizon_rows = []
for variant_label, variant_minutes in LABEL_HORIZONS.items():
    variant_seal = (pl.col(DATE_COL) + pl.duration(minutes=variant_minutes)) < HOLDOUT_START
    variant = (
        pl.scan_parquet(CASE_DIR / "labels" / f"{variant_label}.parquet")
        .filter(variant_seal)
        .select([*JOIN_COLS, variant_label])
        .collect()
    )
    frame = eval_sampled.select([*JOIN_COLS, *leaders]).join(variant, on=JOIN_COLS, how="inner")
    horizon_ic_wide = (
        frame.group_by(DATE_COL)
        .agg([pl.corr(f, variant_label, method="spearman").alias(f) for f in leaders])
        .sort(DATE_COL)
    )
    for feature in leaders:
        series = horizon_ic_wide.filter(pl.col(feature).is_finite())[feature]
        # 期限越长，数据就会从预留边界处截得越多，可能不再有任何时间戳能计算该特征的横截面相关性。
        # 这种情况不会在期限画像中留下空点，而是完全不贡献数据点。
        if series.is_empty():
            continue
        mean_ic = float(series.mean())
        dispersion = float(series.std()) if len(series) > 1 else float("nan")
        horizon_rows.append(
            {
                "feature": feature,
                "horizon": variant_minutes,
                "ic_mean": mean_ic,
                "icir": mean_ic / dispersion if dispersion else float("nan"),
            }
        )
    del variant, frame, horizon_ic_wide

horizon_ic = pl.DataFrame(
    horizon_rows,
    schema={
        "feature": pl.String,
        "horizon": pl.Int64,
        "ic_mean": pl.Float64,
        "icir": pl.Float64,
    },
)
print(f"Horizon profile computed for {len(horizon_rows)} feature-horizon pairs")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Mean IC by forward horizon",
        "IC information ratio by forward horizon",
    ),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feature in leaders:
    profile = horizon_ic.filter(pl.col("feature") == feature).sort("horizon")
    at_primary = profile.filter(pl.col("horizon") == LABEL_HORIZON)["ic_mean"]
    if not len(at_primary):
        continue
    positive = float(at_primary[0]) > 0
    group = "Positive at the primary horizon" if positive else "Negative at the primary horizon"
    style = {
        "color": COLORS["blue"] if positive else COLORS["copper"],
        "width": 2.5 if feature == leader else 1.2,
    }
    for column, column_index in (("ic_mean", 1), ("icir", 2)):
        first = column_index == 1 and group not in shown_direction
        _ = fig.add_trace(
            go.Scatter(
                x=profile["horizon"],
                y=profile[column],
                mode="lines+markers",
                line=style,
                opacity=0.85,
                name=group,
                legendgroup=group,
                showlegend=first,
                hovertext=feature,
            ),
            row=1,
            col=column_index,
        )
    shown_direction.add(group)
_ = fig.add_hline(y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
fig.update_layout(
    title="The horizon a feature is strongest at is not the same for every feature",
    height=500,
    width=1120,
    legend={"orientation": "h", "y": -0.24},
)
for column_index in (1, 2):
    fig.update_xaxes(
        title_text="Forward horizon (minutes)",
        tickmode="array",
        tickvals=sorted(LABEL_HORIZONS.values()),
        row=1,
        col=column_index,
    )
fig.update_yaxes(title_text="Mean cross-sectional IC", row=1, col=1)
fig.update_yaxes(title_text="Mean IC / standard deviation of the IC series", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels across forward horizons of five, fifteen and sixty minutes: the mean cross-sectional information coefficient of each feature, and that mean divided by the standard deviation of its IC series.",
)

# %% [markdown]
# <a id="4-shape-diagnostics"></a>
#
# ## 4. 形状诊断
#
# 秩相关只能说明平均而言排序是否正确，不能说明这种关系是否可用。按特征把标的分成五个等量组，再计算各组前向收益均值，可以看到相关性背后的形状：
# 若收益从最低组到最高组逐步上升，就符合做多高排名标的、做空低排名标的的策略所依赖的模式；若相关性相同，但中间三组平坦、两端极端，则通常是少数离群值造成。
# 下方的**单调性分数**是五分位组编号与组内平均收益之间的秩相关，因此 +1 表示每一步都上升，-1 表示每一步都下降。
#
# **每分钟内部切分分组，平均时也按同一顺序计算。** 一个标的所在的分组表示它相对于同一分钟其他有报价标的位置，这正是策略面对的选择；
# 先在每分钟内对组中标的求平均收益，再跨分钟平均，因此无论每分钟有多少标的，每分钟都只计一次。若改为在全样本上切分边界，
# 每个其他分钟的分布都会参与决定当前分钟的边界，于是分组会混合标的相对于同伴的位置与市场相对于其他时段的位置；
# 若一次性平均所有“标的-分钟”观测，交易最活跃的分钟就会主导形状。这两种做法都会静默改变诊断问题，使它不再回答旁边相关性所回答的问题；后者本身就是按分钟计算再跨分钟平均的统计量。
#
# 图中有一个值得注意的结果：特征与其自身的横截面 z 分数在每分钟内对标的的排序完全相同，因此二者的相关性逐位一致，分位数画像也相同。

# %%
N_QUANTILES = 5
top_features_for_shape = eval_summary.filter(pl.col("fdr_sig").fill_null(False))[
    "feature"
].to_list()[:15]

if not top_features_for_shape:
    top_features_for_shape = eval_summary.head(10)["feature"].to_list()

monotonicity_scores = {}
quantile_spreads = {}
for feat in top_features_for_shape:
    profile = quantile_profile(
        eval_panel,
        feat,
        label_col,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_PERIODS,
    )
    if profile is None:
        continue
    quantile_spreads[feat] = {"q_means": profile.means, "spread": profile.spread}
    monotonicity_scores[feat] = profile.monotonicity

n_monotone = sum(1 for s in monotonicity_scores.values() if abs(s) >= MONOTONICITY_MIN)
print(
    f"Quantile profiles: {n_monotone} of {len(monotonicity_scores)} features climb or fall"
    f" steadily enough to reach |monotonicity| >= {MONOTONICITY_MIN}"
)
for feat, score in list(monotonicity_scores.items())[:6]:
    print(f"  {feat:<26} {score:+.2f}")

# %%
QUANTILE_SHADES = [
    COLORS["negative"],
    COLORS["copper"],
    COLORS["neutral"],
    COLORS["amber"],
    COLORS["positive"],
]
if quantile_spreads:
    n_show = min(6, len(quantile_spreads))
    feats_to_show = list(quantile_spreads.keys())[:n_show]
    ncols = min(3, n_show)
    nrows = (n_show + ncols - 1) // ncols
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=feats_to_show,
        vertical_spacing=0.26,
    )
    for idx, feat in enumerate(feats_to_show):
        r, c = divmod(idx, ncols)
        q_means = quantile_spreads[feat]["q_means"]
        _ = fig.add_trace(
            go.Bar(
                x=[f"Q{i + 1}" for i in range(len(q_means))],
                y=q_means,
                marker_color=QUANTILE_SHADES[: len(q_means)],
                showlegend=False,
            ),
            row=r + 1,
            col=c + 1,
        )
    fig.update_layout(
        title="A feature and its cross-sectional twin draw the same profile",
        height=290 * nrows + 110,
        width=1150,
    )
    fig.update_yaxes(title_text="Mean forward return", col=1)
    show_plotly_with_alt(
        fig,
        "One panel per feature, each a bar chart of the mean forward return in every quantile bin of that feature, drawn for a feature and its cross-sectional z-score side by side.",
    )

# %% [markdown]
# <a id="5-redundancy-and-feature-families"></a>
#
# ## 5. 冗余与特征族
#
# 两个候选特征对候选范围的排序相同时，就相当于重复提供了一份证据。这有双重影响：同时拟合二者会分摊原本只会赋予一个特征的权重；
# 分别计数则会夸大支持某项假设的独立证据数量。本节找出这些特征对，再将整个候选集按特征族分组，使读者能看出某个特征族表面上的强度来自单项测量还是多项测量。
#
# 特征族在上方首次展示候选集时就已分配，因此本节直接使用现有分组。

# %% [markdown]
# 成对相关性只在抽取的部分时间戳上计算，而非遍历整个面板。若两个特征对候选范围的排序相似，在足够大的 bar 样本上都会如此；
# 因此，从整个时期抽取数百个时间戳即可回答该问题，成本只是完整计算的一小部分。

# %%
sample_corr_step = max(1, n_dates // 200)
corr_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_corr_step]
corr_data = eval_panel.filter(pl.col(DATE_COL).is_in(corr_dates)).select(evaluable_features)
corr_matrix = corr_data.to_pandas().corr(method="spearman")

# 统计高相关特征对
high_corr_pairs = []
for i in range(len(corr_matrix)):
    for j in range(i + 1, len(corr_matrix)):
        if abs(corr_matrix.iloc[i, j]) > REDUNDANCY_CUT:
            high_corr_pairs.append(
                (corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j])
            )

print(f"Redundancy cut: |rank correlation| > {REDUNDANCY_CUT}")
print(f"Feature pairs above the cut: {len(high_corr_pairs)}")

# %% [markdown]
# <a id="association-by-family"></a>
#
# ### 按特征族查看关联
#
# 对同一分组展示两种视图，因为它们回答不同问题。左图计算每个特征族中平均 IC 绝对值的均值，用来衡量该特征族典型排序特征的强度。
# 右图统计各族中可排序的特征数，并标出其中有多少通过假发现校正，用来衡量这种强度分布得有多广。
# 一个特征族可能有一列很强、十一列很弱；另一个可能有十二列中等强度的特征，二者均值可能相近；只有右图能区分，随后冗余图再说明这些特征是否确实互不相同。
#
# 两张图都只包含计算出 IC 的特征，而非所有候选特征：被正确性筛查移除的特征，或在横截面上取值相同的特征，都没有关联值可供平均或校正。
# 本笔记本上方的候选集表中列出了各特征族的完整列数。

# %%
family_ic = {}
fdr_sig_features = eval_summary.filter(pl.col("fdr_sig").fill_null(False))["feature"].to_list()

for feat in ic_results:
    fam = families.get(feat, "other")
    family_ic.setdefault(fam, []).append(
        {
            "feature": feat,
            "ic": ic_results[feat]["mean_ic"],
            "fdr_sig": feat in fdr_sig_features,
        }
    )

family_summary = {}
for fam, feats in sorted(family_ic.items()):
    ics = [f["ic"] for f in feats if f["ic"] is not None]
    n_sig = sum(1 for f in feats if f["fdr_sig"])
    family_summary[fam] = {
        "n_features": len(feats),
        "avg_abs_ic": float(np.mean([abs(ic) for ic in ics])) if ics else 0.0,
        "avg_ic": float(np.mean(ics)) if ics else 0.0,
        "n_fdr_sig": n_sig,
    }

# %%
if family_summary:
    fam_order = sorted(family_summary, key=lambda fam: family_summary[fam]["avg_abs_ic"])
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.5, 0.5],
        subplot_titles=(
            "Mean absolute IC of the family's ranked features",
            "Ranked features per family, and how many cleared BH-FDR",
        ),
        horizontal_spacing=0.22,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[family_summary[fam]["avg_abs_ic"] for fam in fam_order],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["neutral"],
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[family_summary[fam]["n_fdr_sig"] for fam in fam_order],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["blue"],
            name="Cleared BH-FDR",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Bar(
            x=[
                family_summary[fam]["n_features"] - family_summary[fam]["n_fdr_sig"]
                for fam in fam_order
            ],
            y=fam_order,
            orientation="h",
            marker_color=COLORS["amber"],
            name="Did not clear",
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        title="Strength per family and breadth per family are different rankings",
        barmode="stack",
        height=460,
        width=1120,
        margin={"l": 160},
        legend={"orientation": "h", "y": -0.18},
    )
    fig.update_xaxes(title_text="Mean |IC| across the family", row=1, col=1)
    fig.update_xaxes(title_text="Features with a computable IC", row=1, col=2)
    show_plotly_with_alt(
        fig,
        "Two panels of bars by feature family: the mean absolute information coefficient across the family, and the number of features in it with a computable IC, split by whether they cleared the screen.",
    )

# %% [markdown]
# <a id="the-strongest-redundant-pairs"></a>
#
# ### 相关性最高的冗余特征对
#
# 此处按排序展示特征对，而不绘制完整矩阵。候选特征数量如此之多，未屏蔽的热力图大多是空白，坐标轴标签也小到无法阅读；
# 本节关注的是具体特征对：哪些候选特征重复提供了相同证据。每根条形都标明两个成员及各自所属的特征族，因此可以区分同一族内的特征对和跨族特征对。
# 后者更值得关注，因为若每个特征族只保留一个代表特征，这种跨族冗余不会被发现。
#
# 图下方的计数会分别统计上述两类，并单独列出第三类：水平值与其自身横截面 z 分数构成的特征对。这类冗余是由构造决定的，而非数据造成。

# %%
RANKED_PAIRS = 20
if high_corr_pairs:
    ranked = sorted(high_corr_pairs, key=lambda pair: abs(pair[2]), reverse=True)[:RANKED_PAIRS]
    pair_labels = [
        f"{left} ({families.get(left, 'other')})  ↔  {right} ({families.get(right, 'other')})"
        for left, right, _ in ranked
    ]
    pair_values = [float(value) for _, _, value in ranked]
    cross_family = sum(
        families.get(left, "other") != families.get(right, "other") for left, right, _ in ranked
    )
    # 水平值与其自身的横截面 z 分数：同一测量重复出现；特征族声明已将二者定义为同一假设的两种尺度表达。
    same_twin = sum(left == f"{right}_xs" or right == f"{left}_xs" for left, right, _ in ranked)
    fig = go.Figure(
        go.Bar(
            x=list(reversed(pair_values)),
            y=list(reversed(pair_labels)),
            orientation="h",
            marker_color=[
                COLORS["blue"] if value > 0 else COLORS["copper"] for value in reversed(pair_values)
            ],
            text=[f"{value:+.2f}" for value in reversed(pair_values)],
            textposition="inside",
        )
    )
    fig.update_layout(
        title="Redundancy concentrates inside the feature families, not across them",
        xaxis_title="Spearman rank correlation across the sampled development bars",
        height=720,
        width=1150,
        margin={"l": 520},
        showlegend=False,
    )
    show_plotly_with_alt(
        fig,
        "A horizontal bar chart of the twenty feature pairs whose Spearman rank correlation "
        "across the sampled development bars is largest in size, one bar per pair, ordered "
        "with the largest at the top. Each bar is labelled with both feature names and the "
        "family each belongs to, is annotated with its correlation, and is blue where that "
        "correlation is positive and copper where it is negative.",
    )
    print(f"Of the {len(ranked)} strongest pairs, {cross_family} span two families")
    print(f"Of the {len(ranked)} strongest pairs, {same_twin} are a level against its own z-score")

# %% [markdown]
# <a id="6-triage-and-handoff"></a>
#
# ## 6. 分流与交接
#
# 采用书中表 7.2 的规则，所有阈值均取自配置单元。
#
# | 决定 | 标准 |
# |----------|----------|
# | **PROCEED** | 通过 BH-FDR，**或**两个折的方向一致性至少达到 `SIGN_CONSISTENCY_MIN`，且平均 IC 绝对值至少为 `IC_THRESHOLD` |
# | **STOP** | 未通过正确性筛查：覆盖率低于 `COVERAGE_MIN`，或重复率高于 `STALENESS_MAX` |
# | **REVISE** | 其他情况——继续保留，并在同时考虑所有特征的拟合中判断 |
#
# 晋级规则是**析取**：符合任一条路径，特征就会进入 PROCEED，因此晋级数量可能高于通过校正的数量。具体触发了哪条路径会记录在台账的 `note` 列中，
# 供之后的读取者审计决定依据，而不必自行推断。
#
# 两条路径依据的证据并不相同；§7.4 要求明确说明其差异，而非留待读者发现。第一条是**确认**路径：按检验特征的数量校正显著性水平后，拒绝零假设。
# 第二条是**探索**路径：判断关联效应量是否足够大、值得继续保留，且在两个折中方向一致；这是对效应量的判断，而非统计检验。
# 通过第二条路径晋级的特征并未得到任何确认；它是否有用，应由下游模型决定。
#
# `monotonicity` 会作为证据写入台账，**但不参与**上方规则。若读者将晋级数量与通过 BH-FDR 的数量比较，不应指望形状诊断能够解释二者的差异。

# %%
triage = {}
for feat in all_feature_cols:
    if not correctness[feat]:
        triage[feat] = ("STOP", failure_reason[feat])
        continue

    if feat not in ic_results:
        triage[feat] = ("REVISE", "insufficient_data")
        continue

    is_fdr_sig = feat in fdr_sig_features
    sign_con = fold_stats.get(feat, {}).get("sign_consistency", 0)
    abs_ic = abs(ic_results[feat]["mean_ic"])

    if is_fdr_sig:
        triage[feat] = ("PROCEED", "fdr_significant")
    elif sign_con >= SIGN_CONSISTENCY_MIN and abs_ic >= IC_THRESHOLD:
        triage[feat] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feat] = ("REVISE", "not_significant_standalone")

# %% [markdown]
# 台账中每个候选特征占一行，记录决定及其依据的所有数值，因此可以从文件重新推导该决定，而非盲目信任结论。
# 台账旁还会写出一份长格式 IC 序列，保留本页每个平均 IC 背后的逐时间戳证据。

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
        row["fdr_p"] = float(match["fdr_p"][0])
        row["fdr_sig"] = bool(match["fdr_sig"][0])
    ledger_rows.append(row)

triage_ledger = pl.DataFrame(ledger_rows)
triage_ledger.write_parquet(EVAL_WRITE_DIR / "triage_ledger.parquet")

ic_ts_frames = [
    ts.with_columns(pl.lit(feat).alias("feature")) for feat, ts in ic_timeseries.items()
]
if ic_ts_frames:
    pl.concat(ic_ts_frames).write_parquet(EVAL_WRITE_DIR / "ic_timeseries.parquet")

print(f"Wrote triage_ledger.parquet ({len(triage_ledger)} rows) and ic_timeseries.parquet")

# %% [markdown]
# <a id="the-funnel"></a>
#
# ### 晋级漏斗
#
# 展示检验了哪些特征、每个阶段剩下多少，以及晋级规则的两条路径分别贡献了多少。这里采用图示而非打印计数，因为读者需要比较相邻条形的宽度变化；
# 两条路径也会分开显示，以便观察这个析取规则是否确实按析取方式运作。

# %%
arm_counts = {
    note: len([f for f, (d, n) in triage.items() if d == "PROCEED" and n == note])
    for note in ("fdr_significant", "stable_and_above_threshold")
}
funnel_stages = [
    ("Candidates generated upstream", len(all_feature_cols), COLORS["neutral"]),
    ("Cleared the correctness screen", n_pass, COLORS["slate"]),
    ("Computable cross-sectional IC", n_searched, COLORS["copper"]),
    ("Cleared BH-FDR", n_significant_fdr, COLORS["amber"]),
    ("Promoted on the adjustment arm", arm_counts["fdr_significant"], COLORS["blue"]),
    (
        "Promoted on the stability arm",
        arm_counts["stable_and_above_threshold"],
        COLORS["blue_light"],
    ),
]
fig = go.Figure(
    go.Bar(
        x=[count for _, count, _ in funnel_stages],
        y=[stage for stage, _, _ in funnel_stages],
        orientation="h",
        marker_color=[color for _, _, color in funnel_stages],
        text=[str(count) for _, count, _ in funnel_stages],
        textposition="outside",
    )
)
fig.update_layout(
    title="Candidates clear the correctness screen and then stop at the adjustment",
    xaxis_title="Features",
    height=460,
    width=1000,
    margin={"l": 260, "r": 80},
    showlegend=False,
)
fig.update_yaxes(autorange="reversed")
show_plotly_with_alt(
    fig,
    "A bar chart counting the candidate features surviving each stage of the screen, from the full set through the correctness gate and the information coefficient to the multiple-testing adjustment.",
)

# %% tags=["results"]
decisions = dict(triage_ledger.group_by("decision").len().iter_rows())
# 探索路径只处理确认路径未保留的特征：上方使用 if/elif，因此同时满足两条路径的特征会记在确认路径下。
# 若在所有特征上统计探索路径的晋级数量，就会拿这条路径的晋级数与它从未筛选过的全集比较，并把一部分由另一条路径先行造成的差异归因于折间一致性。
eligible = [f for f in ic_results if f not in fdr_sig_features]
above_threshold = sum(1 for f in eligible if abs(ic_results[f]["mean_ic"]) >= IC_THRESHOLD)
print(
    f"{decisions.get('PROCEED', 0)} features are recorded PROCEED,"
    f" {decisions.get('REVISE', 0)} REVISE and {decisions.get('STOP', 0)} STOP."
)
print(
    f"Of the promotions, {arm_counts['fdr_significant']} came through the confirmation arm"
    f" and {arm_counts['stable_and_above_threshold']} through the exploration arm."
)
print(
    f"The exploration arm chooses among the {len(eligible)} features the confirmation arm"
    f" did not take. Its effect-size bar of {IC_THRESHOLD} is cleared by {above_threshold}"
    " of them, so what separates its promotions from the rest of that group is fold"
    " agreement rather than the bar."
)

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# <a id="what-the-screen-does"></a>
#
# ### 筛查做什么
#
# 1. **测量任何内容前先排除预留时段**，并按标签结算时间过滤，而非按 bar 的观测时间过滤。这样覆盖率筛查、IC、分位数画像和冗余相关性都只描述开发期。
#    一句文字声明不能替代实际过滤和断言。
# 2. **在每个时间戳的资产横截面上计算一次秩相关**，每个标签期限抽取一个观测，避免相邻观测预测同一段收益；随后用覆盖一个交易时段滞后阶数的 Newey-West 校正取平均。
# 3. **报告 p 值前先说明检验了什么。** 校正结果只有相对于产生它的检验集合才可解释，而检验集合由特征生成规则固定，并非由本筛查的结果决定。
# 4. **先检查特征是否存在且有变化**，再判断其预测了什么。
#
# <a id="triage-logic"></a>
#
# ### 分流逻辑
#
# - **PROCEED**：确认或探索任一路径都提供了预测力证据；纳入模型训练。
# - **REVISE**：单独看时证据过于边缘，尚不足以晋级，但仍值得保留，因为同时考虑所有特征的拟合可能发现单变量筛查无法发现的用途。
# - **STOP**：未通过基本质量检查。
#
# <a id="known-limitations-of-this-screen"></a>
#
# ### 本筛查的已知局限
#
# - 折一致性按 IC 为正的折计数，而非按与特征自身方向一致的折计数，因此即使某特征稳定为负，也无法通过探索路径。
# - 重复筛查只统计重复，无法判断重复原因，因此交易时段标记或离散索引会像冻结报价一样被判为失败。
# - 分位数组在合并后的全样本上分配，而非在每个时间戳内分配，因此形状诊断和 IC 回答的问题略有不同。
# - 最小横截面按时间戳上的行数应用，而非按非空特征-标签对的数量应用，因此稀疏特征可能以完整权重贡献一个很薄的横截面。
# - 逐一筛查特征是必要条件，但并不充分。此处不声称特征可交易；这要由多变量拟合和回测判断。
#
# **下一步：** `20_strategy_synthesis/02_feature_evaluation.py` 读取所有案例研究的 `evaluation/triage_ledger.parquet`，并将九项筛查并列比较。
# 此处写出的 `evaluation/ic_timeseries.parquet` 由上方 IC 随时间变化图读取。
