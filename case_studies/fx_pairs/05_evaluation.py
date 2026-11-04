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
# <a id="fx-pairs-feature-evaluation"></a>
#
# # 外汇货币对：特征评估
#
# 两个特征阶段为 20 个货币对构建了候选特征列矩阵。本 notebook 要回答在将任何特征交给模型之前必须先回答的问题：单独来看，一个特征列能否说明该货币对的价格接下来会如何变化？
#
# 每列都单独针对下一交易周期收益进行检验，范围是向前滚动的验证窗口——向前滚动折由一个训练窗口和其未见过的后续交易周期区间组成。此处只读取这些后续区间，因此不会在用于估计特征的交易周期上评判该特征。样本最后两年（从 2024 年起）是留出集。下方加载的文件覆盖到留出集，而本 notebook 计算所有统计量所用的面板会在留出集之前停止，并额外留出间隔，避免读取在留出集内才确定结果的标签。本 notebook 不会测量留出集上的任何内容；只有在最终完成的一项策略上才会对留出集测量一次。
#
# **学习目标**
#
# - 检查特征列是否经常有值、是否足够变化，从而可能承载信息；之后再花费时间进行统计推断。
# - 衡量某特征列对 20 个货币对排序后，与这些货币对下一日收益排序的一致程度；并为日度一致程度的平均值给出一个允许相邻日期相似的区间。
# - 根据同时检验的特征列数量进行校正，避免把六十余列中偶然出现的少数小 p 值误当作发现。
# - 区分用于比较货币对的排序特征与描述整个市场的特征；后者无法对货币对排序，必须采用不同的检验方法。
#
# **书中参考**：第 7 章第 7.3 节（单变量特征-标签评估）和第 7.4 节（搜索结果核算与多重检验）
#
# **前置条件**：`03_financial_features.py` 和 `04_model_based_features.py`
#
# **输出**
#
# - `evaluation/ic_timeseries.parquet`：按折记录每个特征列逐交易周期的一致性得分。计算后立即写出并重新读取，因此下方的图和本 notebook 中的所有均值都基于磁盘上保存的副本。
# - `evaluation/triage_ledger.parquet`：每列一项决策，并附带支持该决策的证据。`20_strategy_synthesis/02_feature_evaluation.py` 会读取所有案例的该文件，并横向比较九个案例的决策。

# %%
"""逐列检验每个外汇特征与其对应前向收益的关系。"""

import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
import yaml
from IPython.display import display
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats, compute_ic_uncertainty
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from case_studies.utils.feature_engineering import quantile_profile
from utils.artifact_specs import resolve_label_buffer
from utils.cv_splits import generate_cv_splits, load_evaluation_config, select_folds
from utils.data_quality import validate_modeling_inputs
from utils.paths import get_case_study_dir
from utils.style import COLORS, show_plotly_with_alt

warnings.filterwarnings("ignore", category=FutureWarning)

# %% tags=["parameters"]
# 生产默认设置。可用 Papermill 缩减货币对或折的数量，以运行冒烟测试。
MAX_SYMBOLS = 0
MAX_FOLDS = 0

# %% [markdown]
# <a id="configuration"></a>
#
# ## 配置
#
# 下方的标签、窗口和边界都从 `config/setup.yaml` 读取；标签和特征阶段也从同一文件读取各自参数。这里不会重新填写该文件已经声明的内容，因此在那里作出的设置变更也会在此生效，不会悄悄产生不一致。
#
# 其中四个数值属于判断而非测量。它们在此一次确定，避免后续比较依赖随手填写的常数。下方单元格会打印每个数值及其取值；各项设置的用途如下：
#
# - **覆盖率下限**。特征列首次有值后，至少要有多少交易周期仍包含该值。若低于下限，该列在大部分样本中都缺失，针对它求得的均值就只基于一组自行筛选出的日期。
# - **陈旧度上限**。陈旧度是同一货币对连续两次观测中，当前特征值与前一个值完全相同的比例；该上限表示最多容忍多少重复值。若一个特征列大多重复昨天的数值，就无法区分今天和昨天；原因可能是底层指标几乎没有变化，也可能是数据源停止更新。
# - **效应量下限**。这是末尾探索路径提升特征时要求的平均一致程度。它比外汇排序策略需要用来抵消点差的效应量低一个数量级，因此超过它只是达到门槛，不代表通过检验。
# - **方向一致率**。若要通过同一条路径提升特征，其方向必须在多少比例的折中保持一致。

# %%
CASE_STUDY_ID = "fx_pairs"
CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
EVAL_DIR = CASE_DIR / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
evaluation_config = load_evaluation_config(CASE_STUDY_ID)

JOIN_COLS = ["timestamp", "symbol"]
DATE_COL = "timestamp"
LABEL_COL = setup["labels"]["primary"]
LABEL_BUFFERS = {LABEL_COL: setup["labels"]["buffer"], **setup["labels"]["variant_buffers"]}
LABEL_HORIZONS = {name: int(buffer.rstrip("Dd")) for name, buffer in LABEL_BUFFERS.items()}
LABEL_HORIZON = LABEL_HORIZONS[LABEL_COL]
HOLDOUT_START = date.fromisoformat(str(evaluation_config["holdout_start"]))
REDUNDANCY_CUT = float(setup["features"]["redundancy_cut"])

N_QUANTILES = 5  # 绘制形状剖面时将货币对划分成的组数
MIN_FOLD_DAYS = 5  # 计算每折自身均值前，该折至少需要的交易周期数
MIN_SESSIONS = 20  # 每列至少需要多少个已评分交易周期才会计算均值
MARKET_LEVEL_SHARE = 0.90  # 同一交易周期所有货币对取值相同的比例，达到该值时标记为市场状态
N_LEADERS = 8  # 纳入序列图、逐折图和预测期图的特征列
N_SHAPE_PANELS = 6  # 绘制的分组剖面数；每列都会记录得分
COVERAGE_FLOOR = 0.70
STALENESS_CEILING = 0.50
IC_THRESHOLD = 0.005
STABILITY_THRESHOLD = 0.60

print(
    f"Primary label: {LABEL_COL}, the return over the {LABEL_HORIZON} session(s) "
    f"following the decision. It sets the Newey-West bandwidth and the width of the gap "
    f"held open in front of the holdout."
)
for name, horizon in sorted(LABEL_HORIZONS.items(), key=lambda item: item[1]):
    role = "primary" if name == LABEL_COL else "compared against it at the end of part 4"
    print(f"  {name}: {horizon} session(s) forward, {role}")
print(
    f"Holdout: {HOLDOUT_START} to {evaluation_config['holdout_end']}, not read here. "
    f"Evaluation runs on the sessions before it."
)
print(
    f"Two columns whose rankings agree above {REDUNDANCY_CUT:.2f} in absolute Spearman "
    f"correlation are treated as one piece of evidence, not two "
    f"(config/setup.yaml, features.redundancy_cut)."
)
print(
    f"Coverage floor {COVERAGE_FLOOR:.0%}: a column filled in less often than this is not tested."
)
print(
    f"Staleness ceiling {STALENESS_CEILING:.0%}: a column repeating its previous value "
    f"more often than this is not tested."
)
print(
    f"Effect-size floor {IC_THRESHOLD}: the exploration route promotes only above this "
    f"average agreement per session."
)
print(
    f"Direction agreement {STABILITY_THRESHOLD:.0%}: and only when at least this share "
    f"of the {evaluation_config['n_splits']} folds point the same way."
)

# %% [markdown]
# <a id="1-build-the-panel-every-statistic-runs-on"></a>
#
# ## 1. 构建所有统计量所用的面板
#
# 三份文件按货币对和交易周期连接：由价格生成的特征列、由模型生成的特征列，以及用于检验这些特征的标签。
#
# 模型特征文件每个货币对和交易周期仅有一行，不含折列。它的估计器按 `setup.yaml` 声明的计划重新拟合——`04_model_based_features` 第 2 节说明了为何交叉验证折不能限定拟合类特征——因此后续无论哪个窗口选取该交易周期，它都只有一个数值，不存在需要选择的参数版本。
#
# 但仍需要限制评估数据范围。本 notebook 会根据结果筛查特征列；若筛查读取了估计器拟合这些特征所用的交易周期，得到的只是对历史数据的拟合程度，而非预测能力。因此面板只保留向前滚动验证窗口的并集。
#
# 之后会**补上** `fold` 列，而非从原始数据读取，因为下方章节要检查一个特征在不同窗口间是否稳定，需要知道每行属于哪个窗口。此列只记录这一信息，不再像旧产物那样标明生成该行的拟合过程。

# %%
financial = pl.read_parquet(CASE_DIR / "features" / "financial.parquet")
model_based = pl.read_parquet(CASE_DIR / "features" / "model_based.parquet")
labels = pl.read_parquet(CASE_DIR / "labels" / f"{LABEL_COL}.parquet")

missing_temporal = set(JOIN_COLS).difference(model_based.columns)
if missing_temporal:
    raise ValueError(f"Model-based artifact lacks its key columns: {sorted(missing_temporal)}")
if "fold" in model_based.columns:
    raise ValueError(
        "model_based.parquet carries a fold column; this notebook reads the fold-free "
        "artifact 04_model_based_features writes and would double-count every session"
    )
if model_based.select(pl.struct(JOIN_COLS).is_duplicated().sum()).item():
    raise ValueError("model_based.parquet is not one row per (timestamp, symbol)")

# %% [markdown]
# <a id="derive-the-fold-boundaries-and-close-the-gap-in-front-of-the-holdout"></a>
#
# ### 推导各折边界，并封住留出集前的间隙
#
# `generate_cv_splits` 会读取标签日历和 `setup.yaml` 中声明的向前滚动窗口。`04_model_based_features` 也调用同一函数来确定筛查窗口，因此两个 notebook 会依据同一日历切出相同的 8 个窗口。
#
# `outcome_horizon` 参数用于封住留出集前的间隙。在最后一个开发期交易周期作出的决策，其单期标签会在留出集第一个交易周期才确定，因此基于该决策计算的统计量已经读取了留出集价格。该参数会删除所有标签在留出集开始当日或之后才确定的验证交易周期；删除按货币对自身交易网格中的位置计算，而非按日历日计算，因此周末或休市不会改变边界。

# %%
LABEL_BUFFER = resolve_label_buffer(CASE_STUDY_ID, LABEL_COL, setup)
UNIQUE_DATES = labels.select(DATE_COL).unique().sort(DATE_COL)


def fold_windows(outcome_horizon: str) -> list[dict]:
    """生成向前滚动折，并按一个标签预测期在留出集前留出间隙。"""
    splits = generate_cv_splits(
        UNIQUE_DATES,
        case_study_id=CASE_STUDY_ID,
        label_buffer=LABEL_BUFFER,
        outcome_horizon=outcome_horizon,
    )
    return select_folds(splits, range(MAX_FOLDS)) if MAX_FOLDS > 0 else splits


def validation_rows(splits: list[dict]) -> pl.DataFrame:
    """各向前滚动验证窗口内的交易周期，并标注所属窗口编号。

    这些窗口互不重叠，因此每个交易周期最多属于一个窗口，标注结果明确无歧义。若某窗口没有选中任何行，
    函数会报错而不是跳过：产物应覆盖每个验证交易周期；若此处静默留下缺口，统计量会被稀释，
    但其形状不会改变。
    """
    frames = []
    for split in splits:
        fold = int(split["fold"])
        val_start = pd.Timestamp(split["val_start"]).date()
        val_end = pd.Timestamp(split["val_end"]).date()
        rows = model_based.filter(
            pl.col(DATE_COL).is_between(val_start, val_end, closed="both")
        ).with_columns(pl.lit(fold, dtype=pl.Int64).alias("fold"))
        if not len(rows):
            raise ValueError(
                f"Window {fold} validates over {val_start}..{val_end} and the model-based "
                f"artifact, which spans {model_based[DATE_COL].min()}.."
                f"{model_based[DATE_COL].max()}, carries no row in it"
            )
        frames.append(rows)
    if not frames:
        raise ValueError("No walk-forward window was configured")
    return pl.concat(frames).sort([DATE_COL, "symbol"])


# %%
splits = fold_windows(LABEL_BUFFER)
validation_temporal = validation_rows(splits)
duplicate_keys = validation_temporal.group_by(JOIN_COLS).len().filter(pl.col("len") > 1)
if len(duplicate_keys):
    raise ValueError("The validation windows overlap on timestamp and symbol")

for fold in sorted(validation_temporal["fold"].unique().to_list()):
    window = validation_temporal.filter(pl.col("fold") == fold)
    print(f"  Window {fold}: validation {window[DATE_COL].min()}..{window[DATE_COL].max()}")

# %%
eval_panel = (
    validation_temporal.join(financial, on=JOIN_COLS, how="inner")
    .join(labels, on=JOIN_COLS, how="inner")
    .sort([DATE_COL, "symbol"])
)
dropped = len(validation_temporal) - len(eval_panel)
if dropped:
    raise ValueError(
        f"{dropped:,} of {len(validation_temporal):,} validation rows have no matching "
        f"row in features/financial.parquet or labels/{LABEL_COL}.parquet, so the three "
        f"files do not cover the same pairs and sessions"
    )

if MAX_SYMBOLS > 0:
    selected_symbols = sorted(eval_panel["symbol"].unique().to_list())[:MAX_SYMBOLS]
    eval_panel = eval_panel.filter(pl.col("symbol").is_in(selected_symbols))

financial_cols = [column for column in financial.columns if column not in JOIN_COLS]
temporal_cols = [column for column in model_based.columns if column not in JOIN_COLS]
all_feature_cols = financial_cols + temporal_cols

# %% [markdown]
# <a id="check-the-panel-before-measuring-anything-on-it"></a>
#
# ### 测量前先检查面板
#
# 推导各折时已经应用了留出集前的间隙。下方检查会验证连接后该间隙仍然保留，并直接检查本 notebook 中所有统计量实际使用的面板，因为只有该面板值得核验。若货币对与交易周期键重复，同一观测就会被重复加权，因此键也必须保持唯一。
#
# 还有一个数值由数据推导而非声明：每个交易周期至少要有多少个货币对报价，横截面排序才值得查看。若只基于少数几个货币对计算秩相关，大多只是噪声，因此下限设为当前面板中投资范围的四分之一，即 20 个货币对中的 5 个。根据实际加载的投资范围推导而非手动填写，意味着缩减货币对数量时下限也会随之下降，而不会把所有交易周期都丢弃。

# %%
assert eval_panel[DATE_COL].max() < HOLDOUT_START, "Evaluation panel reaches the holdout"
if eval_panel.select(JOIN_COLS).n_unique() != len(eval_panel):
    raise ValueError("Evaluation panel has duplicate timestamp-symbol rows")

n_rows = len(eval_panel)
n_symbols = eval_panel["symbol"].n_unique()
n_dates = eval_panel[DATE_COL].n_unique()
MIN_PERIODS = max(3, n_symbols // 4)
print(
    f"Panel: {n_rows:,} rows over {n_dates:,} sessions and {n_symbols} pairs, "
    f"drawn from the validation stretches of {eval_panel['fold'].n_unique()} windows"
)
print(f"Sessions run {eval_panel[DATE_COL].min()} to {eval_panel[DATE_COL].max()}")
print(
    f"Candidates: {len(financial_cols)} price-derived + {len(temporal_cols)} "
    f"model-derived = {len(all_feature_cols)}"
)
print(f"A session is ranked only when at least {MIN_PERIODS} pairs have both values")

# %% [markdown]
# <a id="what-the-candidates-are"></a>
#
# ### 候选特征有哪些
#
# 六十个特征列的名称本身并不能说明具体检验了什么。按其背后的经济学或建模思路分组，可以看出实际搜索内容有多集中：一些特征族是在四、五个历史回看窗口上重复测量同一想法，这也是第 6 部分要检查相关性、并在第 4 部分对整个特征集合而非逐族进行多重检验校正的原因。
#
# 分组依据是特征名称，因为特征阶段会按照列所属的特征族命名。若某列无法匹配任何特征族，就表示本 notebook 无法解释该列，因此会停止运行，而不会将它归入名为“其他”的类别。

# %%
def assign_feature_family(feature_name: str) -> str:
    """将外汇特征列映射到其所属的经济学或建模思路。"""
    family_map = [
        (["kalman_"], "trend and level"),
        (["hmm_"], "dollar regime"),
        (["arima_"], "return forecast"),
        (["rank_"], "cross-sectional rank"),
        (["zscore", "channel_pos", "mom_skip"], "mean reversion"),
        (["ret_"], "momentum"),
        (["vol_gk", "vol_cc", "vol_ratio", "avg_range"], "volatility"),
        (["sharpe_", "accel_"], "risk-adjusted momentum"),
        (["usd_factor", "usd_corr"], "dollar factor"),
        (["rsi", "bollinger", "price_to_ma"], "oscillator and trend"),
        (["max_dd"], "drawdown"),
    ]
    lowered = feature_name.lower()
    for prefixes, family in family_map:
        if any(prefix in lowered for prefix in prefixes):
            return family
    return "other"


# %%
families = {feature: assign_feature_family(feature) for feature in all_feature_cols}
unfamiliar = sorted(name for name, family in families.items() if family == "other")
if unfamiliar:
    raise ValueError(
        f"{len(unfamiliar)} columns match no feature family, so the artifact carries "
        f"names this notebook cannot describe: {unfamiliar}"
    )

family_table = (
    pl.DataFrame(
        {
            "family": list(families.values()),
            "source": [
                "model-derived" if feature in temporal_cols else "price-derived"
                for feature in families
            ],
            "feature": list(families),
        }
    )
    .group_by(["source", "family"])
    .agg(pl.len().alias("columns"), pl.col("feature").sort().str.join(", ").alias("names"))
    # 若有两个特征族包含相同数量的列，仅按数量排序时，它们的先后顺序就会取决于
    # 分组操作碰巧返回的顺序，而这一顺序可能在不同运行间改变；这样读者重新运行时看到
    # 的表格顺序就会与此处不同。
    .sort(["source", "columns", "family"], descending=[False, True, False])
)
with pl.Config(tbl_rows=family_table.height, tbl_width_chars=260, fmt_str_lengths=200):
    display(family_table)

# %% [markdown]
# <a id="2-two-screens-that-come-before-any-inference"></a>
#
# ## 2. 推断前先进行两项筛查
#
# 若特征列大多为空，或大多重复同一数值，针对它计算的 p 值毫无意义，却会看起来和其他 p 值一样。这两种情况都很容易检查，因此会在计算任何相关性前先处理。
#
# 第一项筛查针对整个面板，检查其中数值是否可用：无穷值、负价格，以及大到不像收益的收益值。它区分错误和警示。错误会停止 notebook；警示则会标出幅度异常但并非错误的特征列——`kalman_smoothness` 是状态空间模型估计方差的倒数，按构造没有有限上界，因此每次运行都会触发绝对幅度检查。

# %%
validate_modeling_inputs(
    features_df=eval_panel,
    label_df=eval_panel,
    feature_cols=all_feature_cols,
    label_col=LABEL_COL,
    join_cols=JOIN_COLS,
    asset_col="symbol",
    max_abs_return=0.5,
    fail_on_critical=True,
)

# %% [markdown]
# 第二项筛查逐列进行，包含两项测量。
#
# **覆盖率**是有值的交易周期占比，起点从该列首次有值的周期算起，而非从面板起点算起。因此，具有较长历史回看窗口的列不会因为无法在早期周期产生数值而受罚。
#
# **陈旧度**是同一货币对连续两次观测中的特征值完全相同的比例。需要结合特征构造来解读：对 20 个货币对计算的百分位排名共有 20 个可能值，因此若某货币对在持续稳定的排序中一直接近顶部，它的排名连续数周不变，并不意味着数据源有问题。该测量只能说明它能说明的内容：识别出无法区分今天与昨天的特征列，但无法区分数据源停更和指标本身变化缓慢。

# %%
coverage = {}
staleness = {}
for feature in all_feature_cols:
    non_null = eval_panel.filter(pl.col(feature).is_not_null())
    if len(non_null) == 0:
        coverage[feature] = 0.0
    else:
        first_date = non_null[DATE_COL].min()
        eligible = eval_panel.filter(pl.col(DATE_COL) >= first_date)
        coverage[feature] = len(non_null) / len(eligible)

    chronological = eval_panel.select(JOIN_COLS + [feature]).sort(["symbol", DATE_COL])
    unchanged = chronological.select(
        (pl.col(feature) == pl.col(feature).shift(1).over("symbol")).sum()
    ).item()
    comparable = chronological.select(
        pl.col(feature).shift(1).over("symbol").is_not_null().sum()
    ).item()
    staleness[feature] = float(unchanged) / max(comparable, 1)

correctness = {
    feature: coverage[feature] >= COVERAGE_FLOOR and staleness[feature] <= STALENESS_CEILING
    for feature in all_feature_cols
}
failed_features = [feature for feature, passed in correctness.items() if not passed]
print(
    f"{len(correctness) - len(failed_features)} of {len(correctness)} columns are filled "
    f"in on at least {COVERAGE_FLOOR:.0%} of their sessions and repeat on at most "
    f"{STALENESS_CEILING:.0%} of them"
)
if failed_features:
    screened_out = pl.DataFrame(
        {
            "feature": failed_features,
            "family": [families[feature] for feature in failed_features],
            "coverage": [coverage[feature] for feature in failed_features],
            "staleness": [staleness[feature] for feature in failed_features],
        }
    ).sort("feature")
    with pl.Config(tbl_rows=screened_out.height):
        display(screened_out)

# %% [markdown]
# 尝试任何排序前，还需单独处理一类特征。有些特征描述市场而非单个货币对——例如美元今日变动幅度、模型判断市场处于哪个波动状态——因此同一交易周期中，所有货币对取值都相同。若一个特征列在所有货币对间都是常数，就无法为它们排序，本 notebook 计算的相关性也没有定义。这些特征仍然有用：模型可以将其与排序特征一起读取，从而学习该排序在动荡周与平静周的表现是否不同。这里将其单独分出，避免对它们运行无法通过的检验，再将结果误报为失败。

# %%
date_level_features = []
for feature in all_feature_cols:
    if not correctness[feature]:
        continue
    values_per_date = eval_panel.group_by(DATE_COL).agg(
        pl.col(feature).drop_nulls().n_unique().alias("n_values")
    )
    fraction_constant = float((values_per_date["n_values"] <= 1).mean())
    if fraction_constant > MARKET_LEVEL_SHARE:
        date_level_features.append(feature)

print(
    f"{len(date_level_features)} columns hold one value for the whole market on a "
    f"session and cannot rank the pairs:"
)
for feature in date_level_features:
    print(f"  {feature} ({families[feature]})")

# %% [markdown]
# <a id="3-does-the-columns-ranking-agree-with-tomorrows"></a>
#
# ## 3. 特征列的排序与次日表现是否一致？
#
# 本阶段的核心测量是每个交易周期一个数值。对每个交易周期，先按特征列为货币对排序，再按它们之后获得的收益排序，最后计算两组排序的秩相关性。该相关性称为**信息系数**，它精确回答了多空排序策略所关心的问题：不在于特征列能否预测收益，而在于它能否把货币对排在正确的位置。取值为 0 表示没有一致性，1 表示顺序相同，-1 表示顺序相反；反向排序与正向排序同样有用，因为策略可以反向交易。
#
# 每个交易周期产生一个数值，因此每列都会形成一个序列，序列平均值就是该列的汇总结果。序列会被保存，且下方所有结果都从该序列计算；不会将所有“货币对-交易周期”观测合并为一个相关系数，因为那会回答不同的问题；也不会先对各折的均值再取平均，因为这样短折和长折会得到相同权重。
#
# 平均值需要配套区间，常规公式假设每个交易周期的数值与前一个无关。**Newey-West** 不作这一假设：它估计某交易周期的数值与相邻周期有多相似，并据此缩放区间。考察的相邻周期数量由标签预测期决定，因为只有当两个决策相隔足够久、结果窗口不再覆盖相同日期时，它们的结果才不再重叠。


# %%
def compute_cross_sectional_ic(
    df: pl.DataFrame,
    feature: str,
    return_col: str,
    min_periods: int = 5,
) -> pl.DataFrame:
    """按日期顺序为每个交易周期计算一个秩相关，并保留其所属折。"""
    rows = []
    for group in df.partition_by(DATE_COL, maintain_order=True):
        valid = group.select([feature, return_col]).drop_nulls()
        if len(valid) < min_periods:
            continue
        ic, _ = spearmanr(valid[feature].to_numpy(), valid[return_col].to_numpy())
        if np.isfinite(ic):
            rows.append(
                {
                    DATE_COL: group[DATE_COL][0],
                    "fold": int(group["fold"][0]),
                    "ic": float(ic),
                    "n_obs": len(valid),
                }
            )
    return pl.DataFrame(rows).sort(DATE_COL) if rows else pl.DataFrame()


# %%
evaluable_features = [
    feature
    for feature in all_feature_cols
    if correctness[feature] and feature not in date_level_features
]
computed = []
for feature in evaluable_features:
    series = compute_cross_sectional_ic(
        eval_panel, feature=feature, return_col=LABEL_COL, min_periods=MIN_PERIODS
    )
    if len(series) >= MIN_SESSIONS:
        computed.append(series.with_columns(pl.lit(feature).alias("feature")))

IC_SERIES_SCHEMA = {
    "feature": pl.String,
    DATE_COL: pl.Date,
    "fold": pl.Int64,
    "ic": pl.Float64,
    "n_obs": pl.Int64,
}
# 该文件会在使用前写出，并在下方重新读取，因此图表和均值都来自已保存文件，
# 而非可能与文件内容不同的内存副本。
ic_series_frame = (
    pl.concat(computed).select(*IC_SERIES_SCHEMA).cast(IC_SERIES_SCHEMA)
    if computed
    else pl.DataFrame(schema=IC_SERIES_SCHEMA)
)
ic_series_frame.write_parquet(EVAL_DIR / "ic_timeseries.parquet")

# %% [markdown]
# 从这里开始，所有内容都读取刚刚写出的文件。均值、区间、各折汇总和图表都来自同一份已保存的序列，因此读者从磁盘加载的内容就是本阶段决策所依据的内容。

# %%
stored_ic = pl.read_parquet(EVAL_DIR / "ic_timeseries.parquet")
ic_timeseries = {
    part["feature"][0]: part.drop("feature").sort(DATE_COL)
    for part in stored_ic.partition_by("feature")
}
ic_results = {
    feature: compute_ic_hac_stats(series, ic_col="ic", label_horizon=LABEL_HORIZON)
    for feature, series in ic_timeseries.items()
}

print(
    f"Wrote and read back evaluation/ic_timeseries.parquet: {len(stored_ic):,} scored "
    f"sessions over {len(ic_results)} of {len(evaluable_features)} eligible columns"
)

# %% [markdown]
# <a id="the-series-behind-the-average"></a>
#
# ### 均值背后的序列
#
# 均值 IC 只是序列的汇总，无法显示两种最值得发现的模式：关联只出现在某个阶段，或关联方向在不同折之间发生变化。本阶段的首要对象是日度序列，因此先绘制该序列，再计算任何标量摘要。均值旁边显示三个区间，因为每个区间对日度 IC 之间的关系作出了不同假设：朴素区间将每天视为独立；Newey-West 根据序列实际具有的自相关对区间进行缩放；区块自助法重采样连续片段，而非单独抽取日期。

# %%
IC_ROLLING_WINDOW = 63
BOOT_BOUNDS = ("ci_boot_lower", "ci_boot_upper")

leaders = sorted(ic_results, key=lambda name: abs(ic_results[name]["mean_ic"]), reverse=True)[
    :N_LEADERS
]
ic_uncertainty = {
    feature: compute_ic_uncertainty(ic_timeseries[feature], horizon=LABEL_HORIZON, ic_col="ic")
    for feature in leaders
}
leader = leaders[0] if leaders else None
if leader:
    leader_series = ic_timeseries[leader].with_columns(
        pl.col("ic").rolling_mean(IC_ROLLING_WINDOW).alias("rolling")
    )
print(f"Leading feature by absolute mean IC: {leader}")

# %%
if leader:
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.6, 0.4],
        subplot_titles=(
            "Daily IC of the leading feature, under its rolling mean",
            "Mean IC against three ways of bounding it",
        ),
        horizontal_spacing=0.16,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=leader_series[DATE_COL],
            y=leader_series["ic"],
            mode="lines",
            line={"color": COLORS["neutral"], "width": 0.6},
            opacity=0.45,
            name="Daily IC",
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
            name=f"{IC_ROLLING_WINDOW}-session mean",
        ),
        row=1,
        col=1,
    )
    _ = fig.add_hline(
        y=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"}, row=1, col=1
    )

# %% [markdown]
# 配套面板在同一坐标轴上展示相同特征的三个区间，朴素区间作为后方的灰色带。调整方向并不固定：IC 正自相关会扩大 Newey-West 区间，负自相关则会缩小它。主要标签是单期前向收益，因此相邻 IC 评估的是互不重叠的窗口，需要校正的重叠很少——应关注区间差距有多大，而非调整方向。较长预测期的标签窗口会相互重叠，因此校正影响更大；它们会在下方的预测期图中比较。


# %%
def interval_arms(features: list[str], lower: str, upper: str) -> dict:
    """根据区间上下界生成不对称的 Plotly 误差线。"""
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
    interval_features = list(reversed(leaders))
    means = [ic_uncertainty[name]["mean_ic"] for name in interval_features]
    _ = fig.add_trace(
        go.Scatter(
            x=means,
            y=interval_features,
            mode="markers",
            marker={"color": COLORS["neutral"], "size": 1, "opacity": 0.0},
            error_x=interval_arms(interval_features, "ci_naive_lower", "ci_naive_upper")
            | {"color": COLORS["silver_muted"], "thickness": 9, "width": 0},
            name="Naive interval",
        ),
        row=1,
        col=2,
    )
    _ = fig.add_trace(
        go.Scatter(
            x=means,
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
        title="A small average IC sits inside a daily series that swings across zero",
        height=560,
        width=1150,
        margin={"l": 60, "r": 200},
        legend={"orientation": "h", "y": -0.18},
    )
    fig.update_yaxes(title_text="Daily Spearman IC", row=1, col=1)
    fig.update_xaxes(
        title_text=f"Validation session; mean rolls over {IC_ROLLING_WINDOW} sessions",
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Mean daily Spearman IC, 95% intervals", row=1, col=2)
    show_plotly_with_alt(
        fig,
        "Two panels. On the left, the daily rank correlation of the leading feature "
        "against time, a dense band swinging across the full range from minus one to "
        "one, with a rolling mean drawn over it that stays close to zero and wanders "
        "only slightly either side. On the right, the mean rank correlation of each "
        "leading column with three intervals drawn around it - naive, Newey-West and "
        "block-bootstrap. The three are close to the same width for every column, and "
        "each interval reaches across zero or ends very near it.",
    )

# %% [markdown]
# <a id="did-the-folds-agree-or-was-it-one-window"></a>
#
# ### 各折一致，还是只有一个窗口在起作用？
#
# 八年的平均值可能来自八年持续但较弱的效应，也可能来自某一年出现的强效应；只有后一种情况值得警惕。因此会在每折自身的验证区间内重新计算同一均值，并比较各折结果。
#
# 汇总值是特征在多少比例的折中指向其整体方向一致，而不是有多少比例的折均值为正。若某列始终以相反顺序为货币对排序，它与正向排序一样可以交易；若按正值频率打分，就会从定义上排除稳定的反向排序。

# %%
fold_stats = {}
for feature, full_stats in ic_results.items():
    fold_means = []
    for fold in sorted(ic_timeseries[feature]["fold"].unique().to_list()):
        fold_values = (
            ic_timeseries[feature].filter(pl.col("fold") == fold).sort(DATE_COL)["ic"].to_numpy()
        )
        if len(fold_values) >= MIN_FOLD_DAYS:
            fold_means.append(float(np.mean(fold_values)))
    if not fold_means:
        continue
    direction = 1 if full_stats["mean_ic"] >= 0 else -1
    sign_consistency = sum((value * direction) > 0 for value in fold_means) / len(fold_means)
    fold_stats[feature] = {
        "n_folds": len(fold_means),
        "direction": "positive" if direction > 0 else "negative",
        "sign_consistency": sign_consistency,
        "worst_fold_ic": min(fold_means),
        "best_fold_ic": max(fold_means),
        "median_fold_ic": float(np.median(fold_means)),
        "fold_ics": fold_means,
    }

print(f"Fold-by-fold summary built for {len(fold_stats)} columns")

# %% [markdown]
# 下方每行列出各折自身的均值、这些均值的中位数，以及最偏离特征整体方向的那一折。横向阅读可以区分证据在各折重复出现的特征列与证据仅来自单一窗口的特征列。标记的是最差折，而非数值最低的折，因为对于反向排序的特征，最低折反而是它表现最好的一折。


# %%
def signed_direction(feature: str) -> int:
    """若特征的整体 IC 为正则返回 +1，为负则返回 -1。"""
    return 1 if fold_stats[feature]["direction"] == "positive" else -1


# %%
stability_features = [name for name in reversed(leaders) if name in fold_stats]
fig = go.Figure()
_ = fig.add_trace(
    go.Scatter(
        x=[value for name in stability_features for value in fold_stats[name]["fold_ics"]],
        y=[name for name in stability_features for _ in fold_stats[name]["fold_ics"]],
        mode="markers",
        marker={"color": COLORS["neutral"], "size": 8, "opacity": 0.6},
        name="Fold mean",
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
        x=[
            min(fold_stats[name]["fold_ics"], key=lambda value: value * signed_direction(name))
            for name in stability_features
        ],
        y=stability_features,
        mode="markers",
        marker={
            "color": COLORS["negative"],
            "size": 12,
            "symbol": "x-thin",
            "line": {"width": 2, "color": COLORS["negative"]},
        },
        name="Fold furthest against the feature's own direction",
    )
)
_ = fig.add_vline(x=0, line={"color": COLORS["neutral"], "width": 0.8, "dash": "dash"})
fig.update_layout(
    title="Folds disagree on the sign of most leading features",
    xaxis_title="Mean daily Spearman IC within the fold",
    height=520,
    width=1000,
    margin={"l": 200},
    legend={"orientation": "h", "y": -0.16},
)
show_plotly_with_alt(
    fig,
    "One row per leading feature, with a point for each fold's mean rank correlation, a "
    "diamond at the median fold and a cross on the fold furthest against the feature's "
    "own direction. Every row has points on both sides of the zero rule, and on most "
    "rows the spread across folds is several times the distance of the median from "
    "zero.",
)

# %% [markdown]
# <a id="4-what-was-searched-and-what-that-costs"></a>
#
# ## 4. 搜索了什么，需要付出什么代价
#
# 对一个实际上不被任何特征预测的标签，同时检验六十余列并使用常见的 5% 显著性水平，仍会有约 3 列被判为显著，因为 5% 水平的含义正是如此。p 值必须结合产生它的检验集合才有解释，因此先声明检验集合，再对其整体进行校正。
#
# 此处没有任何特征是在看到一致性得分之后才挑选的。价格特征来自 `setup.yaml` 的窗口登记表，所有历史回看窗口都在特征构建前确定。模型特征来自 `04_model_based_features` 拟合的三个估计器——对每个货币对价格使用局部线性趋势滤波器、对美元使用双状态模型，以及对每个货币对预测收益——每个估计器都提供其拟合本身产生的特征量。
#
# **Benjamini-Hochberg** 是此处的校正方法。它不要求每个 p 值都低于一个严苛得多的阈值，而是对 p 值排序，找出能够判为发现的最大集合，同时将其中预计为假阳性的比例控制在 5%。校正前后及使用朴素区间时的数量会分别报告，让读者看到每项校正带来的代价。

# %%
searched_set = {
    "columns the feature stages generated": len(all_feature_cols),
    "of those, filled in and moving enough to test": sum(correctness.values()),
    "of those, able to rank the pairs and scored": len(ic_results),
    "label horizons the case study declares": len(LABEL_HORIZONS),
}
for description, count in searched_set.items():
    print(f"{description}: {count}")

# %%
feature_names = list(ic_results)
hac_p_values = [
    value if np.isfinite(value := ic_results[feature]["p_value"]) else 1.0
    for feature in feature_names
]
fdr_result = benjamini_hochberg_fdr(hac_p_values, alpha=0.05, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feature_names,
        "source": [
            "model_based" if feature in temporal_cols else "financial" for feature in feature_names
        ],
        "ic_mean": [ic_results[feature]["mean_ic"] for feature in feature_names],
        "naive_t": [ic_results[feature]["naive_t_stat"] for feature in feature_names],
        "hac_se": [ic_results[feature]["hac_se"] for feature in feature_names],
        "hac_t": [ic_results[feature]["t_stat"] for feature in feature_names],
        "hac_p": hac_p_values,
        "fdr_p": list(fdr_result["adjusted_p_values"]),
        "fdr_sig": list(fdr_result["rejected"]),
    },
    # 该阈值为预先声明的常数，因此缩减运行中即使没有可计算的 IC，也能生成一个
    # 供下方布尔筛选使用的表，而不会得到全为空值的表。
    schema={
        "feature": pl.String,
        "source": pl.String,
        "ic_mean": pl.Float64,
        "naive_t": pl.Float64,
        "hac_se": pl.Float64,
        "hac_t": pl.Float64,
        "hac_p": pl.Float64,
        "fdr_p": pl.Float64,
        "fdr_sig": pl.Boolean,
    },
).sort(pl.col("ic_mean").abs(), descending=True)

n_naive = sum(abs(ic_results[feature]["naive_t_stat"]) > 1.96 for feature in feature_names)
n_hac = sum(hac_p < 0.05 for hac_p in hac_p_values)
n_fdr = int(fdr_result["n_rejected"])
print(f"Columns clearing 5% treating each session as independent: {n_naive}")
print(f"Columns clearing 5% once Newey-West rescales the interval: {n_hac}")
print(f"Columns clearing 5% after Benjamini-Hochberg over the set: {n_fdr}")

leading_row = eval_summary.row(0, named=True) if len(eval_summary) else None
if leading_row:
    print(
        f"Largest agreement in absolute terms: {leading_row['feature']}, "
        f"mean {leading_row['ic_mean']:+.4f} per session, "
        f"Newey-West t {leading_row['hac_t']:+.2f}"
    )

# %% [markdown] tags=["results"]
# 特征阶段生成的 63 列中，59 列有值且变化足以进入检验，其中 54 列可以对货币对排序；因此最终在 8 个折上评估了 54 列。Newey-West 调整区间后，只有 1 列达到 5% 显著性水平；对整个集合进行 Benjamini-Hochberg 校正后，没有一列通过。绝对值最大的一致性来自 accel_63_126，每个交易周期的均值为 -0.0178，Newey-West t 值为 -1.85——它对货币对的排序方向较弱地相反，且与零无法区分。

# %%
top_n = min(20, len(eval_summary))
top = eval_summary.head(top_n).sort("ic_mean")

fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Ranked mean IC, split by the false-discovery decision",
        "Newey-West leaves most t-statistics near naive estimates",
    ),
    horizontal_spacing=0.18,
)
for cleared, color, name in (
    (True, COLORS["blue"], "Cleared BH-FDR"),
    (False, COLORS["amber"], "Did not clear"),
):
    arm = top.filter(pl.col("fdr_sig") == cleared)
    _ = fig.add_trace(
        go.Bar(
            x=arm["ic_mean"],
            y=arm["feature"],
            orientation="h",
            marker_color=color,
            text=[f"{value:+.3f}" for value in arm["ic_mean"]],
            textposition="inside",
            name=name,
        ),
        row=1,
        col=1,
    )

# %% [markdown]
# 配套面板比较朴素推断和 Newey-West 推断。靠近对角线的点表示序列相关性调整很小；偏离对角线则显示调整对显著性筛查的影响。

# %%
fig.add_trace(
    go.Scatter(
        x=eval_summary["naive_t"],
        y=eval_summary["hac_t"],
        mode="markers",
        marker={"color": COLORS["blue"], "size": 7, "opacity": 0.75},
        text=eval_summary["feature"],
        showlegend=False,
    ),
    row=1,
    col=2,
)
finite_t = [
    abs(float(value))
    for column in ("naive_t", "hac_t")
    for value in eval_summary[column]
    if np.isfinite(value)
]
if finite_t:
    t_limit = max(finite_t) * 1.05
    fig.add_trace(
        go.Scatter(
            x=[-t_limit, t_limit],
            y=[-t_limit, t_limit],
            mode="lines",
            line={"color": COLORS["neutral"], "dash": "dash"},
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_layout(
    title="No candidate column clears the false-discovery adjustment",
    height=620,
    width=1100,
    margin={"l": 180},
    barmode="relative",
    legend={"orientation": "h", "y": -0.16},
)
fig.update_xaxes(title_text="Mean daily Spearman IC", row=1, col=1)
fig.update_xaxes(title_text="Naive t-statistic", row=1, col=2)
fig.update_yaxes(title_text="Newey-West t-statistic", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels. On the left, horizontal bars of mean rank correlation for the candidate "
    "columns, ranked from the most positive at the top through zero to the most negative "
    "at the bottom, each labelled with its value and all drawn in the single colour the "
    "legend gives to columns that did not clear the false-discovery adjustment. On the "
    "right, the Newey-West t-statistic against the naive one, with the points lying "
    "along the diagonal, so correcting for overlap moves the t-statistics very little.",
)

# %% [markdown]
# <a id="the-same-columns-against-the-longer-labels"></a>
#
# ### 使用较长预测期标签检验相同特征列
#
# 上方所有结果都针对下一交易周期收益。本案例还声明了一周和一个月期前向收益标签；特征能保持信息量多久，决定了根据该特征建立的仓位可以持有多久。若特征只与明日排序一致，而之后不再一致，它支持的策略就只能每日再平衡，并每天支付点差。
#
# 每个标签都会按自身预测期在留出集之前留出间隙，因此一个月期标签的评估区间略短于单日期标签。第二个面板还将均值除以它在各折之间的变化幅度；这样可以区分跨折重复出现的小幅一致性与仅在一个窗口中出现的较大一致性。


# %%
def build_horizon_panel(label_name: str) -> pl.DataFrame:
    """将验证行与一个已声明标签连接，并留出该标签自身的末端间隙。"""
    label_frame = pl.read_parquet(CASE_DIR / "labels" / f"{label_name}.parquet")
    panel = (
        validation_rows(fold_windows(LABEL_BUFFERS[label_name]))
        .join(financial, on=JOIN_COLS, how="inner")
        .join(label_frame, on=JOIN_COLS, how="inner")
        .sort([DATE_COL, "symbol"])
    )
    if MAX_SYMBOLS > 0:
        panel = panel.filter(pl.col("symbol").is_in(selected_symbols))
    return panel


# %%
horizon_rows = []
for label_name, horizon in sorted(LABEL_HORIZONS.items(), key=lambda item: item[1]):
    panel = build_horizon_panel(label_name)
    assert panel[DATE_COL].max() < HOLDOUT_START, f"{label_name} panel reaches the holdout"
    for feature in leaders:
        series = compute_cross_sectional_ic(
            panel, feature=feature, return_col=label_name, min_periods=MIN_PERIODS
        )
        if len(series) < 20:
            continue
        fold_means = [
            float(part["ic"].mean())
            for part in series.partition_by("fold")
            if len(part) >= MIN_FOLD_DAYS
        ]
        dispersion = float(np.std(fold_means, ddof=1)) if len(fold_means) > 1 else np.nan
        horizon_rows.append(
            {
                "feature": feature,
                "horizon": horizon,
                "ic_mean": float(series["ic"].mean()),
                "icir": float(np.mean(fold_means)) / dispersion if dispersion else np.nan,
            }
        )

horizon_ic = pl.DataFrame(horizon_rows)
print(f"Horizon profile computed for {len(horizon_rows)} feature-horizon pairs")

# %%
fig = make_subplots(
    rows=1,
    cols=2,
    subplot_titles=(
        "Mean IC by forward horizon",
        "Fold-level information ratio by forward horizon",
    ),
    horizontal_spacing=0.12,
)
shown_direction = set()
for feature in leaders if horizon_rows else []:
    profile = horizon_ic.filter(pl.col("feature") == feature).sort("horizon")
    if not len(profile):
        continue
    positive = float(profile["ic_mean"][0]) > 0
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
    title="The leading columns agree more with the longer horizons than the next day",
    height=520,
    width=1100,
    legend={"orientation": "h", "y": -0.22},
)
horizon_ticks = sorted(LABEL_HORIZONS.values())
for column_index in (1, 2):
    fig.update_xaxes(
        title_text="Forward horizon (sessions)",
        tickmode="array",
        tickvals=horizon_ticks,
        row=1,
        col=column_index,
    )
fig.update_yaxes(title_text="Mean Spearman IC", row=1, col=1)
fig.update_yaxes(title_text="Mean fold IC / dispersion across folds", row=1, col=2)
show_plotly_with_alt(
    fig,
    "Two panels against forward horizon, at one, five and twenty-one sessions, with one "
    "line per leading column coloured by the sign it takes at the primary horizon. On "
    "the left, mean rank correlation: the lines fan out from a tight cluster near zero "
    "at one session, the positive group rising and part of the negative group falling "
    "further, so agreement with the label is larger at the longer horizons. On the "
    "right, the same columns as a fold-level information ratio, where the lines are much "
    "flatter across horizons and stay on the side of zero they started.",
)

# %% [markdown]
# <a id="5-is-the-relationship-the-shape-a-ranking-strategy-needs"></a>
#
# ## 5. 这种关系是否符合排序策略所需的形状？
#
# 秩相关只是一个数值，会隐藏其背后的形状。特征列与明日排序一致，可能是因为头部几个货币对表现较好、其余都是噪声，也可能是因为关系在中间位置发生反转；这两种情况的平均值看起来都一样。一个做多最高分组、做空最低分组的策略，需要平均收益随着分组上升，而不只是两端有差异。
#
# 因此，每个交易周期都会按特征列为货币对排序，并分成五组；然后计算该周期内每组所对应后续收益的平均值。最后再对交易周期取平均，使每个交易周期权重相同。这对应于每个交易周期再平衡的投资组合收益，也是上方秩相关使用的统计单位，因此二者具有可比性，而非仅仅放在一起展示。
#
# 分组边界在**每个交易周期内**确定，只依据该周期的 20 个数值。人们很自然会想在全样本上一次性确定边界，这一点值得明确指出，因为这种做法会在毫无异常迹象的情况下失效：基于全样本水平确定的分组边界受其他所有交易周期影响，因此在平静的一周里，每个货币对都可能落入较低分组。这样得到的剖面描述的是市场何时波动，而不是哪些货币对排名更高。
#
# 某交易周期只有满足与相关性计算相同的两项条件，才会进入剖面：有足够多的货币对同时具备特征值和收益值，值得进行排序；并且该特征列有足够多的此类交易周期可用于取平均。若两项分析使用不同的数据集合，特征得分和形状就会描述不同的周。
#
# 分组编号与组内平均收益之间的秩相关，概括了剖面接近阶梯形的程度。每个通过前置筛查的特征列都会计算该值，并记录到其决策对应的登记表；下方图表只绘制平均一致性最大的少数列。分组形状得分不参与分流规则，因为不呈阶梯形的特征列可能需要采用不同的建模方式，而非将其删除。

# %%
monotonicity_scores = {}
quantile_spreads = {}
for feature in eval_summary["feature"].to_list():
    profile = quantile_profile(
        eval_panel,
        feature,
        LABEL_COL,
        date_col=DATE_COL,
        n_quantiles=N_QUANTILES,
        min_cross_section=MIN_PERIODS,
    )
    if profile is None or profile.periods_used < MIN_SESSIONS:
        continue
    quantile_spreads[feature] = profile.means
    monotonicity_scores[feature] = profile.monotonicity

features_to_show = list(quantile_spreads)[:N_SHAPE_PANELS]
print(
    f"Bucket profile built for {len(quantile_spreads)} of the {len(eval_summary)} scored "
    f"columns; the {len(features_to_show)} with the largest average agreement are drawn:"
)
if features_to_show:
    shape_table = pl.DataFrame(
        {
            "feature": features_to_show,
            "family": [families[name] for name in features_to_show],
            "staircase_score": [monotonicity_scores[name] for name in features_to_show],
        }
    ).sort("feature")
    with pl.Config(tbl_rows=shape_table.height):
        display(shape_table)

# %%
if quantile_spreads:
    figure_rows = (len(features_to_show) + 2) // 3
    fig = make_subplots(rows=figure_rows, cols=3, subplot_titles=features_to_show)
    quantile_colors = [
        COLORS["negative"],
        COLORS["copper"],
        COLORS["neutral"],
        COLORS["amber"],
        COLORS["positive"],
    ]
    for index, feature in enumerate(features_to_show):
        row, column = divmod(index, 3)
        fig.add_trace(
            go.Bar(
                x=[f"Q{quantile + 1}" for quantile in range(N_QUANTILES)],
                y=quantile_spreads[feature],
                marker_color=quantile_colors,
                showlegend=False,
            ),
            row=row + 1,
            col=column + 1,
        )
    fig.update_layout(
        title="Bucketing within the session shows monotone and non-monotone shapes alike",
        height=280 * figure_rows,
        width=1000,
    )
    # 共用同一纵轴范围，避免较弱的剖面被重新缩放后看起来像较强的剖面。
    span = max(abs(value) for feature in features_to_show for value in quantile_spreads[feature])
    fig.update_yaxes(range=[-1.1 * span, 1.1 * span], tickformat=".0e")
    for row in range(1, figure_rows + 1):
        fig.update_yaxes(title_text="Mean next-day return", row=row, col=1)
    show_plotly_with_alt(
        fig,
        "A small-multiple grid, one panel per leading column, each showing the mean "
        "next-day return of the five within-session buckets from the lowest to the "
        "highest value of that column. All panels share one vertical range. Some rise "
        "or fall monotonically across the buckets, and others turn in the middle or put "
        "their extreme in an interior bucket, so a similar mean correlation is produced "
        "by quite different shapes.",
    )

# %% [markdown]
# <a id="6-how-much-of-this-is-the-same-evidence-counted-twice"></a>
#
# ## 6. 其中有多少是对同一证据的重复计数？
#
# 上方的特征族表显示，有几种思路分别在四、五个历史回看窗口上测量。两列特征可能对货币对给出几乎相同的排序，使模型同时拥有它们也不会获得额外信息；第 4 部分的多重检验校正已经将它们作为两个独立问题进行了检验。
#
# 这里测量的是验证期样本中每一对特征列之间的秩相关，而非使用所有验证期交易周期。对于这种粗粒度排序，抽取部分交易周期就已足够。相关系数超过阈值的列对会按相关性排序展示；当列名达到五十余个时，完整矩阵难以阅读，这种方式仍然清楚。
#
# 若某些列对形成关联，它们会按传递关系构成一个组：如果 A 与 B 一致、B 与 C 一致，即使没有直接比较 A 和 C，三者也会被视为同一证据。每组选择一列代表，优先选择各折一致性中位数最大者；若并列，则选择跨折最稳定的一列。代表某个组并不会自动提升该列——它仍须在下方通过自身检验，代表未通过的组也没有贡献。
#
# 查看分组表时，要注意是否有一个组吞并矩阵中的大多数列。在单一阈值下按传递关系分组会产生链式效应：某列仅略高于阈值而与相邻列关联，相邻列又仅略高于阈值而与下一列关联，最终它会与几乎毫无共同点的列落入同一组。`weakest_link` 列表示这一效应有多严重：它是维持组内关联的最小相关系数；若组包含大部分列，且该值就在阈值附近，则该组是链式效应造成的假象，而非这些列可以互换的证据。因此此处仅报告分组，不用它删除任何列。

# %%
sample_step = max(1, n_dates // 200)
sample_dates = eval_panel[DATE_COL].unique().sort().to_list()[::sample_step]
correlation_data = eval_panel.filter(pl.col(DATE_COL).is_in(sample_dates)).select(
    evaluable_features
)
correlation_matrix = correlation_data.to_pandas().corr(method="spearman")

high_correlation_pairs = []
for left_index in range(len(correlation_matrix)):
    for right_index in range(left_index + 1, len(correlation_matrix)):
        correlation = float(correlation_matrix.iloc[left_index, right_index])
        if np.isfinite(correlation) and abs(correlation) > REDUNDANCY_CUT:
            high_correlation_pairs.append(
                {
                    "left": str(correlation_matrix.columns[left_index]),
                    "right": str(correlation_matrix.columns[right_index]),
                    "correlation": correlation,
                }
            )

high_correlation_pairs.sort(key=lambda row: abs(row["correlation"]), reverse=True)
print(
    f"{len(high_correlation_pairs)} column pairs agree above "
    f"{REDUNDANCY_CUT:.2f} in absolute rank correlation, out of "
    f"{len(evaluable_features) * (len(evaluable_features) - 1) // 2} pairs compared"
)

# %% [markdown]
# <a id="which-column-stands-for-its-group"></a>
#
# ### 哪一列代表其所在的组
#
# 先根据上方的特征列对将其合并为组，再为每组选择一列。没有折汇总结果的列——即在计算各折结果前就被筛除的列——无法按该标准进行比较，因此会在本组内排在最后，而不会从组中删除。


# %%
def cluster_key(feature: str) -> tuple[float, float]:
    """组内排序：先看各折一致性中位数，再看跨折稳定性。"""
    stats = fold_stats.get(feature)
    if not stats:
        return (-1.0, 0.0)
    return (abs(stats["median_fold_ic"]), -float(np.std(stats["fold_ics"], ddof=0)))


# %%
component_of: dict[str, str] = {feature: feature for feature in evaluable_features}


def root(feature: str) -> str:
    """沿关联关系传递追踪，返回该列当前所属组的标签。"""
    while component_of[feature] != feature:
        component_of[feature] = component_of[component_of[feature]]
        feature = component_of[feature]
    return feature


for pair in high_correlation_pairs:
    left_root, right_root = root(pair["left"]), root(pair["right"])
    if left_root != right_root:
        component_of[left_root] = right_root

clusters: dict[str, list[str]] = {}
for feature in evaluable_features:
    clusters.setdefault(root(feature), []).append(feature)

representative = {}
for members in clusters.values():
    chosen = max(members, key=cluster_key)
    for member in members:
        representative[member] = chosen

redundant_clusters = {name: members for name, members in clusters.items() if len(members) > 1}
print(
    f"{len(evaluable_features)} scored columns collapse to {len(clusters)} groups, of "
    f"which {len(redundant_clusters)} hold more than one column"
)
group_rows = [
    {
        "stands_for": representative[members[0]],
        "columns_in_group": len(members),
        "median_fold_ic": fold_stats[representative[members[0]]]["median_fold_ic"],
        "fold_spread": float(np.std(fold_stats[representative[members[0]]]["fold_ics"], ddof=0)),
        "weakest_link": min(
            (
                abs(pair["correlation"])
                for pair in high_correlation_pairs
                if representative[pair["left"]] == representative[members[0]]
            ),
            default=float("nan"),
        ),
    }
    for members in redundant_clusters.values()
    if representative[members[0]] in fold_stats
]
if group_rows:
    group_table = pl.DataFrame(group_rows).sort("columns_in_group", descending=True)
    with pl.Config(tbl_rows=group_table.height):
        display(group_table)


# %%
def pair_label(pair: dict) -> str:
    """命名列对中的两个成员，并标记其中代表其所在组的成员。"""
    return " / ".join(
        f"{member}*" if representative[member] == member else member
        for member in (pair["left"], pair["right"])
    )


# %%
if high_correlation_pairs:
    correlation_plot = pl.DataFrame(
        [
            {"pair": pair_label(pair), "correlation": pair["correlation"]}
            for pair in high_correlation_pairs[:20]
        ]
    ).sort("correlation")
    fig = go.Figure(
        go.Bar(
            x=correlation_plot["correlation"],
            y=correlation_plot["pair"],
            orientation="h",
            marker_color=[
                COLORS["blue"] if value > 0 else COLORS["copper"]
                for value in correlation_plot["correlation"]
            ],
            text=[f"{value:+.2f}" for value in correlation_plot["correlation"]],
            textposition="inside",
        )
    )
    fig.update_layout(
        title="Many engineered features carry nearly identical rank information",
        xaxis_title=(
            "Rank correlation on sampled validation sessions; "
            "* marks the column standing for its group"
        ),
        height=650,
        width=1000,
        margin={"l": 320},
    )
    show_plotly_with_alt(
        fig,
        "Horizontal bars of absolute rank correlation for the most correlated pairs of "
        "feature columns, each row labelling the two columns and marking with an "
        "asterisk the one standing for its group. Every bar reaches past 0.95 and the "
        "longest reach 1.00, so these pairs order the cross-section almost "
        "identically.",
    )

# %% [markdown]
# <a id="7-one-decision-per-column"></a>
#
# ## 7. 每列一项决策
#
# 本阶段的输出不是候选清单，而是对每列作出的决策及其证据，分为书中提出的三类。
#
# - `PROCEED`：值得带入多变量分析。这不是模型选择决策，也不表示该列最终会进入训练出的模型。
# - `REVISE`：此项检验没有发现可用结果，而且检验范围有限。描述市场整体而非货币对的列会归入此类；只有与其他列共同出现时才显效的特征也会归入此类，因为逐列检验的秩相关无法发现这两种情况。
# - `STOP`：该列未通过第 2 部分的一项筛查。没有对它进行测量，因为测量结果不具备解释意义。
#
# 有两种路径会得出 `PROCEED`，登记表会记录每列采用的是哪一种。第一种是确认路径：该列通过了针对已声明搜索集合的假发现校正。第二种是探索路径，而非确认路径，具体对应书中第 7.4 节：当某列在大多数折中方向一致，且效应量高于设定下限时就予以提升。采用这一路径，是为了避免 20 个货币对组成的横截面几乎没有特征能通过多重检验调整，导致下一阶段无内容可建模。以此路径提升的列并未经过任何结果确认；登记表的 `note` 列可帮助读者区分这两种路径。

# %%
fdr_significant = set(eval_summary.filter(pl.col("fdr_sig"))["feature"].to_list())
triage = {}
for feature in all_feature_cols:
    if not correctness[feature]:
        triage[feature] = ("STOP", "correctness_fail")
    elif feature in date_level_features:
        triage[feature] = ("REVISE", "date_level_conditioner")
    elif feature not in ic_results:
        triage[feature] = ("REVISE", "insufficient_validation_data")
    elif feature in fdr_significant:
        triage[feature] = ("PROCEED", "fdr_significant")
    elif (
        fold_stats.get(feature, {}).get("sign_consistency", 0) >= STABILITY_THRESHOLD
        and abs(ic_results[feature]["mean_ic"]) >= IC_THRESHOLD
    ):
        triage[feature] = ("PROCEED", "stable_and_above_threshold")
    else:
        triage[feature] = ("REVISE", "weak_standalone_association")

# %% [markdown]
# <a id="write-the-ledger"></a>
#
# ### 写入登记表
#
# 登记表会保留作出决策所依据的全部数值，而不只保留决策本身：平均一致性及其 Newey-West t 统计量、校正后 p 值、特征列的排序方向及其在多少折中保持该方向、形状得分，以及第 2 部分的两项筛查结果。若读者不同意当前规则，可以直接基于同一文件推导另一套规则，无须重新运行。

# %%
ledger_rows = []
for feature in all_feature_cols:
    decision, note = triage[feature]
    summary_match = eval_summary.filter(pl.col("feature") == feature)
    ledger_rows.append(
        {
            "feature": feature,
            "family": families[feature],
            "source": "model_based" if feature in temporal_cols else "financial",
            "ic_mean": ic_results.get(feature, {}).get("mean_ic"),
            "hac_t": ic_results.get(feature, {}).get("t_stat"),
            "hac_p": ic_results.get(feature, {}).get("p_value"),
            "fdr_p": summary_match["fdr_p"][0] if len(summary_match) else None,
            "fdr_sig": bool(summary_match["fdr_sig"][0]) if len(summary_match) else False,
            "fold_direction": fold_stats.get(feature, {}).get("direction"),
            "sign_consistency": fold_stats.get(feature, {}).get("sign_consistency"),
            "worst_fold_ic": fold_stats.get(feature, {}).get("worst_fold_ic"),
            "monotonicity": monotonicity_scores.get(feature),
            "coverage": coverage[feature],
            "staleness": staleness[feature],
            "decision": decision,
            "note": note,
        }
    )

triage_ledger = pl.DataFrame(ledger_rows).sort(["decision", "feature"])
triage_ledger.write_parquet(EVAL_DIR / "triage_ledger.parquet")

print(f"Wrote evaluation/triage_ledger.parquet: one row for each of {len(triage_ledger)} columns")
decision_table = (
    triage_ledger.group_by(["decision", "note"])
    .agg(pl.len().alias("columns"))
    .sort(["decision", "note"])
)
with pl.Config(tbl_rows=decision_table.height):
    display(decision_table)

# %% [markdown] tags=["results"]
# 63 列中有 27 列被标记为 PROCEED，32 列为 REVISE，4 列为 STOP。27 个 PROCEED 全部来自探索路径，因此本案例没有任何特征因已确认的关联而晋级；下一阶段拿到的是候选特征，而非研究发现。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 逐列检验回答的是某个特征本身是否包含与标签相关的信息。它不回答基于多列训练的模型是否能交易；这两个问题经常得出不同答案，因此本书的每个案例都要单独回答第二个问题。
#
# 对读者自身数据同样适用的是步骤的执行顺序，以及每一步安排在此处的原因。
#
# 1. 在测量前封住留出集之前的间隙，并按标签预测期设置间隙，避免任何诊断提前读取最终测量本该首次读取的价格。
# 2. 先剔除大多为空或大多保持不变的特征列。它们容易识别，而且会产生看起来与其他 p 值完全相同的结果。
# 3. 在每个决策时点分别计算一致性，再对序列取平均。用能够容许相邻交易周期相似的估计方法为均值构造区间，而不是假设交易周期彼此独立。
# 4. 相信总体均值前，先检查各折是否一致；一致性方向要与特征列自身的整体方向比较，避免仅因为是反向排序而否定它。
# 5. 先声明要搜索的集合，再查看其中的 p 值，并对整个已声明集合进行校正。
# 6. 为每列记录一项决策及其证据，而非只给出候选清单。清单会丢掉理由，而下一阶段需要这些理由。
#
# 结果有三项局限。秩相关只能识别方向始终一致的关系，因此与另一列交互后才有效、或仅在超过某个阈值后才有效的特征在此不可见，会归入 `REVISE` 而非 `STOP`。探索路径依据稳定性和效应大小提升特征，而非显著性；经该路径获得 `PROCEED` 的列只是候选，而非研究发现。对于 20 个货币对，每个交易周期的一致性只根据 20 个观测估计，因此日度序列天然有噪声，需要使用完整样本跨度才能得出结论——这也是此处必须查看逐折表现的原因。
#
# **下一步**：`06_linear.py` 会拟合首批同时读取多列特征的模型。它会读取同一个特征矩阵，而非这里记录的决策：登记表说明逐列检验发现了什么，但不会限制模型可使用哪些特征。
