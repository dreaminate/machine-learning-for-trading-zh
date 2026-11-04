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
# <a id="drift-monitoring-on-real-case-study-artifacts"></a>
#
# # 基于真实案例研究产物的漂移监控
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中位置**：第 26 章第 26.2–26.3 节
# **前置条件**：第 25 章的部署验证和基本性能指标。
#
# **学习目标**：
# - 使用总体稳定性指数和双样本 Kolmogorov-Smirnov 检验，衡量模型上线后特征分布发生了多大变化。
# - 在计算任何漂移统计量前先验证输入特征面板，以区分数据源故障与真实的市场变化。
# - 在滚动窗口内重新计算预测值与已实现收益之间的秩相关，跟踪实盘模型的预测是否仍有信息价值。
# - 将这些测量结果汇总到一张仪表板中，供交易团队在决定是否调查、降低敞口或重新训练之前查看。

# %%
"""基于真实案例研究产物的漂移监控：监控真实留出窗口中的分布漂移和性能漂移。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `CASE_STUDY_ID` 指定要监控已部署模型的案例研究。
#
# `LABEL` 是模型要预测的收益。若不设置，就从注册表中读取有磁盘留出集预测数据的标签；若有多个符合条件，则优先使用案例研究配置的主标签。这里从注册表读取而不手动填写，是因为本例只允许使用留出集预测数据，而案例研究重建后，哪些标签具备留出集会发生变化。验证集预测数据覆盖的是模型被选中的那些交易时段；若用其进行监控，测量的就是模型被选来拟合的窗口，却把结果称为漂移。
#
# 若手动设定标签，该标签就必须存在；否则 Notebook 会停止，而不会监控另一个不同的收益周期。
#
# `REFERENCE_START` 是所有指标进行比较时所依据分布的起点。若不设置，就根据案例研究自身的折叠结构推导，而不是手动填写。若在此填写日期，就等于声称该日期是某个折叠边界；案例研究重建后，折叠边界会移动，同一个固定日期可能会静默落到新的结构中的其他位置，而 Notebook 仍会报告存在一个参考窗口。若要手动固定起点，可将其设为日期字符串。
#
# `LOOKBACK_DAYS` 是基准窗口和当前窗口的宽度，以交易时段计。63 个交易时段约为一个季度，足以让滚动信息系数具有参考意义，也短到能够在一个监控周期内发现变化。
#
# `PSI_WATCH` 和 `PSI_ALERT` 是总体稳定性阈值。这两个常用阈值属于约定，而非估计结果：总体稳定性指数在原假设下没有分布，因此其阈值都不是显著性水平。它们按分布变化幅度对特征排序，并指出应从哪里开始调查。
#
# `KS_WATCH_PVALUE` 是显著性水平，而 Kolmogorov-Smirnov 检验确实有原假设。面对数万条日度观测时，它可能会因过小、尚不足以采取行动的差异而拒绝原假设，因此应将其与稳定性指数一起查看，而不是用它替代稳定性指数。`PSI_KS_FLOOR` 用于结合解读这两项指标：只有当稳定性指数也偏离零时，K-S 检验拒绝原假设才会将特征提升为关注项。若不设下限，在如此大的样本量下，检验的灵敏度会导致几乎每个监控周期中的所有特征都进入关注状态；总是触发告警的监控器最终不会有人查看。
#
# `IC_WATCH_DROP` 等参数表示相对于上线基准的信息系数和命中率绝对下降幅度，以及均方误差的相对增幅。前两项使用绝对变化，因为系数接近零时相对变化没有意义；第三项使用相对变化，因为平方误差没有自然尺度。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
LABEL = None
REFERENCE_START = None
LOOKBACK_DAYS = 63
PSI_WATCH = 0.10
PSI_ALERT = 0.25
KS_WATCH_PVALUE = 0.05
PSI_KS_FLOOR = 0.02
IC_WATCH_DROP = 0.005
IC_ALERT_DROP = 0.01
MSE_WATCH_INCREASE = 0.05
MSE_ALERT_INCREASE = 0.10
SEED = 42

# %%
import json
import sqlite3
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import seaborn as sns
import yaml
from ml4t.diagnostic.validation import DataFrameValidator
from scipy import stats

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir, get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="seaborn")

set_global_seeds(SEED)

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"
REGISTRY_PATH = CASE_DIR / "run_log" / "registry.db"

FEATURE_COLUMNS = [
    "past_ret_21d",
    "vol_21d",
    "rsi_14",
    "volume_ratio",
    "garch_cond_vol",
]

print("Drift Monitoring on Real Holdout Data")
print("=" * 60)


# %% [markdown]
# <a id="1-load-the-real-monitoring-boundary"></a>
#
# ## 1. 加载真实监控边界
#
# *留出集*是案例研究专门保留、在选择模型期间从不读取的一段历史数据。它是离线 Notebook 最接近实盘生产数据的部分：模型没有见过这段数据，因此模型在其中的行为可近似反映部署后的行为。窗口的起止时间和案例研究的主标签都来自其自身的
# `setup.yaml`，因此监控边界采用案例研究声明的边界，而不是由本 Notebook 强行指定。


# %%
def load_holdout_window(setup_path: Path) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    setup = yaml.safe_load(setup_path.read_text())
    evaluation = setup["evaluation"]
    return (
        pd.Timestamp(evaluation["holdout_start"]),
        pd.Timestamp(evaluation["holdout_end"]),
        str(setup["labels"]["primary"]),
    )


# %% [markdown]
# <a id="load-the-holdout-prediction-artifact"></a>
#
# ### 加载留出集预测产物
# 查找留出集模型运行对应的内容寻址预测哈希。


# %%
def load_holdout_prediction_hash(
    registry_path: Path, preferred: str, required: bool
) -> tuple[str, str, str]:
    """磁盘上留出集预测文件对应的标签、预测哈希和模型族。

    只有注册表记录为 ``split='holdout'`` 的预测集符合条件，而且必须已经写入 parquet 文件。

    当 *required* 为真时，*preferred* 是明确指定的标签，不能使用其他标签：监控与请求不同的收益周期，会生成一个回答无人提出的问题、却自以为正确的仪表板。当 *required* 为假时，*preferred* 来自案例研究配置，只表示偏好；因此，任何具有留出集预测文件的标签都可以接受，若配置的标签符合条件则优先使用。
    """
    query = """
        SELECT tr.label, ps.prediction_hash, tr.family
        FROM training_runs tr
        JOIN prediction_sets ps ON tr.training_hash = ps.training_hash
        WHERE ps.split = 'holdout' {label_filter}
        ORDER BY tr.label = ? DESC, tr.created_at DESC
    """
    pred_dir = registry_path.parent / "predictions"
    with sqlite3.connect(registry_path) as conn:
        rows = conn.execute(
            query.format(label_filter="AND tr.label = ?" if required else ""),
            (preferred, preferred) if required else (preferred,),
        ).fetchall()
    for label, pred_hash, family in rows:
        if (pred_dir / str(pred_hash) / "predictions.parquet").exists():
            return str(label), str(pred_hash), str(family)
    scope = f"for {preferred}" if required else "for any label"
    raise RuntimeError(
        f"{CASE_STUDY_ID} has no materialized holdout prediction set {scope}. Drift can "
        "only be measured against sessions the model was scored on out of sample, and "
        "this case study's holdout stage has not written one."
    )


# %%
holdout_start, holdout_end, configured_primary_label = load_holdout_window(SETUP_PATH)
monitored_label, holdout_run_hash, holdout_model_family = load_holdout_prediction_hash(
    REGISTRY_PATH, LABEL or configured_primary_label, required=LABEL is not None
)

_pred_check_path = CASE_DIR / "run_log" / "predictions" / holdout_run_hash / "predictions.parquet"
_pred_bounds = (
    pl.scan_parquet(_pred_check_path)
    .select(pl.min("timestamp").alias("start"), pl.max("timestamp").alias("end"))
    .collect()
    .row(0)
)
_pred_start, _pred_end = (pd.Timestamp(value) for value in _pred_bounds)
_label_bounds = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{monitored_label}.parquet")
    .filter(pl.col("timestamp").is_between(holdout_start.date(), holdout_end.date()))
    .select(pl.min("timestamp").alias("start"), pl.max("timestamp").alias("end"))
    .collect()
    .row(0)
)
_label_start, _label_end = (pd.Timestamp(value) for value in _label_bounds)
assert (_pred_start, _pred_end) == (_label_start, _label_end), (
    f"Holdout predictions cover {_pred_start.date()} to {_pred_end.date()}, "
    f"not all label-eligible sessions {_label_start.date()} to {_label_end.date()}"
)

print(f"Holdout window: {holdout_start.date()} to {holdout_end.date()}")
print(f"Holdout prediction run: {holdout_run_hash} ({holdout_model_family}, {monitored_label})")


# %% [markdown]
# <a id="2-validate-incoming-features-before-measuring-drift"></a>
#
# ## 2. 测量漂移前先验证输入特征
#
# 错误的连接或被空值填充的特征列看起来可能像漂移。先进行验证，避免监控将流水线故障误诊为市场变化。


# %%
def validate_feature_data(features_df: pl.DataFrame, required_columns: list[str]) -> None:
    validator = DataFrameValidator(features_df)
    validator.check_empty().check_min_rows(min_rows=100).require_columns(required_columns)
    validator.check_nulls(columns=required_columns, allow_nulls=False)
    print(f"Validated {len(features_df):,} rows across {len(required_columns)} monitored features.")


# %% [markdown]
# <a id="restrict-the-panel-to-the-sessions-the-model-was-evaluated-on"></a>
#
# ### 将面板限制在模型接受过评估的交易时段
#
# 滚动前推划分会将历史数据切分为多个折：每折使用截止点之前的交易时段拟合模型，再在紧接其后的交易时段（即该折的*验证窗口*）评分。只有这些窗口和留出集包含模型曾经生成样本外预测值的交易时段，因此漂移只能在这些时段上测量。文件中的其他所有时段都用于模型训练。
#
# `model_based.parquet` 每个股票日期对应一行。如果文件还包含 `fold` 列，同一个股票日期就会针对每个折各有一行，特征值由该折的变换生成；此时必须同时应用窗口和折的筛选条件。如果没有该列，只需按日期范围选择行。


# %%
def evaluation_spans() -> tuple[list[tuple[object, object]], tuple[object, object]]:
    """以日期范围表示的验证窗口和留出集。

    边界由 `generate_cv_splits` 推导；建模 Notebook 也使用该函数执行数据切分，而非在此手动填写。若将边界写成固定值，就等于对案例研究的折叠结构作出一个不会被重新检查的假设；案例研究折数变化后，每个边界都会移动。
    """
    timeline = (
        pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
        .select("timestamp")
        .unique()
        .collect()
    )
    splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")
    validation = [
        (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
        for split in splits
    ]
    return validation, (holdout_start.date(), holdout_end.date())


MODEL_BASED_PATH = CASE_DIR / "features" / "model_based.parquet"
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(MODEL_BASED_PATH).collect_schema().names()


# %%
def folds_by_coverage(path, windows: list[tuple]) -> list[object]:
    """按日期将每个评估窗口与覆盖该窗口的产物折配对。

    折 ID 是文件写入方选择的标签，并非数据本身的属性；不同工具可能会以相反顺序为相同的折编号。若将已存储的 ID 与新生成的 ID 连接，可能会把每个日期配到错误的拟合状态上却仍成功，因为两个 ID 都存在。按各折覆盖的日期排序后再配对，不受文件写入时采用何种编号约定的影响。
    """
    coverage = (
        pl.scan_parquet(path)
        .group_by("fold")
        .agg(pl.max("timestamp").alias("last_covered"))
        .collect()
        .sort("last_covered")
    )
    stored = coverage["fold"].to_list()
    if len(stored) != len(windows):
        raise ValueError(
            f"model_based.parquet carries {len(stored)} folds and this notebook derived "
            f"{len(windows)} evaluation windows. They cannot be paired by date, so the "
            "artifact does not describe the geometry this case study now declares; "
            "regenerate it against the current stage 04."
        )
    order = sorted(range(len(windows)), key=lambda i: windows[i])
    paired: list[object] = [None] * len(windows)
    for position, window_index in enumerate(order):
        paired[window_index] = stored[position]
    return paired


VALIDATION_SPANS, HOLDOUT_SPAN = evaluation_spans()
EVALUATION_SPANS = [*VALIDATION_SPANS, HOLDOUT_SPAN]
# 只有当产物包含折 ID 时，才解析折 ID。
EVALUATION_FOLDS = (
    folds_by_coverage(MODEL_BASED_PATH, EVALUATION_SPANS)
    if FOLD_KEYED_ARTIFACT
    else [None] * len(EVALUATION_SPANS)
)
# 按日期而非列表位置配对：列表哪一端代表最新窗口取决于编号约定，而日期本身不受约定影响。
LAST_VALIDATION_SPAN = max(VALIDATION_SPANS)
print(
    f"{len(VALIDATION_SPANS)} validation windows, "
    f"{min(VALIDATION_SPANS)[0]} to {LAST_VALIDATION_SPAN[1]}; holdout {HOLDOUT_SPAN[0]}"
)

reference_start = REFERENCE_START or str(LAST_VALIDATION_SPAN[0])
print(f"Reference window starts {reference_start} (latest validation window)")


# %%
def window_terms(clipped: list[tuple]) -> list[pl.Expr]:
    """为每个评估窗口生成一个谓词，随后用 OR 合并到单个筛选条件中。

    如果产物不含折列，窗口就只由日期范围定义。如果产物含有折列，同一窗口还会指定用于评估该日期范围的折及其拟合状态；这两个条件必须一起应用：每个折都为同一个股票日期保存各自的值，因此仅按日期范围筛选会为每个折都返回一行，却没有规则从中选择。
    """
    if FOLD_KEYED_ARTIFACT:
        return [
            (pl.col("fold") == fold) & pl.col("timestamp").is_between(start, end)
            for fold, start, end in clipped
        ]
    return [pl.col("timestamp").is_between(start, end) for _, start, end in clipped]


# %%
def load_temporal_panel(start_date: object, end_date: object, columns: list[str]) -> pl.DataFrame:
    """获取请求日期范围内、仅限已评估时段的模型特征。

    对所有窗口的并集执行一次筛选，而不是分别获取各窗口数据框再拼接。拼接会重复计入被两个窗口同时覆盖的日期，且会静默产生重复，因此下方的重复键断言只能事后发现问题。使用单个筛选条件，则可保证其用途明确：每个股票日期只解析为一行。
    """
    clipped = [
        (fold, max(start_date, span_start), min(end_date, span_end))
        for fold, (span_start, span_end) in zip(EVALUATION_FOLDS, EVALUATION_SPANS, strict=True)
        if span_start <= end_date and span_end >= start_date
    ]
    if not clipped:
        raise ValueError(
            f"No validation window and not the holdout covers {start_date}..{end_date}; "
            "the requested range lies outside every window this model was evaluated on"
        )
    result = (
        pl.scan_parquet(MODEL_BASED_PATH)
        .filter(pl.any_horizontal(*window_terms(clipped)))
        .select(["symbol", "timestamp", *columns])
        .collect()
        .sort(["timestamp", "symbol"])
    )
    duplicate_keys = result.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    assert duplicate_keys is False, (
        "a stock-date resolved to more than one model-based row; the evaluation windows "
        "this notebook derived are not disjoint over the requested range"
    )
    return result


# %% [markdown]
# <a id="load-feature-panel"></a>
#
# ### 加载特征面板
# 在请求的日期范围内连接金融特征和基于模型的特征 parquet 文件。


# %%
def load_feature_panel(start: str, end: str, feature_columns: list[str]) -> pl.DataFrame:
    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    financial_cols = [c for c in feature_columns if c != "garch_cond_vol"]
    model_cols = [c for c in feature_columns if c == "garch_cond_vol"]

    financial = (
        pl.scan_parquet(CASE_DIR / "features" / "financial.parquet")
        .filter(
            (pl.col("timestamp") >= pl.lit(start_date)) & (pl.col("timestamp") <= pl.lit(end_date))
        )
        .select(["symbol", "timestamp", *financial_cols])
    )
    model_based = load_temporal_panel(start_date, end_date, model_cols).lazy()

    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .drop_nulls(feature_columns)
        .collect()
    )


# %% [markdown]
# <a id="load-holdout-predictions"></a>
#
# ### 加载留出集预测
# 读取留出集运行对应的内容寻址预测 parquet 文件。


# %%
def load_holdout_predictions(run_hash: str) -> pl.DataFrame:
    pred_path = CASE_DIR / "run_log" / "predictions" / run_hash / "predictions.parquet"
    lf = pl.scan_parquet(pred_path)
    # 预测集文件可能使用任一命名方式；两者都接受。
    cols = lf.collect_schema().names()
    renames = {}
    if "actual" in cols and "y_true" not in cols:
        renames["actual"] = "y_true"
    if "prediction" in cols and "y_score" not in cols:
        renames["prediction"] = "y_score"
    if renames:
        lf = lf.rename(renames)
    return (
        lf.select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            pl.col("symbol"),
            pl.col("y_score").alias("score"),
            pl.col("y_true").alias("actual_return"),
        )
        .collect()
        .sort(["timestamp", "symbol"])
    )


# %%
reference_features = load_feature_panel(
    reference_start, str(holdout_start.date() - pd.Timedelta(days=1)), FEATURE_COLUMNS
)
# 将产物限制在配置的留出窗口内。
holdout_predictions = load_holdout_predictions(holdout_run_hash).filter(
    (pl.col("timestamp") >= holdout_start.date()) & (pl.col("timestamp") <= holdout_end.date())
)
holdout_dates = holdout_predictions.get_column("timestamp").unique().sort().to_list()
assert len(holdout_dates) >= 2 * LOOKBACK_DAYS, (
    "Holdout is too short for distinct monitoring windows"
)
launch_dates = holdout_dates[:LOOKBACK_DAYS]
current_window_dates = holdout_dates[-LOOKBACK_DAYS:]
current_window_start = pd.Timestamp(current_window_dates[0])
current_window_end = pd.Timestamp(current_window_dates[-1])
current_features = load_feature_panel(
    str(current_window_start.date()), str(current_window_end.date()), FEATURE_COLUMNS
)

validate_feature_data(current_features, FEATURE_COLUMNS)
validate_feature_data(reference_features, FEATURE_COLUMNS)

print(f"Reference feature rows: {reference_features.height:,}")
print(f"Current feature rows:   {current_features.height:,}")


# %% [markdown]
# <a id="3-feature-and-prediction-drift-diagnostics"></a>
#
# ## 3. 特征和预测漂移诊断
#
# 参考集是模型上线前最近一次评分所用的验证窗口。当前切片是留出集内最近的 `LOOKBACK_DAYS` 个交易时段。
#
# 这两种统计量回答不同的问题。总体稳定性指数先将参考样本分箱，再统计当前样本落入相同各箱的数量，并对加权对数比求和；它衡量分布变化的幅度，但没有对应的原假设分布。双样本 Kolmogorov-Smirnov 检验则计算两个经验累积分布之间的最大差距，并返回假设两组样本来自同一分布时，观察到如此大差距的概率。因此，指数说明变化幅度有多大，检验说明差异是否超过抽样噪声。


# %%
def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> tuple[float, np.ndarray]:
    inner = np.linspace(reference.min(), reference.max(), n_bins + 1)[1:-1]
    bin_edges = np.concatenate([[-np.inf], inner, [np.inf]])
    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)
    ref_pct = ref_counts / len(reference) + epsilon
    cur_pct = cur_counts / len(current) + epsilon
    bin_psi = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    return float(np.sum(bin_psi)), bin_psi


# %% [markdown]
# <a id="drift-metric-container"></a>
#
# ### 漂移指标容器
# 用于保存逐特征漂移统计量和告警状态的类型化容器。


# %%
@dataclass
class DriftMetric:
    name: str
    psi: float
    ks_stat: float
    ks_pvalue: float
    reference_mean: float
    current_mean: float
    status: Literal["OK", "WATCH", "ALERT"]


# %% [markdown]
# <a id="polars-to-numpy-helper"></a>
#
# ### Polars 到 NumPy 的辅助函数
# 提取一列作为浮点型 NumPy 数组，并丢弃空值。


# %%
def to_numpy(frame: pl.DataFrame, column: str) -> np.ndarray:
    values = frame.get_column(column).drop_nulls().to_numpy()
    return np.asarray(values, dtype=float)


# %% [markdown]
# <a id="summarize-feature-drift"></a>
#
# ### 汇总特征漂移
# 为每个受监控特征计算 PSI 和 K-S，并分配告警级别。


# %%
def summarize_feature_drift(
    reference_frame: pl.DataFrame,
    current_frame: pl.DataFrame,
    feature_columns: list[str],
) -> list[DriftMetric]:
    metrics: list[DriftMetric] = []
    for feature in feature_columns:
        reference = to_numpy(reference_frame, feature)
        current = to_numpy(current_frame, feature)
        psi, _ = compute_psi(reference, current)
        ks_stat, ks_pvalue = stats.ks_2samp(reference, current)
        if psi >= PSI_ALERT:
            status = "ALERT"
        elif psi >= PSI_WATCH or (psi >= PSI_KS_FLOOR and ks_pvalue < KS_WATCH_PVALUE):
            status = "WATCH"
        else:
            status = "OK"
        metrics.append(
            DriftMetric(
                name=feature,
                psi=psi,
                ks_stat=float(ks_stat),
                ks_pvalue=float(ks_pvalue),
                reference_mean=float(reference.mean()),
                current_mean=float(current.mean()),
                status=status,
            )
        )
    return metrics


# %%
feature_drift = summarize_feature_drift(reference_features, current_features, FEATURE_COLUMNS)
feature_drift_df = pd.DataFrame([metric.__dict__ for metric in feature_drift]).sort_values(
    "psi", ascending=False
)
feature_drift_df


# %%
baseline_predictions = (
    holdout_predictions.filter(pl.col("timestamp").is_in(launch_dates))
    .select("score")
    .to_series()
    .to_numpy()
)
recent_predictions = (
    holdout_predictions.filter(pl.col("timestamp").is_in(current_window_dates))
    .select("score")
    .to_series()
    .to_numpy()
)

prediction_psi, _ = compute_psi(baseline_predictions, recent_predictions)
prediction_ks = stats.ks_2samp(baseline_predictions, recent_predictions)

print(f"Prediction PSI: {prediction_psi:.4f}")
print(f"Prediction K-S p-value: {prediction_ks.pvalue:.4f}")


# %% [markdown]
# 两项指标需要结合起来阅读。稳定性指数最大的特征指出哪个输入变化最大；预测端的指数则说明如此幅度的变化是否传递到了模型输出。
#
# 两种指数都逐变量、基于各自的边际分布计算，因此二者不一致时，能够得出的结论也有限。某个特征越过关注阈值、但预测分布没有变化，既可能表示模型对该特征赋予的权重较低，也可能是两个特征以相互抵消的方式发生了变化。相比之下，所有受监控特征都看起来稳定、但预测发生变化，是更紧急的情况；但这本身并不能证明上游存在故障：稳定特征之间的*关系*发生变化也会造成这种情况，而逐特征比较无法发现这种变化。
#
# 由于产物本身的限制，这两项比较也使用不同的参考时段。留出集之前已有特征值，因此特征的参考时段采用模型最近一次验证窗口；预测值只在留出集内存在，因此预测的基准采用留出集最初的 `LOOKBACK_DAYS` 个交易时段。两项变化只能比较方向，不能比较幅度。
#
# 因此，二者不一致时应进一步检查特征依赖关系、模型对各项输入的敏感度，以及上游是否发生变化；不能仅凭其中一项指标得出结论。


# %% [markdown]
# <a id="4-rolling-performance-diagnostics-on-the-holdout-stream"></a>
#
# ## 4. 留出集预测序列的滚动性能诊断
#
# 留出集最初的 63 个交易时段作为上线基准。之后，监控会跟踪后续 63 日窗口中的 IC 和命中率是否保持相近表现。


# %%
daily_metrics = (
    holdout_predictions.group_by("timestamp")
    .agg(
        pl.corr("score", "actual_return", method="spearman").alias("ic"),
        ((pl.col("score") * pl.col("actual_return")) > 0).mean().alias("hit_rate"),
        ((pl.col("actual_return") - pl.col("score")) ** 2).mean().alias("mse"),
        pl.col("score").mean().alias("score_mean"),
        pl.col("score").std().alias("score_std"),
        pl.len().alias("n_assets"),
    )
    .sort("timestamp")
    .to_pandas()
)

ROLLING_IC = f"rolling_ic_{LOOKBACK_DAYS}"
ROLLING_HIT_RATE = f"rolling_hit_rate_{LOOKBACK_DAYS}"
ROLLING_MSE = f"rolling_mse_{LOOKBACK_DAYS}"
MIN_ROLLING_SESSIONS = LOOKBACK_DAYS // 3

daily_metrics["timestamp"] = pd.to_datetime(daily_metrics["timestamp"])
for source, rolled in (("ic", ROLLING_IC), ("hit_rate", ROLLING_HIT_RATE), ("mse", ROLLING_MSE)):
    daily_metrics[rolled] = (
        daily_metrics[source].rolling(LOOKBACK_DAYS, min_periods=MIN_ROLLING_SESSIONS).mean()
    )

baseline_slice = daily_metrics.iloc[:LOOKBACK_DAYS]
current_slice = daily_metrics.iloc[-LOOKBACK_DAYS:]

baseline_ic = baseline_slice["ic"].mean()
baseline_hit_rate = baseline_slice["hit_rate"].mean()
baseline_mse = baseline_slice["mse"].mean()
current_ic = current_slice["ic"].mean()
current_hit_rate = current_slice["hit_rate"].mean()
current_mse = current_slice["mse"].mean()

# %%
alert_rows = [
    {
        "metric": "prediction_distribution",
        "baseline": 0.0,
        "current": prediction_psi,
        "watch": PSI_WATCH,
        "alert": PSI_ALERT,
        "status": "ALERT"
        if prediction_psi >= PSI_ALERT
        else ("WATCH" if prediction_psi >= PSI_WATCH else "OK"),
    },
    {
        "metric": ROLLING_IC,
        "baseline": baseline_ic,
        "current": current_ic,
        "watch": baseline_ic - IC_WATCH_DROP,
        "alert": baseline_ic - IC_ALERT_DROP,
        "status": "ALERT"
        if current_ic < baseline_ic - IC_ALERT_DROP
        else ("WATCH" if current_ic < baseline_ic - IC_WATCH_DROP else "OK"),
    },
    {
        "metric": ROLLING_HIT_RATE,
        "baseline": baseline_hit_rate,
        "current": current_hit_rate,
        "watch": baseline_hit_rate - IC_WATCH_DROP,
        "alert": baseline_hit_rate - IC_ALERT_DROP,
        "status": "ALERT"
        if current_hit_rate < baseline_hit_rate - IC_ALERT_DROP
        else ("WATCH" if current_hit_rate < baseline_hit_rate - IC_WATCH_DROP else "OK"),
    },
    {
        "metric": ROLLING_MSE,
        "baseline": baseline_mse,
        "current": current_mse,
        "watch": baseline_mse * (1 + MSE_WATCH_INCREASE),
        "alert": baseline_mse * (1 + MSE_ALERT_INCREASE),
        "status": "ALERT"
        if current_mse > baseline_mse * (1 + MSE_ALERT_INCREASE)
        else ("WATCH" if current_mse > baseline_mse * (1 + MSE_WATCH_INCREASE) else "OK"),
    },
]

alert_table = pd.DataFrame(alert_rows)
alert_table


# %% [markdown]
# <a id="5-monitoring-dashboard"></a>
#
# ## 5. 监控仪表板
#
# 仪表板将特征漂移、输出漂移和滚动信号质量汇总到同一审查界面。交易团队可先查看此视图，再决定是否调查数据质量、降低敞口或启动模型更新。


# %%
fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"], constrained_layout=True)
ax1 = axes[0, 0]
colors = feature_drift_df["status"].map(
    {"OK": COLORS["blue"], "WATCH": COLORS["amber"], "ALERT": COLORS["negative"]}
)
ax1.bar(feature_drift_df["name"], feature_drift_df["psi"], color=colors)
ax1.axhline(PSI_WATCH, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Watch")
ax1.axhline(PSI_ALERT, color=COLORS["negative"], linestyle=":", linewidth=1, label="Alert")
add_message_title(
    ax1, "Population stability index by feature", subtitle="Watch and alert thresholds dashed"
)
ax1.set_ylabel("PSI")
ax1.tick_params(axis="x", rotation=35)
ax1.legend()

ax2 = axes[0, 1]
# 显式指定边界，避免 numpy 2.2.x 中整数分箱的直方图回归缺陷。
_lo = min(baseline_predictions.min(), recent_predictions.min())
_hi = max(baseline_predictions.max(), recent_predictions.max())
_edges = np.linspace(_lo, _hi, 41)
sns.histplot(
    baseline_predictions,
    bins=_edges,
    stat="density",
    color=COLORS["neutral"],
    alpha=0.45,
    ax=ax2,
)
sns.histplot(
    recent_predictions,
    bins=_edges,
    stat="density",
    color=COLORS["blue"],
    alpha=0.55,
    ax=ax2,
)
add_message_title(
    ax2,
    "Prediction score density, launch against latest window",
    subtitle=f"{LOOKBACK_DAYS} sessions each, shared bins",
)
ax2.set_xlabel("Score")
ax2.legend(["Launch baseline", f"Latest {LOOKBACK_DAYS} sessions"])

ax3 = axes[1, 0]
ax3.plot(daily_metrics["timestamp"], daily_metrics[ROLLING_IC], color=COLORS["blue"], linewidth=2)
ax3.axhline(
    baseline_ic, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Launch baseline"
)
add_message_title(
    ax3,
    "Rolling cross-sectional information coefficient",
    subtitle=f"{LOOKBACK_DAYS}-session mean, launch baseline dashed",
)
ax3.set_ylabel("Cross-sectional IC")
ax3.set_xlabel("Holdout date")
ax3.legend()

ax4 = axes[1, 1]
ax4.plot(
    daily_metrics["timestamp"],
    daily_metrics[ROLLING_HIT_RATE],
    color=COLORS["copper"],
    linewidth=2,
)
ax4.axhline(
    baseline_hit_rate,
    color=COLORS["neutral"],
    linestyle="--",
    linewidth=1,
    label="Launch baseline",
)
add_message_title(
    ax4,
    "Rolling directional hit rate",
    subtitle=f"{LOOKBACK_DAYS}-session mean, launch baseline dashed",
)
ax4.set_ylabel("Hit rate (%)")
ax4.set_xlabel("Holdout date")
format_pct_axis(ax4)
ax4.legend()

for axis in (ax3, ax4):
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

show_with_alt(
    fig,
    "Four-panel monitoring dashboard. Top left: bar chart of the population stability index "
    "for each monitored feature, with dashed watch and dotted alert reference lines. Top "
    "right: overlaid density histograms of the launch-window and latest-window prediction "
    "scores. Bottom left: the rolling information coefficient across the holdout, against a "
    "dashed launch-baseline line. Bottom right: the rolling hit rate on the same dates, "
    "against its own launch baseline.",
)


# %% [markdown]
# 应将各面板结合起来阅读，而不是逐个孤立查看。上排判断分布是否变化：左图指出哪些输入发生了变化，右图判断变化是否传递到模型输出。下排判断模型是否仍然有效。此处的信息系数是每个交易时段中模型评分与其预测收益之间的 Spearman 秩相关，适用于衡量多空组合的排序能力；命中率则是模型正确判断涨跌方向的标的占比。
#
# 由于数据所限，上下两排使用不同的参考时段。留出集之前已有特征值，因此特征的参考时段是模型最近一次验证窗口。预测值只在留出集内存在，因此预测的基准是留出集最初的 `LOOKBACK_DAYS` 个交易时段。因此，这里测得的特征变化和预测变化相对于不同起点，只有变化方向可比较。
#
# 上下两排可能出现不一致，必须准确说明这种不一致能缩小到什么范围。特征变化而输出分布保持稳定，可能是模型对这些特征的权重不高，也可能是相互抵消的变化；这意味着需要调查，而不是说明什么都没发生。若所有受监控特征看起来稳定、而输出发生变化，则更需要立即关注：变化可能来自监控集合以外的因素，也可能是特征之间的关系发生改变，逐个特征进行比较无法发现后者。

# %% [markdown]
# <a id="persist-the-dashboards-inputs"></a>
#
# ### 持久化仪表板输入
#
# 上方四个面板会以印刷尺寸再次绘制，用于本书中的 Figure 26.2。此处将其输入写出，便可从保存的数组重新生成这些图。

# %%
ARTIFACT_DIR = get_output_dir(26, "figure_26_2")

feature_drift_df[["name", "psi", "status"]].to_parquet(
    ARTIFACT_DIR / "feature_drift.parquet", index=False
)
np.save(ARTIFACT_DIR / "baseline_predictions.npy", baseline_predictions)
np.save(ARTIFACT_DIR / "recent_predictions.npy", recent_predictions)
daily_metrics[["timestamp", ROLLING_IC, ROLLING_HIT_RATE]].to_parquet(
    ARTIFACT_DIR / "daily_metrics.parquet", index=False
)
_ = (ARTIFACT_DIR / "scalars.json").write_text(
    json.dumps(
        {"baseline_ic": float(baseline_ic), "baseline_hit_rate": float(baseline_hit_rate)}, indent=2
    )
)


# %% [markdown]
# <a id="feature-drift-summary"></a>
#
# ### 特征漂移摘要

# %%
feature_drift_df[["name", "psi", "ks_pvalue", "status", "reference_mean", "current_mean"]]

# %% [markdown]
# <a id="alert-table"></a>
#
# ### 告警表

# %%
alert_table


# %% [markdown]
# 告警表将诊断结果转化为运行状态。每行都包含上线基准、当前窗口，以及决定状态的*两个*边界，因此状态可追溯到生成它的数值，而不是主观判断。之所以同时展示两者，是因为不同指标的边界类型并不相同：预测分布使用固定的总体稳定性约定值，滚动指标则使用相对于各自上线基准的偏移量。若只用一列阈值，每行就只能选择一个严重程度，读者也无法从表中判断它选的是哪一个。
#
# 这张表不是重新训练触发器。降级状态说明发生了变化，而三种可能原因——数据源故障、市场变化、模型衰退——需要不同的响应，也需要不同证据来区分。若在数据源故障时重新训练，模型拟合到的就是故障本身。因此，这里提供的是决策所需的证据：在 [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) 中执行决策，并且只有确认数据完整性后才进行。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 计算任何漂移统计量前，先验证输入特征面板。错误连接或被空值填充的列会造成与市场状态变化相同的分布偏移，但二者需要相反的响应。
# 2. 将稳定性指数和 Kolmogorov-Smirnov 检验结合起来阅读，而不是只看其中之一。指数没有原假设分布，因此其阈值是约定值；检验有原假设分布，但在生产样本量下，可能会拒绝一些幅度过小、无法据此采取行动的差异。
# 3. 只在模型接受过样本外评分的交易时段测量漂移。若将实盘窗口与模型训练时段比较，测量到的是训练集，而不是漂移。
# 4. 分布漂移和性能衰退是独立的测量指标，可以各自变化。应跟踪输入分布、输出分布和滚动信号质量，并结合它们之间的不一致进行判断。
#
# **已知限制**
#
# - 留出集窗口只是实盘数据的替代品。它代表单个标的范围内的单一时段，因此这里看起来合理的阈值并未针对其他市场进行校准。
# - 稳定性指数使用参考样本自身的分箱边界计算。某个特征的取值范围若超出参考区间，就会堆积到最外侧的箱中，指数会低估该特征的变化幅度。
# - 这里的每种统计量都比较两个窗口，却不说明变化发生在这两个窗口之间的何时。`02_online_drift_detection` 会介绍能回答这一问题的检测器。
# - 告警级别用于触发审查，而非直接采取行动。降级状态应如何处理，取决于三种原因中的哪一种导致了变化；本 Notebook 不会判定具体原因。
#
# **下一步**：参见 `02_online_drift_detection`，了解如何在相同验证序列上使用序贯漂移检测器。
