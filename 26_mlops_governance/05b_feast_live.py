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
# <a id="feature-store-with-feast-live-integration"></a>
#
# # 使用 Feast 特征存储：实时集成
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **配套 Notebook**：[`05_feast_feature_store`](05_feast_feature_store.ipynb)，使用 Polars 完成相同工作。
#
# **学习目标**：
# - 基于磁盘上已有的 Parquet 文件搭建本地 Feast 仓库，并在代码中声明实体、数据源和特征视图。
# - 将实体—时间戳对传给 Feast，请求训练集；并模拟实时系统的查询方式，请求某个单独时点的数据。
# - 逐个特征将 Feast 的结果与 `05` 中手写的连接进行核对，并将不一致视为配置缺陷，而非舍入差异。
#
# `05` 手动构建离线连接、as-of 查询和偏差测量，因此各项规则清晰可见。本 Notebook 将相同工作交给开源特征存储 **Feast**，然后检查两种实现是否一致。
#
# 核对本身就是重点。特征存储是配置出来的，而非编写出来的：时间戳字段、实体键和生存时间都通过声明指定；其中任何一项出错，都可能使存储正常运行、回答每个查询，却始终回答错误。将其与规则清晰可读的实现进行比较，才能发现问题。
#
# **前置条件**：`pip install 'feast>=0.40'`（已包含在 `[mlops]` 额外依赖组中）。

# %%
"""使用 Feast 构建特征存储：执行与 Notebook 05 相同的查询并核对结果。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `TRAINING_START`、`TRAINING_END` 和 `AS_OF_DATE` 界定两种查询。若不设置，就像 `05` 中一样，根据案例研究的折叠结构推导，原因也相同：手动填写的日期等于声称某个折边界位于该处；案例研究重建后，所有边界都会移动，而固定日期不会。
#
# `FEATURE_TTL_DAYS` 是两个 Feast 视图声明的生存时间，值得仔细理解。对日频特征表而言，设置为两天意味着上一个交易时段的值仍可服务；若查询日期本身没有对应行，Feast 就会向前沿用上一行。这正是特征存储的用途，也使下方的一致性检查变得有意义：手写连接按精确键匹配，在此类日期不会返回数据。因此，只有当事件集限制为两个数据源都实际拥有的键时，两种实现才会一致。
#
# `SOURCE_PAD_DAYS` 会扩展提供给 Feast 的训练窗口两侧 Parquet 副本范围，使 TTL 回溯和 as-of 查询有数据行可查。
#
# `PARITY_TOLERANCE` 是两个实现逐特征允许的最大差异。其数值远小于正确连接可能产生的任何差异，因为要发现的是选错行，而非舍入误差：存储若选了不同日期，差值就是特征当天的变化幅度，通常比该容差大许多个数量级。
#
# `N_SAMPLE_ASSETS`、`LIQUIDITY_WINDOW_DAYS` 和 `LIQUIDITY_RANK_DAYS` 根据训练窗口尾部的平均美元成交额，选择 as-of 查询所针对的标的。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
TRAINING_START = None
TRAINING_END = None
AS_OF_DATE = None
TRAINING_LOOKBACK_DAYS = 91
N_SAMPLE_ASSETS = 8
FEATURE_TTL_DAYS = 2
SOURCE_PAD_DAYS = 30
LIQUIDITY_WINDOW_DAYS = 21
LIQUIDITY_RANK_DAYS = 30
PARITY_TOLERANCE = 1e-10

# %%
import shutil
import tempfile
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import yaml

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="feast")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)

FINANCIAL_FEATURES = ["past_ret_21d", "vol_21d", "rsi_14", "sharpe_21d"]
MODEL_FEATURES = ["garch_cond_vol", "ffd_log_price", "ffd_log_volume"]
ALL_FEATURES = FINANCIAL_FEATURES + MODEL_FEATURES

print("Feature Store with Feast: Live Integration")
print("=" * 60)


# %% [markdown]
# <a id="1-import-feast"></a>
#
# ## 1. 导入 Feast
#
# 四个类承载这些声明。`Entity` 表示数据行所描述的对象及其标识列。`FileSource` 指向一张表，并指定其中哪一列是事件时间戳。`FeatureView` 将数据源绑定到类型明确的特征列表和生存时间。`FeatureStore` 是注册这些声明的仓库，也是所有查询的入口。

# %%
from feast import Entity, FeatureStore, FeatureView, Field, FileSource
from feast.data_format import ParquetFormat
from feast.types import Float64
from feast.value_type import ValueType

print("Feast imported successfully")


# %% [markdown]
# <a id="2-prepare-feast-compatible-source-files"></a>
#
# ## 2. 准备与 Feast 兼容的数据源文件
#
# Feast 的离线存储需要 datetime 类型时间戳来执行时点连接，而这些 Parquet 文件使用的是 `Date`。此处只对扩展时间窗口内的数据副本转换该列，因此不会写入案例研究自身的产物。在生产环境中，转换会在物化数据源的任务中一次性完成，而不应在每次查询时重复进行。

# %%
feast_tmp = tempfile.mkdtemp(prefix="feast_ml4t_")
feast_data_dir = Path(feast_tmp) / "data"
feast_data_dir.mkdir()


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


financial_src = CASE_DIR / "features" / "financial.parquet"
model_src = CASE_DIR / "features" / "model_based.parquet"

financial_feast_path = feast_data_dir / "financial.parquet"
model_feast_path = feast_data_dir / "model_based.parquet"

setup = yaml.safe_load((CASE_DIR / "config" / "setup.yaml").read_text())
holdout_start = pd.Timestamp(setup["evaluation"]["holdout_start"])
holdout_end = pd.Timestamp(setup["evaluation"]["holdout_end"])
timeline = pl.scan_parquet(financial_src).select("timestamp").unique().collect()
cv_splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")
# 特征值只能用于模型实际接受评估的交易时段，因此提供给 Feast 的日期范围是验证窗口与留出集的并集。
validation_spans = [
    (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
    for split in cv_splits
]
model_windows = [*validation_spans, (holdout_start.date(), holdout_end.date())]
# 如果表中含有折列，同一个股票日期会按每个折分别出现一行，因此必须同时应用窗口和折筛选；如果不含折列，则按日期范围筛选即可。
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(model_src).collect_schema().names()
model_folds = (
    folds_by_coverage(model_src, model_windows)
    if FOLD_KEYED_ARTIFACT
    else [None] * len(model_windows)
)
# 按日期而非列表位置配对：列表哪一端代表最新窗口取决于编号约定，而日期本身不受约定影响。
last_validation_span = max(validation_spans)

training_end = TRAINING_END or str(last_validation_span[1])
training_start = TRAINING_START or str(
    max(
        last_validation_span[0],
        pd.Timestamp(training_end).date() - pd.Timedelta(days=TRAINING_LOOKBACK_DAYS),
    )
)
as_of_date = AS_OF_DATE or str(
    pl.scan_parquet(financial_src)
    .filter(pl.col("timestamp") >= holdout_start.date())
    .select(pl.min("timestamp"))
    .collect()
    .item()
)
assert pd.Timestamp(training_end) < holdout_start, (
    f"training window ends {training_end}, on or after the holdout opens "
    f"{holdout_start.date()}; the offline join would mix data the model may not see"
)
print(f"Offline training window {training_start} to {training_end}; serving as of {as_of_date}")

train_start = pd.Timestamp(training_start).date()
train_end = pd.Timestamp(training_end).date()
# 在两侧都扩展时间范围，使回溯查询和 as-of 查询都有可读取的数据行。
filter_start = train_start - timedelta(days=SOURCE_PAD_DAYS)
filter_end = train_end + timedelta(days=SOURCE_PAD_DAYS)

(
    pl.scan_parquet(financial_src)
    .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
    .filter((pl.col("timestamp") >= filter_start) & (pl.col("timestamp") <= filter_end))
    .with_columns(pl.col("timestamp").cast(pl.Datetime("ns")))
    .collect()
    .write_parquet(financial_feast_path)
)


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


# %% [markdown]
# 模型特征副本通过对所有评估窗口的并集执行一次筛选来构建，而不是分别生成每个窗口的数据框再拼接：拼接会静默地重复计入被两个窗口覆盖的日期。

# %%
_span_lo = pd.Timestamp(filter_start).date()
_span_hi = pd.Timestamp(filter_end).date()
model_spans = [
    (fold, max(_span_lo, start), min(_span_hi, end))
    for fold, (start, end) in zip(model_folds, model_windows, strict=True)
    if start <= _span_hi and end >= _span_lo
]
if not model_spans:
    raise ValueError(
        f"No validation window and not the holdout covers {_span_lo}..{_span_hi}; "
        "the materialization range lies outside every window this model was evaluated on"
    )
model_features = (
    pl.scan_parquet(model_src)
    .filter(pl.any_horizontal(*window_terms(model_spans)))
    .select(["symbol", "timestamp", *MODEL_FEATURES])
    .collect()
    .sort(["timestamp", "symbol"])
)
assert not model_features.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
    "a stock-date resolved to more than one model-based row; the evaluation windows "
    "this notebook derived are not disjoint over the materialization range"
)
model_features.with_columns(pl.col("timestamp").cast(pl.Datetime("ns"))).write_parquet(
    model_feast_path
)

fin_rows = pl.scan_parquet(financial_feast_path).select(pl.len()).collect().item()
mod_rows = pl.scan_parquet(model_feast_path).select(pl.len()).collect().item()
print(f"Financial features: {fin_rows:,} rows → {financial_feast_path.name}")
print(f"Model-based features: {mod_rows:,} rows → {model_feast_path.name}")


# %% [markdown]
# <a id="3-create-the-feast-repository"></a>
#
# ## 3. 创建 Feast 仓库
#
# Feast 仓库需要通过 `feature_store.yaml` 声明项目名称、提供方、注册表位置和存储后端。此处使用本地文件提供方，并用 SQLite 同时作为注册表和在线存储。

# %%
feast_config = {
    "project": "ml4t_feature_store",
    "provider": "local",
    "registry": {"path": str(Path(feast_tmp) / "registry.db")},
    "online_store": {"type": "sqlite", "path": str(Path(feast_tmp) / "online.db")},
    "offline_store": {"type": "file"},
    "entity_key_serialization_version": 3,
}
config_path = Path(feast_tmp) / "feature_store.yaml"
config_path.write_text(yaml.dump(feast_config))
print(f"Feast repo: {feast_tmp}")
print(yaml.dump(feast_config, default_flow_style=False))


# %% [markdown]
# <a id="4-define-entity-and-feature-views"></a>
#
# ## 4. 定义实体和特征视图
#
# 实体是 `symbol`，即本仓库中所有案例研究产物所使用的标识符。每个视图映射到一个 Parquet 数据源，并为其特征声明类型，因为 Feast 会在注册时验证结构，而非等到查询时才验证。
#
# 生存时间限定查询可向前回溯多远。若请求日期没有对应行，且距最近一行不超过 `FEATURE_TTL_DAYS`，就会返回该行；若超过该范围，则不返回任何内容，而不是提供陈旧值。设置过短会使有效查询返回空值；设置过长则会让存储用已经无法描述查询时点的数据作答。

# %%
symbol_entity = Entity(
    name="symbol",
    join_keys=["symbol"],
    value_type=ValueType.STRING,
    description="Stock ticker symbol",
)

financial_source = FileSource(
    path=str(financial_feast_path.resolve()),
    timestamp_field="timestamp",
    file_format=ParquetFormat(),
)

model_source = FileSource(
    path=str(model_feast_path.resolve()),
    timestamp_field="timestamp",
    file_format=ParquetFormat(),
)

financial_fv = FeatureView(
    name="financial_features",
    entities=[symbol_entity],
    schema=[Field(name=col, dtype=Float64) for col in FINANCIAL_FEATURES],
    source=financial_source,
    ttl=timedelta(days=FEATURE_TTL_DAYS),
)

model_fv = FeatureView(
    name="model_features",
    entities=[symbol_entity],
    schema=[Field(name=col, dtype=Float64) for col in MODEL_FEATURES],
    source=model_source,
    ttl=timedelta(days=FEATURE_TTL_DAYS),
)

print("Defined:")
print(f"  Entity:  {symbol_entity.name} (join_key={symbol_entity.join_key})")
print(f"  View 1:  {financial_fv.name} ({len(FINANCIAL_FEATURES)} features)")
print(f"  View 2:  {model_fv.name} ({len(MODEL_FEATURES)} features)")


# %% [markdown]
# <a id="5-apply-the-feature-store"></a>
#
# ## 5. 应用特征存储
#
# `store.apply()` 会将实体和特征视图注册到 Feast 注册表中。调用之后，特征存储就知道每项特征位于何处、连接应使用哪个实体键，以及哪个时间戳字段决定时点正确性。

# %%
store = FeatureStore(repo_path=feast_tmp)
store.apply([symbol_entity, financial_fv, model_fv])

registered_views = store.list_feature_views()
registered_entities = store.list_entities()
print(f"Registered {len(registered_entities)} entities, {len(registered_views)} feature views")
for fv in registered_views:
    print(f"  {fv.name}: {[f.name for f in fv.features]}")


# %% [markdown]
# <a id="6-offline-retrieval-the-point-in-time-join"></a>
#
# ## 6. 离线查询：时点连接
#
# 这是 Feast 的核心查询：传入包含 `(symbol, event_timestamp)` 对的数据框，即训练集需要查询的时点；Feast 会为每一对返回该时点或之前、且仍处于生存时间范围内的最新特征值。这里的特征在交易时段收盘后已知，标签是下一交易时段收益，持仓也要到下一交易时段才会生效，因此采用下一根 K 线决策配对。
#
# <a id="restricting-the-event-set-and-why-the-parity-check-needs-it"></a>
#
# ### 限制事件集，以及一致性检查为何需要这样做
#
# 对于某个日期自身没有特征行的情况，两个实现会给出不同结果。Feast 会在生存时间范围内沿用上一行；`05` 中的精确键连接则不返回任何内容。二者各自的行为都符合设计，因此在此类日期上比较，会把查询问题本身导致的差异误报为实现不一致。
#
# 训练窗口跨越相邻验证窗口之间的隔离区，或延伸到最后一个验证窗口之后时，就会出现这类日期。本次窗口是否包含此类日期取决于折叠结构，下方打印的计数会说明这一点：被丢弃的事件按缺少的数据源拆分统计，因为模型特征中缺少键正是设置此限制的原因，而金融特征中缺少键则是计入同一总数的另一类问题。

# %%
requested = (
    pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
    .filter(
        (pl.col("timestamp") >= pl.lit(pd.Timestamp(training_start).date()))
        & (pl.col("timestamp") <= pl.lit(pd.Timestamp(training_end).date()))
    )
    .select("symbol", "timestamp", pl.col(PRIMARY_LABEL).alias("label"))
    .collect()
)
financial_keys = (
    pl.scan_parquet(financial_feast_path)
    .select(pl.col("symbol"), pl.col("timestamp").cast(pl.Date))
    .unique()
    .collect()
)
labels = requested.join(
    model_features.select("symbol", "timestamp"), on=["symbol", "timestamp"]
).join(financial_keys, on=["symbol", "timestamp"])
if labels.is_empty():
    raise ValueError(
        f"No event in {training_start}..{training_end} has a row in both feature sources. "
        "Both join paths would return nothing, and the parity check below reads an "
        "empty difference as a match, so it would report every feature matching."
    )
if labels.height < requested.height:
    dropped = requested.join(
        labels.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
    )
    no_model = dropped.join(
        model_features.select("symbol", "timestamp"), on=["symbol", "timestamp"], how="anti"
    ).height
    no_financial = dropped.join(financial_keys, on=["symbol", "timestamp"], how="anti").height
# 同一个事件若在两个来源中都缺失，则会同时计入这两个计数。
    both = no_model + no_financial - dropped.height
    print(
        f"Dropped {dropped.height:,} of {requested.height:,} events: "
        f"{no_model:,} with no fitted model-feature vintage, "
        f"{no_financial:,} with no financial-feature row, "
        f"{both:,} missing from both."
    )

entity_df = labels.select(
    "symbol",
    pl.col("timestamp").cast(pl.Datetime("ns")).alias("event_timestamp"),
).to_pandas()

print(f"Entity DataFrame: {len(entity_df):,} rows")
print(f"Date range: {entity_df['event_timestamp'].min()} → {entity_df['event_timestamp'].max()}")
print(f"Symbols: {entity_df['symbol'].nunique()}")


# %%
feature_refs = [f"financial_features:{col}" for col in FINANCIAL_FEATURES] + [
    f"model_features:{col}" for col in MODEL_FEATURES
]

feast_training = store.get_historical_features(
    entity_df=entity_df,
    features=feature_refs,
).to_df()

feast_training = feast_training.dropna(subset=ALL_FEATURES)
feast_training = feast_training.sort_values(["event_timestamp", "symbol"]).reset_index(drop=True)

print(f"Feast offline join: {len(feast_training):,} rows × {len(feast_training.columns)} columns")
feast_training.head()


# %% [markdown]
# <a id="7-check-feast-against-the-hand-written-join"></a>
#
# ## 7. 将 Feast 与手写连接进行核对
#
# 对同一事件集查询两次：一次使用 Feast 的时点连接，一次使用 `05` 构建的精确键连接。两者应返回完全相同的行和数值。
#
# 此处出现不一致表示配置有缺陷，而非数值误差。两条路径读取相同的 Parquet 文件，因此差异意味着其中一条选中了不同的行：时间戳字段错误、实体键无法唯一标识一行，或按折 ID 而非日期选择了拟合版本。这些错误都会使存储正常运行却给出错误答案，因此需要逐个特征比较，并将容差设得远低于正确连接可能产生的任何差异。
#
# 这项检查无法发现的一种配置错误是生存时间设置过长。此处比较的每个事件在自身日期都有特征行，因此两条路径都会直接取该行，不会进行回溯；即使生存时间设为一年，特征值也不会改变。要发现这个问题，需要使用自身没有特征行、且距离分别位于声明限值内外的事件；这与此处的检查不同。


# %%
def polars_offline_join() -> pl.DataFrame:
    """复现 Notebook 05 中的手动离线连接。"""
    events = labels.select("symbol", "timestamp")

    financial = (
        pl.scan_parquet(financial_feast_path)
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .join(events.lazy(), on=["symbol", "timestamp"], how="inner")
    )
    model_based = (
        pl.scan_parquet(model_feast_path)
        .with_columns(pl.col("timestamp").cast(pl.Date))
        .select(["symbol", "timestamp", *MODEL_FEATURES])
        .join(events.lazy(), on=["symbol", "timestamp"], how="inner")
    )
    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .drop_nulls(ALL_FEATURES)
        .collect()
        .sort(["timestamp", "symbol"])
    )


polars_result = polars_offline_join()
print(f"Polars offline join: {polars_result.height:,} rows")
print(f"Feast offline join:  {len(feast_training):,} rows")
print(f"Row count match:     {polars_result.height == len(feast_training)}")


# %%
# 比较完整结果，每个事件对应一行。
polars_pd = polars_result.to_pandas().rename(columns={"timestamp": "event_timestamp"})
# 将时间戳的数据类型和时区转换为与 Feast 一致的形式（ns + UTC），以便作为连接键。
polars_pd["event_timestamp"] = pd.to_datetime(polars_pd["event_timestamp"], utc=True)
feast_training["event_timestamp"] = pd.to_datetime(feast_training["event_timestamp"], utc=True)

merged = polars_pd.merge(
    feast_training,
    on=["symbol", "event_timestamp"],
    how="inner",
    suffixes=("_polars", "_feast"),
)
assert len(merged) > 0, "Nothing to compare - a parity check over zero rows proves nothing."
assert len(polars_pd) == len(feast_training) == len(merged)

mismatches = []
for col in ALL_FEATURES:
    diff = (merged[f"{col}_polars"] - merged[f"{col}_feast"]).abs()
    max_diff = float(diff.max()) if len(diff) else 0.0
    mismatches.append(
        {"feature": col, "max_abs_diff": max_diff, "match": max_diff < PARITY_TOLERANCE}
    )

match_df = pd.DataFrame(mismatches)
match_df

# %%
n_match = int(match_df["match"].sum())
n_total = len(match_df)
mismatch_cols = match_df.loc[~match_df["match"], "feature"].tolist()
print(f"Parity: {n_match}/{n_total} features match within {PARITY_TOLERANCE:g}.")
if mismatch_cols:
    print(f"Differing columns: {mismatch_cols}")
assert n_match == n_total, f"Feast parity failed for {mismatch_cols}"


# %% [markdown]
# 上方断言使这里成为检查，而非单纯展示：只要有任何特征不一致，Notebook 就会停止。因此，读者看到下方单元时可以确认两条路径已经一致。
#
# 一致性所能证明的范围比表面看起来更窄。数据源为每个滚动前推折保存一个已拟合的模型特征版本；比较前，两条路径都会为每个决策日期选取有效版本。两边都必须正确完成这项选择；否则一个股票日期可能对应多行，导致连接扩展出多行，或者选到使用更晚数据拟合的版本。一致性只能说明两个实现作出了相同选择；不能说明该选择正确，这由上方按折与日期进行的配对检查来判断。


# %% [markdown]
# <a id="8-online-style-as-of-retrieval"></a>
#
# ## 8. 在线式 as-of 查询
#
# 实时系统会调用 `get_online_features`，从物化任务持续更新的键值存储中读取数据。搭建这一存储需要本 Notebook 不具备的基础设施，因此这里使用 `get_historical_features`，并为每个实体提供一个时间戳，以模拟相同的请求形式；查询由离线存储回答。
#
# 这里关注的是请求形状——少量标的、一个时点、每个标的一行——因为模型服务每次决策都会发出这种请求。此处没有复现的是查询延迟，以及一致性问题：在线存储是否持有与离线存储相同的答案。


# %%
def sample_assets(n_assets: int) -> list[str]:
    from data import load_us_equities

    rank_from = pd.Timestamp(training_end).date() - pd.Timedelta(days=LIQUIDITY_RANK_DAYS)
    prices = load_us_equities(start_date=training_start, end_date=training_end)
    return (
        prices.lazy()
        .sort("symbol", "timestamp")
        .with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))
        .with_columns(
            pl.col("dollar_volume")
            .rolling_mean(LIQUIDITY_WINDOW_DAYS)
            .over("symbol")
            .alias("avg_dollar_volume")
        )
        .filter(
            (pl.col("timestamp") >= rank_from)
            & (pl.col("timestamp") <= pd.Timestamp(training_end).date())
        )
        .group_by("symbol")
        .agg(pl.col("avg_dollar_volume").mean().alias("mean_dollar_volume"))
        .sort("mean_dollar_volume", descending=True)
        .head(n_assets)
        .collect()
        .get_column("symbol")
        .to_list()
    )


sampled = sample_assets(N_SAMPLE_ASSETS)
as_of_entity_df = pd.DataFrame(
    {
        "symbol": sampled,
        "event_timestamp": pd.Timestamp(as_of_date),
    }
)

online_style = store.get_historical_features(
    entity_df=as_of_entity_df,
    features=feature_refs,
).to_df()

print(f"Online-style snapshot for {len(sampled)} assets as of {as_of_date}:")
online_style.sort_values("symbol")


# %% [markdown]
# <a id="9-feature-registry-introspection"></a>
#
# ## 9. 检查特征注册表
#
# 注册表是 Feast 对所有声明内容的记录。读取注册表后，操作者无需打开声明代码就能回答“这个服务值来自哪里”。它相当于该库提供的血缘表，而 `05` 是手动构建这张表。

# %%
registry_rows = []
for fv in store.list_feature_views():
    registry_rows.append(
        {
            "feature_view": fv.name,
            "entity": ", ".join(field.name for field in fv.entity_columns),
            "features": len(fv.features),
            "ttl": str(fv.ttl),
            "source_type": type(fv.batch_source).__name__,
        }
    )

registry_df = pd.DataFrame(registry_rows)
print("Feast Feature Registry:")
registry_df


# %% [markdown]
# <a id="10-clean-up"></a>
#
# ## 10. 清理
#
# 仓库写入的是临时目录，因此删除后不会留下任何内容。生产环境中的注册表和在线存储会跨会话保留，并供多个服务读取；这正是它们成为共享基础设施的主要原因。

# %%
shutil.rmtree(feast_tmp, ignore_errors=True)
print(f"Cleaned up temporary Feast repo: {feast_tmp}")


# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 特征存储是通过配置构建的，而非编写出来的。实体、时间戳字段和生存时间都通过声明设置；其中任何一项出错，都可能使存储正常运行、回答所有查询，却始终给出错误答案。这正是查询后需要一致性检查的原因。
# 2. 逐个特征将存储结果与规则可读的实现进行比较，并将容差设得远低于正确连接可能产生的差异。要发现的是选错行，而选错行导致的差异取决于特征当天变化了多少，并非舍入误差。
# 3. 只在两种实现能够给出相同答案的问题上进行比较。存储会在生存时间内沿用上一值，而精确键连接不会；因此，对于自身没有数据行的日期，两者按构造就会不一致。应先限制事件集，并打印被丢弃的数据及其原因。
# 4. 正确解读一致性与获得一致性同样重要。一致性说明两条路径为每个决策日期选择了相同的拟合版本；它不能说明该选择正确，这需要由按折与日期配对的独立论证来支持。
# 5. 该库提供的是共享基础设施，而非正确性。Feast 提供注册表、在线存储和多团队隔离，但需要搭建这些服务并为其配置时间戳；`05` 不需要这些基础设施，可直接从 Parquet 文件执行相同查询。应根据实际需要决定采用哪种方式。
#
# **已知限制**
#
# - 此处的在线式查询使用 `get_historical_features`，并为每个实体提供一个时间戳。它复现了请求形式，而非在线存储；因此没有测试物化任务或两层存储之间的一致性，而这正是实时特征存储自身可能发生故障的地方。
# - 注册表、在线存储和源文件副本都位于本 Notebook 会删除的临时目录中。生产注册表会持久化并共享；它之所以能提供治理能力，主要是因为其他服务也读取同一个注册表。
# - 一致性检查只覆盖一个案例研究中的一个训练窗口。它只能证明两个实现对这些事件给出一致结果，不能证明当折叠结构不同时 Feast 声明仍然正确。
#
# **下一步**：参见 `06_mlflow_experiments`，了解如何使用 MLflow 跟踪实验。
