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
# <a id="feature-store-patterns-on-real-case-study-artifacts"></a>
#
# # 基于真实案例研究产物的特征存储模式
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中位置**：第 26 章第 26.6 节
# **前置条件**：熟悉特征工程，并完成第 25 章的部署验证。
#
# **学习目标**：
# - 按特征存储的方式描述一张特征表：哪一列用于标识所描述的对象，哪一列表示该值何时有效，以及该值可以使用多久。
# - 将每个特征与其当时可知的时点连接，构建训练集；并增加检查，拒绝构建越过模型不可见日期的数据集。
# - 模拟实时系统，根据决策时点最新已知的值组装相同的特征向量。
# - 衡量时间戳规则错开一个交易时段会造成什么变化。
#
# **特征存储**是一个在两个场景中回答同一问题的组件：某个对象在某个时点有哪些特征。训练时会一次查询数百万个历史时点；实时系统则只查询当前这一个时点。如果两个答案由不同代码生成，它们就会逐渐偏离，模型训练使用一套特征，服务时却拿到另一套。这种偏离称为**训练—服务偏差**，特征存储正是为了避免这种故障。
#
# 下方没有导入特征存储。所有任务都直接使用案例研究自身的 Parquet 文件完成，因此特征存储自动化的逻辑仍清晰可见。`05b_feast_live` 会通过 Feast 执行同一工作流。

# %%
"""基于真实案例研究产物的特征存储模式：时点连接、as-of 服务以及二者之间的偏差。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# `TRAINING_START`、`TRAINING_END` 和 `AS_OF_DATE` 界定两种查询：离线训练窗口，以及实时系统查询的单个时点。若不设置，就根据案例研究自身的折叠结构推导：训练窗口取最后一个验证窗口的尾部，服务日期取留出集内的第一个交易时段，从而形成“模型训练到此为止，今天晚于该时点”的安排。采用推导而非手动填写，是因为手动填写日期就等于声称某个折边界位于该处；案例研究的折数变化后，边界会移动，而固定日期不会。可将任一参数设为日期字符串以手动固定。
#
# 推导窗口时，`TRAINING_LOOKBACK_DAYS` 表示离线连接从 `TRAINING_END` 往前回溯的天数。一个季度的行数足以展现连接行为，又不会多到难以阅读。
#
# `N_SAMPLE_ASSETS` 是在线查询请求的标的数。实时系统会查询其持有的组合；这里用八个标的足以展示返回结果的结构。
#
# `FEATURE_TTL_DAYS` 表示特征值在其时间戳之后还能服务多久。由于这些是日频特征，因此只允许一个交易时段：两个交易时段前的值已经过时，若存储继续提供该值，就等于用昨天的数据回答今天的问题。
#
# `LIQUIDITY_WINDOW_DAYS` 和 `LIQUIDITY_RANK_DAYS` 用于根据训练窗口尾部的平均美元成交额，决定样本选取哪些标的。
#
# `SKEW_SEARCH_DAYS` 设定第 4 节故意错误的查询可向前查看多远，以找到下一份快照。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
TRAINING_START = None
TRAINING_END = None
AS_OF_DATE = None
TRAINING_LOOKBACK_DAYS = 91
N_SAMPLE_ASSETS = 8
FEATURE_TTL_DAYS = 1
LIQUIDITY_WINDOW_DAYS = 21
LIQUIDITY_RANK_DAYS = 30
SKEW_SEARCH_DAYS = 7

# %%
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import yaml
from IPython.display import Markdown, display

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, show_with_alt

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
CODE_ROOT = CASE_DIR.parent.parent  # 仓库根目录（case_studies 位于仓库根目录）
SETUP_PATH = CASE_DIR / "config" / "setup.yaml"

print("Feature Store Patterns on Real Case-Study Artifacts")
print("=" * 60)

# %% [markdown]
# <a id="1-describe-the-feature-tables-the-way-a-store-would"></a>
#
# ## 1. 按特征存储的方式描述特征表
#
# **特征视图**是特征存储对一张特征表的描述，必须说明以下四项内容。
#
# **实体键**是标识每行所描述对象的列，此处为 `symbol`。**事件时间戳**表示该行数值何时有效，此处为 `timestamp`。二者共同使时点连接成为可能；缺少它们，存储或许能找到一行，却无法判断该行当时是否已可知。
#
# **生存时间**表示特征值在其时间戳之后可以继续使用多久。它使缺失行变为明确错误，而不是静默返回过时值：若请求某标的时其最后一行特征已是上周的数据，TTL 为一个交易时段的存储会返回无可用数据；没有 TTL 的存储则会把上周的值当作今天的值返回。
#
# **特征列**是视图实际提供的内容。这里有两张表：直接从价格计算的金融特征，以及基于模型的特征；后者是按折拟合的模型输出，包括 GARCH 拟合得到的条件波动率，以及两个分数差分后的价格和成交量序列。


# %%
@dataclass
class FeatureViewSpec:
    name: str
    source_path: Path
    entity_key: str
    event_timestamp: str
    ttl_days: int
    feature_columns: list[str]


FINANCIAL_FEATURES = ["past_ret_21d", "vol_21d", "rsi_14", "sharpe_21d"]
MODEL_FEATURES = ["garch_cond_vol", "ffd_log_price", "ffd_log_volume"]

feature_views = [
    FeatureViewSpec(
        name="financial_features",
        source_path=CASE_DIR / "features" / "financial.parquet",
        entity_key="symbol",
        event_timestamp="timestamp",
        ttl_days=FEATURE_TTL_DAYS,
        feature_columns=FINANCIAL_FEATURES,
    ),
    FeatureViewSpec(
        name="model_based_features",
        source_path=CASE_DIR / "features" / "model_based.parquet",
        entity_key="symbol",
        event_timestamp="timestamp",
        ttl_days=FEATURE_TTL_DAYS,
        feature_columns=MODEL_FEATURES,
    ),
]

# %%
feature_registry = pd.DataFrame(
    [
        {
            "feature_view": spec.name,
            "source_path": spec.source_path.relative_to(CODE_ROOT),
            "entity_key": spec.entity_key,
            "event_timestamp": spec.event_timestamp,
            "ttl_days": spec.ttl_days,
            "n_features": len(spec.feature_columns),
        }
        for spec in feature_views
    ]
)
feature_registry

# %%
setup = yaml.safe_load(SETUP_PATH.read_text())
holdout_start = pd.Timestamp(setup["evaluation"]["holdout_start"])
holdout_end = pd.Timestamp(setup["evaluation"]["holdout_end"])
print(f"Holdout starts on {holdout_start.date()}")

# %%
timeline = pl.scan_parquet(feature_views[0].source_path).select("timestamp").unique().collect()
cv_splits = generate_cv_splits(timeline, case_study_id=CASE_STUDY_ID, label_buffer="1D")


# %% [markdown]
# <a id="which-sessions-a-feature-value-may-be-served-for"></a>
#
# ### 特征值可以用于哪些交易时段
#
# 特征值只能用于模型实际接受评估的交易时段，因此存储的日期范围是滚动前推验证窗口与留出集的并集。
#
# 如果模型特征表包含 `fold` 列，同一个股票日期会按每个折分别出现一行，特征值由该折自己的拟合结果生成；此时必须同时应用窗口和折筛选。如果不含该列，一个股票日期只有一行，只需按日期范围筛选。磁盘上这两种结构都存在，因此下方分别处理。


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


MODEL_BASED_PATH = feature_views[1].source_path
FOLD_KEYED_ARTIFACT = "fold" in pl.scan_parquet(MODEL_BASED_PATH).collect_schema().names()

validation_spans = [
    (pd.Timestamp(split["val_start"]).date(), pd.Timestamp(split["val_end"]).date())
    for split in cv_splits
]
model_windows = [*validation_spans, (holdout_start.date(), holdout_end.date())]
model_folds = (
    folds_by_coverage(MODEL_BASED_PATH, model_windows)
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
    pl.scan_parquet(feature_views[0].source_path)
    .filter(pl.col("timestamp") >= holdout_start.date())
    .select(pl.min("timestamp"))
    .collect()
    .item()
)

assert pd.Timestamp(training_end) < holdout_start, (
    f"training window ends {training_end}, on or after the holdout opens "
    f"{holdout_start.date()}; the offline join would mix data the model may not see"
)
assert pd.Timestamp(training_start) <= pd.Timestamp(training_end), (
    f"training window runs {training_start} to {training_end}, which is backwards"
)
print(f"Offline training window {training_start} to {training_end}; serving as of {as_of_date}")

# %% [markdown]
# <a id="2-offline-training-retrieval-with-point-in-time-correctness"></a>
#
# ## 2. 通过时点正确的离线查询构建训练数据
#
# 离线连接使用决策日期观测到的特征值，以及该日期之后生成的前向收益标签。这是特征存储必须保持的契约。此处特征在交易时段 $t$ 收盘后可用，标签是下一交易时段的收益，任何持仓也不会早于下一根可交易 K 线生效。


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
def load_training_events(start: str, end: str) -> pl.DataFrame:
    labels = (
        pl.scan_parquet(CASE_DIR / "labels" / f"{PRIMARY_LABEL}.parquet")
        .filter(
            (pl.col("timestamp") >= pl.lit(pd.Timestamp(start).date()))
            & (pl.col("timestamp") <= pl.lit(pd.Timestamp(end).date()))
        )
        .select(
            pl.col("timestamp").cast(pl.Date).alias("timestamp"),
            "symbol",
            pl.col(PRIMARY_LABEL).alias("label"),
        )
        .collect()
    )
    return labels


# %%
def load_model_vintage(
    start: str | object,
    end: str | object,
    columns: list[str],
    assets: list[str] | None = None,
) -> pl.DataFrame:
    """加载该范围内各决策日期可用于服务的模型特征。

    对所有评估窗口的并集执行一次筛选，而非为每个窗口分别生成数据框后拼接：拼接会重复计算被两个窗口覆盖的日期，而且不会明确报错。使用单次筛选后，只有产物自身的重复记录可能进入结果，下方断言会拒绝这种情况。
    """
    start_date = pd.Timestamp(start).date()
    end_date = pd.Timestamp(end).date()
    clipped = [
        (fold, max(start_date, window_start), min(end_date, window_end))
        for fold, (window_start, window_end) in zip(model_folds, model_windows, strict=True)
        if window_start <= end_date and window_end >= start_date
    ]
    if not clipped:
        raise ValueError(
            f"No validation window and not the holdout covers {start}..{end}; "
            "the requested range lies outside every window this model was evaluated on"
        )
    frame = pl.scan_parquet(MODEL_BASED_PATH).filter(pl.any_horizontal(*window_terms(clipped)))
    if assets is not None:
        frame = frame.filter(pl.col("symbol").is_in(assets))
    result = frame.select(["symbol", "timestamp", *columns]).collect().sort(["timestamp", "symbol"])
    assert not result.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item(), (
        "a stock-date resolved to more than one model-based row; the evaluation windows "
        "this notebook derived are not disjoint over the requested range"
    )
    return result


# %% [markdown]
# <a id="the-two-assertions-above-are-the-governance-guard"></a>
#
# ### 上述两个断言构成治理门槛
#
# 训练窗口必须在留出集开始前结束，并且起止顺序必须正确。断言放在推导之后，而不是之前，因此也能检查手动固定的覆盖值；这正是设置断言的原因：推导出的窗口不会越过留出集，而手动填写的窗口可能会。
#
# 此处正确的防护方式是拒绝构建训练集。另一种失败方式是静默发生：离线连接悄悄纳入留出集之后的交易时段，生成看似正常的训练集，却使模型评估失去意义。

# %% [markdown]
# <a id="point-in-time-join"></a>
#
# ### 时点连接
#
# 每个训练事件由（symbol、date）及其标签构成。连接会附加日期完全相同的特征值，即该交易时段收盘后已知的值；标签则是该时段到下一时段的收益。缺少任一特征的行会被丢弃，而不是填补，并打印丢弃数量，因为静默填补数据的特征存储会掩盖自身的数据缺口。


# %%
def offline_join(events: pl.DataFrame) -> pl.DataFrame:
    assert not events.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    financial = (
        pl.scan_parquet(feature_views[0].source_path)
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .join(
            events.lazy().select(["symbol", "timestamp"]),
            on=["symbol", "timestamp"],
            how="inner",
        )
        .collect()
    )
    model_based = load_model_vintage(training_start, training_end, MODEL_FEATURES).join(
        events.select(["symbol", "timestamp"]), on=["symbol", "timestamp"], how="inner"
    )
    joined = (
        events.join(financial, on=["symbol", "timestamp"], how="left")
        .join(model_based, on=["symbol", "timestamp"], how="left")
        .sort(["timestamp", "symbol"])
    )
    assert joined.height == events.height
    assert not joined.select(pl.struct("symbol", "timestamp").is_duplicated().any()).item()
    return joined.drop_nulls(FINANCIAL_FEATURES + MODEL_FEATURES)


training_events = load_training_events(training_start, training_end)
offline_training_set = offline_join(training_events)

print(f"Training events:      {training_events.height:,}")
print(f"Offline joined rows:  {offline_training_set.height:,}")
print(f"Excluded incomplete:  {training_events.height - offline_training_set.height:,}")
offline_training_set.head(5)

# %% [markdown]
# <a id="3-retrieve-the-same-features-the-way-a-live-system-would"></a>
#
# ## 3. 按实时系统的方式检索相同特征
#
# 上方离线连接按精确日期查询，因为它知道需要哪些交易时段。
# 实时系统则只有一个当前时点，需要每个标的在该时点或之前最近的值。
# 这就是 **as-of** 查询，它对同一批表执行的是另一种查询。
#
# 查询方式必须不同，但结果必须相同。请求离线连接覆盖的日期时，as-of 查询必须返回连接附加的确切特征；否则模型服务时使用的就是它训练时从未见过的特征。第 4 节会衡量规则错开一个交易时段的代价。


# %%
def sample_assets(n_assets: int) -> list[str]:
    from data import load_us_equities

    rank_from = pd.Timestamp(training_end).date() - pd.Timedelta(days=LIQUIDITY_RANK_DAYS)
    prices = load_us_equities(start_date=training_start, end_date=training_end)
    universe = (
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
    )
    return universe.get_column("symbol").to_list()


# %% [markdown]
# <a id="latest-known-snapshot"></a>
#
# ### 最新已知快照
#
# 选取截止时点之前及恰好在该时点的数据，排序后保留每个标的的最后一行。关键控制是 `<=`：若使用 `<`，会排除当前交易时段自身的值；若使用 `>`，则是第 4 节中的错误做法。


# %%
def latest_snapshot(
    source_path: Path, as_of_date: str, assets: list[str], columns: list[str]
) -> pl.DataFrame:
    cutoff = pd.Timestamp(as_of_date).date()
    return (
        pl.scan_parquet(source_path)
        .filter((pl.col("timestamp") <= pl.lit(cutoff)) & pl.col("symbol").is_in(assets))
        .select(["symbol", "timestamp", *columns])
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .tail(1)
        .collect()
    )


# %%
def latest_model_snapshot(as_of_date: str, assets: list[str]) -> pl.DataFrame:
    start = holdout_start if pd.Timestamp(as_of_date) >= holdout_start else pd.Timestamp(as_of_date)
    panel = load_model_vintage(start, as_of_date, MODEL_FEATURES, assets)
    return panel.group_by("symbol").tail(1).sort("symbol")


sampled_assets = sample_assets(N_SAMPLE_ASSETS)
online_financial = latest_snapshot(
    feature_views[0].source_path, as_of_date, sampled_assets, FINANCIAL_FEATURES
)
online_model = latest_model_snapshot(as_of_date, sampled_assets)
online_snapshot = online_financial.join(online_model, on=["symbol", "timestamp"], how="inner").sort(
    "symbol"
)

# %% [markdown]
# <a id="online-snapshot"></a>
#
# ### 在线快照

# %%
online_snapshot

# %% [markdown]
# <a id="4-measure-what-one-session-of-look-ahead-costs"></a>
#
# ## 4. 衡量前瞻一个交易时段的代价
#
# 此处测量的故障只涉及一个比较运算符。上方的 `latest_snapshot` 取截止时点及之前的最后一行；下方的 `leaked_snapshot` 则取其后的第一行。对应代码分别使用 `<=` 和 `>`；在生产环境中，这相当于服务路径读取表中最新一行，却不检查该值当时是否可知——例如批处理任务今晚写入明天的特征，而服务查询没有过滤它们。
#
# 错开一个交易时段是这种错误的最小形式。下方比较展示了它对特征向量的影响。


# %%
def leaked_snapshot(as_of_date: str, assets: list[str]) -> pl.DataFrame:
    cutoff = pd.Timestamp(as_of_date).date()
    future_end = min(
        (pd.Timestamp(cutoff) + pd.Timedelta(days=SKEW_SEARCH_DAYS)).date(), holdout_end.date()
    )
    financial = (
        pl.scan_parquet(feature_views[0].source_path)
        .filter((pl.col("timestamp") > pl.lit(cutoff)) & pl.col("symbol").is_in(assets))
        .select(["symbol", "timestamp", *FINANCIAL_FEATURES])
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .head(1)
    )
    model_based = (
        load_model_vintage(cutoff, future_end, MODEL_FEATURES, assets)
        .lazy()
        .filter(pl.col("timestamp") > pl.lit(cutoff))
        .sort(["symbol", "timestamp"])
        .group_by("symbol")
        .head(1)
    )
    return (
        financial.join(model_based, on=["symbol", "timestamp"], how="inner")
        .collect()
        .sort("symbol")
    )


future_snapshot = leaked_snapshot(as_of_date, sampled_assets)
comparison = (
    online_snapshot.rename({col: f"{col}_correct" for col in FINANCIAL_FEATURES + MODEL_FEATURES})
    .join(
        future_snapshot.rename(
            {col: f"{col}_leaked" for col in FINANCIAL_FEATURES + MODEL_FEATURES}
        ),
        on="symbol",
        how="inner",
    )
    .to_pandas()
)

# %%
skew_rows = []
for column in FINANCIAL_FEATURES + MODEL_FEATURES:
    skew_rows.append(
        {
            "feature": column,
            "mean_abs_delta": np.abs(
                comparison[f"{column}_leaked"] - comparison[f"{column}_correct"]
            ).mean(),
            "max_abs_delta": np.abs(
                comparison[f"{column}_leaked"] - comparison[f"{column}_correct"]
            ).max(),
        }
    )
skew_table = pd.DataFrame(skew_rows).sort_values("mean_abs_delta", ascending=False)
skew_table

# %%
largest_skew = skew_table.iloc[0]
display(
    Markdown(
        f"Serving one session late moves every feature. `{largest_skew['feature']}` moves "
        f"most, by {largest_skew['mean_abs_delta']:.4g} on average across the sampled names. "
        "Whether a given size matters depends on the model; that any of them move is the "
        "point, because a model trained on the first vector is being served the second."
    )
)

# %% [markdown]
# <a id="5-record-where-each-view-came-from"></a>
#
# ## 5. 记录各视图的来源
#
# 只列出特征名称的注册表说明了有哪些特征。服务值看起来不对时，操作者需要知道的是它的来源：来自哪个文件、包含多少行、日期范围是什么，以及实体—时间戳键有多少个不同值。最后一项很重要，因为行数多于键的数量意味着同一个键存在多个值，此时存储返回哪个答案取决于它选中了哪一个。

# %%
lineage_rows = []
for spec in feature_views:
    stats = (
        pl.scan_parquet(spec.source_path)
        .select(
            pl.len().alias("rows"),
            pl.min("timestamp").alias("min_date"),
            pl.max("timestamp").alias("max_date"),
            pl.struct("symbol", "timestamp").n_unique().alias("unique_keys"),
        )
        .collect()
        .row(0)
    )
    lineage_rows.append(
        {
            "feature_view": spec.name,
            "rows": stats[0],
            "start": pd.Timestamp(stats[1]).date(),
            "end": pd.Timestamp(stats[2]).date(),
            "unique_keys": stats[3],
            "features": ", ".join(spec.feature_columns),
        }
    )
lineage_table = pd.DataFrame(lineage_rows)
lineage_table

# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
ordered = skew_table.iloc[::-1]
ax.barh(ordered["feature"], ordered["mean_abs_delta"], color=COLORS["negative"])
add_message_title(
    ax,
    "Feature change under a one-session serving error",
    subtitle=f"Mean absolute difference across {N_SAMPLE_ASSETS} names, as of {as_of_date}",
)
ax.set_xlabel("Absolute difference in feature value")
show_with_alt(
    fig,
    "Horizontal bar chart, one bar per feature, sorted with the largest at the top. Each "
    "bar is the mean absolute difference between the feature value a correct as-of "
    "retrieval returns and the value the next-session retrieval returns.",
)

# %% [markdown]
# 由于特征的尺度不同，柱形采用不同的数值范围：相对强弱指数介于 0 到 100，而年化波动率是较小的小数。因此图表比较的是每项特征变化了多少，并不直接比较它们的数值大小。靠近坐标轴的柱形并非零值——上表给出了具体大小——这正说明一个错误的比较运算符会改变整个特征向量，而非单个特征。

# %% [markdown]
# 特征存储强制执行的契约可以概括为三点：离线连接使用各决策时间戳已知的特征值；在线查询按相同规则获取决策时点最新已知的值；注册表记录两者的来源。Feast 会自动完成这三项工作，`05b_feast_live` 将展示这一点；理解这些契约很重要，因为时间戳列配置错误时，存储自动化的也会是错误逻辑。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 特征表需要实体键、事件时间戳和生存时间，才能正确提供特征。前两者使时点连接成为可能；第三者则确保缺失行会报错，而非返回过时值。
# 2. 训练和服务会对同一数据执行不同查询：按精确日期连接，以及获取不晚于当前时点的最新值。关键是让二者一致；不一致就称为训练—服务偏差。
# 3. 直接测量偏差，而非仅凭推理判断。前瞻一个交易时段是此类错误的最小形式，却足以改变每个特征；代码中更大的前瞻错误看起来也不会明显不同。
# 4. 在构建训练集时守住留出集边界，并在越界时拒绝构建。静默纳入模型不可见时段的连接会生成看似正常的训练集，却使评估失去意义。
# 5. 按视图记录数据血缘，包括不同实体—时间戳键的数量。行数多于键数意味着一个键对应多个值，此时存储返回哪个答案取决于其偶然选中的值。
#
# **已知限制**
#
# - 此处基于特征向量测量偏差，而非测量模型如何使用这些特征。模型几乎不用的特征即使大幅变化，影响也可能小于模型依赖特征的轻微变化；本例未对特征加权。
# - 单个日期上的八个标的足以展示该错误会影响每项特征，但不能据此估计其他日期的误差幅度。
# - 生存时间仅作声明，并未强制执行：这些查询按日期筛选，而非根据 TTL 检查数据是否过时。真实存储会拒绝陈旧读取。
# - 此处的离线存储是直接读取的两个 Parquet 文件。生产环境的存储还会增加用于服务的在线键值层，而两层之间的一致性是另一个问题，本例未涵盖。
#
# **下一步**：参见 `05b_feast_live`，了解如何使用 Feast 自动化同一工作流；或参见 `06_mlflow_experiments` 了解实验跟踪。
