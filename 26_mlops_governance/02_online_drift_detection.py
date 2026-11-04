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
# <a id="online-drift-detection-on-real-validation-streams"></a>
#
# # 在真实验证序列上进行在线漂移检测
#
# **第 26 章：MLOps 与治理**
# **Docker 镜像**：`ml4t`
# **书中位置**：第 26 章第 26.3 节
# **前置条件**：阅读 [`01_drift_monitoring`](01_drift_monitoring.ipynb) 了解漂移基础，并完成第 25 章的部署验证。
#
# **学习目标**：
# - 在实盘误差序列上运行两个序贯漂移检测器：针对预测误差的双窗口均值变化检验，以及采用漂移检测方法思路的坏日频率监控器。
# - 根据校准期设定每个检测器的灵敏度，使告警判定标准在监控期开始前就已固定。
# - 使用独立的市场波动程度指标对照每次告警，从而判断告警聚集可能表示市场条件变化，而非模型衰退。
# - 测量每个检测器相对于剧烈波动事件的提前或滞后时间，并保留正负号，因为过早和过晚告警代表不同故障。
#
# *序贯*检测器每次读取一个观测，并在每次读取后判断目前看到的序列是否仍像校准时的序列。这正是生产监控的形式：问题每天出现一次，也没有另一组样本可供比较。
#
# 这里使用的是真实序列。`us_equities_panel` 保存了线性模型网格的验证预测，因此 Notebook 会跟踪其中两个配置在一个日历年内的表现，并考察检测器会多频繁地提示交易团队误差序列正在变化。本 Notebook 不读取留出窗口。

# %%
"""在真实验证序列上进行在线漂移检测：检测一整年预测误差的序贯变化。"""

# %% [markdown]
# <a id="settings"></a>
#
# ## 设置
#
# **监控范围。** `VALIDATION_START` 和 `VALIDATION_END` 界定检测器运行的年份，`CALIBRATION_DAYS` 将其分开：前一段用于校准检测器，不产生告警；其余时段用于监控。在同一批数据上校准并监控，会让检测器针对本应发现的变化自行调参。63 个交易时段约为一个季度，足以使坏日比例的均值相对稳定。
#
# `OLS_CONFIG` 和 `RIDGE_CONFIG` 使用注册表中保存的名称，指定案例研究线性模型网格中的两个配置，而不是使用预测哈希。哈希按内容寻址，案例研究重新拟合时会变化；配置名称则不会。这两个配置分别是未惩罚拟合和强惩罚拟合，选择它们是为了确保两个误差序列确实不同：该网格中相邻惩罚值产生的预测在小数点后五位都一致；若在两个相同序列上比较检测器行为，看起来会得到结果，实际上只是数据构造造成的假象。下方的检查会断言两者不同。
#
# **监控哪些标的。** `TOP_N_LIQUID` 保留交易最活跃的标的，并根据监控窗口之前一年的交易情况排序，因此排序不会使用窗口内的信息。`MIN_ASSETS_PER_DATE` 是保持横截面统计有意义所需的单个交易时段最少标的数：只有两三个标的时，日频秩相关按构造只能为正一或负一，检测器报告的结果就会受连接后碰巧留下多少标的影响。
#
# **检测器的灵敏度。** `ADWIN_WINDOW` 设定均值变化检测器两个窗口各自包含的交易时段数；`ADWIN_SENSITIVITY` 设定两个窗口的均值必须相差多少个合并标准误；`ADWIN_COOLDOWN` 则设定一次告警后暂停告警的时长，使持续的单次变化只产生一条告警，而非连续多条。
#
# `DDM_MIN_SAMPLES` 是坏日监控器在发出告警前必须观察的交易时段数。`DDM_WARNING_SIGMA` 和 `DDM_DRIFT_SIGMA` 分别设定当前坏日比例超过历史最低坏日比例多少个标准误时，发出警告和判定漂移；两个标准误是常用设置，但与任何每日重复执行的检验一样，它仅凭随机波动就会频繁触发，因此告警应被视为待审查队列，而非结论。
#
# `BAD_DAY_MARGIN` 和 `BAD_DAY_FLOOR` 决定哪些交易时段计为坏日。若超过半数方向判断错误，或坏日表现比校准期自身的平均值差出设定幅度（以更严格的条件为准），该时段就计为坏日。设置下限是因为若模型在校准期本来就经常判断错误，它可能只要维持原状就达到判定标准。
#
# **市场波动代理指标。** `STRESS_VOL_WINDOW` 是滚动波动率的窗口宽度；`STRESS_QUANTILE` 是校准年份自身分布中的分位点，超过它的市场状态就计为剧烈波动。阈值在上一年数据上校准后固定，才能使其标出的区间成为实际事件，而非对监控年份的重新描述。

# %% tags=["parameters"]
CASE_STUDY_ID = "us_equities_panel"
PRIMARY_LABEL = "fwd_ret_1d"
VALIDATION_START = "2015-01-01"
VALIDATION_END = "2015-12-31"
CALIBRATION_DAYS = 63
OLS_CONFIG = "ols"
RIDGE_CONFIG = "ridge_a1000000.0"
TOP_N_LIQUID = 200
MIN_ASSETS_PER_DATE = 10
ADWIN_WINDOW = 21
ADWIN_SENSITIVITY = 1.4
ADWIN_COOLDOWN = 21
DDM_MIN_SAMPLES = 20
DDM_WARNING_SIGMA = 1.5
DDM_DRIFT_SIGMA = 2.0
BAD_DAY_MARGIN = 0.01
BAD_DAY_FLOOR = 0.52
STRESS_VOL_WINDOW = 21
STRESS_QUANTILE = 0.80
TRADING_DAYS_PER_YEAR = 252
MIN_MONITORED_SESSIONS = 240

# %%
import math
import warnings
from dataclasses import dataclass

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

from utils.paths import get_case_study_dir
from utils.style import COLORS, FIGSIZE, add_message_title, format_pct_axis, show_with_alt

# 按警告类别指定，而不一概忽略：直接屏蔽所有警告，也会隐藏读者需要看到的收敛和数值警告。
warnings.filterwarnings("ignore", category=FutureWarning, module="polars")

DETECTOR_MEAN_SHIFT = "Two-window mean shift"
DETECTOR_BAD_DAY = "Bad-day frequency"

CASE_DIR = get_case_study_dir(CASE_STUDY_ID)
REGISTRY_DB = CASE_DIR / "run_log" / "registry.db"

# 两个序列始终使用配置名称标记，因此图例和检测器摘要行的名称一致。
MODEL_OLS = f"linear/{OLS_CONFIG}"
MODEL_RIDGE = f"linear/{RIDGE_CONFIG}"

print("Online Drift Detection on Real Validation Streams")
print("=" * 60)

# %% [markdown]
# <a id="1-build-a-real-chronological-error-stream"></a>
#
# ## 1. 构建真实的时间序列误差流
#
# 将序列限制为上一年交易最活跃的 200 个标的，使检测器行为反映合理的执行范围，而非完整研究面板。


# %%
def get_liquid_universe(top_n: int) -> pl.DataFrame:
    """按监控年份之前一年的平均美元成交额选出的前 *top_n* 个标的。"""
    from data import load_us_equities

    ranking_end = pd.Timestamp(VALIDATION_START) - pd.Timedelta(days=1)
    ranking_start = ranking_end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
# 在排序窗口前增加足够的历史数据，以计算滚动均值。
    load_start = ranking_start - pd.Timedelta(days=90)
    prices = load_us_equities(
        start_date=load_start.date().isoformat(), end_date=ranking_end.date().isoformat()
    )
    return (
        prices.lazy()
        .sort("symbol", "timestamp")
        .with_columns((pl.col("adj_close") * pl.col("adj_volume")).alias("dollar_volume"))
        .with_columns(
            pl.col("dollar_volume")
            .rolling_mean(STRESS_VOL_WINDOW)
            .over("symbol")
            .alias("avg_dollar_volume")
        )
        .filter(
            (pl.col("timestamp") >= pl.lit(ranking_start.date()))
            & (pl.col("timestamp") <= pl.lit(ranking_end.date()))
        )
        .group_by("symbol")
        .agg(pl.col("avg_dollar_volume").mean().alias("mean_dollar_volume"))
        .sort("mean_dollar_volume", descending=True)
        .head(top_n)
        .select("symbol")
        .collect()
    )


# %% [markdown]
# <a id="look-up-each-configurations-predictions-in-the-registry"></a>
#
# ### 在注册表中查找每个配置的预测
#
# 注册表使用生成预测集内容的哈希寻址，因此案例研究重新拟合后，即使配置没有变化，哈希也会变化。配置名称在重新拟合之间保持稳定，所以本 Notebook 固定使用配置名称，再查找对应哈希。


# %%
def resolve_prediction_hash(config_name: str) -> str:
    """注册表中某个线性配置对应的验证集预测哈希。"""
    import sqlite3

    with sqlite3.connect(REGISTRY_DB) as conn:
        found = conn.execute(
            "SELECT ps.prediction_hash FROM training_runs tr "
            "JOIN prediction_sets ps ON tr.training_hash = ps.training_hash "
            "WHERE tr.family = 'linear' AND tr.label = ? AND tr.config_name = ? "
            "AND ps.split = 'validation' ORDER BY tr.created_at DESC LIMIT 1",
            (PRIMARY_LABEL, config_name),
        ).fetchone()
    if found is None:
        raise RuntimeError(
            f"{CASE_STUDY_ID} has no validation prediction set for linear/{config_name} "
            f"on {PRIMARY_LABEL}."
        )
    prediction_hash = str(found[0])
    if not (
        CASE_DIR / "run_log" / "predictions" / prediction_hash / "predictions.parquet"
    ).exists():
        raise RuntimeError(
            f"linear/{config_name} is registered as {prediction_hash} but its predictions "
            "have not been written to disk."
        )
    return prediction_hash


# %% [markdown]
# <a id="load-predictions-from-a-content-addressed-hash"></a>
#
# ### 从内容寻址哈希加载预测


# %%
def _load_predictions_from_hash(run_hash: str, model_label: str) -> pl.LazyFrame:
    """使用标准注册表加载器，根据运行哈希加载预测。"""
    from case_studies.utils.registry import read_predictions

    df = read_predictions(CASE_STUDY_ID, run_hash)
    return df.lazy().select(
        pl.col("timestamp").cast(pl.Date).alias("timestamp"),
        pl.col("symbol"),
        pl.col("y_score").alias("score"),
        pl.col("y_true").alias("actual"),
        pl.lit(model_label).alias("model"),
    )


# %% [markdown]
# <a id="assemble-the-prediction-stream"></a>
#
# ### 组装预测序列
#
# 将两个配置的预测堆叠到同一数据框中，筛选监控年份和流动性标的范围，并标记配置名称。
#
# 返回数据前会运行两项检查，避免比较表面正常、实际为空。第一项检查两个配置是否都通过筛选：日期筛选或标的范围连接可能清空某个序列，导致剩余组上的检查通过，但 Notebook 实际上是在拿一个模型和空数据比较。第二项检查横截面宽度。下方每个检测器都读取按每个交易时段所含标的计算的统计量；一个序列即使覆盖全年的每个交易时段，每个时段也可能只有少数标的，因此仅有交易时段覆盖并不能证明这些统计量有意义。


# %%
def load_validation_predictions() -> pl.DataFrame:
    liquid_universe = get_liquid_universe(TOP_N_LIQUID).lazy()
    start_date = pd.Timestamp(VALIDATION_START).date()
    end_date = pd.Timestamp(VALIDATION_END).date()
    date_filter = (pl.col("timestamp") >= pl.lit(start_date)) & (
        pl.col("timestamp") <= pl.lit(end_date)
    )

    streams = [
        _load_predictions_from_hash(resolve_prediction_hash(config_name), model_name)
        .filter(date_filter)
        .join(liquid_universe, on="symbol", how="inner")
        for config_name, model_name in ((OLS_CONFIG, MODEL_OLS), (RIDGE_CONFIG, MODEL_RIDGE))
    ]
    stream = pl.concat(streams).collect().sort(["model", "timestamp", "symbol"])
    present = set(stream["model"].unique().to_list())
    if present != {MODEL_OLS, MODEL_RIDGE}:
        raise ValueError(
            f"Expected both prediction streams, got {sorted(present)}. The date filter "
            f"or the liquid-universe join removed one entirely."
        )
    breadth = stream.group_by(["model", "timestamp"]).agg(
        pl.col("symbol").n_unique().alias("n_assets")
    )

    if breadth["n_assets"].min() < MIN_ASSETS_PER_DATE:
        worst = breadth.sort("n_assets").row(0, named=True)
        raise ValueError(
            f"{worst['model']} carries {worst['n_assets']} assets on "
            f"{worst['timestamp']:%Y-%m-%d}, below the {MIN_ASSETS_PER_DATE} a "
            f"cross-sectional statistic needs. The prediction streams and the liquid "
            f"universe they are joined to are not covering the same names."
        )
    return stream


# %%
validation_predictions = load_validation_predictions()
validation_predictions.group_by("model").len()

# %% [markdown]
# <a id="confirm-both-streams-cover-the-same-year"></a>
#
# ### 确认两个序列覆盖同一年份
#
# 若两个检测器覆盖的日期范围不同，比较就不成立。这些断言确保两个序列起止日期相同，并共同覆盖一个完整交易年；对美国股票而言，约为 252 个交易时段。

# %%
coverage = validation_predictions.group_by("model").agg(
    pl.min("timestamp").alias("start"),
    pl.max("timestamp").alias("end"),
    pl.n_unique("timestamp").alias("sessions"),
)
assert coverage.get_column("start").n_unique() == 1
assert coverage.get_column("end").n_unique() == 1
assert coverage.get_column("sessions").min() >= MIN_MONITORED_SESSIONS
observed_start = pd.Timestamp(coverage.get_column("start").item(0))
observed_end = pd.Timestamp(coverage.get_column("end").item(0))
assert observed_start.year == pd.Timestamp(VALIDATION_START).year
assert observed_end >= pd.Timestamp(VALIDATION_END) - pd.Timedelta(days=7)
coverage

# %% [markdown]
# <a id="date-each-error-by-when-the-desk-could-have-known-it"></a>
#
# ### 按交易团队能够获知误差的时间为误差标注日期
#
# 在一个交易时段做出的预测，要用下一交易时段的收益评分，因此只有等到下一交易时段收盘后才能知道误差。若将误差日期标为预测产生的交易时段，所有告警都会比交易团队实际能够发出的时间早一个交易时段，Notebook 后续的领先/滞后测量也会继承这一偏移。因此，每项误差都会前移到结果可用的交易时段；下方所有统计量均按该日期索引。

# %%
from data import load_us_equities

availability_end = (pd.Timestamp(VALIDATION_END) + pd.Timedelta(days=7)).date().isoformat()
sessions = (
    load_us_equities(start_date=VALIDATION_START, end_date=availability_end)
    .select(pl.col("timestamp").cast(pl.Date))
    .unique()
    .sort("timestamp")
)
availability = (
    sessions.rename({"timestamp": "prediction_timestamp"})
    .with_columns(timestamp=pl.col("prediction_timestamp").shift(-1))
    .drop_nulls("timestamp")
)
daily_errors = (
    validation_predictions.group_by(["model", "timestamp"])
    .agg(
        ((pl.col("actual") - pl.col("score")) ** 2).mean().alias("mse"),
        ((pl.col("score") * pl.col("actual")) <= 0).mean().alias("direction_error_rate"),
        pl.corr("score", "actual").alias("ic"),
        pl.len().alias("n_assets"),
    )
    .sort(["model", "timestamp"])
    .rename({"timestamp": "prediction_timestamp"})
    .join(availability, on="prediction_timestamp", how="inner")
    .to_pandas()
)
daily_errors["timestamp"] = pd.to_datetime(daily_errors["timestamp"])
daily_errors["prediction_timestamp"] = pd.to_datetime(daily_errors["prediction_timestamp"])
assert (daily_errors["timestamp"] > daily_errors["prediction_timestamp"]).all()
daily_errors.head()

# %% [markdown]
# <a id="confirm-the-two-configurations-produce-different-streams"></a>
#
# ### 确认两个配置生成的序列不同
#
# 如果两个模型序列相同，跨序列比较检测器就毫无意义。收缩强度是连续变量，此网格中相邻惩罚值产生的预测可在小数点后多位一致，因此注册表中的两条配置记录在实际中可能仍对应同一序列。这里检查坏日比例，因为频率监控器读取的就是该指标；在具有实际意义的一部分监控时段中，两者的坏日比例必须不同。

# %%
_paired = daily_errors.pivot(
    index="timestamp", columns="model", values="direction_error_rate"
).dropna()
_sessions_differing = int((_paired[MODEL_OLS] != _paired[MODEL_RIDGE]).sum())
assert _sessions_differing >= len(_paired) // 2, (
    f"{MODEL_OLS} and {MODEL_RIDGE} disagree on only {_sessions_differing} of "
    f"{len(_paired)} sessions. They are one stream under two names, and any difference "
    "the detectors report between them is an artifact."
)
print(
    f"Bad-day rates differ on {_sessions_differing} of {len(_paired)} monitored sessions; "
    f"correlation {_paired[MODEL_OLS].corr(_paired[MODEL_RIDGE]):.3f}"
)

# %% [markdown]
# <a id="2-measure-how-turbulent-the-market-was-independently-of-the-model"></a>
#
# ## 2. 独立于模型测量市场波动程度
#
# 实盘交易没有标记市场条件何时变化的标签，因此无法用该标签检查告警。可以使用的是市场本身的度量。这里采用流动性标的范围中位数日收益的滚动标准差，并进行年化；当整个横截面的波动增大时，该指标会上升。
#
# 区分剧烈波动与普通状态的阈值，在监控年份开始前，基于上一年自身分布的高分位点固定下来。事先固定阈值，才能使其标出的区间代表真实事件；若在监控年份内设阈值，它就只是当年分布的一个分位点，无论实际发生了什么，都会标出同样比例的时段。

# %%
market_history = (
    load_us_equities(
        start_date=(pd.Timestamp(VALIDATION_START) - pd.DateOffset(years=1) - pd.Timedelta(days=60))
        .date()
        .isoformat(),
        end_date=VALIDATION_END,
    )
    .sort("symbol", "timestamp")
    .with_columns(returns=pl.col("adj_close").pct_change().over("symbol"))
    .drop_nulls("returns")
    .select(pl.col("timestamp").cast(pl.Date).alias("timestamp"), "symbol", "returns")
    .join(get_liquid_universe(TOP_N_LIQUID), on="symbol", how="inner")
    .group_by("timestamp")
    .agg(pl.col("returns").median().alias("market_return"), pl.len().alias("n_assets"))
    .sort("timestamp")
    .to_pandas()
)
market_history["timestamp"] = pd.to_datetime(market_history["timestamp"])
ROLLING_VOL = f"rolling_vol_{STRESS_VOL_WINDOW}d"
market_history[ROLLING_VOL] = market_history["market_return"].rolling(
    STRESS_VOL_WINDOW, min_periods=STRESS_VOL_WINDOW
).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
CALIBRATION_YEAR = pd.Timestamp(VALIDATION_START).year - 1
MONITORED_YEAR = pd.Timestamp(VALIDATION_START).year
calibration_market = market_history[market_history["timestamp"].dt.year == CALIBRATION_YEAR]
stress_threshold = calibration_market[ROLLING_VOL].quantile(STRESS_QUANTILE)
market_history["stress_regime"] = market_history[ROLLING_VOL] >= stress_threshold
market_history["stress_start"] = market_history["stress_regime"] & ~market_history[
    "stress_regime"
].shift(fill_value=False)
monitored_market = market_history[market_history["timestamp"].dt.year == MONITORED_YEAR].copy()
stress_starts = monitored_market.loc[monitored_market["stress_start"], "timestamp"].tolist()

print(
    f"Turbulence threshold, calibrated on {CALIBRATION_YEAR}: {stress_threshold:.1%} "
    f"annualized {STRESS_VOL_WINDOW}-session volatility"
)
print("Turbulent episodes begin on:", [d.date() for d in stress_starts])

# %% [markdown]
# <a id="3-two-sequential-detectors"></a>
#
# ## 3. 两种序贯检测器
#
# 下方完整写出两个检测器，是为了展示它们实际检验的内容。生产系统会使用库实现；计算方法相同，而且篇幅足够短，便于阅读。
#
# 两种检测器针对同一序列提出不同问题。第一种监测误差的*幅度*：它维护两个相邻窗口，当两窗口均值之间的差距超过抽样噪声可解释的范围时发出告警。第二种监测坏时段的*频率*：它跟踪表现低于固定标准的时段比例；当该比例比历史最低值高出设定的标准误数时发出告警。模型误差只在少数几天增大时，第一种会触发；模型在许多天里略微更常出错时，第二种会触发。


# %%
class TwoWindowMeanShift:
    """当序列的两个相邻窗口均值相差显著时发出告警。

    每个观测都会追加到滚动历史中。序列包含两个完整窗口后，检测器会用均值差的合并标准误进行比较；这与双样本 t 检验使用的统计量相同。告警后，检测器会在 *cooldown_days* 内保持静默，因此一次持续变化只产生一条告警，而不会随着变化经过各个窗口而连续产生多条告警。
    """

    def __init__(
        self,
        window_size: int = ADWIN_WINDOW,
        sensitivity: float = ADWIN_SENSITIVITY,
        cooldown_days: int = ADWIN_COOLDOWN,
    ):
        self.window_size = window_size
        self.sensitivity = sensitivity
        self.cooldown_days = cooldown_days
        self.window: list[float] = []
        self.cooldown_remaining = 0

    def update(self, value: float) -> bool:
        self.window.append(float(value))
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return False
        if len(self.window) < self.window_size * 2:
            return False

        recent = np.asarray(self.window[-self.window_size :], dtype=float)
        prior = np.asarray(self.window[-self.window_size * 2 : -self.window_size], dtype=float)
        pooled = np.sqrt(prior.var(ddof=1) / len(prior) + recent.var(ddof=1) / len(recent) + 1e-12)
        if pooled == 0:
            return False
        stat = abs(recent.mean() - prior.mean()) / pooled
        if stat >= self.sensitivity:
            self.cooldown_remaining = self.cooldown_days
            return True
        return False


# %% [markdown]
# <a id="the-bad-day-frequency-monitor"></a>
#
# ### 坏日频率监控器
#
# 该方法沿用 Gama 等人提出的漂移检测方法，原本用于逐个读取带标签样本的分类器。这里每次读取一个交易时段，二元结果表示该时段是否为坏日。
#
# 该方法会保留历史上观察到的最低错误率加标准误，并将其视为序列的最佳状态，再将当前错误率与之比较。随着交易时段累积，标准误会缩小，因此错误率的同一绝对增幅在序列后段比前段更容易达到显著；这正是预期行为：第一月出现的异常时段，不如第六月出现相同异常时段所提供的证据充分。


# %%
class BadDayFrequencyMonitor:
    """当坏日比例高于其历史最低水平时发出告警。"""

    def __init__(
        self,
        min_samples: int = DDM_MIN_SAMPLES,
        warning_level: float = DDM_WARNING_SIGMA,
        drift_level: float = DDM_DRIFT_SIGMA,
    ):
        self.min_samples = min_samples
        self.warning_level = warning_level
        self.drift_level = drift_level
        self.reset()

    def reset(self) -> None:
        self.n_samples = 0
        self.n_errors = 0
        self.p_min = float("inf")
        self.s_min = float("inf")

    def update(self, error: bool) -> str:
        self.n_samples += 1
        self.n_errors += int(error)
        if self.n_samples < self.min_samples:
            return "normal"

        p = self.n_errors / self.n_samples
        s = math.sqrt(max(p * (1 - p) / self.n_samples, 1e-12))
        if p + s < self.p_min + self.s_min:
            self.p_min, self.s_min = p, s

        if p + s >= self.p_min + self.drift_level * self.s_min:
            return "drift"
        if p + s >= self.p_min + self.warning_level * self.s_min:
            return "warning"
        return "normal"


# %% [markdown]
# <a id="detector-summary-record"></a>
#
# ### 检测器摘要记录


# %%
@dataclass
class DetectorSummary:
    model: str
    detector: str
    alert_count: int
    first_alert: str | None
    median_lag_days: float | None


# %% [markdown]
# <a id="measure-signed-leadlag-of-alerts-vs-stress-regimes"></a>
#
# ### 测量告警相对于剧烈波动状态的有符号领先/滞后
#
# 滞后值为正表示剧烈波动事件发生在告警之后（检测器领先于状态变化）；为负表示状态变化已经开始后才发出告警。只看绝对距离会丢失方向信息。


# %%
def nearest_stress_lag(
    alert_dates: list[pd.Timestamp], stress_dates: list[pd.Timestamp]
) -> float | None:
    if not alert_dates or not stress_dates:
        return None
    lags: list[int] = []
    for alert_date in alert_dates:
        nearest_stress = min(
            stress_dates, key=lambda stress_date: abs((alert_date - stress_date).days)
        )
        # 滞后值为正表示告警后才发生压力事件（检测器领先）；为负表示压力状态已开始后才发出告警（检测器滞后）。
        lags.append((nearest_stress - alert_date).days)
    return float(np.median(lags)) if lags else None


# %% [markdown]
# <a id="run-both-detectors-on-each-model-stream"></a>
#
# ### 在每个模型序列上运行两个检测器


# %%
def run_adwin_stream(
    model_name: str, calibration: pd.DataFrame, monitoring: pd.DataFrame
) -> tuple[list[pd.Timestamp], list[dict[str, object]]]:
    detector = TwoWindowMeanShift()
    for row in calibration.itertuples(index=False):
        detector.update(float(row.mse))
    dates: list[pd.Timestamp] = []
    alerts: list[dict[str, object]] = []
    for row in monitoring.itertuples(index=False):
        if detector.update(float(row.mse)):
            dates.append(row.timestamp)
            alerts.append(
                {
                    "timestamp": row.timestamp,
                    "model": model_name,
                    "detector": DETECTOR_MEAN_SHIFT,
                    "value": row.mse,
                }
            )
    return dates, alerts


# %%
def run_ddm_stream(
    model_name: str,
    calibration: pd.DataFrame,
    monitoring: pd.DataFrame,
) -> tuple[list[pd.Timestamp], list[dict[str, object]]]:
    threshold = max(calibration["direction_error_rate"].mean() + BAD_DAY_MARGIN, BAD_DAY_FLOOR)
    detector = BadDayFrequencyMonitor()
    for row in calibration.itertuples(index=False):
        detector.update(bool(row.direction_error_rate > threshold))
    dates: list[pd.Timestamp] = []
    alerts: list[dict[str, object]] = []
    for row in monitoring.itertuples(index=False):
        status = detector.update(bool(row.direction_error_rate > threshold))
        if status == "drift":
            dates.append(row.timestamp)
            alerts.append(
                {
                    "timestamp": row.timestamp,
                    "model": model_name,
                    "detector": DETECTOR_BAD_DAY,
                    "value": row.direction_error_rate,
                }
            )
            detector.reset()
    return dates, alerts


# %%
def run_detectors(daily_errors, stress_starts):
    """在每个模型的误差序列上运行两种检测器。"""
    detector_records: list[DetectorSummary] = []
    alert_history: list[dict[str, object]] = []

    for model_name, model_frame in daily_errors.groupby("model"):
        model_frame = model_frame.sort_values("timestamp").reset_index(drop=True)
        calibration = model_frame.iloc[:CALIBRATION_DAYS]
        monitoring = model_frame.iloc[CALIBRATION_DAYS:]
        assert len(calibration) == CALIBRATION_DAYS and not monitoring.empty
        adwin_dates, adwin_alerts = run_adwin_stream(model_name, calibration, monitoring)
        ddm_drift_dates, ddm_alerts = run_ddm_stream(model_name, calibration, monitoring)
        alert_history.extend(adwin_alerts + ddm_alerts)

        detector_records.extend(
            [
                DetectorSummary(
                    model=model_name,
                    detector=DETECTOR_MEAN_SHIFT,
                    alert_count=len(adwin_dates),
                    first_alert=adwin_dates[0].date().isoformat() if adwin_dates else None,
                    median_lag_days=nearest_stress_lag(adwin_dates, stress_starts),
                ),
                DetectorSummary(
                    model=model_name,
                    detector=DETECTOR_BAD_DAY,
                    alert_count=len(ddm_drift_dates),
                    first_alert=ddm_drift_dates[0].date().isoformat() if ddm_drift_dates else None,
                    median_lag_days=nearest_stress_lag(ddm_drift_dates, stress_starts),
                ),
            ]
        )

    return detector_records, alert_history


# %%
detector_records, alert_history = run_detectors(daily_errors, stress_starts)
detector_table = pd.DataFrame([record.__dict__ for record in detector_records])
detector_table

# %% [markdown]
# 表格每个配置和检测器各占一行。`alert_count` 是监控时段内检测器发出的告警数量，`first_alert` 是首次告警日期；`median_lag_days` 表示典型告警与最近剧烈波动事件之间的距离：正值表示事件发生在告警之后，负值表示事件已经开始后才发出告警。
#
# 两种检测器从同一序列读取不同信息，因此告警数量不能作为得分直接比较。告警更多表示检测器更灵敏，而不代表更好；二者的区别在于选中了哪些交易时段，以及这些时段是否值得交易团队关注。

# %% [markdown]
# <a id="4-read-the-alerts-against-the-market"></a>
#
# ## 4. 结合市场情况解读告警
#
# 四个面板共用时间轴，因此可以将告警与同一日期的市场表现对照。左上面板显示波动程度指标；中间两个面板显示各检测器读取的量；右下面板累计告警次数，因此告警聚集会呈现为阶梯，安静时段则表现为平坦区间。

# %%
alert_frame = pd.DataFrame(alert_history)
if not alert_frame.empty:
    alert_frame["timestamp"] = pd.to_datetime(alert_frame["timestamp"])

fig, axes = plt.subplots(
    2, 2, figsize=FIGSIZE["dashboard_2x2"], sharex="col", constrained_layout=True
)

ax1 = axes[0, 0]
ax1.plot(
    monitored_market["timestamp"],
    monitored_market[ROLLING_VOL],
    color=COLORS["blue"],
    linewidth=2,
)
ax1.axhline(
    stress_threshold,
    color=COLORS["neutral"],
    linestyle="--",
    linewidth=1,
    label=f"{CALIBRATION_YEAR} threshold",
)
for stress_date in stress_starts:
    ax1.axvline(stress_date, color=COLORS["negative"], linestyle=":", alpha=0.7)
add_message_title(
    ax1,
    "Market volatility against the turbulence threshold",
    subtitle=f"{STRESS_VOL_WINDOW}-session, annualized; episode starts dotted",
)
ax1.set_ylabel(f"{STRESS_VOL_WINDOW}-session annualized volatility (%)")
format_pct_axis(ax1)
ax1.legend()

# 两个配置的误差序列非常接近，因此第二条线绘制得更细且半透明；若使用相同线宽和不透明度，它会完全遮住第一条线。
MODEL_STYLE = {
    MODEL_OLS: {"color": COLORS["blue"], "linewidth": 1.8, "alpha": 1.0},
    MODEL_RIDGE: {"color": COLORS["amber"], "linewidth": 1.0, "alpha": 0.85},
}

ax2 = axes[0, 1]
for model_name, style in MODEL_STYLE.items():
    model_frame = daily_errors[daily_errors["model"] == model_name]
    ax2.plot(model_frame["timestamp"], model_frame["mse"], label=model_name, **style)
if not alert_frame.empty:
    adwin_alerts = alert_frame[alert_frame["detector"] == DETECTOR_MEAN_SHIFT]
    for _, row in adwin_alerts.iterrows():
        ax2.axvline(row["timestamp"], color=COLORS["neutral"], linestyle=":", alpha=0.25)
add_message_title(
    ax2,
    "Daily mean squared error, both configurations",
    subtitle="Mean-shift alerts dotted",
)
ax2.set_ylabel("MSE")
ax2.legend()

ax3 = axes[1, 0]
for model_name, style in MODEL_STYLE.items():
    model_frame = daily_errors[daily_errors["model"] == model_name]
    ax3.plot(
        model_frame["timestamp"],
        model_frame["direction_error_rate"],
        label=model_name,
        **style,
    )
ax3.axhline(
    BAD_DAY_FLOOR, color=COLORS["neutral"], linestyle="--", linewidth=1, label="Bad-day floor"
)
add_message_title(
    ax3,
    "Daily directional error rate, both configurations",
    subtitle="Bad-day floor dashed",
)
ax3.set_ylabel("Direction error rate (%)")
ax3.set_xlabel("Target-availability date")
format_pct_axis(ax3)
ax3.legend()

ax4 = axes[1, 1]
if not alert_frame.empty:
    cumulative = (
        alert_frame.groupby(["timestamp", "model", "detector"]).size().rename("count").reset_index()
    )
# 颜色用于区分检测器，线型用于区分配置。这里无法用四种色相区分，因为调色板中的两种深色在此尺寸下难以分辨，而且四条曲线中有两条几乎落在相同日期。
    detector_color = {
        DETECTOR_MEAN_SHIFT: COLORS["blue"],
        DETECTOR_BAD_DAY: COLORS["copper"],
    }
# 第二条曲线采用较粗虚线并绘制在上层：两个均值变化检测器几乎在相同交易时段告警，因此在重合的实线上叠加细虚线会看不出来。
    model_style = {
        MODEL_OLS: {"linestyle": "-", "linewidth": 1.6},
        MODEL_RIDGE: {"linestyle": (0, (7, 4)), "linewidth": 2.6},
    }
    for (model_name, detector_name), series_frame in cumulative.groupby(["model", "detector"]):
        series_frame = series_frame.sort_values("timestamp")
        ax4.step(
            series_frame["timestamp"],
            series_frame["count"].cumsum(),
            where="post",
            label=f"{model_name} / {detector_name}",
            color=detector_color[detector_name],
            **model_style[model_name],
        )
add_message_title(
    ax4,
    "Cumulative alerts by configuration and detector",
    subtitle="One step per alert",
)
ax4.set_ylabel("Alert count")
ax4.set_xlabel("Target-availability date")
ax4.legend(fontsize=8)

for ax in axes.flat:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

show_with_alt(
    fig,
    "Four-panel detector dashboard over the monitored year. Top left: annualized rolling "
    "market volatility with a dashed horizontal threshold and dotted vertical lines where a "
    "turbulent episode begins. Top right: daily mean squared error for both configurations, "
    "with faint dotted verticals at each mean-shift alert. Bottom left: daily directional "
    "error rate for both configurations against a dashed bad-day floor. Bottom right: four "
    "step curves of cumulative alert count, coloured by detector and dashed by "
    "configuration.",
)

# %% [markdown]
# 交易团队从中得到的是一份按日期排列的待处理清单：哪个配置在哪个交易时段触发了哪个检测器，以及这些时段的市场是否异常。这是一份升级处理清单，指向的是调查而非重新训练。告警只说明误差序列发生了变化，并不说明是数据故障、市场变化还是模型衰退；这三种原因需要不同响应。
#
# 右下面板值得反复查看。颜色区分检测器，线型区分配置，因此两条曲线接近表示两个配置在几乎相同的交易时段触发了同一检测器。这能缩小可能原因：两个模型共同使用的信息发生了变化。但它不能指出具体变化，也不能排除两个模型同时衰退；使用相同特征和相同历史拟合的两个模型确实可能同时衰退。
#
# 将告警与波动面板对照时也应保持同样谨慎。告警聚集在剧烈波动区间，表示误差序列变化的同时市场条件也发生了变化；两者只是时间上重合，并不代表因果关系。此时应先检查策略的仓位规模是否适应该市场条件，再判断模型是否失效。若告警聚集在平静区间，则可以排除一个候选原因，但其他原因仍然存在，因为波动代理指标只观察市场波动幅度，不观察特征与收益之间的关系是否变化。
#
# 这两种解读都不是诊断结论。这份清单只能帮助安排检查优先级；具体检查见 [`01_drift_monitoring`](01_drift_monitoring.ipynb) 中的数据完整性检查，以及 [`03_safe_model_rollout`](03_safe_model_rollout.ipynb) 中的候选模型评估。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. 序贯检测器必须在不用于判定的时段进行校准。在同一批交易时段上校准和监控，会让检测器针对其本应发现的变化自行调参。
# 2. 根据关心的故障类型选择检测器。双窗口均值变化检验能发现误差幅度增大；坏日频率监控器能发现模型出错频率略有上升。一个序列可能触发其中一个而不触发另一个，通常不能笼统地说哪种更灵敏。
# 3. 告警不是衰退标签。若没有独立的市场状态指标，就无法区分模型失效和市场变化；这里的波动代理指标正是让这种区分成为可能的依据。
# 4. 测量告警时间时保留正负号。对最近波动事件的绝对距离求平均，会掩盖提前预警与事后确认之间的区别；而告警时机测量的目的正是区分二者。
# 5. 确认比较的两个配置确实对应不同序列。收缩是连续的，因此注册表中两个不同配置可能生成小数点后五位都一致的预测；比较它们的检测器会把噪声误报成发现。
#
# **已知限制**
#
# - 波动代理指标衡量的是波动率，而非市场状态标签。它能说明市场波动幅度增大，但不能说明模型发生变化；平静的状态转换也不会被它发现。
# - 两个检测器都只在单一标的范围的一年数据上运行。一年内的告警数量不能说明误报率；估计误报率需要多个时段。
# - 领先/滞后测量会将每次告警与前后最近的事件配对，因此即使告警和事件互不相关，也会报告一个距离。它描述时机，不证明检测器是对该事件作出响应。
# - 两个检测器都在其所监控年份的第一季度校准。这是可用交易时段允许的最短校准期，因此阈值会有较大噪声。
#
# **下一步**：参见 `03_safe_model_rollout`，了解如何使用相同的真实预测产物比较现有模型与候选模型，并进行分阶段发布。
