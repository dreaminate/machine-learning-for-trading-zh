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
# <a id="ml-based-exit-signals-two-model-architecture"></a>
#
# # 基于机器学习的退出信号：双模型架构
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 演示双模型退出架构：将入场模型的置信度作为退出模型的一项显式特征，并同时使用 AUC 和实际交易路径指标，将所得决策规则与基础退出基线进行比较。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
# 完成本笔记本后，你将能够：
# - 使用共享特征集分别训练入场和退出预测模型。
# - 将入场概率加入退出模型，并解读该特征的重要性。
# - 同时通过 AUC 和实际交易路径指标评估退出逻辑，而不只看 AUC。
# - 识别架构调整何时没有提升 AUC，却仍具有运行层面的价值。
#
# <a id="book-reference"></a>
#
# ## 教材对应内容
# §19.7 无泄漏的自适应风险控制；图 19.5（按信号强度条件划分的屏障结果）。
#
# <a id="prerequisites"></a>
#
# ## 前置要求
# 请先完成 [`02_exit_strategies`](02_exit_strategies.ipynb)，了解本笔记本将通过机器学习退出策略扩展的规则型退出基线（固定止损、移动止损、波动率调整退出和反复进出分析）。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""训练一个遵循因果顺序、由入场置信度决定退出时机的双模型架构。"""

from datetime import UTC, datetime, timedelta

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from IPython.display import Markdown, display
from matplotlib import pyplot as plt
from plotly.subplots import make_subplots
from sklearn.metrics import roc_auc_score

from data import load_crypto_perps
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt, show_with_alt

# %% tags=["parameters"]
SEED = 42
LGB_DEVICE = "cpu"
FORWARD_HOURS = 24
N_OOF_FOLDS = 5
N_IMPORTANCE_REPEATS = 5
TEST_FRACTION = 0.20
ENTRY_QUANTILE = 0.95
ENTRY_PROBABILITY_THRESHOLD = 0.5
PROBABILITY_BIN_WIDTH = 0.02
ENTRY_CONFIDENCE_DROP = 0.30

# %%
set_global_seeds(SEED)
OUTPUT_DIR = get_output_dir(19, "ml_exit_signals")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(
    f"LightGBM device_type requested: {LGB_DEVICE}. A build without that tree learner raises "
    "at fit(), and the booster is checked against this value below in case the parameter "
    "never reached it."
)

# %% [markdown]
# <a id="1-data-loading"></a>
#
# ## 1. 加载数据
#
# 从 2023-01-01 起获取三种加密货币永续合约（BTC、ETH、SOL）的小时级数据。高波动率和全天候交易使退出时机成为主要风险控制手段，而不是只在极少数情况下才需要关注的问题。

# %%
ohlcv = load_crypto_perps(frequency="1h")

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
START_DATE = "2023-01-01"

# 筛选数据
timestamp_dtype = ohlcv.schema["timestamp"]
start_ts = datetime.fromisoformat(f"{START_DATE}T00:00:00")
if getattr(timestamp_dtype, "time_zone", None):
    start_ts = start_ts.replace(tzinfo=UTC)

df = ohlcv.filter(
    (pl.col("symbol").is_in(SYMBOLS))
    & (pl.col("timestamp") >= pl.lit(start_ts, dtype=timestamp_dtype))
)

print(f"Loaded {len(df):,} rows for {df['symbol'].n_unique()} symbols")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# **解读**：样本有意选取短周期和高波动市场，因此退出模型有足够的不利行情可供学习。这使加密货币永续合约成为检验基于信心的退出策略的良好压力测试。

# %% [markdown]
# <a id="2-feature-engineering"></a>
#
# ## 2. 特征工程
#
# 为入场和退出模型构建技术特征。

# %% [markdown]
# 特征构建器将动量、波动率、均值回归和成交量信号组合为一个表格数据集，供入场模型和退出模型共同使用。


# %%
def create_features(df: pl.DataFrame, forward_hours: int = 24) -> pl.DataFrame:
    """
    为入场和退出模型构建特征。

    特征主要包括动量、波动率和均值回归信号。
    """
    close = pl.col("close")
    returns = close.pct_change()
    feature_exprs = [
        returns.over("symbol").alias("ret_1h"),
        close.pct_change(4).over("symbol").alias("ret_4h"),
        close.pct_change(8).over("symbol").alias("ret_8h"),
        close.pct_change(24).over("symbol").alias("ret_24h"),
        close.pct_change(72).over("symbol").alias("ret_72h"),
        returns.rolling_std(24).over("symbol").alias("vol_24h"),
        returns.rolling_std(72).over("symbol").alias("vol_72h"),
        (
            returns.rolling_mean(14).over("symbol") / returns.abs().rolling_mean(14).over("symbol")
        ).alias("rsi_proxy"),
        (close / close.rolling_mean(24).over("symbol") - 1).alias("dist_ma24"),
        (close / close.rolling_mean(72).over("symbol") - 1).alias("dist_ma72"),
        (pl.col("volume") / pl.col("volume").rolling_mean(24).over("symbol")).alias("vol_ratio"),
        ((pl.col("high") - pl.col("low")) / close).alias("hl_range"),
        (((pl.col("high") - pl.col("low")) / close).rolling_mean(24).over("symbol")).alias(
            "hl_range_ma"
        ),
        close.pct_change(forward_hours).shift(-forward_hours).over("symbol").alias("fwd_return"),
        # 各标的真实的单步收益：close[t] -> close[t+1]。
        # 用于交易路径回测，使实际 PnL 汇总自下一根 K 线的真实收益，
        # 而非将前向标签除以持有期 h。
        close.pct_change().shift(-1).over("symbol").alias("realized_ret_1step"),
    ]
    return df.sort(["symbol", "timestamp"]).with_columns(feature_exprs).drop_nulls()


# %%
# 构建特征
df_feat = create_features(df, forward_hours=FORWARD_HOURS)

# 定义特征列
FEATURE_COLS = [
    "ret_1h",
    "ret_4h",
    "ret_8h",
    "ret_24h",
    "ret_72h",
    "vol_24h",
    "vol_72h",
    "rsi_proxy",
    "dist_ma24",
    "dist_ma72",
    "vol_ratio",
    "hl_range",
    "hl_range_ma",
]

print(f"Feature dataset: {len(df_feat):,} samples")
df_feat.select(
    pl.len().alias("Samples"),
    pl.col("fwd_return").mean().alias("Mean forward return"),
    pl.col("fwd_return").std().alias("Forward-return volatility"),
    pl.col("fwd_return").quantile(0.05).alias("5th percentile"),
    pl.col("fwd_return").quantile(ENTRY_QUANTILE).alias("entry quantile"),
)

# %% [markdown]
# **解读**：前向收益分布的两侧尾部都足够厚，因此有理由分别构建入场和退出标签。在对称高斯分布的环境下，退出模型不会特别有用。

# %% [markdown]
# <a id="3-chronological-split-and-train-only-labels"></a>
#
# ## 3. 按时间顺序划分样本并仅用训练数据生成标签
#
# 样本按时间顺序划分，最后一段作为测试区间。两者之间剔除 `FORWARD_HOURS` 小时的数据：每个标签都会向前查看这么长时间；若不剔除，训练集末尾几行就会包含测试窗口内的结果。
#
# 入场阈值仅根据训练区间估计，然后原样应用。正是这一先后顺序使测试区间真正用于测试——若根据测试行挑选表现更好的阈值，报告的就只是观察测试数据后所作选择的拟合效果。
#
# 这里仅为演示而使用一个固定区间，未在该区间上进行任何选择；它的样本量也不足以区分得分接近的两个模型。

# %%
timestamps = df_feat["timestamp"].unique().sort()
test_start = timestamps[int((1 - TEST_FRACTION) * len(timestamps))]
purge_start = test_start - timedelta(hours=FORWARD_HOURS)

train_df = df_feat.filter(pl.col("timestamp") < purge_start).sort(["timestamp", "symbol"])
test_df = df_feat.filter(pl.col("timestamp") >= test_start).sort(["timestamp", "symbol"])
embargo_rows = df_feat.filter(
    (pl.col("timestamp") >= purge_start) & (pl.col("timestamp") < test_start)
).height
entry_return_threshold = train_df["fwd_return"].quantile(ENTRY_QUANTILE)


# %% [markdown]
# 两组标签都使用同一个仅由训练数据估计的阈值。退出标签不需要拟合阈值：它只表示未来 24 小时收益是否为负。


# %%
def add_labels(frame: pl.DataFrame, entry_threshold: float) -> pl.DataFrame:
    """使用在该数据框之外学习的阈值，附加入场和退出标签。"""

    return frame.with_columns(
        (pl.col("fwd_return") >= entry_threshold).cast(pl.Int8).alias("y_entry"),
        (pl.col("fwd_return") < 0).cast(pl.Int8).alias("y_exit"),
    )


# %%
train_df = add_labels(train_df, entry_return_threshold)
test_df = add_labels(test_df, entry_return_threshold)

X_train = train_df.select(FEATURE_COLS).to_numpy()
X_test = test_df.select(FEATURE_COLS).to_numpy()
y_entry_train = train_df["y_entry"].to_numpy()
y_entry_test = test_df["y_entry"].to_numpy()
y_exit_train = train_df["y_exit"].to_numpy()
y_exit_test = test_df["y_exit"].to_numpy()

split_summary = pl.DataFrame(
    {
        "Interval": ["Purged train", "Embargo", "Demonstration test"],
        "Start": [train_df["timestamp"].min(), purge_start, test_df["timestamp"].min()],
        "End": [train_df["timestamp"].max(), test_start, test_df["timestamp"].max()],
        "Rows": [train_df.height, embargo_rows, test_df.height],
    }
)
split_summary

# %%
label_summary = pl.DataFrame(
    {
        "Sample": ["Train", "Test"],
        "Entry positive share": [train_df["y_entry"].mean(), test_df["y_entry"].mean()],
        "Exit positive share": [train_df["y_exit"].mean(), test_df["y_exit"].mean()],
        "Train-only entry threshold": [entry_return_threshold, entry_return_threshold],
    }
)
label_summary

# %% [markdown]
# 三种标的均按照时间戳顺序划分。24 小时的隔离期可防止训练标签延伸到测试区间；阈值和所有拟合模型状态都只使用非测试行进行估计。

# %% [markdown]
# <a id="4-train-entry-model"></a>
#
# ## 4. 训练入场模型
#
# 入场模型预测异常高的正收益，即由 `ENTRY_QUANTILE` 确定的前向收益分布上尾区间。由于该类别按构造就很少见，模型的大部分能力都用于学习普通 K 线的特征，因此它给出的概率几乎处处偏低。
#
# 接下来的退出模型会将入场概率作为输入之一。这会带来一个陷阱：模型用同一行拟合后再对该行生成的概率，并不等于它在生产环境中会给出的概率；退出模型若基于前者训练，就会学到一种线上并不存在的关系。下方扩展窗口折外流程会使用从未见过该行的模型，为每个训练行生成入场概率；每个折边界也会出于与主划分相同的原因设置隔离期。


# %%
def make_classifier(seed: int) -> lgb.LGBMClassifier:
    """创建本笔记本始终使用的固定配置 LightGBM 分类器。"""

    return lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=5,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        max_bin=255,
        importance_type="gain",
        device_type=LGB_DEVICE,
        n_jobs=1,
        verbosity=-1,
        random_state=seed,
        data_random_seed=seed,
        feature_fraction_seed=seed,
        bagging_seed=seed,
        extra_seed=seed,
    )


# %% [markdown]
# 概率提取直接使用已拟合的 LightGBM booster，使推理沿用固定的单线程路径，并避免 sklearn 的特征名转换警告。


# %%
def predict_positive_probability(model: lgb.LGBMClassifier, features: np.ndarray) -> np.ndarray:
    """预测二分类中的正类概率，并避免 sklearn 的特征名警告。"""

    probability = np.asarray(model.booster_.predict(features, num_threads=1))
    if probability.shape != (len(features),) or not np.isfinite(probability).all():
        raise ValueError("binary LightGBM prediction must return one finite value per row")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("binary LightGBM probabilities must lie in [0, 1]")
    return probability


# %% [markdown]
# 扩展验证块保留时间顺序。每一折的模型训练截止时间至少比验证块早一个标签期限，因此用于训练增强型退出模型的每一行入场概率都符合当时信息可得性要求。


# %% [markdown]
# 每个验证块在时间戳上都是连续的。该辅助函数会根据数据框结构为边界指定类型，并返回剔除边界样本后的拟合行以及受限验证区间。


# %%
def chronological_fold_rows(
    ordered: pl.DataFrame,
    validation_times: list[datetime],
    label_horizon_hours: int,
) -> tuple[np.ndarray, np.ndarray]:
    """为单个折返回经过隔离处理的拟合行和类型安全的验证行。"""

    timestamp_dtype = ordered.schema["timestamp"]
    validation_values = pl.Series("validation_timestamp", validation_times, dtype=timestamp_dtype)
    validation_start, validation_end = validation_values[0], validation_values[-1]
    fit_end = validation_start - timedelta(hours=label_horizon_hours)
    fit_rows = ordered.filter(pl.col("timestamp") < pl.lit(fit_end, dtype=timestamp_dtype))[
        "row_id"
    ].to_numpy()
    validation_rows = ordered.filter(
        (pl.col("timestamp") >= pl.lit(validation_start, dtype=timestamp_dtype))
        & (pl.col("timestamp") <= pl.lit(validation_end, dtype=timestamp_dtype))
    )["row_id"].to_numpy()
    if not len(fit_rows) or not len(validation_rows):
        raise ValueError("each OOF fold requires nonempty fit and validation rows")
    return fit_rows, validation_rows


# %% [markdown]
# 每个折外模型都根据该折剔除边界后的拟合行来确定稀有事件标签。因此，后续外层训练收益不会改变较早折的阈值或已拟合标签。


# %%
def fold_entry_labels(ordered: pl.DataFrame, fit_rows: np.ndarray) -> tuple[np.ndarray, float]:
    """根据某一折经过隔离处理的拟合收益分布，构建二元入场标签。"""

    fit_returns = ordered[fit_rows, "fwd_return"]
    threshold = float(fit_returns.quantile(ENTRY_QUANTILE))
    labels = (fit_returns >= threshold).cast(pl.Int8).to_numpy()
    if len(np.unique(labels)) != 2:
        raise ValueError("each OOF fit requires both entry-label classes")
    return labels, threshold


# %% [markdown]
# 折外驱动函数只负责扩展窗口、局部标签拟合、模型拟合和预测值回填。


# %%
def chronological_oof_entry_probabilities(
    frame: pl.DataFrame,
    feature_cols: list[str],
    n_folds: int,
    label_horizon_hours: int,
    seed: int,
) -> tuple[np.ndarray, list[lgb.LGBMClassifier], list[float]]:
    """生成经过隔离处理的扩展窗口入场概率，供堆叠模型使用。"""

    ordered = frame.sort(["timestamp", "symbol"]).with_row_index("row_id")
    unique_times = ordered["timestamp"].unique().sort().to_list()
    initial = max(int(0.4 * len(unique_times)), label_horizon_hours + 1)
    validation_blocks = [
        [unique_times[index] for index in block]
        for block in np.array_split(np.arange(initial, len(unique_times)), n_folds)
    ]
    features = ordered.select(feature_cols).to_numpy()
    oof = np.full(ordered.height, np.nan)
    models: list[lgb.LGBMClassifier] = []
    thresholds: list[float] = []

    for fold, validation_times in enumerate(validation_blocks):
        if not validation_times:
            continue
        fit_rows, validation_rows = chronological_fold_rows(
            ordered, validation_times, label_horizon_hours
        )
        fit_labels, fold_threshold = fold_entry_labels(ordered, fit_rows)
        model = make_classifier(seed + fold)
        model.fit(features[fit_rows], fit_labels)
        oof[validation_rows] = predict_positive_probability(model, features[validation_rows])
        models.append(model)
        thresholds.append(fold_threshold)

    if not models or np.isnan(oof).all():
        raise ValueError("chronological OOF construction produced no predictions")
    return oof, models, thresholds


# %%
entry_proba_oof, entry_fold_models, entry_fold_thresholds = chronological_oof_entry_probabilities(
    train_df,
    FEATURE_COLS,
    n_folds=N_OOF_FOLDS,
    label_horizon_hours=FORWARD_HOURS,
    seed=SEED,
)
meta_train_mask = np.isfinite(entry_proba_oof)
print(
    f"Purged chronological OOF coverage: {meta_train_mask.sum():,}/{len(meta_train_mask):,} "
    f"rows across {len(entry_fold_models)} folds"
)
print(
    f"Fold-local entry cutoffs: {min(entry_fold_thresholds):.6f} to "
    f"{max(entry_fold_thresholds):.6f}"
)

# %%
entry_model = make_classifier(SEED)
entry_model.fit(X_train, y_entry_train)
entry_model_device = str(entry_model.booster_.params.get("device_type", "")).lower()
if entry_model_device != LGB_DEVICE:
    raise RuntimeError(
        f"LightGBM device mismatch: required {LGB_DEVICE}, observed {entry_model_device or 'unset'}"
    )
print(
    f"Device check: LightGBM {lgb.__version__} trained the booster with "
    f"device_type={entry_model_device}, the value that was requested; helper threads=1"
)
entry_proba_test = predict_positive_probability(entry_model, X_test)

entry_auc = roc_auc_score(y_entry_test, entry_proba_test)
print(f"Entry Model AUC-ROC: {entry_auc:.4f}")

# %% [markdown]
# **解读**：入场模型为置信度提供基准。其 AUC 和特征排名表明，这个信号是否具有足够的结构，可作为退出模型的输入。

# %% [markdown]
# <a id="5-train-exit-model-basic"></a>
#
# ## 5. 训练基础退出模型
#
# 根据技术特征预测负收益。为公平比较，它使用的训练行与增强型模型可用的折外覆盖行完全相同。

# %%
exit_model_basic = make_classifier(SEED + 100)
exit_model_basic.fit(X_train[meta_train_mask], y_exit_train[meta_train_mask])

exit_proba_basic = predict_positive_probability(exit_model_basic, X_test)

exit_auc_basic = roc_auc_score(y_exit_test, exit_proba_basic)
print(f"Basic Exit Model AUC-ROC: {exit_auc_basic:.4f}")

# %% [markdown]
# **解读**：基础退出模型展示了在加入入场置信度之前，原始特征集本身已经包含多少不利行情预测能力。

# %% [markdown]
# <a id="6-train-enhanced-exit-model"></a>
#
# ## 6. 训练增强型退出模型
#
# 将入场模型概率作为额外特征。这里的假设是，置信度减弱所包含的信息超出了原始技术特征，对不利行情具有预测价值。训练仅使用折外入场概率；测试概率则由最终入场模型生成。

# %%
X_train_enhanced = np.column_stack([X_train[meta_train_mask], entry_proba_oof[meta_train_mask]])
X_test_enhanced = np.column_stack([X_test, entry_proba_test])

FEATURE_COLS_ENHANCED = FEATURE_COLS + ["entry_prediction"]

exit_model_enhanced = make_classifier(SEED + 200)
exit_model_enhanced.fit(X_train_enhanced, y_exit_train[meta_train_mask])

# 预测值
exit_proba_enhanced = predict_positive_probability(exit_model_enhanced, X_test_enhanced)

# 评估
exit_auc_enhanced = roc_auc_score(y_exit_test, exit_proba_enhanced)
improvement = (exit_auc_enhanced - exit_auc_basic) / exit_auc_basic * 100

print(f"Enhanced Exit Model AUC-ROC: {exit_auc_enhanced:.4f}")
print(f"AUC delta vs basic:          {improvement:+.2f}%")

# %% tags=["results"]
display(
    Markdown(
        f"""**Interpretation**: The enhanced exit AUC is {exit_auc_enhanced:.3f} versus
{exit_auc_basic:.3f} for the basic model, a relative change of {improvement:+.2f}%. These values
describe one fixed test interval. Neither model was selected on it, and an interval this size
cannot separate two AUCs this close.
The realized trade-path comparison below is a separate operational diagnostic."""
    )
)

# %% [markdown]
# <a id="7-model-comparison"></a>
#
# ## 7. 模型比较
#
# 汇总表将三个模型并列展示，以判断额外的架构复杂度是否值得。

# %%
delta_label = f"AUC delta: {improvement:+.2f}%"
comparison_summary = pl.DataFrame(
    {
        "Model": ["Entry (Top 5%)", "Exit (Basic)", "Exit (Enhanced)"],
        "AUC-ROC": [entry_auc, exit_auc_basic, exit_auc_enhanced],
        "Features": [
            "Technical indicators",
            "Technical indicators only",
            "Technical + Entry Prediction",
        ],
        "Notes": [
            "Identify exceptional opportunities",
            "Baseline exit model",
            delta_label,
        ],
    }
)
comparison_summary

# %% tags=["results"]
display(
    Markdown(
        f"""**Interpretation**: Entry AUC is {entry_auc:.3f}; basic and enhanced exit AUC are
{exit_auc_basic:.3f} and {exit_auc_enhanced:.3f}. AUC measures ranking on the fixed test interval,
while Section 9 asks a different question: how the predeclared exit rules change realized holding
periods and compounded trade returns."""
    )
)

# %% [markdown]
# <a id="8-signal-analysis"></a>
#
# ## 8. 信号分析
#
# 入场信号和退出信号如何相互作用？

# %% [markdown]
# 入场标签表示稀有事件，因此要求概率超过一半才入场，是一道很严格的筛选：只有模型认为稀有行情发生的可能性超过一半时才会通过。几乎没有 K 线能超过该阈值，这正是预期结果——该策略以减少覆盖率换取精确率，使大部分样本保持空仓，而非试图大多数时间都持有仓位。

# %% [markdown]
# <a id="three-ways-to-say-get-out"></a>
#
# ### 三种“退出”规则
#
# 下方比较的退出规则采用的证据不同。一种在退出模型发出信号时退出；一种在*入场*模型置信度下降到足以说明持有理由不再成立时退出，即使退出模型没有发出信号；第三种在任一条件触发时退出。
#
# 第二种规则使用 `ENTRY_CONFIDENCE_DROP` 作为入场概率必须跌破的阈值。它远低于开仓所需的阈值，因此该规则检验的是交易理由是否已彻底崩塌，而不仅仅是有所减弱。

# %%
entry_threshold = ENTRY_PROBABILITY_THRESHOLD
exit_threshold = ENTRY_PROBABILITY_THRESHOLD
entry_confidence_drop = ENTRY_CONFIDENCE_DROP

# 划分信号类别
entry_signal = entry_proba_test > entry_threshold
exit_signal_model = exit_proba_enhanced > exit_threshold
exit_signal_confidence = entry_proba_test < entry_confidence_drop

# 组合退出：退出模型给出退出信号，或入场置信度过低
exit_signal_combined = exit_signal_model | exit_signal_confidence

# %%
# 在此统一绑定阈值：表格、下方解读和要点总结都会按名称读取这两个频率。
confidence_fire_rate = exit_signal_confidence.mean()
combined_fire_rate = exit_signal_combined.mean()

signal_counts = pl.DataFrame(
    {
        "Rule": [
            f"Entry signal (p_entry > {entry_threshold})",
            f"Exit model (p_exit > {exit_threshold})",
            f"Confidence drop (p_entry < {entry_confidence_drop})",
            "Combined exit (OR)",
        ],
        "Count": [
            int(entry_signal.sum()),
            int(exit_signal_model.sum()),
            int(exit_signal_confidence.sum()),
            int(exit_signal_combined.sum()),
        ],
        "Share of bars": [
            f"{entry_signal.mean():.1%}",
            f"{exit_signal_model.mean():.1%}",
            f"{confidence_fire_rate:.1%}",
            f"{combined_fire_rate:.1%}",
        ],
    }
)
signal_counts

# %% tags=["results"]
display(
    Markdown(
        f"""**Interpretation**: The confidence-drop clause fires on
{confidence_fire_rate:.1%} of test bars and the combined rule fires on
{combined_fire_rate:.1%}. Because the rare-event entry model usually assigns low
probability, most bars sit below the confidence-drop level already, so that clause fires on nearly
everything and the combined rule inherits its behaviour rather than the exit model's. The next
section reads the holding periods and trade returns instead of assuming more exits are better."""
    )
)

# %% [markdown]
# <a id="9-backtest-simulation"></a>
#
# ## 9. 回测模拟
#
# 根据实际收益比较退出策略。


# %% [markdown]
# 信号在每小时收盘时观测。若在收盘时点 t 入场，获得的是从 t 收盘到 t+1 收盘的收益；若在收盘时点 u 退出，则不获得从 u 收盘到 u+1 收盘的收益。这样的事件顺序确保持有 k 根 K 线恰好包含 k 个单步收益。


# %%
def build_trade(
    symbol: str,
    entry_idx: int,
    exit_idx: int,
    timestamps: np.ndarray,
    returns: np.ndarray,
    exit_reason: str,
) -> dict:
    """根据复利计算的简单收益创建一笔收盘到收盘交易。"""

    path = returns[entry_idx:exit_idx]
    if not len(path) or np.any(path <= -1) or not np.isfinite(path).all():
        raise ValueError("a trade requires finite simple returns above -100%")
    return {
        "symbol": symbol,
        "entry_timestamp": timestamps[entry_idx],
        "exit_timestamp": timestamps[exit_idx],
        "entry_idx": entry_idx,
        "exit_idx": exit_idx,
        "return": np.prod(1 + path) - 1,
        "holding_bars": exit_idx - entry_idx,
        "exit_reason": exit_reason,
    }


# %% [markdown]
# 模拟器分别处理各个标的，因此仓位不会跨越资产边界。尚未平仓的仓位会在最后一个实际观测到的收盘价处平仓，不会虚构评估样本之外的收益。


# %% [markdown]
# 单独的汇总步骤明确处理不同持有期限的交易核算，并避免将报告统计量埋在事件循环中。


# %%
def summarize_trades(trades: list[dict]) -> dict:
    """汇总复利交易路径，且不将不同持有期年化。"""

    if not trades:
        return {
            "n_trades": 0,
            "mean_return": 0.0,
            "median_return": 0.0,
            "win_rate": 0.0,
            "avg_holding": 0.0,
            "signal_exits": 0,
            "timeout_exits": 0,
            "sample_end_exits": 0,
            "trades": [],
        }
    trade_returns = np.array([trade["return"] for trade in trades])
    return {
        "n_trades": len(trades),
        "mean_return": float(trade_returns.mean()),
        "median_return": float(np.median(trade_returns)),
        "win_rate": float((trade_returns > 0).mean()),
        "avg_holding": float(np.mean([trade["holding_bars"] for trade in trades])),
        "signal_exits": sum(trade["exit_reason"] == "signal" for trade in trades),
        "timeout_exits": sum(trade["exit_reason"] == "timeout" for trade in trades),
        "sample_end_exits": sum(trade["exit_reason"] == "sample_end" for trade in trades),
        "trades": trades,
    }


# %% [markdown]
# 事件循环按标的只处理入场、信号或超时退出，以及样本结束时平仓。


# %%
def simulate_strategy(
    symbols: np.ndarray,
    timestamps: np.ndarray,
    returns: np.ndarray,
    entry_signals: np.ndarray,
    exit_signals: np.ndarray,
    max_hold: int = 24,
) -> dict:
    """按照明确的收盘时点事件顺序，分别模拟各标的的独立路径。"""

    lengths = {len(symbols), len(timestamps), len(returns), len(entry_signals), len(exit_signals)}
    if lengths != {len(returns)}:
        raise ValueError("strategy arrays must have equal length")
    trades: list[dict] = []

    for symbol in dict.fromkeys(symbols):
        symbol_rows = np.flatnonzero(symbols == symbol)
        position = False
        entry_idx = -1
        for i in symbol_rows:
            if not position and entry_signals[i]:
                position = True
                entry_idx = i
                continue
            if not position:
                continue
            holding_time = i - entry_idx
            if not (exit_signals[i] or holding_time >= max_hold):
                continue
            exit_reason = "signal" if exit_signals[i] else "timeout"
            trades.append(build_trade(symbol, entry_idx, i, timestamps, returns, exit_reason))
            position = False

        final_idx = symbol_rows[-1]
        if position and final_idx > entry_idx:
            trades.append(
                build_trade(symbol, entry_idx, final_idx, timestamps, returns, "sample_end")
            )

    return summarize_trades(trades)


# %% [markdown]
# 模型预测值的顺序与构建 `test_df` 时的顺序相同；模拟器则需要对数据行重新分组，使每个标的形成独立路径。重新分组时保留显式行索引，才能让每个预测值继续对应其生成时所依据的 K 线；若不保留索引就重新排序，预测值可能会悄悄与其他标的的 K 线配对。

# %%
bt_frame = test_df.with_row_index("model_row").sort(["symbol", "timestamp"])
bt_pos = bt_frame["model_row"].to_numpy()
bt_symbols = bt_frame["symbol"].to_numpy()
bt_timestamps = bt_frame["timestamp"].to_numpy()
actual_returns = bt_frame["realized_ret_1step"].to_numpy()
entry_signal_bt = entry_signal[bt_pos]
exit_basic_bt = (exit_proba_basic > ENTRY_PROBABILITY_THRESHOLD)[bt_pos]
exit_model_bt = exit_signal_model[bt_pos]
exit_confidence_bt = exit_signal_confidence[bt_pos]
exit_combined_bt = exit_signal_combined[bt_pos]

# 策略变体
strategies = {
    "No Exit Signal": simulate_strategy(
        bt_symbols,
        bt_timestamps,
        actual_returns,
        entry_signal_bt,
        np.zeros_like(entry_signal_bt, dtype=bool),
    ),
    "Basic Exit Model": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_basic_bt
    ),
    "Enhanced Exit Model": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_model_bt
    ),
    "Entry Confidence Drop": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_confidence_bt
    ),
    "Combined Exit": simulate_strategy(
        bt_symbols, bt_timestamps, actual_returns, entry_signal_bt, exit_combined_bt
    ),
}

# %%
results_df = pl.DataFrame(
    [
        {
            "Strategy": name,
            **{key: value for key, value in result.items() if key != "trades"},
        }
        for name, result in strategies.items()
    ]
)
results_df

# %% tags=["results"]
best_mean_row = results_df.sort("mean_return", descending=True).row(0, named=True)
shortest_row = results_df.sort("avg_holding").row(0, named=True)
display(
    Markdown(
        f"""**Interpretation**: {best_mean_row["Strategy"]} has the highest mean compounded trade
return ({best_mean_row["mean_return"]:.2%}) on this fixed test interval. {shortest_row["Strategy"]}
has the shortest average holding period ({shortest_row["avg_holding"]:.1f} hourly bars). These are
descriptive trade-level metrics over a single test interval. They are not annualized, carry no
cost, and are not an estimate of what the strategy would earn."""
    )
)

# %% [markdown]
# <a id="10-visualization"></a>
#
# ## 10. 可视化
#
# 这些图用于检验该架构的行为是否可解释。增益重要性取决于每次拟合所抽取的行和特征子样本，因此应汇总多个固定随机种子的重复拟合结果，而非只看单次拟合。


# %%
def repeated_gain_importance(
    features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    seed: int,
    repeats: int,
) -> pl.DataFrame:
    """估计多个固定随机种子重复拟合间的归一化增益重要性离散程度。"""

    records = []
    for repeat in range(repeats):
        model = make_classifier(seed + repeat)
        model.fit(features, labels)
        gain = model.feature_importances_.astype(float)
        if not np.isfinite(gain).all() or gain.sum() <= 0:
            raise ValueError("gain importance must be finite with positive total")
        for feature, importance in zip(feature_names, 100 * gain / gain.sum(), strict=True):
            records.append({"feature": feature, "repeat": repeat, "importance": importance})

    return (
        pl.DataFrame(records)
        .group_by("feature")
        .agg(
            pl.col("importance").mean().alias("mean_importance"),
            pl.col("importance").std().fill_null(0).alias("std_importance"),
        )
        .sort("mean_importance")
    )


# %%
entry_importance = repeated_gain_importance(
    X_train,
    y_entry_train,
    FEATURE_COLS,
    seed=SEED + 300,
    repeats=N_IMPORTANCE_REPEATS,
)
enhanced_importance = repeated_gain_importance(
    X_train_enhanced,
    y_exit_train[meta_train_mask],
    FEATURE_COLS_ENHANCED,
    seed=SEED + 400,
    repeats=N_IMPORTANCE_REPEATS,
)
entry_prediction_rank = (
    enhanced_importance.sort("mean_importance", descending=True)
    .with_row_index("rank", offset=1)
    .filter(pl.col("feature") == "entry_prediction")["rank"]
    .item()
)

# %%
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Entry Model Features", "Enhanced Exit Model Features"]
)

entry_imp_plot = entry_importance.to_pandas()
_ = fig.add_trace(
    go.Bar(
        x=entry_imp_plot["mean_importance"],
        y=entry_imp_plot["feature"],
        error_x={"type": "data", "array": entry_imp_plot["std_importance"], "visible": True},
        orientation="h",
        marker_color=COLORS["blue"],
        name="Entry",
    ),
    row=1,
    col=1,
)

# %% [markdown]
# 第二个子图使用相同的归一化增益尺度，并只突出显示堆叠得到的入场预测特征；之后两个子图共用数值范围和标题。

# %%
exit_imp_plot = enhanced_importance.to_pandas()
colors = [
    COLORS["amber"] if feature == "entry_prediction" else COLORS["blue"]
    for feature in exit_imp_plot["feature"]
]
fig.add_trace(
    go.Bar(
        x=exit_imp_plot["mean_importance"],
        y=exit_imp_plot["feature"],
        error_x={"type": "data", "array": exit_imp_plot["std_importance"], "visible": True},
        orientation="h",
        marker_color=colors,
        name="Exit",
    ),
    row=1,
    col=2,
)

importance_xmax = 1.1 * max(
    (entry_importance["mean_importance"] + entry_importance["std_importance"]).max(),
    (enhanced_importance["mean_importance"] + enhanced_importance["std_importance"]).max(),
)
fig.update_layout(
    title=(
        "Feature importance in the entry and enhanced exit models"
        f"<br><sup>Mean normalized gain across {N_IMPORTANCE_REPEATS} seeded repeats; "
        "error bars show ±1 SD</sup>"
    ),
    width=950,
    height=500,
    margin={"l": 120, "r": 40, "t": 110, "b": 70},
    showlegend=False,
)
fig.update_xaxes(title_text="Mean normalized gain importance (%)", range=[0, importance_xmax])
show_plotly_with_alt(
    fig,
    "Two panels of horizontal bars on a shared importance scale, the entry model on the left "
    "and the enhanced exit model on the right, each feature carrying an error bar for its "
    "repeat-to-repeat spread and the bars ordered from most important down. Both panels fall "
    "away steeply from their top feature. The stacked entry-prediction feature is highlighted "
    "in the right-hand panel, in the middle of that ordering rather than at either end.",
)

# %% tags=["results"]
display(
    Markdown(
        f"""**Interpretation**: Across {N_IMPORTANCE_REPEATS} seeded fits,
`entry_prediction` ranks #{entry_prediction_rank} by mean normalized gain in the enhanced exit
model. Gain importance is an impurity-based allocation measure, not a signed or causal effect; the
error bars show its repeat-to-repeat dispersion."""
    )
)

# %%
# 信号分布
fig = make_subplots(
    rows=1, cols=2, subplot_titles=["Entry Signal Distribution", "Exit Signal Distribution"]
)

fig.add_trace(
    go.Histogram(
        x=entry_proba_test,
        xbins={"start": 0, "end": 1, "size": PROBABILITY_BIN_WIDTH},
        name="Entry probability",
        marker_color=COLORS["blue"],
    ),
    row=1,
    col=1,
)
fig.add_vline(x=entry_threshold, line_dash="dash", line_color=COLORS["amber"], row=1, col=1)

fig.add_trace(
    go.Histogram(
        x=exit_proba_enhanced,
        xbins={"start": 0, "end": 1, "size": PROBABILITY_BIN_WIDTH},
        name="Exit probability",
        marker_color=COLORS["slate"],
    ),
    row=1,
    col=2,
)
fig.add_vline(x=exit_threshold, line_dash="dash", line_color=COLORS["amber"], row=1, col=2)

fig.update_layout(
    title="Predicted probability by model, with each decision threshold",
    height=400,
    showlegend=False,
)
fig.update_xaxes(title_text="Predicted probability", range=[0, 1])
fig.update_yaxes(title_text="Test bars (count)")
show_plotly_with_alt(
    fig,
    "Two histograms of predicted probability sharing a scale and bin width, the entry model on "
    "the left and the exit model on the right, each with a dashed vertical line at its "
    "decision threshold. The entry distribution is pressed hard against the low end and decays "
    "away long before its threshold; the exit distribution is a broad hump centred close to "
    "its own threshold, so the line cuts through the bulk of it rather than past the tail.",
)

# %% [markdown]
# **解读**：两个子图使用相同的分箱宽度和概率尺度。如果允许每个子图自行选择分箱，不同直方图的构建方式就会导致分布看起来不同；这不是读者应当据此得出差异的理由。

# %%
signal_quintile_breaks = np.quantile(entry_proba_test, [0.2, 0.4, 0.6, 0.8])
signal_quintile_labels = ["Q1 (Weak)", "Q2", "Q3", "Q4", "Q5 (Strong)"]
publication_df = pl.DataFrame(
    {
        "signal": entry_proba_test,
        "fwd_return": test_df["fwd_return"],
        "signal_quintile": [
            signal_quintile_labels[index]
            for index in np.digitize(entry_proba_test, signal_quintile_breaks)
        ],
    }
).with_columns(
    pl.when(pl.col("fwd_return") < 0)
    .then(pl.lit("Adverse move"))
    .when(pl.col("fwd_return") >= entry_return_threshold)
    .then(pl.lit("Strong upside"))
    .otherwise(pl.lit("Neutral"))
    .alias("outcome")
)

# %% [markdown]
# 将排序后的每个五分位组汇总为互斥且穷尽的结果占比，并持久化保存供发布图表使用的确切数据表。

# %%
plot_data = (
    publication_df.group_by("signal_quintile", "outcome")
    .len()
    .pivot(on="outcome", index="signal_quintile", values="len")
    .join(
        pl.DataFrame({"signal_quintile": signal_quintile_labels, "quintile_order": range(5)}),
        on="signal_quintile",
        how="right",
    )
    .fill_null(0)
    .sort("quintile_order")
    .with_columns(pl.sum_horizontal("Adverse move", "Neutral", "Strong upside").alias("total"))
    .with_columns(
        (100 * pl.col(outcome) / pl.col("total")).alias(outcome)
        for outcome in ["Adverse move", "Neutral", "Strong upside"]
    )
)

# 持久化按五分位组划分的结果占比，供图 19.5 发布脚本使用。
plot_data.drop("quintile_order", "total").write_parquet(
    OUTPUT_DIR / "signal_quintile_outcomes.parquet"
)

# %%
strong_upside = plot_data["Strong upside"].to_numpy()
adverse_move = plot_data["Adverse move"].to_numpy()
strong_direction = (
    "rises monotonically" if np.all(np.diff(strong_upside) >= 0) else "is non-monotonic"
)
adverse_direction = "declines" if adverse_move[-1] < adverse_move[0] else "increases"
outcome_title = (
    "Stronger entry signals concentrate strong-upside outcomes"
    if np.all(np.diff(strong_upside) >= 0)
    else "Signal quintiles reveal non-monotonic outcome conditioning"
)

fig_pub, ax_pub = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
bottom = np.zeros(plot_data.height)
for label, color in zip(
    ["Adverse move", "Neutral", "Strong upside"],
    [COLORS["negative"], COLORS["silver_muted"], COLORS["positive"]],
    strict=False,
):
    values = plot_data[label].to_numpy()
    ax_pub.bar(
        plot_data["signal_quintile"].to_list(),
        values,
        bottom=bottom,
        label=label,
        color=color,
        edgecolor="white",
        linewidth=0.6,
    )
    bottom = bottom + values
ax_pub.set_ylabel("Outcome share (%)")
ax_pub.set_xlabel("Signal quintile")
ax_pub.set_title(outcome_title)
ax_pub.set_ylim(0, 112)
ax_pub.set_yticks(range(0, 101, 20))
ax_pub.legend(loc="upper center", ncols=3, frameon=False)
show_with_alt(
    fig_pub,
    "Stacked bars of outcome share by signal quintile, each bar split into adverse move, neutral "
    "and strong upside. The strong-upside band grows steadily across the quintiles from almost "
    "nothing in the weakest. The adverse-move band does not follow it: it rises over the first "
    "four quintiles and then falls back in the strongest, so the two bands are not simply "
    "trading off against each other.",
)

# %% tags=["results"]
display(
    Markdown(
        f"""**Interpretation**: Across test-sample probability quintiles, the strong-upside share
{strong_direction} from {strong_upside[0]:.1f}% to {strong_upside[-1]:.1f}%. The adverse-move share
{adverse_direction} from {adverse_move[0]:.1f}% to {adverse_move[-1]:.1f}%. These are descriptive
test-sample bins whose cut points are estimated from the displayed test probabilities; they are not
an independently validated trading rule."""
    )
)

# %% [markdown]
# <a id="11-key-takeaways"></a>
#
# ## 11. 要点总结

# %% tags=["results"]
takeaways = pl.DataFrame(
    {
        "Metric": [
            "Entry AUC",
            "Exit AUC (basic)",
            "Exit AUC (enhanced)",
            "AUC delta (enhanced − basic)",
            "Confidence-drop rule firing rate",
        ],
        "Value": [
            f"{entry_auc:.3f}",
            f"{exit_auc_basic:.3f}",
            f"{exit_auc_enhanced:.3f}",
            f"{(exit_auc_enhanced - exit_auc_basic):+.3f} ({improvement:+.2f}%)",
            f"{confidence_fire_rate:.1%} of bars",
        ],
    }
)
takeaways

# %% tags=["results"]
meta_train_rows = meta_train_mask.sum()
display(
    Markdown(
        f"The purged out-of-fold pass supplies an entry probability for "
        f"**{meta_train_rows:,} training rows** without any of them coming from a model that "
        f"saw its own row. Basic and enhanced exit AUC are **{exit_auc_basic:.3f}** and "
        f"**{exit_auc_enhanced:.3f}**. On the test interval, **{best_mean_row['Strategy']}** has "
        f"the highest mean compounded trade return at **{best_mean_row['mean_return']:.2%}**, and "
        f"**{shortest_row['Strategy']}** the shortest average hold at "
        f"**{shortest_row['avg_holding']:.1f} bars**."
    )
)

# %% [markdown]
# 1. **由另一模型生成的特征必须采用样本外方式产生。** 退出模型以入场模型的概率作为输入。如果该概率来自一个在同一行上拟合的模型，它会比生产环境中可能得到的结果更加准确，退出模型也会依赖这种线上不可能达到的准确度。扩展窗口流程在每个折边界设置隔离期，使训练特征更接近线上特征。
#
# 2. **凡是前瞻标签跨越边界之处，都要设置隔离期。** 不只训练集与测试集的划分边界需要这样做：折外流程中的每个折边界也存在同样问题，因为某一折最后一行的标签会读到下一折的数据。
#
# 3. **AUC 更高不代表策略更好。** AUC 衡量所有 K 线的排序表现。交易规则则根据阈值采取行动、持有一段时间，并依据仓位的实际收益评判。两者可能朝相反方向变化，因此这里同时报告两者，并直接解读交易层面的结果，而非从分数推断结果。
#
# 4. **检查组合规则实际由什么条件触发。** 满足两个条件之一就退出，听起来像是在两者之间折中。但如果其中一个条件在几乎每根 K 线上都满足——正如置信度下降条件，因为稀有事件模型几乎处处给出低概率——组合规则实际上就等同于这一条件，另一个条件没有任何贡献。
#
# 5. **在训练行上估计阈值并原样应用于测试行，才构成测试；在测试行上重新拟合则不算。** 这里的入场阈值是训练收益的一个分位数。若在测试期重新计算阈值，结果会更好看，却不再衡量任何有效的样本外表现。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只使用一个固定测试区间，且仅运行一次。其规模不足以区分 AUC 相差千分位的两个模型；这里也没有报告差异中有多少来自抽样波动。
# - 未计入成本。各规则的主要差异在于退出频率，而这正是交易成本影响的方面，因此计入成本后，比较结果可能会改变排序。
# - 信号分析中的五分位切点是根据所展示的测试概率估计的，因此这些分箱描述的是当前样本，而非可直接向前应用的规则。
# - 入场策略有意保持稀疏，大部分样本时间都为空仓。因此，交易层面的平均指标只基于相对较少的仓位。
#
# **下一节**：`09_deep_hedging` 将把“何时退出”的规则替换为学习“持有多少”的网络。
#
# **教材对应内容**：第 19 章第 19.7 节。
