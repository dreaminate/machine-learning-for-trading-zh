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

# %% [markdown] tags=[]
# <a id="causal-analysis-for-trading-decisions-a-momentum-case-study"></a>
#
# # 交易决策的因果分析：动量案例研究
#
# **第 15 章：使用机器学习进行因果估计**
# **Docker 镜像**：`ml4t`
#
# 将因果推断用于交易决策，并考察策略进入留出期后，它能回答哪些问题、又不能解决哪些问题。
#
# **章节参考**：第 15.4 节及其按市场状态调整仓位规模的案例研究。
#
# **要回答的问题**：动量是否会因果性地影响远期收益率？这种影响是否随波动率状态而变化？
#
# **方法**：
# 1. 明确划分训练集和测试集（不引入前视偏差）。
# 2. 仅使用训练数据估计因果效应。
# 3. 将按市场状态调整的资产配置应用于留出的测试期。
# 4. 与朴素基准和简单替代方案进行比较。
# 5. 纳入交易成本。
#
# 本 notebook 展示的是这套流程；在当前数据上，流程得到的结果是样本内改进未能延续到留出期。这是常见结果，也是设置数据划分的原因。
#
# **学习目标**：
# - 仅用训练数据估计因果效应，并将估计结果应用于留出期。
# - 区分因果估计能够确立什么，以及它在回测中实际带来的收益。
# - 将按市场状态区分的效应转换为仓位规模，并与完全不使用因果方法的基准进行比较。
#
# **预备条件**：通过 [`03_econml_dml`](03_econml_dml.ipynb) 了解 DML 方法，并准备由特征流程构建的 ETF 建模数据集。
#
# <a id="causal-design-contract"></a>
#
# ## 因果设计约定
#
# | 要素 | 本 notebook 中的定义 |
# |---|---|
# | 分析单位 | ETF 建模面板中每个 ETF-日期对应的一行 |
# | 处理变量 | `skip_recent_6_1` 动量（连续变量） |
# | 结果变量 | `fwd_ret_21d`（21 日远期收益率） |
# | 控制变量（W） | `vol_21d`、`vol_63d`、`vol_126d`、`yield_curve_slope` |
# | 效应修饰变量（X） | `market_volatility`（SPY 的 63 日波动率）及高/低波动状态指标，通过 CausalForestDML 纳入 |
# | 效应识别假设 | 给定四个控制变量后，处理的选择仅依赖可观测变量；CATE 随实现波动率平滑变化 |
# | 主要失败模式 | 未观测混杂；CATE 样本外泛化失败；交易成本侵蚀收益 |
# | 估计目标 | 由 CausalForestDML 得到的 ATE 和按市场状态区分的 CATE；下游交易规则按 CATE 的符号 × 数值大小缩放仓位 |

# %% [markdown] tags=[]
# <a id="1-setup-and-configuration"></a>
#
# ## 1. 设置与配置

# %% tags=[]
"""交易决策的因果分析：将基于 DML 的因果估计应用于动量交易策略。"""

import datetime
import json
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor

import utils.style  # noqa: F401  # 注册并启用 ml4t Plotly 模板
from utils.cv_splits import most_recent_split
from utils.modeling import load_modeling_dataset
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# scikit-learn 会在每次拟合干扰模型时重复提示：模型使用带特征名的数据框拟合，却用普通数组进行预测；这是 EconML 内部操作导致的。收敛警告和数值警告仍会显示。
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.validation")

# 尝试导入 EconML
try:
    from econml.dml import CausalForestDML, LinearDML

    ECONML_AVAILABLE = True
    print("EconML available")
except Exception as e:
    print(f"EconML unavailable ({type(e).__name__}: {e})")
    print("Install/fix with: uv pip install econml")
    ECONML_AVAILABLE = False

# %% tags=["parameters"]
# 配置项
CASE_STUDY_ID = "etfs"
PRIMARY_LABEL = "fwd_ret_21d"
MAX_SYMBOLS = 0
SEED = 42
RETRAIN = True  # 从原始数据重新拟合；设为 False 可复用之前生成的缓存
MAX_SAMPLES = 0

# 动量参数
FORWARD_DAYS = 21  # 远期收益率跨度（与标签一致）

# 策略参数
N_QUANTILES = 5  # 五分位投资组合
# 每个日期至少需要这么多组完整观测，横截面秩相关才值得纳入 IC 平均值；只有五个标的的横截面只是噪声。
MIN_IC_NAMES = 20

# 交易成本：流动性较好的 ETF 双边往返成本为 10 个基点
TRANSACTION_COST_BPS = 10

# DML 参数
CV_FOLDS = 5
RUN_TAG = "full"  # 缓存产物的后缀
SYMBOL_SUBSET = []
DML_NUISANCE_ESTIMATORS = 100
CF_MODEL_ESTIMATORS = 100
CF_FOREST_ESTIMATORS = 500

# %% tags=[]
set_global_seeds(SEED)

CACHE_TAG = RUN_TAG
OUTPUT_DIR = get_output_dir(15, "momentum_causal_trading")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DML_CACHE_PATH = OUTPUT_DIR / f"dml_artifacts_{CASE_STUDY_ID}_{PRIMARY_LABEL}_{CACHE_TAG}.json"

print("Momentum Causal Trading Configuration:")
print(f"  Forward: {FORWARD_DAYS} days")
print(f"  Transaction cost: {TRANSACTION_COST_BPS} bps")
print(f"  Run tag: {RUN_TAG}")
print(f"  Retrain DML artifacts: {RETRAIN}")

# %% [markdown] tags=[]
# <a id="2-load-etf-features-from-modeling-pipeline"></a>
#
# ## 2. 从建模流程加载 ETF 特征
#
# 使用 `load_modeling_dataset()` 加载案例研究流程生成的预计算动量特征（第 8 章）、时序特征（第 9 章）和标签。

# %% tags=[]
mds = load_modeling_dataset(CASE_STUDY_ID, PRIMARY_LABEL, max_symbols=MAX_SYMBOLS)
splits = mds.splits

# 关键列
treatment_col = "skip_recent_6_1"  # 跳过近期窗口的 6 个月动量
outcome_col = mds.label_col
date_col = mds.date_col

# 交易策略需要动量、波动率和市场状态
needed_cols = [
    date_col,
    "symbol",
    treatment_col,
    outcome_col,
    "vol_63d",
    "regime",
    "yield_curve_slope",
    "vol_21d",
    "vol_126d",
]

available = set(mds.dataset.columns)
analysis_cols = [c for c in needed_cols if c in available]

# 转换为 pandas，以便进行后续分析
features_df = mds.dataset.select(analysis_cols).drop_nulls().sort(date_col)
print(
    f"Feature dataset: {features_df.shape[0]:,} observations across {features_df['symbol'].n_unique()} ETFs"
)
print(f"Date range: {features_df[date_col].min()} to {features_df[date_col].max()}")

# 可选的资产子集，可加快运行
if SYMBOL_SUBSET:
    features_df = features_df.filter(pl.col("symbol").is_in(SYMBOL_SUBSET))
    print(f"Reduced to {features_df['symbol'].n_unique()} assets")

# %% [markdown] tags=[]
# <a id="defining-the-market-volatility-regime"></a>
#
# ### 定义市场波动率状态
#
# 使用全市场波动率定义市场状态（以 SPY 作为代理变量）。
# 这可能是混杂因素，也可能是效应修饰变量。


# %% tags=[]
def assign_volatility_regime(features_df, date_col, splits):
    """使用留出期之前确定的阈值标注市场波动率状态。"""
    if "regime" in features_df.columns:
        # 第 8 章的特征中已计算市场状态。
        # 将数值型状态映射为字符串标签，供策略逻辑使用。
        # 若有 SPY 数据则使用 SPY；否则回退到横截面波动率中位数。
        if features_df.filter(pl.col("symbol") == "SPY").height > 0:
            market_vol = (
                features_df.filter(pl.col("symbol") == "SPY")
                .select([date_col, "vol_63d"])
                .rename({"vol_63d": "market_volatility"})
            )
            market_vol_source = "SPY"
        else:
            market_vol = (
                features_df.group_by(date_col)
                .agg(pl.col("vol_63d").median().alias("market_volatility"))
                .sort(date_col)
            )
            market_vol_source = "cross-sectional median"

        # 从时间窗口读取最新一折验证期的起始时间作为边界，而不依赖列表中的位置。
        holdout_boundary = datetime.date.fromisoformat(
            str(most_recent_split(splits)["val_start"])[:10]
        )

        # 仅使用留出期之前的数据计算市场状态阈值。
        train_market_vol = market_vol.filter(pl.col(date_col) < holdout_boundary)
        vol_values = train_market_vol["market_volatility"].drop_nulls().to_numpy()
        if len(vol_values) == 0:
            vol_values = (
                features_df.filter(pl.col(date_col) < holdout_boundary)["vol_63d"]
                .drop_nulls()
                .to_numpy()
            )
            market_vol_source = f"{market_vol_source} fallback"

        low_thresh = np.percentile(vol_values, 33)
        high_thresh = np.percentile(vol_values, 67)

        print(f"Regime thresholds (source={market_vol_source}):")
        print(f"  Low volatility: < {low_thresh:.2%}")
        print(f"  High volatility: > {high_thresh:.2%}")

        market_vol = market_vol.with_columns(
            pl.when(pl.col("market_volatility") < low_thresh)
            .then(pl.lit("low_vol"))
            .when(pl.col("market_volatility") > high_thresh)
            .then(pl.lit("high_vol"))
            .otherwise(pl.lit("mid_vol"))
            .alias("regime_label")
        )

        features_df = features_df.join(
            market_vol.select([date_col, "market_volatility", "regime_label"]),
            on=date_col,
            how="inner",
        )
    else:
        # 回退方案：根据 vol_63d 计算。
        features_df = features_df.with_columns(
            pl.lit("mid_vol").alias("regime_label"),
            pl.col("vol_63d").alias("market_volatility"),
        )
    return features_df


features_df = assign_volatility_regime(features_df, date_col, splits)

# %% [markdown] tags=[]
# <a id="the-traintest-split"></a>
#
# ### 训练集与测试集的划分
#
# 使用建模流程提供的 walk-forward 划分。
# 训练集：除最后一个验证期外的所有折。
# 测试集：最后一个验证期（最新数据）。

# %% tags=[]
# 从时间窗口读取最新一折，而不依赖列表中的位置。
_latest_split = most_recent_split(splits)
TRAIN_END = _latest_split["train_end"]
TEST_START = _latest_split["val_start"]

_train_end = datetime.date.fromisoformat(str(TRAIN_END)[:10])
_test_start = datetime.date.fromisoformat(str(TEST_START)[:10])
train_df = features_df.filter(pl.col(date_col) <= _train_end)
test_df = features_df.filter(pl.col(date_col) >= _test_start)

if MAX_SAMPLES and train_df.height > MAX_SAMPLES:
    print(f"Taking most recent {MAX_SAMPLES:,} training rows from {train_df.height:,}")
    train_df = train_df.tail(MAX_SAMPLES)

assert _train_end < _test_start, f"Train end {_train_end} must precede test start {_test_start}"
assert train_df[date_col].max() < test_df[date_col].min(), (
    "Train and test date ranges overlap - split logic is broken"
)

print(f"\nTrain set: {len(train_df):,} observations")
print(f"Test set:  {len(test_df):,} observations")
print(f"Train end: {TRAIN_END}")
print(f"Test start: {TEST_START}")

print("\nRegime distribution (TRAIN):")
print(train_df.group_by("regime_label").agg(pl.len().alias("count")))

print("\nRegime distribution (HOLDOUT):")
print(test_df.group_by("regime_label").agg(pl.len().alias("count")))

# %% [markdown] tags=[]
# <a id="3-training-period-estimate-causal-effects"></a>
#
# ## 3. 训练期：估计因果效应
#
# 所有因果模型都只在训练数据上拟合，随后将这些估计应用于留出的测试期。

# %% tags=[]
print("\n" + "=" * 60)
print("TRAINING PERIOD ANALYSIS")
print("=" * 60)

train_pd = train_df.to_pandas()


def cross_sectional_ic(frame: pd.DataFrame) -> float:
    """计算各日期横截面 Spearman 相关系数的平均值。

    策略会将每个日期的横截面分成五分位，因此它实际交易的是日期内的关联。若将所有标的-日期行合并后只计算一个 Spearman 相关系数，就会把该关联与市场自身的时间序列混在一起；二者的符号甚至可能不同。秩在每个日期内单独计算，完整观测对少于 `MIN_IC_NAMES` 的日期不计入平均值。
    """
    pairs = frame[[date_col, treatment_col, outcome_col]].dropna()
    per_date = pairs.groupby(date_col).apply(
        lambda g: (
            stats.spearmanr(g[treatment_col], g[outcome_col])[0]
            if len(g) >= MIN_IC_NAMES
            else np.nan
        ),
        include_groups=False,
    )
    return float(per_date.mean())


train_ic = cross_sectional_ic(train_pd)
print(f"\nMomentum IC (train): {train_ic:.4f}")

print("\nIC by Regime (train):")
for regime_label in ["low_vol", "mid_vol", "high_vol"]:
    regime_data = train_pd[train_pd["regime_label"] == regime_label]
    if len(regime_data) > 50:
        ic = cross_sectional_ic(regime_data)
        print(f"  {regime_label}: IC = {ic:.4f} (n={len(regime_data):,})")

# %% [markdown] tags=[]
# <a id="estimating-the-effect-with-dml"></a>
#
# ### 使用 DML 估计效应
#
# 我们估计：
# 1. 平均处理效应（ATE）——整体动量效应。
# 2. 按市场状态区分的条件平均处理效应（CATE）。

# %% tags=[]
# 为 DML 准备训练数组
ate = None
ate_ci = (np.nan, np.nan)
naive_estimate = None
cate_by_regime = None
cate_std_by_regime = None

if ECONML_AVAILABLE:
    print("\n=== CAUSAL ANALYSIS (DML) ON TRAINING DATA ===\n")
    train_pd["regime_high"] = (train_pd["regime_label"] == "high_vol").astype(float)
    train_pd["regime_low"] = (train_pd["regime_label"] == "low_vol").astype(float)

    # 效应修饰变量（X）：处理效应可能随之变化的变量。
    # 控制变量（W）：处理前的混杂因素，用于对 Y 和 T 去混杂。
    # 混用两类变量会模糊 CATE 的变化来源，因此将它们分别声明。
    effect_modifier_cols = ["market_volatility", "regime_high", "regime_low"]
    control_cols = [
        c for c in ["vol_21d", "vol_63d", "vol_126d", "yield_curve_slope"] if c in train_pd.columns
    ]

    Y_full = train_pd[outcome_col].values
    T_full = train_pd[treatment_col].values
    X_full = train_pd[effect_modifier_cols].values
    W_full = train_pd[control_cols].values if control_cols else np.zeros((len(Y_full), 0))

    valid_mask = ~(np.isnan(Y_full) | np.isnan(T_full) | np.any(np.isnan(X_full), axis=1))
    if W_full.shape[1] > 0:
        valid_mask &= ~np.any(np.isnan(W_full), axis=1)
    valid_idx = valid_mask
    Y = Y_full[valid_idx]
    T = T_full[valid_idx]
    X = X_full[valid_idx]
    W = W_full[valid_idx] if W_full.shape[1] > 0 else None
    train_pd_valid = train_pd.iloc[valid_idx].copy()
    print(f"DML sample size (train): {len(Y):,} observations")
    print(f"  Effect modifiers (X): {effect_modifier_cols}")
    print(f"  Controls (W):         {control_cols}")
else:
    print("Skipping DML analysis - EconML not available")


# %% [markdown] tags=[]
# <a id="walk-forward-cross-fitting-splits"></a>
#
# ### Walk-Forward 交叉拟合的折
#
# 交叉拟合使用本章流程提供的 walk-forward 时序安排（`mds.splits`），并限制在训练期内。不使用 sklearn `TimeSeriesSplit` 作为回退方案。


# %% tags=[]
def build_walk_forward_cv_splits(train_dates: pd.Series, valid_mask: np.ndarray) -> list:
    """根据建模流程的时序边界构建 EconML 兼容的 walk-forward 划分。"""
    train_dates = pd.to_datetime(train_dates)
    train_end_ts = pd.to_datetime(TRAIN_END)
    raw_splits = []

    for split in splits:
        val_end_ts = pd.to_datetime(split["val_end"])
        if val_end_ts > train_end_ts:
            continue

        train_mask = (train_dates >= split["train_start"]) & (train_dates <= split["train_end"])
        val_mask = (train_dates >= split["val_start"]) & (train_dates <= split["val_end"])
        train_idx = np.where(train_mask.to_numpy())[0]
        val_idx = np.where(val_mask.to_numpy())[0]
        if len(train_idx) > 0 and len(val_idx) > 0:
            raw_splits.append((train_idx, val_idx))

    if not raw_splits:
        raise ValueError("No walk-forward splits available for training period")

    raw_splits = raw_splits[-CV_FOLDS:]
    pos_map = np.full(len(valid_mask), -1, dtype=int)
    pos_map[np.flatnonzero(valid_mask)] = np.arange(valid_mask.sum())

    cv_splits = []
    for train_idx, val_idx in raw_splits:
        train_valid = pos_map[train_idx[valid_mask[train_idx]]]
        val_valid = pos_map[val_idx[valid_mask[val_idx]]]
        if len(train_valid) > 0 and len(val_valid) > 0:
            cv_splits.append((train_valid, val_valid))

    if not cv_splits:
        raise ValueError("No valid walk-forward splits after filtering missing rows")

    return cv_splits


# %% [markdown] tags=[]
# <a id="cached-dml-artifacts"></a>
#
# ### 缓存的 DML 产物
#
# 拟合因果森林的计算成本较高，因此会将其生成的估计结果写入 notebook 同目录下的缓存。`RETRAIN` 默认为 `True`，因此每次运行都会根据原始建模数据集重新拟合，并且只会写入缓存。发布的渲染结果必须能由随附代码复现；命中缓存不等于复现，因为缓存中的数值来自写入缓存时所使用的估计器。
#
# 在迭代调试下方策略代码时，可以将其设为 `False`；此时因果估计是输入，不在修改范围内。缓存会记录构建时使用的效应修饰变量列和控制变量列，只要其中任一列发生变化就会拒绝使用，因此不会悄然为不同设定给出结果；但它无法检测估计器内部发生的变化。

# %% tags=[]
DML_CACHE_SCHEMA = "v3_xw_wfcv"

need_dml_fit = False
if ECONML_AVAILABLE:
    need_dml_fit = RETRAIN or not DML_CACHE_PATH.exists()
    if not need_dml_fit:
        with open(DML_CACHE_PATH, encoding="utf-8") as f:
            cached = json.load(f)
        cached_schema = cached.get("schema_version")
        cached_x = cached.get("effect_modifier_cols")
        cached_w = cached.get("control_cols")
        if (
            cached_schema != DML_CACHE_SCHEMA
            or cached_x != effect_modifier_cols
            or cached_w != control_cols
        ):
            print(
                "Cached DML artifacts use a different X/W specification "
                f"(schema={cached_schema}); refitting."
            )
            need_dml_fit = True
        else:
            ate = float(cached["ate"])
            ate_ci = (float(cached["ate_ci"][0]), float(cached["ate_ci"][1]))
            naive_estimate = float(cached["naive_estimate"])
            cate_by_regime = {k: float(v) for k, v in cached["cate_by_regime"].items()}
            cate_std_by_regime = {k: float(v) for k, v in cached["cate_std_by_regime"].items()}
            print(f"Loaded cached DML artifacts from {DML_CACHE_PATH}")
    if need_dml_fit:
        print(f"Refitting DML (cache miss or RETRAIN=True): {DML_CACHE_PATH.name}")


# %% [markdown] tags=[]
# <a id="fitting-lineardml-and-causalforestdml"></a>
#
# ### 拟合 LinearDML 和 CausalForestDML

# %% tags=[]
if ECONML_AVAILABLE and need_dml_fit:
    from sklearn.linear_model import LinearRegression

    wf_cv = build_walk_forward_cv_splits(train_pd[date_col], valid_idx)
    print(f"Using {len(wf_cv)} walk-forward folds for EconML cross-fitting")

    n_est = DML_NUISANCE_ESTIMATORS
    dml = LinearDML(
        model_y=GradientBoostingRegressor(n_estimators=n_est, max_depth=3, random_state=SEED),
        model_t=GradientBoostingRegressor(n_estimators=n_est, max_depth=3, random_state=SEED),
        cv=wf_cv,
        random_state=SEED,
    )
    print("Fitting LinearDML on training data...")
    dml.fit(Y, T, X=X, W=W)
    # 存在效应修饰变量时，ATE 是训练样本上 CATE 的平均值。
    ate = float(dml.ate(X=X))
    ate_ci_raw = dml.ate_interval(X=X, alpha=0.05)
    ate_ci = (float(ate_ci_raw[0]), float(ate_ci_raw[1]))

    naive_model = LinearRegression()
    naive_model.fit(T.reshape(-1, 1), Y)
    naive_estimate = float(naive_model.coef_[0])


# %% tags=[]
if ECONML_AVAILABLE and need_dml_fit:
    cf = CausalForestDML(
        model_y=GradientBoostingRegressor(
            n_estimators=CF_MODEL_ESTIMATORS,
            max_depth=3,
            random_state=SEED,
        ),
        model_t=GradientBoostingRegressor(
            n_estimators=CF_MODEL_ESTIMATORS,
            max_depth=3,
            random_state=SEED,
        ),
        n_estimators=CF_FOREST_ESTIMATORS,
        max_depth=5,
        cv=wf_cv,
        random_state=SEED,
    )
    print("Fitting CausalForestDML on training data with walk-forward cross-fitting...")
    cf.fit(Y, T, X=X, W=W)
    train_pd_valid["cate"] = cf.effect(X=X)
    cate_by_regime = train_pd_valid.groupby("regime_label")["cate"].mean().to_dict()
    cate_std_by_regime = train_pd_valid.groupby("regime_label")["cate"].std().to_dict()

    dml_payload = {
        "schema_version": DML_CACHE_SCHEMA,
        "effect_modifier_cols": effect_modifier_cols,
        "control_cols": control_cols,
        "ate": ate,
        "ate_ci": [ate_ci[0], ate_ci[1]],
        "naive_estimate": naive_estimate,
        "cate_by_regime": {k: float(v) for k, v in cate_by_regime.items()},
        "cate_std_by_regime": {k: float(v) for k, v in cate_std_by_regime.items()},
    }
    with open(DML_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(dml_payload, f, indent=2)
    print(f"Saved DML artifacts to {DML_CACHE_PATH}")


# %% [markdown] tags=[]
# <a id="the-ate-and-the-cate-by-regime"></a>
#
# ### 总体 ATE 与各市场状态下的 CATE

# %% tags=[]
if ECONML_AVAILABLE:
    bias_pct = (naive_estimate - ate) / abs(ate) * 100 if ate else 0.0
    print(f"\nAverage Treatment Effect (ATE): {ate:.6f}")
    print(f"  95% CI: [{ate_ci[0]:.6f}, {ate_ci[1]:.6f}]")
    print(f"  Naive OLS: {naive_estimate:.6f} (bias: {bias_pct:.1f}%)")
    print("Conditional Average Treatment Effect (CATE) by Regime:")
    for regime_label in ["low_vol", "mid_vol", "high_vol"]:
        regime_cate = cate_by_regime.get(regime_label, 0.0)
        regime_std = cate_std_by_regime.get(regime_label, 0.0)
        print(f"  {regime_label}: CATE = {regime_cate:.6f} (std: {regime_std:.6f})")

# %% [markdown] tags=[]
# <a id="4-define-trading-strategies"></a>
#
# ## 4. 定义交易策略
#
# 定义三种策略进行比较：
# 1. **朴素策略**：在所有市场状态下保持相同的动量敞口。
# 2. **因果信息策略**：根据训练期估计的 CATE 调整敞口。
# 3. **简单启发式策略**：在高波动期降低敞口（不使用因果方法）。
#
# <a id="where-the-heuristic-factors-come-from"></a>
#
# ### 启发式因子的由来
#
# `SIMPLE_HEURISTIC` 编码的是从业者的直觉，而非估计结果：平静市场提高敞口，中等状态保持中性，高波动时降低敞口，因为普遍认为动量策略在危机中会失效。下方会打印这些因子。设置它们，是为了给因果策略提供一个无需构建成本的比较基准；这一比较决定因果方法是否值得采用。

# %% tags=[]
MIN_SCALING_FLOOR = 0.5
MAX_SCALING_CAP = 1.5
SHRINKAGE = 0.5


def compute_regime_scaling(
    cate_by_regime: dict,
    cate_std_by_regime: dict | None = None,
) -> dict:
    """使用信噪比将 CATE 估计转换为市场状态缩放因子。

    每个市场状态的因子结合训练期 CATE 的符号和大小，以及用状态内标准差衡量的估计不确定性。估计较弱或噪声较大的状态会向中性敞口收缩；输出会截断在 [MIN_SCALING_FLOOR, MAX_SCALING_CAP] 内。

    所有市场状态都使用相同单位评分。只要至少一个状态具有可用标准差，其他缺失或为零的标准差就会用其余标准差的中位数填补，因此所有评分都是信噪比。只有当没有任何状态具有可用标准差时，函数才会对所有状态同时回退到原始点估计；这样 ``max_abs_score`` 就不会将信噪比与原始 CATE 混在一起相除。
    """
    if not cate_by_regime:
        return {"low_vol": 1.0, "mid_vol": 1.0, "high_vol": 1.0}

    # 所有市场状态都使用相同单位评分；为何如此，见上方说明。
    stds = cate_std_by_regime or {}
    usable_stds = [float(s) for s in stds.values() if np.isfinite(s) and s > 0]
    median_std = float(np.median(usable_stds)) if usable_stds else None

    signal_to_noise: dict[str, float] = {}
    for regime, cate in cate_by_regime.items():
        std = stds.get(regime, np.nan)
        if median_std is None:
            # 所有状态都没有可用标准差，因此所有状态均使用原始点估计。
            signal_to_noise[regime] = float(cate)
        elif not np.isfinite(std) or std <= 0:
            signal_to_noise[regime] = float(cate) / median_std
        else:
            signal_to_noise[regime] = float(cate) / float(std)

    max_abs_score = max(abs(v) for v in signal_to_noise.values())
    if max_abs_score == 0:
        return {regime: 1.0 for regime in cate_by_regime}

    scaling: dict[str, float] = {}
    for regime, score in signal_to_noise.items():
        raw_scale = 1.0 + SHRINKAGE * (score / max_abs_score)
        scaling[regime] = float(np.clip(raw_scale, MIN_SCALING_FLOOR, MAX_SCALING_CAP))

    return scaling


NAIVE_SCALING = {"low_vol": 1.0, "mid_vol": 1.0, "high_vol": 1.0}
SIMPLE_HEURISTIC = {"low_vol": 1.2, "mid_vol": 1.0, "high_vol": 0.6}

if ECONML_AVAILABLE and cate_by_regime:
    CAUSAL_SCALING = compute_regime_scaling(cate_by_regime, cate_std_by_regime)
else:
    CAUSAL_SCALING = SIMPLE_HEURISTIC

print("Strategy Scaling Factors:")
print(f"  Naive:     {NAIVE_SCALING}")
print(f"  Causal:    {CAUSAL_SCALING}")
print(f"  Heuristic: {SIMPLE_HEURISTIC}")


# %% [markdown] tags=[]
# <a id="backtest-helpers"></a>
#
# ### 回测辅助函数
#
# 动量回测的辅助函数：五分位分组、按仓位加权的收益，以及根据换手率计算的交易成本。


# %% tags=[]
def _assign_quintiles(frame, treatment_col, n_quantiles):
    """在每个日期自身的横截面内为每行计算五分位排名。"""

    def bucket(values):
        try:
            return pd.qcut(
                values,
                q=n_quantiles,
                labels=range(1, n_quantiles + 1),
                duplicates="drop",
            ).astype(float)
        except ValueError:
            # 该日期的不同取值少于分位组数；所有观测都放入中间组，因此不会建立多头或空头仓位。
            return pd.Series(float(n_quantiles // 2 + 1), index=values.index)

    return frame.groupby(date_col)[treatment_col].transform(bucket)


# %% [markdown] tags=[]
# 将多空原始仓位转换为按总敞口归一化的投资组合权重，使市场状态缩放确实改变总敞口。如果没有这一步归一化，全市场统一缩放会在按敞口加权的收益中相互抵消，只会通过换手率影响成本。


# %% tags=[]
def _assign_base_weights(frame, n_quantiles):
    """为每行计算按总敞口归一化的多空权重，并在每个日期内分别归一化。"""
    raw_signal = np.select(
        [frame["quantile"] == n_quantiles, frame["quantile"] == 1], [1.0, -1.0], default=0.0
    )
    raw = pd.Series(raw_signal, index=frame.index)
    gross = raw.abs().groupby(frame[date_col]).transform("sum")
    return (raw / gross).where(gross > 0, 0.0)


# %% [markdown] tags=[]
# 投资组合收益是横截面上权重 × 结果变量的总和；换手率是相邻日期之间权重变化绝对值的总和。


# %% tags=[]
def _compute_portfolio_returns(df, outcome_col, cost_bps):
    """根据权重计算毛收益、换手率、成本和净收益。"""
    contribution = df["weight"] * df[outcome_col]
    portfolio_returns = contribution.groupby(df[date_col]).sum().reset_index(name="strategy_return")

    df_sorted = df.sort_values(["symbol", date_col]).copy()
    df_sorted["weight_change"] = (
        df_sorted.groupby("symbol")["weight"].diff().fillna(df_sorted["weight"]).abs()
    )
    turnover = df_sorted.groupby(date_col)["weight_change"].sum().reset_index(name="turnover")

    strategy_returns = portfolio_returns.merge(turnover, on=date_col, how="left")
    strategy_returns["turnover"] = strategy_returns["turnover"].fillna(0.0)
    cost_rate = cost_bps / 10_000
    strategy_returns["cost"] = strategy_returns["turnover"] * cost_rate
    strategy_returns["net_return"] = strategy_returns["strategy_return"] - strategy_returns["cost"]
    return strategy_returns


# %% [markdown] tags=[]
# 将五分位分组、权重归一化、市场状态缩放和换手成本整合到一个回测函数中，用于训练期和测试期。


# %% tags=[]
def backtest_momentum_strategy(
    df: pd.DataFrame,
    regime_scaling: dict,
    n_quantiles: int = 5,
    cost_bps: float = 0,
    treatment_col: str = "skip_recent_6_1",
    outcome_col: str = "fwd_ret_21d",
) -> pd.DataFrame:
    """基于投资组合权重回测按市场状态缩放的动量多空策略。"""
    df = df.copy()

    df["quantile"] = _assign_quintiles(df, treatment_col, n_quantiles)
    df["base_weight"] = _assign_base_weights(df, n_quantiles)

    df["weight"] = df["base_weight"]
    for regime, scale in regime_scaling.items():
        mask = df["regime_label"] == regime
        df.loc[mask, "weight"] = df.loc[mask, "base_weight"] * scale

    return _compute_portfolio_returns(df, outcome_col, cost_bps)


# %% [markdown] tags=[]
# <a id="5-out-of-sample-evaluation"></a>
#
# ## 5. 样本外评估
#
# 上述所有内容——市场状态阈值、CATE 估计及由此得到的缩放因子——都只在训练期拟合。现在三者都已固定，测试期第一次使用它们。

# %% tags=[]
print("\n" + "=" * 60)
print("OUT-OF-SAMPLE EVALUATION (HOLDOUT PERIOD)")
print("=" * 60)

test_pd = test_df.to_pandas()

# 测试期 IC，定义与训练期相同，均按日期内横截面计算。
test_ic = cross_sectional_ic(test_pd)
print(f"\nMomentum IC (test): {test_ic:.4f}")
print(f"IC change from train: {test_ic - train_ic:+.4f}")

# 在留出数据上运行回测。
print("\nRunning backtests on test period...")

naive_test = backtest_momentum_strategy(
    test_pd, NAIVE_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
causal_test = backtest_momentum_strategy(
    test_pd, CAUSAL_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
heuristic_test = backtest_momentum_strategy(
    test_pd, SIMPLE_HEURISTIC, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)


# %% [markdown] tags=[]
# 计算各策略可比较的风险/收益指标。


# %% tags=[]
def compute_metrics(returns: pd.Series, name: str) -> dict:
    """计算重叠 21 日远期收益率的 Sharpe 比率。

    `returns` 每个持有日期对应一行 21 日远期收益率，因此相邻行共享 20 天的底层盈亏。通过 `cumprod` 对序列复利会把每天的盈亏重复计算 20 次；所以这里只报告 Sharpe 比率（除略去的 sqrt(N_OVERLAP) Newey-West 修正外，该比率不受重叠影响）。
    """
    periods_per_year = 252 / FORWARD_DAYS
    ann_return = returns.mean() * periods_per_year
    ann_vol = returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0
    return {
        "name": name,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
    }


# %% tags=[]
print("\n=== HOLDOUT PERIOD PERFORMANCE (After Costs) ===\n")

results = []
for name, strat_df in [
    ("Naive", naive_test),
    ("Causal", causal_test),
    ("Heuristic", heuristic_test),
]:
    metrics = compute_metrics(strat_df["net_return"], name)
    results.append(metrics)
    print(f"{name} Strategy:")
    print(f"  Ann. Return (mean × 252/{FORWARD_DAYS}): {metrics['ann_return']:.2%}")
    print(f"  Ann. Vol:                                {metrics['ann_vol']:.2%}")
    print(f"  Sharpe Ratio:                            {metrics['sharpe']:.2f}")
    print()

# %% [markdown] tags=[]
# <a id="in-sample-against-out-of-sample"></a>
#
# ### 样本内与样本外对比

# %% tags=[]
print("=== TRAINING PERIOD PERFORMANCE (For Comparison) ===\n")

naive_train = backtest_momentum_strategy(
    train_pd, NAIVE_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
causal_train = backtest_momentum_strategy(
    train_pd, CAUSAL_SCALING, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)
heuristic_train = backtest_momentum_strategy(
    train_pd, SIMPLE_HEURISTIC, N_QUANTILES, TRANSACTION_COST_BPS, treatment_col, outcome_col
)

train_results = []
for name, strat_df in [
    ("Naive", naive_train),
    ("Causal", causal_train),
    ("Heuristic", heuristic_train),
]:
    metrics = compute_metrics(strat_df["net_return"], name)
    train_results.append(metrics)
    print(f"{name} (train): Sharpe = {metrics['sharpe']:.2f}")

print("\n=== IN-SAMPLE VS OUT-OF-SAMPLE COMPARISON ===\n")
print(f"{'Strategy':<12} {'Train Sharpe':>12} {'Test Sharpe':>12} {'Degradation':>12}")
print("-" * 50)
for train_m, test_m in zip(train_results, results, strict=False):
    degradation = test_m["sharpe"] - train_m["sharpe"]
    print(
        f"{train_m['name']:<12} {train_m['sharpe']:>12.2f} {test_m['sharpe']:>12.2f} {degradation:>+12.2f}"
    )

# %% [markdown] tags=[]
# <a id="sensitivity-to-the-transaction-cost-assumption"></a>
#
# ### 对交易成本假设的敏感性

# %% tags=[]
print("\n=== TRANSACTION COST SENSITIVITY (HOLDOUT PERIOD) ===\n")

COST_SCENARIOS = [5, 10, 15, 20]

sensitivity_results = []
for cost_bps in COST_SCENARIOS:
    naive_sens = backtest_momentum_strategy(
        test_pd, NAIVE_SCALING, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )
    causal_sens = backtest_momentum_strategy(
        test_pd, CAUSAL_SCALING, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )
    heuristic_sens = backtest_momentum_strategy(
        test_pd, SIMPLE_HEURISTIC, N_QUANTILES, cost_bps, treatment_col, outcome_col
    )

    for name, strat_df in [
        ("Naive", naive_sens),
        ("Causal", causal_sens),
        ("Heuristic", heuristic_sens),
    ]:
        metrics = compute_metrics(strat_df["net_return"], name)
        sensitivity_results.append(
            {"cost_bps": cost_bps, "strategy": name, "sharpe": metrics["sharpe"]}
        )

print(f"{'Cost (bps)':<12} {'Naive':>10} {'Causal':>10} {'Heuristic':>10}")
print("-" * 45)
for cost_bps in COST_SCENARIOS:
    row = {r["strategy"]: r["sharpe"] for r in sensitivity_results if r["cost_bps"] == cost_bps}
    print(f"{cost_bps:<12} {row['Naive']:>10.2f} {row['Causal']:>10.2f} {row['Heuristic']:>10.2f}")

# %% [markdown] tags=[]
# <a id="the-three-strategies-side-by-side"></a>
#
# ### 并列比较三种策略

# %% tags=[]
# 将各策略收益合并到用于比较的 DataFrame 中。
comparison = naive_test[[date_col, "net_return"]].rename(columns={"net_return": "naive"})
comparison = comparison.merge(
    causal_test[[date_col, "net_return"]].rename(columns={"net_return": "causal"}),
    on=date_col,
)
comparison = comparison.merge(
    heuristic_test[[date_col, "net_return"]].rename(columns={"net_return": "heuristic"}),
    on=date_col,
)
# 每行是一个与相邻行重叠的 21 日远期收益率，因此对整个序列复利会将每天的盈亏重复计算 20 次。每隔 FORWARD_DAYS 行取一行可得到不重叠序列，进而用于构建财富曲线。
non_overlap = comparison.iloc[::FORWARD_DAYS].copy()
for strat in ["naive", "causal", "heuristic"]:
    non_overlap[f"cum_{strat}"] = (1 + non_overlap[strat]).cumprod()

colors = {
    "naive": COLORS["blue"],
    "causal": COLORS["amber"],
    "heuristic": COLORS["copper"],
}

# %% tags=[]
# 样本外结果的四面板比较。
fig = make_subplots(
    rows=2,
    cols=2,
    subplot_titles=(
        "Cumulative Returns",
        "Rolling 6-month Sharpe (126 rows of 21-day returns, annualized)",
        "Regime Scaling",
        "Drawdown",
    ),
)

for col, label in [
    ("cum_naive", "Naive"),
    ("cum_causal", "Causal"),
    ("cum_heuristic", "Heuristic"),
]:
    fig.add_trace(
        go.Scatter(
            x=non_overlap[date_col],
            y=non_overlap[col],
            name=label,
            line=dict(color=colors[col.replace("cum_", "")]),
        ),
        row=1,
        col=1,
    )


# %% tags=[]
for col, label in [("naive", "Naive"), ("causal", "Causal"), ("heuristic", "Heuristic")]:
    # 此处 126 行约为 6 个月。每行对应一个 21 日远期收益率，因此均值除以标准差得到 21 日 Sharpe；再乘 sqrt(252 / FORWARD_DAYS) 年化，这正是 `compute_metrics` 使用的因子。若改用 sqrt(252)，该面板的尺度就会相对于表格放大 sqrt(21) 倍。
    roll_sharpe = (
        comparison[col].rolling(126).mean()
        / comparison[col].rolling(126).std()
        * np.sqrt(252 / FORWARD_DAYS)
    )
    fig.add_trace(
        go.Scatter(
            x=comparison[date_col],
            y=roll_sharpe,
            name=label,
            line=dict(color=colors[col]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

regimes = ["low_vol", "mid_vol", "high_vol"]
for scaling, label, color in [
    (NAIVE_SCALING, "Naive", colors["naive"]),
    (CAUSAL_SCALING, "Causal", colors["causal"]),
    (SIMPLE_HEURISTIC, "Heuristic", colors["heuristic"]),
]:
    fig.add_trace(
        go.Bar(
            x=[f"{r} ({label})" for r in regimes],
            y=[scaling[r] for r in regimes],
            name=label,
            marker_color=color,
            showlegend=False,
        ),
        row=2,
        col=1,
    )


# %% tags=[]
for col, label in [("naive", "Naive"), ("causal", "Causal"), ("heuristic", "Heuristic")]:
    cum = (1 + non_overlap[col]).cumprod()
    fig.add_trace(
        go.Scatter(
            x=non_overlap[date_col],
            y=cum / cum.cummax() - 1,
            name=label,
            line=dict(color=colors[col]),
            showlegend=False,
        ),
        row=2,
        col=2,
    )

fig.update_layout(
    title="Holdout performance of the three regime-scaling rules",
    height=720,
    width=1100,
    barmode="group",
    margin=dict(t=80, b=80, l=70, r=50),
)
# 默认刻度字号下，倾斜 -45 度的九个类别标签会挤在一起。
fig.update_xaxes(tickfont=dict(size=9), row=2, col=1)
show_plotly_with_alt(
    fig,
    "Four panels comparing the naive, causal and heuristic regime-scaling rules over the "
    "holdout period, one line per rule in three of them. Top left plots cumulative net "
    "return from the non-overlapping series; top right plots a rolling six-month Sharpe "
    "ratio; bottom left is a grouped bar chart of the scaling factor each rule applies in "
    "the low, mid and high volatility regimes; bottom right plots drawdown from each rule's "
    "running peak. In all three line panels the rules track each other closely, and the "
    "cumulative curves end the holdout below where they started.",
)

# %% [markdown] tags=[]
# <a id="6-what-the-holdout-settles"></a>
#
# ## 6. 留出期能说明什么

# %% tags=[]
print("\n" + "=" * 60)
print("TRAIN AGAINST HOLDOUT")
print("=" * 60)

print(f"\nMomentum IC: {train_ic:.4f} in training, {test_ic:.4f} in the holdout")

# %% [markdown] tags=[]
# <a id="reading-the-comparison"></a>
#
# ### 如何解读比较结果
#
# 上方打印的信息系数（IC）描述的是信号本身，而不是基于信号构建的任何策略：它是按日期计算的动量与远期收益率横截面秩相关的平均值。训练期与留出期之间符号改变，说明三种规则共同依赖的关联并不稳定；这是理解这些策略时首先要知道的事。但这本身并不能说明策略赚了多少，因为这些规则交易的是五分位组合之间的收益差，并按市场状态调整敞口；IC 均值符号翻转也可能对应多种五分位收益形态。下方三个 Sharpe 比率才反映了各规则的实际表现；它们和 IC 都不能作为产生缩放因子的因果估计的证据。
#
# 在控制变量足够充分的前提下，因果分析说明的是训练期中的混杂问题。它不是预测，留出期也不是对该因果结论的检验。即使按市场状态区分的效应估计正确，策略仍可能无法获利，因为效应是否持续是另一个实证问题，当前估计并未对此作出判断。
#
# 由此有三点实际启示：
#
# - **与构建成本为零的基准比较。**`SIMPLE_HEURISTIC` 不使用因果方法。它与因果规则之间的差距，就是因果方法带来的收益；如果没有差距，那么在这里因果方法就没有带来额外收益。
# - **留意仓位规则的下限和上限。**缩放因子被截断在 `[MIN_SCALING_FLOOR, MAX_SCALING_CAP]` 内，并通过 `SHRINKAGE` 向中性敞口收缩，因此噪声较大的 CATE 不会产生大仓位。这既限制了损失，也限制了上行空间。
# - **相信结果之前，先改变成本假设。**上方的敏感性表格扫描了双边往返成本；如果策略排名随成本假设改变，那么该排名反映的是成本假设，而非策略本身。

# %% tags=[]
print("\nHoldout Sharpe by strategy:")
for r in results:
    print(f"  {r['name']:<12} {r['sharpe']:>6.2f}")
