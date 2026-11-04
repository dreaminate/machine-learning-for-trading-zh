# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: tags,-all
#     formats: py:percent,ipynb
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
# <a id="ols-and-the-inferential-toolkit"></a>
#
# # OLS 与推断工具
#
# **第 11 章 | 第 11.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 展示转向预测建模之前的经典推断方法。我们使用与第 11 章其余内容相同的 ETF 特征和标签，拟合 statsmodels OLS 模型，并介绍完整的推断工具：系数显著性、Gauss-Markov 诊断和稳健标准误。
#
# **学习目标**
#
# - 解读 statsmodels OLS 摘要：系数、标准误、t 统计量和 p 值
# - 检验面板数据的球形误差条件：异方差和残差自相关
# - 使用方差膨胀因子（VIF）识别多重共线性
# - 区分稳健标准误能够修复的问题和不能修复的问题
# - 理解推断诊断为何无法回答预测问题
#
# **书中对应内容**
#
# 第 11.1 节（“从推断到预测”）。下一个 notebook `02_regularization_paths` 将转向以预测为导向的框架。
#
# **预备知识**
#
# - 熟悉线性回归和 Gauss-Markov 假设。
# - 了解异方差、自相关和 VIF 的基本概念。
# - ETF 案例特征文件 `case_studies/etfs/features/financial.parquet`
#   （第 8 章产物），以及标签文件 `case_studies/etfs/labels/fwd_ret_21d.parquet`
#   （第 7 章产物）。

# %% [markdown]
# <a id="setup"></a>
#
# ## 配置

# %%
"""OLS 与推断工具：转向预测之前的经典推断诊断。"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from ml4t.diagnostic.metrics import compute_ic_hac_stats, cross_sectional_ic_series
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

from utils.cv_splits import generate_cv_splits
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds
from utils.style import show_with_alt

# %% tags=["parameters"]
SEED = 42
MAX_SYMBOLS = 0
MAX_TRAIN_ROWS = 0
VIF_MAX_ROWS = 0

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="load-features-and-labels"></a>
#
# ## 加载特征和标签
#
# 我们使用与第 11 章其余内容相同的 ETF 案例数据：第 8 章的金融特征，以及第 7 章的 21 日前瞻收益标签。

# %%
CASE_DIR = get_case_study_dir("etfs")

FEATURES_PATH = CASE_DIR / "features" / "financial.parquet"
LABELS_PATH = CASE_DIR / "labels" / "fwd_ret_21d.parquet"

assert FEATURES_PATH.exists(), f"Features not found: {FEATURES_PATH}\nRun Ch8 ETF features first."
assert LABELS_PATH.exists(), f"Labels not found: {LABELS_PATH}\nRun Ch7 ETF labels first."

features_df = pl.read_parquet(FEATURES_PATH).with_columns(pl.col("timestamp").cast(pl.Date))
labels_df = pl.read_parquet(LABELS_PATH).with_columns(pl.col("timestamp").cast(pl.Date))

# %%
TARGET_COL = "fwd_ret_21d"
ASSET_COL = "symbol"
LABEL_HORIZON_DAYS = 21  # TARGET_COL 中的前瞻窗口长度；用于设定下方所有重叠修正

df = features_df.join(labels_df, on=["timestamp", ASSET_COL], how="inner")

META_COLS = {"timestamp", ASSET_COL, TARGET_COL}
FEATURE_COLS = sorted(c for c in df.columns if c not in META_COLS)

# 删除完全为空的特征（测试所用资产范围缩小时可能会出现）
all_null = [c for c in FEATURE_COLS if df[c].null_count() == df.height]
if all_null:
    print(f"Dropping {len(all_null)} all-null features: {all_null}")
    df = df.drop(all_null)
    FEATURE_COLS = [c for c in FEATURE_COLS if c not in all_null]

# 将 inf/NaN 替换为空值，然后删除所有空值
df = df.with_columns(
    [
        pl.when(pl.col(c).is_nan() | pl.col(c).is_infinite())
        .then(None)
        .otherwise(pl.col(c))
        .alias(c)
        for c in FEATURE_COLS
    ]
)
df = df.drop_nulls(subset=FEATURE_COLS + [TARGET_COL]).sort(["timestamp", ASSET_COL])

# %% [markdown]
# 第 8 章将 `skip_recent` 和 `mom_accel` 特征构造为不同收益期限之间的差值，因此 `skip_recent_12_1` 等于 `ret_252d - ret_21d`。如果同时保留原始收益和由其计算出的差值，设计矩阵就会变成奇异矩阵。这种情况严重违反“无完全多重共线性”假设，甚至导致下文的稳健协方差估计量无法计算。因此，我们删除这五个复合特征。

# %%
REDUNDANT = {
    "mom_accel_short",
    "mom_accel_medium",
    "mom_accel_long",
    "skip_recent_6_1",
    "skip_recent_12_1",
}
n_redundant = len(REDUNDANT & set(FEATURE_COLS))
FEATURE_COLS = [c for c in FEATURE_COLS if c not in REDUNDANT]
if n_redundant:
    print(f"Dropped {n_redundant} linearly dependent features (return-difference composites)")

if MAX_SYMBOLS > 0:
    assets = df[ASSET_COL].unique().sort().head(MAX_SYMBOLS).to_list()
    df = df.filter(pl.col(ASSET_COL).is_in(assets))

print(f"Shape: {df.height:,} rows x {len(FEATURE_COLS)} features")
print(f"Assets: {df[ASSET_COL].n_unique()}")
print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")

# %% [markdown]
# <a id="what-is-in-the-panel"></a>
#
# ### 面板数据包含什么
#
# 该数据集的两个性质决定了下方诊断的计算方式，因此我们先检查这两点，再进行任何计算。
#
# 第一，特征各自代表什么。它们并非相互无关的测量值，而是按类别成组描述不同窗口下的相同价格历史，例如多个期限的收益、多个窗口的波动率、移动平均比率和震荡指标。同一类中的成员往往同步变化，这正是共线性诊断会揭示的情况。
#
# 第二，考察每只 ETF 覆盖多长的历史区间。该面板是不平衡的：2015 年上市的 ETF 在此之前没有数据；某个特征无法计算时，相应行会被删除。因此，一个标的可能缺少其他标的都有记录的交易时段。任何依赖行顺序读取“前一个观测”的统计量，都会无声地跨越这些缺口。

# %%
FEATURE_FAMILY_PREFIXES = (
    "ret_",
    "vol_",
    "sharpe_",
    "sma_",
    "ema_",
    "rsi_",
    "bb_",
    "atr_",
    "natr_",
    "max_dd_",
    "volume_",
    "dollar_vol_",
)


def feature_family(name: str) -> str:
    """按特征所依据的价格历史类别进行分组。"""
    for prefix in FEATURE_FAMILY_PREFIXES:
        if name.startswith(prefix):
            return prefix.rstrip("_")
    return "other"


family_counts = (
    pl.DataFrame({"feature": FEATURE_COLS})
    .with_columns(family=pl.col("feature").map_elements(feature_family, return_dtype=pl.String))
    .group_by("family")
    .agg(pl.len().alias("n_features"), pl.col("feature").sort().str.join(", ").alias("members"))
    .sort("n_features", descending=True)
)
family_counts

# %% [markdown]
# 各个标的所覆盖的历史区间。每只 ETF 占一行，仅显示它实际出现的交易时段；因此，某行中的断点表示这段时间面板数据中有其他标的，却没有该标的数据。
#
# **解读要点。** 各行呈阶梯状：不同标的在整个样本期间陆续进入面板，并非一开始就全部出现；少数标的的记录中途还有间断。因此，面板是不平衡的，这会带来两个影响。合并拟合会对后期年份赋予更大权重，因为大多数记录集中在这段时期。按日期聚类的标准误所平均的横截面在样本早期也比后期窄得多，因此假设面板宽度固定的估计量与图示情况不符。

# %%
sessions_per_symbol = (
    df.group_by(ASSET_COL)
    .agg(
        pl.len().alias("sessions"),
        pl.col("timestamp").min().alias("first"),
        pl.col("timestamp").max().alias("last"),
    )
    .sort(["first", "sessions"])
)

fig, ax = plt.subplots(figsize=(9, 6))
for row, symbol in enumerate(sessions_per_symbol[ASSET_COL].to_list()):
    days = df.filter(pl.col(ASSET_COL) == symbol)["timestamp"].unique().sort().to_numpy()
    breaks = np.flatnonzero(np.diff(days).astype("timedelta64[D]").astype(int) > 5)
    for run in np.split(days, breaks + 1):
        ax.hlines(row, run[0], run[-1], linewidth=1.2)
ax.set_ylim(-1, sessions_per_symbol.height)
ax.set_yticks([])
ax.set_ylabel(f"{sessions_per_symbol.height} ETFs, ordered by first session")
ax.set_xlabel("Session")
ax.set_title("Sessions each symbol quotes, across the sample")
ax.grid(axis="x", alpha=0.3)
show_with_alt(
    fig,
    "One horizontal line per ETF over the sessions it appears on, ordered by first "
    "session. Lines start at different dates and a few break in the middle.",
)

print(f"Sessions in the panel: {df['timestamp'].n_unique():,}")
print(
    "Sessions per symbol: "
    f"shortest {sessions_per_symbol['sessions'].min():,}, "
    f"median {int(sessions_per_symbol['sessions'].median()):,}, "
    f"longest {sessions_per_symbol['sessions'].max():,}"
)

# %% [markdown]
# <a id="select-a-single-training-fold"></a>
#
# ## 选择单个训练折
#
# 推断是样本内分析：我们在一个训练窗口上拟合一个模型，并检查其性质。这里使用第一个 walk-forward 折，将验证集留待最后比较预测表现。

# %%
splits = generate_cv_splits(df, case_study_id="etfs", label_buffer="21D", date_col="timestamp")

s = splits[0]
tr_start = np.datetime64(s["train_start"])
tr_end = np.datetime64(s["train_end"])
val_start = np.datetime64(s["val_start"])
val_end = np.datetime64(s["val_end"])

dates_np = df["timestamp"].to_numpy()
train_mask = (dates_np >= tr_start) & (dates_np <= tr_end)
val_mask = (dates_np >= val_start) & (dates_np <= val_end)

train_df = df.filter(train_mask)
X_train_raw = train_df.select(FEATURE_COLS).to_numpy()
y_train = train_df[TARGET_COL].to_numpy()
train_meta = train_df.select(["timestamp", ASSET_COL])
X_val_raw = df.filter(val_mask).select(FEATURE_COLS).to_numpy()
y_val = df.filter(val_mask)[TARGET_COL].to_numpy()

if MAX_TRAIN_ROWS > 0 and len(y_train) > MAX_TRAIN_ROWS:
    # 以标的为单位抽样，不抽取单独的行：下方的 lag-1 和 lag-21 诊断需要读取各标的自身的序列，随机抽取行会造成数据缺口。
    symbols_arr = train_meta[ASSET_COL].to_numpy()
    unique_symbols = np.unique(symbols_arr)
    rows_per_symbol = max(1, len(y_train) // len(unique_symbols))
    n_keep = max(1, min(len(unique_symbols), MAX_TRAIN_ROWS // rows_per_symbol))
    keep = np.random.default_rng(SEED).choice(unique_symbols, size=n_keep, replace=False)
    idx = np.flatnonzero(np.isin(symbols_arr, keep))
    X_train_raw = X_train_raw[idx]
    y_train = y_train[idx]
    train_meta = train_meta[idx]
    print(f"Subsampled to {n_keep} whole symbols ({len(idx):,} rows) for faster diagnostics")

# 标准化特征（仅使用训练数据拟合）
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train_raw)
X_val = scaler.transform(X_val_raw)

# 保留特征名称供 statsmodels 输出使用（x1/x2/... 难以解读）。
X_train_df = pd.DataFrame(X_train, columns=FEATURE_COLS)
X_val_df = pd.DataFrame(X_val, columns=FEATURE_COLS)
y_train_s = pd.Series(y_train, name=TARGET_COL)

print(f"Training: {len(y_train):,} observations ({s['train_start']} to {s['train_end']})")
print(f"Validation: {len(y_val):,} observations ({s['val_start']} to {s['val_end']})")

# %% [markdown]
# <a id="section-1-statsmodels-ols-summary"></a>
#
# ## 第 1 节：Statsmodels OLS 摘要
#
# statsmodels 提供了 scikit-learn 中没有的完整推断结果：系数标准误、t 统计量、p 值和模型层面的诊断。

# %%
X_train_c = sm.add_constant(X_train_df, has_constant="add")
ols_model = sm.OLS(y_train_s, X_train_c).fit()

# %%
print(ols_model.summary())

# %% [markdown]
# **如何解读摘要。** 系数表中有许多特征在 `P>|t|` 列的 p 值很小，看起来像是“显著”的预测变量。但整体 $R^2$ 很低，这在横截面收益预测中很常见。样本量很大（数十万条观测）时，即使效应很小，统计检验也可能判定其“显著”，但经济量级可能微不足道。请注意，即使删除了五个精确线性组合，剩余特征之间仍普遍相关（VIF 将予以确认），因此系数估计在不同样本之间并不稳定。
#
# 关键在于，这些标准误假设**球形误差**：误差方差恒定，且观测之间互不相关。接下来，我们将检验这一条件，以及“无完全多重共线性”条件。

# %% [markdown]
# <a id="section-2-gauss-markov-diagnostic-battery"></a>
#
# ## 第 2 节：Gauss-Markov 诊断组
#
# 第 11.1 节列出了四个 Gauss-Markov 假设：参数线性、严格外生性、无完全多重共线性，以及球形误差。当四个假设均成立时，OLS 是最佳线性无偏估计量（BLUE）。
#
# 四项假设中只有两项可通过残差检验。球形误差可分为方差恒定（见下文 Breusch-Pagan 检验）和观测间无相关性（见下文残差自相关检验）；多重共线性则通过设计矩阵的 VIF 诊断。线性和外生性是关于数据生成过程的假设，不能由残差确认；模型设定错误时，残差也可能表现正常。
#
# 我们还会检验正态性，但正态性**并非** Gauss-Markov 假设。它是有限样本下 t 分布和 F 分布精确成立的条件，而非 BLUE 的条件。

# %% [markdown]
# <a id="heteroscedasticity-breusch-pagan-test"></a>
#
# ### 异方差：Breusch-Pagan 检验
#
# 检验误差方差是否取决于回归变量。金融收益具有时变波动率（波动聚集）特征，因此预计检验会拒绝原假设。

# %%
residuals = ols_model.resid
bp_stat, bp_pvalue, bp_fstat, bp_fpvalue = het_breuschpagan(residuals, X_train_c)

print(f"Breusch-Pagan LM statistic: {bp_stat:.1f}")
print(f"p-value: {bp_pvalue:.2e}")
print(f"F-statistic: {bp_fstat:.1f} (p = {bp_fpvalue:.2e})")

if bp_pvalue < 0.05:
    print("\nResult: REJECT homoscedasticity.")
    print("Consequence: OLS standard errors are biased - t-stats and p-values are unreliable.")
else:
    print("\nResult: Cannot reject homoscedasticity at 5% level.")

# %% [markdown]
# <a id="correlated-errors-residual-autocorrelation-within-each-asset"></a>
#
# ### 相关误差：各资产内部的残差自相关
#
# 这是面板数据：同一日期观测多个标的。残差向量按日期排列，因此相邻元素是*同一天的不同资产*，并非同一资产的连续观测。对该向量计算 Durbin-Watson 或 Breusch-Godfrey 统计量，衡量的是横截面依赖，却会将其称为序列相关。
#
# 为了检验序列相关，我们将残差按标的重新分组为各自依时间排序的序列，并测量每个序列内部的自相关。这里三个滞后期具有参考价值。Lag 1 检验昨天的误差能否预测今天的误差；Lag 5 对应一周的交易日；Lag 21 则对应标签期限：`fwd_ret_21d` 是 21 日前瞻收益，因此同一资产连续两天的观测共享 21 日结果窗口中的 20 天。这种重叠会机械地造成最长延伸至 lag 20 的自相关，也是我们发现相关性的主要来源。到 lag 21 时，结果窗口不再重叠，因此剩余部分才是数据自身的序列相关。
#
# 滞后期必须按面板所依据的交易时段网格来计数，而非按行位置计数。如上文所示，各标的记录中凡特征无法计算或 ETF 未交易的时段都会缺失；本训练窗口中还有三个标的在中断一年以上后重新出现。若按行位置配对，这些跨越缺口的观测会被错算为“lag 1”。因此，我们将每个残差放到其所属交易时段的编号上，只有两时段恰好相隔对应滞后期时，该残差对才纳入计算。Durbin-Watson 也按此方法计算，仅使用连续交易时段的观测对。

# %%
session_number = {
    day: number for number, day in enumerate(df["timestamp"].unique().sort().to_list())
}
resid_panel = train_meta.with_columns(
    residual=pl.Series(np.asarray(residuals)),
    session=pl.col("timestamp").replace_strict(session_number, return_dtype=pl.Int32),
).sort([ASSET_COL, "session"])


# %%
LAGS = (1, 5, 21)
MIN_PAIRS = 60  # 配对数少于交易时段四分之一时，相关性结果参考价值不大


# %%
def lagged_correlation(values: np.ndarray, sessions: np.ndarray, lag: int) -> float:
    """计算恰好相隔 `lag` 个交易时段的残差对相关性，并忽略数据缺口。"""
    on_grid = np.full(sessions[-1] - sessions[0] + 1, np.nan)
    on_grid[sessions - sessions[0]] = values
    earlier, later = on_grid[:-lag], on_grid[lag:]
    both = np.isfinite(earlier) & np.isfinite(later)
    if both.sum() < MIN_PAIRS:
        return float("nan")
    return float(np.corrcoef(earlier[both], later[both])[0, 1])


def gap_aware_durbin_watson(values: np.ndarray, sessions: np.ndarray) -> float:
    """Durbin-Watson 仅根据连续交易时段的观测对计算。"""
    consecutive = np.diff(sessions) == 1
    return float((np.diff(values)[consecutive] ** 2).sum() / (values**2).sum())


# %%
per_symbol = {lag: [] for lag in LAGS}
dw_per_symbol = []
for (_symbol,), group in resid_panel.group_by([ASSET_COL], maintain_order=True):
    r = group["residual"].to_numpy()
    sessions = group["session"].to_numpy()
    if len(r) < max(LAGS) + 2:
        continue
    dw_per_symbol.append(gap_aware_durbin_watson(r, sessions))
    for lag in LAGS:
        correlation = lagged_correlation(r, sessions, lag)
        if np.isfinite(correlation):
            per_symbol[lag].append(correlation)

autocorr_df = pl.DataFrame(
    {
        "lag": list(LAGS),
        "symbols_measured": [len(per_symbol[lag]) for lag in LAGS],
        "median_autocorr": [float(np.median(per_symbol[lag])) for lag in LAGS],
        "share_positive": [float(np.mean(np.array(per_symbol[lag]) > 0)) for lag in LAGS],
    }
)

print(f"Symbols with enough history for the test: {len(dw_per_symbol)}")
print(f"Median within-symbol Durbin-Watson: {float(np.median(dw_per_symbol)):.4f}")
print("  (2.0 = no autocorrelation; <2 = positive; >2 = negative)")
autocorr_df

# %% [markdown]
# <a id="normality-jarque-bera-test"></a>
#
# ### 正态性：Jarque-Bera 检验
#
# 误差正态性不属于四个 Gauss-Markov 假设之一，不满足正态性也不影响 OLS 为 BLUE。正态性保证有限样本下的 t 统计量和 F 统计量严格服从相应分布。在当前样本量下，无论误差是否正态，中心极限定理都会使系数估计近似服从正态分布，因此本节各项诊断中，拒绝正态性的实际影响最小。
#
# 金融收益具有肥尾和超额峰度，因此该检验几乎肯定会拒绝原假设。

# %%
jb_stat, jb_pvalue, skew, kurtosis = jarque_bera(residuals)

print(f"Jarque-Bera statistic: {jb_stat:.1f}")
print(f"p-value: {jb_pvalue:.2e}")
print(f"Skewness: {skew:.3f} (normal = 0)")
print(f"Excess kurtosis: {kurtosis:.3f} (normal = 0)")

if jb_pvalue < 0.05:
    print("\nResult: REJECT normality.")
    print("Consequence: exact finite-sample t and F distributions do not hold; at this")
    print("sample size the central limit theorem makes the normal approximation adequate.")
else:
    print("\nResult: Cannot reject normality at 5% level.")

# %% [markdown]
# <a id="multicollinearity-variance-inflation-factors"></a>
#
# ### 多重共线性：方差膨胀因子
#
# VIF 衡量某个系数的方差会因其与其他特征相关而膨胀多少。VIF > 5 通常被视为需关注的阈值；VIF > 10 表示存在严重的多重共线性。金融特征（不同期限的动量、波动率指标）普遍相关。

# %%
X_vif = X_train_c
if VIF_MAX_ROWS > 0 and len(X_vif) > VIF_MAX_ROWS:
    idx = np.random.default_rng(SEED).choice(len(X_vif), size=VIF_MAX_ROWS, replace=False)
    X_vif = X_vif.iloc[idx]
    print(f"VIF computed on {VIF_MAX_ROWS:,} sampled rows")

x_vif_values = X_vif.to_numpy()
vif_values = [variance_inflation_factor(x_vif_values, i) for i in range(1, x_vif_values.shape[1])]
vif_df = pl.DataFrame({"feature": FEATURE_COLS, "vif": vif_values}).sort("vif", descending=True)

n_high = vif_df.filter(pl.col("vif") > 10).height
n_moderate = vif_df.filter((pl.col("vif") > 5) & (pl.col("vif") <= 10)).height

print(f"VIF > 10 (severe): {n_high} features")
print(f"VIF 5-10 (moderate): {n_moderate} features")
vif_df.head(15)

# %% [markdown]
# 较高的 VIF 印证了第 11.1 节的讨论：金融特征普遍相关。5 日和 21 日期限的动量、不同波动率指标以及量价指标包含重叠信息。OLS 会在相关特征之间任意分配权重，导致系数估计不稳定，并可能在不同样本中反转符号。

# %% [markdown]
# <a id="section-3-when-standard-errors-fail---robust-alternatives"></a>
#
# ## 第 3 节：标准误失效时的稳健替代方法
#
# 稳健标准误只针对一种问题：误差非球形。点估计不变；如果线性和外生性假设成立，它仍保持一致性；稳健标准误只修正点估计周围的方差估计。
#
# 稳健标准误无法解决其他两项假设的问题。如果模型遗漏相关变量或函数形式设定错误，外生性假设便不成立，系数本身不再具有一致性；此时稳健标准误只是更谨慎地描述一个错误的量。第 11.1 节直接说明了这一点：模型设定错误时，无偏性保证失效，系数也不再能作为结构参数解读。任何协方差估计量都无法挽救这一点。

# %% [markdown]
# <a id="comparing-standard-error-estimates"></a>
#
# ### 比较标准误估计
#
# 下列每种估计方法都假设某些残差对互不相关，关键是上面的诊断是否已证明该假设不成立。
#
# - **OLS**（默认）：任意观测对都互不相关，且方差处处相同
# - **HC3**：仍假设任意观测对互不相关，但方差可以随回归变量变化
# - **按日期聚类**：共享日期的观测对可以相关；日期不同则不能相关
# - **按日期和标的双向聚类**：进一步允许同一标的的观测对相关；但仍假设标的*和*日期都不同的观测对相互独立
# - **Driscoll-Kraay**：对整个横截面，不再假设相邻日期的时间窗口内相互独立
#
# 这就是其他估计方法无法充分满足、而本面板确实违反的假设。`fwd_ret_21d` 是 21 日前瞻收益，因此日期 *t* 的某标的与日期 *t+5* 的*另一*标的共享结果窗口中的 16 天，期间影响市场的因素会同时进入这两个残差。双向聚类将这对观测视作相互独立，而 Driscoll-Kraay 不会：它先在每个日期对横截面内的矩条件求和，再沿日期应用 Newey-West 修正，因此可以容纳任意的横截面相关，以及延伸到指定滞后长度的序列相关。我们将该滞后长度设为标签期限，因为在此之后机械性的窗口重叠结束。
#
# 通常会使用普通 HAC（Newey-West）处理自相关，但它是依据单条时间序列的行顺序读取滞后期。合并面板按日期排列后，滞后期会跨越横截面，因此该方法在这里无法实现名称所指的估计目标。将面板折叠为每个日期只保留一条观测后（如下文 IC 计算所做），它才是合适的工具。

# %%
ols_hc3 = sm.OLS(y_train_s, X_train_c).fit(cov_type="HC3")
date_groups = train_meta["timestamp"].to_physical().to_numpy()
symbol_groups = train_meta[ASSET_COL].cast(pl.Categorical).to_physical().to_numpy()
# Driscoll-Kraay 在每个日期内求和，因此需要连续的期数编码和按日期排序的行；加载时 `df` 已按日期排序。
time_codes = np.unique(date_groups, return_inverse=True)[1]

ols_cluster_date = sm.OLS(y_train_s, X_train_c).fit(
    cov_type="cluster", cov_kwds={"groups": date_groups}
)
# 第二个聚类维度至少需要两个标的；缩减规模的运行（MAX_SYMBOLS=1 或 MAX_TRAIN_ROWS 较小）可能无法满足。
n_symbols_train = int(len(np.unique(symbol_groups)))
if n_symbols_train >= 2:
    ols_cluster_2way = sm.OLS(y_train_s, X_train_c).fit(
        cov_type="cluster", cov_kwds={"groups": np.column_stack([date_groups, symbol_groups])}
    )
    se_2way = ols_cluster_2way.bse[1:]
    n_sig_2way = int((np.abs(ols_cluster_2way.tvalues[1:]) > 1.96).sum())
else:
    se_2way = np.full(len(FEATURE_COLS), np.nan)
    n_sig_2way = None

ols_cluster = sm.OLS(y_train_s, X_train_c).fit(
    cov_type="nw-groupsum", cov_kwds={"time": time_codes, "maxlags": LABEL_HORIZON_DAYS}
)
print(f"Dates:  {len(np.unique(date_groups)):,}")
print(f"Symbols: {n_symbols_train:,}")
print(f"Driscoll-Kraay lags: {LABEL_HORIZON_DAYS} (the label horizon)")

# 比较各特征的标准误和 t 统计量（跳过索引 0 处的常数项）
se_comparison = pl.DataFrame(
    {
        "feature": FEATURE_COLS,
        "coef": ols_model.params[1:],
        "se_ols": ols_model.bse[1:],
        "se_hc3": ols_hc3.bse[1:],
        "se_date": ols_cluster_date.bse[1:],
        "se_2way": se_2way,
        "se_cluster": ols_cluster.bse[1:],
        "t_ols": ols_model.tvalues[1:],
        "t_cluster": ols_cluster.tvalues[1:],
    }
).with_columns(
    se_ratio_cluster=pl.col("se_cluster") / pl.col("se_ols"),
)

# %% [markdown]
# 不同估计方法允许存在相关性的观测对各不相同；允许的相关性越多，估计精度越低，标准误越大。图中展示了各估计方法相较 OLS 在全部特征上产生的标准误膨胀幅度。比值为 1 表示该估计方法没有发现需要校正的依赖；比值为 3 表示 OLS 将该系数的估计精度夸大了三倍。

# %%
SE_ESTIMATORS = {
    "HC3": "se_hc3",
    "Clustered by date": "se_date",
    "Clustered by date + symbol": "se_2way",
    "Driscoll-Kraay": "se_cluster",
}

ratios, labels = [], []
for label, column in SE_ESTIMATORS.items():
    ratio = (se_comparison[column] / se_comparison["se_ols"]).to_numpy()
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size:
        ratios.append(ratio)
        labels.append(label)

fig, ax = plt.subplots(figsize=(9, 4))
ax.boxplot(ratios, vert=False, tick_labels=labels, widths=0.6)
ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
ax.set_xlabel("Standard error relative to the OLS standard error")
ax.set_title("Standard errors by estimator, relative to OLS")
ax.grid(axis="x", alpha=0.3)
show_with_alt(
    fig,
    "Box plots of each estimator's standard error divided by the OLS standard error, one box "
    "per estimator, against a dashed reference line at one. The HC3 box straddles that line; "
    "the other three sit clear of it, shifting further right and growing wider as the "
    "estimator admits more dependence, from the narrowest at the bottom to the widest at "
    "the top.",
)

# %% [markdown]
# 允许更多依赖关系的估计方法都会给出更宽的标准误，排序反映了各方法允许的依赖类型。HC3 仅允许不同观测的方差不等。按日期聚类则允许共享日期的观测共同变化；在这种面板中，这已经涵盖了大部分依赖关系。随后，双向聚类和 Driscoll-Kraay 又允许同一标的随时间相关。
#
# 这些处理都不会改变系数，改变的是我们有多少理由相信这个系数。

# %%
# 统计显著性水平为 5% 时，显著性发生变化的特征数量
n_sig_ols = int((np.abs(ols_model.tvalues[1:]) > 1.96).sum())
n_sig_date = int((np.abs(ols_cluster_date.tvalues[1:]) > 1.96).sum())
n_sig_cluster = int((np.abs(ols_cluster.tvalues[1:]) > 1.96).sum())

print("\nFeatures significant at 5% level:")
print(f"  OLS standard errors:         {n_sig_ols} / {len(FEATURE_COLS)}")
print(f"  Clustered by date:           {n_sig_date} / {len(FEATURE_COLS)}")
if n_sig_2way is not None:
    print(f"  Clustered by date + symbol:  {n_sig_2way} / {len(FEATURE_COLS)}")
print(f"  Driscoll-Kraay:              {n_sig_cluster} / {len(FEATURE_COLS)}")
print(f"  Difference: {n_sig_ols - n_sig_cluster} features lose significance")

# %% [markdown]
# <a id="coefficients-with-panel-robust-confidence-intervals"></a>
#
# ### 系数及面板稳健置信区间
#
# 按系数绝对值排序，并展示每个估计值的 Driscoll-Kraay 置信区间。区间宽度由下方的 `CONF_Z` 倍数决定；若区间横跨零虚线，说明数据无法确定该系数的符号。

# %%
TOP_COEFS = 20
CONF_Z = 1.96  # 双侧 5% 正态临界值

coef_plot = (
    se_comparison.with_columns(abs_coef=pl.col("coef").abs())
    .sort("abs_coef", descending=True)
    .head(TOP_COEFS)
    .sort("coef")
)

y_pos = np.arange(coef_plot.height)
coef_values = coef_plot["coef"].to_numpy()
cluster_se = coef_plot["se_cluster"].to_numpy()

fig, ax = plt.subplots(figsize=(8, 7))
ax.errorbar(
    x=coef_values,
    y=y_pos,
    xerr=CONF_Z * cluster_se,
    fmt="o",
    capsize=3,
    linewidth=1.5,
    markersize=4,
)
ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
ax.set_yticks(y_pos)
ax.set_yticklabels(coef_plot["feature"].to_list())
ax.set_xlabel("Coefficient estimate (standardized feature, 21-day forward return)")
ax.set_title("Coefficient estimates with Driscoll-Kraay confidence intervals")
ax.grid(axis="x", alpha=0.3)
show_with_alt(
    fig,
    "The largest coefficient estimates with Driscoll-Kraay confidence intervals, sorted by "
    "value, against a dashed vertical line at zero. Most of the intervals reach across the "
    "line. Those that do not are mostly at the two ends of the sort, with one or two in "
    "between.",
)

# %% [markdown]
# 按系数大小排序并绘制置信区间，可以清楚说明这一点：当估计方法同时允许同一日期的观测共同变化，以及同一标的的误差随时间持续时，绝大多数绝对值最大的估计仍无法与零值区分。按系数大小排列只是对点估计排序；置信区间才能说明这一排序是否有意义。


# %%
n_crosses_zero = int((np.abs(coef_values) <= CONF_Z * cluster_se).sum())
print(
    f"Of the {TOP_COEFS} largest coefficients, {n_crosses_zero} have a "
    f"Driscoll-Kraay interval that includes zero."
)

# %% [markdown]
# 稳健标准误通常*大于* OLS 标准误，因此显示为显著的特征会减少。这是正确的调整：OLS 忽略了误差中的相关结构，夸大了估计精度。
#
# 计量经济学工具中还有其他专门的修正方法：
#
# - **WLS**（加权最小二乘）：当方差函数已知或可估计时，对异方差进行显式建模
# - **GLS/FGLS**（广义/可行广义最小二乘）：通过变换模型同时修正异方差和自相关
# - **HAC（Newey-West）**：对单条时间序列的自相关进行标准修正；当面板折叠为每个日期一条序列时，它才是合适的工具——下节的 IC 计算正是如此
# - **Fama-MacBeth**：在每个日期单独估计横截面，并根据这些估计值的时间序列进行推断；它通过绕开而非建模同日期相关性来处理这一问题
#
# 这些工具对于数据建模很有价值，但它们修正的是*推断*质量，而非*预测*质量。系数即使有了正确的标准误，反映的仍是样本内关系，而非样本外预测能力。

# %% [markdown]
# <a id="section-4-why-this-doesnt-help-prediction"></a>
#
# ## 第 4 节：为何这无助于预测
#
# 现在我们计算对交易最重要的指标：样本外信息系数（IC）。由于交易决策需要在每个决策日期对资产排序，因此 IC 采用横截面计算：对每个日期内部的预测收益和实际收益计算 Spearman 秩相关；然后通过验证期内的均值、IR（$\bar{IC} / \sigma_{IC}$）和 IC 时间序列的 t 统计量进行汇总。
#
# 该 t 统计量也需要像第 2 节一样谨慎计算。每个日期的 IC 都是针对 21 日前瞻收益计算的，因此连续两天的 IC 共享结果窗口中的 21 天里的 20 天，这条序列在构造上就存在自相关。用 $\sigma_{IC} / \sqrt{n}$ 计算标准误，相当于假设日期之间相互独立，并会按重叠程度的平方根夸大显著性。我们同时报告滞后长度设为标签期限的 HAC 修正统计量，以及朴素统计量，以展示误差大小。
#
# 在求均值前，还需删除两类日期。如果所有标的的预测值都相同，该日期就没有可计算相关性的排序，Spearman 系数未定义，返回 NaN；如果报价的标的过少，则返回 null。这两种值都必须删除；在 polars 中它们是不同的：删除 null 不会移除 NaN，而一个 NaN 就会使整个序列均值变成 NaN。

# %%
X_val_c = sm.add_constant(X_val_df, has_constant="add")
y_pred_val = np.asarray(ols_model.predict(X_val_c))

val_meta = df.filter(val_mask).select(["timestamp", ASSET_COL])
pred_df = val_meta.with_columns(prediction=pl.Series(y_pred_val))
ret_df = val_meta.with_columns(forward_return=pl.Series(y_val))

ic_per_date = cross_sectional_ic_series(
    pred_df,
    ret_df,
    pred_col="prediction",
    ret_col="forward_return",
    date_col="timestamp",
    entity_col=ASSET_COL,
)
# 按日期排序，因为 HAC 自协方差是根据行顺序计算的。
ic_clean = ic_per_date.drop_nans("ic").drop_nulls("ic").sort("timestamp")
ic_mean = float(ic_clean["ic"].mean())
ic_std = float(ic_clean["ic"].std())
n_periods = ic_clean.height
ic_ir = ic_mean / ic_std if ic_std > 0 else float("nan")

ic_stats = compute_ic_hac_stats(ic_clean, ic_col="ic", label_horizon=LABEL_HORIZON_DAYS)

r2_train = ols_model.rsquared
r2_val = 1 - np.sum((y_val - y_pred_val) ** 2) / np.sum((y_val - y_val.mean()) ** 2)

print(f"In-sample R²:            {r2_train:.4f}")
print(f"Out-of-sample R²:        {r2_val:.4f}")
print(f"Out-of-sample IC mean:   {ic_mean:.4f}")
print(f"Out-of-sample IC IR:     {ic_ir:.2f}")
print(f"IC t-stat, HAC:          {ic_stats['t_stat']:.2f}  (p = {ic_stats['p_value']:.3f},")
print(f"                          {ic_stats['effective_lags']} lags, n={n_periods} dates)")
print(f"IC t-stat, naive:        {ic_stats['naive_t_stat']:.2f}  (treats dates as independent)")
print(f"Significant features:    {n_sig_cluster} (Driscoll-Kraay)")

# %% [markdown]
# <a id="validation-predictions-and-residuals"></a>
#
# ### 验证集预测与残差
#
# 左图比较预测收益与实际收益；右图展示残差与预测值的关系。验证集较大时，我们会抽样以提高可读性。

# %%
MAX_PLOT_POINTS = 20000
if len(y_val) > MAX_PLOT_POINTS:
    idx = np.random.default_rng(SEED).choice(len(y_val), size=MAX_PLOT_POINTS, replace=False)
    y_val_plot = y_val[idx]
    y_pred_plot = y_pred_val[idx]
else:
    y_val_plot = y_val
    y_pred_plot = y_pred_val

residuals_plot = y_val_plot - y_pred_plot

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].scatter(y_pred_plot, y_val_plot, s=8, alpha=0.25, edgecolor="none")
diag_min = min(y_pred_plot.min(), y_val_plot.min())
diag_max = max(y_pred_plot.max(), y_val_plot.max())
axes[0].plot([diag_min, diag_max], [diag_min, diag_max], linestyle="--", linewidth=1.2)
axes[0].set_xlabel("Predicted Return")
axes[0].set_ylabel("Realized Return")
axes[0].set_title("Realized against predicted return")
axes[0].grid(alpha=0.3)

axes[1].scatter(y_pred_plot, residuals_plot, s=8, alpha=0.25, edgecolor="none")
axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.8)
axes[1].set_xlabel("Predicted Return")
axes[1].set_ylabel("Residual (Realized - Predicted)")
axes[1].set_title("Residual against predicted return")
axes[1].grid(alpha=0.3)

show_with_alt(
    fig,
    "Two scatter plots over the validation set: realized against predicted return "
    "with a 45-degree reference line, and residual against predicted return.",
)

# %% [markdown]
# <a id="why-out-of-sample-r2-can-go-negative"></a>
#
# ### 样本外 $R^2$ 为何可能为负
#
# 样本内和样本外 $R^2$ 使用相同公式：
#
# $$R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}
#       = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}$$
#
# 分母 $SS_{\text{tot}}$ 衡量围绕均值的总方差；分子 $SS_{\text{res}}$ 衡量模型预测后的残差方差。当 $R^2 = 0$ 时，该模型不比对所有观测均预测 $\bar{y}$ 更好。
#
# **样本内**，带截距的 OLS 保证 $R^2 \geq 0$。截距使预测均值等于观测均值（$\bar{\hat{y}} = \bar{y}$），因此该模型至少不会差于恒定均值基线。按照构造，拟合系数会最小化 $SS_{\text{res}}$。
#
# **样本外**时，两项保证都不再成立。首先，系数针对训练集优化，而非验证集；它们可能放大噪声而非捕捉信号，使 $SS_{\text{res}} > SS_{\text{tot}}$，从而令 $R^2$ 低于零。其次，截距根据训练期的平均收益校准。如果验证期均值不同（非平稳金融数据中通常如此），预测值就会系统性偏离正确水平。即使模型能够正确排列收益，这种水平偏差也会抬高 $SS_{\text{res}}$。
#
# 上面打印的样本外 $R^2$ 显示了这两种影响。应将其与零值比较：若低于零，则拟合系数和训练期截距的组合预测，甚至不如对每个观测都使用验证期自身的平均收益。
#
# IC 回答的是另一个问题，因此两者可能不一致。IC（Spearman 秩相关）不受水平位移和缩放影响，所以即使模型对收益幅度的校准很差，仍可能正确排序。这也是为什么在量化金融的横截面收益预测中，标准指标是 IC 而非 $R^2$。应结合 HAC p 值解读 IC，而非只看它的正负：这里仅是一个案例的一个验证折；旁边打印的朴素统计量将重叠窗口视为独立观测，因而夸大了证据。
#
# Breusch-Pagan、残差自相关、Jarque-Bera 和 VIF 等诊断检验都不衡量样本外排序准确性。系数可能在统计上显著，却对预测毫无贡献（样本量很大、效应很小），反之亦然。这些诊断告诉我们对参数值的*推断*是否可靠，却不说明这些参数能否产生有用的*预测*。
#
# 这就是第 11.1 节的核心观点：推断工具和预测工具回答的是不同问题。对算法交易而言，相关问题是“该模型能否准确排列未来收益？”解决这个问题应使用样本外评估，而非假设检验。
#
# 第 11.2 节介绍正则化：通过在偏差和方差之间作出权衡，直接提升预测质量。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **Statsmodels 提供完整的推断工具**：标准误、t 统计量、p 值、F 检验和一系列 scikit-learn 特意未提供的诊断检验。
#
# 2. **ETF 面板违反了球形误差假设的两个组成部分**：误差方差取决于回归变量（Breusch-Pagan 检验拒绝原假设），并且各资产内部的残差存在自相关，主要是因为 21 日前瞻标签使连续观测彼此重叠。特征之间也普遍存在共线性（许多特征的 VIF > 10）。
#
# 3. **在面板数据上计算的统计量，测量的含义取决于数据的行顺序。** 对按日期排序的面板计算 Durbin-Watson，会把横截面依赖报告成序列相关；相同的排序也会令 Newey-West 的滞后跨越资产而非时间。应按资产重新分组，选择只在诊断未发现依赖关系的维度上作独立性假设的协方差估计量，并说明数值来自哪种方法。这里，标签重叠会使残差在不同标的*之间*以及相邻日期*之间*相关，因此不能仅按其中一个维度聚类，最后选择 Driscoll-Kraay。
#
# 4. **稳健标准误只修复一种失效情形。** 当误差非球形时，它修正方差估计；但如果模型的外生性或函数形式有误，导致点估计本身不一致，它无法挽救该模型，也不能改善预测。
#
# 5. **要进行预测，我们需要另一种方法**：正则化 + 样本外评估。下一个 notebook 将介绍 Ridge、LASSO 和 Elastic Net。
#
# **下一步**：`02_regularization_paths` 将介绍以预测为导向的框架，包括正则化回归和 walk-forward 交叉验证。
