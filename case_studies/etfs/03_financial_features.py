# %% [markdown]
# # ETF：特征工程
#
# 本 notebook 为 ETF 案例研究构建特征。特征设计围绕一个核心假设展开：
# 将跨资产动量与市场状态条件相结合。
#
# ## 学习目标
#
# - 计算包含 skip-recent（12-1）的风险调整动量得分
# - 只对主要期限特征构建截面排序
# - 实现收益率曲线斜率、SPY-TLT 相关性等状态指标
# - 对特征矩阵严格执行 point-in-time 可交易资格筛选
# - 通过自相关和排序稳定性诊断特征质量
#
# ## 教材对应内容
#
# 第 8 章第 8.2 节（价格衍生特征）
#
# ## 前置条件
#
# - [`01_feasibility_analysis`](01_feasibility_analysis.ipynb)（生成 `eligibility.csv`）
# - [`02_labels`](02_labels.ipynb)（生成标签 parquet 文件和 `config/cv_config.json`）

# %%
"""ETF 案例研究：特征工程。"""

import itertools
import os
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
from ml4t.diagnostic.evaluation.stats import benjamini_hochberg_fdr
from ml4t.diagnostic.metrics import compute_ic_hac_stats
from ml4t.engineer.features.momentum import adx, aroon, cci, macd, rsi, stochastic
from ml4t.engineer.features.regime import choppiness_index, hurst_exponent
from ml4t.engineer.features.trend import ema, sma
from ml4t.engineer.features.volatility import natr
from ml4t.engineer.features.volume import obv
from scipy.stats import spearmanr

from data import load_etfs, load_macro
from utils.paths import get_case_study_dir

warnings.filterwarnings("ignore")

CASE_DIR = get_case_study_dir("etfs")
FEATURES_DIR = CASE_DIR / "features"

NUMERIC_DTYPES = {
    pl.Boolean,
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
}


def as_float(value: object | None) -> float | None:
    """将 Polars 标量输出转为普通 float，便于绘图。"""
    if value is None:
        return None
    return float(str(value))


# %% tags=["parameters"]
# 生产环境默认值：CI 运行时由 Papermill 注入覆盖参数。

# %% [markdown]
# ## 配置

# %%
# 特征参数
REGIME_THRESHOLD = 0.005  # 收益率曲线斜率阈值为 0.5%。

# 多期限回看窗口，单位为交易日。
MOMENTUM_HORIZONS = [5, 10, 21, 42, 63, 126, 189, 252]
VOLATILITY_HORIZONS = [21, 63, 126, 252]

# %% [markdown]
# ## 1. 加载数据

# %%
prices = (
    load_etfs()
    .select(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
    .sort(["symbol", "timestamp"])
)

# 加载可交易资格表，用于 PIT 筛选。
eligibility = pl.read_csv(CASE_DIR / "eligibility.csv")
if "symbol" in eligibility.columns and "symbol" not in eligibility.columns:
    eligibility = eligibility

assets_list = sorted(prices["symbol"].unique().to_list())
n_assets = prices["symbol"].n_unique()
print(f"ETF Universe: {n_assets} assets, {len(prices):,} rows")

# %% [markdown]
# ### 收益率曲线数据

# %%
macro_data = load_macro()

# 根据 dgs10 与 dgs2 计算收益率曲线斜率。
yield_curve = (
    macro_data.select(["timestamp", "dgs10", "dgs2"])
    .with_columns(
        (pl.col("dgs10") / 100).alias("yield_10y"),
        (pl.col("dgs2") / 100).alias("yield_2y"),
        ((pl.col("dgs10") - pl.col("dgs2")) / 100).alias("slope"),
    )
    .select(["timestamp", "yield_10y", "yield_2y", "slope"])
    .drop_nulls()
    .sort("timestamp")
)

print(f"Yield curve data: {len(yield_curve):,} rows")

# %% [markdown]
# ## 2. 特征工程
#
# 按照“动量 + 市场状态”假设，将特征划分为若干聚焦的特征族。为避免特征数量无效膨胀，
# 只对主要期限进行排序，并仅保留经过筛选的 MA 比率。

# %% [markdown]
# ### 2.1 动量与收益率
#
# 本节构建多期限原始收益率、skip-recent 动量（12-1 与 6-1）、风险调整动量
# （类似 Sharpe）以及动量加速度。


# %%
def compute_momentum_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算动量、波动率和风险调整收益特征。"""
    df = df.sort(["symbol", "timestamp"])

    # 多期限原始收益率；clip(1e-8) 用于防止除以 0 后得到 inf。
    momentum_cols = [
        (
            pl.col("close") / pl.col("close").shift(h).over("symbol").clip(lower_bound=1e-8) - 1
        ).alias(f"ret_{h}d")
        for h in MOMENTUM_HORIZONS
    ]
    df = df.with_columns(momentum_cols)

    # Skip-recent 动量（Jegadeesh 与 Titman，1993）
    # 12-1：剔除最近 21 日收益后的 252 日收益率
    # 6-1：剔除最近 21 日收益后的 126 日收益率
    df = df.with_columns(
        (pl.col("ret_252d") - pl.col("ret_21d")).alias("skip_recent_12_1"),
        (pl.col("ret_126d") - pl.col("ret_21d")).alias("skip_recent_6_1"),
    )

    # 用于计算波动率的对数收益率。
    df = df.with_columns(pl.col("close").log().diff().over("symbol").alias("log_return"))

    # 多期限年化波动率。
    volatility_cols = [
        pl.col("log_return").rolling_std(h).over("symbol").mul(np.sqrt(252)).alias(f"vol_{h}d")
        for h in VOLATILITY_HORIZONS
    ]
    df = df.with_columns(volatility_cols)

    # 波动率调整后的动量，形式类似 Sharpe ratio。
    sharpe_cols = [
        (
            pl.col("log_return").rolling_sum(h).over("symbol")
            / pl.col("log_return").rolling_std(h).over("symbol")
            * np.sqrt(252 / h)
        ).alias(f"sharpe_{h}d")
        for h in MOMENTUM_HORIZONS
    ]
    df = df.with_columns(sharpe_cols)

    # 动量加速度。
    df = df.with_columns(
        (pl.col("ret_21d") - pl.col("ret_63d")).alias("mom_accel_short"),
        (pl.col("ret_63d") - pl.col("ret_126d")).alias("mom_accel_medium"),
        (pl.col("ret_126d") - pl.col("ret_252d")).alias("mom_accel_long"),
    )

    # 短期与长期波动率之比。
    df = df.with_columns(
        (pl.col("vol_21d") / pl.col("vol_63d")).alias("vol_ratio_short"),
        (pl.col("vol_63d") / pl.col("vol_126d")).alias("vol_ratio_medium"),
    )

    return df


# %% [markdown]
# ### 2.2 技术指标
#
# 经过筛选的特征包括：振荡指标（RSI、MACD、ADX、CCI、Stochastic、Aroon）、
# 少量 MA 比率（仅保留 SMA 50/200 与 EMA 26）、Bollinger %B 和 NATR。


# %%
def compute_technical_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算技术指标和趋势特征。"""
    # 振荡指标。
    df = df.with_columns(
        rsi("close", period=7).over("symbol").alias("rsi_7"),
        rsi("close", period=14).over("symbol").alias("rsi_14"),
        macd("close", fast_period=12, slow_period=26).over("symbol").alias("macd_line"),
        adx("high", "low", "close", period=14).over("symbol").alias("adx_14"),
        cci("high", "low", "close", period=14).over("symbol").alias("cci_14"),
        cci("high", "low", "close", period=21).over("symbol").alias("cci_21"),
        stochastic("high", "low", "close", fastk_period=14).over("symbol").alias("stoch_k"),
    )

    # Aroon 振荡指标。
    df = (
        df.with_columns(aroon("high", "low", timeperiod=25).over("symbol").alias("_aroon_struct"))
        .with_columns(
            (
                pl.col("_aroon_struct").struct.field("up")
                - pl.col("_aroon_struct").struct.field("down")
            ).alias("aroon_diff")
        )
        .drop("_aroon_struct")
    )

    # 经筛选的 MA 比率：仅保留 SMA 50/200 与 EMA 26。
    df = df.with_columns(
        (pl.col("close") / sma("close", period=50).over("symbol")).alias("sma_ratio_50"),
        (pl.col("close") / sma("close", period=200).over("symbol")).alias("sma_ratio_200"),
        (pl.col("close") / ema("close", period=26).over("symbol")).alias("ema_ratio_26"),
    )

    # Bollinger %B。
    df = df.with_columns(
        pl.col("close").rolling_mean(20).over("symbol").alias("_bb_mid"),
        pl.col("close").rolling_std(20).over("symbol").alias("_bb_std"),
    )
    df = df.with_columns(
        (
            (pl.col("close") - (pl.col("_bb_mid") - 2 * pl.col("_bb_std")))
            / (4 * pl.col("_bb_std"))
        ).alias("bb_pctb_20")
    ).drop(["_bb_mid", "_bb_std"])

    # NATR。
    df = df.with_columns(
        natr("high", "low", "close", period=14).over("symbol").alias("natr_14"),
    )

    return df


# %% [markdown]
# ### 2.3 市场状态、风险、成交量与极值距离特征


# %%
def compute_regime_volume_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算市场状态指标、风险指标、成交量特征和极值距离。"""
    # 市场状态指标。
    df = df.with_columns(
        choppiness_index("high", "low", "close", period=14).over("symbol").alias("chop_14"),
        hurst_exponent("close", period=100).over("symbol").alias("hurst_100"),
    )

    # 最大回撤。
    df = df.with_columns(
        (
            (pl.col("close") - pl.col("close").rolling_max(63).over("symbol"))
            / pl.col("close").rolling_max(63).over("symbol").clip(lower_bound=1e-8)
        ).alias("max_dd_63d"),
        (
            (pl.col("close") - pl.col("close").rolling_max(126).over("symbol"))
            / pl.col("close").rolling_max(126).over("symbol").clip(lower_bound=1e-8)
        ).alias("max_dd_126d"),
    )

    # 成交量特征：在截面 1% 与 99% 分位点对相对成交量进行 Winsorize。
    df = df.with_columns(
        (
            pl.col("volume")
            / pl.col("volume").rolling_mean(21).over("symbol").clip(lower_bound=1e-8)
        ).alias("vol_ratio_21d_raw"),
        (
            pl.col("volume")
            / pl.col("volume").rolling_mean(63).over("symbol").clip(lower_bound=1e-8)
        ).alias("vol_ratio_63d_raw"),
    )
    df = df.with_columns(
        pl.col("vol_ratio_21d_raw")
        .clip(
            pl.col("vol_ratio_21d_raw").quantile(0.01).over("timestamp"),
            pl.col("vol_ratio_21d_raw").quantile(0.99).over("timestamp"),
        )
        .alias("vol_ratio_21d"),
        pl.col("vol_ratio_63d_raw")
        .clip(
            pl.col("vol_ratio_63d_raw").quantile(0.01).over("timestamp"),
            pl.col("vol_ratio_63d_raw").quantile(0.99).over("timestamp"),
        )
        .alias("vol_ratio_63d"),
    ).drop(["vol_ratio_21d_raw", "vol_ratio_63d_raw"])

    # OBV z-score。
    df = df.with_columns(obv("close", "volume").over("symbol").alias("_obv"))
    df = df.with_columns(
        (
            (pl.col("_obv") - pl.col("_obv").rolling_mean(63).over("symbol"))
            / pl.col("_obv").rolling_std(63).over("symbol")
        ).alias("obv_zscore_63d"),
    ).drop("_obv")

    # 收益方向一致性以及与历史极值的距离。
    df = df.with_columns(
        (pl.col("log_return") > 0)
        .cast(pl.Float64)
        .rolling_mean(63)
        .over("symbol")
        .alias("pct_positive_63d"),
    )
    df = df.with_columns(
        (
            pl.col("close") / pl.col("close").rolling_max(252).over("symbol").clip(lower_bound=1e-8)
        ).alias("dist_52w_high"),
        (
            pl.col("close") / pl.col("close").rolling_min(252).over("symbol").clip(lower_bound=1e-8)
        ).alias("dist_52w_low"),
    )

    return df


# %% [markdown]
# ### 2.4 跨资产相关性特征
#
# SPY 与 TLT 的 63 日滚动相关性用于刻画股债关系。当相关性由负转正时，股债分散化
# 效果可能失效，因此该指标对跨资产轮动具有状态识别价值。


# %%
def compute_cross_asset_features(df: pl.DataFrame) -> pl.DataFrame:
    """计算 SPY 与 TLT 的跨资产相关性特征。"""
    # 提取 SPY 和 TLT 的对数收益率。
    spy_ret = (
        df.filter(pl.col("symbol") == "SPY")
        .select(["timestamp", "log_return"])
        .rename({"log_return": "_spy_ret"})
    )
    tlt_ret = (
        df.filter(pl.col("symbol") == "TLT")
        .select(["timestamp", "log_return"])
        .rename({"log_return": "_tlt_ret"})
    )

    # 按日期连接 SPY 和 TLT 收益率。
    corr_df = spy_ret.join(tlt_ret, on="timestamp", how="inner").sort("timestamp")

    # 63 日滚动相关系数。
    corr_df = corr_df.with_columns(
        pl.rolling_corr(pl.col("_spy_ret"), pl.col("_tlt_ret"), window_size=63).alias(
            "corr_spy_tlt_63d"
        )
    ).select(["timestamp", "corr_spy_tlt_63d"])

    # 将日期级指标扩展到所有资产。
    return df.join(corr_df, on="timestamp", how="left")


# %% [markdown]
# ### 计算全部特征组

# %%
features_raw = (
    prices.pipe(compute_momentum_features)
    .pipe(compute_technical_features)
    .pipe(compute_regime_volume_features)
    .pipe(compute_cross_asset_features)
)

print(f"Shape after feature computation: {features_raw.shape}")

# %% [markdown]
# ### 2.5 截面排序
#
# 只对主要期限特征排序，避免为所有期限重复生成排序后引入多重共线性。最终保留三个
# 排序特征：`ret_126d_rank`、`sharpe_126d_rank` 和 `vol_63d_rank`。

# %%
# 只对主要期限特征进行截面排序。
RANK_FEATURES = ["ret_126d", "sharpe_126d", "vol_63d"]

rank_exprs = [
    (pl.col(col).rank().over("timestamp") / pl.col(col).count().over("timestamp")).alias(
        f"{col}_rank"
    )
    for col in RANK_FEATURES
]
features_raw = features_raw.with_columns(rank_exprs)

# %% [markdown]
# ### 2.6 市场状态指标
#
# 根据收益率曲线构建三项状态特征：
# 1. 二元状态指标（斜率 > 0.5%）
# 2. 连续的收益率曲线斜率
# 3. 斜率的滚动 z-score


# %%
def add_regime_indicators(
    df: pl.DataFrame, yield_curve: pl.DataFrame, threshold: float = 0.005
) -> pl.DataFrame:
    """根据收益率曲线数据添加市场状态指标。"""
    regime_df = (
        yield_curve.with_columns(
            pl.when(pl.col("slope") > threshold).then(1).otherwise(0).alias("regime"),
            pl.col("slope").alias("yield_curve_slope"),
            # 收益率曲线斜率的滚动 z-score。
            (
                (pl.col("slope") - pl.col("slope").rolling_mean(252))
                / pl.col("slope").rolling_std(252)
            ).alias("yield_curve_zscore"),
        )
        .select(["timestamp", "regime", "yield_curve_slope", "yield_curve_zscore"])
        .sort("timestamp")
    )

    return df.sort("timestamp").join_asof(regime_df, on="timestamp", strategy="backward")


features_raw = add_regime_indicators(features_raw, yield_curve, threshold=REGIME_THRESHOLD)

regime_dist = features_raw.group_by("regime").agg(pl.len().alias("count"))
print("Regime Distribution:", regime_dist)

# %% [markdown]
# ### 2.7 Point-in-Time 可交易资格筛选
#
# 将特征与 `eligibility.csv` 连接，只保留各日期当时可交易 ETF 的特征。早期年份达到
# ADV 阈值的 ETF 较少，这一处理可以防止截面宽度被人为扩大。

# %%
# 增加年份列，作为资格表的连接键。
features_raw = features_raw.with_columns(pl.col("timestamp").dt.year().alias("_year"))

elig_pairs = eligibility.select(
    pl.col("symbol"),
    pl.col("eligible_year").alias("_year"),
)

# Semi-join：只保留资格表中存在“资产—年份”组合的记录。
features_eligible = features_raw.join(elig_pairs, on=["symbol", "_year"], how="semi").drop("_year")

n_dropped = len(features_raw) - len(features_eligible)
print(
    f"Eligibility filter: {len(features_raw):,} -> {len(features_eligible):,} rows ({n_dropped:,} dropped)"
)

# %% [markdown]
# ## 3. 准备最终特征矩阵

# %%
# 不纳入特征集的列。
exclude_cols = {
    "timestamp",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "log_return",
}

feature_cols = [c for c in features_eligible.columns if c not in exclude_cols]
non_numeric_feature_cols = [
    c for c in feature_cols if features_eligible.schema[c] not in NUMERIC_DTYPES
]
feature_cols = [c for c in feature_cols if c not in non_numeric_feature_cols]

assert "log_return" not in feature_cols, "log_return must be excluded (contemporaneous with label)"
unexpected_feature_keys = {"timestamp", "symbol"} & set(feature_cols)
assert not unexpected_feature_keys, (
    f"Feature matrix leaked key columns: {sorted(unexpected_feature_keys)}"
)
assert not non_numeric_feature_cols, (
    f"Non-numeric columns leaked into features: {non_numeric_feature_cols}"
)
required_core_features = {
    "ret_21d",
    "sharpe_126d",
    "rsi_14",
    "ema_ratio_26",
    "yield_curve_slope",
    "corr_spy_tlt_63d",
    "max_dd_63d",
}
missing_core_features = required_core_features - set(feature_cols)
assert not missing_core_features, f"Missing core curated features: {sorted(missing_core_features)}"

# 构建最终 DataFrame。
features = (
    features_eligible.select(["timestamp", "symbol"] + feature_cols)
    .drop_nulls(subset=["sharpe_126d"])  # 删除预热期记录。
    .sort(["timestamp", "symbol"])
)

# 检查缺失值。
high_missing = [
    (c, features[c].null_count() / len(features))
    for c in feature_cols
    if features[c].null_count() / len(features) > 0.05
]
if high_missing:
    print("Features with >5% missing after warmup drop:")
    for col, pct in high_missing:
        print(f"  {col}: {pct:.1%}")
else:
    print("No features with >5% missing after warmup drop")

print("\nFeature Summary")
print(f"  Total features: {len(feature_cols)}")
print(f"  Rows: {len(features):,}")
print(f"  Assets: {features['symbol'].n_unique()}")
print(f"  Date range: {features['timestamp'].min()} to {features['timestamp'].max()}")

# 统计各特征类别的数量。
cats = {
    "Momentum (raw)": sum(
        1 for c in feature_cols if c.startswith("ret_") and not c.endswith("_rank")
    ),
    "Skip-recent": sum(1 for c in feature_cols if c.startswith("skip_")),
    "Sharpe": sum(1 for c in feature_cols if c.startswith("sharpe_") and not c.endswith("_rank")),
    "Volatility": sum(
        1 for c in feature_cols if c.startswith("vol_") and not c.startswith("vol_ratio")
    ),
    "Vol ratios": sum(1 for c in feature_cols if c.startswith("vol_ratio")),
    "Technical": sum(
        1
        for c in feature_cols
        if any(c.startswith(p) for p in ["rsi_", "macd", "adx_", "cci_", "stoch_", "aroon"])
    ),
    "Trend (MA)": sum(1 for c in feature_cols if any(c.startswith(p) for p in ["sma_", "ema_"])),
    "Regime/macro": sum(
        1
        for c in feature_cols
        if any(c.startswith(p) for p in ["regime", "yield_", "chop_", "hurst_", "corr_spy"])
    ),
    "Risk (DD)": sum(1 for c in feature_cols if c.startswith("max_dd")),
    "Ranks": sum(1 for c in feature_cols if c.endswith("_rank")),
    "Other": 0,  # 在下方计算。
}
accounted = sum(cats.values())
cats["Other"] = len(feature_cols) - accounted

print("\nFeature categories:")
for cat, count in cats.items():
    if count > 0:
        print(f"  {cat}: {count}")

# %% [markdown]
# ## 4. 特征诊断

# %% [markdown]
# ### 4.1 自相关（信号持续性）

# %%
acf_results = []
sample_assets = assets_list
for asset in sample_assets:
    scores = features.filter(pl.col("symbol") == asset)["sharpe_126d"].drop_nulls().to_numpy()
    for lag in [1, 5, 21]:
        if len(scores) > lag + 10:
            acf = np.corrcoef(scores[lag:], scores[:-lag])[0, 1]
            acf_results.append({"symbol": asset, "lag": lag, "acf": acf})

acf_df = pl.DataFrame(acf_results)
acf_summary = acf_df.group_by("lag").agg(
    pl.col("acf").mean().alias("mean_acf"),
    pl.col("acf").std().alias("std_acf"),
)
print("6-Month Sharpe Autocorrelation:")
print(acf_summary.sort("lag"))

# %% [markdown]
# ### 4.2 排序稳定性

# %%
monthly = (
    features.with_columns(pl.col("timestamp").dt.truncate("1mo").alias("month"))
    .group_by(["month", "symbol"])
    .agg(pl.col("sharpe_126d_rank").last().alias("rank_end"))
    .sort(["symbol", "month"])
    .with_columns(pl.col("rank_end").shift(1).over("symbol").alias("rank_prev"))
    .drop_nulls()
)

rank_corr = np.corrcoef(monthly["rank_prev"].to_numpy(), monthly["rank_end"].to_numpy())[0, 1]
print(f"Monthly rank persistence (correlation): {rank_corr:.3f}")

# %% [markdown]
# ## 5. 保存特征

# %%
FEATURES_DIR.mkdir(parents=True, exist_ok=True)
features.write_parquet(FEATURES_DIR / "financial.parquet")
print(f"Saved {len(feature_cols)} features to {FEATURES_DIR / 'financial.parquet'}")
print(f"  {len(features):,} rows, {features['symbol'].n_unique()} assets")
# %% [markdown]
# **频率说明**：特征矩阵按日频保存，包含所有交易日，而实际决策频率为每月月末。
# 因此，每个决策点大约对应 21 行数据。保留日频特征是为了支持周度期限等灵活分析，
# 但第 11 章及之后的建模应按实际决策频率取样。下方 IC 评估使用全部日频截面，
# 并通过 HAC 调整 21 日重叠标签造成的自相关。

# %% [markdown]
# ## 6. 特征评估
#
# 使用各特征相对于 21 日前瞻收益率的截面 Spearman IC 评估预测能力，并进行两项关键调整：
#
# - **HAC 标准误**（Newey-West）：21 日收益窗口重叠会使 IC 序列产生自相关，
#   从而抬高未经调整的 t 统计量
# - **BH-FDR 校正**：同时检验 57 个特征时，未经校正的 p-value 会高估显著性；
#   这里将 false discovery rate 控制在 5%
#
# 日期 $t$ 的横截面 IC 为：
#
# $$IC_t = \rho_S\bigl(f_{t,i},\; r_{t \to t+21, i}\bigr)$$
#
# 其中，$f_{t,i}$ 表示资产 $i$ 在日期 $t$ 的特征值。
#
# **注意**：这里仅对金融特征进行初步评估。采用统一方法、同时覆盖金融特征与时序特征的
# 正式评估见 [`05_evaluation`](05_evaluation.ipynb)。由于特征集合和评估范围不同，
# 两处结果可能存在差异。

# %%
# 加载 21 日前瞻收益率标签。
labels = pl.read_parquet(CASE_DIR / "labels" / "fwd_ret_21d.parquet")
label_col = "fwd_ret_21d"

eval_df = features.join(
    labels.select(["timestamp", "symbol", label_col]), on=["timestamp", "symbol"], how="inner"
)
print(
    f"Evaluation set: {len(eval_df):,} rows "
    f"({eval_df['timestamp'].n_unique():,} dates x {eval_df['symbol'].n_unique()} assets)"
)

# %% [markdown]
# ### 经 HAC 调整的截面 IC

# %%
# 计算每项特征在各日期的截面 Spearman IC。
dates = eval_df["timestamp"].unique().sort().to_list()
n_dates = len(dates)
ic_matrix = np.full((n_dates, len(feature_cols)), np.nan)

for i, date_val in enumerate(dates):
    group = eval_df.filter(pl.col("timestamp") == date_val)
    y = np.asarray(group[label_col].to_numpy(), dtype=float)
    valid_y = ~np.isnan(y)
    if valid_y.sum() < 10:
        continue
    for j, feat in enumerate(feature_cols):
        if group[feat].dtype not in NUMERIC_DTYPES:
            continue
        x = np.asarray(group[feat].to_numpy(), dtype=float)
        valid = valid_y & ~np.isnan(x)
        if valid.sum() >= 5:
            rho, _ = spearmanr(x[valid], y[valid])
            ic_matrix[i, j] = rho

# 计算每项特征的 HAC 统计量。
ic_stats = {}
for j, feat in enumerate(feature_cols):
    ic_series = ic_matrix[:, j]
    valid_ic = ic_series[~np.isnan(ic_series)]
    if len(valid_ic) < 30:
        continue
    stats = compute_ic_hac_stats(pl.DataFrame({"ic": valid_ic}), ic_col="ic")
    ic_stats[feat] = stats

print(f"Computed IC stats for {len(ic_stats)} features ({n_dates:,} dates)")

# %% [markdown]
# ### BH-FDR 多重检验校正

# %%
feat_names = list(ic_stats.keys())
p_values = [ic_stats[f]["p_value"] for f in feat_names]
fdr_result = benjamini_hochberg_fdr(p_values, alpha=0.05, return_details=True)

eval_summary = pl.DataFrame(
    {
        "feature": feat_names,
        "ic_mean": [ic_stats[f]["mean_ic"] for f in feat_names],
        "hac_tstat": [ic_stats[f]["t_stat"] for f in feat_names],
        "naive_tstat": [ic_stats[f]["naive_t_stat"] for f in feat_names],
        "p_value": p_values,
        "adjusted_p": fdr_result["adjusted_p_values"].tolist(),
        "significant_fdr05": fdr_result["rejected"].tolist(),
    }
).sort("ic_mean", descending=True)

n_naive_sig = sum(1 for p in p_values if p < 0.05)
n_fdr_sig = int(fdr_result["n_rejected"])
inflation = n_naive_sig / max(n_fdr_sig, 1)

print("\nFeature Evaluation Summary")
print(f"  Features tested: {len(feat_names)}")
print(f"  Naive significant (p<0.05): {n_naive_sig}")
print(f"  FDR-significant (q<0.05): {n_fdr_sig}")
print(f"  Inflation factor: {inflation:.1f}x")
print("\nTop 10 by IC:")
print(eval_summary.head(10))

# %% [markdown]
# **日期级特征说明**：`regime_binary`、`yield_curve_slope`、`corr_spy_tlt_63d`
# 和 `choppiness_63d` 等特征，在同一日期对所有标的取值相同。由于它们无法区分资产，
# 其截面 IC 按定义为 0。这类特征的价值主要来自与截面特征的交互，例如条件动量，
# 而不是单独用于资产排序。

# %% [markdown]
# ### IC 柱状图

# %%
top20 = eval_summary.sort(pl.col("ic_mean").abs(), descending=True).head(20)
colors = ["#2ecc71" if sig else "#95a5a6" for sig in top20["significant_fdr05"].to_list()]

fig_ic = go.Figure(
    go.Bar(
        x=top20["feature"].to_list(),
        y=top20["ic_mean"].to_list(),
        marker_color=colors,
        text=[f"{ic:.3f}" for ic in top20["ic_mean"].to_list()],
        textposition="outside",
    )
)
fig_ic.update_layout(
    title="Top 20 Features by |IC| (green = FDR-significant at 5%)",
    xaxis_title="Feature",
    yaxis_title="Mean IC",
    xaxis_tickangle=45,
    height=500,
)
fig_ic.show()

# %% [markdown]
# ### 未调整与 HAC 调整后的 t 统计量

# %%
sig_colors = [
    "#2ecc71" if sig else "#95a5a6" for sig in eval_summary["significant_fdr05"].to_list()
]

fig_tstat = go.Figure()
fig_tstat.add_trace(
    go.Scatter(
        x=eval_summary["naive_tstat"].to_list(),
        y=eval_summary["hac_tstat"].to_list(),
        mode="markers",
        marker=dict(color=sig_colors, size=8),
        text=eval_summary["feature"].to_list(),
        hovertemplate="%{text}<br>Naive t: %{x:.2f}<br>HAC t: %{y:.2f}<extra></extra>",
    )
)
naive_tstat_min = as_float(eval_summary["naive_tstat"].min())
naive_tstat_max = as_float(eval_summary["naive_tstat"].max())
hac_tstat_min = as_float(eval_summary["hac_tstat"].min())
hac_tstat_max = as_float(eval_summary["hac_tstat"].max())
assert naive_tstat_min is not None and naive_tstat_max is not None
assert hac_tstat_min is not None and hac_tstat_max is not None
t_range = [
    min(naive_tstat_min, hac_tstat_min) - 0.5,
    max(naive_tstat_max, hac_tstat_max) + 0.5,
]
fig_tstat.add_trace(
    go.Scatter(
        x=t_range,
        y=t_range,
        mode="lines",
        line=dict(dash="dash", color="gray"),
        showlegend=False,
    )
)
fig_tstat.update_layout(
    title="Naive vs HAC-Adjusted t-Statistics",
    xaxis_title="Naive t-stat",
    yaxis_title="HAC t-stat",
    height=500,
)
fig_tstat.show()

# %% [markdown]
# ### 特征相关性热力图

# %%
sample_df = features.filter(pl.col("timestamp").is_in(dates[::5]))
# 先在 Polars 中快速计算秩，再对秩计算 Pearson 相关系数，结果等于 Spearman 相关系数。
corr_matrix = (
    sample_df.select(feature_cols).select(pl.all().rank(method="average")).to_pandas().corr()
)

high_corr_pairs = [
    (f1, f2, corr_matrix.loc[f1, f2])
    for f1, f2 in itertools.combinations(feature_cols, 2)
    if abs(corr_matrix.loc[f1, f2]) > 0.7
]

fig_corr = go.Figure(
    go.Heatmap(
        z=corr_matrix.values,
        x=feature_cols,
        y=feature_cols,
        colorscale="RdBu_r",
        zmid=0,
        zmin=-1,
        zmax=1,
    )
)
fig_corr.update_layout(
    title=f"Feature Correlation (Spearman, {len(high_corr_pairs)} pairs > 0.7)",
    height=800,
    width=800,
)
fig_corr.show()

print(f"\nHigh-correlation pairs (|rho| > 0.7): {len(high_corr_pairs)}")
for f1, f2, rho in sorted(high_corr_pairs, key=lambda x: abs(x[2]), reverse=True)[:10]:
    print(f"  {f1} x {f2}: {rho:.3f}")

# %% [markdown]
# **预期相关性与异常相关性**：`ret_126d`/`ret_252d` 和
# `sharpe_126d`/`sharpe_252d` 等特征使用重叠回看窗口，按构造就会相关；
# `vol_252d`/`vol_126d` 也共享样本。这些结构性相关符合预期，并在第 11 章通过
# Ridge/Lasso 正则化处理。若波动率与动量等不同特征族之间出现异常高相关，则需要
# 进一步调查；当前结果未发现此类现象。

# %% [markdown]
# ### 特征族 IC

# %%
FAMILY_MAP = {
    "ret_": "momentum",
    "skip_": "momentum",
    "mom_accel": "momentum",
    "sharpe_": "risk_adj_momentum",
    "vol_": "volatility",
    "natr_": "volatility",
    "vol_ratio": "volume",
    "obv_": "volume",
    "rsi_": "oscillator",
    "macd": "oscillator",
    "adx_": "oscillator",
    "cci_": "oscillator",
    "stoch_": "oscillator",
    "aroon": "oscillator",
    "sma_": "trend",
    "ema_": "trend",
    "bb_": "trend",
    "chop_": "regime",
    "hurst_": "regime",
    "regime": "regime",
    "yield_": "regime",
    "corr_spy": "regime",
    "max_dd": "risk",
    "pct_positive": "consistency",
    "dist_": "distance",
}


family_ic = (
    eval_summary.with_columns(
        pl.coalesce(
            [
                pl.when(pl.col("feature").str.starts_with(prefix))
                .then(pl.lit(family))
                .otherwise(pl.lit(None))
                for prefix, family in FAMILY_MAP.items()
            ]
            + [
                pl.when(pl.col("feature").str.ends_with("_rank"))
                .then(pl.lit("rank"))
                .otherwise(pl.lit("other"))
            ]
        ).alias("family")
    )
    .group_by("family")
    .agg(
        pl.col("ic_mean").mean().alias("avg_ic"),
        pl.col("ic_mean").abs().mean().alias("avg_abs_ic"),
        pl.len().alias("n_features"),
        pl.col("significant_fdr05").sum().alias("n_significant"),
    )
    .sort("avg_abs_ic", descending=True)
)
print("\nFeature Family IC:")
print(family_ic)

# %% [markdown]
# **评估结果**：
#
# - 与未经调整的结果相比，HAC 调整后的 t 统计量更低，反映了 21 日收益窗口重叠造成的自相关
# - BH-FDR 校正进一步剔除仅因多重检验而显得显著的特征
# - 特征相关性热力图揭示了冗余特征簇，后续模型应通过正则化或显式特征选择处理

# %% [markdown]
# ## 7. 汇总结果

# %%
top_features = (
    eval_summary.filter(pl.col("significant_fdr05"))
    .sort(pl.col("ic_mean").abs(), descending=True)
    .head(5)["feature"]
    .to_list()
)
family_ic_dict = {row["family"]: round(row["avg_ic"], 4) for row in family_ic.to_dicts()}

# %% [markdown]
# ## 主要结论
#
# 1. **Skip-recent 动量**（12-1 与 6-1）是此前遗漏的关键文献标准特征，
#    它可以避免短期反转对中长期动量的污染。
# 2. **截面排序**仅用于三个主要特征（ret_126d、sharpe_126d、vol_63d），
#    以降低多重共线性。
# 3. **MA 比率**由 8 个精简为 3 个（SMA 50/200、EMA 26）。
# 4. 特征矩阵严格执行 **point-in-time 可交易资格**，不会用并不存在的 ETF
#    扩大早期样本的截面宽度。
# 5. 增加 **SPY-TLT 63 日相关性**作为跨资产状态指标。
# 6. **收益率曲线 z-score**提供连续状态信号，比二元指标保留更多信息。
# 7. 使用 **HAC + FDR 的 IC 评估**检验特征显著性：重叠标签会抬高未经调整的
#    t 统计量，多重检验校正则进一步剔除伪显著特征。
# 8. **当前缺口是状态动态**：截面特征能够刻画资产的相对位置，却无法识别市场整体
#    状态变化。第 9 章增加数据驱动的状态识别（HMM）和保留记忆的变换（FFD），
#    与这里基于规则的状态指标形成互补。
#
# **下一步**：`04_temporal.py` 将拟合 HMM 状态模型和分数阶差分模型。
