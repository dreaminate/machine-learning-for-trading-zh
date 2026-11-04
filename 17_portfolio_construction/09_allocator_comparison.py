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
# <a id="portfolio-allocator-comparison"></a>
#
# # 组合配置器比较
#
# **Docker 镜像**：`ml4t`
#
# 本综合 notebook 使用相同数据和回测约定，在统一条件下比较不同配置方法，以隔离配置选择的影响。等权和逆波动率基线会在相同信号下与 MVO 和 HRP 进行比较。
#
# **学习目标**：
# - 对不同配置方法进行受控比较（EW、IV、MVO、HRP）。
# - 结合分状态诊断解读向前滚动回测结果。
# - 根据 Sharpe、回撤、换手率和稳定性评估各方法。
# - 理解何时配置选择会产生影响，何时则主要由信号决定。
#
# **书中对应内容**：第17章第17.4节（定义基线配置器）和第17.7节（比较配置器的表现）。
#
# **前置条件**：`02_mean_variance_optimization`、`06_hierarchical_risk_parity`。
# %% [markdown]
# <a id="1-setup-and-imports"></a>
#
# ## 1. 设置与导入

# %%
"""使用 ETF 数据比较 MVO、HRP、逆波动率和等权配置。"""

# %%
from collections.abc import Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import HTML, Markdown, display
from ml4t.backtest import (
    BacktestConfig,
    CommissionType,
    DataFeed,
    Engine,
    ExecutionMode,
    Strategy,
)
from ml4t.backtest.config import SlippageType
from ml4t.backtest.execution.rebalancer import RebalanceConfig, TargetWeightExecutor
from ml4t.diagnostic.evaluation import PortfolioAnalysis
from ml4t.diagnostic.visualization import create_portfolio_dashboard
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from case_studies.utils.backtest_loaders import compute_allocator_metrics
from data import load_etfs
from utils.paths import get_output_dir
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, ml4t_diverging, ml4t_palette, show_plotly_with_alt

# %% tags=["parameters"]
# 生产环境默认值；Papermill 会为 CI 测试覆盖这些数值
MAX_SYMBOLS = 0  # 0 表示全部
START_DATE = "2016-01-01"
END_DATE = "2024-01-01"
SELECTION_END = "2021-12-31"
HOLDOUT_START = "2022-01-01"
LABEL_HORIZON = 5
ALLOCATION_WINDOW = 252
TURNOVER_INCLUDE_INITIAL = True
MOMENTUM_WINDOWS = [21, 63, 126]
MOVING_AVERAGE_WINDOWS = [21, 63]
VOLATILITY_WINDOW = 21
SIGNAL_LOOKBACK = 252
REBALANCE_FREQ = 21
MAX_SIDE_POSITIONS = 10
COMMISSION_RATE = 0.001
SLIPPAGE_RATE = 0.0005
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="2-data-acquisition"></a>
#
# ## 2. 获取数据
#
# 使用涵盖股票、固定收益、另类资产和行业板块的分散化 ETF 投资范围。

# %%
# 使用分散化 ETF 构建的完整投资范围。
US_EQUITIES = ["SPY", "QQQ", "IWM", "VTV", "VUG", "MDY", "IWF", "IWD"]
INTERNATIONAL = ["EFA", "EEM", "VEA", "VWO", "IEFA", "IEMG"]
FIXED_INCOME = ["AGG", "TLT", "LQD", "HYG", "TIP", "SHY", "BND", "IEF", "EMB", "MBB"]
ALTERNATIVES = ["GLD", "SLV", "VNQ", "DBC", "IAU"]
SECTORS = ["XLF", "XLE", "XLK", "XLV", "XLI", "XLU", "XLP", "XLY", "XLB", "XLRE"]
_FULL_UNIVERSE = [*US_EQUITIES, *INTERNATIONAL, *FIXED_INCOME, *ALTERNATIVES, *SECTORS]

# %%
# 配置。
UNIVERSE = _FULL_UNIVERSE[:MAX_SYMBOLS] if MAX_SYMBOLS else _FULL_UNIVERSE
BACKTEST_START = "2018-01-01"

print(f"Loading data for {len(UNIVERSE)} ETFs...")


# %% [markdown]
# <a id="what-the-signal-settings-decide"></a>
#
# ### 信号设置的作用
#
# 三个特征窗口以交易时段为单位，分别约为一个月、一个季度和半年。使用这三个窗口，可让模型区分刚开始的行情与已持续一段时间的行情；单一窗口无法做到这一点。波动率窗口与其中最短的窗口相同，因此风险估计和最快的信号采用同样的时间跨度。
#
# `SIGNAL_LOOKBACK` 指每次再平衡时用于拟合模型的历史长度：一个交易年，既能覆盖完整的季节周期，也不会受到四年前市场状态的长期影响。`REBALANCE_FREQ` 设为21个交易时段，即每月再平衡一次，可将换手率控制在本章后续交易成本比较所能承受的范围内。
#
# `MAX_SIDE_POSITIONS` 对多空组合的每一侧分别设定持仓上限。它是最高值而非固定数量：下方代码还会限制任一侧不得持有超过已加载投资范围四分之一的资产，因为若多头和空头合计涉及超过一半资产，就谈不上筛选了。

# %% [markdown]
# <a id="load-etf-price-panel"></a>
#
# ### 加载 ETF 价格面板
#
# 该辅助函数确保所有配置方法使用一致的数据源和面板结构。


# %%
def fetch_etf_data(symbols: list[str], start: str, end: str) -> tuple[pd.DataFrame, pl.DataFrame]:
    """从 ETF 数据集中加载建模面板和规范 OHLCV 柱。"""
    etf_data = load_etfs()
    etf_filtered = etf_data.filter(
        (pl.col("symbol").is_in(symbols))
        & (pl.col("timestamp") >= pl.lit(start).str.to_date())
        & (pl.col("timestamp") <= pl.lit(end).str.to_date())
    )

    bars = (
        etf_filtered.select(["timestamp", "symbol", "open", "high", "low", "close", "volume"])
        .drop_nulls()
        .sort(["timestamp", "symbol"])
    )
    close_prices = (
        etf_filtered.select(["timestamp", "symbol", "close"])
        .pivot(on="symbol", index="timestamp", values="close")
        .sort("timestamp")
        .to_pandas()
        .set_index("timestamp")
        .ffill()
        .dropna()
    )
    return close_prices, bars


close_prices, etf_bars = fetch_etf_data(UNIVERSE, START_DATE, END_DATE)
returns = close_prices.pct_change().dropna()
print(f"Loaded {len(returns):,} days for {close_prices.shape[1]} ETFs")

loaded_symbols = close_prices.columns.tolist()
missing_symbols = sorted(set(UNIVERSE) - set(loaded_symbols))
coverage = (
    etf_bars.group_by("symbol")
    .agg(
        pl.len().alias("observations"),
        pl.col("timestamp").min().alias("first_timestamp"),
        pl.col("timestamp").max().alias("last_timestamp"),
    )
    .sort("symbol")
)
print(f"Requested symbols: {len(UNIVERSE)}; complete-panel symbols: {len(loaded_symbols)}")
print(f"Missing from the complete panel: {missing_symbols or 'none'}")
coverage

# %% [markdown]
# **投资范围的局限**：这是当前固定教学名单，并将其应用于历史时期；它不是按历史时点记录的 ETF 成分文件。覆盖表会显示缺失代码和基金成立日期，但比较仍受到幸存者偏差和可用性偏差影响。


# %%
FEATURE_CONFIG = {
    "momentum": MOMENTUM_WINDOWS,
    "moving_average": MOVING_AVERAGE_WINDOWS,
    "volatility": VOLATILITY_WINDOW,
}
FEATURE_SUFFIXES = [
    *(f"_mom_{window}d" for window in FEATURE_CONFIG["momentum"]),
    *(f"_ma_dist_{window}d" for window in FEATURE_CONFIG["moving_average"]),
    f"_vol_{FEATURE_CONFIG['volatility']}d",
]
print(f"Feature windows: {FEATURE_CONFIG}")

# %% [markdown]
# <a id="3-generate-a-common-etf-signal"></a>
#
# ## 3. 生成统一 ETF 信号
#
# 使用 Ridge 回归预测远期收益，并选择预测值最高/最低的 ETF。


# %%
def compute_features(prices_df: pd.DataFrame) -> pd.DataFrame:
    """计算预测特征。"""
    feature_columns = {}
    momentum_windows = FEATURE_CONFIG["momentum"]
    moving_average_windows = FEATURE_CONFIG["moving_average"]
    volatility_window = FEATURE_CONFIG["volatility"]

    for symbol in prices_df.columns:
        close = prices_df[symbol]

        # 动量。
        for window in momentum_windows:
            feature_columns[f"{symbol}_mom_{window}d"] = close.pct_change(window)

        # 均值回归。
        for window in moving_average_windows:
            feature_columns[f"{symbol}_ma_dist_{window}d"] = (
                close / close.rolling(window).mean() - 1
            )

        # 波动率。
        feature_columns[f"{symbol}_vol_{volatility_window}d"] = (
            close.pct_change().rolling(volatility_window).std()
        )

    return pd.DataFrame(feature_columns, index=prices_df.index).dropna()


# %% [markdown]
# <a id="ridge-signal-generation"></a>
#
# ### 生成 Ridge 信号
#
# 每个再平衡日期都会使用滚动横截面样本重新估计信号。目标是从收盘价 `t` 到 `t+5` 收盘价的累计收益。只有在观测到标签结束日期之后，该行数据才会进入拟合，因此每次再平衡都剔除了五个观测值的预测期。

# %% [markdown]
# <a id="feature-row-helper"></a>
#
# #### 特征行辅助函数


# %%
def get_feature_row(features_df, symbol, date):
    """获取指定日期和资产代码对应的特征向量。"""
    feature_cols = [f"{symbol}{suffix}" for suffix in FEATURE_SUFFIXES]
    if not all(col in features_df.columns for col in feature_cols):
        return None
    row = features_df.loc[date, feature_cols].values
    return row if len(row) == len(FEATURE_SUFFIXES) else None


# %% [markdown]
# <a id="rolling-sample-builder"></a>
#
# #### 构建滚动样本


# %%
def build_training_samples(
    features_df,
    forward_returns,
    symbols,
    dates,
    train_start,
    train_end,
    horizon,
    label_cutoff,
):
    """为一次再平衡构建横截面滚动样本。"""
    x_train, y_train = [], []
    for t in range(train_start, train_end):
        target_date = dates[t + horizon] if t + horizon < len(dates) else None
        if target_date is None or target_date > label_cutoff:
            continue
        for symbol in symbols:
            features = get_feature_row(features_df, symbol, dates[t])
            if features is None:
                continue
            target = (
                forward_returns.loc[dates[t], symbol]
                if symbol in forward_returns.columns
                else np.nan
            )
            if not np.isnan(features).any() and not np.isnan(target):
                x_train.append(features)
                y_train.append(target)
    return np.array(x_train), np.array(y_train)


# %% [markdown]
# <a id="cross-section-predictor"></a>
#
# #### 横截面预测器


# %%
def predict_cross_section(features_df, symbols, signal_date, scaler, model):
    """为指定信号日期生成各资产的预测值。"""
    predictions = {}
    for symbol in symbols:
        features = get_feature_row(features_df, symbol, signal_date)
        if features is None or np.isnan(features).any():
            continue
        features_scaled = scaler.transform(features.reshape(1, -1))
        predictions[symbol] = model.predict(features_scaled)[0]
    return predictions


# %% [markdown]
# <a id="ridge-fit-helper"></a>
#
# #### 拟合 Ridge 模型的辅助函数


# %%
def fit_ridge_model(x_train, y_train):
    """拟合一个横截面 Ridge 模型，并返回缩放器和模型。"""
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    model = Ridge(alpha=1.0, random_state=SEED)
    model.fit(x_train_scaled, y_train)
    return scaler, model


# %% [markdown]
# <a id="signal-row-assembler"></a>
#
# #### 组装信号行


# %%
def append_signal_rows(
    all_signals, symbols, signal_date, predictions, long_stocks, short_stocks, top_n, bottom_n
):
    """为一个再平衡日期添加信号行。"""
    for symbol in symbols:
        weight = 0.0
        if symbol in long_stocks:
            weight = 1.0 / top_n
        elif symbol in short_stocks:
            weight = -1.0 / bottom_n
        all_signals.append(
            {
                "timestamp": signal_date,
                "symbol": symbol,
                "prediction": predictions.get(symbol, np.nan),
                "ml_signal": weight,
            }
        )


# %% [markdown]
# <a id="rebalance-step-helper"></a>
#
# #### 再平衡步骤辅助函数
#
# 处理一个再平衡日期：训练模型、生成预测、选择多头/空头资产并记录信号。


# %%
def _process_rebalance_step(
    features_df,
    forward_returns,
    symbols,
    dates,
    i,
    lookback,
    horizon,
    top_n,
    bottom_n,
    all_signals,
):
    """为一个再平衡日期执行训练、预测并记录信号。"""
    train_start = max(0, i - lookback)
    x_train, y_train = build_training_samples(
        features_df=features_df,
        forward_returns=forward_returns,
        symbols=symbols,
        dates=dates,
        train_start=train_start,
        train_end=i,
        horizon=horizon,
        label_cutoff=dates[i],
    )
    if len(x_train) < 100:
        return
    scaler, model = fit_ridge_model(x_train, y_train)
    predictions = predict_cross_section(features_df, symbols, dates[i], scaler, model)
    effective_n = min(top_n, bottom_n, max(1, len(predictions) // 2))
    if effective_n == 0:
        return
    pred_series = pd.Series(predictions).sort_values(ascending=False)
    append_signal_rows(
        all_signals,
        symbols,
        dates[i],
        predictions,
        pred_series.head(effective_n).index.tolist(),
        pred_series.tail(effective_n).index.tolist(),
        effective_n,
        effective_n,
    )


# %% [markdown]
# <a id="walk-forward-signal-loop"></a>
#
# #### 向前滚动信号循环


# %%
def generate_ml_signals(
    prices: pd.DataFrame,
    lookback: int = 252,
    horizon: int = LABEL_HORIZON,
    top_n: int = 10,
    bottom_n: int = 10,
    rebalance_freq: int = 21,
) -> pd.DataFrame:
    """使用向前滚动 Ridge 回归生成多头/空头信号权重。"""
    forward_returns = prices.pct_change(horizon).shift(-horizon)
    symbols = prices.columns.tolist()
    features_df = compute_features(prices)
    all_signals = []
    dates = features_df.index.tolist()

    for i in range(lookback, len(dates) - horizon, rebalance_freq):
        if dates[i] < pd.Timestamp(BACKTEST_START):
            continue
        _process_rebalance_step(
            features_df,
            forward_returns,
            symbols,
            dates,
            i,
            lookback,
            horizon,
            top_n,
            bottom_n,
            all_signals,
        )
    return pd.DataFrame(all_signals)


# %%
print("Generating ML signals (this may take a minute)...")
max_side = max(1, close_prices.shape[1] // 4)
TOP_N = BOTTOM_N = min(MAX_SIDE_POSITIONS, max_side)
print(
    f"Fitting on {SIGNAL_LOOKBACK} sessions of history, rebalancing every {REBALANCE_FREQ}; "
    f"each side holds {TOP_N} of the {close_prices.shape[1]} funds in the panel "
    f"(the {MAX_SIDE_POSITIONS}-position ceiling, or a quarter of the universe, whichever binds)."
)

ml_signals = generate_ml_signals(
    close_prices,
    lookback=SIGNAL_LOOKBACK,
    top_n=TOP_N,
    bottom_n=BOTTOM_N,
    rebalance_freq=REBALANCE_FREQ,
)
print(f"Generated {len(ml_signals):,} signal records")

if len(ml_signals) == 0:
    raise ValueError(
        "No ML signals generated from the available ETF panel.\n"
        f"Observations: {len(close_prices)}, assets: {close_prices.shape[1]}, "
        f"feature windows: {FEATURE_CONFIG}, lookback: {SIGNAL_LOOKBACK}.\n"
        "This notebook requires enough history to estimate features and fit the walk-forward "
        "cross-sectional ridge model."
    )

print(f"Signal dates: {ml_signals['timestamp'].nunique()}")

# %% [markdown]
# <a id="4-portfolio-allocation-methods"></a>
#
# ## 4. 组合配置方法


# %% [markdown]
# <a id="equal-weight"></a>
#
# ### 等权


# %%
def equal_weight_allocation(selected: list[str], n_assets: int) -> dict[str, float]:
    """在入选资产之间等权配置。"""
    weight = 1.0 / len(selected) if selected else 0.0
    return dict.fromkeys(selected, weight)


# %% [markdown]
# <a id="inverse-volatility"></a>
#
# ### 逆波动率


# %%
def inverse_vol_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 63,
) -> dict[str, float]:
    """按波动率倒数分配权重。"""
    vols = returns[selected].iloc[-window:].std()
    inv_vols = 1 / vols
    inv_vols = inv_vols.replace([np.inf, -np.inf], 0).fillna(0)
    total = inv_vols.sum()
    if total > 0:
        weights = inv_vols / total
    else:
        weights = pd.Series(1 / len(selected), index=selected)
    return weights.to_dict()


# %% [markdown]
# <a id="minimum-variance-ledoit-wolf"></a>
#
# ### 最小方差（Ledoit-Wolf）


# %%
def mvo_lw_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 252,
) -> dict[str, float]:
    """使用 Ledoit-Wolf 收缩估计计算最小方差权重。"""
    subset_returns = returns[selected].iloc[-window:].dropna(axis=1, how="any")

    if len(subset_returns.columns) < 2:
        return equal_weight_allocation(selected, len(selected))

    # 拟合 Ledoit-Wolf 估计器。
    lw = LedoitWolf().fit(subset_returns)
    cov_shrunk = lw.covariance_

    n_assets = len(subset_returns.columns)
    initial_weights = np.full(n_assets, 1.0 / n_assets)
    result = minimize(
        fun=lambda weights: float(weights @ cov_shrunk @ weights),
        x0=initial_weights,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda weights: float(weights.sum() - 1.0)}],
        options={"ftol": 1e-12, "maxiter": 1_000},
    )
    if not result.success:
        raise RuntimeError(f"Long-only minimum-variance solve failed: {result.message}")

    weights = np.asarray(result.x, dtype=float)
    if (
        not np.isfinite(weights).all()
        or abs(weights.sum() - 1.0) > 1e-8
        or weights.min() < -1e-8
        or weights.max() > 1.0 + 1e-8
    ):
        raise RuntimeError("Long-only minimum-variance solve returned infeasible weights")
    weights = np.clip(weights, 0.0, 1.0)
    weights /= weights.sum()
    return dict(zip(subset_returns.columns, weights, strict=False))


# %% [markdown]
# <a id="hierarchical-risk-parity-hrp"></a>
#
# ### 层次风险平价（HRP）
#
# HRP 根据相关矩阵进行层次聚类，将相似资产归为一组，再通过递归二分配置权重。实现分为资产簇方差辅助函数和主要配置函数。


# %%
def _cluster_variance(cov: np.ndarray, indices: list[int]) -> float:
    """计算资产簇中按逆方差加权的组合方差。"""
    if len(indices) == 1:
        return cov[indices[0], indices[0]]
    c = cov[np.ix_(indices, indices)]
    ivp = 1 / np.diag(c)
    ivp /= ivp.sum()
    return np.dot(ivp, np.dot(c, ivp))


# %% [markdown]
# <a id="recursive-bisection-helper"></a>
#
# #### 递归二分辅助函数


# %%
def _recursive_bisect(cov: np.ndarray, sorted_idx: list[int]) -> np.ndarray:
    """基于聚类后的协方差矩阵，通过递归二分配置权重。"""
    n = len(sorted_idx)
    weights = np.ones(n)
    clusters = [sorted_idx]
    while clusters:
        new_clusters = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            mid = len(cluster) // 2
            left, right = cluster[:mid], cluster[mid:]
            left_var = _cluster_variance(cov, left)
            right_var = _cluster_variance(cov, right)
            alpha = 1 - left_var / (left_var + right_var) if (left_var + right_var) > 0 else 0.5
            for i in left:
                weights[sorted_idx.index(i)] *= alpha
            for i in right:
                weights[sorted_idx.index(i)] *= 1 - alpha
            if len(left) > 1:
                new_clusters.append(left)
            if len(right) > 1:
                new_clusters.append(right)
        clusters = new_clusters
    final_weights = np.zeros(n)
    for i, orig_idx in enumerate(sorted_idx):
        final_weights[orig_idx] = weights[i]
    return final_weights / final_weights.sum()


# %% [markdown]
# <a id="hrp-allocation-function"></a>
#
# #### HRP 配置函数


# %%
def hrp_allocation(
    returns: pd.DataFrame,
    selected: list[str],
    window: int = 252,
) -> dict[str, float]:
    """执行层次风险平价配置。"""
    subset_returns = returns[selected].iloc[-window:].dropna(axis=1, how="any")
    if len(subset_returns.columns) < 2:
        return equal_weight_allocation(selected, len(selected))

    # 计算相关性距离并进行聚类。
    corr = subset_returns.corr().values
    dist = np.sqrt(np.clip(0.5 * (1 - corr), 0.0, 1.0))
    link = linkage(squareform(dist, checks=False), method="ward")
    sorted_idx = list(leaves_list(link))

    # 递归二分。
    cov = subset_returns.cov().values
    final_weights = _recursive_bisect(cov, sorted_idx)
    return dict(zip(subset_returns.columns, final_weights, strict=False))


# %% [markdown]
# <a id="5-backtest-engine"></a>
#
# ## 5. 回测引擎


# %% [markdown]
# <a id="backtest-result-container"></a>
#
# ### 回测结果容器
#
# 每次回测都会返回一个普通字典，其中包括收益、日期、累计收益、换手率、头寸和 `metrics` 子字典。年化计算假设每年有252个交易日。


# %% [markdown]
# <a id="walk-forward-backtest-helpers"></a>
#
# ### 向前滚动回测辅助函数
#
# 每种方法使用相同的信号计划和收益面板，因此绩效差异可以归因于配置方法，而非数据泄漏或执行时序。


# %%
def _compute_signal_weights(
    signals_df: pd.DataFrame,
    returns_df: pd.DataFrame,
    signal_date,
    allocation_fn: Callable,
    window: int,
) -> dict[str, float]:
    """计算一个信号日期对应的多头/空头组合权重。"""
    date_signals = signals_df[signals_df["timestamp"] == signal_date]
    long_stocks = date_signals[date_signals["ml_signal"] > 0]["symbol"].tolist()
    short_stocks = date_signals[date_signals["ml_signal"] < 0]["symbol"].tolist()
    available_returns = returns_df.loc[:signal_date]

    long_weights = allocation_fn(available_returns, long_stocks, window) if long_stocks else {}
    if short_stocks:
        short_weights = allocation_fn(available_returns, short_stocks, window)
        short_weights = {k: -v for k, v in short_weights.items()}
    else:
        short_weights = {}
    return {**long_weights, **short_weights}


# %% [markdown]
# <a id="result-packaging-helper"></a>
#
# #### 封装回测结果的辅助函数
#
# 将向前滚动头寸转换为受控比较中统一使用的汇总指标。换手率根据当前和先前资产代码并集上的稠密权重变化计算，因此完全平仓也会被记录。


# %%
def compute_rebalance_turnover(
    weights: dict[str, float], previous_weights: dict[str, float]
) -> float:
    """根据当前和先前持仓的并集计算半换手率。"""
    symbols = set(weights) | set(previous_weights)
    return float(
        0.5
        * sum(
            abs(weights.get(symbol, 0.0) - previous_weights.get(symbol, 0.0)) for symbol in symbols
        )
    )


def average_rebalance_turnover(
    turnover_list: list[float], include_initial: bool = TURNOVER_INCLUDE_INITIAL
) -> float:
    """计算每次再平衡的平均半换手率，可选择排除初始配置。"""
    values = np.asarray(turnover_list, dtype=float)
    if not include_initial:
        values = values[1:]
    return float(values.mean()) if values.size else 0.0


def _build_backtest_result(
    dates_list: list[pd.Timestamp],
    portfolio_returns: list[float],
    turnover_list: list[float],
    positions_list: list[dict[str, float]],
) -> dict:
    """将收益、头寸和指标封装到字典中。"""
    returns_arr = np.asarray(portfolio_returns, dtype=float)
    metrics = compute_allocator_metrics(
        pl.Series("returns", returns_arr),
        ann_factor=np.sqrt(252),
    )
    metrics["avg_turnover"] = average_rebalance_turnover(turnover_list)
    annual_vol = float(np.std(returns_arr, ddof=1) * np.sqrt(252)) if len(returns_arr) > 1 else 0.0
    return {
        # 使用 datetime64 而非 pandas Timestamp 列表：渲染各图 PNG 的静态图像输出器无法序列化 Timestamp。
        "dates": np.asarray(dates_list, dtype="datetime64[ns]"),
        "returns": returns_arr,
        "cumulative_return": np.cumprod(1 + returns_arr),
        "turnover": np.asarray(turnover_list, dtype=float),
        "positions": positions_list,
        "metrics": metrics,
        "annual_vol": annual_vol,
    }


# %% [markdown]
# <a id="backtest-loop"></a>
#
# #### 回测循环


# %%
def run_backtest(
    returns_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    allocation_fn: Callable,
    allocation_name: str,
    window: int = ALLOCATION_WINDOW,
) -> dict:
    """为一种配置方法运行向前滚动回测。"""
    signal_dates = sorted(signals_df["timestamp"].unique())
    portfolio_returns, turnover_list, positions_list, dates_list = [], [], [], []
    prev_weights: dict[str, float] = {}

    terminal_date = returns_df.index.max()
    for i, signal_date in enumerate(signal_dates):
        weights = _compute_signal_weights(
            signals_df, returns_df, signal_date, allocation_fn, window
        )
        next_signal_date = signal_dates[i + 1] if i + 1 < len(signal_dates) else terminal_date
        date_mask = (returns_df.index > signal_date) & (returns_df.index <= next_signal_date)
        period_dates = returns_df.index[date_mask]
        for date in period_dates:
            daily_return = sum(
                weights.get(s, 0) * returns_df.loc[date, s]
                for s in returns_df.columns
                if s in weights and not np.isnan(returns_df.loc[date, s])
            )
            portfolio_returns.append(daily_return)
            dates_list.append(date)
            positions_list.append(weights.copy())

        turnover_list.append(compute_rebalance_turnover(weights, prev_weights))
        prev_weights = weights

    return _build_backtest_result(
        dates_list,
        portfolio_returns,
        turnover_list,
        positions_list,
    )


# %% [markdown]
# <a id="6-run-the-allocator-comparison"></a>
#
# ## 6. 运行配置器比较
#
# 选择区间在2022年之前结束，并且只用于选择一次配置器。之后的留出期不参与该选择；留出期中的四行结果都只是描述性诊断，其排序不会再用于选择。


# %%
def slice_signals(
    signals_df: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """选择指定时间区间内的信号行，包含首尾日期。"""
    timestamps = pd.to_datetime(signals_df["timestamp"])
    mask = pd.Series(True, index=signals_df.index)
    if start is not None:
        mask &= timestamps >= pd.Timestamp(start)
    if end is not None:
        mask &= timestamps <= pd.Timestamp(end)
    return signals_df.loc[mask].copy()


# %%
# 定义配置方法。
allocation_methods = {
    "Equal Weight": lambda ret, sel, win: equal_weight_allocation(sel, len(sel)),
    "Inverse Volatility": inverse_vol_allocation,
    "MVO (Ledoit-Wolf)": mvo_lw_allocation,
    "HRP": hrp_allocation,
}

# 在评估任一区间之前，先固定时间边界。
selection_signals = slice_signals(ml_signals, end=SELECTION_END)
holdout_signals = slice_signals(ml_signals, start=HOLDOUT_START)
if selection_signals.empty or holdout_signals.empty:
    raise ValueError("Selection and holdout regions must both contain signal dates")

print("Running the pre-holdout selection comparison...")
selection_results = {}
for name, fn in allocation_methods.items():
    print(f"  {name}...")
    selection_results[name] = run_backtest(returns, selection_signals, fn, name)

print("Running the holdout diagnostics...")
results = {}
for name, fn in allocation_methods.items():
    print(f"  {name}...")
    results[name] = run_backtest(returns, holdout_signals, fn, name)

print("Both regions complete.")

portfolio_analyses = {
    name: PortfolioAnalysis(returns=result["returns"], dates=result["dates"], periods_per_year=252)
    for name, result in results.items()
}

# %% [markdown]
# <a id="7-performance-comparison"></a>
#
# ## 7. 绩效比较


# %%
def annualized_sharpe_se(sharpe: float, n_observations: int, periods_per_year: int = 252) -> float:
    """近似计算年化 Sharpe 比率在 IID 假设下的标准误差。"""
    if n_observations <= 0:
        return np.nan
    return float(np.sqrt((periods_per_year + 0.5 * sharpe**2) / n_observations))


def build_comparison_table(period_results: dict[str, dict]) -> pd.DataFrame:
    """汇总一个冻结评估区间的表现，不根据该区间作选择。"""
    rows = []
    for name, result in period_results.items():
        metrics = result["metrics"]
        sharpe = float(metrics.get("sharpe", 0.0))
        rows.append(
            {
                "Method": name,
                "Total Return": metrics.get("total_return", 0.0),
                "Annual Return": metrics.get("annual_return", 0.0),
                "Annual Vol": result["annual_vol"],
                "Sharpe Ratio": sharpe,
                "Sharpe SE (IID)": annualized_sharpe_se(sharpe, len(result["returns"])),
                "Max Drawdown": metrics.get("max_drawdown", 0.0),
                "Calmar Ratio": metrics.get("calmar", 0.0),
                "Avg Turnover": metrics.get("avg_turnover", 0.0),
            }
        )
    return pd.DataFrame(rows).sort_values("Sharpe Ratio", ascending=False)


selection_comparison_df = build_comparison_table(selection_results)
selected_method = str(selection_comparison_df.iloc[0]["Method"])
comparison_df = build_comparison_table(results)
comparison_df.insert(1, "Selected pre-holdout", comparison_df["Method"] == selected_method)

comparison_df

# %% [markdown]
# **表格解读**：标记表示根据2022年前的数据选出的配置器。留出期排序用于诊断泛化能力，而非选出替代方法。Avg Turnover 是当前 ETF 与之前 ETF 并集上每次再平衡的平均半换手率 $\tfrac{1}{2}\sum_i|w_{i,t}-w_{i,t-1}|$。它包含从现金开始的初始配置；若只统计后续换仓，则会省略第一个观测值。这四行结果均为毛收益，未扣除显式佣金和滑点。
#
# 换手率列需要仔细解读，因为它同时衡量两种因素，而表格并未将它们分开。每次再平衡都会根据 Ridge 信号当前的排名替换入选资产，然后各配置器再确定持仓规模；这两部分都会产生换手。
#
# 不应将等权行视为纯选择成本，再把超出的部分归因于配置器；这种拆分并不成立，因为替换成本取决于被替换资产的权重。以持仓权重为五分之一的资产替换另一项同样权重为五分之一的资产，其半换手率为五分之一；若将权重各为1%的资产相互替换，半换手率则为1%。因此，集中型配置器的选择成本与等权法不同，不能简单视为等权成本再加一个余量。等权法只是用于衡量不做定规模决策的组合执行该再平衡计划需要多少成本的基准。若要拆分其他方法的两种成本，需要分别计算两次换手：一次统计新进和退出资产，一次统计保留资产之间的权重变化。

# %%
# 相同数据，仅调整格式以便阅读。
comparison_df.style.format(
    {
        "Total Return": "{:.1%}",
        "Annual Return": "{:.1%}",
        "Annual Vol": "{:.1%}",
        "Sharpe Ratio": "{:.3f}",
        "Sharpe SE (IID)": "{:.3f}",
        "Max Drawdown": "{:.1%}",
        "Calmar Ratio": "{:.3f}",
        "Avg Turnover": "{:.1%}",
    }
).hide(axis="index")

# %% [markdown]
# **交易层面的含义**：Sharpe 的提升必须与之对应的换手量一并权衡，而该表中的换手量尚未计入任何成本。第18章会对其进行成本估算。

# %% [markdown]
# <a id="practitioner-interpretation"></a>
#
# ### 从业者解读

# %%
CI_STANDARD_ERRORS = 1.96  # 传统置信水平对应的双侧正态分位数乘数

selected_holdout_row = comparison_df.loc[comparison_df["Method"] == selected_method].iloc[0]
selected_ci_half_width = CI_STANDARD_ERRORS * float(selected_holdout_row["Sharpe SE (IID)"])
display(
    Markdown(
        f"The pre-holdout choice is **{selected_method}**. Its holdout Sharpe is "
        f"**{selected_holdout_row['Sharpe Ratio']:.3f}**, and at "
        f"{CI_STANDARD_ERRORS:.2f} standard errors the approximate IID interval reaches "
        f"**{selected_ci_half_width:.3f}** either side of it. The interval is a scale check, not "
        "a multiple-comparison adjustment, so drawdown and turnover remain essential diagnostics."
    )
)

# %% [markdown]
# <a id="8-equity-curves"></a>
#
# ## 8. 权益曲线

# %%
fig = go.Figure()

palette = ml4t_palette(4, categorical=True)
colors = dict(zip(allocation_methods, palette, strict=True))
for name, result in results.items():
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=result["cumulative_return"],
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

fig.add_hline(y=1.0, line_dash="dot", line_color=COLORS["neutral"])

fig.update_layout(
    title="Four allocators on one signal, over the holdout",
    xaxis_title="Date",
    yaxis_title="Cumulative Return",
    height=550,
    legend=dict(orientation="h", x=0, y=1.08),
)
show_plotly_with_alt(
    fig,
    "Four cumulative return paths over the holdout, one per allocation method, with the allocator chosen before the holdout drawn thicker.",
)

# %% [markdown]
# **发现**：若曲线持续分离，而非短暂尖峰，就说明某种配置方法在共同信号之外带来了超出噪声的价值。

# %% [markdown]
# <a id="9-drawdown-analysis"></a>
#
# ## 9. 回撤分析


# %%
fig = go.Figure()

for name, result in results.items():
    dd = portfolio_analyses[name].compute_drawdown_analysis()
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=dd.underwater_curve.to_numpy(),
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

fig.update_layout(
    title="Underwater curves of the four allocators over the holdout",
    xaxis_title="Date",
    yaxis_title="Drawdown",
    height=400,
    yaxis_tickformat=".0%",
)
show_plotly_with_alt(
    fig,
    "Four underwater curves over the holdout, one per allocation method, each at or below zero "
    "and each with its deepest trough in the first half of the window.",
)

# %% [markdown]
# **交易层面的含义**：若资金约束取决于投资者的风险承受能力，那么较低、较浅的回撤可能比小幅 Sharpe 差异更重要。

# %% [markdown]
# <a id="10-rolling-sharpe-ratio"></a>
#
# ## 10. 滚动 Sharpe 比率


# %%
fig = go.Figure()

for name, result in results.items():
    rolling = portfolio_analyses[name].compute_rolling_metrics(
        windows=[252],
        metrics=["sharpe"],
    )
    rs_raw = np.asarray(rolling.sharpe[252].to_list(), dtype=float)
    rs = np.concatenate(([np.nan], rs_raw[:-1])) if rs_raw.size else rs_raw
    fig.add_trace(
        go.Scatter(
            x=result["dates"],
            y=rs,
            mode="lines",
            name=name,
            line=dict(color=colors[name], width=2 if name == selected_method else 1.5),
        )
    )

fig.add_hline(y=0, line_dash="dash", line_color=COLORS["neutral"])
fig.add_hline(
    y=1,
    line_dash="dot",
    line_color=COLORS["positive"],
    annotation_text="SR=1",
    annotation_position="bottom right",
)

fig.update_layout(
    title="Rolling one-year Sharpe ratio of the four allocators",
    xaxis_title="Date",
    yaxis_title="Sharpe Ratio",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Four rolling 252-day Sharpe ratios against date, crossing each other repeatedly, with reference lines at zero and one.",
)

# %% [markdown]
# **发现**：滚动 Sharpe 用于诊断表现是否持续。它本身既不构成市场状态分类器，也不授权在观察留出集之后切换配置方法。

# %% [markdown]
# <a id="predeclared-volatility-regime-diagnostic"></a>
#
# ### 预先设定的波动率状态诊断
#
# 状态阈值是仅根据选择区间估计的 SPY 过去63日波动率中位数。将这一冻结阈值应用于留出日期，可以描述较低和较高波动观测下的表现，而无需使用留出集拟合切换规则。


# %%
spy_trailing_vol = returns["SPY"].rolling(63).std() * np.sqrt(252)
regime_threshold = float(spy_trailing_vol.loc[:SELECTION_END].dropna().median())
regime_rows = []
for name, result in results.items():
    result_returns = pd.Series(result["returns"], index=pd.to_datetime(result["dates"]))
    aligned_vol = spy_trailing_vol.reindex(result_returns.index)
    for regime, mask in {
        "Lower volatility": aligned_vol <= regime_threshold,
        "Higher volatility": aligned_vol > regime_threshold,
    }.items():
        sliced = result_returns.loc[mask.fillna(False)]
        sliced_sharpe = (
            float(sliced.mean() / sliced.std(ddof=1) * np.sqrt(252))
            if len(sliced) > 1 and sliced.std(ddof=1) > 0
            else np.nan
        )
        regime_rows.append(
            {
                "Method": name,
                "Regime": regime,
                "Observations": len(sliced),
                "Annualized Sharpe": sliced_sharpe,
            }
        )

regime_comparison = pl.DataFrame(regime_rows).sort(["Regime", "Annualized Sharpe"], descending=True)
display(
    Markdown(
        f"The frozen annualized-volatility threshold is **{regime_threshold:.1%}**. "
        "These slices are descriptive; no allocator is reselected from them."
    )
)
regime_comparison

# %% [markdown]
# 对于 $T$ 个日频观测值，且每年有 $P=252$ 个时段，在 i.i.d. 近似下，年化 Sharpe 比率的标准误差为：
#
# $$SE(\hat{SR}_{ann}) \approx \sqrt{\frac{P + \frac{\hat{SR}_{ann}^2}{2}}{T}}.$$
#
# 序列依赖和配置器选择效应需要比这一 IID 尺度检查更强的推断方法。

# %% [markdown]
# <a id="11-relative-performance"></a>
#
# ## 11. 相对表现

# %%
# 计算相对于等权基线的表现。
baseline_cum = results["Equal Weight"]["cumulative_return"]

fig = go.Figure()

for name, result in results.items():
    if name == "Equal Weight":
        continue

    # 对齐序列长度。
    min_len = min(len(result["cumulative_return"]), len(baseline_cum))
    relative = result["cumulative_return"][:min_len] / baseline_cum[:min_len]

    fig.add_trace(
        go.Scatter(
            x=result["dates"][:min_len],
            y=relative,
            mode="lines",
            name=f"{name} / EW",
            line=dict(color=colors[name], width=2),
        )
    )

fig.add_hline(
    y=1.0,
    line_dash="dash",
    line_color=COLORS["neutral"],
    annotation_text="Equal-weight parity",
    annotation_position="bottom right",
)

fig.update_layout(
    title="Each optimized allocator's cumulative return divided by equal weight's",
    xaxis_title="Date",
    yaxis_title="Relative Return",
    height=400,
)
show_plotly_with_alt(
    fig,
    "Three ratio curves against date, each optimized allocation's cumulative return divided by "
    "equal weight's, with a dashed line at parity. Each of the three runs above parity for most "
    "of the holdout, the minimum-variance ratio highest.",
)

# %% [markdown]
# **图表解读**：曲线高于平价线，表示截至该日期该配置的复合收益领先于等权；低于平价线则表示等权领先。但右侧的最终水平只说明了一半：反复穿过平价线的比率曲线，与始终位于平价线同一侧的曲线含义不同。前者的领先很可能被样本中的后续走势逆转；后者的领先则贯穿了整个区间。

# %% [markdown]
# <a id="12-reading-the-comparison-table"></a>
#
# ## 12. 解读比较表
#
# 唯一的选择决策发生在留出期之前。留出期表格用于回答这一冻结选择能否泛化。表中描述性排名第一的方法只用于诊断，不会再反馈到绩效报告或引擎中。

# %%
descriptive_leader = comparison_df.iloc[0]
selected_row = comparison_df.loc[comparison_df["Method"] == selected_method].iloc[0]
equal_row = comparison_df.loc[comparison_df["Method"] == "Equal Weight"].iloc[0]
selected_gap_vs_ew = float(selected_row["Sharpe Ratio"] - equal_row["Sharpe Ratio"])

print(f"Selected before the holdout: {selected_method}")
print(f"  its holdout Sharpe:            {selected_row['Sharpe Ratio']:.3f}")
print(f"  IID standard error:            {selected_row['Sharpe SE (IID)']:.3f}")
print(f"  gap against equal weight:      {selected_gap_vs_ew:+.3f}")
print(f"Highest holdout Sharpe:        {descriptive_leader['Method']}")

# %% [markdown] tags=["results"]
# <a id="what-this-comparison-produced"></a>
#
# ### 本次比较的结果
#
# 四种配置方法、一个信号、一个留出期。四行结果的区别仅在于：同一日期、同一组入选 ETF 之间如何分配资金。因此它们之间的差距只反映配置决策，没有其他因素。
#
# 解读 Sharpe 列时，应结合旁边三项信息。IID 标准误差说明在当前观测数下 Sharpe 估计区间有多宽；区间足够宽，以至于表中大部分差距都落在其中。换手率列说明各配置器需要进行多少交易才能维持权重，但表格未扣除这些交易的成本。`Selected pre-holdout` 标记指出了在这些数值尚未出现之前选出的配置器——这是本 notebook 唯一作出的选择，而且只有该行留出结果不是事后选出的。
#
# 状态切片同样是描述性的。它使用留出期之前冻结的波动率阈值划分留出数据，因此每种配置方法对应的两个 Sharpe 比率描述的是条件表现；不会据此重新选择配置器。

# %%
# 最终描述性留出期表格，仅为便于阅读排序，不用于选择。
final_summary = (
    comparison_df[
        ["Method", "Selected pre-holdout", "Sharpe Ratio", "Annual Return", "Max Drawdown"]
    ]
    .reset_index(drop=True)
    .rename_axis("Rank")
)
final_summary.index = final_summary.index + 1
final_summary.style.format(
    {"Sharpe Ratio": "{:.3f}", "Annual Return": "{:.1%}", "Max Drawdown": "{:.1%}"}
)

# %% [markdown]
# <a id="13-holdout-tear-sheet-for-the-preselected-allocator---ml4t-diagnostic"></a>
#
# ## 13. 为预先选定的配置器生成留出期报告 - `ml4t-diagnostic`
#
# `ml4t-diagnostic` 将上述指标和图表打包成可复用的绩效报告。这里根据截至2021年的数据为选定配置器生成报告，并以 SPY 为基准，使 alpha、beta 和信息比率具有明确含义。
#
# 同一个 `PortfolioTearSheet` 对象支持两种交付方式：
#
# - **内嵌显示**：先显示指标区块，再将每张 Plotly 图作为单元格输出。`tear_sheet.show()` 可一次完成此操作，但它会循环调用 `fig.show()`，发布的 PNG 没有替代文本，屏幕阅读器也无法获取图表信息；逐张显示图表，才能为每张图附上其内容描述。
# - **HTML**：`tear_sheet.save_html(path)` 会将相同内容写入一个可独立打开的文件，便于分享或归档。

# %%
selected_result = results[selected_method]

# 将 SPY 基准与选定配置器的留出期日期索引对齐。
spy_aligned = (
    pd.Series(returns["SPY"].values, index=returns.index)
    .reindex(pd.to_datetime(selected_result["dates"]))
    .dropna()
)
common_dates = pd.Index(selected_result["dates"]).intersection(spy_aligned.index)
selected_returns_aligned = pd.Series(
    selected_result["returns"], index=selected_result["dates"]
).loc[common_dates]
spy_aligned = spy_aligned.loc[common_dates]

selected_analysis = PortfolioAnalysis(
    returns=selected_returns_aligned.to_numpy(),
    benchmark=spy_aligned.to_numpy(),
    dates=common_dates,
    risk_free=0.0,
    periods_per_year=252,
)


def style_diagnostic_figures(figures: dict[str, go.Figure]) -> None:
    """为仪表板图表应用 ML4T 样式，并原地设置易读图例。"""
    diverging = ml4t_diverging()
    legend_figures = {
        "Cumulative Returns",
        "Rolling Sharpe Ratio",
        "Rolling Volatility",
        "Annual Returns",
    }
    for figure_name, diagnostic_figure in figures.items():
        show_legend = figure_name in legend_figures
        bottom_margin = 90 if figure_name == "Rolling Volatility" else 65
        diagnostic_figure.update_layout(
            template="ml4t",
            paper_bgcolor=COLORS["bg_light"],
            plot_bgcolor=COLORS["bg_light"],
            font=dict(color=COLORS["neutral"]),
            margin=dict(l=70, r=180 if show_legend else 90, t=80, b=bottom_margin),
            showlegend=show_legend,
            legend=dict(x=1.01, xanchor="left", y=1.0, yanchor="top"),
        )
        if figure_name == "Rolling Volatility":
            diagnostic_figure.update_xaxes(title_text="Date", automargin=True)
        for trace in diagnostic_figure.data:
            if show_legend:
                trace.update(showlegend=True)
            if trace.type == "heatmap":
                trace.update(
                    colorscale=[
                        [0.0, diverging[0]],
                        [0.5, diverging[1]],
                        [1.0, diverging[2]],
                    ],
                    zmid=0,
                )


selected_tear_sheet = create_portfolio_dashboard(selected_analysis)
style_diagnostic_figures(selected_tear_sheet.figures)

print(f"Holdout tear sheet generated for preselected allocator: {selected_method}")

# %%
DASHBOARD_ALT = {
    "Cumulative Returns": (
        "Cumulative return of the preselected allocator and of the SPY benchmark against date "
        "over the holdout."
    ),
    "Drawdown": (
        "The preselected allocator's underwater curve against date, filled to zero, showing the "
        "percentage below its own running peak, with the deepest point marked."
    ),
    "Rolling Sharpe Ratio": (
        "Two lines of rolling Sharpe ratio against date, over sixty-three and two hundred and "
        "fifty-two sessions, the shorter window swinging more widely than the longer one."
    ),
    "Rolling Volatility": (
        "Three lines of annualized rolling volatility against date, over twenty-one, "
        "sixty-three and two hundred and fifty-two sessions."
    ),
    "Rolling Beta": (
        "Rolling beta of the preselected allocator against SPY, plotted against date and shaded "
        "down to zero, with a dashed reference line at the market's own beta."
    ),
    "Annual Returns": (
        "Bars of the allocator's annual return by calendar year, with the benchmark's annual "
        "return marked as points and a line at zero."
    ),
    "Monthly Returns Heatmap": (
        "Heatmap of monthly return, years down the vertical axis and calendar months across "
        "with a compounded annual column at the right, each cell labelled with its return and "
        "coloured from red for losses to green for gains."
    ),
    "Returns Distribution": (
        "Histogram of the allocator's daily returns with a fitted normal density drawn over it "
        "and vertical reference lines in the left tail."
    ),
    "Top Drawdowns": (
        "Horizontal bars of drawdown depth for the five deepest episodes, one bar per episode, "
        "ordered deepest at the top and annotated with the depth reached."
    ),
}

display(HTML(f"<pre>{selected_tear_sheet.metrics.summary()}</pre>"))
for figure_name, diagnostic_figure in selected_tear_sheet.figures.items():
    show_plotly_with_alt(diagnostic_figure, DASHBOARD_ALT[figure_name])

# %%
# HTML 交付：将相同内容打包为可独立打开的文件。
output_dir = get_output_dir(17, "allocator_comparison")
output_dir.mkdir(parents=True, exist_ok=True)
selected_html_path = (
    output_dir
    / f"allocator_comparison_{selected_method.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')}_tear_sheet.html"
)
selected_tear_sheet.save_html(selected_html_path, include_plotlyjs="cdn")
print(f"Holdout tear sheet saved under the ML4T output directory: {selected_html_path.name}")
print(f"  Figures embedded: {list(selected_tear_sheet.figures.keys())}")

# %% [markdown]
# <a id="14-execution-aware-holdout-replay-with-ml4t-backtest"></a>
#
# ## 14. 使用 ml4t-backtest 重放考虑执行过程的留出期
#
# 权重向量化毛收益比较用于隔离配置效果。此处将留出期之前选出的配置器应用于规范 OHLCV 实际价格柱，并采用 NEXT_BAR 执行方式，计入佣金和滑点。不会根据留出期描述性排名更改所选方法。
#
# 该重放用于诊断执行过程，并不声称四种毛收益排名在扣除成本后仍然成立。

# %% [markdown]
# <a id="strategy-wrapper-for-ml4t-backtest"></a>
#
# ### ml4t-backtest 策略封装器
#
# 此类会将预先选定的配置器适配到引擎 API。


# %%
def compute_target_weights(
    date_signals: pd.DataFrame,
    available_returns: pd.DataFrame,
    allocation_fn: Callable,
    allocation_name: str,
    allocation_window: int,
) -> dict[str, float]:
    """为一个再平衡日期构建多头/空头目标权重。"""
    target_weights: dict[str, float] = {}
    long_stocks = date_signals[date_signals["ml_signal"] > 0]["symbol"].tolist()
    short_stocks = date_signals[date_signals["ml_signal"] < 0]["symbol"].tolist()

    if long_stocks:
        if allocation_name == "Equal Weight":
            long_weights = equal_weight_allocation(long_stocks, len(long_stocks))
        else:
            long_weights = allocation_fn(available_returns, long_stocks, allocation_window)
        target_weights.update(long_weights)

    if short_stocks:
        if allocation_name == "Equal Weight":
            short_weights = equal_weight_allocation(short_stocks, len(short_stocks))
        else:
            short_weights = allocation_fn(available_returns, short_stocks, allocation_window)
        target_weights.update({k: -v for k, v in short_weights.items()})
    return target_weights


# %% [markdown]
# <a id="engine-strategy-class"></a>
#
# #### 引擎策略类


# %%
class AllocatorComparisonStrategy(Strategy):
    """通过 ml4t-backtest 执行比较用的配置。"""

    def __init__(
        self,
        assets,
        signals_df,
        allocation_fn,
        allocation_name,
        returns_df,
        allocation_window,
    ):
        self.signals_df = signals_df
        self.allocation_fn = allocation_fn
        self.allocation_name = allocation_name
        self.returns_df = returns_df
        self.allocation_window = allocation_window
        self.signal_dates = set(signals_df["timestamp"].unique())
        self.executor = TargetWeightExecutor(
            config=RebalanceConfig(
                min_trade_value=100.0,
                min_weight_change=0.01,
                allow_fractional=False,
                allow_short=True,
            )
        )

    def on_data(self, timestamp, data, context, broker):
        current_date = timestamp.date() if hasattr(timestamp, "timestamp") else timestamp
        if current_date not in self.signal_dates:
            return
        date_signals = self.signals_df[self.signals_df["timestamp"] == current_date]
        if date_signals.empty:
            return
        target_weights = compute_target_weights(
            date_signals,
            self.returns_df.loc[:current_date],
            self.allocation_fn,
            self.allocation_name,
            self.allocation_window,
        )
        if not target_weights:
            return
        orders = self.executor.execute(target_weights, data, broker)
        if orders:
            print(f"[{current_date}] {self.allocation_name}: {len(orders)} orders")


# %%
# 为 ml4t-backtest 准备规范 OHLCV 数据。
first_engine_signal = pd.Timestamp(holdout_signals["timestamp"].min()).date()
prices_long = (
    etf_bars.filter(
        (pl.col("symbol").is_in(loaded_symbols))
        & (pl.col("timestamp") >= pl.lit(first_engine_signal))
    )
    .with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
    .sort(["timestamp", "symbol"])
)
vector_terminal_date = pd.Timestamp(returns.index.max()).date()
engine_terminal_date = pd.Timestamp(prices_long["timestamp"].max()).date()
if engine_terminal_date != vector_terminal_date:
    raise ValueError(
        f"Matched-horizon check failed: vector={vector_terminal_date}, engine={engine_terminal_date}"
    )
if sorted(prices_long["symbol"].unique().to_list()) != sorted(loaded_symbols):
    raise ValueError("Matched-universe check failed between vector and engine paths")
print(
    "Matched horizon and universe: "
    f"final_signal={pd.Timestamp(holdout_signals['timestamp'].max()).date()}, "
    f"terminal={vector_terminal_date}, assets={len(loaded_symbols)}"
)

bar_integrity = prices_long.select(
    (pl.col("open") == pl.col("close")).all().alias("all_open_equals_close"),
    (pl.col("high") == pl.col("close")).all().alias("all_high_equals_close"),
    (pl.col("low") == pl.col("close")).all().alias("all_low_equals_close"),
    pl.col("volume").n_unique().alias("unique_volume_values"),
).row(0, named=True)
if (
    bar_integrity["all_open_equals_close"]
    or bar_integrity["all_high_equals_close"]
    or bar_integrity["all_low_equals_close"]
    or bar_integrity["unique_volume_values"] <= 1
):
    raise ValueError(f"Engine feed failed canonical OHLCV integrity checks: {bar_integrity}")
print(f"Canonical OHLCV integrity: {bar_integrity}")

# %%
# 创建 DataFeed。
feed = DataFeed(prices_df=prices_long)

# 使用在留出期之前冻结的配置器运行考虑执行过程的回测。
selected_fn = allocation_methods[selected_method]

print(f"\nRunning preselected {selected_method} through ml4t-backtest...")

# %%
# 将信号日期转换为正确格式。
signals_with_dates = holdout_signals.copy()
signals_with_dates["timestamp"] = signals_with_dates["timestamp"].apply(
    lambda x: pd.Timestamp(x).date()
)

strategy = AllocatorComparisonStrategy(
    assets=loaded_symbols,
    signals_df=signals_with_dates,
    allocation_fn=selected_fn,
    allocation_name=selected_method,
    returns_df=returns,
    allocation_window=ALLOCATION_WINDOW,
)

engine = Engine(
    feed=feed,
    strategy=strategy,
    config=BacktestConfig(
        initial_cash=100_000,
        execution_mode=ExecutionMode.NEXT_BAR,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=COMMISSION_RATE,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=SLIPPAGE_RATE,
        allow_short_selling=True,
    ),
)

ml4t_results = engine.run()

# %%
print(f"Execution-aware holdout replay of {selected_method}:")
print(f"Final Value:     ${ml4t_results['final_value']:,.2f}")
print(f"Total Return:    {ml4t_results['total_return_pct']:.2f}%")
print(f"Sharpe Ratio:    {ml4t_results['sharpe']:.3f}")
print(f"Max Drawdown:    {ml4t_results['max_drawdown_pct']:.2f}%")
print(f"Order Fills:     {len(ml4t_results['fills'])}")
print(f"Round-Trips:     {ml4t_results['num_trades']}")
print(f"Total Commission: ${ml4t_results['total_commission']:,.2f}")
print(f"Total Slippage:   ${ml4t_results['total_slippage']:,.2f}")

# 与基于权重的模拟进行比较。
weight_result = results[selected_method]
print("\nComparison with Weight-Based Simulation:")
weight_total_return = float(weight_result["metrics"].get("total_return", 0.0))
print(f"  Weight-Based Return: {weight_total_return * 100:.2f}%")
print(f"  ml4t-backtest Return: {ml4t_results['total_return_pct']:.2f}%")
print(f"  Difference: {ml4t_results['total_return_pct'] - weight_total_return * 100:.2f}%")
print(
    "\nThe execution replay reports the combined effect of its configured costs and fill schedule;"
)
print("this notebook does not attribute the return difference to individual mechanisms.")

# %% [markdown]
# **发现**：执行重放是对预先选定配置器的诊断。由于引擎将配置成本和成交计划共同应用，本 notebook 不会声称单独归因于佣金、滑点或成交时序，也不会对所有配置方法按计入执行成本后的表现进行排名。

# %% [markdown]
# <a id="when-to-use-each-approach"></a>
#
# ### 各方法的适用场景
#
# | 方法 | 适用场景 |
# |----------|----------|
# | **基于权重的模拟** | 方法选择、快速比较、隔离配置效果 |
# | **ml4t-backtest** | 执行成本建模、成交诊断、策略验证 |
#
# 对于受控比较，适合使用基于权重的模拟，原因如下：
# - 所有方法采用相同的执行假设。
# - 比较的目标是隔离配置方法的影响。
# - 比较多种方法时，运行速度更快。
#
# 对于考虑执行过程的验证，应使用 ml4t-backtest，原因如下：
# - 基于实际 OHLCV 价格柱建模执行过程。
# - 评估佣金和滑点的影响。
# - 跟踪持仓并管理风险。
# - 为接入实盘系统提供路径。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **同一信号采用四种配置方式，会产生四种结果。** 选股决定持有什么，配置决定每种资产持有多少；后者并非细枝末节，这四行之间的差距完全来自配置方式。
# 2. **估计协方差的配置方法也要承担估计误差。** 最小方差和 HRP 都使用二阶矩；等权和逆波动率很少或完全不使用它。估计带来的收益能否弥补误差，取决于投资范围的宽度和样本，因此这里的排序只反映本次运行结果，并不代表方法优劣的普遍排名。
# 3. **在评估窗口开始前只做一次选择。** 留出期之前的数据用于作出选择，留出期则展示该选择之后的表现。若查看留出期表格后再挑选最高一行，就等于把留出期变成第二个选择窗口，之后也就没有数据可以检验这一选择。
# 4. **表中的标准误差描述单个估计的精度，不代表方法间差异。** 它说明在当前观测数下，各配置器自身 Sharpe 比率的估计精度，但不能说明两个配置器是否不同。差值的不确定性为 $\text{Var}(S_1) + \text{Var}(S_2) - 2\,\text{Cov}(S_1, S_2)$。这四种配置器根据同一信号，在相同日期持有相同资产，因此协方差项不为零，不能仅从两个 Sharpe 水平读出差值的不确定性。要测量差值，可采用配对区块自助法：对日期区块进行重采样，在同一组重采样日期上重新计算两个 Sharpe 比率，再查看差值的分布。应按区块而非单日重采样，因为日收益存在序列依赖，表中的 IID 公式未考虑这种依赖。
# 5. **毛收益表隐藏了配置器成本中的换手部分。** 如果某方法的 Sharpe 更高，但交易量是另一方法的两倍，在交易成本尚未计入之前，不能据此认定它更好；第18章将计入交易成本。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 只有一个投资范围、一个信号、一个选择区间和一个留出期。若划分日期不同，信号将重新拟合，所选配置器也可能随之改变。
# - 四种方法的比较表未扣除佣金和滑点。只有预先选定的配置器会通过执行引擎重放，且重放同时应用成本和下一根价格柱成交，因此无法将两者分开。
# - 投资范围是当前存在的基金固定名单，并被回溯应用于整个样本。
#
# **下一步**：[`11_dl_portfolio_allocation`](11_dl_portfolio_allocation.ipynb) 将用一个直接从收益序列中学习权重的网络替代当前配置规则。
