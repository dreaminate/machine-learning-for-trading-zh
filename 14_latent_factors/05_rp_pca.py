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
# <a id="risk-premium-pca-pricing-information-in-latent-factors"></a>
#
# # 风险溢价 PCA：潜在因子中的定价信息
#
# **Docker 镜像**：`ml4t`
#
# **第 14 章：潜在因子模型**
#
# 主成分分析倾向于选择收益方差较大的方向。风险溢价 PCA（RP-PCA；Lettau 和 Pelger，2020）还会奖励能够解释平均收益横截面的方向：
#
# $$M_\kappa=\Sigma+\kappa\,\bar r\bar r^{\top}.$$
#
# $M_\kappa$ 的前几个特征向量定义静态因子投资组合。当 $\kappa=0$ 时，该估计器就是普通协方差 PCA。正的 $\kappa$ 值会使阶段 1 偏向已定价的方向，即使这些方向的方差可能不大。
#
# **学习目标**
#
# - 根据修正后的协方差矩阵实现 RP-PCA；
# - 将训练均值拟合与评估协方差重构区分开；
# - 不依赖任意的因子符号来比较载荷空间；以及
# - 通过 walk-forward 更新生成一步后的因子和资产预测。
#
# **评估约定**：载荷映射在时间切分之前拟合。每个评估决策时点上，当前收益率及其投影因子都已可观测；之后才预测下一个因子溢价。该评估窗口仅用于教学演示：它既不是最终测量时完全未触碰的留出集，也不用于模型选择。预先指定的预测模型使用 $\kappa=10$。
#
# **股票范围限制**：数据来源是经过筛选的当前 ETF 集合，因此该面板适合说明方法，但不能用于提出无生存偏差的历史策略结论。股票是否纳入仅根据训练窗口确定，缺失收益率不会插补。
#
# **预备条件**：[`01_pca_equity_sectors`](01_pca_equity_sectors.ipynb) 和
# [`04_ipca`](04_ipca.ipynb)。
#
# **书中对应内容**：第 14.5 节“使用高级模型连接经济学与统计学”。
#
# **下一步**：[`06_conditional_autoencoder`](06_conditional_autoencoder.ipynb) 将使用神经网络替代静态线性载荷映射。

# %% [markdown]
# <a id="1-setup"></a>
#
# ## 1. 设置

# %%
"""估计 RP-PCA 因子，并评估时序对齐正确的 walk-forward 预测。"""

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.metrics import cross_sectional_ic_series
from ml4t.diagnostic.metrics.uncertainty import compute_ic_uncertainty
from scipy.linalg import eigh

from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import (
    COLORS,
    FIGSIZE,
    add_message_title,
    ml4t_palette,
    show_with_alt,
    zero_line,
)

# %% tags=["parameters"]
N_FACTORS = 5
KAPPAS = [0.0, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0]
FOCUS_KAPPA = 10.0
TRAIN_FRAC = 0.7
START_DATE = "2006-01-01"
END_DATE = "2024-12-31"
MAX_SYMBOLS = 0
EWMA_HALF_LIFE = 60
N_BOOTSTRAP = 2_000
SEED = 42

set_global_seeds(SEED)

# %% [markdown]
# <a id="2-build-a-balanced-training-defined-panel"></a>
#
# ## 2. 构造均衡且由训练数据定义的面板
#
# 在透视转换前先计算收益率，避免把缺失价格当作零收益。初始宽面板会保留 null，以便纳入筛选时区分真实零收益和资产上市前的观测。

# %%
etf_data = load_etfs(start_date=START_DATE, end_date=END_DATE)
etf_returns = (
    etf_data.sort(["symbol", "timestamp"])
    .with_columns(pl.col("close").pct_change().over("symbol").alias("return"))
    .drop_nulls(subset=["return"])
)
return_wide = etf_returns.pivot(
    on="symbol",
    index="timestamp",
    values="return",
).sort("timestamp")

# %% [markdown]
# 只有在每个训练日期上都有观测收益的标的才符合纳入条件。该规则在评估前固定。筛选后得到的 59 只 ETF 也恰好具有完整的评估期历史数据；我们会验证这一点，而非预先假定。


# %%
def training_complete_symbols(
    wide_returns: pl.DataFrame,
    train_end: int,
    max_symbols: int = 0,
) -> list[str]:
    """筛选训练历史完整且按字母顺序稳定排列的标的。"""
    candidates = [column for column in wide_returns.columns if column != "timestamp"]
    null_counts = wide_returns[:train_end].select(candidates).null_count().row(0, named=True)
    eligible = sorted(symbol for symbol, count in null_counts.items() if count == 0)
    return eligible[:max_symbols] if max_symbols > 0 else eligible


# %%
panel_size = return_wide.height
split_index = int(panel_size * TRAIN_FRAC)
symbols = training_complete_symbols(return_wide, split_index, MAX_SYMBOLS)
balanced = return_wide.select(["timestamp", *symbols])
evaluation_nulls = balanced[split_index:].select(symbols).null_count().sum_horizontal().item()
if evaluation_nulls:
    raise ValueError(f"Evaluation panel contains {evaluation_nulls} missing returns")

dates = balanced["timestamp"].to_numpy()
returns = balanced.select(symbols).to_numpy().astype(np.float64)
train_returns = returns[:split_index]
decision_returns = returns[split_index:-1]
target_returns = returns[split_index + 1 :]
decision_timestamps = dates[split_index:-1]

print(
    f"Balanced panel: {len(returns):,} dates, {len(symbols)} ETFs, "
    f"train={len(train_returns):,}, walk-forward decisions={len(target_returns):,}, "
    f"missing evaluation returns={evaluation_nulls}"
)
print(f"Date range: {dates[0]} to {dates[-1]}")

# %% [markdown]
# 一日目标的对齐方式是明确的：每个决策时点的当前收益率都会加入阶段 2 历史，下一行则是评估目标。因此，当前行构成阶段 1 拟合与第一个预测目标之间的一个周期间隔。

# %%
assert len(decision_returns) == len(target_returns) == len(decision_timestamps)
assert np.isfinite(returns).all()

# %% [markdown]
# <a id="3-stage-1-fit-rp-pca"></a>
#
# ## 3. 阶段 1：拟合 RP-PCA
#
# 协方差和均值向量仅根据训练窗口估计。我们以确定性方式固定特征向量的符号，因为符号变化以及相同特征值对应子空间内的旋转都不会改变拟合子空间。


# %%
def fit_rppca(
    training_returns: np.ndarray,
    n_factors: int,
    kappa: float,
) -> dict[str, np.ndarray | float]:
    """根据中心化协方差矩阵加权均值向量的外积拟合 RP-PCA。"""
    mean_returns = training_returns.mean(axis=0)
    covariance = np.cov(training_returns, rowvar=False)
    pricing_matrix = covariance + kappa * np.outer(mean_returns, mean_returns)
    eigenvalues, eigenvectors = eigh(pricing_matrix)
    order = np.argsort(eigenvalues)[::-1]
    loadings = eigenvectors[:, order[:n_factors]]
    anchors = np.argmax(np.abs(loadings), axis=0)
    signs = np.sign(loadings[anchors, np.arange(n_factors)])
    signs[signs == 0] = 1
    loadings *= signs
    factors = training_returns @ loadings
    factor_sharpes = factors.mean(axis=0) / factors.std(axis=0, ddof=1) * np.sqrt(252)
    return {
        "kappa": kappa,
        "mean_returns": mean_returns,
        "loadings": loadings,
        "factors": factors,
        "eigenvalues": eigenvalues[order],
        "factor_sharpes": factor_sharpes,
    }


# %% [markdown]
# 定价拟合度衡量载荷子空间对训练均值向量的覆盖程度。重构占比则衡量相对于零收益重构，同一子空间在原始评估收益率中保留了多少能量。


# %%
def projection_share(values: np.ndarray, loadings: np.ndarray) -> float:
    """返回投影保留的平方幅度占比。"""
    projected = values @ loadings @ loadings.T
    denominator = np.mean(values**2)
    return 1.0 - float(np.mean((values - projected) ** 2)) / denominator


# %%
def loading_space_distance(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    """返回最小主角余弦值和投影矩阵的 Frobenius 距离。"""
    principal_cosines = np.linalg.svd(reference.T @ candidate, compute_uv=False)
    reference_projection = reference @ reference.T
    candidate_projection = candidate @ candidate.T
    distance = np.linalg.norm(reference_projection - candidate_projection, ord="fro")
    return float(principal_cosines.min()), float(distance)


# %%
stage1_models = {kappa: fit_rppca(train_returns, N_FACTORS, kappa) for kappa in KAPPAS}
pca_loadings = stage1_models[0.0]["loadings"]
stage1_results = []
for kappa, model in stage1_models.items():
    pricing_share = projection_share(model["mean_returns"][None, :], model["loadings"])
    reconstruction_share = projection_share(returns[split_index:], model["loadings"])
    minimum_cosine, projector_distance = loading_space_distance(
        pca_loadings,
        model["loadings"],
    )
    average_sharpe = float(np.mean(np.abs(model["factor_sharpes"])))
    stage1_results.append(
        {
            "kappa": kappa,
            "pricing_share": pricing_share,
            "reconstruction_share": reconstruction_share,
            "minimum_cosine": minimum_cosine,
            "projector_distance": projector_distance,
            "average_abs_sharpe": average_sharpe,
        }
    )
    print(
        f"kappa={kappa:>5g}: train mean fit={pricing_share:.3f}, "
        f"evaluation reconstruction={reconstruction_share:.3f}, "
        f"min cosine={minimum_cosine:.3f}, avg |SR|={average_sharpe:.3f}"
    )

# %% [markdown]
# 三个面板直接展示了预期的权衡。增大 $\kappa$ 只有在载荷空间偏离方差主导的 PCA 空间时，才能提高对训练均值的表示能力；这可能会牺牲评估期的重构效果。

# %%
kappa_labels = [f"{result['kappa']:g}" for result in stage1_results]
pricing_shares = [result["pricing_share"] for result in stage1_results]
reconstruction_shares = [result["reconstruction_share"] for result in stage1_results]
projector_distances = [result["projector_distance"] for result in stage1_results]
positions = np.arange(len(KAPPAS))

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].plot(positions, pricing_shares, marker="o", color=COLORS["blue"])
axes[0].set_ylabel("Training mean fit")
add_message_title(axes[0], "Training mean fit against pricing weight")
axes[1].plot(positions, reconstruction_shares, marker="o", color=COLORS["amber"])
axes[1].set_ylabel("Evaluation reconstruction share")
axes[1].set_xlabel("Pricing weight kappa")
axes[1].set_xticks(positions, kappa_labels)
add_message_title(axes[1], "Evaluation reconstruction share against pricing weight")
show_with_alt(
    fig,
    "Two stacked panels sharing a horizontal axis of pricing weight kappa, drawn at "
    "equal spacing rather than to scale. The upper plots how well the fitted factors "
    "represent the training mean; the lower plots the share of raw evaluation return "
    "energy they reconstruct, uncentered so the mean component counts. Both vertical "
    "axes are auto-scaled to their own data, so the lower panel magnifies a range of "
    "well under one percentage point.",
)
print(
    f"Evaluation reconstruction share ranges {min(reconstruction_shares):.4f} to "
    f"{max(reconstruction_shares):.4f} across the kappa grid; training mean fit ranges "
    f"{min(pricing_shares):.4f} to {max(pricing_shares):.4f}"
)

fig, ax = plt.subplots(figsize=FIGSIZE["single"], constrained_layout=True)
ax.plot(positions, projector_distances, marker="o", color=COLORS["copper"])
ax.set_ylabel("Projector distance")
ax.set_xlabel("Pricing weight kappa")
ax.set_xticks(positions, kappa_labels)
add_message_title(ax, "Projector distance from the unweighted loading space")
show_with_alt(
    fig,
    "A marked line of projector distance against pricing weight kappa, with kappa at "
    "equal spacing rather than to scale. The distance measures how far the fitted "
    "loading subspace has rotated away from the one fitted at kappa of zero.",
)

# %% [markdown]
# <a id="4-stage-2-update-before-forecasting"></a>
#
# ## 4. 阶段 2：预测前先更新
#
# RP-PCA 提供固定的载荷映射和训练期因子历史。在每个评估决策时点，将当前观测收益率投影为最新已实现因子；阶段 2 将其加入历史，再预测下一个因子。任何预测器都不会生成未经逐步更新的多步预测路径。


# %%
def expanding_mean_forecast(history: np.ndarray) -> np.ndarray:
    """使用不断扩展的历史均值预测下一个因子向量。"""
    return history.mean(axis=0)


# %%
def ar1_forecast(history: np.ndarray) -> np.ndarray:
    """为每个因子分别重新拟合 AR(1)，并根据当前实现值进行预测。"""
    forecasts = np.empty(history.shape[1])
    for factor in range(history.shape[1]):
        design = np.column_stack([np.ones(len(history) - 1), history[:-1, factor]])
        coefficients = np.linalg.lstsq(design, history[1:, factor], rcond=None)[0]
        forecasts[factor] = coefficients[0] + coefficients[1] * history[-1, factor]
    return forecasts


# %%
def ewma_forecast(
    history: np.ndarray,
    half_life: int = EWMA_HALF_LIFE,
) -> np.ndarray:
    """使用可用因子的指数加权均值进行预测。"""
    ages = np.arange(len(history) - 1, -1, -1)
    weights = np.exp(-np.log(2) * ages / half_life)
    weights /= weights.sum()
    return weights @ history


# %%
def walk_forward_factor_forecasts(
    training_history: np.ndarray,
    current_factors: np.ndarray,
) -> dict[str, np.ndarray]:
    """追加每个已观测的当前因子，再预测下一个因子。"""
    forecasters = {
        "Expanding mean": expanding_mean_forecast,
        "AR(1)": ar1_forecast,
        "EWMA": ewma_forecast,
    }
    forecasts = {name: np.empty_like(current_factors) for name in forecasters}
    history = training_history.copy()
    for step, current_factor in enumerate(current_factors):
        history = np.vstack([history, current_factor])
        for name, forecaster in forecasters.items():
            forecasts[name][step] = forecaster(history)
    return forecasts


# %%
focus_model = stage1_models[FOCUS_KAPPA]
current_factors = decision_returns @ focus_model["loadings"]
factor_forecasts = walk_forward_factor_forecasts(
    focus_model["factors"],
    current_factors,
)
for name, values in factor_forecasts.items():
    print(f"{name}: shape={values.shape}, first forecast={np.round(values[0], 6).tolist()}")

# %% [markdown]
# <a id="5-stage-3-map-and-evaluate-next-day-returns"></a>
#
# ## 5. 阶段 3：映射并评估下一日收益率
#
# 静态载荷将每个因子溢价预测映射回 59 只 ETF 的收益率预测。
# MSE 以零收益预测为基准；秩 IC 则在每个决策时点的横截面内计算，并对时间取平均。Newey-West 推断允许日 IC 序列存在序列相关性。


# %%
def map_asset_forecasts(factor_predictions: np.ndarray, loadings: np.ndarray) -> np.ndarray:
    """通过固定载荷矩阵将因子溢价预测映射为资产预测。"""
    return factor_predictions @ loadings.T


# %%
def as_long_panel(
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    timestamps: np.ndarray,
) -> pl.DataFrame:
    """构造用于横截面指标的标准决策时点面板。"""
    n_periods, n_assets = predictions.shape
    return pl.DataFrame(
        {
            "timestamp": np.repeat(timestamps, n_assets),
            "symbol": np.tile(symbols, n_periods),
            "prediction": predictions.ravel(),
            "forward_return": realized_returns.ravel(),
        }
    )


# %%
def evaluate_forecast(
    name: str,
    predictions: np.ndarray,
    realized_returns: np.ndarray,
    timestamps: np.ndarray,
    seed: int,
) -> dict[str, float | str]:
    """计算相对于零预测基准的 MSE，以及逐时秩 IC 的 HAC 不确定性。"""
    panel = as_long_panel(predictions, realized_returns, timestamps)
    ic_frame = cross_sectional_ic_series(
        panel,
        panel,
        pred_col="prediction",
        ret_col="forward_return",
        date_col="timestamp",
        entity_col="symbol",
    )
    uncertainty = compute_ic_uncertainty(
        ic_frame,
        horizon=1,
        n_boot=N_BOOTSTRAP,
        seed=seed,
    )
    model_mse = float(np.mean((realized_returns - predictions) ** 2))
    zero_mse = float(np.mean(realized_returns**2))
    return {
        "name": name,
        "mse_ratio": model_mse / zero_mse,
        "r2_zero": 1.0 - model_mse / zero_mse,
        "mean_ic": uncertainty["mean_ic"],
        "ci_low": uncertainty["ci_hac_lower"],
        "ci_high": uncertainty["ci_hac_upper"],
        "p_hac": uncertainty["p_hac"],
    }


# %%
forecast_results = []
asset_forecasts = {}
for index, (name, factor_prediction) in enumerate(factor_forecasts.items()):
    predictions = map_asset_forecasts(factor_prediction, focus_model["loadings"])
    asset_forecasts[name] = predictions
    result = evaluate_forecast(
        name,
        predictions,
        target_returns,
        decision_timestamps,
        SEED + index,
    )
    forecast_results.append(result)
    print(
        f"{name}: MSE ratio={result['mse_ratio']:.5f}, "
        f"IC={result['mean_ic']:.4f} "
        f"[{result['ci_low']:.4f}, {result['ci_high']:.4f}], "
        f"HAC p={result['p_hac']:.3f}"
    )

# %% [markdown]
# 每个区间都围绕单个预测器的平均 IC，说明该均值是否可与零区分，但不能说明两个预测器之间的差距：三个 IC 序列使用相同评估日期和收益率，因此差值的不确定性取决于两个序列的协方差，需要根据配对的日度差值计算，而此处并未计算。此外，IC 即使在统计上显著非零，其平方误差预测在日频期限下仍可能在经济意义上与零预测无异。

# %%
names = [result["name"] for result in forecast_results]
mse_ratios = np.array([result["mse_ratio"] for result in forecast_results])
mean_ics = np.array([result["mean_ic"] for result in forecast_results])
ci_low = np.array([result["ci_low"] for result in forecast_results])
ci_high = np.array([result["ci_high"] for result in forecast_results])
colors = ml4t_palette(len(names), categorical=True)

fig, axes = plt.subplots(2, 1, figsize=FIGSIZE["dual_v"], sharex=True, constrained_layout=True)
axes[0].scatter(names, mse_ratios, color=colors, s=55)
zero_line(axes[0], at=1.0)
axes[0].set_ylabel("MSE ratio vs zero")
axes[0].set_ylim(min(mse_ratios.min() - 0.004, 0.98), max(mse_ratios.max() + 0.004, 1.01))
add_message_title(axes[0], "Test MSE relative to the zero-return forecast")
errors = np.vstack([mean_ics - ci_low, ci_high - mean_ics])
axes[1].errorbar(names, mean_ics, yerr=errors, fmt="o", color=COLORS["blue"], capsize=4)
zero_line(axes[1])
axes[1].set_ylabel("Mean rank IC")
axes[1].set_xlabel("Walk-forward Stage 2 forecaster")
add_message_title(axes[1], "Mean rank IC with its HAC interval")
show_with_alt(
    fig,
    "Two stacked panels sharing a horizontal axis of Stage 2 forecaster. The upper "
    "marks each forecaster's test MSE as a ratio to the zero-return forecast, against a "
    "dashed line at one, on an axis spanning a few percentage points around that line. "
    "The lower plots each forecaster's mean rank IC as a point with a HAC interval, "
    "against a dashed line at zero.",
)

# %% [markdown]
# <a id="6-takeaways"></a>
#
# ## 6. 要点总结
#
# 1. **RP-PCA 改变了阶段 1。** 它将 PCA 载荷空间转向训练均值向量，同时不改变预测和映射接口。
# 2. **定价拟合与协方差拟合是不同目标。** 此处训练均值拟合随 $\kappa$ 增大而改善，而评估期重构效果基本不变；扫描过程不会根据评估结果选择权重。
# 3. **缺失不等于零。** 仅纳入训练历史完整的 59 只 ETF，可去除数千个上市前的伪零值。
# 4. **Walk-forward 时序只使用当前信息一次。** 每个已观测因子都会先更新历史，再预测下一日的溢价。
# 5. **图表说明哪些预测器的结果高于零，并未说明哪个最好。** MSE 面板的坐标轴在基准上下各延伸数个百分点，因此可见差距实际很小。IC 面板中的各个区间分别检验该预测器的平均 IC 是否可与零区分；根据这些区间给预测器排名正是该面板容易诱发的误读。要比较两个预测器，需要计算其配对日差值的区间；单独的区间是否重叠也无法定论。无论本次运行结果如何，经过筛选的股票范围都无法支持无生存偏差的策略结论。
