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
# # 将市场状态作为特征
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍**状态即特征**方法：将市场状态概率作为机器学习模型的输入，而不是
# 根据识别出的状态在多个专用模型之间切换。
#
# **学习目标**：
# - 将市场状态概率实现为机器学习特征，并与硬切换方法比较
# - 比较状态即特征与 Mixture of Experts 方法
# - 评估状态感知模型与基准模型的表现
# - 处理状态转换期内特征不稳定的问题
#
# **教材对应章节**：第 9 章第 9.5 节（市场状态特征）
#
# **前置内容**：`11_hmm_regimes` 中的 HMM 状态识别，以及
# `12_wasserstein_regimes` 中基于分布的状态聚类。
#
# ### 范围说明：方法演示，不是无前视偏差的生产实现
#
# 本 notebook 先在**全样本**上拟合 HMM，再通过 `TimeSeriesSplit` 评估下游回归模型。
# 因此，作为特征使用的状态概率会把未来折的信息带入训练集，使下游 CV 指标存在向上
# 偏差。本节只用于**方法演示**：展示如何把状态概率接入回归模型，并与 Mixture of
# Experts 比较。报告的 RMSE 与 R² 用于说明*实现机制*，不代表无前视偏差的样本外表现。
#
# 第 16 章及之后的 `case_studies/` 案例会演示无前视偏差的状态特征：在每个滚动前推
# 折内重新拟合 HMM，并且只为测试期计算滤波概率。届时，状态特征会按时点一致性要求
# 进入各案例的特征流水线。下方 HMM 拟合单元会再次说明这一限制。

# %%
"""将市场状态作为特征：用状态概率构造状态感知预测的机器学习输入。"""

import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from hmmlearn.hmm import GaussianHMM
from IPython.display import display
from ml4t.engineer.features.ml import regime_conditional_features, rolling_entropy
from ml4t.engineer.features.regime import (
    choppiness_index,
    hurst_exponent,
    market_regime_classifier,
)
from ml4t.engineer.features.volatility import (
    garch_forecast,
    realized_volatility,
    volatility_regime_probability,
)
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2005-01-01"
END_DATE = "2024-06-30"
N_SPLITS = 5
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# ## 加载数据并构造特征

# %%
# 从 ETF 标的池加载 SPY
etfs = load_etfs(symbols=["SPY"])
spy = etfs.select(["timestamp", "close"]).rename({"close": "SP500"}).sort("timestamp")

# 从 FRED 宏观数据加载 VIX
macro = load_macro()
vix = macro.select(["timestamp", "vixcls"]).rename({"vixcls": "VIXCLS"}).sort("timestamp")

# 合并 SPY 与 VIX
data = spy.join(vix, on="timestamp", how="inner").drop_nulls().sort("timestamp")

# 按日期范围过滤
data = data.filter(
    (pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    & (pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)

# 转换为 pandas 前，先在 Polars 中完成特征工程
data = (
    data.with_columns(
        returns=pl.col("SP500").log().diff() * 100,
    )
    .with_columns(
        volatility=pl.col("returns").rolling_std(window_size=21) * np.sqrt(252),
        momentum_21=pl.col("returns").rolling_sum(window_size=21),
        momentum_63=pl.col("returns").rolling_sum(window_size=63),
        vix_ma=pl.col("VIXCLS").rolling_mean(window_size=21),
    )
    .with_columns(
        vix_zscore=(pl.col("VIXCLS") - pl.col("vix_ma"))
        / pl.col("VIXCLS").rolling_std(window_size=63),
    )
    .drop_nulls()
)

# 转换为 pandas，供 sklearn 与 hmmlearn 使用
# 注意：sklearn 与 hmmlearn 要求输入为 NumPy/pandas 数据
df = data.to_pandas().set_index("timestamp")
df.index = pd.DatetimeIndex(df.index)

# 目标值：未来 5 日收益率；pandas 的 shift(-5) 用于构造前瞻标签
df["target"] = df["returns"].shift(-5).rolling(5).sum()
df = df.dropna()

print(f"Data: {len(df)} observations from {df.index.min()} to {df.index.max()}")

# %% [markdown]
# ## 使用 HMM 识别市场状态
#
# 为使本节能够独立运行，这里重新拟合一个简单的两状态 HMM。初始化、模型选择与标签
# 切换的完整讨论见 `11_hmm_regimes`。
#
# **关键要求**：特征使用只依赖前向算法的**滤波概率**。平滑概率会使用未来数据，
# 从而向下游机器学习模型引入前视偏差。


# %%
def compute_filtered_probs(model: GaussianHMM, X: np.ndarray) -> np.ndarray:
    """计算滤波概率 P(state_t | obs_{1:t})。

    内部先运行前向算法，再进行归一化。
    注意：这里使用 hmmlearn 的私有 API `_compute_log_likelihood`。
    """
    framelogprob = model._compute_log_likelihood(X)
    n_samples = X.shape[0]
    n_components = model.n_components

    log_startprob = np.log(model.startprob_ + 1e-300)
    log_transmat = np.log(model.transmat_ + 1e-300)

    fwdlattice = np.zeros((n_samples, n_components))
    fwdlattice[0] = log_startprob + framelogprob[0]

    for t in range(1, n_samples):
        for j in range(n_components):
            fwdlattice[t, j] = framelogprob[t, j] + np.logaddexp.reduce(
                fwdlattice[t - 1] + log_transmat[:, j]
            )

    log_normalizer = np.logaddexp.reduce(fwdlattice, axis=1, keepdims=True)
    return np.exp(fwdlattice - log_normalizer)


# %%
# 准备 HMM 输入数据
X_hmm = df[["returns", "volatility"]].values

# 拟合两状态 HMM
n_states = 2
hmm_model = GaussianHMM(
    n_components=n_states,
    covariance_type="full",
    n_iter=100,
    random_state=42,
)
hmm_model.fit(X_hmm)

# 使用满足因果性的滤波概率生成状态预测
df["regime"] = hmm_model.predict(X_hmm)
regime_probs = compute_filtered_probs(hmm_model, X_hmm)

# 按波动率标记状态，保持标签口径一致
regime_vols = df.groupby("regime")["volatility"].mean()
low_vol_state = regime_vols.idxmin()
high_vol_state = regime_vols.idxmax()

# 重命名标签，确保状态 0 为低波动、状态 1 为高波动
# 这里只做简化标签切换；按方差排序的方法见 11_hmm_regimes
if low_vol_state == 1:
    df["regime"] = 1 - df["regime"]
    regime_probs = regime_probs[:, ::-1]

df["prob_high_vol"] = regime_probs[:, 1]
df["prob_low_vol"] = regime_probs[:, 0]

print("=== Regime Characteristics ===")
for regime in [0, 1]:
    mask = df["regime"] == regime
    label = "Low Vol" if regime == 0 else "High Vol"
    pct = mask.mean() * 100
    mean_ret = df.loc[mask, "returns"].mean()
    mean_vol = df.loc[mask, "volatility"].mean()
    print(f"{label}: {pct:.1f}% of time, mean ret: {mean_ret:.3f}%, vol: {mean_vol:.1f}%")

# %% [markdown]
# **滚动前推限制**：为简化演示，上述 HMM 在完整数据集上拟合。生产环境必须在每个
# 滚动前推折内重新拟合 HMM：只在训练数据上拟合，再仅为测试期提取滤波概率。当前的
# 全样本拟合会把未来折信息带入训练集，使下游 CV 结果产生向上偏差。下方比较仍可用于
# 理解状态即特征与 Mixture of Experts 的*相对*差异，但不能直接采用绝对表现数值。

# %% [markdown]
# ## 方法一：状态即特征
#
# 将市场状态概率作为单一模型的一项输入特征。
#
# **与 Mixture of Experts 相比的特点**：
# - 只需维护一个模型，不必为每种状态分别维护模型
# - 状态边界处的转换更平滑，因为特征连续变化
# - 模型从数据中学习状态信息的权重
# - 状态误分类只会削弱特征，而不会直接导致模型分派错误

# %%
# 定义特征组
base_features = ["returns", "volatility", "momentum_21", "momentum_63", "vix_zscore"]
regime_features = base_features + ["prob_high_vol"]

# 准备数据
X_base = df[base_features].values
X_regime = df[regime_features].values
y = df["target"].values

# 时间序列交叉验证
tscv = TimeSeriesSplit(n_splits=N_SPLITS)

# 缩放特征
scaler_base = StandardScaler()
scaler_regime = StandardScaler()


def evaluate_model(model_class, X, y, scaler, **kwargs):
    """使用时间序列交叉验证评估模型。"""
    scores_rmse = []
    scores_r2 = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 缩放
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 拟合并预测
        model = model_class(**kwargs)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        scores_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        scores_r2.append(r2_score(y_test, y_pred))

    return np.mean(scores_rmse), np.mean(scores_r2)


# 分别评估包含与不包含市场状态特征的模型
print("=== Approach 1: Regime-as-Feature ===\n")
print("Ridge Regression:")
rmse_base, r2_base = evaluate_model(Ridge, X_base, y, scaler_base, alpha=1.0)
rmse_regime, r2_regime = evaluate_model(Ridge, X_regime, y, scaler_regime, alpha=1.0)
print(f"  Without regime: RMSE={rmse_base:.4f}, R²={r2_base:.4f}")
print(f"  With regime:    RMSE={rmse_regime:.4f}, R²={r2_regime:.4f}")
improvement_ridge = (rmse_base - rmse_regime) / rmse_base * 100
print(f"  Improvement:    {improvement_ridge:.2f}% RMSE reduction")

print("\nGradient Boosting:")
rmse_base_gb, r2_base_gb = evaluate_model(
    GradientBoostingRegressor,
    X_base,
    y,
    scaler_base,
    n_estimators=100,
    max_depth=3,
    random_state=42,
)
rmse_regime_gb, r2_regime_gb = evaluate_model(
    GradientBoostingRegressor,
    X_regime,
    y,
    scaler_regime,
    n_estimators=100,
    max_depth=3,
    random_state=42,
)
print(f"  Without regime: RMSE={rmse_base_gb:.4f}, R²={r2_base_gb:.4f}")
print(f"  With regime:    RMSE={rmse_regime_gb:.4f}, R²={r2_regime_gb:.4f}")
improvement_gb = (rmse_base_gb - rmse_regime_gb) / rmse_base_gb * 100
print(f"  Improvement:    {improvement_gb:.2f}% RMSE reduction")

# %% [markdown]
# ## 方法二：Mixture of Experts
#
# **替代方法**：为每种市场状态分别训练模型，并在模型之间切换。
#
# **优点**：
# - 不同模型可以刻画本质不同的动态
# - 每种状态拥有独立系数，可解释性更强
#
# **缺点**：
# - 训练数据按状态拆分后，每个模型的样本更少
# - 状态边界处会发生突变
# - 对状态误分类较敏感
# - 需要维护多个模型


# %%
def mixture_of_experts_cv(X, y, regimes, model_class, tscv, **kwargs):
    """使用时间序列交叉验证评估 Mixture of Experts。"""
    scores_rmse = []
    scores_r2 = []

    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        regime_train = regimes[train_idx]
        regime_test = regimes[test_idx]

        # 缩放
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 为每种状态分别训练模型
        models = {}
        for r in [0, 1]:
            mask = regime_train == r
            if mask.sum() < 20:  # 数据不足
                continue
            model = model_class(**kwargs)
            model.fit(X_train_scaled[mask], y_train[mask])
            models[r] = model

        # 使用对应状态的模型进行预测
        y_pred = np.zeros(len(y_test))
        for r in [0, 1]:
            mask = regime_test == r
            if r in models and mask.sum() > 0:
                y_pred[mask] = models[r].predict(X_test_scaled[mask])
            elif mask.sum() > 0:
                # 当前状态没有模型时采用回退模型
                fallback_model = list(models.values())[0]
                y_pred[mask] = fallback_model.predict(X_test_scaled[mask])

        scores_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        scores_r2.append(r2_score(y_test, y_pred))

    return np.mean(scores_rmse), np.mean(scores_r2)


print("=== Approach 2: Mixture of Experts ===\n")
regimes = df["regime"].values

print("Ridge Regression (separate models per regime):")
rmse_moe, r2_moe = mixture_of_experts_cv(X_base, y, regimes, Ridge, tscv, alpha=1.0)
print(f"  RMSE={rmse_moe:.4f}, R²={r2_moe:.4f}")
print(f"  vs Single model: {'Better' if rmse_moe < rmse_base else 'Worse'}")
print(f"  vs Regime-as-feature: {'Better' if rmse_moe < rmse_regime else 'Worse'}")

print("\nGradient Boosting (separate models per regime):")
rmse_moe_gb, r2_moe_gb = mixture_of_experts_cv(
    X_base,
    y,
    regimes,
    GradientBoostingRegressor,
    tscv,
    n_estimators=100,
    max_depth=3,
    random_state=42,
)
print(f"  RMSE={rmse_moe_gb:.4f}, R²={r2_moe_gb:.4f}")
print(f"  vs Single model: {'Better' if rmse_moe_gb < rmse_base_gb else 'Worse'}")
print(f"  vs Regime-as-feature: {'Better' if rmse_moe_gb < rmse_regime_gb else 'Worse'}")

# %% [markdown]
# ## 比较汇总

# %%
# 汇总结果
results = pd.DataFrame(
    {
        "Approach": [
            "Baseline (no regime)",
            "Regime-as-Feature",
            "Mixture of Experts",
        ],
        "Ridge RMSE": [rmse_base, rmse_regime, rmse_moe],
        "Ridge R²": [r2_base, r2_regime, r2_moe],
        "GB RMSE": [rmse_base_gb, rmse_regime_gb, rmse_moe_gb],
        "GB R²": [r2_base_gb, r2_regime_gb, r2_moe_gb],
    }
)

display(results)

# 最佳方法
best_rmse = results["GB RMSE"].min()
best_approach = results.loc[results["GB RMSE"].idxmin(), "Approach"]
print(f"\nBest approach (GB by RMSE): {best_approach}")

# %% [markdown]
# ## 状态感知预测可视化

# %%
# 在前 80% 数据上训练包含状态特征的最终模型
split_idx = int(len(df) * 0.8)
X_train_final = X_regime[:split_idx]
X_test_final = X_regime[split_idx:]
y_train_final = y[:split_idx]
y_test_final = y[split_idx:]

scaler_final = StandardScaler()
X_train_scaled = scaler_final.fit_transform(X_train_final)
X_test_scaled = scaler_final.transform(X_test_final)

model_final = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
model_final.fit(X_train_scaled, y_train_final)
y_pred_final = model_final.predict(X_test_scaled)

# 获取测试期数据
test_dates = df.index[split_idx:]
test_df = df.iloc[split_idx:].copy()
test_df["predicted"] = y_pred_final
test_df["actual"] = y_test_final

# %%
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

# 按市场状态为价格着色
ax = axes[0]
colors = ["#1f77b4", "#d62728"]  # 蓝色/朱红色，对色觉缺陷较友好
regime_names = ["Low Vol", "High Vol"]
for regime in range(2):
    mask = test_df["regime"] == regime
    ax.scatter(
        test_df.index[mask],
        test_df.loc[mask, "SP500"],
        c=colors[regime],
        s=1,
        alpha=0.5,
        label=regime_names[regime],
    )
ax.set_ylabel("S&P 500")
ax.set_title("S&P 500 Colored by Regime")
ax.legend(loc="upper left")

# 状态概率
ax = axes[1]
ax.fill_between(
    test_df.index, 0, test_df["prob_high_vol"], alpha=0.7, color="red", label="P(High Vol)"
)
ax.set_ylabel("Probability")
ax.set_title("High-Volatility Regime Probability")

# 预测值与实际值
ax = axes[2]
ax.plot(test_df.index, test_df["actual"], label="Actual", linewidth=0.8, alpha=0.7)
ax.plot(test_df.index, test_df["predicted"], label="Predicted", linewidth=0.8, alpha=0.7)
ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
ax.set_ylabel("5-Day Return (%)")
ax.set_title("Regime-Aware Model: Predicted vs Actual Returns")
ax.legend()

# 各状态下的预测误差
ax = axes[3]
test_df["error"] = test_df["predicted"] - test_df["actual"]
for regime in range(2):
    mask = test_df["regime"] == regime
    ax.scatter(
        test_df.index[mask],
        test_df.loc[mask, "error"],
        c=colors[regime],
        s=5,
        alpha=0.5,
        label=f"{regime_names[regime]} error",
    )
ax.axhline(0, color="black", linestyle="--", linewidth=0.5)
ax.set_ylabel("Prediction Error (%)")
ax.set_title("Prediction Errors by Regime")
ax.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 特征重要性分析

# %%
# 状态感知模型的特征重要性
feature_importance = pd.DataFrame(
    {"Feature": regime_features, "Importance": model_final.feature_importances_}
).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(feature_importance["Feature"], feature_importance["Importance"], color="steelblue")
ax.set_xlabel("Importance")
ax.set_title("Feature Importance in Regime-Aware Model")
plt.tight_layout()
plt.show()

# %% [markdown]
# **解释**：如果 `prob_high_vol` 位列重要特征前列，说明模型正在学习依赖市场状态的
# 关系，状态即特征方法提供了基础特征之外的信息。如果其排名较低，基础特征可能已经
# 隐含了状态信息，例如波动率本身与市场状态相关。

# %% [markdown]
# ## 分状态误差分析

# %%
print("=== Error Analysis by Regime ===\n")
for regime in [0, 1]:
    mask = test_df["regime"] == regime
    label = "Low Vol" if regime == 0 else "High Vol"
    rmse = np.sqrt(mean_squared_error(test_df.loc[mask, "actual"], test_df.loc[mask, "predicted"]))
    r2 = r2_score(test_df.loc[mask, "actual"], test_df.loc[mask, "predicted"])
    n = mask.sum()
    print(f"{label} Regime (n={n}):")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    print()

# %% [markdown]
# ## 技术注意事项
#
# HMM 估计中的 EM 敏感性、标签切换和状态数选择等问题，详见第 9.5 节与
# `11_hmm_regimes`。状态即特征方法最重要的实践要求是遵守**滚动前推规程**：在每个
# CV 折内重新拟合 HMM，避免将未来市场状态信息泄漏至训练特征。

# %% [markdown]
# ## 本节汇总统计

# %%
summary = {
    "Data observations": len(df),
    "Date range": f"{df.index.min().date()} to {df.index.max().date()}",
    "Low vol regime %": f"{(df['regime'] == 0).mean():.1%}",
    "High vol regime %": f"{(df['regime'] == 1).mean():.1%}",
    "Baseline RMSE (GB)": f"{rmse_base_gb:.4f}",
    "Regime-as-Feature RMSE (GB)": f"{rmse_regime_gb:.4f}",
    "Mixture of Experts RMSE (GB)": f"{rmse_moe_gb:.4f}",
    "Improvement from regime feature": f"{improvement_gb:.2f}%",
    "Regime feature importance": f"{feature_importance[feature_importance['Feature'] == 'prob_high_vol']['Importance'].values[0]:.3f}",
}

print("\n=== Summary for Chapter ===")
for key, value in summary.items():
    print(f"{key}: {value}")

# %% [markdown]
# ## ml4t-engineer：生成时序特征
#
# 以上使用 HMM 概率作为状态特征。`ml4t-engineer` 还提供更完整的工具集，将状态指标、
# 波动率特征和熵统一表示为可在 `with_columns()` 中组合的 Polars 表达式。这里展示的
# 特征目录可直接作为第 11-12 章下游机器学习模型的输入。

# %%
# 重新加载为 Polars 数据，以便使用 ml4t-engineer 生成特征
etfs = load_etfs(symbols=["SPY"])
spy_pl = (
    etfs.select(["timestamp", "open", "high", "low", "close", "volume"])
    .sort("timestamp")
    .with_columns(returns=pl.col("close").pct_change())
    .drop_nulls()
)

# 在一条流水线中生成完整特征组
spy_features = spy_pl.with_columns(
    hurst=hurst_exponent("close", period=100),
    chop=choppiness_index("high", "low", "close", period=14),
    regime=market_regime_classifier("high", "low", "close", "volume"),
    rv_20=realized_volatility("returns", period=20),
    garch_vol=garch_forecast("returns", horizon=1, alpha=0.1, beta=0.85),
    entropy=rolling_entropy("returns", window=50, n_bins=10),
)

# 加入波动率状态概率；该函数返回表达式字典
vol_regime_exprs = volatility_regime_probability("returns")
spy_features = spy_features.with_columns(**vol_regime_exprs)

print(f"Feature matrix: {spy_features.shape}")
spy_features.select(["timestamp", "hurst", "chop", "regime", "rv_20", "garch_vol", "entropy"]).tail(
    5
)

# %% [markdown]
# ### 状态条件特征
#
# `regime_conditional_features()` 在基础特征与识别出的状态之间构造交互项，例如“只在
# 趋势状态下生效的动量”。这样无需手写 if/else 逻辑，并能生成便于树模型高效切分的
# 稀疏特征。

# %%
# 构造状态条件动量特征
cond_features = regime_conditional_features("returns", "regime", regime_values=[-1, 0, 1])
spy_cond = spy_features.with_columns(**cond_features)

print("=== Regime-Conditional Features ===")
for col_name in sorted(cond_features.keys()):
    vals = spy_cond[col_name].drop_nulls()
    non_zero = (vals != 0).sum()
    print(f"  {col_name}: {non_zero} non-zero values ({100 * non_zero / len(vals):.1f}%)")

# %% [markdown]
# **解释**：每项条件特征只在对应状态下非零，从而形成自然的交互效应。例如，
# `returns_bear`（regime=-1）只在区间震荡期刻画动量，`returns_bull`（regime=1）
# 则在强趋势期刻画动量。树模型可以从这些特征中学习状态特定的系数。

# %% [markdown]
# ## 要点
#
# 1. **状态即特征**使用单一模型，将状态概率作为额外输入；在本次单标的测试中，
#    GB 状态即特征配置的 RMSE 是上表三种配置中最低的
# 2. **Mixture of Experts**为每种状态分别训练模型，会减少单个模型的训练样本，
#    并使状态边界处的预测变化更为突兀
# 3. **状态概率具有信息量**，在特征重要性中通常排名较高
# 4. **误差模式随状态变化**，高波动期通常更难预测
# 5. **注意估计问题**，包括 EM 敏感性、标签切换与过拟合
# 6. **正确进行交叉验证**，金融数据必须使用时间序列 CV
# 7. **ml4t-engineer 以声明式方式组合特征**，可在单条 `with_columns()` 流水线中
#    同时构造状态指标、波动率估计量、熵与条件特征
# 8. **状态条件特征**形成自然交互项，无需手工特征工程，树模型即可利用
#
# **前序内容**：`11_hmm_regimes` 介绍 HMM 估计与滤波概率提取，
# `12_wasserstein_regimes` 介绍基于分布的状态聚类。
# **下一步**：`14_panel_features` 介绍截面与面板特征构造。
