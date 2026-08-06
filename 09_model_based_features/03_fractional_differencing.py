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
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 分数阶差分
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 介绍**分数阶差分**（fractional differencing，FFD）。这类方法在使序列
# 达到平稳的同时，尽量保留原序列的长期记忆。
#
# **学习目标**：
# - 理解 $d \in (0, 1)$ 所控制的记忆性与平稳性权衡
# - 计算 FFD 权重，并通过 ml4t-engineer 执行分数阶差分
# - 按资产类别使用有界网格选择 $d$，不进行样本内搜索
# - 使用 ADF 检验平稳性，并量化样本损失
#
# **教材对应章节**：第 9 章第 9.1 节（诊断与平稳性特征）
#
# **前置内容**：`01_visual_diagnostics` 中的平稳性检验概念。

# %%
"""分数阶差分：在保留序列记忆性的同时实现平稳化。"""

import warnings
from typing import Any, cast

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

from ml4t.engineer.features.fdiff import (
    fdiff_diagnostics,
    ffdiff,
    find_optimal_d,
    get_ffd_weights,
)

from data import load_etfs

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
START_DATE = "2015-01-01"
END_DATE = "2024-01-01"

# %%
# 加载数据
all_etfs = load_etfs()

# %% [markdown]
# ## 1. 加载数据


# %%
def load_etf_data(symbol: str, start: str = START_DATE, end: str = END_DATE) -> pl.DataFrame:
    """从缓存的 Parquet 文件中加载 ETF 数据。"""
    df = (
        all_etfs.filter(pl.col("symbol") == symbol)
        .filter(pl.col("timestamp") >= pl.lit(start).str.to_date())
        .filter(pl.col("timestamp") <= pl.lit(end).str.to_date())
        .sort("timestamp")
    )
    return df


# 加载 SPY 作为演示样本
spy = load_etf_data("SPY")
print(f"SPY: {len(spy)} days")

# %% [markdown]
# ## 2. 有界 d 网格（默认流程）
#
# 不在样本内搜索“最优 d”，而是按资产类别使用**固定网格**。
# 这种做法更简单、稳健，也能降低对样本内数据的过拟合风险。
#
# ### 各资产类别的建议 d 值
#
# | 资产类别 | 建议 d 值 | 依据 |
# |---------|----------|------|
# | **美国股票** | 0.4 | 持续性适中 |
# | **固定收益** | 0.5 | 利率序列持续性较强 |
# | **加密资产** | 0.5-0.6 | 趋势性较强 |
# | **大宗商品** | 0.4 | 与股票较为接近 |
# | **外汇** | 0.3-0.4 | 具有均值回归倾向 |
#
# 这些数值用于确定初始范围。相比精确拟合某一个 d 值，更重要的是保持方法一致，
# 并避免在全样本上搜索所造成的前视偏差。

# %%
# 各资产类别的 d 值建议
ASSET_CLASS_D = {
    "equities": 0.4,
    "fixed_income": 0.5,
    "crypto": 0.5,
    "commodities": 0.4,
    "fx": 0.35,
}

# 教学示例采用较小的固定网格，不做参数搜索
TEACHING_D_GRID = [0.3, 0.4, 0.5, 0.6]

print("Asset Class d Recommendations:")
for asset, d in ASSET_CLASS_D.items():
    print(f"  {asset:15s}: d = {d}")

# %% [markdown]
# ## 3. 带有效性掩码与样本损失统计的 FFD
#
# 标准输出格式包括：
# - **transformed**：FFD 变换后的序列
# - **valid**：布尔掩码；能够计算 FFD 的位置为 True
# - **sample_loss**：预热期损失的观测数


# %%
def ffd_with_diagnostics(
    series: pl.Series, d: float, threshold: float = 1e-5
) -> dict[str, pl.Series | int | float]:
    """
    执行 FFD，并返回变换序列、有效性掩码和诊断信息。

    Parameters
    ----------
    series : pl.Series
        输入序列，通常为对数价格
    d : float
        差分阶数
    threshold : float
        权重截断阈值

    Returns
    -------
    包含以下字段的字典：
        - transformed：FFD 序列
        - valid：布尔掩码
        - sample_loss：NaN 观测数
        - d：实际使用的 d 值
        - n_weights：FFD 权重数量
    """
    # 获取权重，以确定预热期长度
    weights = get_ffd_weights(d, threshold=threshold)
    n_weights = len(weights)

    # 执行 FFD
    ffd_series = ffdiff(series, d=d, threshold=threshold)

    # 构造有效性掩码
    arr = ffd_series.to_numpy()
    valid = ~np.isnan(arr)

    # 统计样本损失
    sample_loss = np.sum(~valid)

    return {
        "transformed": ffd_series,
        "valid": pl.Series("valid", valid),
        "sample_loss": sample_loss,
        "d": d,
        "n_weights": n_weights,
    }


# %%
# 按股票资产的建议 d 值，对 SPY 对数价格执行 FFD
log_prices = spy["close"].log()
d_equity = ASSET_CLASS_D["equities"]

ffd_result = ffd_with_diagnostics(log_prices, d=d_equity)
ffd_valid = cast(pl.Series, ffd_result["valid"])
ffd_transformed = cast(pl.Series, ffd_result["transformed"])

print(f"FFD Results (d={d_equity}):")
print(f"  Total observations: {len(log_prices)}")
print(f"  Valid observations: {ffd_valid.sum()}")
print(
    f"  Sample loss: {ffd_result['sample_loss']} ({100 * ffd_result['sample_loss'] / len(log_prices):.1f}%)"
)
print(f"  FFD weights used: {ffd_result['n_weights']}")

# %% [markdown]
# ## 4. 比较网格中的 d 值
#
# 比较不同 d 值对平稳性和记忆保留程度的影响。

# %%
# 依次应用网格中的 d 值
grid_results = {}

for d in TEACHING_D_GRID:
    result = ffd_with_diagnostics(log_prices, d=d)
    transformed = cast(pl.Series, result["transformed"])
    valid = cast(pl.Series, result["valid"])

    # 快速检验平稳性，仅用于展示
    clean = transformed.drop_nulls().to_numpy()
    if len(clean) > 50:
        adf_stat, adf_pval, _, _, _, _ = adfuller(clean, autolag="AIC")

        # 与原序列的相关系数，用于衡量记忆保留程度
        valid_mask = valid.to_numpy()
        orig = log_prices.to_numpy()[valid_mask]
        ffd = transformed.to_numpy()[valid_mask]
        corr = np.corrcoef(orig, ffd)[0, 1]

        grid_results[d] = {
            "sample_loss": result["sample_loss"],
            "adf_pval": adf_pval,
            "correlation": corr,
            "n_weights": result["n_weights"],
        }

grid_df = pd.DataFrame(
    [
        {
            "d": d,
            "sample_loss": res["sample_loss"],
            "adf_pval": res["adf_pval"],
            "stationary": res["adf_pval"] < 0.05,
            "corr_with_orig": res["correlation"],
            "n_weights": res["n_weights"],
        }
        for d, res in grid_results.items()
    ]
)
display(grid_df)

# %% [markdown]
# ## 5. FFD 权重可视化
#
# FFD 权重决定保留多少序列记忆；d 越低，保留的记忆越长。

# %%
# 绘制不同 d 值对应的权重
fig = go.Figure()

for d in TEACHING_D_GRID:
    weights = get_ffd_weights(d, threshold=1e-5)
    fig.add_trace(
        go.Scatter(
            x=list(range(len(weights))),
            y=weights,
            mode="lines+markers",
            name=f"d={d}",
            marker=dict(size=4),
        )
    )

fig.update_layout(
    height=400,
    title="FFD Weights by d Value",
    xaxis_title="Lag (k)",
    yaxis_title="Weight (w_k)",
    # 横轴只显示前 100 个滞后阶。此后权重衰减至 1e-5 阈值以下，曲线贴近零轴，
    # 会压缩 k=0 附近真正体现不同 d 值差异的衰减结构。
    xaxis=dict(range=[0, 100]),
)
fig.show()

# 权重数量
print("\nWeight Counts (threshold=1e-5):")
for d in TEACHING_D_GRID:
    weights = get_ffd_weights(d, threshold=1e-5)
    print(f"  d={d}: {len(weights)} weights")

# %% [markdown]
# ## 6. 特征工程输出格式
#
# 面向下游机器学习任务的标准格式：变换序列加有效性掩码。

# %%
# 使用建议 d 值构造包含 FFD 的特征表
spy_features = spy.select(["timestamp", "close"]).with_columns(
    [
        pl.col("close").log().alias("log_close"),
        pl.col("close").pct_change().alias("return_1d"),
    ]
)

# 加入按建议 d 值计算的 FFD 特征
d_use = ASSET_CLASS_D["equities"]
ffd_result = ffd_with_diagnostics(spy_features["log_close"], d=d_use)
ffd_transformed = cast(pl.Series, ffd_result["transformed"])
ffd_valid = cast(pl.Series, ffd_result["valid"])

spy_features = spy_features.with_columns(
    [
        ffd_transformed.alias(f"ffd_{d_use}"),
        ffd_valid.alias("ffd_valid"),
    ]
)

# 明确报告样本损失
print(f"Feature Engineering Output (d={d_use}):")
print(f"  Total rows: {spy_features.height}")
print(f"  Valid rows: {ffd_valid.sum()}")
print(f"  Sample loss: {ffd_result['sample_loss']} observations")
print()

# %% [markdown]
# 下表展示最后 10 行有效数据。下游机器学习流水线应依据 `ffd_valid` 列进行过滤，
# 排除历史长度不足以支持完整 FFD 权重计算的预热期。

# %%
print("Feature Table (valid rows):")
spy_features.filter(pl.col("ffd_valid")).tail(10)

# %% [markdown]
# ## 7. 多资产应用
#
# 按资产类别应用固定 d 值，不进行参数搜索。

# %%
# ETF 代码与资产类别的映射
ETF_ASSETS = {
    "SPY": "equities",
    "QQQ": "equities",
    "IWM": "equities",
    "TLT": "fixed_income",
    "GLD": "commodities",
    "EFA": "equities",
    "EEM": "equities",
}

etf_ffd_results = {}

for symbol, asset_class in ETF_ASSETS.items():
    data = load_etf_data(symbol)
    if data.height < 100:
        continue

    d = ASSET_CLASS_D[asset_class]
    log_prices = data["close"].log()
    result = ffd_with_diagnostics(log_prices, d=d)

    # 快速验证平稳性
    clean = cast(pl.Series, result["transformed"]).drop_nulls().to_numpy()
    if len(clean) > 50:
        _, adf_pval, _, _, _, _ = adfuller(clean, autolag="AIC")

        etf_ffd_results[symbol] = {
            "asset_class": asset_class,
            "d": d,
            "sample_loss": result["sample_loss"],
            "sample_loss_pct": 100 * result["sample_loss"] / data.height,
            "adf_pval": adf_pval,
            "stationary": adf_pval < 0.05,
        }

# %% [markdown]
# 构建混合投资组合的特征集时，不同资产类别可以采用不同的 d 值。每只证券的 FFD
# 特征使用各自的 d，机器学习模型据此学习相应的特征分布。与跨证券强行统一 d 相比，
# 对同一证券在时间维度上保持口径一致更重要。

# %%
multi_df = pd.DataFrame([{"symbol": sym, **res} for sym, res in etf_ffd_results.items()])
display(multi_df)

# %% [markdown]
# ## 8. FFD 变换结果可视化

# %%
# 比较原序列、收益率与 FFD 序列
d_plot = ASSET_CLASS_D["equities"]
ffd_series = ffdiff(spy["close"].log(), d=d_plot)

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=["Log Price (d=0, non-stationary)", "Returns (d=1)", f"FFD (d={d_plot})"],
    vertical_spacing=0.08,
)

dates = spy["timestamp"].to_list()
log_prices_arr = spy["close"].log().to_numpy()
returns_arr = spy["close"].pct_change().to_numpy()
ffd_arr = ffd_series.to_numpy()

# 为便于观察，仅显示最后 500 个数据点
n = 500

fig.add_trace(go.Scatter(x=dates[-n:], y=log_prices_arr[-n:], name="Log Price"), row=1, col=1)
fig.add_trace(go.Scatter(x=dates[-n:], y=returns_arr[-n:], name="Returns"), row=2, col=1)
fig.add_trace(go.Scatter(x=dates[-n:], y=ffd_arr[-n:], name="FFD"), row=3, col=1)

fig.update_layout(height=600, title="Comparing Differentiation Methods")
fig.show()

# %% [markdown]
# ---
#
# ## 9. 【可选】滚动前推 d 搜索
#
# > **注意：仅供研究辅助使用**
# >
# > 如需搜索 d，应采用**滚动前推验证**：只在训练数据上估计 d，随后将其应用于
# > 测试数据。这样可以避免使用全样本所造成的前视偏差。


# %%
def find_d_walk_forward(
    series: pl.Series,
    train_end_idx: int,
    d_grid: list[float] | None = None,
    adf_threshold: float = 0.05,
) -> dict[str, Any]:
    """在给定网格中寻找能够使序列平稳的最小 $d$。

    估计仅使用训练数据，不引入留出尾部的信息。按照 López de Prado 的惯例，选择
    能够通过平稳性检验的最小 $d$，从而在检验允许的范围内尽量保留长期依赖。
    """
    if d_grid is None:
        d_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    train_series = series.head(train_end_idx)
    d_grid = sorted(d_grid)

    for d in d_grid:
        ffd_train = ffdiff(train_series, d=d)
        clean = ffd_train.drop_nulls().to_numpy()

        if len(clean) < 50:
            continue

        _, adf_pval, _, _, _, _ = adfuller(clean, autolag="AIC")
        if adf_pval < adf_threshold:
            valid = ~np.isnan(ffd_train.to_numpy())
            orig = train_series.to_numpy()[valid]
            ffd = ffd_train.to_numpy()[valid]
            corr = np.corrcoef(orig, ffd)[0, 1]
            return {
                "optimal_d": d,
                "train_adf_pval": adf_pval,
                "train_correlation": corr,
            }

    # 网格中没有任何 d 能使序列平稳时，退回一阶差分
    return {"optimal_d": 1.0, "train_adf_pval": float("nan"), "train_correlation": 0.0}


# %%
# 【可选】滚动前推示例
# 划分方式：80% 训练集，20% 测试集
train_pct = 0.8
train_end = int(len(spy) * train_pct)

print("Walk-forward d search:")
print(f"  Training period: {spy['timestamp'][0]} to {spy['timestamp'][train_end - 1]}")
print(f"  Test period: {spy['timestamp'][train_end]} to {spy['timestamp'][-1]}")
print()

wf_result = find_d_walk_forward(spy["close"].log(), train_end_idx=train_end)

print("Results (estimated on training data ONLY):")
print(f"  Selected d: {wf_result['optimal_d']}")
print(f"  Train ADF p-value: {wf_result['train_adf_pval']:.4f}")
print(f"  Train correlation with original: {wf_result['train_correlation']:.4f}")
print()

# 应用于测试数据，进行样本外检验
test_series = spy["close"].log().tail(len(spy) - train_end)
ffd_test = ffdiff(test_series, d=wf_result["optimal_d"])
clean_test = ffd_test.drop_nulls().to_numpy()

if len(clean_test) > 50:
    _, test_pval, _, _, _, _ = adfuller(clean_test, autolag="AIC")
    print("Out-of-sample verification:")
    print(f"  Test ADF p-value: {test_pval:.4f}")
    print(f"  Stationary in test: {'Yes' if test_pval < 0.05 else 'No'}")

# %% [markdown]
# ### ml4t-engineer：自动选择 d 与诊断
#
# 上述手工滚动前推搜索用于理解记忆性与平稳性之间的权衡。生产环境中，
# `find_optimal_d()` 可自动执行网格搜索，`fdiff_diagnostics()` 则提供完整的诊断摘要。

# %%
# find_optimal_d：自动网格搜索
log_prices_series = spy["close"].log()
optimal = find_optimal_d(log_prices_series, d_range=(0.0, 1.0), step=0.05)
print("=== ml4t-engineer: find_optimal_d ===")
print(f"Optimal d: {optimal['optimal_d']:.2f}")
print(f"ADF p-value: {optimal['adf_pvalue']:.4f}")
print(f"Correlation with original: {optimal['correlation']:.4f}")

# %%
# fdiff_diagnostics：针对指定 d 值的详细分析
diag = fdiff_diagnostics(log_prices_series, d=optimal["optimal_d"])
print("=== ml4t-engineer: fdiff_diagnostics ===")
print(f"d: {diag['d']:.2f}")
print(f"ADF statistic: {diag['adf_statistic']:.4f}")
print(f"ADF p-value: {diag['adf_pvalue']:.4f}")
print(f"Correlation: {diag['correlation']:.4f}")
print(f"Number of weights: {diag['n_weights']}")
print(f"Weight sum: {diag['weight_sum']:.4f}")

# %% [markdown]
# **说明**：建议流程是按资产类别使用**固定 d 值**，见第 2 节。
# `find_optimal_d()` 便于开展探索性分析，但它会搜索全样本；实际使用时应将其纳入
# 滚动前推框架，以避免前视偏差。

# %% [markdown]
# ## 10. 分布比较

# %%
# 比较不同变换结果的分布
d_compare = ASSET_CLASS_D["equities"]
ffd_compare = ffdiff(spy["close"].log(), d=d_compare)

fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=["Log Price (d=0)", "Returns (d=1)", f"FFD (d={d_compare})"],
)

log_vals = spy["close"].log().drop_nulls().to_numpy()
ret_vals = spy["close"].pct_change().drop_nulls().to_numpy()
ffd_vals = ffd_compare.drop_nulls().to_numpy()

fig.add_trace(go.Histogram(x=log_vals, nbinsx=50, name="Log Price"), row=1, col=1)
fig.add_trace(go.Histogram(x=ret_vals, nbinsx=50, name="Returns"), row=1, col=2)
fig.add_trace(go.Histogram(x=ffd_vals, nbinsx=50, name="FFD"), row=1, col=3)

fig.update_layout(height=350, title="Distribution Comparison", showlegend=False)
fig.show()

# %% [markdown]
# **结论**：左侧对数价格呈多峰分布且不平稳；中间的收益率分布近似对称，并具有肥尾；
# 右侧 FFD 序列在实现平稳化的同时，比收益率保留了更多原序列的分布形态。这正是
# 分数阶差分的主要价值。

# %% [markdown]
# ---
#
# ## 小结
#
# ### 默认流程（建议）
#
# 1. **按资产类别使用固定 d 值**：不做样本内搜索，避免前视偏差
# 2. **输出格式**：变换序列、有效性掩码和样本损失计数
# 3. **验证平稳性**：使用 ADF 快速检查，但不据此在全样本上优化参数
#
# ### 各资产类别的 d 值建议
#
# | 资产类别 | d |
# |---------|---|
# | 美国股票 | 0.4 |
# | 固定收益 | 0.5 |
# | 加密资产 | 0.5 |
# | 大宗商品 | 0.4 |
# | 外汇 | 0.35 |
#
# ### 关于样本损失
#
# `ml4t.engineer.features.fdiff.ffdiff` 在序列起点使用截断权重，而不是用 NaN 填充
# 预热区间，因此该特征从第 0 个观测起即为非空。上面的诊断表会显示每只 ETF 的
# `Sample Loss = 0`。López de Prado（2018）所述的经典 FFD 会明确丢弃预热期。
# 构造特征时需要主动选择口径：截断形式保留全部观测，但最早期的取值只使用部分
# 权重；丢弃预热期的形式则直接排除这些观测。
#
# ### ml4t-engineer 函数
#
# - **`ffdiff(series, d)`**：执行分数阶差分
# - **`get_ffd_weights(d, threshold)`**：获取 FFD 权重向量
# - **`find_optimal_d(series)`**：自动搜索能够实现平稳化的最小 d
# - **`fdiff_diagnostics(series, d)`**：在指定 d 下分析 ADF、相关系数与权重
#
# ### 要点
#
# 1. **始终报告样本损失**：经典 FFD 会损失序列早期的观测
# 2. **使用有效性掩码**：供下游机器学习流水线过滤数据
# 3. **滚动前推搜索（可选）**：只在训练数据上估计 d
# 4. **平稳性检验细节**：参见 `01_visual_diagnostics`
#
# **下一步**：`04_kalman_filter` 介绍信号变换特征，`05_spectral_features` 介绍
# 频域特征。
