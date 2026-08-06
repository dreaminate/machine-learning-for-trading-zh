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
# # ARIMA 特征提取
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 将 ARIMA 用作**特征提取器**，而不是独立预测模型。输出为 ARIMA 点预测，
# 并在不同阶数与标的上使用 IC 和 RMSE 评估其作为预测特征的表现。
#
# **学习目标**：
# - 使用 ACF/PACF 与信息准则（AIC/BIC）选择 ARIMA 阶数
# - 构造 ARIMA 点预测，并使用 IC、RMSE 评估其特征价值
# - 在 ETF 标的池中比较 AR、AIC 选定模型与朴素基准
# - 分析简单 ARIMA 均值模型难以从日频收益率中提取有效信号的原因
#
# **教材对应章节**：第 9 章第 9.3 节（波动率特征）
#
# **前置内容**：`01_visual_diagnostics` 中的平稳性检验，以及
# `03_fractional_differencing` 中保留记忆性的变换。

# %% [markdown]
# ## 1. 环境设置与导入

# %%
"""ARIMA 特征提取：构造点预测，并使用 IC 与 RMSE 评估其特征价值。"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.evaluation.stationarity import analyze_stationarity
from ml4t.diagnostic.metrics import pooled_ic
from plotly.subplots import make_subplots
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf

warnings.filterwarnings("ignore", category=FutureWarning)

from data import load_etfs
from utils.paths import get_case_study_dir
from utils.reproducibility import set_global_seeds

# %% tags=["parameters"]
# 生产环境默认值；CI 通过 Papermill 注入覆盖参数
MAX_SYMBOLS = 0  # 0 表示使用全部标的
START_DATE = "2015-01-01"
END_DATE = "2024-12-01"
TEST_START = "2024-01-01"
SEED = 42

# %%
set_global_seeds(SEED)

# 配置

# ETF 标的
etf_data = load_etfs()
ALL_SYMBOLS = etf_data["symbol"].unique().sort().to_list()
SYMBOLS = ALL_SYMBOLS[:MAX_SYMBOLS] if MAX_SYMBOLS > 0 else ALL_SYMBOLS

# 单标的演示，供教学章节使用
SYMBOL = "SPY"

print("ARIMA Baseline Configuration:")
print(f"  Symbols: {len(SYMBOLS)} ({', '.join(SYMBOLS)})")
print(f"  Train: {START_DATE} to {TEST_START}")
print(f"  Test: {TEST_START} to {END_DATE}")

# %% [markdown]
# ## 2. 加载 ETF 价格数据
#
# 从统一 ETF 标的池加载，以保持各章口径一致。


# %%
# 一次性将全部 ETF 数据过滤至指定日期范围
start_dt = pl.col("timestamp") >= pl.lit(START_DATE).str.to_date()
end_dt = pl.col("timestamp") <= pl.lit(END_DATE).str.to_date()
etf_data = etf_data.filter(start_dt & end_dt)

print(f"  ETF data: {len(etf_data):,} observations across {etf_data['symbol'].n_unique()} assets")


def get_symbol_data(symbol: str) -> pd.DataFrame:
    """从预加载的 ETF 数据中提取单个标的。

    为提高效率，复用已加载的 etf_data。
    """
    data = (
        etf_data.filter(pl.col("symbol") == symbol)
        .sort("timestamp")
        .with_columns(returns=pl.col("close").pct_change())
        .drop_nulls()
    )

    # 转换为以日期为索引的 pandas 数据；statsmodels 依赖 pandas
    # 注意：statsmodels ARIMA 要求输入为带 DatetimeIndex 的 pandas DataFrame
    df = data.select(["timestamp", "close", "returns"]).to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")

    return df


print(f"Loading {SYMBOL} data from ETF universe...")
df = get_symbol_data(SYMBOL)
print(f"  Observations: {len(df)}")
print(f"  Date range: {df.index.min().date()} to {df.index.max().date()}")

# %% [markdown]
# ## 3. 平稳性检验
#
# ARIMA 要求输入序列平稳。这里分别检验价格（非平稳）与收益率（平稳）。

# %%
print("Augmented Dickey-Fuller Test for Stationarity:")
print("-" * 50)

# 检验价格
adf_price = adfuller(df["close"].dropna())
print(f"Prices:   ADF={adf_price[0]:.4f}, p={adf_price[1]:.4f}")
print(f"          {'STATIONARY' if adf_price[1] < 0.05 else 'NON-STATIONARY'}")

# 检验收益率
adf_ret = adfuller(df["returns"].dropna())
print(f"Returns:  ADF={adf_ret[0]:.4f}, p={adf_ret[1]:.4f}")
print(f"          {'STATIONARY' if adf_ret[1] < 0.05 else 'NON-STATIONARY'}")

print("\n→ We model RETURNS (stationary), not prices.")

# %% [markdown]
# ## 4. ACF/PACF 分析
#
# ACF 用于辅助识别 MA 阶数 q，PACF 用于辅助识别 AR 阶数 p。


# %%
def plot_acf_pacf(series: pd.Series, title: str):
    """绘制序列的 ACF 与 PACF。"""
    acf_vals = acf(series.dropna(), nlags=20)
    pacf_vals = pacf(series.dropna(), nlags=20)

    fig = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))

    # ACF
    fig.add_trace(
        go.Bar(x=list(range(len(acf_vals))), y=acf_vals, name="ACF"),
        row=1,
        col=1,
    )

    # PACF
    fig.add_trace(
        go.Bar(x=list(range(len(pacf_vals))), y=pacf_vals, name="PACF"),
        row=1,
        col=2,
    )

    # 显著性区间
    n = len(series)
    sig = 1.96 / np.sqrt(n)
    for col in [1, 2]:
        fig.add_hline(y=sig, line_dash="dash", line_color="red", row=1, col=col)
        fig.add_hline(y=-sig, line_dash="dash", line_color="red", row=1, col=col)

    fig.update_layout(height=300, title_text=title, showlegend=False)
    return fig


fig = plot_acf_pacf(df["returns"], f"{SYMBOL} Returns ACF/PACF")
fig.show()

print("\nACF/PACF Interpretation:")
print("  - Returns show little autocorrelation (efficient market)")
print("  - Low ACF/PACF suggests AR(0) or AR(1) may suffice")
print("  - This is typical: returns are hard to predict from past returns")

# %% [markdown]
# ### ml4t-diagnostic：自动给出阶数建议
#
# 上述 ACF/PACF 解读依赖人工观察。`analyze_autocorrelation()` 会以程序方式检查
# 显著滞后项并给出 ARIMA 阶数建议，可在网格搜索前用于合理性检查。

# %%
stat_check = analyze_stationarity(df["returns"].dropna().values)
acf_analysis = analyze_autocorrelation(df["returns"].dropna().values)

print("=== ml4t-diagnostic: Pre-Modeling Diagnostics ===")
print(f"Stationarity: {stat_check.consensus} (agreement: {stat_check.agreement_score:.2f})")
print(f"Suggested ARIMA order: {acf_analysis.suggested_arima_order}")

# %% [markdown]
# 诊断结果确认收益率平稳，无需差分，即 d=0，并建议使用低阶 ARIMA。这与有效市场下
# 收益率自相关较弱的预期一致。

# %% [markdown]
# ## 5. 训练集与测试集切分

# %%
# 以 TEST_START 为切分点
test_start_dt = pd.Timestamp(TEST_START)
train = df[df.index < test_start_dt]
test = df[df.index >= test_start_dt]

print(f"Train: {len(train)} obs ({train.index.min().date()} to {train.index.max().date()})")
print(f"Test:  {len(test)} obs ({test.index.min().date()} to {test.index.max().date()})")

# %% [markdown]
# ## 6. 基准模型

# %%
results = {}


# 模型 1：朴素模型；对收益率预测 0，相当于价格服从随机游走
def naive_forecast(train_ret, n_forecast):
    """朴素预测：预测收益率为 0，对应价格随机游走。"""
    return np.zeros(n_forecast)


naive_pred = naive_forecast(train["returns"], len(test))
naive_ic = pooled_ic(test["returns"].values, naive_pred)
naive_rmse = np.sqrt(np.mean((test["returns"].values - naive_pred) ** 2))

results["Naive (0)"] = {"ic": naive_ic, "rmse": naive_rmse, "predictions": naive_pred}
print("Model 1: Naive (predict 0)")
print(f"  IC: {naive_ic:.4f}, RMSE: {naive_rmse:.6f}")


# %%
# 模型 2：朴素模型；预测历史均值
def mean_forecast(train_ret, n_forecast):
    """预测历史均值。"""
    return np.full(n_forecast, train_ret.mean())


mean_pred = mean_forecast(train["returns"], len(test))
mean_ic = pooled_ic(test["returns"].values, mean_pred)
mean_rmse = np.sqrt(np.mean((test["returns"].values - mean_pred) ** 2))

results["Mean"] = {"ic": mean_ic, "rmse": mean_rmse, "predictions": mean_pred}
print("\nModel 2: Historical Mean")
print(f"  IC: {mean_ic:.4f}, RMSE: {mean_rmse:.6f}")

# %% [markdown]
# ## 7. AR 模型

# %%
# 模型 3：AR(1)
print("\nModel 3: AR(1)")
ar1 = ARIMA(train["returns"], order=(1, 0, 0))
ar1_fit = ar1.fit()
ar1_pred = ar1_fit.forecast(steps=len(test))

ar1_ic = pooled_ic(test["returns"].values, ar1_pred.values)
ar1_rmse = np.sqrt(np.mean((test["returns"].values - ar1_pred.values) ** 2))

results["AR(1)"] = {"ic": ar1_ic, "rmse": ar1_rmse, "predictions": ar1_pred.values}
print(f"  AR(1) coef: {ar1_fit.params.get('ar.L1', ar1_fit.params.iloc[1]):.4f}")
print(f"  IC: {ar1_ic:.4f}, RMSE: {ar1_rmse:.6f}")

# 模型 4：AR(5)
print("\nModel 4: AR(5)")
ar5 = ARIMA(train["returns"], order=(5, 0, 0))
ar5_fit = ar5.fit()
ar5_pred = ar5_fit.forecast(steps=len(test))

ar5_ic = pooled_ic(test["returns"].values, ar5_pred.values)
ar5_rmse = np.sqrt(np.mean((test["returns"].values - ar5_pred.values) ** 2))

results["AR(5)"] = {"ic": ar5_ic, "rmse": ar5_rmse, "predictions": ar5_pred.values}
print(f"  IC: {ar5_ic:.4f}, RMSE: {ar5_rmse:.6f}")

# %% [markdown]
# ## 8. ARIMA 模型选择
#
# 在 (p, d, q) 网格中搜索，并依据 AIC/BIC 选择模型。

# %%
print("\nModel Selection: Grid Search")
print("-" * 50)

best_aic = np.inf
best_order = None
best_model = None

# 网格搜索；为控制运行时间，限制搜索范围
p_range = range(0, 4)
q_range = range(0, 3)
d = 0  # 收益率已经平稳

model_results = []

for p in p_range:
    for q in q_range:
        try:
            model = ARIMA(train["returns"], order=(p, d, q))
            fit = model.fit()
            model_results.append({"p": p, "q": q, "aic": fit.aic, "bic": fit.bic})

            if fit.aic < best_aic:
                best_aic = fit.aic
                best_order = (p, d, q)
                best_model = fit
        except (ValueError, np.linalg.LinAlgError):
            continue

if model_results:
    model_df = pd.DataFrame(model_results).sort_values("aic")
    print("Top 5 models by AIC:")
    display(model_df.head())

    print(f"Best model: ARIMA{best_order} (AIC: {best_aic:.2f})")

# %%
# 使用最优模型进行预测
if best_model:
    best_pred = best_model.forecast(steps=len(test))
    best_ic = pooled_ic(test["returns"].values, best_pred.values)
    best_rmse = np.sqrt(np.mean((test["returns"].values - best_pred.values) ** 2))

    results[f"ARIMA{best_order}"] = {
        "ic": best_ic,
        "rmse": best_rmse,
        "predictions": best_pred.values,
    }
    print(f"\nBest ARIMA{best_order}:")
    print(f"  IC: {best_ic:.4f}, RMSE: {best_rmse:.6f}")

# %% [markdown]
# ## 9. 滚动预测（滚动前推）
#
# 为提高评估的现实性，采用滚动单步预测。

# %%
print("\nRolling 1-Step-Ahead Forecast (Walk-Forward):")
print("-" * 50)

# 使用 AR(1) 进行滚动预测
rolling_preds = []
rolling_actuals = []

# 初始训练窗口
window_size = len(train)
full_returns = df["returns"].values

# 滚动预测迭代次数
n_rolling = len(test)

for i in range(n_rolling):
    # 在扩展窗口上拟合
    train_window = full_returns[: window_size + i]

    # 快速拟合 AR(1)。statsmodels 在秩亏或非平稳窗口上可能失败；遇到这类少见情况时，
    # 退回收益率为零的预测
    try:
        model = ARIMA(train_window, order=(1, 0, 0))
        fit = model.fit()
        pred = fit.forecast(steps=1)[0]
    except (ValueError, np.linalg.LinAlgError):
        pred = 0.0

    rolling_preds.append(pred)
    rolling_actuals.append(full_returns[window_size + i])

rolling_preds = np.array(rolling_preds)
rolling_actuals = np.array(rolling_actuals)

rolling_ic = pooled_ic(rolling_actuals, rolling_preds)
rolling_rmse = np.sqrt(np.mean((rolling_actuals - rolling_preds) ** 2))

results["AR(1) Rolling"] = {"ic": rolling_ic, "rmse": rolling_rmse, "predictions": rolling_preds}
print(f"AR(1) Rolling IC: {rolling_ic:.4f}, RMSE: {rolling_rmse:.6f}")

# %% [markdown]
# ## 10. 结果比较

# %%
summary_rows = [{"model": name, "ic": r["ic"], "rmse": r["rmse"]} for name, r in results.items()]
summary_df = pd.DataFrame(summary_rows)
display(summary_df)

# 按 IC 选择最佳模型；常数预测的 IC 未定义，因此跳过 NaN
finite = summary_df[summary_df["ic"].notna()]
if not finite.empty:
    best_row = finite.loc[finite["ic"].idxmax()]
    print(
        f"Best by IC (excluding constant predictions): {best_row['model']} ({best_row['ic']:.4f})"
    )

# %% [markdown]
# ## 11. 可视化

# %%
# 绘制比较结果
models_to_plot = ["Naive (0)", "AR(1)", f"ARIMA{best_order}" if best_order else "AR(1)"]
colors = {"Naive (0)": "gray", "AR(1)": "steelblue", f"ARIMA{best_order}": "coral"}

fig = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=("Actual vs Predicted Returns (Sample)", "Prediction Distributions"),
)

# 实际值与预测值样本
n_plot = min(100, len(test))
dates = test.index[:n_plot]

fig.add_trace(
    go.Scatter(
        x=list(range(n_plot)),
        y=test["returns"].values[:n_plot],
        name="Actual",
        line=dict(color="black"),
    ),
    row=1,
    col=1,
)

for model_name in models_to_plot:
    if model_name in results:
        fig.add_trace(
            go.Scatter(
                x=list(range(n_plot)),
                y=results[model_name]["predictions"][:n_plot],
                name=model_name,
                line=dict(dash="dot"),
            ),
            row=1,
            col=1,
        )

# %%
# 直方图
fig.add_trace(
    go.Histogram(x=test["returns"].values, name="Actual", opacity=0.5, nbinsx=50),
    row=2,
    col=1,
)
fig.add_trace(
    go.Histogram(x=results["AR(1)"]["predictions"], name="AR(1) Pred", opacity=0.5, nbinsx=50),
    row=2,
    col=1,
)

fig.update_layout(height=500, title_text="ARIMA Baseline: Predictions vs Actual", barmode="overlay")
fig.show()

# %% [markdown]
# **表格解读。** 在本次训练集/测试集切分中，AR(1) 得到较小的正 IC（约 +0.07），
# 是这里单资产 ARIMA 模型中的最高值。按 AIC 选择的最佳模型 `ARIMA(3, 0, 2)` 的
# IC 则变为小幅负值，AR(5) 也为负。这说明两个问题：较高的 AR/MA 阶数可能在样本内
# 过拟合，并损害样本外秩相关；AIC 最优模型也不等于 IC 最优模型。Naive (0) 与 Mean
# 基准输出常数预测，因此 IC 未定义（NaN）。它们只能作为 RMSE 基准，不能作为秩相关
# 基准。
#
# **ARIMA 难以预测本数据集收益率的原因**：
# 1. **自相关较低**：SPY 日收益率在多数滞后阶上的 ACF 与零没有统计显著差异，
#    可供 ARIMA 均值模型利用的线性结构很少
# 2. **异方差性**：方差随时间变化，常方差均值模型存在设定偏误；
#    `08_garch_volatility` 将使用 GARCH 处理这一问题
#
# **ARIMA 更适合以下序列**：
# - 具有趋势的序列，例如移动均值、累积指标
# - 具有显式或乘法季节模式的序列
# - 天气、销量等非金融时间序列

# %% [markdown]
# ## 13. 多标的 ARIMA 预测
#
# 处理全部标的，并汇总预测结果供后续章节使用。

# %%
print("\n" + "=" * 60)
print("MULTI-SYMBOL ARIMA FORECASTING")
print("=" * 60)


def run_arima_for_symbol(symbol: str) -> tuple[pl.DataFrame | None, dict]:
    """对单个标的运行 ARIMA 预测。

    返回预测 DataFrame 或 None，以及摘要字典。摘要始终包含标的代码和 `ic`；
    若跳过该标的，则 `ic` 为 NaN。
    """
    summary = {"symbol": symbol, "n_predictions": 0, "ic": float("nan"), "status": "ok"}

    symbol_df = get_symbol_data(symbol)
    if len(symbol_df) < 252:
        summary["status"] = "insufficient_data"
        return None, summary

    test_start_dt = pd.Timestamp(TEST_START)
    train_data = symbol_df[symbol_df.index < test_start_dt]
    test_data = symbol_df[symbol_df.index >= test_start_dt]

    if len(train_data) < 100 or len(test_data) < 10:
        summary["status"] = "insufficient_split"
        return None, summary

    try:
        model = ARIMA(train_data["returns"], order=(1, 0, 0))
        fit = model.fit()
        preds = fit.forecast(steps=len(test_data))
    except (ValueError, np.linalg.LinAlgError) as exc:
        summary["status"] = f"fit_failed: {type(exc).__name__}"
        return None, summary

    ic = pooled_ic(test_data["returns"].values, preds.values)
    summary["n_predictions"] = len(test_data)
    summary["ic"] = ic

    pred_df = pl.DataFrame(
        {
            "timestamp": test_data.index.values,
            "symbol": symbol,
            "y_true": test_data["returns"].values,
            "y_pred": preds.values,
            "model_id": "arima_ar1",
            "fold_id": 0,
            "horizon": "1d",
            "dataset": "etf",
        }
    )
    return pred_df, summary


# 处理全部标的
all_predictions = []
symbol_summaries = []
print(f"Processing {len(SYMBOLS)} symbols...")

for symbol in SYMBOLS:
    pred_df, summary = run_arima_for_symbol(symbol)
    symbol_summaries.append(summary)
    if pred_df is not None:
        all_predictions.append(pred_df)

ic_summary_df = pd.DataFrame(symbol_summaries)
display(ic_summary_df.sort_values("ic", ascending=False, na_position="last"))

# 合并预测结果
if all_predictions:
    multi_symbol_df = pl.concat(all_predictions)
    print(
        f"Total predictions: {len(multi_symbol_df):,} rows across {len(all_predictions)} symbols. "
        f"Mean IC: {ic_summary_df['ic'].mean():+.4f}, "
        f"share positive: {(ic_summary_df['ic'] > 0).mean():.1%}"
    )
else:
    multi_symbol_df = pl.DataFrame()
    print("No predictions generated")

# %% [markdown]
# ## 14. 保存预测结果供后续章节使用
#
# 输出标准化预测文件，供跨模型比较。
# Schema：date、asset、y_true、y_pred、model_id、fold_id、horizon、dataset

# %%
# 保存 ARIMA 预测
MODEL_DIR = get_case_study_dir("etfs") / "models" / "time_series"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

if len(multi_symbol_df) > 0:
    output_path = MODEL_DIR / "arima_predictions.parquet"
    multi_symbol_df.write_parquet(output_path)
    print(f"Saved multi-symbol predictions to {output_path}")
    print(f"  Shape: {multi_symbol_df.shape}")
    print(f"  Assets: {multi_symbol_df['symbol'].n_unique()}")
    print(
        f"  Date range: {multi_symbol_df['timestamp'].min()} to {multi_symbol_df['timestamp'].max()}"
    )
else:
    print("WARNING: No predictions to save")

print("ARIMA baseline demonstration complete")
