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
# <a id="trade-shap-diagnostics-model-to-trading-feedback"></a>
#
# # 交易 SHAP 诊断：模型到交易的反馈
# **Docker 镜像**：`ml4t`
#
# **目的**：演示 `TradeShapAnalyzer` 的工作流程：对表现最差的交易进行 SHAP 分解和聚类，将事后发现的交易失败转化为可执行的模型改进假设。
#
# **学习目标**：
# 1. 根据拟合后的模型构建交易记录和对齐的 SHAP 解释。
# 2. 端到端运行 `TradeShapAnalyzer.explain_worst_trades()`。
# 3. 解读聚类后的错误模式以及库生成的假设。
# 4. 将 SHAP 驱动的诊断与特征工程或市场状态决策联系起来。
#
# **教材对应内容**：§19.5（因子、行业和宏观暴露的拆解）中的“交易级 SHAP 作为诊断工具”。
#
# **前置要求**：熟悉 SHAP 值（Lundberg & Lee 2017）、横截面特征上的梯度提升，以及 ML4T 交易记录约定
# (`ml4t.diagnostic.integration.backtest_contract.TradeRecord`)。
#
# **数据**：真实的 SPY 日度 OHLCV（`load_etfs`）与固定的本地 FRED 快照（`load_macro`：10Y-2Y 收益率曲线斜率和基于 VIX 的波动率状态）合并。
# 预测下一个交易日的 SPY 收益前，预测变量滞后一个交易日。该宏观快照是最终版本，而非当时可得的数据版本，因此这只是一个诊断性教学示例，不能视为无偏的宏观回测。

# %% [markdown]
# <a id="setup"></a>
#
# ## 环境设置

# %%
"""将交易结果与其决策时点的 SHAP 解释关联起来。"""

import lightgbm as lgb
import numpy as np
import pandas as pd
import plotly.express as px
import polars as pl
import shap
from IPython.display import Markdown, display
from ml4t.diagnostic.config import TradeConfig
from ml4t.diagnostic.config.trade_analysis_config import ExtractionSettings
from ml4t.diagnostic.evaluation import TradeAnalysis, TradeShapAnalyzer
from ml4t.diagnostic.integration.backtest_contract import TradeRecord

from data import load_etfs, load_macro
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# %% tags=["parameters"]
START_DATE = "2006-01-01"
END_DATE = "2025-12-31"
N_ESTIMATORS = 100
MAX_BIN = 255
TRAIN_FRACTION = 0.70
WORST_N = 20
MIN_EXPECTED_RETURN_BPS = 5
STRESS_VIX_LEVEL = 25
MOMENTUM_WINDOW = 20
VOLATILITY_WINDOW = 20
VOLUME_WINDOW = 60
SEED = 42
LGB_DEVICE = "cpu"

# %%
FEATURE_COLS = ["momentum", "volatility", "volume_zscore", "regime", "yield_slope"]
LABEL_HORIZON = 1
MIN_EXPECTED_RETURN = MIN_EXPECTED_RETURN_BPS / 10_000

# %%
set_global_seeds(SEED)

# %% [markdown]
# 各项设置的作用：
#
# - `TRAIN_FRACTION` 按时间顺序划分样本。边界之前的所有数据用于拟合模型；边界之后的所有数据用于运行诊断，模型从未见过这些数据。
# - `MIN_EXPECTED_RETURN_BPS` 是开仓前预测值必须超过的门槛。没有它时，每个预测值略高于零的交易日都会变成一笔交易，最差交易分析也会塞满无人会实际开仓的仓位。该门槛代替 `18_transaction_costs` 所衡量的成本；此处并未实际计入那些成本。
# - `WORST_N` 是 SHAP 分析拆解的亏损交易数量。数量要足够少，便于逐个解读每个聚类；也要足够多，以便形成聚类。
# - `STRESS_VIX_LEVEL` 是波动率指数水平的阈值；高于该值的交易日会被标记为压力状态，作为 `regime` 特征。这是一个整数值，而非拟合得出的边界。
# - `MOMENTUM_WINDOW`、`VOLATILITY_WINDOW` 和 `VOLUME_WINDOW` 是计算三个价格衍生特征时使用的回看窗口。
# - `N_ESTIMATORS` 限制模型容量，`MAX_BIN` 表示每个特征在运行分裂搜索前划分的桶数；255 是 LightGBM 自身的默认值。
# - `LGB_DEVICE` 指定 LightGBM 使用的后端。这里设为 `cpu`，所有安装都支持该值；拟合后还会核对已拟合 booster 的后端是否与此设置一致。

# %% [markdown]
# <a id="1-build-a-real-single-asset-feature-panel"></a>
#
# ## 1. 构建真实的单资产特征面板
#
# 我们将真实 OHLCV 数据与真实宏观特征合并，构建 SPY 单资产特征面板，并训练 LGBM 回归器预测下一交易日的收益。面板只包含一个资产（每个时间戳一行），使 `TradeShapAnalyzer` 的对齐关系明确：每笔交易恰好对应一个待关联的 SHAP 向量。实际应用中，可传入带有 `(timestamp, symbol)` 复合键的多资产面板，也可在调用分析器前预先汇总为每笔交易一行。所有预测变量都滞后一个交易日。因此，收盘时点 $t$ 的信号使用截至 $t-1$ 收盘的信息，标签则是从 $t$ 收盘到下一个交易日收盘的收益。

# %%
# 加载范围受限且无重复的 SPY 面板，以及所需的两个宏观字段。
spy = load_etfs(symbols=["SPY"], start_date=START_DATE, end_date=END_DATE).sort("timestamp")
macro = load_macro(series=["t10y2y", "vixcls"], start_date=START_DATE, end_date=END_DATE).sort(
    "timestamp"
)
macro = macro.rename({column: column.lower() for column in macro.columns})
macro = macro.select(
    "timestamp",
    yield_slope="t10y2y",
    regime=(pl.col("vixcls") > STRESS_VIX_LEVEL).cast(pl.Int8),
)
assert spy.n_unique(["symbol", "timestamp"]) == spy.height
assert macro["timestamp"].n_unique() == macro.height

# %% [markdown]
# 该转换为交易账本保留实际入场价和下一交易日退出价，直接根据这两个价格计算前向标签，然后将所有预测变量滞后一个交易日，再删除不完整行。

# %%
features_df = (
    spy.with_columns(
        _ret=pl.col("close").pct_change(),
        exit_timestamp=pl.col("timestamp").shift(-1),
        exit_price=pl.col("close").shift(-1),
    )
    .with_columns(
        momentum=(pl.col("close") / pl.col("close").shift(MOMENTUM_WINDOW) - 1),
        volatility=pl.col("_ret").rolling_std(VOLATILITY_WINDOW),
        volume_zscore=(
            (pl.col("volume") - pl.col("volume").rolling_mean(VOLUME_WINDOW))
            / pl.col("volume").rolling_std(VOLUME_WINDOW)
        ),
        fwd_return=(pl.col("exit_price") / pl.col("close") - 1),
    )
    .join_asof(macro, on="timestamp", strategy="backward")
    .with_columns(pl.col(FEATURE_COLS).shift(1))
    .select(
        pl.col("timestamp").cast(pl.Datetime("us")),
        pl.col("exit_timestamp").cast(pl.Datetime("us")),
        pl.col("close").alias("entry_price"),
        "exit_price",
        "fwd_return",
        *FEATURE_COLS,
    )
    .drop_nulls()
    .sort("timestamp")
)

# %% tags=["results"]
np.testing.assert_allclose(
    features_df["fwd_return"],
    features_df["exit_price"] / features_df["entry_price"] - 1,
    rtol=0,
    atol=1e-15,
)
assert features_df["timestamp"].n_unique() == features_df.height
assert features_df["exit_timestamp"].n_unique() == features_df.height
assert features_df.select((pl.col("exit_timestamp") > pl.col("timestamp")).all()).item()

display(
    Markdown(
        f"The lagged feature panel contains **{features_df.height:,} sessions** from "
        f"{features_df['timestamp'].min().date()} through {features_df['timestamp'].max().date()}. "
        "Each row carries its exact next-market-session exit timestamp."
    )
)

# %% [markdown]
# <a id="2-train-ml-model"></a>
#
# ## 2. 训练机器学习模型
#
# 按时间顺序设置边界，将模型拟合样本与诊断样本分开。由于每个标签跨越一个交易日，因此会剔除测试边界之前的那一行：该行的收益区间终止于测试集的首个决策日期。

# %%
features_df = features_df.sort("timestamp")
split_idx = int(len(features_df) * TRAIN_FRACTION)
train_df = features_df[: split_idx - LABEL_HORIZON]
embargo_df = features_df[split_idx - LABEL_HORIZON : split_idx]
test_df = features_df[split_idx:]
assert embargo_df.height == LABEL_HORIZON
assert train_df["exit_timestamp"].max() < test_df["timestamp"].min()

X_train = train_df.select(FEATURE_COLS).to_numpy()
y_train = train_df["fwd_return"].to_numpy()
X_test = test_df.select(FEATURE_COLS).to_numpy()
y_test = test_df["fwd_return"].to_numpy()

# %% [markdown]
# LightGBM 使用单个 CPU 线程拟合，且所有随机种子均固定，因此提升树能够按位复现：每次运行都会得到相同的预测、交易和 SHAP 向量。这是后端的属性，而非随机种子的属性——即使使用相同种子进行 CUDA 拟合，也无法得到这种复现性，因为直方图归约会随 GPU 的调度顺序而变化。若请求当前 LightGBM 未编译支持的后端，`fit()` 会直接报错，而不会悄悄替换成其他后端；因此，下方断言并非在捕捉回退行为：它会读取 booster 实际保留的设备设置，否则请求值若未生效便无从发现。

# %% tags=["results"]
model = lgb.LGBMRegressor(
    n_estimators=N_ESTIMATORS,
    max_depth=3,
    learning_rate=0.1,
    max_bin=MAX_BIN,
    device_type=LGB_DEVICE,
    random_state=SEED,
    data_random_seed=SEED,
    feature_fraction_seed=SEED,
    bagging_seed=SEED,
    n_jobs=1,
    verbose=-1,
)
model.fit(X_train, y_train)
fitted_device = str(model.booster_.params.get("device_type", "")).lower()
assert fitted_device == LGB_DEVICE, (
    f"LightGBM device mismatch: required {LGB_DEVICE}, observed {fitted_device or 'unset'}"
)

predictions = model.booster_.predict(X_test)
display(
    Markdown(
        f"LightGBM fits **{len(X_train):,} training rows** on {fitted_device.upper()} "
        f"and diagnoses **{len(X_test):,} later rows**. The one-session purge ends training "
        f"labels before the test boundary at {test_df['timestamp'].min().date()}."
    )
)

# %% [markdown]
# <a id="3-construct-model-directed-trade-records"></a>
#
# ## 3. 构建模型指引的交易记录
#
# 第 $t$ 个交易日的收盘市价单由截至 $t-1$ 的预测变量决定。预测值必须超过固定的执行成本与噪声缓冲，才会在第 $t$ 日收盘时买入 100 股；在这个单日持有示例中，更小的正预测值在经济意义上可以忽略。交易在下一个实际观测到的市场收盘时退出。使用精确时间戳可避免对周末和节假日作日历天数假设。

# %%
entry_timestamps = test_df["timestamp"].to_list()
exit_timestamps = test_df["exit_timestamp"].to_list()
entry_prices = test_df["entry_price"].to_numpy()
exit_prices = test_df["exit_price"].to_numpy()
test_returns = y_test
SYMBOL = "SPY"
QUANTITY = 100

# %%
trade_dicts = []
for row_id, (entry_time, exit_time, entry_price, exit_price, pred, actual) in enumerate(
    zip(
        entry_timestamps,
        exit_timestamps,
        entry_prices,
        exit_prices,
        predictions,
        test_returns,
        strict=True,
    )
):
    if pred > MIN_EXPECTED_RETURN:
        pnl = (exit_price - entry_price) * QUANTITY
        trade_dicts.append(
            {
                "row_id": row_id,
                "entry_time": entry_time,
                "exit_time": exit_time,
                "symbol": SYMBOL,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": pnl,
                "return": actual,
                "predicted_return": pred,
            }
        )

# %%
trade_records = [
    TradeRecord(
        timestamp=trade["exit_time"],
        symbol=trade["symbol"],
        entry_price=float(trade["entry_price"]),
        exit_price=float(trade["exit_price"]),
        pnl=float(trade["pnl"]),
        duration=trade["exit_time"] - trade["entry_time"],
        direction="long",
        quantity=QUANTITY,
        entry_timestamp=trade["entry_time"],
        metadata={
            "row_id": trade["row_id"],
            "predicted_return": float(trade["predicted_return"]),
            "actual_return": float(trade["return"]),
        },
    )
    for trade in trade_dicts
]

# %% tags=["results"]
trades_df = pl.DataFrame(trade_dicts)
winning_trades = int((trades_df["pnl"] > 0).sum())
losing_trades = int((trades_df["pnl"] < 0).sum())
flat_trades = trades_df.height - winning_trades - losing_trades
display(
    Markdown(
        f"Forecasts above the fixed **{MIN_EXPECTED_RETURN_BPS} bp buffer** produce "
        f"**{trades_df.height:,} long trades**: "
        f"**{winning_trades:,} profitable**, **{losing_trades:,} at a loss**, and "
        f"**{flat_trades:,} flat**."
    )
)

# %% [markdown]
# <a id="4-identify-worst-trades-with-tradeanalysis"></a>
#
# ## 4. 使用 TradeAnalysis 识别最差交易
#
# TradeAnalysis 会提取表现最差的交易，以供诊断。

# %%
analyzer = TradeAnalysis(trade_records)
worst_trades = analyzer.worst_trades(n=WORST_N)
assert len(worst_trades) == min(WORST_N, len(trade_records))
assert all(
    left.pnl <= right.pnl for left, right in zip(worst_trades, worst_trades[1:], strict=False)
)

worst_summary = pl.DataFrame(
    [
        {
            "rank": i,
            "entry": trade.entry_timestamp,
            "symbol": trade.symbol,
            "pnl_usd": round(trade.pnl, 2),
            "return_pct": round(trade.return_pct * 100, 2),
        }
        for i, trade in enumerate(worst_trades[:5], 1)
    ]
)
worst_summary

# %% [markdown]
# <a id="5-compute-decision-time-shap-values"></a>
#
# ## 5. 计算决策时点的 SHAP 值
#
# TreeSHAP 会解释每个诊断样本对应的模型输出。加法校验会检查基准值与特征贡献之和能否还原每个预测值。为了与库的接口对齐，每个入场特征向量都以其交易的精确退出时间戳为索引，因为集成约定中 `TradeRecord.timestamp` 表示退出时间。

# %% tags=["results"]
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
expected_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])
np.testing.assert_allclose(
    expected_value + shap_values.sum(axis=1),
    predictions,
    rtol=1e-7,
    atol=1e-9,
)
assert shap_values.shape == X_test.shape

test_features = test_df.select(pl.col("exit_timestamp").alias("timestamp"), *FEATURE_COLS)
assert test_features["timestamp"].n_unique() == test_features.height
display(
    Markdown(
        f"TreeSHAP reconstructs all **{shap_values.shape[0]:,} predictions** across "
        f"**{shap_values.shape[1]} features** within numerical tolerance."
    )
)

# %% [markdown]
# <a id="6-run-tradeshapanalyzer"></a>
#
# ## 6. 运行 TradeShapAnalyzer
#
# 现在将 SHAP 解释与交易结果关联起来。

# %%
config = TradeConfig(
    extraction=ExtractionSettings(n_worst=WORST_N),
)

shap_analyzer = TradeShapAnalyzer(
    model=model,
    features_df=test_features,
    shap_values=shap_values,
    config=config,
)
assert shap_analyzer.feature_names == FEATURE_COLS

# %% [markdown]
# <a id="7-full-pipeline-explain_worst_trades"></a>
#
# ## 7. 完整流程：explain_worst_trades()
#
# `explain_worst_trades()` 通过一次调用运行完整的 SHAP 诊断流程：对齐时间戳、提取 SHAP 向量、聚类模式、描述聚类特征并生成假设。

# %% tags=["results"]
result = shap_analyzer.explain_worst_trades(worst_trades)
assert result.n_trades_analyzed == len(worst_trades)
assert result.n_trades_explained == len(worst_trades)
assert result.n_trades_failed == 0
display(
    Markdown(
        f"All **{result.n_trades_explained} worst trades** align to their decision-time SHAP "
        f"vectors. The library returns **{len(result.error_patterns)} algorithmic hierarchical "
        "clusters**, then annotates them with separation scores and corrected feature tests."
    )
)

# %% [markdown]
# <a id="8-inspect-individual-explanations"></a>
#
# ## 8. 检查单笔交易的解释
#
# 每项解释都通过库提供的稳定交易 ID 关联回对应交易，绝不按列表位置匹配。即使分析器返回重新排序的子集，PnL、预测值、入场信息和 SHAP 值也仍与同一笔已完成交易绑定。

# %%
worst_by_id = {f"{trade.symbol}_{trade.timestamp.isoformat()}": trade for trade in worst_trades}
assert set(worst_by_id) == {explanation.trade_id for explanation in result.explanations}
feature_rows_by_exit = {
    row["timestamp"]: np.array([row[feature] for feature in FEATURE_COLS])
    for row in test_features.iter_rows(named=True)
}

explanation_rows = []
for explanation in result.explanations:
    trade = worst_by_id[explanation.trade_id]
    metadata = trade.metadata or {}
    np.testing.assert_allclose(
        np.array([explanation.feature_values[feature] for feature in FEATURE_COLS]),
        feature_rows_by_exit[trade.timestamp],
        rtol=0,
        atol=0,
    )
    explanation_rows.append(
        {
            "trade_id": explanation.trade_id,
            "entry_time": trade.entry_timestamp,
            "exit_time": trade.timestamp,
            "pnl": trade.pnl,
            "predicted_return": metadata["predicted_return"],
            "actual_return": metadata["actual_return"],
            "top_feature": explanation.top_features[0][0],
            "top_shap": explanation.top_features[0][1],
        }
    )

explanation_df = pl.DataFrame(explanation_rows).sort("actual_return")
explanation_df.head(5)

# %% [markdown]
# <a id="9-error-pattern-clustering"></a>
#
# ## 9. 错误模式聚类
#
# 库会对归一化的 SHAP 向量进行层次聚类，以发现反复出现的错误模式。算法返回的每个聚类都会被描述并报告。分离度分数和经过错误发现率校正的特征检验用于诊断和注释，而不是用于决定是否报告或拒绝某个聚类的门槛。如果没有任何受检特征达到显著性，描述器会改用排名最高的特征来构建说明。

# %%
if result.error_patterns:
    pattern_summary = pl.DataFrame(
        [
            {
                "cluster": pattern.cluster_id,
                "trades": pattern.n_trades,
                "separation": pattern.separation_score,
                "distinctiveness": pattern.distinctiveness,
                "hypothesis": pattern.hypothesis,
            }
            for pattern in result.error_patterns
        ]
    )
    display(pattern_summary)
else:
    display(
        Markdown(
            f"With **{len(result.explanations)} explained worst trades**, the pipeline returned no "
            "error pattern because clustering did not run or raised a clustering error. This does "
            "not represent rejection by a statistical or separation threshold."
        )
    )

# %% [markdown]
# <a id="10-visualize-prediction-failures"></a>
#
# ## 10. 可视化预测失败
#
# 分组柱状图比较表现最差的十笔交易的预测值和实际结果，同时避免小幅正预测值被大得多的亏损压缩得难以辨认。

# %%
explanation_pd = explanation_df.to_pandas()
explanation_pd["predicted_pct"] = explanation_pd["predicted_return"] * 100
explanation_pd["actual_pct"] = explanation_pd["actual_return"] * 100
worst_miss = explanation_pd.loc[
    (explanation_pd["actual_pct"] - explanation_pd["predicted_pct"]).idxmin()
]
forecast_plot = explanation_pd.nsmallest(10, "actual_pct").copy()
forecast_plot["trade_label"] = [
    f"#{rank:02d} | {entry_time:%Y-%m-%d}"
    for rank, entry_time in enumerate(forecast_plot["entry_time"], 1)
]
forecast_long = forecast_plot.melt(
    id_vars=["trade_label", "pnl"],
    value_vars=["predicted_pct", "actual_pct"],
    var_name="series",
    value_name="return_pct",
)
forecast_long["series"] = forecast_long["series"].map(
    {"predicted_pct": "Predicted", "actual_pct": "Realized"}
)
entry_order = forecast_plot.sort_values("actual_pct", ascending=False)["trade_label"].tolist()

# %%
fig = px.bar(
    forecast_long,
    x="return_pct",
    y="trade_label",
    color="series",
    orientation="h",
    barmode="group",
    color_discrete_map={"Predicted": COLORS["blue"], "Realized": COLORS["amber"]},
    category_orders={"trade_label": entry_order},
    title="Every worst trade was forecast to rise and every one fell",
    labels={
        "return_pct": "Next-session return (%)",
        "trade_label": "",
        "series": "Return",
    },
)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_dash="dot")
fig.update_yaxes(automargin=True)
fig.update_layout(
    height=520,
    margin=dict(l=150, r=30, t=85, b=55),
    legend=dict(orientation="h", y=1.08),
)
show_plotly_with_alt(
    fig,
    "Paired horizontal bars per worst trade, forecast against realized next-session return. Every forecast bar points positive and every realized bar points negative, by varying amounts.",
)

# %% [markdown]
# <a id="11-inspect-attribution-variability"></a>
#
# ## 11. 检查归因的变异性
#
# 带符号的 SHAP 分布同时展示贡献方向及不同交易之间的离散程度。特征按平均绝对贡献排序；数值以预测的下一交易日收益基点表示。

# %%
shap_vectors = shap_analyzer.extract_shap_vectors(result.explanations, normalization=None)
mean_abs_shap = np.abs(shap_vectors).mean(axis=0)
feature_order = [FEATURE_COLS[index] for index in np.argsort(mean_abs_shap)[::-1]]
dominant_feature = feature_order[0]

shap_long = pd.DataFrame(shap_vectors, columns=FEATURE_COLS).melt(
    var_name="feature", value_name="shap_value"
)
shap_long["shap_bps"] = shap_long["shap_value"] * 10_000
fig = px.box(
    shap_long,
    x="shap_bps",
    y="feature",
    category_orders={"feature": feature_order},
    points="all",
    title="Which feature drove each losing forecast, and how consistently",
    labels={"shap_bps": "SHAP contribution to predicted return (bps)", "feature": "Feature"},
)
fig.update_traces(marker_color=COLORS["blue"], line_color=COLORS["blue"], opacity=0.75)
fig.add_vline(x=0, line_color=COLORS["neutral"], line_dash="dash")
fig.update_layout(height=470, showlegend=False)
show_plotly_with_alt(
    fig,
    "Box plots of SHAP contribution per feature across the worst trades, with individual points overlaid and a dashed line at zero. Several features straddle zero, so their contributions ran in both directions across the failures.",
)

# %% [markdown]
# 预测与结果之间的差值表明，这些入选交易确实是模型失误，而不只是 PnL 较低的交易。带符号的分布随后展示了哪些特征驱动了各项预测，以及这些贡献在不同失误交易之间有多不稳定。SHAP 仍是预测归因，而非因果解释。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结

# %% tags=["results"]
top_feature_counts = explanation_df.group_by("top_feature").len().sort("len", descending=True)
top_feature_name = top_feature_counts["top_feature"][0]
top_feature_trades = top_feature_counts["len"][0]
display(
    Markdown(
        f"Of the {len(result.explanations)} worst trades explained, **{top_feature_name}** was the "
        f"largest absolute contributor on **{top_feature_trades}**. The pipeline grouped them into "
        f"**{len(result.error_patterns)} clusters**. The trades came from "
        f"**{trades_df.height:,} model-directed longs**, of which "
        f"**{losing_trades:,}** lost money."
    )
)

# %% [markdown]
# 1. **解释应对应决策，而非结果所在的行。** 一笔交易的 SHAP 向量必须来自模型开仓时实际看到的特征。按退出日期关联，或在已删除不同数据行的两个数据框之间按行号关联，会得到另一项决策的解释，却不会触发任何报错。
#
# 2. **先筛掉无人会实际执行的交易，再判断哪些交易最差。** 若没有最低预期收益门槛，每个预测值略高于零的交易日都会变成一笔交易，最差交易分析也会塞满原本不会开仓的仓位。此处的缓冲代替成本；如果计入 `18_transaction_costs` 中的真实成本，可筛掉更多交易。
#
# 3. **既要看归因的离散程度，也要看平均值。** 在一组失误交易中，某个特征的 SHAP 绝对值均值可能最大，但它在组内不同交易中的贡献方向可能相反。此时，平均值所指出的特征并不对应单一的失误机制，因此这里绘制带符号的分布，而不是均值柱状图。
#
# 4. **SHAP 归因的是预测，而非结果。** 它拆解模型如何根据所接收的输入进行计算。它不能说明某个特征导致了亏损，也不能说明模型对该特征的赋权有误；它看不到从未作为特征输入的变量，而这通常正是多笔交易同时失误的原因。
#
# 5. **失误聚类是待检验的假设，不是发现结论。** 无论输入什么向量集合，流程都会返回聚类。只有当某个聚类对应可明确命名的因素——某种市场状态、数据问题或缺失特征——它才值得采取行动；而这项核验要在聚类流程之外完成。
#
# 6. **可复现性取决于后端，而非随机种子。** 这些模型拟合使用单个 CPU 线程且固定所有随机种子，因此可以按位复现。相同代码在 CUDA 版本上只能复现结论，不能保证数值逐位一致，因为直方图归约取决于显卡完成运算的顺序。任何依赖预测值末位数字的内容——例如缓存的解释或交易集合的哈希——都必须明确当前使用的是哪种后端。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 一个资产、一个方向、持有一个交易日。每笔交易都是隔夜持有的 SPY 多头，因此失误聚焦于隔夜推动 SPY 变动的因素，而非投资组合会面临的各种情况。
# - 宏观输入来自最终快照，而非当时可用的数据版本。收益率曲线斜率和波动率指数都很少修订，但该面板并非时点数据，不能据此得出任何宏观结论。
# - 未计入任何成本。预期收益缓冲会筛掉预测值较小的交易，但它不是成本模型；620 笔隔夜往返交易的实际成本会远高于该缓冲所代表的水平。
# - 最差交易按实际亏损筛选，而亏损本身是结果。这样选出的交易既包含模型真正的失误，也包含模型判断正确但运气不佳的交易，SHAP 无法区分两者。
# - 市场状态特征使用了一个整数波动率指数阈值。若改用其他水平，就会得到不同的特征，并可能形成不同的聚类。
#
# **前一节**：`04_factor_exposure` 拆解投资组合层面的因子风险和收益。
#
# **下一节**：`06_stress_testing` 将从诊断单笔交易转向考察投资组合在特定危机中的表现。
#
# **教材对应内容**：第 19 章第 19.5 节。
