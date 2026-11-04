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
# <a id="arima-as-a-feature-extractor"></a>
#
# # 将 ARIMA 用作特征提取器
#
# **第 9 章 | 第 9.3 节**
#
# **Docker 镜像**：`ml4t`
#
# ARIMA 通常作为预测模型介绍，并根据预测准确性进行评估。本 Notebook 用法不同：预测值不是答案，而是
# 一列**特征**，每个交易时段一个数值，供后续模型与其他特征一同读取。因此验证重点也随之改变。我们
# 不要求预测值准确，而要求该列能够在标记日期当天计算、随时间变化，且所含信息未在其他特征列中出现。
#
# **学习目标**
#
# - 阅读 ACF 和 PACF，为此类模型提出阶数，再通过网格上的信息准则验证该建议。
# - 解释为何多步预测会收敛到常数，以及为何这会使其无论准确度如何，都不适合作为特征列。
# - 使用较早数据块上拟合的参数对序列进行滤波，构造随时间变化的一步预测，并说明该方法为何具有因果性。
# - 分别在一个资产和一百个资产上衡量特征价值，并解读结果分布，而非只看单一数值。
#
# **书中对应内容**
#
# 第 9 章第 9.3 节（波动率特征）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics`，了解平稳性、ACF 和 Ljung-Box 检验。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""将 ARIMA 用作特征提取器：把一步预测作为特征列，而不是答案。"""

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.diagnostic.evaluation.autocorrelation import analyze_autocorrelation
from ml4t.diagnostic.metrics import pooled_ic
from plotly.subplots import make_subplots
from scipy.stats import ConstantInputWarning
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, pacf

from case_studies.utils.temporal import arima_one_step_forecast
from data import load_etfs
from utils.reproducibility import set_global_seeds
from utils.style import COLORS, show_plotly_with_alt

# statsmodels 每次拟合时都会警告日期索引没有声明频率。交易日无法声明固定频率，本例的模型按位置索引，
# 因此该提示会对每个标的重复出现。
warnings.filterwarnings("ignore", category=ValueWarning, module="statsmodels.tsa.base.tsa_model")
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels.tsa.base.tsa_model")
# 常数预测值与任何数据都不存在排序相关性。下表有意保留会产生常数预测的阶数，使结果显示为 NaN；
# 此警告也会在每次此类调用中重复出现。
warnings.filterwarnings(
    "ignore", category=ConstantInputWarning, module="ml4t.diagnostic.metrics.ic"
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-12-01"
TEST_START = "2024-01-01"
MAX_SYMBOLS = 0  # 设为 0 时读取面板内的全部标的
SEED = 42

# %%
set_global_seeds(SEED)

# %% [markdown]
# <a id="the-data"></a>
#
# ## 数据
#
# ETF 面板按 `TEST_START` 切分为训练数据块和仅用于读取的测试数据块。正文示例使用一个标的，最后的
# 实证分析使用整个面板，因为单个标的的结果只是一次抽样。

# %%
DEMONSTRATION_SYMBOL = "SPY"

etfs = (
    load_etfs()
    .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
    .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
)
symbols = etfs["symbol"].unique().sort().to_list()
if MAX_SYMBOLS > 0:
    symbols = symbols[:MAX_SYMBOLS]


def symbol_frame(symbol: str) -> pd.DataFrame:
    """返回单个标的的收盘价和收益，并按交易时段索引，符合 statsmodels 的输入要求。"""
    frame = (
        etfs.filter(pl.col("symbol") == symbol)
        .sort("timestamp")
        .with_columns(returns=pl.col("close").pct_change())
        .drop_nulls()
        .select(["timestamp", "close", "returns"])
        .to_pandas()
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame.set_index("timestamp")


spy = symbol_frame(DEMONSTRATION_SYMBOL)
split_at = pd.Timestamp(TEST_START)
train, test = spy[spy.index < split_at], spy[spy.index >= split_at]

print(f"Panel: {len(symbols)} symbols, {etfs.height:,} rows")
print(f"{DEMONSTRATION_SYMBOL}: {len(train):,} training sessions to {train.index.max().date()}")
print(f"{DEMONSTRATION_SYMBOL}: {len(test):,} test sessions from {test.index.min().date()}")

# %% [markdown]
# <a id="what-the-model-is-fitted-to"></a>
#
# ## 模型拟合对象
#
# ARIMA 有三个阶数。**自回归**阶数 $p$ 表示纳入多少个序列滞后值；**移动平均**阶数 $q$ 表示纳入
# 多少个过去冲击；**差分**阶数 $d$ 表示在应用前两种结构之前，对序列进行差分的次数。差分使该模型
# 能够应用于水平游走的序列，因此这类模型通常用于价格序列。
#
# 此处模型拟合的是收益，收益已经是对数价格的一阶差分，因此始终设 $d = 0$。下方通过 ADF 检验核验
# 这一设定；相关依据见 `01_visual_diagnostics`。

# %%
stationarity = pd.DataFrame(
    [
        {
            "series": name,
            "ADF statistic": adfuller(values.dropna(), autolag="AIC")[0],
            "ADF p-value": adfuller(values.dropna(), autolag="AIC")[1],
        }
        for name, values in [("close", spy["close"]), ("returns", spy["returns"])]
    ]
)
display(stationarity)

# %% [markdown]
# <a id="what-the-correlogram-proposes"></a>
#
# ## 相关图给出的阶数建议
#
# 自相关函数建议移动平均阶数，偏自相关函数建议自回归阶数：各自降至置信区间内时对应的滞后阶数，
# 就是其建议阶数。对日收益而言，两者几乎在所有滞后阶都位于区间内，因此建议采用很低的阶数；这也
# 初步说明了此处可供建模的规律有多少。

# %%
ACF_LAGS = 20


def correlogram(series: pd.Series, claim: str) -> go.Figure:
    """并列绘制 ACF 和 PACF，并标出柱形与零无法区分的区间。"""
    values = series.dropna()
    band = 1.96 / np.sqrt(len(values))

    figure = make_subplots(rows=1, cols=2, subplot_titles=("ACF", "PACF"))
    for column, estimates in enumerate(
        [acf(values, nlags=ACF_LAGS), pacf(values, nlags=ACF_LAGS)], start=1
    ):
        figure.add_trace(
            go.Bar(x=list(range(len(estimates))), y=estimates, marker_color=COLORS["blue"]),
            row=1,
            col=column,
        )
        for edge in (band, -band):
            figure.add_hline(
                y=edge, line_dash="dash", line_color=COLORS["neutral"], row=1, col=column
            )
        figure.update_xaxes(title_text="Lag, sessions", row=1, col=column)
    figure.update_yaxes(title_text="Correlation", row=1, col=1)
    figure.update_layout(title_text=claim, showlegend=False, height=340)
    return figure


show_plotly_with_alt(
    correlogram(
        spy["returns"],
        f"Daily {DEMONSTRATION_SYMBOL} returns carry almost no linear dependence"
        "<br><sup>Bars inside the dashed band are indistinguishable from zero at the five "
        "percent level</sup>",
    ),
    "Two bar charts side by side, the autocorrelation function and the partial "
    "autocorrelation function of daily returns at lags zero to twenty. Both start at one at "
    "lag zero and then sit close to zero, mostly inside the dashed confidence band, with a "
    "handful of bars reaching just outside it.",
)

# %%
suggestion = analyze_autocorrelation(spy["returns"].dropna().to_numpy())
print(f"Order suggested from the correlogram: {suggestion.suggested_arima_order}")

# %% [markdown]
# <a id="why-a-multi-step-forecast-cannot-be-a-feature"></a>
#
# ## 多步预测为何不能用作特征
#
# 生成测试期预测的直接做法，是拟合一次模型，再预测与测试期长度相同的步数。对于平稳模型，这样得到的
# 预测结果没有实用价值；这源于模型结构，而非拟合缺陷：没有新的观测数据作为条件时，$h$ 步预测就是
# 基于最后一个观测值的模型期望。对平稳过程而言，该期望会按几何速度衰减至无条件均值。经过几个预测步后，
# 所有预测值都会收敛到同一个数。
#
# 收敛速度取决于拟合得到的持久性，而不只是平稳性。因此，下方展示测试期首尾预测值、测试期整体预测
# 离散程度，并与该特征旨在跟踪的收益离散程度对比。单看尺度无法说明问题：即使预测值仅为目标值的
# 千分之一，也可以得到完全相同的交易时段排序。关键在于变化分布在哪里。几个预测步之后，这种预测
# 会反复输出一个数值，因此其少量变化仅集中在数据块开始的几个交易时段内，而整个数据块上的排序也由
# 这些时段决定。

# %%
static_fit = ARIMA(train["returns"], order=(1, 0, 0)).fit()
static_forecast = static_fit.forecast(steps=len(test)).to_numpy()

print(f"First five forecasts: {np.round(static_forecast[:5] * 100, 4)} percent")
print(f"Last five forecasts:  {np.round(static_forecast[-5:] * 100, 4)} percent")
print(f"Spread across the whole test period: {static_forecast.std() * 100:.2e} percent")
print(f"Spread of the returns it is meant to track: {test['returns'].std() * 100:.4f} percent")

# %% [markdown]
# <a id="the-forecast-that-does-vary"></a>
#
# ## 能够变化的预测
#
# 可用的版本是逐步预测：在每个交易时段，模型以截至该时段的全部观测为条件，预测下一期。有两种做法，
# 且都具有因果性。**滤波**固定训练数据块拟合得到的参数，再向前运行状态递推，因此测试观测不会影响
# 参数，且只需拟合一次。**在扩展窗口上重新拟合**则在每个时点根据此前的观测重新估计参数，因此每个
# 交易时段都要拟合一次，但参数能够随数据变化。本 Notebook 使用滤波，因为对一百个标的每天重拟合成本
# 较高，而且这么小的模型参数很少变化。若序列动态确实发生改变，才值得承担重拟合的成本。
#
# 共享实现函数 `arima_one_step_forecast` 之所以需要存在，是因为相邻的两个 API 调用执行不同操作。
# `apply(endog, refit=True)` 会根据传入的整个数组重新估计参数，这会导致在输出预测值的同一数据块上拟合；
# `forecast(h)` 会预测数据结束后的 $h$ 步，而不是沿着数据逐步滤波，因此返回指定数量的预测值，而非
# 每行一个预测。辅助函数显式传入 `refit=False`（也是当前默认值），并进一步检查参数确实没有变化，
# 因而上游若更改默认值会明确报错，而不会静默地把该列变为样本内拟合结果。

# %%
full_returns = spy["returns"].to_numpy()
one_step = arima_one_step_forecast(static_fit, full_returns)
one_step_test = one_step[len(train) :]

print(
    f"Spread of the one-step forecasts over the test period: {one_step_test.std() * 100:.4f} percent"
)
print(
    f"Spread of the multi-step forecasts, for comparison: {static_forecast.std() * 100:.2e} percent"
)

# %%
figure = make_subplots(
    rows=2,
    cols=1,
    subplot_titles=(
        "The multi-step forecast settles; the one-step forecast tracks",
        "One is a spike, the other has a distribution",
    ),
    vertical_spacing=0.12,
)

sessions = test.index[: min(120, len(test))]
for name, values, color in [
    ("Realized return", test["returns"].to_numpy(), COLORS["neutral"]),
    ("One-step forecast", one_step_test, COLORS["blue"]),
    ("Multi-step forecast", static_forecast, COLORS["copper"]),
]:
    figure.add_trace(
        go.Scatter(x=sessions, y=values[: len(sessions)] * 100, name=name, line=dict(color=color)),
        row=1,
        col=1,
    )

for name, values, color in [
    ("Realized return", test["returns"].to_numpy(), COLORS["neutral"]),
    ("One-step forecast", one_step_test, COLORS["blue"]),
]:
    figure.add_trace(
        go.Histogram(
            x=values * 100, name=name, opacity=0.55, nbinsx=50, marker_color=color, showlegend=False
        ),
        row=2,
        col=1,
    )

figure.update_xaxes(title_text="Session", row=1, col=1)
figure.update_yaxes(title_text="Percent", row=1, col=1)
figure.update_xaxes(title_text="Daily return, percent", row=2, col=1)
figure.update_yaxes(title_text="Count", row=2, col=1)
figure.update_layout(
    height=560, barmode="overlay", title_text="Only one of the two forecasts is a column"
)
show_plotly_with_alt(
    figure,
    "Two stacked panels. The top draws the realized daily returns against two forecasts "
    "over the first months of the test period: the multi-step forecast is a flat line, "
    "while the one-step forecast moves with the returns at a much smaller amplitude. The "
    "bottom overlays the histogram of realized returns with the histogram of the one-step "
    "forecasts, which is far narrower and centred near zero.",
)

# %% [markdown]
# <a id="choosing-the-order"></a>
#
# ## 选择阶数
#
# 下方网格拟合多组较低的自回归阶数和移动平均阶数，并报告 **Akaike 信息准则**。该准则依据似然评价
# 拟合效果，同时对每个参数增加惩罚；通常选择分数最低的模型。
#
# 网格还会记录优化器是否收敛。相关提示为 `ConvergenceWarning`，应当捕获并显示，而非屏蔽：从未收敛
# 的拟合计算出的准则值，只是优化器停止位置附近的数值，并非它要寻找的极值。若与已收敛拟合进行比较，
# 两者排序依据不同。

# %%
AR_ORDERS, MA_ORDERS = range(4), range(3)


def fit_recording_convergence(series: pd.Series, order: tuple[int, int, int]):
    """执行拟合并返回优化器是否收敛，避免直接打印警告。"""
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = ARIMA(series, order=order).fit()
    converged = not any(issubclass(entry.category, ConvergenceWarning) for entry in raised)
    return fitted, converged


grid_rows = []
for p in AR_ORDERS:
    for q in MA_ORDERS:
        try:
            fitted, converged = fit_recording_convergence(train["returns"], (p, 0, q))
        except (ValueError, np.linalg.LinAlgError):
            continue
        grid_rows.append(
            {"p": p, "q": q, "AIC": fitted.aic, "BIC": fitted.bic, "converged": converged}
        )

grid = pd.DataFrame(grid_rows).sort_values("AIC")
display(grid.head())
print(f"Grid fits that did not converge: {(~grid['converged']).sum()} of {len(grid)}")

# %% [markdown]
# <a id="what-each-order-is-worth-as-a-column"></a>
#
# ## 各阶数对应特征列的价值
#
# 对每个已收敛的阶数，都在训练数据块上重新拟合，并以一步滤波方式处理完整序列；随后在测试数据块中，
# 将生成的特征列与其目标收益进行评分。**信息系数**是二者之间的秩相关系数。
#
# 计算秩相关要求特征列在评分期内发生变化。多步预测在最初几个时点之后会重复同一个数值，因此基于它
# 计算出的系数只能由数据块开始处的少量时段决定。将其排除是因为这一原因，而不是因为无法计算相关系数。

# %%
scored_rows = []
for row in grid.itertuples():
    if not row.converged:
        continue
    order = (row.p, 0, row.q)
    try:
        fitted, _ = fit_recording_convergence(train["returns"], order)
        column = arima_one_step_forecast(fitted, full_returns)[len(train) :]
    except (ValueError, np.linalg.LinAlgError):
        continue
    scored_rows.append(
        {
            "order": f"ARIMA{order}",
            "AIC": row.AIC,
            "information coefficient": pooled_ic(column, test["returns"].to_numpy()),
            "RMSE": float(np.sqrt(np.mean((test["returns"].to_numpy() - column) ** 2))),
        }
    )

scored = pd.DataFrame(scored_rows).sort_values("information coefficient", ascending=False)
display(scored)

# %%
lowest_aic = scored.loc[scored["AIC"].idxmin()]
highest_ic = scored.iloc[0]
print(
    f"Lowest AIC:                  {lowest_aic['order']}, IC {lowest_aic['information coefficient']:+.4f}"
)
print(
    f"Highest information coefficient: {highest_ic['order']}, IC {highest_ic['information coefficient']:+.4f}"
)
print(f"RMSE across every order spans {scored['RMSE'].min():.6f} to {scored['RMSE'].max():.6f}")

# %% [markdown]
# 两项准则不必一致；本次切分中二者不一致，且原因值得说明。信息准则按似然评价训练数据块上的拟合度；
# 信息系数则在测试数据块上评价特征列的排序一致性。模型可能通过更贴合训练数据块中的噪声而在前者取胜，
# 却在未见过的数据块中输掉后者。像本例一样依据训练期信息准则选择，再报告测试期信息系数，能够保持
# 二者的区分；若依据该信息系数选择，就等于在所报告的测试数据块上进行选择。
#
# 第三项要看 RMSE 列，这也是最直接的结论。此处每个预测值都远小于其目标收益，因此平方误差主要由收益
# 自身决定，几乎不会因预测值来自哪个模型而变化。RMSE 最低的模型完全没有动态结构，预测结果是常数：
# 当目标序列几乎全是噪声时，什么也不预测反而最不容易出错。该模型也没有信息系数，因为常数列的秩相关
# 未定义。按 RMSE 为这些模型排序，实际排序依据是测试数据块的方差。

# %% [markdown]
# <a id="across-the-panel"></a>
#
# ## 面板整体表现
#
# 一个标的的一次切分只会得到一个信息系数。对面板中的每个标的进行同样处理，就能得到一组分布结果；
# 判断特征列是否包含信息，应查看这一分布。
#
# 每个标的都在自己的训练数据块上拟合，并沿自身序列进行滤波，因此较短历史的标的与较长历史的标的采用
# 相同流程处理。

# %%
PANEL_ORDER = (1, 0, 0)
MINIMUM_SESSIONS = 252


def one_step_column(symbol: str) -> dict:
    """在训练数据块上拟合，对完整序列进行滤波，并在测试数据块上评分。"""
    frame = symbol_frame(symbol)
    if len(frame) < MINIMUM_SESSIONS:
        return {"symbol": symbol, "status": "too short", "information coefficient": np.nan}

    symbol_train = frame[frame.index < split_at]
    symbol_test = frame[frame.index >= split_at]
    if len(symbol_train) < 100 or len(symbol_test) < 10:
        return {"symbol": symbol, "status": "split too small", "information coefficient": np.nan}

    try:
        fitted, converged = fit_recording_convergence(symbol_train["returns"], PANEL_ORDER)
        column = arima_one_step_forecast(fitted, frame["returns"].to_numpy())
    except (ValueError, np.linalg.LinAlgError) as failure:
        return {
            "symbol": symbol,
            "status": type(failure).__name__,
            "information coefficient": np.nan,
        }

    return {
        "symbol": symbol,
        "status": "scored",
        "converged": converged,
        "test sessions": len(symbol_test),
        "information coefficient": pooled_ic(
            column[len(symbol_train) :], symbol_test["returns"].to_numpy()
        ),
    }


panel = pd.DataFrame([one_step_column(symbol) for symbol in symbols])
scored_panel = panel[panel["status"] == "scored"]

print(f"Symbols scored: {len(scored_panel)} of {len(panel)}")
print(f"Fits whose optimiser did not converge: {(~scored_panel['converged']).sum()}")
print(
    "Information coefficient across the panel: "
    f"median {scored_panel['information coefficient'].median():+.4f}, "
    f"quartiles {scored_panel['information coefficient'].quantile(0.25):+.4f} "
    f"to {scored_panel['information coefficient'].quantile(0.75):+.4f}"
)
print(f"Share above zero: {(scored_panel['information coefficient'] > 0).mean():.1%}")
print(
    "Median by convergence: "
    + ", ".join(
        f"{'converged' if converged else 'did not converge'} "
        f"{group['information coefficient'].median():+.4f} ({len(group)} symbols)"
        for converged, group in scored_panel.groupby("converged")
    )
)

# %%
figure = go.Figure(
    go.Histogram(x=scored_panel["information coefficient"], nbinsx=30, marker_color=COLORS["blue"])
)
figure.add_vline(x=0, line_dash="dash", line_color=COLORS["neutral"])
figure.update_layout(
    title_text=f"The panel's forecasts straddle zero at order {PANEL_ORDER}",
    xaxis_title="Information coefficient over the test block",
    yaxis_title="Symbols",
    height=340,
)
show_plotly_with_alt(
    figure,
    "A histogram of the information coefficient across every scored symbol in the panel, "
    "with a dashed line at zero. The distribution is broad and centred close to the line, "
    "with symbols on both sides and no clear separation from zero, and one symbol far out "
    "to the right of the rest.",
)

# %% [markdown]
# 这组分布比单个标的的结果更有参考价值。其四分位数跨越零点，而中位数略高于零，说明该特征列对方向
# 有较弱且不稳定的预测信息，既不能说完全无用，也不能认为足够可用。单标的结果处于面板整体结果范围内，
# 并非独立于整体分布之外。
#
# 不要把正信息系数的占比解读为一百张独立选票。这些 ETF 的持仓范围相互重叠，因此收益以及预测误差都
# 高度相关；该占比背后的独立观测数远少于标的数，而本例并未估算具体少了多少。
#
# 解读分布前还应检查拟合是否收敛。约六分之一的拟合在优化器报告收敛之前便停止，因此参数停在停止位置，
# 而不是极值处。这些结果包含在上方分布中；将两组中位数并列，是快速检查其影响的方法。确实存在影响：
# 两组中位数不同，未收敛标的的结果更接近零，因此面板的总体结果受到未达极值的拟合所影响。这里仍保留
# 这些结果，因为删掉它们就会根据各标的拟合难度筛选面板；拟合难度是优化器的性质，并非市场属性。严谨的
# 报告应同时给出两组中位数。
#
# 收益的两项特性解释了这一结果，也是后文要讨论的主题。首先，日收益几乎不存在此类模型所关注的线性
# 依赖，开头的相关图已显示了这一点。其次，收益方差随时间变化，而该模型假设方差不变，因此它在日收益
# 最具可预测性的维度上存在设定偏差。`08_garch_volatility` 将对该维度建模。

# %% [markdown]
# <a id="the-features-this-notebook-produces"></a>
#
# ## 本 Notebook 生成的特征
#
# | 列名 | 构建方式 | 是否因果 |
# |---|---|---|
# | 一步预测 | 在训练数据块上拟合，再沿序列逐步滤波 | 是 |
# | 拟合阶数 | 仅在训练数据块上通过网格选择的最低 AIC 阶数 | 是 |
# | 残差 | 已实现收益减去一步预测；这是波动率模型接下来读取的量 | 是 |
#
# 多步预测有意不列入表中。经过最初几个步长后，它会重复同一个数值，因此测试数据块上的评分仅由最初
# 几个交易时段决定，而非整个测试数据块。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **预测值要作为特征列使用，必须在评分期内发生变化。** 平稳模型的多步预测会在几个步长内衰减至
#    无条件均值，因此无论模型准确度如何，所覆盖的大多数交易时段都只有同一个数值。
# 2. **一步预测描述预测期限，而非参数策略。** 固定参数滤波和扩展窗口重拟合都具有因果性，但计算成本
#    不同，且后者的参数会随数据变化。若重拟合窗口包含正在预测的数值，则会产生非因果结果；在预测数据块
#    上使用 `apply(endog, refit=True)` 或用全样本拟合参数，都会如此。
# 3. **信息准则与信息系数在不同数据块上衡量不同方面，** 模型可能在一项上领先、另一项上落后。依据
#    训练数据块上的信息准则进行选择，并报告测试数据块上的信息系数。
# 4. **不要屏蔽收敛警告。** 未收敛拟合的准则值无法与已收敛拟合比较；捕获该警告能将其作为网格结果
#    中的一列报告，而不是让读者看不到问题。
# 5. **一个标的只提供一次抽样。** 面板的信息系数分布跨越零点，这才是结果；单个标的的数值只是该
#    分布中的一个观测。
#
# **已知局限。** 此处只在一个日期进行一次切分，因此无法将模型效果与所处测试时期区分开来。面板中各
# 标的持仓范围高度重叠，所以一百个结果远不等于一百个独立观测。此外，整个 Notebook 都在建模收益均值，
# 而这恰恰是收益序列中最难预测的部分。将同类方法应用于波动率代理时，结果会有明显不同；下一篇会讨论
# 这一主题。
#
# **下一步**：阅读 `08_garch_volatility`，对本 Notebook 假定为恒定的方差进行建模。
