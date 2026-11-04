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
# <a id="fractional-differencing"></a>
#
# # 分数阶差分
#
# **第 9 章 | 第 9.1 节**
#
# **Docker 镜像**：`ml4t`
#
# 对价格序列做一次差分可以使其平稳，却会丢弃水平信息。这是实质性的信息损失：价格处于近期区间顶部
# 还是底部本身具有信息，而收益序列不包含这些信息。**分数阶差分**将差分阶数设为分数，既能使序列
# 平稳，又能保留部分水平信息。
#
# **学习目标**
#
# - 说明分数阶差分的含义，并解读用于计算的权重。
# - 在一组分数阶数上应用该变换，并判断其中的权衡：保留多少原始水平信息，以及变换结果的平稳性检验
#   有多强。
# - 计算变换会损失样本开头多少观测，并说明这取决于所选约定，而非数据本身。
# - 选择分数阶数时，不搜索将用于检验的样本。
#
# **书中对应内容**
#
# 第 9 章第 9.1 节（诊断与平稳性特征）。
#
# **前置条件**
#
# 先阅读 `01_visual_diagnostics`，了解 ADF 检验和平稳性的含义。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""分数阶差分：在达到平稳性的同时保留记忆。"""

import logging
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import polars as pl
from IPython.display import display
from ml4t.engineer.features.fdiff import (
    fdiff_diagnostics,
    ffdiff,
    find_optimal_d,
    get_ffd_weights,
)
from ml4t.engineer.logging import setup_logging
from plotly.subplots import make_subplots
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import adfuller

from data import load_etfs
from utils.style import COLORS, show_plotly_with_alt

# 特征程序库逐次调用时显示的耗时信息反映的是当前机器，而不是数据本身。
setup_logging(level=logging.ERROR)
# 在某些代码路径中，程序库的 ADF 辅助函数会同时运行 KPSS；统计量超出 KPSS 查询表范围时，每次调用
# 都会触发此警告。
warnings.filterwarnings(
    "ignore",
    message="The test statistic is outside of the range of p-values",
    category=InterpolationWarning,
)

# %% tags=["parameters"]
START_DATE = "2015-01-01"
END_DATE = "2024-01-01"
FFD_THRESHOLD = 1e-4

# %% [markdown]
# <a id="what-a-fractional-difference-is"></a>
#
# ## 分数阶差分的含义
#
# 一阶差分将 $x_t$ 替换为 $x_t - x_{t-1}$。将其写为历史值的加权和
# $1 \cdot x_t - 1 \cdot x_{t-1}$，对应权重为 $[1, -1, 0, 0, \dots]$。二阶差分的权重为
# $[1, -2, 1, 0, \dots]$。阶数为 $d$ 的**分数阶**差分使用非整数 $d$ 的二项式展开
# $(1 - L)^d$ 所产生的权重，其中 $L$ 是将序列向后移动一个时期的算子：
#
# $$w_0 = 1, \qquad w_k = -w_{k-1}\,\frac{d - k + 1}{k}$$
#
# 当 $d = 1$ 时，展开在两项后结束，对应普通差分。当 $d$ 介于 0 和 1 之间时，展开不会结束。
# 除 $w_0 = 1$ 外，其余权重均为负值且逐渐趋近于零，因此变换结果是今天的数值减去对整个历史的递减加权
# 均值。$d = 1$ 时，加权平均项仅包含昨天的数值，即普通差分；当阶数小于 1 时，它覆盖数百个交易时段，
# 而这段历史记忆正是普通差分丢弃的部分。
#
# 实际计算中，权重变得可忽略时便会截断尾部。`FFD_THRESHOLD` 用于确定截断点：权重绝对值小于该阈值
# 时将被舍弃，剩余权重的数量即为变换所用固定窗口的宽度。因此，该阈值既决定变换的保真度，也决定
# 每个输出值需要多少历史数据；下方两个部分会进一步讨论。

# %% [markdown]
# <a id="the-series"></a>
#
# ## 序列
#
# 使用一份 ETF 面板中的九年日收盘价，整个过程都对**对数**价格应用变换。由于滤波器是线性的，对数
# 价格的输出是对数收益的加权组合，再加上一个较小比例的对数水平；若使用*价格*水平，该比例会随价格
# 本身缩放。水平残余项不会消失，下方“权重和”部分将讨论这一点：将所有价格乘以一个常数，会使每个
# 输出增加“权重和乘以该常数的对数”。变换降低了结果对价格尺度的依赖，但并未使其与价格尺度无关。

# %%
all_etfs = load_etfs()


def load_etf(symbol: str) -> pl.DataFrame:
    """读取面板中的一个标的，在指定日期范围内按交易时段排序。"""
    return (
        all_etfs.filter(pl.col("symbol") == symbol)
        .filter(pl.col("timestamp") >= pl.lit(START_DATE).str.to_date())
        .filter(pl.col("timestamp") <= pl.lit(END_DATE).str.to_date())
        .sort("timestamp")
    )


spy = load_etf("SPY")
log_prices = spy["close"].log()
print(f"SPY: {spy.height:,} sessions ({spy['timestamp'].min()} to {spy['timestamp'].max()})")

# %% [markdown]
# <a id="the-weights-and-what-the-truncation-leaves-behind"></a>
#
# ## 权重及截断后的残余信息
#
# 每组权重都以 $w_0 = 1$ 开始，因此不同阶数之间的差异都体现在尾部。由于首个权重对所有阶数都相同，
# 下图将其省略，并在对数坐标下展示权重绝对值，以直接观察衰减速度。
#
# 可以从两方面解读。滞后一阶的权重恰好为 $-d$，因此阶数越高，立即调整幅度越大，曲线起点也越高。
# 随后每一对曲线都会交叉，因为低阶权重衰减更慢，在较远滞后处数值最终会更大；不过不同曲线的交叉
# 位置各异：阶数相差较大的曲线会在前十几个滞后阶内交换，而相邻的低阶曲线彼此接近，要到数百阶后
# 才会交叉。每条曲线的终点对应其窗口截断位置，之后排序不会反转。

# %%
D_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]


def sequential_shades(start: str, stop: str, n: int) -> list[str]:
    """针对有序变量，在调色板中的两种颜色之间插值生成 *n* 种颜色。"""
    low = np.array([int(start[i : i + 2], 16) for i in (1, 3, 5)])
    high = np.array([int(stop[i : i + 2], 16) for i in (1, 3, 5)])
    return [
        "#{:02x}{:02x}{:02x}".format(*(low + (high - low) * t).astype(int))
        for t in np.linspace(0, 1, n)
    ]


d_shades = sequential_shades(COLORS["blue"], COLORS["copper"], len(D_GRID))

fig = go.Figure()
for d, color in zip(D_GRID, d_shades):
    weights = get_ffd_weights(d, threshold=FFD_THRESHOLD)
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(weights))),
            y=np.abs(weights[1:]),
            mode="lines",
            name=f"d={d}",
            line=dict(color=color, width=2),
        )
    )

fig.update_layout(
    title="A lower order decays more slowly, so its window reaches further back",
    xaxis_title="Lag in sessions",
    yaxis_title="Weight magnitude, log scale",
    yaxis=dict(type="log", exponentformat="power"),
)
show_plotly_with_alt(
    fig,
    "Six lines on a log vertical axis, one per fractional order, each showing the "
    "magnitude of the weights against the lag they apply to. At the first lag the highest "
    "fractional order sits highest, because that weight is the order itself. The lines "
    "then cross, the widely separated orders within the first tens of lags and the "
    "neighbouring low orders only far to the right, after which the lower orders lie "
    "above. Each line ends where its weights fall under the truncation threshold, and the "
    "lower the order the further right that is.",
)

# %% [markdown]
# 下表两列展示截断所付出的代价。窗口宽度表示每个输出值需要多少历史交易时段。权重和表示对常数输入
# 进行变换后会得到什么：对于任意正阶数的未截断分数阶差分，权重和为零，因此常数输入会变为零，水平
# 信息被完全消除。截断后会留下一个较小的正残余，因此变换后的序列除了差分波动外，还会包含一部分水平
# 信息。低阶下该残余较大，这与“低阶保留较多记忆”是同一事实的另一种表述。

# %%
weight_table = pd.DataFrame(
    [
        {
            "d": d,
            "window_sessions": len(get_ffd_weights(d, threshold=FFD_THRESHOLD)),
            "weight_sum": get_ffd_weights(d, threshold=FFD_THRESHOLD).sum(),
        }
        for d in D_GRID
    ]
)
display(weight_table)

# %% [markdown]
# <a id="the-boundary-convention-and-the-observations-it-costs"></a>
#
# ## 边界约定及其样本代价
#
# `ffdiff` 使用**边界部分窗口**约定：样本开头尚未积累完整历史窗口时，仍会应用已有的权重并返回结果。
# 这种方式较为方便，会保留所有行且不产生空值；但最早的值由短于后续窗口的滤波器计算得到。
#
# **完整窗口**约定（Lopez de Prado，2018）将这些行视为不可用。构造特征时应采用该约定，因为一列
# 特征若开头数百个值采用不同方式计算，就会在序列起始处形成不易察觉的状态变化。
#
# 实现该约定只需一行：前 `width - 1` 行（`width` 为权重数量）没有完整窗口，因此设为空值。这些
# 行的数量就是**样本损失**，下文会一直报告该值，因为它是所选阶数带来的代价。


# %%
def ffd_full_window(series: pl.Series, d: float, threshold: float = FFD_THRESHOLD) -> dict:
    """按完整窗口约定进行分数阶差分，并返回相应诊断信息。"""
    width = len(get_ffd_weights(d, threshold=threshold))
    values = ffdiff(series, d=d, threshold=threshold).to_numpy().copy()

    valid = np.zeros(len(values), dtype=bool)
    valid[width - 1 :] = True
    valid &= ~np.isnan(values)
    values[~valid] = np.nan

    # Polars 将 NaN 和 null 视为不同值，而 `drop_nulls` 只会移除后者；因此把预热期设为空值，
    # 确保所有下游筛选方式得到一致结果。
    return {
        "transformed": pl.Series(series.name, values).fill_nan(None),
        "valid": pl.Series("valid", valid),
        "sample_loss": int((~valid).sum()),
        "d": d,
        "window_sessions": width,
    }


# %% [markdown]
# <a id="reading-the-trade-across-the-grid"></a>
#
# ## 解读网格中的权衡
#
# 每行将一种阶数应用于 SPY 对数价格，并报告三项结果：预热阶段损失的观测数、变换结果拒绝单位根的
# 强度，以及原始水平信息的保留程度；最后一项用变换序列与其来源对数价格之间的相关系数衡量。

# %%
grid_rows = []
for d in D_GRID:
    result = ffd_full_window(log_prices, d=d)
    valid = result["valid"].to_numpy()
    transformed = result["transformed"].to_numpy()[valid]

    grid_rows.append(
        {
            "d": d,
            "window_sessions": result["window_sessions"],
            "sample_loss": result["sample_loss"],
            "sample_loss_pct": 100 * result["sample_loss"] / len(log_prices),
            "adf_pval": adfuller(transformed, autolag="AIC")[1],
            "corr_with_level": np.corrcoef(log_prices.to_numpy()[valid], transformed)[0, 1],
        }
    )

grid_df = pd.DataFrame(grid_rows)
grid_df["stationary"] = grid_df["adf_pval"] < 0.05
display(grid_df)

# %%
first_stationary = grid_df.loc[grid_df["stationary"], "d"].min()
at_first = grid_df.loc[grid_df["d"] == first_stationary].iloc[0]
print(
    f"Smallest order on the grid that rejects a unit root: d = {first_stationary}, "
    f"keeping correlation {at_first['corr_with_level']:.2f} with the log price "
    f"at a cost of {at_first['sample_loss']} warmup sessions"
)

# %% [markdown]
# 表中三项指标共同变化，构成本节的核心内容。
#
# 阶数越高，与水平的相关性越低：差分更多，保留的记忆更少。ADF p 值也随之下降，因为序列中携带记忆
# 的部分同时也是发生游走的部分。样本损失也会下降，这一点可能出乎意料：*较低*阶数需要*更宽*的窗口，
# 因为其权重需要更长时间才会降至阈值以下。因此，保留记忆要付出双重代价：平稳性变弱，损失的观测也更多。
#
# 网格有意覆盖了检验结果发生变化的区间：较低阶数无法拒绝单位根，较高阶数则可以。应将结果变化处的
# 那一行与相关性列对照；它表示在检验结果仍支持平稳的前提下，该序列能保留的最多记忆。

# %% [markdown]
# <a id="choosing-the-order-without-searching"></a>
#
# ## 不通过搜索来选择阶数
#
# 直观的下一步是在此样本中搜索能够通过检验的最小阶数。但这是用模型评估所用的同一份数据来做选择，
# 会使变换变成一个拟合对象，并带来相应的前视偏差。
#
# 另一种做法是为每个资产类别设定一个**固定阶数**，依据该类序列的已知特征确定，并保持不变。它对
# 任何单个标的都不一定最优，而且不是从样本中估计出来的，因此可安全地应用于不同面板和时期。持久性
# 较强的序列需要更高阶数和更多差分；已经均值回复的序列则需要较低阶数。

# %%
ASSET_CLASS_D = {
    "equities": 0.4,
    "fixed_income": 0.5,
    "crypto": 0.5,
    "commodities": 0.4,
    "fx": 0.35,
}

display(
    pd.DataFrame(
        [
            {"asset class": name, "d": d, "why": reason}
            for (name, d), reason in zip(
                ASSET_CLASS_D.items(),
                [
                    "moderate persistence in the level",
                    "rates trend for years at a time",
                    "strong trending, short history",
                    "similar persistence to equities",
                    "levels mean-revert, so less differencing is needed",
                ],
            )
        ]
    )
)

# %% [markdown]
# <a id="across-a-panel"></a>
#
# ## 应用于面板数据
#
# 将固定阶数应用于七只 ETF，可以观察不进行搜索所付出的代价。同一类别中的所有标的都使用相同阶数，
# 因而损失相同数量的预热期交易时段；部分标的在该阶数下未通过平稳性检验。这是预先采用固定阶数的取舍，
# 并非规则失效。

# %%
ETF_ASSETS = {
    "SPY": "equities",
    "QQQ": "equities",
    "IWM": "equities",
    "TLT": "fixed_income",
    "GLD": "commodities",
    "EFA": "equities",
    "EEM": "equities",
}

panel_rows = []
for symbol, asset_class in ETF_ASSETS.items():
    data = load_etf(symbol)
    if data.height < 100:
        continue
    d = ASSET_CLASS_D[asset_class]
    result = ffd_full_window(data["close"].log(), d=d)
    transformed = result["transformed"].drop_nulls().to_numpy()
    panel_rows.append(
        {
            "symbol": symbol,
            "asset_class": asset_class,
            "d": d,
            "sample_loss": result["sample_loss"],
            "sample_loss_pct": 100 * result["sample_loss"] / data.height,
            "adf_pval": adfuller(transformed, autolag="AIC")[1],
        }
    )

panel_df = pd.DataFrame(panel_rows)
panel_df["stationary"] = panel_df["adf_pval"] < 0.05
display(panel_df)

# %%
not_stationary = panel_df.loc[~panel_df["stationary"], "symbol"].tolist()
print(
    f"Symbols still testing non-stationary at their class order: "
    f"{', '.join(not_stationary) if not_stationary else 'none'} "
    f"({len(not_stationary)} of {len(panel_df)})"
)

# %% [markdown]
# 上表对每个标的的全样本进行检验，因此只能用于描述面板，不能据此选择阶数。若某个标的未通过检验，
# 可以将阶数在网格中提高一级，但触发这一调整的诊断只能根据训练观测计算。若使用全样本检验，就等于
# 让评估期来选择参数；即使只提高一个预先设定的阶数，也依然是测试数据提出的选择。

# %% [markdown]
# <a id="the-output-a-model-reads"></a>
#
# ## 模型读取的输出
#
# 特征表将变换结果列与有效性掩码配对。下游代码根据掩码筛选，可以确保所有读取该列的模型都排除预热期，
# 无需另行传递预热期长度。

# %%
D_EQUITIES = ASSET_CLASS_D["equities"]
equity_result = ffd_full_window(log_prices, d=D_EQUITIES)

spy_features = spy.select(["timestamp", "close"]).with_columns(
    log_close=pl.col("close").log(),
    return_1d=pl.col("close").pct_change(),
    ffd=equity_result["transformed"],
    ffd_valid=equity_result["valid"],
)

print(
    f"Rows: {spy_features.height}, valid: {equity_result['valid'].sum()}, "
    f"warmup dropped: {equity_result['sample_loss']}"
)
display(spy_features.filter(pl.col("ffd_valid")).tail(10))

# %% [markdown]
# 对照这些行中的 `ffd` 和 `log_close`，可以直接看到上表的权重和所对应的关系：变换值大致为对数价格
# 的相应比例，再叠加差分波动。这就是“保留记忆”的具体含义，也解释了变换后的序列为何只是近似平稳：
# 残留的水平成分仍会随价格水平而漂移。

# %% [markdown]
# <a id="what-the-three-transforms-look-like"></a>
#
# ## 三种变换的形态
#
# 对同一序列分别不做差分、做一次差分和做分数阶差分，并显示最近 500 个交易时段，使形态差异清晰可见。

# %%
DISPLAY_SESSIONS = 500

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    subplot_titles=[
        "Log price, no differencing",
        "Simple return, differenced once",
        f"Fractional difference at d={D_EQUITIES}",
    ],
    vertical_spacing=0.08,
)

tail = slice(-DISPLAY_SESSIONS, None)
sessions = spy["timestamp"].to_list()[tail]
for row, values in enumerate(
    [
        log_prices.to_numpy()[tail],
        spy["close"].pct_change().to_numpy()[tail],
        equity_result["transformed"].to_numpy()[tail],
    ],
    start=1,
):
    fig.add_trace(
        go.Scatter(x=sessions, y=values, mode="lines", line=dict(color=COLORS["blue"])),
        row=row,
        col=1,
    )

fig.update_yaxes(title_text="Log price", row=1, col=1)
fig.update_yaxes(title_text="Return", row=2, col=1)
fig.update_yaxes(title_text="FFD value", row=3, col=1)
fig.update_xaxes(title_text="Session", row=3, col=1)
fig.update_layout(
    height=600,
    showlegend=False,
    title="The fractional difference keeps the slow movement returns discard",
)
show_plotly_with_alt(
    fig,
    "Three stacked panels over the last 500 sessions. The top panel, the log price, "
    "rises and falls across a wide range. The middle panel, the daily return, is a band "
    "of noise around zero with no visible trend. The bottom panel, the fractional "
    "difference, oscillates like the return panel but around a level that drifts with "
    "the shape of the top panel.",
)

# %% [markdown]
# <a id="if-you-must-search-search-forward"></a>
#
# ## 如需搜索，应向前检验
#
# 如果不能采用固定阶数，搜索范围必须限制在模型评估样本之外。下方函数接收训练集截止位置，只在训练集
# 内搜索，并返回能够拒绝单位根的最小网格阶数。这遵循 Lopez de Prado 的约定：选择诊断检验所允许的
# 最低差分阶数，因为再增加差分只会无谓地丢失记忆。


# %%
SEARCH_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
TRAIN_FRACTION = 0.8


def search_d_on_training(series: pl.Series, train_end: int) -> dict:
    """返回训练集范围内能够拒绝单位根的最小网格阶数。"""
    train = series.head(train_end)
    for d in sorted(SEARCH_GRID):
        result = ffd_full_window(train, d=d)
        valid = result["valid"].to_numpy()
        transformed = result["transformed"].to_numpy()[valid]
        if len(transformed) < 50:
            continue
        adf_pval = adfuller(transformed, autolag="AIC")[1]
        if adf_pval < 0.05:
            return {
                "selected_d": d,
                "train_adf_pval": adf_pval,
                "train_corr": np.corrcoef(train.to_numpy()[valid], transformed)[0, 1],
            }
    # 网格中的阶数均未使序列平稳；回退到普通一阶差分。
    return {"selected_d": 1.0, "train_adf_pval": float("nan"), "train_corr": 0.0}


# %%
train_end = int(spy.height * TRAIN_FRACTION)
search = search_d_on_training(log_prices, train_end)

print(f"Training: {spy['timestamp'][0]} to {spy['timestamp'][train_end - 1]}")
print(f"Test:     {spy['timestamp'][train_end]} to {spy['timestamp'][-1]}")
print(f"Selected d on training data only: {search['selected_d']}")
print(f"  training ADF p-value: {search['train_adf_pval']:.4f}")
print(f"  training correlation with the level: {search['train_corr']:.4f}")

test_result = ffd_full_window(log_prices.tail(spy.height - train_end), d=search["selected_d"])
test_values = test_result["transformed"].drop_nulls().to_numpy()
if len(test_values) > 50:
    test_pval = adfuller(test_values, autolag="AIC")[1]
    print(f"Test ADF p-value at the selected d: {test_pval:.4f}")
print(f"Smallest stationary order over the full sample, for comparison: {first_stationary}")

# %% [markdown]
# 在训练集上选择的阶数不一定与全样本选择的阶数一致；在本例中两者确实不同。结果是否一致本身不能
# 说明问题：两次搜索即便读取不同范围的数据，也可能合理地选到同一阶数。决定选择是否安全的关键，是
# 方法被允许读取了哪些观测，而不是其答案是否恰好与读取更多数据的搜索一致。

# %% [markdown]
# <a id="the-library-helpers-and-the-convention-they-use"></a>
#
# ## 程序库辅助函数及其采用的约定
#
# `find_optimal_d` 会在给定范围内搜索能够通过检验的最小阶数；`fdiff_diagnostics` 会报告指定阶数
# 对应的 ADF 检验结果、相关性和权重数量。两者都直接调用边界部分窗口变换，不提供有效性掩码，因此
# 其 ADF 检验会读取由部分滤波器计算出的早期数值。
#
# 这并非对同一个问题持有不同看法，而是提出了不同问题；在本样本中，约定差异足以改变实际决策。应将
# 辅助函数返回阶数所对应的窗口宽度，与用于计算该结果的样本长度进行比较。

# %%
optimal = find_optimal_d(log_prices, d_range=(0.0, 1.0), step=0.05)
diagnostics = fdiff_diagnostics(log_prices, d=optimal["optimal_d"])

print(f"find_optimal_d selected d = {optimal['optimal_d']:.2f}")
print(f"  ADF p-value: {optimal['adf_pvalue']:.4f}")
print(f"  correlation with the level: {optimal['correlation']:.4f}")
print(f"  window it implies: {diagnostics['n_weights']} sessions")
print(f"  sessions in the sample: {spy.height}")
print(f"  weight sum: {diagnostics['weight_sum']:.4f}")

# %% [markdown]
# 连起来阅读最后三行：辅助函数选出的阶数需要的窗口比用于选择它的样本还长。因此在完整窗口约定下，
# 没有任何观测具有完整窗口，此数据无法计算该变换。该辅助函数检验的所有数值都是从无法完整适配的
# 滤波器中部分计算得到的。辅助函数按其定义执行；使用其结果前，需要先核对它采用的约定。

# %% [markdown]
# <a id="three-distributions"></a>
#
# ## 三种分布
#
# 最后比较三种变换对数值分布的影响；这与它们对序列路径的影响是两个不同问题。

# %%
fig = make_subplots(
    rows=1,
    cols=3,
    subplot_titles=[
        "Log price",
        "Simple return",
        f"Fractional difference, d={D_EQUITIES}",
    ],
)

for column, values in enumerate(
    [
        log_prices.drop_nulls().to_numpy(),
        spy["close"].pct_change().drop_nulls().to_numpy(),
        equity_result["transformed"].drop_nulls().to_numpy(),
    ],
    start=1,
):
    fig.add_trace(
        go.Histogram(x=values, nbinsx=50, marker=dict(color=COLORS["blue"])), row=1, col=column
    )

fig.add_vline(x=0, line=dict(color=COLORS["neutral"], dash="dash", width=1), row=1, col=2)
fig.update_xaxes(title_text="Log price", row=1, col=1)
fig.update_xaxes(title_text="Return", row=1, col=2)
fig.update_xaxes(title_text="FFD value", row=1, col=3)
fig.update_yaxes(title_text="Count", row=1, col=1)
fig.update_layout(
    height=350,
    showlegend=False,
    title="Differencing narrows the distribution; the fractional order stops part way",
)
show_plotly_with_alt(
    fig,
    "Three histograms side by side, each on its own horizontal scale. The log price "
    "spreads across more than a full unit with several separate humps. The simple return "
    "is one narrow spike centred on zero, marked by a dashed reference line. The "
    "fractional difference spans about the same width as the return but is centred near "
    "the level shown in the weight table rather than on zero, and its shape is broader "
    "and less peaked.",
)

# %% [markdown]
# 对数价格分布较宽且呈多峰形态，这是游走水平在直方图上的表现。收益分布则是在零附近的窄峰：它是平稳
# 的，但不携带价格位置的信息。分数阶差分的分布宽度与收益大致相同，因此尺度可比；而它偏离零，是因为
# 如权重表所示仍保留了部分水平信息。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点
#
# 1. **阶数决定一种权衡，并带来双重代价。** 较低阶数保留更多水平信息，平稳性检验较弱，同时需要更宽
#    的窗口，因此损失更多预热期观测。
# 2. **边界约定会改变结果。** 边界部分窗口方式保留所有行，并用较短滤波器计算开头的数值；完整窗口
#    方式则会舍弃这些行。两种约定下的诊断结果不能互换，这也是为何本例中辅助函数选出的阶数在完整窗口
#    约定下无法使用。
# 3. **报告特征时同时报告样本损失。** 样本损失是模型不能读取的每条序列开头行数，并随差分阶数和截断
#    阈值而变化。
# 4. **固定阶数，而不是搜索阶数。** 每个资产类别使用固定阶数，虽然不一定对任何单个标的最优，但不从
#    评估样本中估计。若必须搜索，就将搜索限制在训练集，并选取能够通过检验的最小阶数。
# 5. **变换结果并非严格平稳。** 截断后权重和会留下较小的正值，因此输出仍携带相应比例的水平信息，
#    并随水平发生漂移。它虽然通过了平稳性检验，却没有完全消除水平信息。
#
# **已知局限。** 此处通过 ADF 检验判断平稳性；该检验对于缓慢均值回复的替代情形检验力较低，因此某个
# 阶数通过检验，并不代表它已被证实足够。各资产类别的阶数属于约定，而非实测结果。面板部分在九年窗口内
# 对每类资产应用一个阶数；若样本变长并包含不同的波动率状态，哪些标的能够通过检验可能会发生变化。
#
# **下一步**：阅读 `04_kalman_filter`，了解如何从含噪声序列中提取隐含水平；阅读 `05_spectral_features`，
# 了解如何按频率描述序列。
