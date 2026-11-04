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
# <a id="turning-prediction-scores-into-trading-signals"></a>
#
# # 将预测分数转换为交易信号
#
# **Docker 镜像**：`ml4t`
#
# <a id="purpose"></a>
#
# ## 目的
# 预测收益率的模型会输出一个数值，而投资组合需要据此作出决策。中间这一步——把分数转换为“是否持有”的规则——通常只用一行代码写出，很少得到审视；但在任何成本模型介入之前，它就已经决定了策略的交易频率。
#
# 本节在两组真实预测数据上比较三种规则：一组来自日频 ETF 预测，另一组来自每 8 小时一次的加密货币永续合约预测。它们的区别在于分数与什么进行比较：常数、该标的自身近期分数，或当天所有标的的分数。每种方法都衡量两项指标：规则处于激活状态的频率，以及标的状态发生变化的频率。
#
# <a id="learning-objectives"></a>
#
# ## 学习目标
#
# - 用三种不同方式将同一组模型分数转换为持仓，并在计算收益之前衡量所得信号序列之间的差异。
# - 说明为何对未经校准的回归分数使用固定阈值，实际上是在使用模型任意的分数量纲，而非依据市场。
# - 为滚动百分位规则选择回看窗口和截断值，并说明各自控制什么。
# - 区分持仓变化频率与交易金额，并解释为何前者不能代表后者。
#
# <a id="book-reference"></a>
#
# ## 教材参考
# 第 16 章第 16.2 节（指定交易协议）。
#
# <a id="prerequisites"></a>
#
# ## 预备条件
#
# - ETF 和加密货币案例研究中已登记的梯度提升模型验证集预测。本节不会拟合模型，而是从注册表中读取分数。
#
# 这些分数是带正负号的收益预测，而非概率，因此零阈值有明确含义：模型预测收益为正时持有。即使固定规则表现很差，仍然值得纳入比较，因为它的失败原因清楚可见。

# %% [markdown]
# <a id="setup"></a>
#
# ## 设置

# %%
"""比较固定阈值、滚动百分位和横截面信号转换方法。"""

import sqlite3
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import yaml
from plotly.subplots import make_subplots

# %%
from case_studies.utils.signals import (
    cross_sectional_percentile_signal,
    fixed_threshold_signal,
    rolling_percentile_signal,
)
from utils.paths import get_case_study_dir, get_output_dir
from utils.style import COLORS, show_plotly_with_alt

CASE_STUDIES = {
    "crypto_perps_funding": "Crypto perpetuals",
    "etfs": "ETFs",
}
CASE_STUDY_COLORS = {
    "crypto_perps_funding": COLORS["blue"],
    "etfs": COLORS["amber"],
}

# %% [markdown]
# <a id="what-each-setting-decides"></a>
#
# ### 各项设置决定什么
#
# **回看窗口。**滚动百分位规则需要用过去一段时间的分数计算百分位。窗口较短时能紧跟分数分布的漂移，因而经常改变判断；窗口较长时更稳定，但较晚才能察觉分布已经变化。参数网格覆盖约一个月至一个季度的交易观测数，以展示这一权衡的两端。
#
# **百分位。**决定相对规则的筛选严格程度。75 百分位会选入近期分数最高的四分之一，95 百分位只选入最高的二十分之一。这是最直接控制策略入市频率的设置。
#
# **比较用百分位。**用于并列比较三种方法的统一截断值。它必须属于上方的参数网格；运行会对此进行断言检查，而非仅作假设。
#
# 回看窗口按观测数而非天数计。对日频 ETF 预测而言，两者相同；对每 8 小时一次的加密货币预测而言，每天有三条观测。

# %% tags=["parameters"]
ROLLING_WINDOWS = [21, 42, 63]
PERCENTILES = [75, 80, 85, 90, 95]
OPERATING_PERCENTILE = 90

# %%
OPERATING_WINDOW = max(ROLLING_WINDOWS)
assert OPERATING_PERCENTILE in PERCENTILES, "the operating percentile must be one of the grid"

print(f"Trailing lookbacks compared: {ROLLING_WINDOWS} observations")
print(f"Percentile cutoffs compared: {PERCENTILES}")
print(f"Side-by-side operating point: {OPERATING_WINDOW} observations, p{OPERATING_PERCENTILE}")
print(f"Percentile sensitivity read at the shortest lookback: {min(ROLLING_WINDOWS)}")


# %% [markdown]
# 每个案例研究要预测哪个标签，由案例研究自身在 `setup.yaml` 中设定，因此本 notebook 会读取该配置，而不是重复写一份。若在此固定标签，一旦案例研究重命名目标或删除某个变体，标签就会过时，notebook 随后只会报“缺少预测”错误，却不说明原因。


# %%
def primary_label(case_study: str) -> str:
    """从案例研究自己的配置中读取其声明的主标签。"""
    setup_path = get_case_study_dir(case_study, create=False) / "config" / "setup.yaml"
    return str(yaml.safe_load(setup_path.read_text())["labels"]["primary"])


LABELS = {case_study: primary_label(case_study) for case_study in CASE_STUDIES}


# %% [markdown]
# <a id="pick-one-registered-prediction-set-per-case-study"></a>
#
# ### 为每个案例研究选取一组已登记的预测
#
# 每个案例研究都会提供一组来自验证窗口的梯度提升模型预测。要选择哪一组，必须依照规则而非主观判断；否则 notebook 若悄然选择有利配置，衡量的就是这种偏好，而非方法本身。
#
# 这里的规则是选择日期覆盖范围最大的预测集，并在范围相同时按预测哈希值打破平局。该规则刻意不考虑预测好坏。若按信息系数为候选项排序，就等于用本次比较本应不偏向的同一指标来筛选；信号转换规则应根据其作用于*某一组*预测时的表现来评价，而不是根据它拿到的是否是最强预测。比较所需的只是预测长度，因为较短序列无法计算滚动百分位。

# %%
SELECTOR_SQL = """
    SELECT t.config_name, p.prediction_hash, p.checkpoint_value, pm.ic_n_days
    FROM training_runs AS t
    JOIN prediction_sets AS p USING (training_hash)
    JOIN prediction_metrics AS pm USING (prediction_hash)
    WHERE t.family = ? AND t.label = ? AND p.split = 'validation'
      AND pm.ic_n_days IS NOT NULL
    ORDER BY pm.ic_n_days DESC, p.prediction_hash
    LIMIT 1
"""


# %%
def select_registered_prediction(db_path: Path, family: str, label: str) -> dict[str, object]:
    """选择验证日期覆盖范围最大的预测集，并按哈希值打破平局。"""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        row = connection.execute(SELECTOR_SQL, (family, label)).fetchone()
    if row is None:
        raise RuntimeError(f"No registered {family} validation predictions for {label}")

    keys = ["config_name", "prediction_hash", "checkpoint_value", "registered_n_days"]
    return dict(zip(keys, row, strict=True))


# %% [markdown]
# 运行任何信号规则之前，预测产物必须包含规则所需的数据。下方五项检查中，三项检查数据完整性——必需列存在、时间戳-标的组合无重复、必需值非空——另外两项是分析本身的前提。最长回看窗口上的滚动百分位要求每个标的至少有同等数量的观测；横截面排名则要求某日期至少有两个标的报价。否则会产生空信号或常数信号，比较也就失去意义。
#
# 此处计算预测产物自身的日秩 IC，并与注册表记录的覆盖范围并列报告。两者由同一生产运行写入，本应一致；若不一致，则磁盘上的产物并非注册表所描述的文件，打印这两个值便能揭示该问题。


# %%
def validate_prediction_set(
    pred_path: Path, metadata: dict[str, object], min_observations: int
) -> pl.DataFrame:
    """检查数据完整性和分析前提，并衡量产物的秩 IC。"""
    raw_predictions = pl.read_parquet(pred_path)
    required = {"timestamp", "symbol", "fold", "prediction", "actual"}
    if not required.issubset(raw_predictions.columns):
        raise RuntimeError(f"Prediction schema is incomplete in {pred_path}")
    predictions = raw_predictions.rename(
        {"prediction": "y_score", "actual": "y_true", "fold": "fold_id"}
    )
    if predictions.select("timestamp", "symbol").is_duplicated().any():
        raise RuntimeError(f"Duplicate timestamp-symbol rows in {pred_path}")
    if (
        predictions.select("timestamp", "symbol", "y_score", "y_true", "fold_id")
        .null_count()
        .sum_horizontal()
        .item()
        != 0
    ):
        raise RuntimeError(f"Null required values in {pred_path}")
    shortest_symbol = predictions.group_by("symbol").len()["len"].min()
    if shortest_symbol < min_observations:
        raise RuntimeError(
            f"{pred_path} has a symbol with {shortest_symbol} observations; a "
            f"{min_observations}-observation trailing window needs at least that many"
        )
    thinnest_date = predictions.group_by("timestamp").len()["len"].min()
    if thinnest_date < 2:
        raise RuntimeError(
            f"{pred_path} has a date carrying {thinnest_date} symbol; a cross-sectional "
            "rank needs at least two"
        )
    daily_ic = (
        predictions.group_by("timestamp")
        .agg(pl.corr("y_score", "y_true", method="spearman").alias("rank_ic"))
        .filter(pl.col("rank_ic").is_not_null())
    )
    metadata["artifact_n_days"] = daily_ic.height
    metadata["daily_rank_ic"] = float(daily_ic["rank_ic"].mean())
    return predictions


# %% [markdown]
# 对每个案例研究以只读方式打开注册表一次，将一个哈希值解析为一个文件路径。本 notebook 不会扫描案例研究文件，也不会写入运行日志。


# %%
def load_registered_predictions(
    case_study: str, label: str, family: str = "gbm"
) -> tuple[pl.DataFrame, dict[str, object]]:
    """加载日秩 IC 最高的完整验证集预测。"""
    run_log = get_case_study_dir(case_study, create=False) / "run_log"
    db_path = run_log / "registry.db"
    metadata = select_registered_prediction(db_path, family, label)
    pred_path = run_log / "predictions" / str(metadata["prediction_hash"]) / "predictions.parquet"
    predictions = validate_prediction_set(pred_path, metadata, max(ROLLING_WINDOWS))
    return predictions, metadata


# %% [markdown]
# 每个案例研究占一行，精确记录本次比较所使用的产物，因此下方任何数值都可追溯到一个哈希值。`registered_n_days` 是生成预测时注册表记录的天数，`artifact_n_days` 是当前磁盘文件实际包含的天数。


# %%
def prediction_summary(
    case_study: str, predictions: pl.DataFrame, metadata: dict[str, object]
) -> dict[str, object]:
    """汇总本次比较使用的确切登记预测集。"""
    return {
        "case_study": case_study,
        "label": LABELS[case_study],
        "config": metadata["config_name"],
        "prediction_hash": metadata["prediction_hash"],
        "daily_rank_ic": metadata["daily_rank_ic"],
        "registered_n_days": metadata["registered_n_days"],
        "artifact_n_days": metadata["artifact_n_days"],
        "rows": predictions.height,
        "symbols": predictions["symbol"].n_unique(),
        "dates": predictions["timestamp"].n_unique(),
    }


# %% [markdown]
# <a id="1-three-ways-to-turn-a-score-into-a-position"></a>
#
# ## 1. 将分数转换为持仓的三种方式
#
# 模型会为每个日期的每个标的输出一个数值，而投资组合需要决定是否持有该标的。两者之间的转换方式需要作出选择；下方三种方法的区别在于分数分别与什么比较。
#
# |  | 分数比较对象 | 适用情形 | 失效情形 |
# |---|---|---|---|
# | Fixed threshold | 一个常数 | 分数已校准到固定尺度，因此常数有明确含义 | 分数分布发生漂移，规则会悄然变成始终启用或从不启用 |
# | Trailing percentile | 同一标的的近期分数 | 分数尺度会漂移，但分布形状稳定 | 标的历史过短，或近期走势与当前状况不同 |
# | Cross-sectional | 当天所有标的的分数 | 资产集合足够大，可以进行排序 | 资产集合只有一个标的，或整个横截面一起移动 |
#
# 这里衡量的是信号序列本身：各规则的启用频率，以及标的状态变化频率。此处不计算收益，也不收取成本，因此下方结果不能说明哪条规则收益更高。

# %% [markdown]
# <a id="2-load-one-prediction-set-per-case-study"></a>
#
# ## 2. 为每个案例研究加载一组预测

# %%
predictions = {}
summary_rows = []

for case_study, label in LABELS.items():
    frame, metadata = load_registered_predictions(case_study, label)
    predictions[case_study] = {"data": frame, "metadata": metadata}
    summary_rows.append(prediction_summary(case_study, frame, metadata))

prediction_sets = pl.DataFrame(summary_rows).sort("case_study")
prediction_sets

# %% [markdown]
# <a id="3-the-two-diagnostics"></a>
#
# ## 3. 两项诊断指标


# %%
def signal_diagnostics(signals: pl.DataFrame) -> dict[str, float | int]:
    """计算信号启用频率及各标的的状态切换频率。"""
    ordered = signals.sort("symbol", "timestamp").with_columns(
        (pl.col("signal") != pl.col("signal").shift(1).over("symbol"))
        .fill_null(False)
        .alias("changed")
    )
    return {
        "n_signals": ordered.filter(pl.col("signal") != 0).height,
        "signal_rate": ordered["signal"].ne(0).mean(),
        "transition_rate": ordered["changed"].mean(),
        "n_dates": ordered["timestamp"].n_unique(),
    }


# %% [markdown]
# 对带正负号的收益预测而言，零阈值是经济含义中性的固定规则：预测收益为正时启用。


# %%
def fixed_threshold_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    """对一组预测评估零固定阈值规则。"""
    diagnostics = signal_diagnostics(fixed_threshold_signal(predictions, threshold=0.0))
    return [
        {
            "case_study": case_study,
            "method": "fixed_threshold",
            "threshold": 0.0,
            "window": None,
            "percentile": None,
            **diagnostics,
        }
    ]


# %% [markdown]
# 滚动规则读取每个标的自身的近期分数，并判断当日分数在其中所处的位置。因此截断值会随该标的自身的分数分布移动，这是固定阈值做不到的。但该规则也不考虑横截面：同一天两个标的可能都处在各自分布的前十分位，也可能都不在。


# %%
def rolling_percentile_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    """对一组预测评估滚动百分位规则。"""
    rows = []
    for window in ROLLING_WINDOWS:
        for percentile in PERCENTILES:
            signals = rolling_percentile_signal(
                predictions, window=window, percentile=float(percentile)
            )
            rows.append(
                {
                    "case_study": case_study,
                    "method": "rolling_percentile",
                    "threshold": None,
                    "window": window,
                    "percentile": percentile,
                    **signal_diagnostics(signals),
                }
            )
    return rows


# %% [markdown]
# 横截面规则对当前资产集合进行排名，因此不需要拟合时间序列阈值。


# %%
def cross_sectional_rows(predictions: pl.DataFrame, case_study: str) -> list[dict]:
    """对一组预测评估横截面百分位规则。"""
    rows = []
    for percentile in PERCENTILES:
        signals = cross_sectional_percentile_signal(predictions, percentile=float(percentile))
        rows.append(
            {
                "case_study": case_study,
                "method": "cross_sectional",
                "threshold": None,
                "window": None,
                "percentile": percentile,
                **signal_diagnostics(signals),
            }
        )
    return rows


# %% [markdown]
# 三个结果块使用相同的 schema，因此可以进行比较，而不会把信号状态变化和投资组合换手率混为一谈。


# %%
def compare_signal_methods(predictions: pl.DataFrame, case_study: str) -> pl.DataFrame:
    """汇总固定阈值、滚动百分位和横截面百分位诊断。"""
    rows = [
        *fixed_threshold_rows(predictions, case_study),
        *rolling_percentile_rows(predictions, case_study),
        *cross_sectional_rows(predictions, case_study),
    ]
    return pl.DataFrame(rows)


# %% [markdown]
# <a id="4-evaluate-the-whole-grid"></a>
#
# ## 4. 评估整个参数网格

# %%
all_results = []

for case_study, pred_info in predictions.items():
    preds = pred_info["data"]
    all_results.append(compare_signal_methods(preds, case_study))

comparison_df = pl.concat(all_results)
comparison_df.group_by("case_study", "method").len().sort("case_study", "method")

# %% [markdown]
# <a id="5-the-fixed-threshold"></a>
#
# ## 5. 固定阈值

# %%
fixed_results = (
    comparison_df.filter(pl.col("method") == "fixed_threshold")
    .select(["case_study", "threshold", "signal_rate", "transition_rate", "n_signals"])
    .sort("case_study")
)

# %% [markdown]
# 零阈值在预测收益为正时启用。两组预测的分数尺度和预测期限不同，因此启用率也不同。

# %%
fig = go.Figure()
fig.add_trace(
    go.Bar(
        x=[CASE_STUDIES[cs] for cs in fixed_results["case_study"]],
        y=(fixed_results["signal_rate"] * 100).to_list(),
        marker_color=[CASE_STUDY_COLORS[case_study] for case_study in fixed_results["case_study"]],
        text=[f"{value:.1f}%" for value in fixed_results["signal_rate"] * 100],
        textposition="outside",
        showlegend=False,
    )
)

fig.update_layout(
    title="Signal rate under a zero cutoff, by prediction set",
    xaxis_title="Registered prediction set",
    yaxis_title="Signal rate (%)",
    height=400,
)
show_plotly_with_alt(
    fig,
    (
        "Bar chart of signal rate, one bar per registered prediction set, for a fixed cutoff "
        "at zero. Signal rate is the share of observations the rule would act on. Drawn as a "
        "baseline for the rest of the notebook: this is what a fixed cutoff produces before "
        "any percentile or lookback rule is applied."
    ),
)

# %% [markdown]
# <a id="6-trailing-rules-across-the-grid"></a>
#
# ## 6. 比较网格中的滚动规则
#
# 网格中的每一组回看窗口和百分位参数对应一个标记。横轴表示规则的启用频率，纵轴表示标的从启用到未启用或从未启用到启用的状态切换频率。将鼠标悬停在标记上可查看对应参数组合。
#
# 应关注整体形状，而非某个单独点。规则启用得越频繁，就越有机会改变状态，因此两个频率通常会一同升高；值得关注的是候选规则位于这一趋势之上还是之下，因为状态切换频率高于其启用率所暗示的水平，说明分数一直在阈值附近来回穿越。

# %%
fig = go.Figure()

for case_study in CASE_STUDIES:
    data = comparison_df.filter(
        (pl.col("case_study") == case_study) & (pl.col("method") == "rolling_percentile")
    )
    fig.add_trace(
        go.Scatter(
            x=(data["signal_rate"] * 100).to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="markers",
            marker=dict(size=10, color=CASE_STUDY_COLORS[case_study]),
            text=[
                f"window={window}, percentile={percentile}"
                for window, percentile in zip(data["window"], data["percentile"], strict=True)
            ],
            hovertemplate="%{text}<br>Signal: %{x:.1f}%<br>Transitions: %{y:.1f}%",
        )
    )


fig.update_layout(
    title="State-transition rate against signal rate, one point per rule",
    xaxis_title="Share of observations with a signal (%)",
    yaxis_title="Share of observations that change state (%)",
    height=450,
)
show_plotly_with_alt(
    fig,
    (
        "Scatter plot with signal rate on the horizontal axis and the share of observations "
        "that change state on the vertical, one point per rule in the grid and one colour per "
        "prediction set. Both axes are shares of the same observation count, so a point's "
        "position says how often a rule fires against how often it switches. Drawn as a "
        "scatter because the grid sweeps two settings at once and neither is the axis."
    ),
)

# %% [markdown]
# <a id="7-the-three-methods-at-one-cutoff"></a>
#
# ## 7. 在同一截断值下比较三种方法
#
# 让每种方法使用各自看起来最合适的设置，并不构成公平比较。这里三种方法都使用相同的比较用百分位，即上方设置区块打印的值：滚动规则在网格中的最长回看窗口上，根据每个标的自身历史计算百分位；横截面规则根据当天有报价的资产集合计算百分位；固定阈值规则完全不使用百分位，只在预测收益为正时触发。
#
# 这些诊断指标均在验证集预测上计算。这里没有进行选择，也没有使用任何留出期数据。


# %%
operating_points = comparison_df.filter(
    (pl.col("method") == "fixed_threshold")
    | (
        (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == OPERATING_WINDOW)
        & (pl.col("percentile") == OPERATING_PERCENTILE)
    )
    | ((pl.col("method") == "cross_sectional") & (pl.col("percentile") == OPERATING_PERCENTILE))
).select("case_study", "method", "signal_rate", "transition_rate", "n_dates")

# %% [markdown]
# 两个面板共用方法轴，因此可以同时读取每种方法的启用率和状态切换率。两项指标需要配对解读：两条规则的启用频率可以相同，但仓位变化频率可能完全不同。

# %%
method_order = ["fixed_threshold", "rolling_percentile", "cross_sectional"]
method_labels = [
    "Fixed > 0",
    f"Trailing p{OPERATING_PERCENTILE}",
    f"Cross-sectional p{OPERATING_PERCENTILE}",
]
operating_plot_data = {
    case_study: (
        operating_points.filter(pl.col("case_study") == case_study)
        .with_columns(pl.col("method").replace_strict(method_order, [0, 1, 2]).alias("order"))
        .sort("order")
    )
    for case_study in CASE_STUDIES
}

# %% [markdown]
# 按顺序排列的绘图视图会在两个面板中保持各方法对齐。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])

for case_study in CASE_STUDIES:
    data = operating_plot_data[case_study]
    fig.add_trace(
        go.Bar(
            x=method_labels,
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            marker_color=CASE_STUDY_COLORS[case_study],
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=method_labels,
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            marker_color=CASE_STUDY_COLORS[case_study],
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_layout(
    title="Signal rate and state-transition rate by signal method",
    barmode="group",
    height=430,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
fig.update_xaxes(title_text="Signal method", row=1, col=1)
fig.update_xaxes(title_text="Signal method", row=1, col=2)
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
show_plotly_with_alt(
    fig,
    (
        "Two bar panels comparing the three signal methods at one configured operating point, "
        "one colour per prediction set, signal rate on the left and state-transition rate on "
        "the right. The operating point is the fixed zero cutoff for the threshold method "
        f"and percentile {OPERATING_PERCENTILE} for the two percentile methods, with the "
        f"rolling one at a {OPERATING_WINDOW}-observation window - a declared choice, not a "
        "search for equal activation. The right panel counts how often a rule changes state "
        "rather than how much a portfolio would trade."
    ),
)

# %% [markdown]
# <a id="8-what-the-lookback-length-buys"></a>
#
# ## 8. 回看窗口长度带来的影响
#
# 固定百分位并扫描回看窗口，可以单独考察这一项设置。左侧面板显示启用频率，右侧显示标的状态变化频率。
#
# 二者都不是换手率。换手率是成交名义金额，需要知道仓位规模；本 notebook 从未设定仓位规模：状态变化表示仓位发生变化，却不说明交易规模。即使两条规则的状态变化频率相同，若一条按信号强度确定仓位、另一条采用等权配置，两者的换手率也可能相差一个数量级。

# %%
lookback_plot_data = {
    case_study: comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("percentile") == OPERATING_PERCENTILE)
    ).sort("window")
    for case_study in CASE_STUDIES
}

# %% [markdown]
# 对每组预测而言，两个面板均使用相同顺序的回看窗口网格。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])
for case_study in CASE_STUDIES:
    data = lookback_plot_data[case_study]
    fig.add_trace(
        go.Scatter(
            x=data["window"].to_list(),
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["window"].to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
fig.update_layout(
    title="Signal rate and state-transition rate by lookback length",
    height=400,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
fig.update_xaxes(title_text="Lookback (observations)", row=1, col=1)
fig.update_xaxes(title_text="Lookback (observations)", row=1, col=2)
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
# 从实际绘制的数据框读取范围，而非写死某次运行的结果：ROLLING_WINDOWS 是 Papermill 参数，因此测试运行绘制的横轴范围可能不同于生产渲染结果。
_ends = {
    CASE_STUDIES[cs]: (
        lookback_plot_data[cs]["signal_rate"].to_list(),
        lookback_plot_data[cs]["transition_rate"].to_list(),
    )
    for cs in CASE_STUDIES
}
# 使用 `if sig` 检查结果，而不假定一定有行：参数网格可变，如果某组预测过短、无法支持其中任何回看窗口，就不会贡献图线，也不会显示相应文字。
_sentences = " ".join(
    f"{name}: signal rate {sig[0] * 100:.1f} to {sig[-1] * 100:.1f} percent across the grid, "
    f"state-transition rate {tr[0] * 100:.1f} to {tr[-1] * 100:.1f} percent."
    for name, (sig, tr) in _ends.items()
    if sig and tr
)
show_plotly_with_alt(
    fig,
    (
        "Two line panels against lookback length in observations, one line per prediction "
        "set, signal rate on the left and state-transition rate on the right. Only the "
        "trailing-percentile method is plotted, with its percentile pinned at "
        f"{OPERATING_PERCENTILE} so the sweep varies the window alone. The lookback is the "
        "window that percentile is taken over, so this sweeps how much history the rule "
        "re-centres on."
    ),
)

# %% [markdown]
# <a id="9-what-the-cutoff-buys"></a>
#
# ## 9. 截断值带来的影响
#
# 沿另一方向进行相同扫描：固定网格中最短的回看窗口，改变百分位。最短窗口下截断值变化最大，因此这一参数组合会产生最宽的行为范围。

# %%
fig = make_subplots(rows=1, cols=2, subplot_titles=["Signal rate", "State-transition rate"])

for case_study in CASE_STUDIES:
    data = comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == min(ROLLING_WINDOWS))
    ).sort("percentile")

    fig.add_trace(
        go.Scatter(
            x=data["percentile"].to_list(),
            y=(data["signal_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data["percentile"].to_list(),
            y=(data["transition_rate"] * 100).to_list(),
            name=CASE_STUDIES[case_study],
            mode="lines+markers",
            line=dict(color=CASE_STUDY_COLORS[case_study]),
            marker=dict(color=CASE_STUDY_COLORS[case_study]),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

fig.update_layout(
    title="Signal rate and state-transition rate by percentile cutoff",
    height=400,
    margin=dict(t=100, r=140),
    legend=dict(x=1.02, y=1.0, xanchor="left", yanchor="top"),
)
fig.update_xaxes(title_text="Percentile", row=1, col=1)
fig.update_xaxes(title_text="Percentile", row=1, col=2)
fig.update_yaxes(title_text="Signal rate (%)", row=1, col=1)
fig.update_yaxes(title_text="State-transition rate (%)", row=1, col=2)
_pct_ends = {}
for case_study in CASE_STUDIES:
    _row = comparison_df.filter(
        (pl.col("case_study") == case_study)
        & (pl.col("method") == "rolling_percentile")
        & (pl.col("window") == min(ROLLING_WINDOWS))
    ).sort("percentile")
    _pct_ends[CASE_STUDIES[case_study]] = (
        _row["signal_rate"].to_list(),
        _row["transition_rate"].to_list(),
    )
_pct_sentences = " ".join(
    f"{name}: signal rate {sig[0] * 100:.1f} down to {sig[-1] * 100:.1f} percent, "
    f"state-transition rate {tr[0] * 100:.1f} down to {tr[-1] * 100:.1f} percent."
    for name, (sig, tr) in _pct_ends.items()
    if sig and tr
)
show_plotly_with_alt(
    fig,
    (
        f"Two line panels against the percentile cutoff, swept from {min(PERCENTILES)} to "
        f"{max(PERCENTILES)}, one line per prediction set, signal rate on the left and "
        "state-transition rate on the right. Only the trailing-percentile method is plotted, "
        f"with its window pinned at the shortest in the grid, {min(ROLLING_WINDOWS)} "
        "observations, so the sweep varies the cutoff alone. The cutoff is the percentile of "
        "that trailing window a score must exceed to fire. Drawn beside the lookback sweep "
        "so the rule's two settings can be read the same way."
    ),
)

# %% [markdown]
# <a id="10-the-grid-summarized"></a>
#
# ## 10. 网格结果汇总
#
# 对整个网格取平均，描述的是该网格，而非方法本身：均值取决于网格包含哪些设置。结果的离散程度可用于判断哪种方法的行为对自身设置最敏感，这是方法本身的属性。

# %%
method_summary = (
    comparison_df.group_by("method")
    .agg(
        [
            pl.col("signal_rate").mean().alias("avg_signal_rate"),
            pl.col("signal_rate").std().alias("std_signal_rate"),
            pl.col("transition_rate").mean().alias("avg_transition_rate"),
            pl.col("transition_rate").std().alias("std_transition_rate"),
            pl.len().alias("n_settings"),
        ]
    )
    .sort("method")
)
method_summary

# %%
rolling_at_operating_point = operating_points.filter(pl.col("method") == "rolling_percentile")
print(f"Trailing rule at {OPERATING_WINDOW} observations, p{OPERATING_PERCENTILE}, across the")
print("two prediction sets:")
print(
    f"  signal rate      {rolling_at_operating_point['signal_rate'].min():.1%}"
    f" to {rolling_at_operating_point['signal_rate'].max():.1%}"
)
print(
    f"  transition rate  {rolling_at_operating_point['transition_rate'].min():.1%}"
    f" to {rolling_at_operating_point['transition_rate'].max():.1%}"
)

# %% [markdown]
# 同一规则、同一设置、两组预测，但启用率相差很大。正因如此，信号转换设置不能直接从一个策略照搬到另一个策略：百分位描述的是分数分布，而不同资产、不同预测期限下训练的两个模型并不共享同一分布。

# %% [markdown]
# <a id="11-save-the-diagnostics-for-the-backtest-that-follows"></a>
#
# ## 11. 保存供后续回测使用的诊断结果
#
# 比较数据框会写入下游 notebook 读取的位置，因此之后选择的规则可以追溯到其依据的信号流测量结果。

# %%
OUTPUT_DIR = get_output_dir(16, "signal_method_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

comparison_df.write_parquet(OUTPUT_DIR / "method_comparison.parquet")
method_summary.write_parquet(OUTPUT_DIR / "method_summary.parquet")
print(f"Wrote {comparison_df.height} method-setting rows and {method_summary.height} summaries")

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 主要结论
#
# 1. **信号转换规则属于策略本身，而非格式处理步骤。**同一组预测可以产生启用频率和状态切换频率各不相同的信号流。回测报告的任何收益都是该信号流的收益，而不是模型本身的收益。
# 2. **对未经校准的分数使用固定截断值，等于押注分数的尺度。**回归训练不会把零点放在某个特定位置，因此同一个固定阈值可能让一个模型始终启用，却让另一个基于相同数据训练的模型从不启用。相对规则从设计上规避了这一点：百分位始终选入固定比例。
# 3. **滚动规则和横截面规则所参照的对象不同，**这并非表面差异。若所有标的相对于各自历史都很强，滚动规则可以同时持有所有标的；横截面规则则做不到，因为无论整体市场如何变化，它始终只持有资产集合中的固定比例。
# 4. **状态转换不等于交易。**状态转换只表示仓位变了，并不表示买入或卖出了多少。估算成本需要名义金额，名义金额需要仓位规模，而本 notebook 尚未确定仓位规模。将状态切换率当作换手率，会高估集中持仓策略的换手率，并低估分散持仓策略的换手率。
# 5. **参数不能在策略间直接照搬。**相同回看窗口和截断值在两组预测上产生了截然不同的启用率。应基于自己的分数重新测量，而不是照搬其他 notebook 中的数值。
#
# <a id="known-limitations"></a>
#
# ### 已知局限
#
# - 此处没有计算收益，也没有计入成本。因此无法证明哪条规则收益更高；即使某规则的诊断指标看起来不错，实际交易时仍可能亏损。
# - 两组预测都来自同一模型家族的验证窗口。比较时有意固定模型，因此无法说明这些规则应用于分数分布不同的模型时会怎样表现。
# - 信号是二元的。根据置信程度确定仓位规模的规则是另一种策略对象，会彻底改变对状态切换率的解读。
#
# **下一步**：信号、仓位规模和成本协议都固定后，使用 `09_performance_reporting` 评估已实现收益。将信号转为持仓的交易协议规范见第 16.2 节。
