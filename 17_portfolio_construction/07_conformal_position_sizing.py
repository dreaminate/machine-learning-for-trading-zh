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
# <a id="conformal-prediction-position-sizing-two-case-studies"></a>
#
# # 保形预测头寸规模：两个案例研究
#
# **Docker 镜像**：`ml4t`
#
# 本 notebook 基于已登记的 ETF（`fwd_ret_21d`）和 CME 期货（`fwd_ret_5d`）向前滚动验证预测，构建基于不确定性的头寸规模，并在相同 top-K 选择结果上比较三种配置规则：等权、按保形区间宽度加权（$w_i \propto 1/\Delta_i$），以及按正预测按预测得分加权（$w_i \propto \hat y_i$）。
#
# **学习目标**：
# - 根据严格早于当前时点、并经过预测期隔离的验证残差，计算每个实体的 Mondrian 分割保形区间宽度。
# - 使用宽度倒数变换，将区间宽度转换为头寸规模。
# - 在同一预测面板和 top-K 选择结果上，比较按不确定性加权、按按预测得分加权和等权的配置方法。
# - 判断基于不确定性的头寸规模调整何时有帮助、何时会造成损害。
#
# **书中对应内容**：第17章第17.4节（定义基线配置器）。
#
# **前置条件**：`02_mean_variance_optimization`；第11章中的保形预测（`06_conformal_prediction`）；ETF 和 CME 期货案例研究中已登记的 GBM 预测。

# %%
"""基于已登记的 GBM 预测，比较保形加权、按预测得分加权和等权头寸规模。"""

import sqlite3

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from ml4t.diagnostic.evaluation.portfolio_analysis import annual_return, max_drawdown
from ml4t.diagnostic.metrics import sharpe_ratio, sortino_ratio
from ml4t.diagnostic.metrics.ic_inference import compute_ic_hac_stats
from ml4t.diagnostic.signal.signal_ic import extract_signal_ic_series

from utils.paths import get_case_study_dir, registry_readonly_uri
from utils.style import COLORS, FIGSIZE, add_message_title, ml4t_palette, show_with_alt, zero_line

# %% tags=["parameters"]
# 生产环境默认值——Papermill 会为 CI 测试注入覆盖值
CONFORMAL_ALPHA = 0.20  # 预测区间覆盖率为80%
TOP_K_ETF = 20  # 组合中的 ETF 数量
TOP_K_CME = 10  # 组合中的 CME 产品数量
HORIZON_ETF = 21  # fwd_ret_21d → 不重叠再平衡之间间隔21个交易日
HORIZON_CME = 5  # fwd_ret_5d → 5个交易日
TRADING_DAYS_PER_YEAR = 252

# %% [markdown]
# <a id="1-the-conformal-to-confidence-transform"></a>
#
# ## 1. 从保形区间到置信度的转换
#
# 保形预测会生成预测区间 $[\hat{y}_i - q, \hat{y}_i + q]$，其宽度 $2q$ 反映模型不确定性。
# 此处校准样本严格早于评估期，并经过预测期隔离。区间越窄，表示该实体和模型的历史残差离散程度越低；我们将其用作置信度的代理，而不把它视为未来覆盖率的保证。
#
# 在 top-$K$ 筛选结果中，实体 $i$ 在时点 $t$ 的置信度加权头寸为：
#
# $$w_{i,t}^{conf} = \frac{1 / \Delta_{i,t}}{\sum_{j \in \text{top-}K} 1 / \Delta_{j,t}}$$
#
# 其中，$\Delta_{i,t}$ 是每个实体对应的区间宽度。为使 $\Delta_i$ 在横截面上存在差异，我们采用 **Mondrian 分割保形校准**：对于每个折 $k$，根据其开始之前已能观察到远期收益标签的残差，分别计算每个实体的保形分位数 $q_i$。历史残差较宽的实体会有更大的 $\Delta_i$，因此权重更小。

# %% [markdown]
# <a id="2-load-registered-predictions"></a>
#
# ## 2. 加载已登记的预测
#
# 对于每个案例研究，从注册表中加载记录的 IC 最高的 GBM 验证预测集。在发布验证期间，`ML4T_OUTPUT_DIR` 指向不可变的教学注册表覆盖层；读者可以不设置该值，而改用本地运行日志。

# %% [markdown]
# 两个面板都将实体列命名为 `symbol`。这是预测产物的属性，而非案例研究自身的属性：CME 期货在标签和特征中将实体称为 `product`，而训练步骤在记录预测集时，会将相同的产品根代码（`ES`、`CL`、`6E` 等）写入 `symbol` 列。
#
# 选择依据是注册表中记录的验证集 IC，因此下面所有测量结果都受该选择过程影响，并非留出集估计。

# %%
REGISTRY_ROOTS = {
    "etfs": get_case_study_dir("etfs", create=False) / "run_log",
    "cme_futures": get_case_study_dir("cme_futures", create=False) / "run_log",
}

BEST_GBM = {
    "etfs": {"label": "fwd_ret_21d", "id_col": "symbol"},
    "cme_futures": {"label": "fwd_ret_5d", "id_col": "symbol"},
}

# %% [markdown]
# 注册表以只读方式打开，从而避免本 notebook 写入案例研究所拥有的注册表。查询会先排除包含退化折的预测集，再按每日汇总 IC 排名。


# %%
def resolve_best_prediction(case_study: str, label: str) -> dict[str, str | float]:
    """解析验证集排名最高的 GBM 预测集，不向注册表写入内容。"""
    registry = REGISTRY_ROOTS[case_study] / "registry.db"
    connection = sqlite3.connect(registry_readonly_uri(registry), uri=True)
    try:
        metric_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(prediction_metrics)")
        }
        ic_expr = (
            "COALESCE(pm.ic_mean_daily, pm.ic_mean)"
            if "ic_mean_daily" in metric_columns
            else "pm.ic_mean"
        )
        row = connection.execute(
            f"""
            SELECT p.prediction_hash, t.config_name, {ic_expr} AS ic_mean
            FROM training_runs t
            JOIN prediction_sets p ON t.training_hash = p.training_hash
            JOIN prediction_metrics pm ON p.prediction_hash = pm.prediction_hash
            WHERE t.family = 'gbm' AND t.label = ? AND p.split = 'validation'
              AND {ic_expr} IS NOT NULL
              AND p.prediction_hash NOT IN
                  (SELECT prediction_hash FROM fold_metrics WHERE ic IS NULL)
            ORDER BY ic_mean DESC LIMIT 1
            """,
            (label,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise RuntimeError(f"No eligible GBM validation predictions for {case_study}/{label}")
    return {"prediction_hash": row[0], "config_name": row[1], "ic_mean": float(row[2])}


# %%
for _case_study, _config in BEST_GBM.items():
    _best = resolve_best_prediction(_case_study, _config["label"])
    _config.update(_best)
    print(
        f"{_case_study}: validation GBM {_best['config_name']} "
        f"({_best['prediction_hash']}), selection IC={_best['ic_mean']:.4f}"
    )


# %%
def load_predictions(case_study: str) -> pl.DataFrame:
    """加载一个规范验证预测面板，并拒绝格式错误的键。"""
    cfg = BEST_GBM[case_study]
    path = (
        REGISTRY_ROOTS[case_study] / "predictions" / cfg["prediction_hash"] / "predictions.parquet"
    )
    df = pl.read_parquet(path)
    id_col = cfg["id_col"]
    required = ["timestamp", id_col, "fold", "prediction", "actual"]
    missing = set(required) - set(df.columns)
    if missing or df.select(required).null_count().sum_horizontal().item() > 0:
        raise ValueError(f"Malformed {case_study} prediction panel: missing={sorted(missing)}")
    if df.select(id_col, "timestamp", "fold").is_duplicated().any():
        raise ValueError(f"Duplicate canonical keys in {case_study} prediction panel")
    return df.select(required)


# %%
preds = {cs: load_predictions(cs) for cs in REGISTRY_ROOTS}
for cs, df in preds.items():
    cfg = BEST_GBM[cs]
    print(
        f"{cs}: {df.height:,} rows, {df[cfg['id_col']].n_unique()} entities, "
        f"{df['fold'].n_unique()} validation folds, "
        # 使用 strftime，而非 .date()：有些案例研究的预测产物时间戳为 Date，另一些为 Datetime；etfs 同时包含两种类型，而 `datetime.date` 没有 .date() 方法。两种类型都能用 strftime 统一格式化。
        f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}"
    )

# %% [markdown]
# <a id="3-signal-strength-of-the-underlying-gbm-predictions"></a>
#
# ## 3. 底层 GBM 预测的信号强度
#
# 只有底层信号具有有意义的横截面预测能力时，保形头寸规模调整才有价值。如果 IC 接近零，无论按不确定性倒数如何加权，都无法挽救策略——保形区间宽度只会重新缩放噪声。
#
# 我们汇总每日横截面 Spearman IC，并使用至少 $h-1$ 阶滞后的 Newey-West 推断。该预测期相关校正很重要，因为每日 IC 观测共用了互相重叠的5日或21日远期收益。这些描述性诊断来自用于选择 GBM 的同一验证面板，因此不能证明策略具有无偏的样本外优势。

# %%
ic_summaries = {}
for cs, df in preds.items():
    id_col = BEST_GBM[cs]["id_col"]
    horizon = HORIZON_ETF if cs == "etfs" else HORIZON_CME
    sig_df = df.rename(
        {
            "prediction": "factor",
            "actual": f"{horizon}D_fwd_return",
        }
    ).select(["timestamp", id_col, "factor", f"{horizon}D_fwd_return"])
    _, ic_values = extract_signal_ic_series(
        sig_df,
        period=horizon,
        date_col="timestamp",
        asset_col=id_col,
    )
    hac = compute_ic_hac_stats(np.asarray(ic_values), label_horizon=horizon)
    ic_summaries[cs] = {
        "mean": hac["mean_ic"],
        "t_stat": hac["t_stat"],
        "p_value": hac["p_value"],
        "pct_positive": float(np.mean(np.asarray(ic_values) > 0)),
        "effective_lags": hac["effective_lags"],
        "horizon": horizon,
        "n_dates": len(ic_values),
    }

for cs, s in ic_summaries.items():
    print(
        f"{cs}: mean IC={s['mean']:+.4f}, HAC t={s['t_stat']:+.2f} "
        f"(lags={s['effective_lags']}), positive on {s['pct_positive']:.1%} "
        f"of {s['n_dates']:,} validation dates"
    )

# %% [markdown]
# 平均 IC 和 IC 为正的日期占比用于描述所选信号是否具有收益排序能力；HAC 统计量则避免重叠标签制造虚假的精确性。该结果仍然是受策略选择影响的验证证据。下一节会回答另一个问题：实体间的残差宽度是否存在足够差异，使按宽度倒数加权区别于等权。

# %% [markdown]
# <a id="4-per-entity-mondrian-widths-without-future-fold-calibration"></a>
#
# ## 4. 不使用未来折校准的逐实体 Mondrian 区间宽度
#
# 对每个折 $k$ 和实体 $i$，根据时间顺序更早的折中的绝对残差计算保形次序统计量。此外，还会移除末尾的 $h$ 个时间戳，因为在第 $k$ 折开始时，这些标签尚不可观测。应用于第 $k$ 折预测的区间宽度为
#
# $$\Delta_{i,k} = 2 \cdot r_{(\lceil(n+1)(1-\alpha)\rceil)},$$
#
# 其中，$r_{(j)}$ 是排序后的第 $j$ 个残差，秩上限为 $n$。最早的折没有有效的历史校准样本，因此会被排除，而不是借用未来残差。这样所有参与评估的折都符合相同的向前滚动约定。
#
# 逐实体校准会产生横截面区间宽度差异，从而驱动 $1/\Delta_i$ 加权。若采用汇总校准的分割保形方法，每折只会得到一个区间宽度，保形权重就会退化为等权。


# %% [markdown]
# 有限样本秩使用标准分割保形的 $(n+1)$ 校正。运行前还会使用手工计算的基准值检查这个辅助函数。


# %%
def conformal_order_stat(residuals: np.ndarray, alpha: float) -> float:
    """返回有限样本分割保形残差次序统计量。"""
    ordered = np.sort(np.asarray(residuals, dtype=float))
    if ordered.size == 0:
        raise ValueError("Conformal calibration requires at least one residual")
    rank = min(int(np.ceil((ordered.size + 1) * (1.0 - alpha))), ordered.size)
    return float(ordered[rank - 1])


# %% [markdown]
# 折的先后顺序根据时间戳确定，而非数字折号。只有当残差的起始时间加上标签预测期，严格早于第 $k$ 折的首个时间戳时，该残差才会进入第 $k$ 折的校准样本。


# %%
def mondrian_widths(df: pl.DataFrame, id_col: str, horizon: int, alpha: float) -> pl.DataFrame:
    """为每个可评估折计算严格来自过去且经过预测期隔离的区间宽度。"""
    calendar = df.select("timestamp").unique().sort("timestamp").with_row_index("time_index")
    panel = df.join(calendar, on="timestamp").with_columns(
        abs_resid=(pl.col("actual") - pl.col("prediction")).abs()
    )
    fold_starts = (
        panel.group_by("fold").agg(start_index=pl.col("time_index").min()).sort("start_index")
    )

    rows: list[dict[str, str | int | float]] = []
    for fold, start_index in fold_starts.iter_rows():
        if start_index == fold_starts["start_index"].min():
            continue
        current_ids = panel.filter(pl.col("fold") == fold)[id_col].unique()
        calibration = panel.filter(
            (pl.col("time_index") + horizon < start_index)
            & pl.col(id_col).is_in(current_ids.to_list())
        )
        for entity_key, group in calibration.group_by(id_col):
            entity = entity_key[0]
            quantile = conformal_order_stat(group["abs_resid"].to_numpy(), alpha)
            if quantile <= 0:
                raise ValueError(f"Non-positive conformal width for {entity}, fold {fold}")
            rows.append(
                {
                    id_col: entity,
                    "fold": int(fold),
                    "width": 2.0 * quantile,
                    "n_calibration": group.height,
                }
            )
    return pl.DataFrame(rows)


# %%
widths = {}
for cs, df in preds.items():
    config = BEST_GBM[cs]
    horizon = HORIZON_ETF if cs == "etfs" else HORIZON_CME
    widths[cs] = mondrian_widths(df, config["id_col"], horizon, CONFORMAL_ALPHA)

for cs, w in widths.items():
    print(
        f"{cs}: {w.height} entity-fold widths across {w['fold'].n_unique()} evaluable folds; "
        f"median={w['width'].median():.4f}, range={w['width'].min():.4f} to "
        f"{w['width'].max():.4f}"
    )

# %% [markdown]
# 由于两种标签的预测期不同，原始区间宽度不能直接比较。将各区间宽度除以所属案例研究的中位数，可单独观察横截面相对离散程度；正是这一差异使宽度倒数权重偏离等权。


# %%
fig, ax = plt.subplots(figsize=FIGSIZE["single"])
for (cs, w), color in zip(widths.items(), ml4t_palette(2, categorical=True), strict=True):
    relative_width = np.sort(w["width"].to_numpy() / w["width"].median())
    cumulative_share = np.arange(1, relative_width.size + 1) / relative_width.size
    ax.step(relative_width, cumulative_share, where="post", label=cs, color=color)

ax.axvline(1.0, color=COLORS["neutral"], linewidth=0.8, linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Conformal width / case-study median (log scale)")
ax.set_ylabel("Cumulative share of entity-fold widths")
ax.legend(title="Validation panel")
add_message_title(
    ax,
    "Conformal widths relative to each panel's own median",
    subtitle="Finite-sample Mondrian widths; strictly prior, horizon-embargoed calibration",
)
show_with_alt(
    fig,
    "Two step curves of the cumulative share of entity-fold conformal widths against width divided by the case study's own median, on a logarithmic horizontal axis, with a dashed line at the median. The CME curve is the flatter of the two.",
)

# %% [markdown]
# <a id="5-allocation-rules"></a>
#
# ## 5. 配置规则
#
# 每个时间戳 $t$ 执行两步：(a) 根据有符号预测值 $\hat y_{i,t}$ 选择排名前 $K$ 的实体，只保留预测为正的记录（仅做多收益分数配置）；(b) 按以下规则计算权重：
#
# - **等权**：$w_i = 1/K$。
# - **保形加权**：$w_i = (1/\Delta_{i,t}) / \sum_{j \in \text{top-}K}(1/\Delta_{j,t})$。
# - **按预测得分加权**：$w_i = \hat y_{i,t} / \sum_{j \in \text{top-}K}\hat y_{j,t}$。
#
# 按构造，所有权重均为非负数且总和为1，因此是仅做多配置。在 $t$ 时点的组合实现收益为 $r_t = \sum_i w_{i,t}\,y_{i,t}$，其中 $y_{i,t}$ 是与预测时间戳对齐的实际远期收益标签（parquet 中的 `actual` 列）。若 $t$ 时点预测收益为正的实体少于 $K$ 个，选择数量就相应减少；若没有实体预测收益为正，则跳过该时间戳。


# %% [markdown]
# 排除未经校准的首折后，构造一个全局统一的时间计划。该计划不会在折边界处重置，因此相邻折不会再次引入重叠的远期收益窗口。


# %%
def nonoverlap_schedule(df: pl.DataFrame, horizon: int) -> pl.DataFrame:
    """在整个评估面板中每隔一个预测期选取一个时间戳，并生成统一计划。"""
    return (
        df.select("timestamp")
        .unique()
        .sort("timestamp")
        .with_row_index("time_index")
        .filter(pl.col("time_index") % horizon == 0)
        .select("timestamp")
    )


# %% [markdown]
# 三种配置方法共用按正分数选择的 top-$K$ 集合。只有集合内的权重不同，因此可以单独比较头寸规模规则。


# %%
def build_portfolio_returns(
    df: pl.DataFrame,
    widths: pl.DataFrame,
    id_col: str,
    top_k: int,
    horizon: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """构建不重叠的验证收益和使用原生实体标识符的权重。"""
    panel = df.join(
        widths.select(id_col, "fold", "width"), on=[id_col, "fold"], how="inner"
    ).drop_nulls(subset=["prediction", "actual", "width"])
    panel = panel.join(nonoverlap_schedule(panel, horizon), on="timestamp", how="inner")
    panel = panel.filter(pl.col("prediction") > 0).with_columns(
        rank=pl.col("prediction").rank(method="ordinal", descending=True).over("timestamp")
    )
    top = panel.filter(pl.col("rank") <= top_k)

    inv_w = 1.0 / pl.col("width")
    score = pl.col("prediction")

    top = top.with_columns(
        w_ew=pl.lit(1.0) / pl.len().over("timestamp"),
        w_conf=inv_w / inv_w.sum().over("timestamp"),
        w_score=score / score.sum().over("timestamp"),
    )

    realized = (
        top.group_by("timestamp")
        .agg(
            ret_ew=(pl.col("w_ew") * pl.col("actual")).sum(),
            ret_conf=(pl.col("w_conf") * pl.col("actual")).sum(),
            ret_score=(pl.col("w_score") * pl.col("actual")).sum(),
        )
        .sort("timestamp")
    )
    weights_long = top.select("timestamp", id_col, "w_ew", "w_conf", "w_score").sort(
        "timestamp", id_col
    )
    return realized, weights_long


# %% [markdown]
# 单边换手率是权重变化 $L_1$ 范数的一半。乘以二分之一可以避免把每笔卖出及其对应的买入重复计作两次再配置。


# %%
def compute_turnover(weights_long: pl.DataFrame, id_col: str, weight_col: str) -> float:
    """返回相邻再平衡之间的平均单边换手率。"""
    w = weights_long.pivot(
        index="timestamp", on=id_col, values=weight_col, aggregate_function="first"
    ).fill_null(0.0)
    arr = w.drop("timestamp").to_numpy()
    if arr.shape[0] < 2:
        return float("nan")
    return float(0.5 * np.mean(np.abs(np.diff(arr, axis=0)).sum(axis=1)))


# %% [markdown]
# 四项统计量来自 `ml4t.diagnostic`，此处不再重新实现。每项函数使用一年中不重叠预测期的数量，而非日频的252期：收益序列每次再平衡只有一个观测值，并非每个交易时段都有观测；若按日频进行年化，所有比率都会被放大。`annual_return` 根据实际路径进行复合，而非采用算术平均收益，因此与同一路径计算出的回撤口径一致。


# %%
def metric_block(
    rets: pl.DataFrame, weights: pl.DataFrame, id_col: str, horizon: int
) -> dict[str, dict[str, float]]:
    """为三种配置方法计算与收益路径一致的验证指标。"""
    periods_per_year = TRADING_DAYS_PER_YEAR / horizon

    out: dict[str, dict[str, float]] = {}
    for name, ret_col, w_col in [
        ("baseline_equal_weight", "ret_ew", "w_ew"),
        ("conformal_weighted", "ret_conf", "w_conf"),
        ("score_weighted", "ret_score", "w_score"),
    ]:
        r = rets[ret_col].to_numpy()
        out[name] = {
            "sharpe": sharpe_ratio(r, periods_per_year=periods_per_year),
            "sortino": sortino_ratio(r, periods_per_year=periods_per_year),
            "max_drawdown": float(max_drawdown(r)),
            "win_rate": float((r > 0).mean()),
            "avg_turnover": compute_turnover(weights, id_col, w_col),
            "n_obs": int(r.shape[0]),
            "ann_return": annual_return(r, periods_per_year=periods_per_year),
        }
    return out


# %% [markdown]
# **关于再平衡和年化。** 预测面板是日频的，但每行的 `actual` 是未来5日或21日收益。为避免重叠收益导致 Sharpe 被放大、回撤核算失准，使用一个全局计划每隔 `HORIZON` 个交易日取一次样本，不在折边界处重置。Sharpe 按 $\sqrt{252/h}$ 年化：ETF 的 $h=21$，因此年化因子为 $\sqrt{252/21}$；CME 的 $h=5$，年化因子为 $\sqrt{252/5}$。每个再平衡日期 $t$ 的组合实现收益为 $\sum_i w_{i,t}\,y_{i,t}$，其中 $y_{i,t}$ 为 $h$ 日远期收益；该批资产持有至到期，不在期间内再平衡。

# %% [markdown]
# 两个案例研究采用相同的表格结构，因此两个部分的解读方式一致。


# %%
def allocator_table(metrics: dict[str, dict[str, float]]) -> pl.DataFrame:
    """每种头寸规模规则占一行，列出第8节图示中的四项指标。"""
    labels = {
        "baseline_equal_weight": "Equal weight",
        "conformal_weighted": "Conformal weighted",
        "score_weighted": "Score weighted",
    }
    return pl.DataFrame(
        [
            {
                "sizing rule": label,
                "annualized Sharpe": metrics[key]["sharpe"],
                "annualized return": metrics[key]["ann_return"],
                "maximum drawdown": metrics[key]["max_drawdown"],
                "mean one-way turnover": metrics[key]["avg_turnover"],
            }
            for key, label in labels.items()
        ]
    )


# %% [markdown]
# <a id="6-etfs-fwd_ret_21d"></a>
#
# ## 6. ETF（`fwd_ret_21d`）
#
# 排除首个验证折，因为该折没有严格来自过去的校准残差。其余折共用一个全局21个交易时段的再平衡计划。这些指标比较的是所选 GBM 验证面板上的配置方法，不是最终留出集表现。

# %%
etf_rets, etf_weights = build_portfolio_returns(
    preds["etfs"], widths["etfs"], "symbol", TOP_K_ETF, HORIZON_ETF
)
etf_metrics = metric_block(etf_rets, etf_weights, "symbol", HORIZON_ETF)
print(f"ETFs: {etf_rets.height} non-overlapping validation rebalances")

# %%
allocator_table(etf_metrics)

# %% [markdown]
# <a id="7-cme-futures-fwd_ret_5d"></a>
#
# ## 7. CME 期货（`fwd_ret_5d`）
#
# 同一协议也会排除首折，并在其余数据上使用全局五个交易时段的计划。实体值是 CME 产品根代码；与其他案例研究一样，预测产物会将其存储在 `symbol` 列中。

# %%
cme_rets, cme_weights = build_portfolio_returns(
    preds["cme_futures"], widths["cme_futures"], "symbol", TOP_K_CME, HORIZON_CME
)
cme_metrics = metric_block(cme_rets, cme_weights, "symbol", HORIZON_CME)
print(f"CME futures: {cme_rets.height} non-overlapping validation rebalances")

# %%
allocator_table(cme_metrics)

# %% [markdown]
# <a id="8-allocation-trade-offs-on-validation"></a>
#
# ## 8. 验证集上的配置取舍
#
# 每个面板都使用相同的案例研究横轴和配置器配色。Sharpe 和年化收益衡量回报，最大回撤衡量路径风险，单边换手率则反映各头寸规模规则调整仓位的积极程度。

# %%
case_metrics = {"ETFs": etf_metrics, "CME futures": cme_metrics}
method_keys = ["baseline_equal_weight", "conformal_weighted", "score_weighted"]
method_labels = ["Equal weight", "Conformal", "Score"]
metric_specs = [
    ("sharpe", "Annualized Sharpe"),
    ("ann_return", "Annualized return"),
    ("max_drawdown", "Maximum drawdown"),
    ("avg_turnover", "Mean one-way turnover"),
]

fig, axes = plt.subplots(2, 2, figsize=FIGSIZE["dashboard_2x2"])
x = np.arange(len(case_metrics))
bar_width = 0.24
colors = ml4t_palette(3, categorical=True)
legend_handles = []
for panel_index, (ax, (metric, label)) in enumerate(zip(axes.flat, metric_specs, strict=True)):
    for offset, (method, method_label, color) in enumerate(
        zip(method_keys, method_labels, colors, strict=True)
    ):
        values = [metrics[method][metric] for metrics in case_metrics.values()]
        bars = ax.bar(
            x + (offset - 1) * bar_width, values, bar_width, label=method_label, color=color
        )
        if panel_index == 0:
            legend_handles.append(bars)
    zero_line(ax)
    ax.set_xticks(x, case_metrics.keys())
    ax.set_ylabel(label)
    if metric in {"ann_return", "max_drawdown"}:
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")

fig.suptitle("Four measures of the same three sizing rules, on two panels")
fig.legend(legend_handles, method_labels, loc="outside lower center", ncol=3)
show_with_alt(
    fig,
    "Four panels comparing equal-weight, conformal and score-weighted sizing on the ETF and CME panels: annualized Sharpe, annualized return, maximum drawdown and mean one-way turnover, three grouped bars per case study in each panel.",
)

# %% [markdown] tags=["results"]
# <a id="what-this-run-produced"></a>
#
# ### 本次运行的结果
#
# 两个面板，三种头寸规模规则，每种规则有四项指标——数值分别列在第6、7节，并共同绘制在四面板图中。每次再平衡时，三种规则都使用相同的资产选择结果，因此它们之间的任何差异都只来自权重。
#
# 应将 Sharpe 面板与换手率面板对照解读，而不要单独看 Sharpe。如果某头寸规模规则提高了 Sharpe，却也增加了换手，那么目前还不能证明它值得采用：该比较没有扣除换手成本，第18章会衡量成本影响。两个案例研究中的底层信号强度也不同，第3节用平均 IC 的 HAC t 统计量报告了这一点——如果信号不能对收益进行排序，那么无论算出的 Sharpe 如何，这种头寸规模规则都只是在重新缩放噪声。

# %% [markdown]
# <a id="key-takeaways"></a>
#
# ## 要点总结
#
# 1. **逐实体校准产生头寸规模信号。** 汇总校准会在每折生成一个统一宽度，使区间宽度倒数加权退化为等权。有限样本 Mondrian 区间宽度只使用在下一折开始之前其标签已可用的历史残差；首个未校准折会被排除，而不是使用未来数据填充。
#
# 2. **按区间宽度倒数配置，赌的是残差离散程度保持稳定。** 模型过去残差较窄的实体会获得更多资金。只有当校准窗口中残差较窄的实体在评估窗口中仍保持这一特征时，这种做法才有帮助；保形预测无法对此作出保证，是否成立要看打印出的比较结果。
#
# 3. **区间宽度存在离散差异是必要条件，但还不够。** 区间宽度倒数权重偏离等权的程度，取决于实体间宽度差异有多大；若面板中的宽度非常接近，组合就不会有明显变化。宽度离散差异使该规则能够调整配置，但不保证调整后会有收益。不确定性只能改变头寸规模，不能凭空创造预测方向。
#
# 4. **将这些结果视为验证集诊断。** GBM 是根据同一注册表面板的验证 IC 选出的。在将任何配置器排名视为样本外证据之前，必须使用未被任何选择步骤查看过的留出集。
#
# **下一步**：[`08_library_comparison`](08_library_comparison.ipynb) 将四个配置库用于同一问题，并比较各自的结果。
#
# **书中对应内容**：第17.4节将保形加权配置与逆波动率、按预测得分加权和等权基线并列介绍。
