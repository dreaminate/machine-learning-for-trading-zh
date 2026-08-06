"""第 11-15 章洞察 notebook 使用的跨案例聚合工具。

本模块在 ``model_analysis`` 的逐案例 spine-v2 工具之上增加一层轻量聚合，
用于汇总多个案例，并提供森林图绘制函数。

用法：

    from case_studies.utils.insight_chapter import (
        collect_rank1_per_cs,
        collect_fold_ic_per_cs,
        collect_multi_label_per_cs,
        collect_grid_per_cs,
        collect_gbm_checkpoint_trajectories,
        parse_gbm_config,
        plot_cross_cs_forest,
    )
    from case_studies.utils.analytics import CASE_STUDY_IDS

    rank1 = collect_rank1_per_cs(CASE_STUDY_IDS, family="linear")
    plot_cross_cs_forest(rank1, family="linear",
                         title="Linear: rank-1 per case study (primary label)")
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Callable, Iterable

import polars as pl

# ml4t.diagnostic 会 dlopen cudart；先加载 torch，确保优先使用其自带的
# CUDA runtime。处理方式与 case_studies/utils/model_analysis.py 一致。
import torch  # noqa: F401

from case_studies.utils.analytics import PRIMARY_LABELS, SHORT_NAMES
from case_studies.utils.model_analysis import (
    load_fold_metrics_from_registry,
    load_metrics_from_registry,
)
from utils.paths import get_case_study_dir

LabelResolver = Callable[[str], str | None]

# collect_rank1_per_cs() 的标准 schema。若所有案例的 registry 均无记录，
# 返回带该 schema 的空 DataFrame，使下游 `.select("short_name", ...)`
# 调用显示“无记录”，而不是难以定位的 ColumnNotFoundError。
_RANK1_SCHEMA: dict[str, pl.DataType] = {
    "case_study": pl.Utf8,
    "short_name": pl.Utf8,
    "family": pl.Utf8,
    "label": pl.Utf8,
    "config_name": pl.Utf8,
    "checkpoint_value": pl.Float64,
    "checkpoint_kind": pl.Utf8,
    "ic_mean": pl.Float64,
    "ic_std": pl.Float64,
    "ic_mean_daily": pl.Float64,
    "ic_se_hac": pl.Float64,
    "ic_ci_lo": pl.Float64,
    "ic_ci_hi": pl.Float64,
    "ic_t_hac": pl.Float64,
    "ic_p_hac": pl.Float64,
    "ic_n_days": pl.Int64,
    "ic_hac_lag": pl.Int64,
    "ic_boot_lo": pl.Float64,
    "ic_boot_hi": pl.Float64,
}


def _resolve_label(case_study: str, label_resolver: LabelResolver | None) -> str:
    if label_resolver is None:
        return PRIMARY_LABELS[case_study]
    out = label_resolver(case_study)
    return out if out is not None else PRIMARY_LABELS[case_study]


def collect_rank1_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
) -> pl.DataFrame:
    """按日频 pooled IC 选出各案例的 rank-1 (config, checkpoint)。

    对每个案例查询 registry 中的 ``(family, label)`` 记录，其中
    ``label = label_resolver(cs) or PRIMARY_LABELS[cs]``；仅保留已填充
    ``ic_mean_daily`` 的记录，并返回 IC 最高的一行。

    返回字段：case_study、short_name、family、label、config_name、
    checkpoint_value, checkpoint_kind, ic_mean, ic_std, ic_mean_daily,
    ic_se_hac, ic_ci_lo, ic_ci_hi, ic_t_hac, ic_p_hac, ic_n_days,
    ic_hac_lag, ic_boot_lo, ic_boot_hi.
    """
    frames = []
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        df = load_metrics_from_registry(cs, label=label, families=[family])
        if df.is_empty():
            continue
        df = df.filter(pl.col("ic_mean_daily").is_not_null())
        if df.is_empty():
            continue
        best = (
            df.sort("ic_mean_daily", descending=True)
            .head(1)
            .with_columns(
                pl.lit(cs).alias("case_study"),
                pl.lit(SHORT_NAMES.get(cs, cs)).alias("short_name"),
            )
        )
        frames.append(best)
    if not frames:
        return pl.DataFrame(schema=_RANK1_SCHEMA)
    out = pl.concat(frames, how="diagonal_relaxed")
    front = ["case_study", "short_name", "family", "label", "config_name"]
    rest = [c for c in out.columns if c not in front]
    return out.select(front + rest)


def collect_fold_ic_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
) -> pl.DataFrame:
    """读取各案例 rank-1 (config, checkpoint) 的逐 fold IC。

    先用 :func:`collect_rank1_per_cs` 确定各案例的 rank-1 记录，再从
    ``fold_metrics`` 提取对应 (config, checkpoint) 的 fold 级 IC。
    对没有 checkpoint 的线性模型使用空值安全匹配。

    返回字段：case_study、short_name、family、config_name、label、
    fold_id, ic, ic_std, n_entities, rmse, mae.
    """
    rank1 = collect_rank1_per_cs(case_studies, family, label_resolver)
    if rank1.is_empty():
        return pl.DataFrame()

    frames = []
    for row in rank1.iter_rows(named=True):
        cs = row["case_study"]
        folds = load_fold_metrics_from_registry(cs, label=row["label"], families=[family])
        if folds.is_empty():
            continue
        cp = row["checkpoint_value"]
        cond = pl.col("config_name") == row["config_name"]
        cond = cond & (
            pl.col("checkpoint_value").is_null()
            if cp is None
            else (pl.col("checkpoint_value") == cp)
        )
        f = folds.filter(cond)
        if f.is_empty():
            continue
        f = f.with_columns(
            pl.lit(cs).alias("case_study"),
            pl.lit(SHORT_NAMES.get(cs, cs)).alias("short_name"),
        )
        frames.append(
            f.select(
                "case_study",
                "short_name",
                "family",
                "config_name",
                "label",
                "fold_id",
                "ic",
                "ic_std",
                "n_entities",
                "rmse",
                "mae",
            )
        )
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames, how="diagonal_relaxed")


def collect_multi_label_per_cs(
    case_studies: Iterable[str],
    family: str,
    labels: list[str] | Callable[[str], list[str]],
) -> pl.DataFrame:
    """按日频 pooled IC 选出各 (CS, label) 的 rank-1 (config, checkpoint)。

    ``labels`` 可以是适用于所有案例的固定标签列表，也可以是按案例返回标签集的
    ``cs -> list[label]`` 函数。缺失的 (CS, label) 组合直接跳过；覆盖缺口表现为
    结果中缺少相应记录。

    返回字段：case_study、short_name、family、label、config_name、
    checkpoint_value, checkpoint_kind, ic_mean_daily, ic_ci_lo, ic_ci_hi,
    ic_t_hac, ic_n_days.
    """
    frames = []
    for cs in case_studies:
        cs_labels = labels(cs) if callable(labels) else labels
        for lbl in cs_labels:
            df = load_metrics_from_registry(cs, label=lbl, families=[family])
            if df.is_empty():
                continue
            df = df.filter(pl.col("ic_mean_daily").is_not_null())
            if df.is_empty():
                continue
            best = (
                df.sort("ic_mean_daily", descending=True)
                .head(1)
                .with_columns(
                    pl.lit(cs).alias("case_study"),
                    pl.lit(SHORT_NAMES.get(cs, cs)).alias("short_name"),
                )
            )
            frames.append(best)
    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames, how="diagonal_relaxed")
    keep = [
        "case_study",
        "short_name",
        "family",
        "label",
        "config_name",
        "checkpoint_value",
        "checkpoint_kind",
        "ic_mean_daily",
        "ic_ci_lo",
        "ic_ci_hi",
        "ic_t_hac",
        "ic_n_days",
    ]
    return out.select([c for c in keep if c in out.columns])


def plot_cross_cs_forest(
    df: pl.DataFrame,
    family: str,
    title: str,
    *,
    sort_by: str = "ic_mean_daily",
    figsize: tuple[float, float] | None = None,
    sig_t: float = 2.0,
):
    """绘制各案例 rank-1 日频 pooled IC 及 HAC 95% CI 森林图。

    标记样式表示 HAC 置信区间是否排除零：
      - 实心圆：|t_hac| > sig_t，可与零区分；
      - 空心圆：|t_hac| <= sig_t，置信区间覆盖零。

    Y 轴按 ``sort_by`` 升序排列，因此最大值位于顶部。

    返回 ``(fig, ax)``。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, f"No {family} runs in registry", ha="center", va="center")
        ax.set_title(title)
        ax.set_axis_off()
        return fig, ax

    d = df.sort(sort_by, descending=False, nulls_last=False).to_pandas()
    n = len(d)
    if figsize is None:
        figsize = (7.5, max(2.5, 0.45 * n + 1.2))
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(n)
    ic = d["ic_mean_daily"].to_numpy()
    lo = d["ic_ci_lo"].to_numpy()
    hi = d["ic_ci_hi"].to_numpy()
    t_hac = d["ic_t_hac"].to_numpy() if "ic_t_hac" in d.columns else np.full(n, np.nan)

    ax.errorbar(
        ic,
        y,
        xerr=[ic - lo, hi - ic],
        fmt="none",
        color="#444",
        lw=1.0,
        capsize=3,
    )
    t_arr = np.asarray(t_hac, dtype=float)
    sig = (np.abs(t_arr) > sig_t) & ~np.isnan(t_arr)
    if sig.any():
        ax.scatter(
            ic[sig],
            y[sig],
            s=60,
            marker="o",
            facecolor="#1f77b4",
            edgecolor="#1f77b4",
            zorder=3,
            label=f"|t_hac| > {sig_t:g}",
        )
    if (~sig).any():
        ax.scatter(
            ic[~sig],
            y[~sig],
            s=60,
            marker="o",
            facecolor="white",
            edgecolor="#1f77b4",
            zorder=3,
            label=f"|t_hac| ≤ {sig_t:g}",
        )

    ax.axvline(0, color="#888", lw=0.7, linestyle="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d["short_name"].tolist())
    ax.set_xlabel("Daily-pooled IC (HAC 95% CI)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    return fig, ax


def plot_per_fold_violin(
    fold_df: pl.DataFrame,
    order: list[str],
    *,
    title: str,
    figsize: tuple[float, float] | None = None,
    jitter_color: str = "#3B82F6",
):
    """绘制各案例逐 fold IC 的箱线图与散点图。

    ``fold_df`` 必须包含 ``short_name`` 和 ``ic`` 字段。``order`` 指定案例
    从左到右的展示顺序；``fold_df`` 中不存在的案例会被跳过。
    """
    import matplotlib.pyplot as plt
    import numpy as np

    present = [c for c in order if c in fold_df["short_name"].unique().to_list()]
    if not present:
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, "No fold IC data", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    if figsize is None:
        figsize = (max(6.5, 1.0 * len(present) + 2), 4.5)
    fig, ax = plt.subplots(figsize=figsize)
    data = [fold_df.filter(pl.col("short_name") == cs)["ic"].to_numpy() for cs in present]
    positions = np.arange(len(present))
    ax.boxplot(data, positions=positions, widths=0.55, showfliers=True)
    for i, arr in enumerate(data):
        if len(arr):
            ax.scatter(np.full(len(arr), i), arr, alpha=0.5, s=14, color=jitter_color)
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_xticks(positions)
    ax.set_xticklabels(present, rotation=30, ha="right")
    ax.set_ylabel("Per-fold Spearman IC")
    ax.set_title(title)
    fig.tight_layout()
    return fig, ax


def _rank1_full_coverage_hash(case_study: str, label: str) -> str | None:
    """返回无缺失 fold 且日频 IC 最高的线性配置 validation prediction_hash。

    选择过程考虑覆盖率：若某项配置在部分 fold 的路径退化为零，相应 fold 的 IC
    会是 NULL，其日频 IC 只在更少日期上汇总。直接使用 ``MAX(ic_mean_daily)``
    可能选中基于不可比子样本评估的配置。因此这里只在 ``fold_metrics`` 中 IC
    不含 NULL 的配置间排序。若 registry 中该标签没有覆盖完整的线性模型记录，
    则返回 None。
    """
    db_path = get_case_study_dir(case_study) / "run_log" / "registry.db"
    if not db_path.exists():
        return None
    with sqlite3.connect(db_path) as db:
        rows = db.execute(
            """
            SELECT p.prediction_hash, pm.ic_mean_daily,
                   (SELECT COUNT(*) FROM fold_metrics fm
                    WHERE fm.prediction_hash = p.prediction_hash AND fm.ic IS NULL) AS n_null
            FROM training_runs t
            JOIN prediction_sets p ON p.training_hash = t.training_hash AND p.split = 'validation'
            JOIN prediction_metrics pm ON pm.prediction_hash = p.prediction_hash
            WHERE t.family = 'linear' AND t.label = ? AND pm.ic_mean_daily IS NOT NULL
            """,
            (label,),
        ).fetchall()
    full = [r for r in rows if r[2] == 0]
    if not full:
        return None
    full.sort(key=lambda r: -r[1])
    return full[0][0]


def plot_rolling_daily_ic(
    case_studies: Iterable[str],
    *,
    window: int = 63,
    label_resolver: LabelResolver | None = None,
    common_window: bool = True,
    title: str = "Persistence of linear ranking signal (rolling daily IC)",
    figsize: tuple[float, float] = (10, 4),
    colors: list[str] | None = None,
):
    """绘制各案例 rank-1 线性模型日频 IC 滚动均值的持续性图。

    对每个案例选取考虑覆盖率的 rank-1 线性配置，即日频 IC 最高且没有缺失 fold
    的配置；从 ``daily_metrics.parquet`` 加载逐日 IC，在每个日历日内对重叠 fold
    求平均，再绘制 ``window`` 日滚动均值，其中 63 日约为三个交易月。

    各案例的验证期不同，只有日期区间重叠时才能共用日历轴。设置
    ``common_window=True`` 后，序列会裁剪到所有输入案例日期区间的交集；因此应只
    传入验证期重叠的案例，例如 2016-2023 年的 ``etfs`` 与 ``fx_pairs``。
    缺少日频 IC 序列的案例会被跳过。

    返回 ``(fig, ax)``。
    """
    import matplotlib.pyplot as plt

    from case_studies.utils.model_analysis import load_daily_metrics_series

    if colors is None:
        from utils.style import COLORS

        colors = [COLORS["blue"], COLORS["amber"], COLORS["copper"], COLORS["slate"]]

    series: dict[str, pl.DataFrame] = {}
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        h = _rank1_full_coverage_hash(cs, label)
        if h is None:
            continue
        d = load_daily_metrics_series(cs, h)
        if d.is_empty() or "date" not in d.columns:
            continue
        roll = (
            d.group_by("date")
            .agg(pl.col("ic").mean())
            .sort("date")
            .with_columns(
                pl.col("ic").rolling_mean(window_size=window, min_periods=window).alias("roll")
            )
            .drop_nulls("roll")
        )
        if not roll.is_empty():
            series[cs] = roll

    fig, ax = plt.subplots(figsize=figsize)
    if not series:
        ax.text(0.5, 0.5, "No daily-IC series available", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    lo = max(s["date"].min() for s in series.values()) if common_window else None
    hi = min(s["date"].max() for s in series.values()) if common_window else None
    for idx, (cs, roll) in enumerate(series.items()):
        sub = roll
        if common_window:
            sub = roll.filter((pl.col("date") >= lo) & (pl.col("date") <= hi))
        ax.plot(
            sub["date"].to_numpy(),
            sub["roll"].to_numpy(),
            color=colors[idx % len(colors)],
            linewidth=1.6,
            label=SHORT_NAMES.get(cs, cs),
        )
    ax.axhline(0, color="#888", linewidth=0.8, linestyle="--")
    ax.set_ylabel(f"{window}-day rolling daily IC")
    ax.set_xlabel("Validation date")
    ax.set_title(title)
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    return fig, ax


# 各章洞察 notebook 共用的 horizon 到交易日映射
HORIZON_DAYS: dict[str, float] = {
    "fwd_ret_5m": 5 / (6.5 * 60),
    "fwd_ret_15m": 15 / (6.5 * 60),
    "fwd_ret_60m": 60 / (6.5 * 60),
    "fwd_ret_8h": 1.0 / 3,
    "fwd_ret_24h": 1.0,
    "fwd_ret_1d": 1.0,
    "fwd_ret_5d": 5.0,
    "fwd_ret_10d": 10.0,
    "fwd_ret_21d": 21.0,
    "fwd_ret_1m": 21.0,
    "fwd_ret_3m": 63.0,
    "fwd_ret_1m_win": 21.0,
    "fwd_ret_risk_adj_5d": 5.0,
}


def plot_multi_label_horizon(
    horizon_df: pl.DataFrame,
    *,
    title: str,
    min_labels_per_cs: int = 2,
    figsize: tuple[float, float] = (10, 5),
    palette: list[str] | None = None,
):
    """绘制各案例日频 pooled IC 与交易日 horizon 的分面图。

    ``horizon_df`` 必须包含 ``short_name``、``label``、``ic_mean_daily``、
    ``ic_ci_lo``、``ic_ci_hi``。能够映射的 horizon 少于 ``min_labels_per_cs``
    的案例不进入图表；这反映数据覆盖情况，并非程序缺陷。
    """
    import matplotlib.pyplot as plt

    plot_df = horizon_df.with_columns(
        horizon_days=pl.col("label").replace_strict(HORIZON_DAYS, default=None).cast(pl.Float64),
    ).filter(pl.col("horizon_days").is_not_null())
    multi_cs = (
        plot_df.group_by("short_name")
        .len()
        .filter(pl.col("len") >= min_labels_per_cs)["short_name"]
        .to_list()
    )
    plot_df = plot_df.filter(pl.col("short_name").is_in(multi_cs))
    if plot_df.is_empty():
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.text(0.5, 0.5, "No multi-horizon coverage", ha="center", va="center")
        ax.set_axis_off()
        return fig, ax

    fig, ax = plt.subplots(figsize=figsize)
    if palette is None:
        from utils.style import COLORS

        palette = [
            COLORS["blue"],
            COLORS["amber"],
            COLORS["copper"],
            COLORS["positive"],
            COLORS["negative"],
            COLORS["neutral"],
            COLORS["slate"],
            COLORS["amber_light"],
        ]
    cs_sorted = sorted(plot_df["short_name"].unique().to_list())
    markers = ["o", "s", "D", "^", "v", "P", "X", "*"]
    linestyles = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
    for idx, cs in enumerate(cs_sorted):
        sub = plot_df.filter(pl.col("short_name") == cs).sort("horizon_days")
        if sub.height < 2:
            continue
        x = sub["horizon_days"].to_numpy()
        ic = sub["ic_mean_daily"].to_numpy()
        lo = sub["ic_ci_lo"].to_numpy()
        hi = sub["ic_ci_hi"].to_numpy()
        color = palette[idx % len(palette)]
        ax.fill_between(x, lo, hi, color=color, alpha=0.12)
        ax.plot(
            x,
            ic,
            marker=markers[idx % len(markers)],
            linestyle=linestyles[idx % len(linestyles)],
            color=color,
            label=cs,
            linewidth=1.6,
            markersize=6,
            alpha=0.9,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Horizon (trading days, log scale)")
    ax.set_ylabel("Daily-pooled IC (HAC 95 % CI band)")
    ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
    ax.set_title(title)
    ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig, ax


def parse_gbm_config(config: str) -> dict:
    """将 GBM ``config_name`` 解析为 profile、loss、leaves 和 objective_kind。

    示例
    --------
    >>> parse_gbm_config("leaves_31_huber")
    {"profile": "leaves_31", "loss": "huber", "leaves": 31, "objective_kind": "regression"}
    >>> parse_gbm_config("default_binary")
    {"profile": "default", "loss": "binary", "leaves": None, "objective_kind": "classification"}
    """
    out = {"profile": config, "loss": "unknown", "leaves": None, "objective_kind": "regression"}
    parts = config.rsplit("_", 1)
    if len(parts) == 2 and parts[1] in ("mse", "mae", "huber"):
        out["profile"], out["loss"] = parts
    elif config.endswith("_binary"):
        out["loss"] = "binary"
        out["objective_kind"] = "classification"
        out["profile"] = config.removesuffix("_binary")
    if "leaves_" in out["profile"]:
        with contextlib.suppress(ValueError, IndexError):
            out["leaves"] = int(out["profile"].split("_")[1])
    return out


def collect_grid_per_cs(
    case_studies: Iterable[str],
    family: str,
    label_resolver: LabelResolver | None = None,
    config_parser: Callable[[str], dict] | None = None,
) -> pl.DataFrame:
    """按日频 pooled IC 计算各 (CS, config) 的 rank-1 IC，仅使用主标签。

    对每个案例加载已解析标签对应的模型族指标，再按 ``config_name`` 分组，保留
    各配置 IC 最高的一行。若提供 ``config_parser``，例如 GBM 使用
    :func:`parse_gbm_config`，则将其返回键作为扁平字段合并到输出记录。

    返回 long-form DataFrame，至少包含 ``case_study``、``short_name``、
    ``config_name``、``ic_mean_daily``、``ic_ci_lo``、``ic_ci_hi``、
    ``ic_t_hac``、``checkpoint_value``，以及 ``config_parser`` 生成的字段。

    这里显式使用 ``schema_overrides``，避免 ``checkpoint_value``、``leaves``
    等同时含 None 与 int 的字段干扰 Polars 基于首行推断 schema。
    """
    rows = []
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        df = load_metrics_from_registry(cs, label=label, families=[family])
        if df.is_empty():
            continue
        df = df.filter(pl.col("ic_mean_daily").is_not_null())
        if df.is_empty():
            continue
        best = (
            df.sort("ic_mean_daily", descending=True, nulls_last=True)
            .group_by("config_name")
            .first()
        )
        for r in best.iter_rows(named=True):
            row = {
                "case_study": cs,
                "short_name": SHORT_NAMES.get(cs, cs),
                "config_name": r["config_name"],
                "ic_mean_daily": r["ic_mean_daily"],
                "ic_ci_lo": r["ic_ci_lo"],
                "ic_ci_hi": r["ic_ci_hi"],
                "ic_t_hac": r["ic_t_hac"],
                "checkpoint_value": r["checkpoint_value"],
            }
            if config_parser is not None:
                row.update(config_parser(r["config_name"]))
            rows.append(row)
    overrides: dict[str, pl.DataType] = {
        "checkpoint_value": pl.Int64,
        "leaves": pl.Int64,
    }
    if not rows:
        return pl.DataFrame(
            schema={
                "case_study": pl.Utf8,
                "short_name": pl.Utf8,
                "config_name": pl.Utf8,
                "ic_mean_daily": pl.Float64,
                "ic_ci_lo": pl.Float64,
                "ic_ci_hi": pl.Float64,
                "ic_t_hac": pl.Float64,
                "checkpoint_value": pl.Int64,
            }
        )
    return pl.DataFrame(rows, schema_overrides=overrides)


def collect_gbm_checkpoint_trajectories(
    case_studies: Iterable[str],
    label_resolver: LabelResolver | None = None,
) -> pl.DataFrame:
    """读取各案例 rank-1 GBM 配置的逐 checkpoint IC 轨迹。

    boosting runner 每隔 ``checkpoint_interval`` 记录一次平均横截面 IC，默认每
    50 棵树记录一次，直至 ``n_trees``，并将结果写入训练目录中的
    ``learning_curves.parquet``。``prediction_metrics`` 表只保存 early stopping
    后的最终 IC，因此完整轨迹必须直接从这些 parquet 文件读取。

    对每个案例，本函数执行以下步骤：

    1. 按日频 pooled IC，在已解析标签上找出 rank-1 GBM
       ``(config, training_hash)``；
    2. 从该训练运行目录读取 ``learning_curves.parquet``；
    3. 返回以 ``(case_study, short_name, config_name, iteration, ic_mean,
       ic_std)`` 为键的整洁 long-form DataFrame。

    rank-1 配置缺少学习曲线文件的案例会被跳过。
    """
    from case_studies.utils.registry import get_training_dir

    frames = []
    for cs in case_studies:
        label = _resolve_label(cs, label_resolver)
        db_path = get_case_study_dir(cs) / "run_log" / "registry.db"
        if not db_path.exists():
            continue
        with sqlite3.connect(db_path) as db:
            cur = db.cursor()
            cur.execute(
                """
                SELECT tr.config_name, tr.spec_json
                FROM prediction_sets ps
                JOIN prediction_metrics pm ON pm.prediction_hash = ps.prediction_hash
                JOIN training_runs tr ON tr.training_hash = ps.training_hash
                WHERE tr.family = 'gbm'
                  AND ps.split = 'validation'
                  AND tr.label = ?
                  AND pm.ic_mean_daily IS NOT NULL
                ORDER BY pm.ic_mean_daily DESC
                LIMIT 1
                """,
                (label,),
            )
            row = cur.fetchone()
        if row is None:
            continue
        cfg, spec_json = row
        spec = json.loads(spec_json)
        lc_path = get_training_dir(cs, spec) / "learning_curves.parquet"
        if not lc_path.exists():
            continue
        lc = pl.read_parquet(lc_path)
        if lc.is_empty() or "iteration" not in lc.columns:
            continue
        traj = (
            lc.filter(pl.col("config") == cfg)
            .group_by("iteration")
            .agg(
                pl.col("ic_mean").mean().alias("ic_mean"),
                pl.col("ic_std").mean().alias("ic_std"),
            )
            .sort("iteration")
            .with_columns(
                pl.lit(cs).alias("case_study"),
                pl.lit(SHORT_NAMES.get(cs, cs)).alias("short_name"),
                pl.lit(cfg).alias("config_name"),
            )
            .select("case_study", "short_name", "config_name", "iteration", "ic_mean", "ic_std")
        )
        if not traj.is_empty():
            frames.append(traj)
    if not frames:
        return pl.DataFrame(
            schema={
                "case_study": pl.Utf8,
                "short_name": pl.Utf8,
                "config_name": pl.Utf8,
                "iteration": pl.Int64,
                "ic_mean": pl.Float64,
                "ic_std": pl.Float64,
            }
        )
    return pl.concat(frames)
