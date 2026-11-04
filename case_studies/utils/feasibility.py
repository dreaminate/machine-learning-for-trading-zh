"""``01_feasibility_analysis`` 九个笔记本共用的诊断工具。

这里的每个辅助函数都以适用于面板数据的形式，回答该阶段针对每个案例研究提出的问题。笔记本
负责数据加载、绘图和解读；本模块集中放置那些正确实现起来比单个代码单元更长的统计量。
"""

from __future__ import annotations

import numpy as np
import polars as pl

__all__ = ["cross_sectional_persistence", "exceedance_curve", "fold_timeline", "panel_acf"]


def fold_timeline(ax, splits: list[dict], *, holdout: tuple[str, str]) -> None:
    """根据调用方已有的边界，在 ``ax`` 上绘制滚动前向折。

    :func:`ml4t.diagnostic.visualization.cv_plots.plot_cv_folds` 接受一个切分器，并对传入的任意时
    间轴重新切分。因此，它绘制的图是第二次计算，可能与笔记本报告的结果不一致——此前在截断到最
    后一个验证日期的时间轴上，就出现过十一天的偏差。此函数直接绘制已给定的边界，因此图表不会
    与实际折划分脱节。

    Parameters
    ----------
    splits
        与 ``utils.cv_splits.generate_cv_splits`` 返回值相同：每折包含 ``fold``、
        ``train_start``、``train_end``、``val_start`` 和 ``val_end``。按切分器返回的顺序传入；
        此处会按最早时间优先绘制各行，使图表沿时间向前展开。``train_end`` 与 ``val_start`` 之间
        的区间是 purge gap，图中也会按此标出。

        每行沿用切分器自己的 ``fold`` 编号，该编号按时间先后递增，因此图中行越靠后，折编号越
        大。之后的各阶段也会使用同一个编号输出并索引表格；若改用行位置重新编号，图中的
        “Fold 0”就会与案例研究其余部分所报告的折不一致。

        调用方应根据自己持有的 splits 推断方向，而不是照抄此处的描述。直到 `ml4t-diagnostic`
        0.1.4 之前，这句话的方向正好相反；沿用该文档措辞的笔记本也都继承了这个错误。
    holdout
        留出期的起止时间；绘图时会在各折后方用阴影标出。
    """
    from matplotlib.patches import Patch

    from utils.style import COLORS

    bands = [
        ("train_start", "train_end", COLORS["blue"]),
        ("val_start", "val_end", COLORS["amber"]),
    ]
    splits = sorted(splits, key=lambda split: split["train_start"])
    for row, split in enumerate(splits):
        for lo, hi, color in bands:
            ax.barh(row, split[hi] - split[lo], left=split[lo], height=0.62, color=color)
        ax.barh(
            row,
            split["val_start"] - split["train_end"],
            left=split["train_end"],
            height=0.62,
            color=COLORS["silver_muted"],
        )
    ax.axvspan(*(np.datetime64(d) for d in holdout), color=COLORS["copper"], alpha=0.25)
    ax.set_yticks(range(len(splits)), [f"Fold {s['fold']}" for s in splits])
    ax.invert_yaxis()
    ax.legend(
        handles=[
            Patch(color=COLORS["blue"], label="training"),
            Patch(color=COLORS["silver_muted"], label="purge gap"),
            Patch(color=COLORS["amber"], label="validation"),
            Patch(color=COLORS["copper"], alpha=0.25, label="holdout"),
        ],
        frameon=False,
        fontsize=8,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )


def panel_acf(
    frame: pl.DataFrame,
    *,
    entity_col: str,
    value_col: str,
    max_lags: int,
    min_obs: int = 30,
    period_col: str | None = None,
) -> pl.DataFrame:
    """计算面板序列在实体内部的自相关，并汇总各实体的结果。

    若将面板堆叠后直接计算单序列 ACF，只要一个实体的最后一条观测紧接着另一个实体的第一条观测，
    结果就会把实体间的依赖也算进去。此函数分别计算每个实体的 ACF，并返回各滞后阶上的跨实体均
    值、实体曲线的第 10 和第 90 百分位数，以及两项辅助参照。

    每个实体使用的估计方法与 :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf` 相同；
    ``tests/test_feasibility_helpers.py`` 用无缺口序列固定了两种实现应保持一致。此处自行计算而
    不调用该库函数，是因为库中的估计器没有感知缺口的形式：``missing="drop"`` 会使缺口两侧的行直接相邻，
    ``missing="conservative"`` 会保留缺口，但按缺口移除的观测对比例缩小每个系数。在 20% 的时期缺失的
    面板上，后者会把一阶自相关 0.60 报告为 0.48。

    Parameters
    ----------
    frame
        长格式面板，每个实体每个时期一行，频率已调整为所需的自相关计算频率。
    entity_col, value_col
        实体标识列，以及需要与自身历史值计算相关性的序列列。
    max_lags
        返回的最高滞后阶。观测少于 ``max_lags + 1`` 的实体会跳过。
    min_obs
        实体至少需要多少条观测，才会纳入曲线计算。
    period_col
        整数时期索引，每个频率时期递增一步，且在实体内唯一。凡是实体可能缺少某个时期，都应提
        供此列。随后会将各实体序列放置到自己的稠密时期网格上，保留缺口并据此计算相关性，使滞
        后 *k* 阶曲线对应相隔 *k* 个时期的观测。若不提供此列，就会将相邻行视为连续时期；跨越
        缺失时期的观测对会被误算成相隔更短的滞后。在 ``us_equities_panel`` 的开发窗口中，这种
        错误每一万对观测中会影响一对；在日内面板或只在部分时期定义的载体上，比例会高得多。

    Returns
    -------
    pl.DataFrame
        包含列 ``lag``、``acf``、``acf_p10``、``acf_p90``、``band``、``pooled_se``、
        ``n_entities``、``obs_per_entity`` 和 ``n_dropped``。

        ``band`` 为 ``1.96 / sqrt(T)``，其中 ``T`` 是实体的平均序列长度；它是单个实体曲线的
        白噪声参考带，在日频面板上合适，但在日内面板上没有参考价值。日内面板中，为避免合并跨
        时段数据，单个实体只包含几十条观测，导致该参考带比估计值还宽。``pooled_se`` 是实际绘制
        的量——跨实体均值——的标准误，在此情形下仍可用。``obs_per_entity`` 是构造参考带所用的
        平均实体长度。

        ``n_entities`` **按滞后阶分别计数**。稀疏实体可能在滞后 1 阶有观测对，在滞后 12 阶却没有；
        它只在有观测对的滞后阶上贡献，而不会从整条曲线中剔除。不同滞后阶的计数若发生变化，每
        阶均值的样本集合也不同，该列会显示这一点。``n_dropped`` 统计在任何滞后阶上都没有贡献的
        实体，例如常数序列——它没有可报告的自相关。
    """
    curves: list[np.ndarray] = []
    lengths: list[int] = []
    dropped = 0
    for block in frame.partition_by(entity_col, maintain_order=True):
        series = _entity_series(block, value_col=value_col, period_col=period_col)
        observed = int(np.count_nonzero(~np.isnan(series)))
        if observed < max(min_obs, max_lags + 1):
            continue
        curve = _lag_exact_acf(series, max_lags)
        # 零方差实体在任何滞后阶都没有可报告的值。若普通均值纳入该实体，其 NaN 会传播到所有滞后阶，
        # 图表就会空白且不报错；10,587 家公司中的一家曾出现这一情况。
        if not np.any(np.isfinite(curve[1:])):
            dropped += 1
            continue
        curves.append(curve)
        lengths.append(observed)

    if not curves:
        raise ValueError(f"no {entity_col} carries {min_obs} observations of {value_col}")

    stacked = np.vstack(curves)
    finite = np.isfinite(stacked)
    obs_per_entity = float(np.mean(lengths))

    def per_lag(reduce) -> np.ndarray:
        out = np.full(max_lags + 1, np.nan)
        for lag in range(max_lags + 1):
            column = stacked[finite[:, lag], lag]
            if column.size:
                out[lag] = reduce(column)
        return out

    return pl.DataFrame(
        {
            "lag": np.arange(max_lags + 1),
            "acf": per_lag(np.mean),
            "acf_p10": per_lag(lambda c: np.percentile(c, 10)),
            "acf_p90": per_lag(lambda c: np.percentile(c, 90)),
            "band": np.full(max_lags + 1, 1.96 / np.sqrt(obs_per_entity)),
            "pooled_se": per_lag(
                lambda c: c.std(ddof=1) / np.sqrt(c.size) if c.size > 1 else np.nan
            ),
            "n_entities": finite.sum(axis=0),
            "obs_per_entity": np.full(max_lags + 1, obs_per_entity),
            "n_dropped": np.full(max_lags + 1, dropped),
        }
    )


def _lag_exact_acf(series: np.ndarray, max_lags: int) -> np.ndarray:
    """按观测位置（而不是行号）配对，计算单个序列的自相关。

    ``series`` 每个时期占一个元素，实体没有观测的时期填入 NaN。每个滞后阶只对实际存在的观测
    对求和，再除以观测对数量，因此缺口只会影响跨越该缺口的观测对，不会影响其他观测对。
    ``statsmodels`` 使用 ``(T - lag) / T`` 衰减项，并除以整个序列的方差；因此在无缺口序列上，
    此结果与 :func:`ml4t.diagnostic.evaluation.autocorrelation.compute_acf` 相同。

    常数序列没有自相关，因此返回全 NaN。
    """
    observed = ~np.isnan(series)
    n_observed = int(np.count_nonzero(observed))
    total = float(len(series))
    out = np.full(max_lags + 1, np.nan)
    if n_observed == 0 or total <= max_lags:
        return out

    centred = np.where(observed, series - series[observed].mean(), 0.0)
    variance = float(np.dot(centred, centred) / n_observed)
    if variance <= 0.0:
        return out

    out[0] = 1.0
    for lag in range(1, max_lags + 1):
        pairs = observed[:-lag] & observed[lag:]
        n_pairs = int(np.count_nonzero(pairs))
        if n_pairs == 0:
            continue
        cross = float(np.dot(centred[:-lag], centred[lag:]))
        out[lag] = (cross / n_pairs) * ((total - lag) / total) / variance
    return out


def _entity_series(
    block: pl.DataFrame,
    *,
    value_col: str,
    period_col: str | None,
) -> np.ndarray:
    """返回单个实体的数值；若提供时期索引，则将其放在该实体自己的稠密时期网格上。

    未提供 ``period_col`` 时，各行会被视为连续时期，且空值会被删除，使缺口两侧的行直接相邻。提供该列后，
    缺失时期会保留为空档。
    """
    if period_col is None:
        return block[value_col].drop_nulls().to_numpy().astype(float)

    periods = block[period_col].to_numpy().astype(np.int64)
    values = block[value_col].cast(pl.Float64).to_numpy()
    order = np.argsort(periods, kind="mergesort")
    periods, values = periods[order], values[order]

    grid = np.full(int(periods[-1] - periods[0]) + 1, np.nan)
    grid[periods - periods[0]] = values
    # 截取到实际观测跨度：开头或结尾的缺口不会形成任何观测对，保留它们只会增大 T，并无端衰减所有系数。
    observed = np.flatnonzero(~np.isnan(grid))
    if observed.size == 0:
        return np.empty(0)
    return grid[observed[0] : observed[-1] + 1]


def cross_sectional_persistence(
    frame: pl.DataFrame,
    *,
    time_col: str,
    entity_col: str,
    value_col: str,
    max_lags: int,
    min_entities: int = 20,
) -> pl.DataFrame:
    """衡量实体间排序经过若干时期后保留了多少。

    这是 :func:`panel_acf` 的配套统计量，适用于交易标的轮换而非逐实体序列的策略。``panel_acf``
    检查实体自身的水平是否持续，因此需要不间断序列；若某实体一周没有报价，它就完全无法贡献。
    在成分轮换的场景下，这会将统计量限制在最不像轮换对象的实体上。本函数会在每个时期内对
    ``value_col`` 排名，再对两个时期都存在的实体，计算该排名与 ``lag`` 个时期后排名之间的相关性；
    这才是再平衡实际依赖的量，且不会因此排除任何实体。

    Parameters
    ----------
    frame
        长格式面板，每个实体每个时期一行；频率与排序重建的频率相同，例如按固定计划重新排序
        策略所用的决策日期。
    time_col, entity_col, value_col
        时期列、实体标识列，以及构建排序所用的数值列。
    max_lags
        返回的最高滞后阶数，以 ``time_col`` 的时期为单位。
    min_entities
        两个时期至少需要共有多少实体，才纳入计算。

    Returns
    -------
    pl.DataFrame
        包含 ``lag``、``rho``、``rho_p10``、``rho_p90``、``band`` 和 ``n_pairs``。
        ``band`` 表示：对于重叠实体数取中位数的一对无关排序，其相关系数约每二十次会有一次
        超过该值。
    """
    periods = frame[time_col].unique().sort().to_list()
    ranks = {
        period: dict(
            zip(
                block[entity_col].to_list(),
                block[value_col].rank().to_list(),
                strict=True,
            )
        )
        for period, block in zip(
            periods,
            frame.sort(time_col).partition_by(time_col, maintain_order=True),
            strict=True,
        )
    }

    rows, overlaps = [], []
    for lag in range(1, max_lags + 1):
        correlations = []
        for start, end in zip(periods, periods[lag:], strict=False):
            first, second = ranks[start], ranks[end]
            shared = first.keys() & second.keys()
            if len(shared) < min_entities:
                continue
            order = sorted(shared)
            left = np.array([first[e] for e in order])
            right = np.array([second[e] for e in order])
            # 在共同实体中重新排名：对整个时期计算的排名，不等于对两个时期共有实体计算的排名。
            left = np.argsort(np.argsort(left))
            right = np.argsort(np.argsort(right))
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
            overlaps.append(len(shared))
        if not correlations:
            continue
        curve = np.array(correlations)
        rows.append(
            {
                "lag": lag,
                "rho": float(curve.mean()),
                "rho_p10": float(np.percentile(curve, 10)),
                "rho_p90": float(np.percentile(curve, 90)),
                "n_pairs": len(curve),
            }
        )

    if not rows:
        raise ValueError(f"no pair of {time_col} values shares {min_entities} {entity_col} values")

    return pl.DataFrame(rows).with_columns(
        pl.lit(1.96 / np.sqrt(float(np.median(overlaps)))).alias("band")
    )


def exceedance_curve(values: np.ndarray, n_points: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """返回各幅度，以及 ``values`` 中超过各幅度的样本占比。

    这是 ``|return|`` 的生存函数，并按 ``n_points`` 个分位点抽稀，使数百万行的面板绘制成曲线，
    而不是密集色块。与成本线对照，可得超过往返成本的价格变动比例。

    Returns
    -------
    tuple of ndarray
        按升序排列的幅度，以及样本中不低于各幅度的比例。
    """
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("no finite values to build an exceedance curve from")
    finite.sort()
    if finite.size > n_points:
        take = np.unique(np.linspace(0, finite.size - 1, n_points).astype(int))
        magnitudes = finite[take]
        fraction = 1.0 - take / finite.size
    else:
        magnitudes = finite
        fraction = 1.0 - np.arange(finite.size) / finite.size
    return magnitudes, fraction
