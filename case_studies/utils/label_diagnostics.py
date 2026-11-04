"""案例研究共用的面板诊断，用于分析相互重叠的标签。

这里的两项统计回答同一个问题：按每根 bar 生成、跨度为多根 bar 的标签，实际包含多少独立
信息。若计算不谨慎，两项统计都会因同样三种错误而失真：只看一个实体而不是整个面板；忽略
重叠窗口的并发；或把数据帧的行顺序误当成计算标签跨度所用的网格。

这就是两项统计都要求传入 `bar_col` 的原因。诊断数据帧通常只保留标签非空的行；若某根 bar
缺失——例如数据中断、交易所未安排结算，或某个标的当时尚未上市——剩余行就会跨过这个缺口。
若按剩余行的位置计数，缺口两侧的行就会被视为相邻，原本毫无重叠的窗口会被误判为重叠；在网
格上相隔 `lag` 根 bar 的窗口，也会和相隔更多 bar 的窗口混在一起。`bar_col` 标记每行在标签
跨度所对应网格中的位置；调用方从构造标签所用的数据帧生成该列，并在删除任何行之前完成这
一步。这里只读取实体内部的位置差，因此起始位置可以任意偏移。
"""

from __future__ import annotations

import numpy as np
import polars as pl
from ml4t.engineer.labeling import calculate_label_uniqueness


def panel_autocorrelation(
    frame: pl.DataFrame,
    column: str,
    *,
    max_lag: int,
    bar_col: str,
    entity_col: str = "symbol",
) -> np.ndarray:
    """汇总各实体后，计算 *column* 在 1 至 max_lag 阶滞后上的自相关。

    仅当一对行属于同一实体，且它们的 `bar_col` 位置恰好相差该滞后阶数时，才保留这对观测。
    因此，任何一对都不会跨越不同实体或网格缺口。汇总前，先在每个实体内部对该列去均值：若不
    去均值，实体间水平差异会被误报为持续性；若每个实体内的序列都是常数——也就谈不上自相关
    ——结果仍会被算成 1.0。

    单实体估计反映的是该实体的情况，而两种估计差异最大的地方，正是最重要的滞后阶数——标签
    跨度。若某阶没有剩余观测对，就将结果记为 NaN，而不是删除该阶。因此返回数组始终有
    `max_lag` 个值，基于它绘制图表时，滞后轴也能如实对应。
    """
    centred = frame.select(
        entity_col,
        pl.col(bar_col).alias("_bar"),
        (pl.col(column) - pl.col(column).mean().over(entity_col)).alias("_centred"),
    )
    out = []
    for lag in range(1, max_lag + 1):
        lagged = centred.select(
            entity_col,
            (pl.col("_bar") - lag).alias("_bar"),
            pl.col("_centred").alias("_lagged"),
        )
        pairs = centred.join(lagged, on=[entity_col, "_bar"], how="inner")
        value = pairs.select(pl.corr("_centred", "_lagged")).item() if pairs.height else None
        out.append(np.nan if value is None else value)
    return np.array(out, dtype=float)


def effective_sample_size(
    frame: pl.DataFrame,
    *,
    bar_col: str,
    horizon: int | None = None,
    horizon_col: str | None = None,
    entity_col: str = "symbol",
) -> tuple[int, float]:
    """返回每根 bar 采样、跨度为 *horizon* 根 bar 的标签所对应的 (rows, N_eff)。

    若每行窗口长度不同，请传入 ``horizon_col``，而不是 ``horizon``，例如屏障触发或合约到期
    时才结束的事件标签。该列记录每行窗口长度，单位与 ``bar_col`` 相同；若所有行的窗口长度相
    同，则可用单个 ``horizon`` 表示。用中位数替代可变窗口长度，等于估算一个不存在于任何一
    行标签中的重叠范围。

    ``N_eff`` 是第 7.2 节的平均唯一性加总：按标签前向窗口中没有与其他并发标签重叠的部分
    加权每一行。并发重叠属于单个实体，因此权重根据各实体自己的网格位置分别计算，再求和。
    从缺口另一侧开始的窗口，与缺口这一侧的窗口没有并发重叠。

    **一个标签占用 ``horizon`` 个收益区间，而不是 ``horizon + 1`` 根 bar。** 第 *i* 根 bar
    上的标签为 $P_{i+h}/P_i - 1$，因此它包含第 $i{+}1 \\ldots i{+}h$ 根 bar 上实现的收益，
    共 *h* 个区间；第 *i+1* 根 bar 上的标签与它共享其中 $h-1$ 个区间，这正是审计记录显示的
    重叠数。若改用闭合 bar 区间 ``[i, i+h]``，锚点 bar 也会被算作已占用，使每个标签跨度成
    为 ``h+1`` 个单位。这样一来，即使相邻标签并未共享任何收益区间，也会被误判为共享一个。

    单交易日跨度最能说明这一点：相邻的一日远期收益基于互不重叠的收益区间构造，彼此完全独立，
    因此每个权重都应为 1，且 ``N_eff`` 必须等于 ``N``。闭合 bar 区间的算法在这种情况下会返
    回 ``N/2``。在没有缺口的网格上，平均唯一性趋近于 ``1/h``，因此 ``N_eff`` 趋近于
    ``N/h``——阶段标准引用的基准值。含缺口的网格会高于该值，因为缺口会提前终止重叠。

    预期 *frame* 只包含标签非空的行，因此每行都有完整的前向窗口，尽管最后几行窗口结束所需的
    bar 不在 *frame* 中。窗口端点不设上限，并将并发数组延长到最后一个窗口结束之后；若截断数组，
    恰好会缩短这些窗口。
    """
    if (horizon is None) == (horizon_col is None):
        raise ValueError("pass exactly one of horizon and horizon_col")
    # `maintain_order=True` 让总和可复现。浮点数求和不满足结合律，而 polars 不会固定各组返回的顺序，
    # 因此对同一数据帧求和两次，末尾几位也可能不同。将结果打印为整数时，差异可能落在舍入边界两侧：
    # 输入完全相同且标签摘要未变，sp500_options 的 fwd_ret_10d 在一次运行中得到 N_eff 39,746，
    # 下一次却得到 39,747。
    rows, weight = 0, 0.0
    for _, group in frame.group_by([entity_col], maintain_order=True):
        bars = group[bar_col].to_numpy()
        order = np.argsort(bars)
        events = bars[order] - bars.min()
        windows = horizon if horizon_col is None else group[horizon_col].to_numpy()[order]
        ends = events + windows - 1
        weights = calculate_label_uniqueness(events, ends, n_bars=int(ends.max()) + 1)
        rows += group.height
        weight += float(weights.sum())
    return rows, weight
