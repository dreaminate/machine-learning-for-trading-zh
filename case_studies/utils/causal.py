"""供 Ch15 笔记本和案例研究 DML 共用的因果推断工具。

提供：
- block_permute()：保留自相关结构的分块置换
- manual_dml_timeseries()：带 embargo 的滚动前向 DML
- run_dml_analysis()：完整 DML 流程（朴素方法 + DML + 反驳检验）

供教学笔记本（02-04、07）和案例研究 09_causal_dml.py 使用。
"""

from __future__ import annotations

import os

# HistGradientBoostingRegressor 使用 OMP 并行构建直方图，其浮点归约顺序会随线程而变，
# 因此安慰剂循环只有在线程数固定时才能逐位复现。
#
# 仅在此处设置 OMP_NUM_THREADS 并不能保证线程数固定。每个笔记本都会先导入
# case_studies.research（并经由它导入 sklearn），再导入本模块；因此运行到此行时，OpenMP 和
# OpenBLAS 运行时已经读取了该变量。用 threadpoolctl 实测，笔记本的导入顺序会使 openmp 线程池
# 保持为 16、openblas 保持为 24，尽管 os.environ 显示为 1。保留环境变量钉定值，是因为它在本模块
# 最先导入时确实有效；但真正约束线程数的是下方的 DML_THREAD_LIMIT，并且该上限会记入已解析的
# spec，使线程数不同的两次运行不能共用同一身份。
os.environ.setdefault("OMP_NUM_THREADS", "1")

# 该值固定，不从主机推导：像 -1 这样的值会随机器变化，因此同一结果在不同读者的硬件上无法保持身份稳定。
DML_THREAD_LIMIT = 1
# 2026-09-10 从 1 -> 2：分块置换反驳检验由比较原始效应改为比较 HAC t 统计量。这会改变登记值，
# 因而必须改变身份；因果记录没有迁移路径，所以每个案例研究中的每条因果记录都要重新拟合，不能只重新键控。
# 这是预期的代价：基于原始效应计算并已存储的 refutation_p 具有反保守偏差，结论总会朝“Passes”方向，
# 而且无法通过算术转换得到 t 尺度结果，因为当时没有记录 t 尺度的抽样值。
CAUSAL_RUNNER_VERSION = 2

import importlib.metadata
import json
import platform
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.regression.linear_model import OLS
from threadpoolctl import threadpool_limits

from utils.modeling import RANDOM_SEED, seed_everything

if TYPE_CHECKING:
    from case_studies.research.workspace import Study


from case_studies.utils.preview_fields import DML_PREVIEW_FIELDS as _DML_PREVIEW_FIELDS
from case_studies.utils.warning_policy import warn_the_reader


@dataclass(frozen=True)
class DMLResearchContext:
    analysis: pd.DataFrame
    treatment_col: str
    outcome_col: str
    confounder_cols: tuple[str, ...]
    time_col: str
    entity_col: str
    n_folds: int
    embargo: int
    n_placebo: int
    block_size: int
    seed: int
    horizon: int
    expected_step: pd.Timedelta
    nuisance_params: dict[str, Any]
    runtime_provenance: dict[str, Any]


def observation_step(frame: Any, date_col: str = "timestamp") -> pd.Timedelta:
    """测量 *frame* 中相邻决策时点之间的间隔。

    返回 ``date_col`` 去重并排序后各值之间最常见的间隔；这就是面板实际记录所用的观测网格。交易时段之间的间隔、
    周末和假日会产生更长间隔；取众数而非最小值或平均值，可以排除这些影响。

    接受 Polars 或 pandas 数据帧，也接受任何可通过 ``__getitem__`` 访问该列的对象。
    """
    column = frame[date_col]
    values = pd.Series(column.to_list() if hasattr(column, "to_list") else list(column))
    stamps = pd.to_datetime(values).drop_duplicates().sort_values()
    if len(stamps) < 2:
        raise ValueError(f"{date_col!r} has fewer than two distinct values; no grid to measure")
    gaps = stamps.diff().dropna()
    return pd.Timedelta(gaps.mode().iloc[0])


def embargo_from_buffer(
    label_buffer: str,
    *,
    periods_per_year: int | None = None,
    observed_step: str | pd.Timedelta | None = None,
) -> int:
    """将标签缓冲区字符串转换为整数 embargo 周期数。

    embargo 按*观测周期*计数，因此将时间长度转换为周期数时，必须知道一个观测周期有多长。传入 ``observed_step``——对待分析
    数据帧调用 :func:`observation_step` 得到——即可精确转换：计算覆盖缓冲区所需的周期数，向上取整且至少为一个。

    若未提供 ``observed_step``，转换会回退到每种单位对应固定 bar 尺寸的假设；仅当该假设成立时结果才正确：

    - D：每 ``value`` 天算一个周期；在日频网格上正确
    - H/h：一天中的 ``value`` 小时 bar 数，因此对 8 小时 bar，"8H" 会得到一天的 embargo
    - M：当 ``periods_per_year=12`` 时，``value`` 表示月数；否则按 ``value`` months x 21 trading days 计算
    - T/min：以 15 分钟为单位计数 ``value`` 分钟跨度，假定面板按 15 分钟 bar 记录

    最后一项假设尤其容易出错：误差恰好等于假设 bar 与实际 bar 的比例，而结果中不会显露这一点。无论面板的记录频率如何，
    "15min" 缓冲区都会被解析为单个周期；因此在一分钟网格上，它会让十五分钟标签只获得一分钟 embargo。任何日内面板都应传入
    ``observed_step``，而不是依赖可能与实际产物不符的声明 bar 尺寸。

    月缓冲区长度不固定，因此提供 ``observed_step`` 时会拒绝处理；应对其使用 ``periods_per_year`` 分支。
    """
    import math
    import re

    if observed_step is not None:
        step = pd.Timedelta(observed_step)
        if step <= pd.Timedelta(0):
            raise ValueError(f"observed_step must be positive, got {observed_step!r}")
        # pandas 已弃用大写小时别名；setup.yaml 中的缓冲区由作者手工配置，目前仍在使用该别名。
        normalized = re.sub(r"(?<=\d)H\b", "h", label_buffer.strip())
        if re.match(r"\d+\s*M\b", normalized):
            raise ValueError(
                f"A month buffer ({label_buffer!r}) has no fixed length, so it cannot be "
                f"divided by an observation step. Use the periods_per_year branch by "
                f"omitting observed_step."
            )
        span = pd.Timedelta(normalized)
        # 下限设为一个周期，是为了让短于一个 bar 的缓冲区仍能 embargo 它所落入的那个 bar。零长度缓冲区不属于这种情况：
        # 它声明标签就在本行时间戳上解析，因此无需 embargo；设下限反而会凭空加入案例研究未要求的间隔。下方
        # `periods_per_year` 分支对同一声明返回零，两处结果必须一致。
        if span == pd.Timedelta(0):
            return 0
        return max(1, math.ceil(span / step))

    match = re.match(r"(\d+)(D|H|h|M|T|min)", label_buffer.strip())
    if not match:
        raise ValueError(f"Cannot parse label_buffer: {label_buffer}")
    value, unit = int(match.group(1)), match.group(2)
    # 下方各单位的换算会除以对应的周期长度，并且会立即构建；因此值为零时每个单位都会触发异常，包括本应原样返回零的 D 分支。
    # 若案例研究的结果就在本行时间戳上解析，就会明确作出这一声明，例如 us_firm_characteristics 中的
    # `labels.horizons`。
    if value == 0:
        return 0
    return {
        "D": value,
        "H": max(1, 24 // value),
        "h": max(1, 24 // value),
        "M": value if periods_per_year == 12 else value * 21,
        "T": max(1, value // 15),
        "min": max(1, value // 15),
    }[unit]


# segment 边界表示观测序列中存在缺口，而不是日历必然经过的一个间隔。只要间隔与观测频率有任何差异就切分，
# 会在每日序列的每个周末处切开，留下无法容纳两个有用大小区块的五行片段；随后短片段路径还会打乱它们。
# 对每日序列，四个观测间隔可以跨过普通周末（三天）和长周末（四天），同时仍能识别真正的缺口。
GAP_TOLERANCE_CADENCES = 4


def block_permute(
    arr: np.ndarray,
    block_size: int,
    rng: np.random.Generator | None = None,
    groups: np.ndarray | None = None,
    units: np.ndarray | None = None,
    expected_step: str | pd.Timedelta | None = None,
    gap_tolerance: str | pd.Timedelta | None = None,
) -> np.ndarray:
    """按块置换数组，以保留自相关结构。

    对时间序列数据的反驳检验至关重要。随机置换会破坏自相关性，使安慰剂检验变得过于容易通过。

    参数
    ----------
    arr : array-like
        要置换的数组。
    block_size : int
        保留的块大小。
    rng : np.random.Generator, optional
        用于保证可复现性的随机数生成器。
    groups : array-like, optional
        每行对应的有序决策时点。对单条时间序列，此参数用于验证每行恰好对应一个决策时点。
    units : array-like, optional
        每行对应的面板实体。与 ``groups`` 一起提供时，会在每个实体内对 treatment 进行分块置换，因此 ``block_size`` 统计的是
        该实体的有序决策时点，而不是展平后的面板行。

    返回值
    -------
    np.ndarray
        分块置换后的数组。
    """
    arr = np.asarray(arr)
    if rng is None:
        rng = np.random.default_rng()

    segments = _permutation_segments(len(arr), groups, units, expected_step, gap_tolerance)
    result = np.array(arr, copy=True)
    for idx in segments:
        result[idx] = _permute_one_segment(arr[idx], block_size, rng)
    return result


def _permutation_segments(
    n: int,
    groups: np.ndarray | None,
    units: np.ndarray | None,
    expected_step: str | pd.Timedelta | None,
    gap_tolerance: str | pd.Timedelta | None,
) -> list[np.ndarray]:
    """分块置换可在其中重排行的最长连续片段。

    同一实体中没有中断的一段决策时点构成一个 segment。块不会跨越 segment 边界，因为边界两侧的行在时间上并不相邻——
    它们属于不同实体，或属于间隔两侧的同一实体。

    此处是序列切分方式的唯一实现。``block_permute`` 在这些 segment 内置换，``_immobile_masks`` 统计置换后仍不变的部分，
    因此二者对分段方式不会产生分歧。
    """
    if units is not None:
        if groups is None:
            raise ValueError("groups are required when units are supplied")
        group_arr = np.asarray(groups)
        unit_arr = np.asarray(units)
        if len(group_arr) != n or len(unit_arr) != n:
            raise ValueError("groups and units must have the same length as arr")
        segments: list[np.ndarray] = []
        for unit in pd.unique(unit_arr):
            idx = np.flatnonzero(unit_arr == unit)
            unit_groups = group_arr[idx]
            if len(unit_groups) > 1 and np.any(unit_groups[1:] <= unit_groups[:-1]):
                raise ValueError("groups must be strictly increasing within each unit")
            segments.extend(
                idx[bounds]
                for bounds in _contiguous_runs(unit_groups, expected_step, gap_tolerance)
            )
        return segments

    if groups is not None:
        group_arr = np.asarray(groups)
        if len(group_arr) != n:
            raise ValueError("groups must have the same length as arr")
        if len(np.unique(group_arr)) != n:
            raise ValueError("units are required when decision times contain multiple rows")
        if n > 1 and np.any(group_arr[1:] <= group_arr[:-1]):
            raise ValueError("groups must be strictly increasing")
        positions = np.arange(n)
        return [
            positions[bounds]
            for bounds in _contiguous_runs(group_arr, expected_step, gap_tolerance)
        ]

    return [np.arange(n)]


def _contiguous_runs(
    group_arr: np.ndarray,
    expected_step: str | pd.Timedelta | None,
    gap_tolerance: str | pd.Timedelta | None,
) -> list[slice]:
    """在间隔超过容差的位置切分单个实体的有序决策时点。"""
    n = len(group_arr)
    if expected_step is None or n <= 1:
        return [slice(0, n)]
    cadence = pd.Timedelta(expected_step)
    tolerance = (
        pd.Timedelta(gap_tolerance)
        if gap_tolerance is not None
        else GAP_TOLERANCE_CADENCES * cadence
    )
    timestamps = pd.to_datetime(group_arr, utc=True)
    steps = np.asarray(timestamps[1:] - timestamps[:-1])
    boundaries = np.flatnonzero(steps > tolerance) + 1
    if not boundaries.size:
        return [slice(0, n)]
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, n]
    return [slice(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _permute_one_segment(
    values: np.ndarray, block_size: int, rng: np.random.Generator
) -> np.ndarray:
    """在一个连续片段内重排完整的数据块。"""
    n = len(values)
    n_blocks = n // block_size
    if n_blocks < 2:
        # 空间不足以容纳两个区块，因此在此区块大小下无法置换。原样返回该片段可以保留调用方要求维持的依赖结构；
        # 打乱它恰恰会破坏这种结构，这正是旧版 `rng.permutation(arr)` 对每日序列中每个被周末截断的片段所做的事。
        # 若调用方完全没有进行置换，由 `_assert_placebo_permutation_possible` 负责捕获，而不是在此处处理：在面板内，
        # 一个短单元保持不动、其他单元发生移动是正确的。
        return np.array(values, copy=True)

    pieces = [
        values[idx * block_size : (idx + 1) * block_size] for idx in rng.permutation(n_blocks)
    ]

    # 不能填满一个完整区块的尾部行保持原位。这是分块置换本身的性质，与数据无关：只要片段长度不是区块大小的整数倍，
    # 无论片段多长都会如此。
    remainder_start = n_blocks * block_size
    if remainder_start < n:
        pieces.append(values[remainder_start:])

    return np.concatenate(pieces)


def _immobile_masks(
    n: int, block_size: int, segments: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """按两种互不相关的原因，分别统计置换无法移动的行。

    第一种掩码表示片段短到无法容纳两个块的行。这些行因数据长度与块大小的关系而冻结，每个安慰剂样本都会保留其观测值；
    这类行占比过高会使反驳检验失去信息，因此应告知调用方。

    第二种是片段长度不能被块大小整除时末尾的余数行。这些行同样不会移动，但这是分块置换本身固有的限制，任何间隔容差选择都
    无法消除；为此缩小块大小并非正确做法。只报告该情况，不发出警告。
    """
    short = np.zeros(n, dtype=bool)
    remainder = np.zeros(n, dtype=bool)
    for idx in segments:
        n_blocks = len(idx) // block_size
        if n_blocks < 2:
            short[idx] = True
        elif n_blocks * block_size < len(idx):
            remainder[idx[n_blocks * block_size :]] = True
    return short, remainder


def _walk_forward_indices(
    n_rows: int,
    n_folds: int,
    embargo: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """按行或完整的决策时点组构造扩展窗口折。"""
    if groups is None:
        fold_size = n_rows // (n_folds + 1)
        if fold_size == 0:
            raise ValueError(
                f"{n_folds}-fold walk-forward needs at least {n_folds + 1} rows, got {n_rows}."
            )
        folds = []
        for fold in range(n_folds):
            train_end = (fold + 1) * fold_size
            test_start = train_end + embargo
            test_end = min(test_start + fold_size, n_rows)
            folds.append((np.arange(0, train_end), np.arange(test_start, test_end)))
        return folds

    group_arr = np.asarray(groups)
    if len(group_arr) != n_rows:
        raise ValueError("groups must have the same length as the input arrays")
    group_starts = np.flatnonzero(np.r_[True, group_arr[1:] != group_arr[:-1]])
    ordered_groups = group_arr[group_starts]
    if len(np.unique(ordered_groups)) != len(ordered_groups) or (
        len(ordered_groups) > 1 and np.any(ordered_groups[1:] < ordered_groups[:-1])
    ):
        raise ValueError("groups must be sorted and contiguous")

    # 每折包含 `len(ordered_groups) // (n_folds + 1)` 个决策时点；当面板中的完整决策时点少于折数时，整数除法会令其为 0。
    # 随后每个训练和测试切片都是空的，下游会跳过所有折，最终在零个观测上返回 NaN 估计值，却不会抛出异常。调用方的保护条件
    # 统计的是行数（`(n_folds + 1) * 50 + n_folds * embargo`），宽面板只需少量日期就能满足。以
    # us_firm_characteristics/09_causal_dml 的 10,000 行上限实测：8,180 行、4 个完整决策月份、5 折，
    # `4 // 6 == 0`，完整摘要仍会打印，DML 效应为 nan。
    #
    # 满足折结构所需统计的是决策时点，因此应在此处（唯一构造该结构的位置）检查，而不是让每个调用方分别检查。
    fold_size = len(ordered_groups) // (n_folds + 1)
    if fold_size == 0:
        raise ValueError(
            f"{n_folds}-fold walk-forward needs at least {n_folds + 1} complete decision "
            f"times, got {len(ordered_groups)}. On a panel the fold geometry is sized in "
            f"decision times, not rows, so a row-count minimum does not constrain it."
        )
    folds = []
    for fold in range(n_folds):
        train_end = (fold + 1) * fold_size
        test_start = train_end + embargo
        test_end = min(test_start + fold_size, len(ordered_groups))
        train_groups = ordered_groups[:train_end]
        test_groups = ordered_groups[test_start:test_end]
        folds.append(
            (
                np.flatnonzero(np.isin(group_arr, train_groups)),
                np.flatnonzero(np.isin(group_arr, test_groups)),
            )
        )
    return folds


def manual_dml_timeseries(
    Y: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    n_folds: int = 5,
    embargo: int = 21,
    model_y=None,
    model_t=None,
    return_residuals: bool = False,
    hac_maxlags: int | None = None,
    horizon: int | None = None,
    groups: np.ndarray | None = None,
    thread_limit: int = DML_THREAD_LIMIT,
) -> dict:
    """为时间序列数据执行带 embargo 的滚动前向 DML。

    遵循 Chernozhukov 等（2017）和 de Prado（2018）：
    1. 按时间将数据划分为 K 折（不随机划分）
    2. 每折使用较早的数据训练，并对较晚的数据进行预测
    3. 在训练集和测试集之间留出 embargo 间隔，以避免自相关泄漏
    4. HAC 标准误处理残差自相关

    参数
    ----------
    Y : array
        结果变量。
    T : array
        处理变量。
    X : array
        混杂变量矩阵。
    n_folds : int
        时间折数量。
    embargo : int
        训练集与测试集之间的间隔周期数。
    model_y, model_t : sklearn estimator, optional
        E[Y|X] 和 E[T|X] 的干扰项模型。
    return_residuals : bool
        若为 True，则在结果字典中包含残差数组。
    hac_maxlags : int or None
        HAC（Newey-West）带宽。若提供则原样使用；若为 None，则根据 `horizon` 解析（见下文）。
    horizon : int or None
        以观测周期计的标签跨度。重叠的 h 周期前向收益会产生 MA(h-1) 结构，因此 HAC 带宽必须满足
        L >= h - 1。若 `hac_maxlags` 为 None 且提供了 `horizon`，带宽为
        `max(horizon - 1, cube-root-of-n)`；否则仅使用立方根规则。跨度 >= ~10 周期的重叠标签都应传入此参数，
        否则标准误会被低估，t 统计量会被高估。
    groups : array-like or None
        每个观测对应的有序决策时点组。面板数据应提供时间戳列，使折和 embargo 按完整决策时点运行，而不是按任意行运行。

    返回值
    -------
    dict
        键：theta, se_iid, se_hac, t_stat_iid, t_stat_hac, p_value_hac, n_obs, n_periods, hac_maxlags, covariance_type。
        若 return_residuals，则还包含 Y_res、T_res。

        `covariance_type` 在提供 groups 时为 "driscoll_kraay"，未提供时为 "newey_west"；稳健协方差无法生成有效结果时为
        "failed"。当值为 "failed" 时，`se_hac`、`t_stat_hac` 和 `p_value_hac` 为 NaN，`hac_maxlags` 为 0；
        `se_iid` 仍以其自身名称保留 HC0 标准误。这里有意使用 NaN：若退回 HC0 却仍标为 `se_hac`，报告的标准误和 p 值
        都会比正确值小；未读取 `covariance_type` 的调用方就会误将其视为稳健结果。
    """
    # 在干扰模型实际拟合的位置钉定线程数，以覆盖所有调用方：run_dml_analysis、直接调用它的 6 个案例研究 DML 阶段，以及直接调用
    # 本函数并依赖默认 HistGradientBoostingRegressor 的第 15 章笔记本。由于 sklearn 会先导入，模块级的 OMP_NUM_THREADS setdefault
    # 对这些调用方都不起作用。
    with threadpool_limits(limits=thread_limit):
        seed_everything(RANDOM_SEED)

        n = len(Y)

        # 初始化残差数组
        Y_res = np.full(n, np.nan)
        T_res = np.full(n, np.nan)

        folds = _walk_forward_indices(n, n_folds, embargo, groups=groups)

        for train_idx, test_idx in folds:
            if len(test_idx) == 0:
                continue

            if len(train_idx) < 50 or len(test_idx) < 10:
                continue

            # 在训练数据上拟合干扰模型（克隆以避免修改原对象）
            from sklearn.base import clone

            _default_y = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
            _default_t = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
            my = clone(model_y) if model_y is not None else _default_y
            mt = clone(model_t) if model_t is not None else _default_t

            my.fit(X[train_idx], Y[train_idx])
            mt.fit(X[train_idx], T[train_idx])

            Y_res[test_idx] = Y[test_idx] - my.predict(X[test_idx])
            T_res[test_idx] = T[test_idx] - mt.predict(X[test_idx])

        # 丢弃没有残差的观测
        valid = ~np.isnan(Y_res) & ~np.isnan(T_res)
        Y_v = Y_res[valid]
        T_v = T_res[valid]
        n_valid = len(Y_v)
        valid_groups = np.asarray(groups)[valid] if groups is not None else None
        n_periods = len(np.unique(valid_groups)) if valid_groups is not None else n_valid

        empty = {
            "theta": np.nan,
            "se_iid": np.nan,
            "se_hac": np.nan,
            "t_stat_iid": np.nan,
            "t_stat_hac": np.nan,
            "p_value_hac": np.nan,
            "n_obs": n_valid,
            "n_periods": n_periods,
            "hac_maxlags": 0,
            # 此路径没有进行任何估计，因此给出本来会运行的估计器名称，等于报告了并未发生的成功。现在整个字典遵守以下不变量：
            # 当且仅当 `se_hac` 不是稳健标准误时，`covariance_type == "failed"`。
            "covariance_type": "failed",
        }
        if n_valid < 50:
            if return_residuals:
                empty["Y_res"] = Y_res
                empty["T_res"] = T_res
            return empty

        # 最终阶段：Y_res = alpha + theta * T_res + epsilon
        # 必须包含截距：扩展窗口下各折训练数据不同，交叉拟合残差的均值可能不为零。
        if hac_maxlags is None:
            auto = max(1, int(n_periods ** (1 / 3)))
            # 对重叠的 h 周期标签，需要 L >= h-1；立方根规则不考虑预测期，因而会低估长预测期重叠收益所需的滞后阶数。
            hac_maxlags = max(horizon - 1, auto) if horizon else auto
            hac_maxlags = min(hac_maxlags, max(1, n_periods // 2))

        T_const = sm.add_constant(T_v)
        ols_iid = OLS(Y_v, T_const).fit()
        theta = ols_iid.params[1]

        # HC0 标准误
        se_iid = np.sqrt(ols_iid.cov_HC0[1, 1])

        # 使用随频率调整带宽、对序列相关稳健的标准误。
        # 面板行共享决策时点，因此普通的逐行 Newey-West 会把横截面观测当作额外时间周期，从而低估风险。
        # Driscoll-Kraay 按决策时点汇总得分，并且仍能应对一般的横截面相关性。
        #
        # 读者和注册表查询会依据 `covariance_type` 字段判断 `se_hac` 的含义，因此该字段应按实际发生的情况赋值，而不是按原计划
        # 进入的分支赋值。过去它会在本函数末尾无条件设定，导致回退到 HC0 的运行仍报告 Driscoll-Kraay 成功；`se_hac` 也仍有
        # 数值，只是沿用了 `se_iid`。对于重叠面板标签，正是要用这套流程替代 HC0；因此这种回退会低估标准误，让一个标称稳健的
        # 结果朝显著性方向偏移。
        covariance_type = "driscoll_kraay" if groups is not None else "newey_west"
        se_hac = np.nan
        if valid_groups is not None and n_periods < 2:
            # 对单个决策时点进行组求和 HAC 并非一种估计器：只有一个组得分，没有可估计的滞后结构。statsmodels 不会因此抛出异常，
            # 而是返回处于舍入下限的方差。以 `origin/main` 上的本函数进行端到端实测，n_periods = 1、60 行时：
            # se_iid = 0.1237，se_hac = 3.69e-16，t_stat_hac = 2.28e15，
            # p_value_hac = 2.80e-16，covariance_type = "driscoll_kraay"，并且 `register_causal_run` 的有限值检查接受了这些结果。
            # 上方的 `n_valid >= 50` 保护条件无法约束此情况，因为 60 个实体共享一个时间戳也满足条件。两个周期也是带宽上限开始
            # 自洽的最小值：`max(1, n_periods // 2)` 会将带宽下限设为 1 个滞后，即使样本中根本没有完整滞后。
            covariance_type = "failed"
            warn_the_reader(
                f"Driscoll-Kraay needs at least two decision times; got {n_periods} over "
                f"{n_valid} rows. Reporting se_hac, t_stat_hac and p_value_hac as NaN; "
                f"se_iid carries the HC0 standard error under its own name.",
                source="manual_dml_timeseries",
                key=("dk_periods", n_periods, n_valid),
                category=RuntimeWarning,
            )
        else:
            try:
                if valid_groups is not None:
                    time_codes = pd.factorize(valid_groups, sort=False)[0]
                    robust = ols_iid.get_robustcov_results(
                        cov_type="hac-groupsum",
                        time=time_codes,
                        maxlags=hac_maxlags,
                        use_correction="hac",
                        df_correction=False,
                    )
                else:
                    robust = ols_iid.get_robustcov_results(
                        cov_type="HAC",
                        maxlags=hac_maxlags,
                        use_correction=True,
                    )
                cov = robust.cov_params()
                variance = cov.iloc[1, 1] if hasattr(cov, "iloc") else cov[1, 1]
                if not np.isfinite(variance) or variance <= 0:
                    # 将异常向上传给下方的处理器，而不是直接返回，这样对于没有抛出异常但返回不可用协方差的情况，也会按抛出异常的
                    # 情况报告。否则估计器名称会显示 driscoll_kraay，而 se_hac 却是 NaN。
                    raise ValueError(
                        f"robust covariance produced a non-positive variance: {variance!r}"
                    )
                se_hac = np.sqrt(variance)
            except (np.linalg.LinAlgError, ValueError) as exc:
                # 这里采用窄范围捕获，因为 `except Exception` 还会捕获这些代码中的所有编程错误，并静默降级为 HC0。奇异或条件不良
                # 的拟合会抛出这两种异常；此处任何其他异常都表示本函数有缺陷，应继续向外传播。
                covariance_type = "failed"
                warn_the_reader(
                    f"robust covariance failed ({type(exc).__name__}: {exc}). Reporting "
                    f"se_hac, t_stat_hac and p_value_hac as NaN; se_iid carries the HC0 "
                    f"standard error under its own name.",
                    source="manual_dml_timeseries",
                    key=("dk_failed", type(exc).__name__, str(exc)),
                    category=RuntimeWarning,
                )

        if covariance_type == "failed":
            # 计算出的带宽并未实际应用。
            hac_maxlags = 0

        t_stat_hac = theta / se_hac if se_hac > 0 else np.nan
        p_value_hac = (
            2 * stats.t.sf(abs(t_stat_hac), df=max(n_periods - 2, 1))
            if not np.isnan(t_stat_hac)
            else np.nan
        )

        result = {
            "theta": theta,
            "se_iid": se_iid,
            "se_hac": se_hac,
            "t_stat_iid": theta / se_iid if se_iid > 0 else np.nan,
            "t_stat_hac": t_stat_hac,
            "p_value_hac": p_value_hac,
            "n_obs": n_valid,
            "n_periods": n_periods,
            "hac_maxlags": hac_maxlags,
            "covariance_type": covariance_type,
        }

        if return_residuals:
            result["Y_res"] = Y_res
            result["T_res"] = T_res

        return result


REFUTATION_ALPHA = 0.05


def _placebo_is_unchanged(original: np.ndarray, permuted: np.ndarray) -> bool:
    """判断安慰剂抽样是否返回了观测到的处理变量。

    ``np.array_equal`` 会将任一数组中含有 NaN 的位置判为不同。因此，对解析器的 ``drop_nulls()`` 未触及的数据帧——也就是案例研究
    笔记本直接传给 ``run_dml_analysis`` 的所有数据帧——会把每次恒等抽样误报为真实置换。应比较非空位置，并要求空值位置一致。
    """
    return not _placebo_moved_mask(original, permuted).any()


def _placebo_moved_fraction(original: np.ndarray, permuted: np.ndarray) -> float:
    """返回此次抽样实际移动的可比较行比例。

    有意与 `_placebo_moved_mask` 分开。后者回答“这两条序列是否相同”，因此空值位置不一致时会把每一行都算作已移动；
    若在此采用同一规则，只要一次抽样移动了缺失值，就会将冻结面板误报为完全置换。任一侧为空的行都不可比较，因此不计入
    分子或分母。
    """
    original = np.asarray(original)
    permuted = np.asarray(permuted)
    if original.shape != permuted.shape:
        return 0.0
    if not np.issubdtype(original.dtype, np.floating):
        comparable = np.ones(original.shape, dtype=bool)
    else:
        comparable = ~np.isnan(original) & ~np.isnan(permuted)
    if not comparable.any():
        return 0.0
    return float(np.mean(original[comparable] != permuted[comparable]))


def _placebo_moved_mask(original: np.ndarray, permuted: np.ndarray) -> np.ndarray:
    """返回置换实际移动的可比较行。

    行值不同处为 ``True``，未变化处为 ``False``。原始值缺失的行不可比较，因此报告为未移动，不作为任何一方的证据。
    若形状或空值位置不匹配，说明两者根本不是同一序列，此时每一行都算作已移动。
    """
    original = np.asarray(original)
    permuted = np.asarray(permuted)
    if original.shape != permuted.shape:
        return np.ones(original.shape, dtype=bool)
    if not np.issubdtype(original.dtype, np.floating):
        return original != permuted
    missing = np.isnan(original)
    if not np.array_equal(missing, np.isnan(permuted)):
        return np.ones(original.shape, dtype=bool)
    moved = np.zeros(original.shape, dtype=bool)
    moved[~missing] = original[~missing] != permuted[~missing]
    return moved


# 成功的安慰剂抽样数低于此值时，完全不计算置换检验：加一校正会将经验 p 值的下限设为 1/(n+1)，因此少于 10 次抽样时，
# 任何数据都无法得到通过结论，报告数值也没有经过检验支持。不计算时，`refutation` 保持为空，`refutation_p` 登记为 NULL；
# 这表示缺少测量，事实也正是如此。
MIN_PLACEBO_DRAWS = 10


def placebo_request_is_on_the_boundary(n_placebo: int) -> bool:
    """一次抽样失败是否会导致整个反驳检验失败？

    运行时不会强制要求足够抽样次数，但曾尝试这样做，此经历值得记录。tests/test_causal_adapter.py 中有九项测试会有意请求二到六次
    抽样，用于验证块跨度和置换可行性逻辑，而不为自己不会读取的反驳结果付出计算成本；拒绝所有小样本请求，会让这九项测试都因
    一个与其目的无关的条件失败。此边界属于*声明的缩减配置*（即指定如何降低真实运行成本的配置），而不适用于每次调用。

    0 表示“不进行反驳检验”，这与“进行反驳检验，但抽样次数太少、无法得出结论”是不同的含义。
    """
    return 0 < n_placebo < MIN_PLACEBO_DRAWS + PLACEBO_REQUEST_MARGIN


# 该次数足以避免单次抽样失败导致整个检验失效。这里刻意取较小值：每次安慰剂抽样都要完整重新拟合干扰模型，因此这是让单次失败
# 不会触及判定边界的最小值，而不是宽裕的缓冲。
PLACEBO_REQUEST_MARGIN = 5


def _assert_placebo_permutation_possible(
    unchanged_draws: int, n_draws: int, block_size: int, short_segment_fraction: float = 0.0
) -> None:
    """若所有安慰剂抽样都与观测处理变量相同，则反驳检验没有测量到任何内容。

    若某个分段无法容纳两个指定大小的块，``block_permute`` 会保持该分段不变；对于面板中的单个短实体，这样处理是正确的。若
    *所有*分段都如此（块大小超过最长连续观测区间），则“置换”后的处理变量仍等于观测处理变量，每个安慰剂效应都会等于观测效应，
    反驳检验表面上运行过，实际却会报告 p = 1。此时应报错，而不是发布该结果。

    检查针对全部抽样，而不是逐次检查。``rng.permutation(n_blocks)`` 可能偶然返回恒等排列：两个块时概率为二分之一，三个块时
    为六分之一。因此，只要一次抽样未改变就报错，会中止结构上完全可行的运行，并给出错误的数据描述。真正的结构性问题是所有抽样
    都未改变；对于可置换的序列，随着抽样次数增加，这种情况发生的概率会降低。
    """
    if n_draws and unchanged_draws == n_draws:
        raise ValueError(
            f"block permutation with block_size={block_size} left the treatment "
            f"unchanged on all {n_draws} placebo draws: no uninterrupted segment of "
            "the series holds two blocks of that size. Either the block size exceeds "
            "the data's contiguous runs or the gap tolerance is splitting the series "
            "too finely."
        )
    if n_draws and short_segment_fraction > 0:
        # `.1%` 会将任何低于 0.05% 的比例四舍五入为 "0.0%"，于是警告会写成“无法移动 0.0% 的处理变量行”——这句话一边警告
        # 存在问题，一边又告诉读者什么也没发生，最终会让人忽略警告。比例保留两位有效数字，能让确实很小的冻结比例显示为小值，
        # 而不是零。
        share = f"{short_segment_fraction:.2%} of"
        if short_segment_fraction < 0.0001:
            share = f"a {short_segment_fraction:.2e} fraction of"
        warn_the_reader(
            f"block permutation with block_size={block_size} cannot move "
            f"{share} the treatment rows: they sit in segments "
            "too short to hold two blocks, so the placebo distribution holds them at "
            "their observed values and the refutation p-value is biased toward 1. Read "
            "placebo_frozen_fraction alongside the p-value, and lower block_size or "
            "widen gap_tolerance if the frozen share is large.",
            source="block_permutation",
            key=("frozen_blocks", block_size, share),
            stacklevel=4,
        )


def empirical_permutation_p(placebo_effects: np.ndarray, observed_effect: float) -> float:
    """计算分块置换反驳检验的双侧 Monte Carlo p 值。

    观测统计量本身也是置换分布能够产生的一次抽样，因此计数和分母都采用加一校正
    （Davison and Hinkley 1997; Phipson and Smyth 2010）。若不进行校正，当没有安慰剂结果达到观测效应时，运行会报告
    ``p = 0.000``；有限次置换无法支持这一结论。进行 ``n`` 次安慰剂抽样时，检验能报告的最小 p 值为 ``1 / (n + 1)``。

    统计量由调用方选择，本函数不限定使用哪一种；但 `run_dml_analysis` 传入的是 t 统计量，而不是原始效应，这并非表面差异：
    处理变量置换后，控制变量不再能预测它，因此 ``var(T_res)``（第二阶段的整个分母）会增大，所有安慰剂 theta 都会因算术关系
    向零收缩。因此比较 theta 测量到的分布会比其所代表的原假设分布更窄。

    Parameters
    ----------
    placebo_effects : np.ndarray
        每次成功安慰剂置换所得的统计量。
    observed_effect : float
        在未置换数据上计算的同一种统计量。

    Returns
    -------
    float
        置换分布中绝对值至少与观测值同样极端的比例，取值范围为 ``(0, 1]``。
    """
    placebo = np.asarray(placebo_effects, dtype=float)
    # 两侧都必须是有限值，这两项检查都不是防御性处理：任何一侧出现 NaN，都会静默地让结果朝同一方向偏移，即偏向显著。
    #
    # 对任意 x，`np.abs(x) >= abs(nan)` 都为 False，因此非有限的观测统计量会把零个安慰剂计为同等极端，并返回 1/(n+1)，即检验
    # 能产生的最小 p 值。通过 `run_dml_analysis` 实测并移除该函数自身保护条件后，24 次抽样中只有观测拟合的协方差计算失败：
    # empirical_p = 0.04，`classify_refutation` 却针对未定义的观测统计量发布了 "Passes"。该保护条件覆盖
    # `run_dml_analysis`；`15_causal_estimation/03_econml_dml.py` 和 `04_dml_crypto_regime.py` 直接调用此函数，不受它覆盖。
    #
    # `placebo` 中的 NaN 也会以相同方式导致比较失败，并被计为“不极端”，从而缩小分子。两个笔记本目前都只追加有限抽样值，
    # 因此现有调用方不会触发此异常；仍在此处检查，是因为数组构造方负有过滤责任，若遗漏，错误不会显现。
    if not np.isfinite(observed_effect):
        raise ValueError(
            f"empirical_permutation_p needs a finite observed statistic, got "
            f"{observed_effect!r}. Every comparison against it is False, so the p-value "
            f"would be 1/(n+1) - the most significant value the test can report - with "
            f"nothing to say it was not measured."
        )
    if placebo.size and not np.isfinite(placebo).all():
        raise ValueError(
            f"empirical_permutation_p needs finite placebo draws, got "
            f"{int((~np.isfinite(placebo)).sum())} non-finite of {placebo.size}. They "
            f"count as not extreme and shrink the p-value. Drop the failed draws and "
            f"report how many there were."
        )
    at_least_as_extreme = int(np.sum(np.abs(placebo) >= abs(observed_effect)))
    return (1.0 + at_least_as_extreme) / (1.0 + placebo.size)


def classify_refutation(empirical_p: float, n_successful: int | None = None) -> str:
    """在 5 % 显著性水平下判定通过、失败，或抽样过少而无法判断。

    当经验安慰剂 p 值低于 5 %（即大多数安慰剂运行都无法通过置换复现观测效应）时返回 "Passes"，否则返回 "Fails"。

    第三个结论是 "Underpowered"；只要成功抽样次数使 "Passes" 不可能出现，就应如实给出该结论。加一校正将报告的 p 值下限
    设为 ``1 / (n + 1)``，因此成功抽样不超过 19 次时，检验所能产生的最小值已达到或超过 5 %，无论数据如何都会发布
    "Fails"——这与另一端 ``p = 0.000`` 一样，都是由构造方式决定的不实结论。预览层运行 10 次抽样，因此这种情况很常见，
    并非特殊情况。

    ``n_successful`` 为可选参数，因此只有 p 值的调用方仍可使用二分类结果；已知抽样次数时应传入该值。
    """
    if n_successful is not None and 1.0 / (n_successful + 1) >= REFUTATION_ALPHA:
        return "Underpowered"
    return "Passes" if empirical_p < REFUTATION_ALPHA else "Fails"


def _resolve_panel_columns(
    df: pd.DataFrame,
    time_col: str | None,
    entity_col: str | None,
) -> tuple[str | None, str | None]:
    """解析标准面板列，同时保留单序列输入。"""
    if time_col is None and "timestamp" in df.columns:
        time_col = "timestamp"
    if entity_col is None:
        entity_col = next((name for name in ("symbol", "product") if name in df.columns), None)
    if entity_col is not None and time_col is None:
        raise ValueError("time_col is required when an entity column is present")
    if time_col is not None and df[time_col].duplicated().any() and entity_col is None:
        raise ValueError("entity_col is required when decision times contain multiple rows")
    return time_col, entity_col


def run_dml_analysis(
    df: pd.DataFrame,
    treatment_col: str,
    outcome_col: str,
    confounder_cols: list[str],
    n_folds: int = 5,
    embargo: int = 21,
    n_placebo: int = 100,
    block_size: int = 21,
    seed: int = 42,
    hac_maxlags: int | None = None,
    horizon: int | None = None,
    time_col: str | None = None,
    entity_col: str | None = None,
    model_y=None,
    model_t=None,
    expected_step: str | pd.Timedelta | None = None,
    thread_limit: int = DML_THREAD_LIMIT,
) -> dict:
    """完整的 DML 分析流程：朴素 OLS、DML 和反驳检验。

    Parameters
    ----------
    df : pd.DataFrame
        按时间排序的分析数据集。
    treatment_col : str
        处理变量列名。
    outcome_col : str
        结果变量列名。
    confounder_cols : list[str]
        混杂变量列名。
    n_folds : int
        前向滚动交叉验证的折数。
    embargo : int
        训练集与测试集之间的间隔周期数。
    n_placebo : int
        分块置换重复次数。
    block_size : int
        置换检验的区块大小。
    seed : int
        随机种子。
    hac_maxlags : int or None
        传递给第二阶段的 HAC 带宽。若为 None，则根据 `horizon` 确定。
    horizon : int or None
        标签预测期，以观测周期计。传递给第二阶段 HAC 回归，使 Newey-West 带宽满足 L >= horizon - 1。对于重叠标签
        （horizon >= ~10），应传入该值。这里的预测期是结果变量的预测期，由
        `resolve_label_horizon(case_study_id, label, setup)` 读取；它不是 CV 缓冲区，后者约束另一项量且可能更长。若
        `horizon` 和 `hac_maxlags` 均为 None，带宽会回退到不考虑预测期的立方根规则，并发出警告。
    time_col : str or None
        有序决策时点列。省略时从标准列 ``timestamp`` 推断。面板数据必须提供该列，才能让交叉拟合、embargo 和安慰剂区块
        保持每个决策时点完整。
    entity_col : str or None
        面板实体列。省略时从标准列 ``symbol`` 或 ``product`` 推断。非标准面板应与 ``time_col`` 一起提供该列，确保安慰剂区块
        在各实体自身的历史序列内置换。

    Returns
    -------
    dict
        完整结果，包含以下键：naive_effect、naive_n_obs、dml_result、confounding_bias、confounding_bias_pct、
        refutation（z_score、empirical_p、placebo_mean、placebo_std、placebo_effects、refutation_class）、p_value_hac、
        hac_maxlags 和 n_obs。
    """
    # 此处也包一层，不只在 manual_dml_timeseries 内包。下方的朴素 OLS 比较会在该调用返回后运行 np.linalg.lstsq；对于行数远多于列数的设计矩阵，
    # LAPACK 的 dgelsd 会调用多线程 BLAS，因此若不限制环境线程池，naive_effect 以及由它与钉定 theta 之差得到的
    # confounding_bias_pct 都会随环境线程池变化，而 spec 却记录 deterministic_reduction: True。内部上下文可安全嵌套，
    # 同时仍能覆盖直接调用 manual_dml_timeseries 的调用方。
    with threadpool_limits(limits=thread_limit):
        # 输入校验
        time_col, entity_col = _resolve_panel_columns(df, time_col, entity_col)
        n = len(df)
        min_rows = (n_folds + 1) * 50 + n_folds * embargo
        if n < min_rows:
            raise ValueError(
                f"Need at least {min_rows} rows for {n_folds}-fold CV with embargo={embargo}, got {n}"
            )
        if df[treatment_col].std() < 1e-10:
            raise ValueError(f"Treatment '{treatment_col}' has near-zero variance")
        if df[outcome_col].std() < 1e-10:
            raise ValueError(f"Outcome '{outcome_col}' has near-zero variance")

        if hac_maxlags is None and horizon is None:
            warn_the_reader(
                "no horizon or hac_maxlags given; the second-stage HAC bandwidth falls "
                "back to the horizon-blind cube-root rule, which under-lags overlapping "
                "labels of horizon >= ~10 and overstates the t-statistic. Pass the outcome "
                "horizon in observation periods: read the horizon with "
                "resolve_label_horizon(case_study_id, label, setup) - not the CV buffer, "
                "which can be longer - and convert it against the panel's own cadence. "
                "embargo_from_buffer without observed_step applies per-unit defaults "
                "instead, which read 24H as one period on an eight-hour panel.",
                source="run_dml_analysis",
                key=("hac_fallback", treatment_col, outcome_col),
            )

        _dml_started_at = datetime.now(UTC).isoformat()
        _dml_t0 = time.perf_counter()

        rng = np.random.default_rng(seed)

        T = df[treatment_col].values
        Y = df[outcome_col].values
        X = df[confounder_cols].values
        groups = df[time_col].values if time_col is not None else None
        units = df[entity_col].values if entity_col is not None else None

        # DML 估计
        dml = manual_dml_timeseries(
            Y,
            T,
            X,
            n_folds=n_folds,
            embargo=embargo,
            return_residuals=True,
            hac_maxlags=hac_maxlags,
            horizon=horizon,
            groups=groups,
            model_y=model_y,
            model_t=model_t,
            thread_limit=thread_limit,
        )

        # 在完全相同的第二阶段样本上，将调整后的估计与朴素 OLS 比较。更早的前向滚动日期没有折外残差，不能只进入比较的一侧。
        valid = np.isfinite(dml["Y_res"]) & np.isfinite(dml["T_res"])
        naive_n_obs = int(valid.sum())
        T_const = np.column_stack([np.ones(naive_n_obs), T[valid]])
        naive_coef = np.linalg.lstsq(T_const, Y[valid], rcond=None)[0]
        naive_effect = naive_coef[1]

        # 混杂偏差
        dml_effect = dml["theta"]
        bias = naive_effect - dml_effect
        bias_pct = bias / abs(dml_effect) * 100 if dml_effect != 0 else 0.0

        # 分块置换反驳检验
        placebo_effects = []
        placebo_t_stats = []
        placebo_n_obs = []
        unchanged_draws = 0
        moved_fractions: list[float] = []
        # 无论如何抽样都无法移动哪些行，是由分段方式和区块大小决定的，因此应根据这两者计算，而不是从实际抽样结果推断。行无法移动
        # 有两个互不相关的原因，只有其中一种需要发出警告：见 `_immobile_masks`。
        short_frozen, remainder_frozen = _immobile_masks(
            len(T),
            block_size,
            _permutation_segments(len(T), groups, units, expected_step, None),
        )
        for _ in range(n_placebo):
            T_perm = block_permute(
                T,
                block_size,
                rng=rng,
                groups=groups,
                units=units,
                expected_step=expected_step,
            )
            moved_fractions.append(_placebo_moved_fraction(T, T_perm))
            unchanged_draws += _placebo_is_unchanged(T, T_perm)
            perm_result = manual_dml_timeseries(
                Y,
                T_perm,
                X,
                n_folds=n_folds,
                embargo=embargo,
                hac_maxlags=hac_maxlags,
                horizon=horizon,
                groups=groups,
                model_y=model_y,
                model_t=model_t,
                thread_limit=thread_limit,
            )
            if not np.isnan(perm_result["theta"]) and np.isfinite(perm_result["t_stat_hac"]):
                if perm_result["n_obs"] != dml["n_obs"]:
                    raise RuntimeError(
                        "Observed and placebo DML statistics use different second-stage samples"
                    )
                placebo_effects.append(perm_result["theta"])
                placebo_t_stats.append(float(perm_result["t_stat_hac"]))
                placebo_n_obs.append(int(perm_result["n_obs"]))

        frozen_fraction = float(short_frozen.mean()) if short_frozen.size else 0.0
        remainder_fraction = float(remainder_frozen.mean()) if remainder_frozen.size else 0.0
        _assert_placebo_permutation_possible(
            unchanged_draws, n_placebo, block_size, frozen_fraction
        )

        refutation = {}
        observed_t = float(dml["t_stat_hac"])
        if not np.isfinite(observed_t):
            # 抽样本身没有问题，问题在于用于比较的统计量。
            # `empirical_permutation_p` 会统计至少与观测值同样极端的安慰剂结果，而 NaN 两侧的每个 `>=` 比较都为 False，因此
            # 结果会是检验能产生的最小 p 值 1/(n+1)，并针对未定义的观测统计量发布 "Passes"。此字典中的置换 p 值不是诊断量，
            # 因此应暂缓给出结论，而不是附加限定：`refutation` 保持为空，这是调用方已有处理逻辑的少抽样结果形态；拟合结果中的
            # `covariance_type` 则说明具体发生了哪一种情况。
            #
            # `run_resolved_causal_request` 会在此问题造成影响前拒绝运行。直接调用 `run_dml_analysis` 的第 15 章笔记本则不会；
            # 读到该结论的正是这些调用方。
            warn_the_reader(
                f"the observed t-statistic is not finite "
                f"(covariance_type={dml.get('covariance_type')!r}), so the "
                f"{len(placebo_t_stats)} placebo draws have nothing to be compared "
                f"against. Reporting no refutation rather than a verdict computed "
                f"against NaN.",
                source="run_dml_analysis",
                key=("nonfinite_t", dml.get("covariance_type"), len(placebo_t_stats)),
                category=RuntimeWarning,
            )
        elif len(placebo_effects) >= MIN_PLACEBO_DRAWS:
            # 检验针对的是 T 统计量，而不是 theta。两者的区别并非表面差异：比较 theta 会使所有已记录运行中的反驳检验都偏向拒绝。
            #
            # DML 第二阶段用残差化后的处理变量回归残差化后的结果变量，因此 var(T_res) 是估计量的整个分母。置换处理变量还会解除
            # 它与控制变量的关系：第一阶段无法再预测它，其残差基本保留全部方差，因此安慰剂估计量的分母远大于观测估计量。无论是否
            # 存在需要检出的关联，安慰剂 theta 都会因算术关系而小于观测 theta；于是置换分布比其本应表示的原假设分布更窄，观测效应
            # 看起来比实际情况更极端。偏差只有一个方向，即朝 "Passes" 方向，因此不能将任何已存储值安全地作为证据读取。
            #
            # 在一个按构造令 theta 恰好为零的合成面板上实测，因此每次拒绝都是无需解释的假阳性：
            #
            #   var(T_res)/var(T)     观测值 0.100   安慰剂均值 1.132   -> 11.4x
            #   安慰剂 theta 标准差 / 观测 se_hac                             0.167
            #   原始效应的经验 p 值                                           0.0164
            #   t 统计量的经验 p 值                                           0.5902
            #   安慰剂 t 分布                                均值 0.017，标准差 1.069
            #
            # 在完全不同的 crypto_perps_funding 面板上，同一比率实测为 10.9x。t 统计量会抵消分母：每次抽样都除以自身标准误，
            # 剩下的就是反驳检验关注的关联。无需人工调参，其原假设分布便以零为中心、单位标准差，这正是置换检验应有的校准。
            #
            # `placebo_effects` 仍保留在此字典中，但笔记本不再绘制它：三个绘制置换分布的笔记本现在都读取 `placebo_t_stats`，因为结论
            # 基于该尺度判定。仍保留效应尺度，是因为读者需要将其与估计值比较理解，因此每行同时携带二者，注册表 schema 也作相同约定。
            # `empirical_p`、`z_score`、`placebo_mean` 和 `placebo_std` 描述的是 `placebo_t_stats`。对于持有拟合结果的调用方，
            # `refutation_statistic` 标明此字典中的统计量尺度；该字段不会登记，`CausalResult.metrics` 也不对外提供它，因此存储行的读者
            # 只能通过 `refutation_placebo_t_json` 是否为非 NULL 判断 p 值使用了哪种比较。
            placebo_arr = np.array(placebo_effects)
            placebo_t_arr = np.array(placebo_t_stats)
            p_mean = float(np.mean(placebo_t_arr))
            p_std = float(np.std(placebo_t_arr))
            z = (observed_t - p_mean) / p_std if p_std > 0 else np.inf
            emp_p = empirical_permutation_p(placebo_t_arr, observed_t)
            ref_class = classify_refutation(emp_p, len(placebo_t_stats))
            refutation = {
                "refutation_statistic": "t_stat_hac",
                "z_score": z,
                "empirical_p": emp_p,
                "placebo_mean": p_mean,
                "placebo_std": p_std,
                "observed_t_stat": observed_t,
                "placebo_effect_mean": float(np.mean(placebo_arr)),
                "placebo_effect_std": float(np.std(placebo_arr)),
                "n_successful": len(placebo_t_stats),
                "placebo_frozen_fraction": frozen_fraction,
                "placebo_remainder_fraction": remainder_fraction,
                "placebo_moved_fraction": float(np.mean(moved_fractions))
                if moved_fractions
                else 0.0,
                "n_folds": n_folds,
                "placebo_n_obs": placebo_n_obs,
                "placebo_effects": placebo_effects,
                "placebo_t_stats": placebo_t_stats,
                "refutation_class": ref_class,
            }

        return {
            "naive_effect": naive_effect,
            "naive_n_obs": naive_n_obs,
            "dml_result": dml,
            "confounding_bias": bias,
            "confounding_bias_pct": bias_pct,
            "refutation": refutation,
            "p_value_hac": dml.get("p_value_hac", np.nan),
            "hac_maxlags": dml.get("hac_maxlags", 0),
            "n_obs": len(df),
            "started_at": _dml_started_at,
            "elapsed_s": time.perf_counter() - _dml_t0,
        }


def format_dml_summary(results: dict) -> str:
    """将 DML 分析结果格式化为可展示的内容。"""
    dml = results["dml_result"]
    p_hac = results.get("p_value_hac", dml.get("p_value_hac", np.nan))
    hac_lags = results.get("hac_maxlags", dml.get("hac_maxlags", "?"))
    lines = [
        "=" * 60,
        "DML ANALYSIS SUMMARY",
        "=" * 60,
        f"Analysis rows: {results['n_obs']:,}",
        f"Second-stage rows: {dml.get('n_obs', results['n_obs']):,}",
        f"Second-stage decision times: {dml.get('n_periods', results['n_obs']):,}",
        f"Covariance: {dml.get('covariance_type', 'newey_west').replace('_', '-').title()}",
        (
            "HAC bandwidth: not applied; the robust covariance did not produce a "
            "usable estimate and SE (HAC) below is NaN"
            if dml.get("covariance_type") == "failed"
            else f"HAC bandwidth: {hac_lags} lags (max of horizon-1 and cube-root)"
        ),
        "",
        f"Naive OLS rows:    {results.get('naive_n_obs', results['n_obs']):,}",
        f"Naive OLS effect:  {results['naive_effect']:.6f}",
        f"DML effect:        {dml['theta']:.6f}",
        f"  SE (IID):        {dml['se_iid']:.6f}",
        f"  SE (HAC):        {dml['se_hac']:.6f}",
        f"  t-stat (HAC):    {dml['t_stat_hac']:.2f}",
        f"  p-value (HAC):   {p_hac:.4f}",
        "",
        f"Confounding bias:  {results['confounding_bias']:.6f} ({results['confounding_bias_pct']:+.1f}%)",
    ]

    ref = results.get("refutation", {})
    if ref:
        ref_class = ref.get("refutation_class", classify_refutation(ref["empirical_p"]))
        lines += [
            "",
            "Refutation (block permutation, on the HAC t-statistic):",
            f"  Observed t:   {ref.get('observed_t_stat', float('nan')):+.2f}",
            f"  Placebo t:    mean {ref['placebo_mean']:+.2f}, sd {ref['placebo_std']:.2f}",
            f"  Z-score:      {ref['z_score']:.2f}",
            f"  Empirical p:  {ref['empirical_p']:.4f}",
            f"  Classification: {ref_class}",
            f"  Placebos:     {ref['n_successful']}",
        ]

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 面向调用方的因果请求适配器
# ---------------------------------------------------------------------------


def _causal_source_identity() -> dict[str, int]:
    """返回影响结果的因果实现所声明的版本。"""
    return {"causal_runner": CAUSAL_RUNNER_VERSION}


def _causal_runtime_identity() -> dict[str, str]:
    return {
        "numpy": importlib.metadata.version("numpy"),
        "scikit-learn": importlib.metadata.version("scikit-learn"),
        "statsmodels": importlib.metadata.version("statsmodels"),
    }


def _causal_runtime_provenance(study: Study, *, notebook: str | None = None) -> dict[str, Any]:
    record: dict[str, Any] = {
        "entry_point": "case_studies.utils.causal",
        "packages": _causal_runtime_identity(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "source_commit": study.manifest.get("baseline_source_commit", "unknown"),
    }
    # `notebook_path` 标明生成该行的笔记本；`entry_point` 标明运行的模块。
    # 两者回答不同问题，而且此模块确实由所有因果笔记本共用，因此 `entry_point` 不能、也不应标识笔记本。二者均属于
    # `registry/specs.py:_V2_PROVENANCE_FIELDS`，都不会进入因果身份。调用方未指定笔记本时留空：错误的笔记本名称比不提供名称更糟。
    if notebook:
        record["notebook_path"] = notebook
    return record


def _whole_timestamp_tail(
    frame,
    *,
    timestamp: str,
    entity: str,
    max_rows: int,
):
    import polars as pl

    ordered = frame.sort([timestamp, entity])
    if max_rows <= 0 or ordered.height <= max_rows:
        return ordered
    counts = ordered.group_by(timestamp).len().sort(timestamp)
    counts = counts.with_columns(pl.col("len").reverse().cum_sum().reverse().alias("suffix_n"))
    keep = counts.filter(pl.col("suffix_n") <= max_rows).select(timestamp)
    if keep.is_empty():
        raise ValueError("max_samples is smaller than the final timestamp panel")
    return ordered.join(keep, on=timestamp, how="semi").sort([timestamp, entity])


def _observed_cadence(frame, timestamp: str) -> pd.Timedelta:
    values = pd.DatetimeIndex(frame.get_column(timestamp).unique().sort().to_list())
    if len(values) < 2:
        raise ValueError("causal analysis needs at least two decision timestamps")
    differences = pd.Series(values[1:] - values[:-1])
    cadence = differences.mode().iloc[0]
    if cadence <= pd.Timedelta(0):
        raise ValueError("causal observation cadence must be positive")
    return pd.Timedelta(cadence)


def _treatment_persistence_steps(setup: dict[str, Any], treatment: str) -> int | None:
    """根据 `features.windows` 返回处理变量自身的构造窗口所跨越的周期数。

    14 天 z-score 在整个窗口内都存在自相关，无论标签预测期多长，因此，若安慰剂置换所用区块短于该窗口，就会破坏置换本要保留的
    依赖结构。`setup.yaml` 已按输出列携带的后缀声明每个窗口一次，因此应从该处读取周期数，而不是从列名解析。若注册配置未为此
    处理变量声明窗口，则返回 None，由调用方记录这一缺失，而不是掩盖它。
    """
    # 因果配置块中的显式声明优先。下方的特征注册表只能为所属特征族按后缀键控的列提供窗口信息，而 9 个处理变量中有 8 个不属于
    # 这种情况：cme 的 `carry_pct` 没有 `carry` 特征族，etfs 的 `skip_recent_6_1` 属于一个值为普通整数的特征族，us_firm 和
    # us_equities_panel 完全没有声明窗口。若为覆盖这些情况而扭曲注册表，就必须重命名特征代码按名称读取的键。将窗口与 `treatment`
    # 和 `confounders` 并列声明，能让读者在查看处理变量定义时同时看到其推导方式。
    declared = (setup.get("causal") or {}).get("treatment_window")
    if declared is not None:
        return max(1, int(declared))
    windows = (setup.get("features") or {}).get("windows") or {}
    for family, suffixes in windows.items():
        prefix = f"{family}_"
        if not treatment.startswith(prefix):
            continue
        # 只有按后缀键控的映射会说明*当前*列所用的窗口。
        # 注册表中还包含普通整数和 bar 计数列表，供列名采用其他方式的特征族使用（etfs 的 `skip_recent: 21`，以及
        # `momentum: [5, 10, 21, ...]`）；若猜测处理变量使用了哪个元素，就会用一个看似合理、实际错误的数字设定区块大小。
        # 这些情况返回 None，并由调用方发出警告。
        if not isinstance(suffixes, dict):
            continue
        declared = suffixes.get(treatment[len(prefix) :])
        if declared is not None:
            return max(1, int(declared))
    return None


def _resolve_nuisance_params(config: dict[str, Any], overrides: dict[str, Any], seed: int):
    configured = dict(config.get("params") or {})
    supplied = dict(overrides.get("nuisance_params") or {})
    estimator = HistGradientBoostingRegressor(random_state=seed)
    unknown = (set(configured) | set(supplied)) - set(estimator.get_params(deep=True))
    if unknown:
        raise ValueError(f"unsupported DML nuisance parameters: {sorted(unknown)}")
    estimator.set_params(**configured, **supplied)
    return estimator.get_params(deep=True)


# 一个日历月长 28 到 31 天，因此无论样本覆盖哪些月份，月频面板的间隔众数都会落在此范围，而日频、小时或分钟面板都不会。
# 这就是完整判定条件：只有观测周期为月的面板，才能把 `1M` 声明按观测数计数。
_MONTHLY_CADENCE = (pd.Timedelta(days=27), pd.Timedelta(days=32))
_MONTH_DECLARATION = re.compile(r"^(\d+)\s*M$")


def _declared_steps(declaration: str, cadence: pd.Timedelta, *, field: str) -> tuple[int, str]:
    """返回声明时长跨越的观测数，以及应如何记录该值。

    缓冲区和预测期由作者在 ``setup.yaml`` 中以时长字符串手工配置；下方每次使用它们时，都会将其视为面板自身的观测数。多数单位
    都是固定时长，可除以实测频率换算。月不是固定时长：`pd.Timedelta` 会直接拒绝 ``1M``，因为一月和二月长度不同，不存在同时
    适用于二者的答案。

    对月频面板，无需消除歧义——一个月就是一次观测——因此只要确认面板按月记录，观测数就是所声明的数字。其他频率的面板无法遵循
    这一声明，因此应抛出异常，而不是代入一个名义月份；名义月份与该面板实际月份的偏差会导致结果错误，且不会在结果中显现。

    **零长度声明应返回零**，不能将下限设为 1。它表示区间在本行自身的时间戳处结束——``us_firm_characteristics`` 声明
    ``labels.horizons: 0D``，因为收益已经在此处实现——将下限设为 1 会把这一声明变成案例研究从未声明过的一观测重叠。只有非零但
    短于一个 bar、因而延伸到其解析所在 bar 内的时长，才应设此下限。:func:`embargo_from_buffer` 基于同一原因采用相同界限，
    两者对同一声明必须保持一致。

    返回观测数及已解析 spec 记录的字符串。凡是固定时长，字符串均为 ``str(pd.Timedelta(...))``；spec 一直使用这一格式，
    因此缓冲区可表示为 Timedelta 的案例研究会保留已发布的身份。
    """
    # pandas 已弃用大写小时别名；缓冲区目前仍使用该别名。
    text = re.sub(r"(?<=\d)H\b", "h", declaration.strip())
    month = _MONTH_DECLARATION.match(text)
    if month is None:
        span = pd.Timedelta(text)
        if span == pd.Timedelta(0):
            return 0, str(span)
        return max(1, int(np.ceil(span / cadence))), str(span)
    low, high = _MONTHLY_CADENCE
    if not low <= cadence <= high:
        raise ValueError(
            f"{field} is declared as {declaration!r}, a calendar month, but this panel is "
            f"recorded at {cadence}. A month has no fixed length, so it can be counted in "
            "observations only on a panel whose observations are months. Declare the span in "
            "days on a panel recorded in days."
        )
    return int(month.group(1)), text


def resolve_causal_request(study: Study, request: dict[str, Any]):
    import polars as pl
    import yaml

    from case_studies.research.contracts import ExecutionTier
    from case_studies.research.identity import ResolvedSpec
    from case_studies.utils.artifact_digest import value_digest
    from utils.artifact_specs import resolve_label_horizon
    from utils.modeling import load_configs, load_modeling_dataset

    tier = ExecutionTier(request["execution_tier"])
    reductions = dict(request["preview_reductions"])
    unknown_reductions = set(reductions) - _DML_PREVIEW_FIELDS
    if unknown_reductions:
        raise ValueError(f"unsupported DML preview reductions: {sorted(unknown_reductions)}")
    # 检查每个字段，而不只是非空字典。此路径不再回退到共享预设的 max_samples，因此预览配置若省略该字段，就会静默地解析为完整
    # 样本——即不设上限的预览，与该层的用途相反。
    if tier is ExecutionTier.PREVIEW:
        missing_reductions = _DML_PREVIEW_FIELDS - set(reductions)
        if missing_reductions:
            raise ValueError(
                "preview causal requests must declare every reduction; missing "
                f"{sorted(missing_reductions)}"
            )
    allowed_overrides = {"nuisance_params"}
    unknown_overrides = set(request["overrides"]) - allowed_overrides
    if unknown_overrides:
        raise ValueError(f"unsupported DML overrides: {sorted(unknown_overrides)}")

    study.require_writable()
    study.activate(tier)
    label_ref = study.labels.get(request["label"], execution_tier=tier)
    # 在加载前读取，而不是加载后；重排的关键就在于此。估计目标只需要处理变量、混杂变量、结果变量和两个连接键；加载器会自行补上
    # 其中最后三项，因此此处提供的名称只来自 setup.yaml，且本代码块不依赖面板内容。先加载再投影成最终数据帧（过去采用的方式）
    # 已经为所有列付出了加载成本。2026-09-11 在 us_equities_panel/fwd_ret_1d 上实测：投影加载返回 9,973,233 x 7，
    # 占用 0.441 GiB，进程峰值为 4.93 GiB；未投影的连接有 74 列，仅数值数据块就占 5.39 GiB（根据三个产物 schema 计算，
    # 并未实际加载：运行中的笔记本旁没有足够内存，因此该数字是计算值，前两个数字则为实测值）。`study.activate` 仍在两者之前，
    # 因为它会解析下方读取的 `study.root`。
    setup = yaml.safe_load((study.root / "config" / "setup.yaml").read_text()) or {}
    causal = setup.get("causal") or {}
    treatment = str(causal["treatment"])
    confounders = tuple(str(value) for value in causal["confounders"])
    mds = load_modeling_dataset(
        study.case_study,
        label_ref.name,
        max_symbols=int(reductions.get("max_symbols", 0)),
        columns=[treatment, *confounders],
    )
    if mds.date_col != "timestamp" or not mds.entity_cols:
        raise ValueError("DML runner requires timestamp and an entity key")
    if mds.entity_cols[0] not in {"product", "symbol"}:
        raise ValueError(f"DML runner does not support entity key {mds.entity_cols[0]!r}")
    configs = {
        config["config_name"]: config
        for config in load_configs(
            study.case_study, label_ref.name, "causal_dml", case_dir=study.root
        )
    }
    try:
        config = configs[request["config_name"]]
    except KeyError as error:
        raise ValueError(f"unknown DML configuration {request['config_name']!r}") from error
    seed = int(config.get("seed", RANDOM_SEED))
    n_folds = int(reductions.get("n_folds", config.get("n_folds", 5)))
    n_placebo = int(reductions.get("n_placebo", config.get("n_placebo", 100)))
    # 共享预设仍为尚未迁移到此路径、并将其作为自身默认值读取的案例研究 DML 阶段声明 max_samples。此路径会忽略它：标准运行使用
    # 完整的声明样本，只有通过 preview_reductions 才会缩减样本，而 research/causal.py 会拒绝标准请求中的这种缩减。因此，该预设
    # 不能限制标准样本，已解析 spec 记录 max_samples: 0。
    max_samples = int(reductions.get("max_samples", 0))
    if n_folds < 2 or n_placebo < 0 or max_samples < 0:
        raise ValueError("DML folds, placebos, and sample cap are invalid")

    columns = [mds.date_col, mds.entity_cols[0], treatment, mds.label_col, *confounders]
    missing = sorted(set(columns) - set(mds.dataset.columns))
    if missing:
        raise ValueError(f"DML analysis columns are missing: {missing}")
    holdout = pd.Timestamp(setup["evaluation"]["holdout_start"], tz="UTC")
    # 这里有两个量，却曾用同一个名称表示。缓冲区使某折训练行与其验证标签保持间隔，并界定 holdout 前的窗口；结果预测期表示单个
    # 结果保持未完成的时长，它会导致相邻结果重叠，因此决定 Newey-West 带宽必须覆盖的范围。`resolve_label_horizon` 读取第二个量，
    # 其 docstring 说明该预测期可能短于前者。这里多数案例研究中两者相等，是配置恰好如此，而非构造必然；因此只要从缓冲区推导带宽，
    # 其正确性就只是偶然的。
    buffer_declaration = str(mds.label_buffer)
    horizon_declaration = str(
        resolve_label_horizon(study.case_study, label_ref.name, setup) or mds.label_buffer
    )
    date_dtype = mds.dataset.schema[mds.date_col]
    # cutoff 按观测数回退，而不是按日历时长回退。这些缓冲区描述的预测期以面板自身的观测数计量，因此在任何有缺口的日历上按日历
    # 时间减去缓冲区都会回答另一个问题。五个交易日一周的市场中，21D 缓冲区约为 15 个交易时段；过去这会让最后几行保留数据的
    # 收益在 holdout 内才实现，而这一点一直未被察觉。只有连续面板上的两种构造才相同，因此此前检查过的场景都未发现问题。
    #
    # 因此，必须在 cutoff 之前、仅用 holdout 前的观测测量频率：`_observed_cadence` 取间隔的众数；否则，若面板间隔在 holdout
    # 边界处发生变化，就会用分析从未接触的行来确定缓冲区和 embargo 大小。
    entity_col = mds.entity_cols[0]
    populated = mds.dataset.select(columns).drop_nulls()
    pre_holdout = populated.filter(
        pl.col(mds.date_col) < pl.lit(holdout.to_pydatetime()).cast(date_dtype, strict=False)
    ).select(entity_col, mds.date_col)
    if pre_holdout.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    cadence = _observed_cadence(pre_holdout, mds.date_col)
    buffer_steps, _ = _declared_steps(buffer_declaration, cadence, field="labels.buffer")
    if buffer_steps < 1:
        # 下方的封存逻辑会在每个实体内回退 `buffer_steps` 个观测，因此零缓冲区没有可供回退的行，每个实体的 cutoff 会静默变成
        # null；调用方收到的结果是 "empty pre-holdout analysis frame"，既未说明声明，也未说明原因。没有案例研究声明零缓冲区；若
        # 面板标签确实不需要间隔，应在此明确声明，而不是等到下游发生三次失败后才发现。
        raise ValueError(
            f"labels.buffer is declared as {buffer_declaration!r}, which spans no "
            "observations, so there is no gap to seal a fold's training rows against its "
            "validation labels. The DML resolver requires a buffer of at least one "
            "observation."
        )
    outcome_horizon_steps, outcome_horizon_label = _declared_steps(
        horizon_declaration, cadence, field="labels.horizons"
    )
    # 下方的封存和安慰剂区块都使用缓冲区，理由是它比另一个量长。但没有任何逻辑保证这一点：两个值都由作者在 setup.yaml 中手工配置，
    # 而 `resolve_label_horizon` 只保证预测期*可能*较短。若某案例研究声明的预测期长于缓冲区，就会静默地使用短于应保留依赖结构的
    # 置换区块，并让结果延伸进入 holdout 的封存逻辑通过。
    #
    # 比较时应采用观测数而不是时长，因为下方使用的是这两个量的观测数；日历月也只能参与此类比较：`1M` 不是固定时长，
    # 因此 `pd.Timedelta` 会直接拒绝它。
    if outcome_horizon_steps > buffer_steps:
        raise ValueError(
            f"outcome horizon {horizon_declaration} spans {outcome_horizon_steps} observations "
            f"and the CV buffer {buffer_declaration} spans {buffer_steps} for "
            f"{label_ref.name!r}. The buffer bounds the pre-holdout window and sizes the "
            "placebo block, so it cannot be shorter than the outcome it is holding clear. "
            "Raise labels.buffer (or labels.variant_buffers) in setup.yaml, or correct "
            "labels.horizons."
        )
    # 回退按每个实体内部的观测计数，而不是按面板不同时间戳计数。标签会按该实体自身的观测向前推进；因此，在某产品缺少最后几个交易
    # 时段的面板上，全局计数回退到的该产品观测数会少于缓冲区声明的数量，并使其末尾行的结果在 holdout 内实现。只有每个实体都在
    # 每个交易时段交易时，面板级计数才正确；这是数据的属性，不是本函数可以保证的。
    #
    # 随后，每个实体都应按自己的 cutoff 封存，而不是将它们合并成一个面板级 cutoff。若取最早日期并应用到所有实体，历史较早结束的
    # 实体——例如退市公司或停止交易的合约——就会把边界拖回自身退出日期，并静默地将其他所有实体截断到面板较早的一段。
    #
    # 若某实体在 holdout 前的观测数不超过 `buffer_steps`，就没有任何一行的结果会在 holdout 前实现；该实体不贡献 cutoff，
    # 并会被完全排除。
    per_entity = (
        pre_holdout.unique()
        .sort(entity_col, mds.date_col)
        .group_by(entity_col)
        .agg(
            pl.col(mds.date_col).len().alias("observations"),
            pl.col(mds.date_col).alias("timestamps"),
        )
        .filter(pl.col("observations") > buffer_steps)
        .with_columns(
            pl.col("timestamps")
            .list.get(pl.col("observations") - buffer_steps)
            .alias("entity_cutoff")
        )
    )
    if per_entity.is_empty():
        raise ValueError(
            f"no entity holds more than {buffer_steps} observations before "
            f"{holdout.date()}, so none can absorb the buffer and leave anything to analyse"
        )
    analysis = (
        populated.join(per_entity.select(entity_col, "entity_cutoff"), on=entity_col, how="inner")
        .filter(pl.col(mds.date_col) < pl.col("entity_cutoff"))
        .select(columns)
    )
    if analysis.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    # 估计目标只记录一个边界；对逐实体封存而言，如实汇总的标量应取其中最宽松的 cutoff：没有实体会保留自身 cutoff 或之后的行，
    # 且所有实体的 cutoff 都不晚于该值。
    endpoint_cutoff = pd.Timestamp(per_entity.get_column("entity_cutoff").max())
    analysis = _whole_timestamp_tail(
        analysis,
        timestamp=mds.date_col,
        entity=mds.entity_cols[0],
        max_rows=max_samples,
    )
    if analysis.is_empty():
        raise ValueError("DML request resolved an empty pre-holdout analysis frame")
    # 上方已根据 holdout 前的观测测量频率，因此 embargo 应按该频率计数，而不是按假定的 bar 大小计数。若保留此处回退，在实际
    # 频率与声明频率不同的任何面板上，embargo 都会按两种频率之比缩短；而基于同一实测频率计算的预测期仍然正确。月缓冲区没有固定
    # 时长，因此保留日历换算分支。
    try:
        embargo = embargo_from_buffer(mds.label_buffer, observed_step=cadence)
    except ValueError:
        # 日历分支需要 `periods_per_year` 才能将月缓冲区换算为观测数。省略后，月频面板上的 `1M` 会解析为 21 个周期——也就是
        # 在观测周期为月的面板上使用一个月的交易日数——这会使 embargo 达到声明值的 21 倍，并长于它所作用的大多数样本。
        embargo = embargo_from_buffer(
            mds.label_buffer,
            periods_per_year=int(setup["evaluation"]["periods_per_year"]),
        )
    # 两个不同尺度都会产生安慰剂必须保留的序列依赖，区块应覆盖其中较长者：重叠标签的范围由标签预测期决定，处理变量自身的构造窗口
    # 则由其窗口长度决定。若只按预测期设定区块大小，一个 126 时段动量列会按 21 个时段的区块置换；这与独立打乱足够接近，
    # 因而产生的 p 值不再具有其表面所表达的含义。
    treatment_window_steps = _treatment_persistence_steps(setup, treatment)
    if treatment_window_steps is None:
        # 标准运行应拒绝，而不是仅发出警告。仅发出警告仍会留下已登记结果，其反驳检验的证据弱于表面所示，下游也无法区分它与
        # 区块大小正确的结果。
        #
            # 预览运行保留警告。该层用于缩减运行后丢弃结果；若在此失败，会阻塞所有尚未声明窗口的案例研究 CI，却不能保护任何已登记值。
        if tier is not ExecutionTier.PREVIEW:
            raise ValueError(
                f"{study.case_study}: no construction window is declared for treatment "
                f"{treatment!r}, so the placebo block would span only the label buffer "
                f"({buffer_steps} bars). Set `causal.treatment_window` in setup.yaml to the "
                "number of bars the treatment's own construction spans, read off the code "
                "that builds the column rather than its name. A canonical refutation will "
                "not be registered against a block that cannot be shown to span the "
                "treatment. One bar is a valid answer for a column built from quantities "
                "carrying the row's own timestamp, and is how it is said."
            )
        warn_the_reader(
            f"{study.case_study}: no construction window is declared for treatment "
            f"{treatment!r}, so the placebo block spans only the label buffer "
            f"({buffer_steps} bars). If the treatment is a rolling statistic, set "
            "`causal.treatment_window` in setup.yaml so the block can span it.",
            source="resolve_placebo_block_size",
            key=("no_treatment_window", study.case_study, treatment),
        )
    block_size = max(buffer_steps, treatment_window_steps or 1)
    block_size_basis = (
        "treatment_window" if block_size == treatment_window_steps else "label_buffer"
    )
    nuisance_params = _resolve_nuisance_params(config, request["overrides"], seed)
    key_frame = analysis.select(mds.entity_cols[0], mds.date_col)
    if key_frame.n_unique([mds.entity_cols[0], mds.date_col]) != key_frame.height:
        raise ValueError("DML analysis keys are not unique")

    computation = {
        "label_artifact": {"digest": label_ref.digest, "name": label_ref.name},
        "feature_artifacts": mds.input_lineage["artifacts"],
        # 使用面板自身的特征列表，而不是投影加载后的列表。上方加载只请求估计目标读取的 7 列；若在此记录这 7 列，会因为一次读取相同
        # 产物、计算相同估计值的改动而改变本次运行身份，重新键控其他案例研究中已登记的每一次因果运行。`panel_feature_names` 对应
        # 未投影加载本会报告的特征列表。
        "feature_names": list(mds.panel_feature_names or mds.feature_names),
        "estimand": {
            "method": "walk_forward_dml",
            "outcome": mds.label_col,
            "treatment": treatment,
            "confounders": list(confounders),
            "treatment_observed_at": "decision_timestamp",
            "outcome_horizon": outcome_horizon_label,
            "holdout_endpoint_cutoff": endpoint_cutoff.isoformat(),
        },
        "cv": {
            "n_folds": n_folds,
            "embargo_periods": embargo,
            "fold_unit": "complete_timestamp_panel",
        },
        "model": {
            "class": "sklearn.ensemble.HistGradientBoostingRegressor",
            "implementation": "scikit-learn",
            "nuisance_params": nuisance_params,
        },
        "numerics": {
            "thread_limit": DML_THREAD_LIMIT,
            "deterministic_reduction": True,
        },
        "refutation": {
            "method": "within_symbol_contiguous_block_permutation",
            "n_placebo": n_placebo,
            "block_size": block_size,
            "block_size_basis": block_size_basis,
            "label_buffer_steps": buffer_steps,
            # 第二阶段 HAC 带宽所依据的量；处理窗口改动曾将它删去，现在在此恢复。该值最初通过 e71730e4 输出，随后在 e5604dff 被
            # label_buffer_steps 替代——不是重命名，而是替换为另一个量：二者含义不同，且缓冲区是 CV 间隔，其声明值刻意长于它所封存的
            # 结果预测期。现在同时记录二者，是因为比较区块大小和带宽的笔记本必须明确各自所指的尺度。在 crypto_perps_funding 上二者
            # 都是 1，这正是此前替换看似无害的原因。
            "label_horizon_steps": outcome_horizon_steps,
            "treatment_window_steps": treatment_window_steps,
            "seed": seed,
            "temporal_gap_policy": "reset",
            "observation_cadence": str(cadence),
        },
        "analysis_population": {
            "key_digest": value_digest(key_frame, (mds.entity_cols[0], mds.date_col)),
            "n_rows": analysis.height,
            "n_timestamps": analysis.get_column(mds.date_col).n_unique(),
            "max_samples": max_samples,
        },
        "input_data_spec": mds.input_lineage,
        "source_identity": _causal_source_identity(),
        "runtime_identity": _causal_runtime_identity(),
    }
    if tier is ExecutionTier.PREVIEW:
        computation["preview_reductions"] = reductions
    provenance = _causal_runtime_provenance(study, notebook=request.get("notebook"))
    spec = ResolvedSpec.create(
        family="causal_dml",
        label=label_ref.name,
        seed=seed,
        computation=computation,
        provenance=provenance,
        config_name=config["config_name"],
        execution_tier=tier.value,
    ).as_dict()
    context = DMLResearchContext(
        analysis=analysis.to_pandas(),
        treatment_col=treatment,
        outcome_col=mds.label_col,
        confounder_cols=confounders,
        time_col=mds.date_col,
        entity_col=mds.entity_cols[0],
        n_folds=n_folds,
        embargo=embargo,
        n_placebo=n_placebo,
        # 区块大小取缓冲区和处理变量构造窗口中的较大者；带宽使用结果预测期。区块需要固定置换必须保留的依赖结构，其来源有两项：
        # 折结构使训练样本与重叠标签保持间隔，该间隔由缓冲区度量；处理变量自身的滚动窗口则会在其覆盖期间产生依赖。带宽用于校正结果重叠，单个结果延伸
        # 的长度由预测期决定。Newey-West 估计量不会随带宽单调变化，因此使用错误量设定带宽时，偏差方向并不确定。
        #
        # 这与上方 spec 登记的数字一致。两个量只推导一次并分别传递给对应计算，因为 spec 若记录了分析并未使用的区块大小，比单独
        # 记录其中任一量都更糟。
        block_size=block_size,
        seed=seed,
        horizon=outcome_horizon_steps,
        expected_step=cadence,
        nuisance_params=nuisance_params,
        runtime_provenance=provenance,
    )
    return spec, context


def _frozen_fraction(refutation: dict) -> float | None:
    """返回分块置换无法移动的处理变量行占比；无占比时返回 None。

    `run_dml_analysis` 会在每次拟合时计算该值，并提示应结合 p 值一起阅读：片段过短、无法容纳两个区块的行会保留其观测值，因此
    安慰剂分布偏向 p = 1。若反驳检验成功安慰剂抽样过少，则返回空字典，没有占比可记录——应返回 None 而不是 0.0，因为 0.0
    声称置换移动了每一行。
    """
    value = refutation.get("placebo_frozen_fraction")
    return float(value) if value is not None else None


def _placebo_draws_json(refutation: dict) -> str | None:
    """序列化用于计算 ``refutation_p`` 的安慰剂抽样值；没有抽样时返回 None。

    ``causal_runs`` 过去只存标量——p 值和成功抽样次数——因此每个因果笔记本绘制的置换分布图在注册表中没有数据来源。各笔记本会从
    内存结果读取 ``ref.get("placebo_effects", [])``；拟合运行时该值有内容，但之后所有读取者拿到的都是空值，因此图表虽有保护条件，
    仍会显示为空，而正文却在描述它。

    抽样值是反驳结论的证据，不是附带诊断信息：p 值不能说明这些抽样是否有能力拒绝原假设；分布图才会向读者展示观测效应相对于噪声
    所产生效应的位置。
    """
    draws = refutation.get("placebo_effects")
    if not draws:
        return None
    return json.dumps([float(value) for value in draws])


def _placebo_t_stats_json(refutation: dict) -> str | None:
    """序列化安慰剂 t 统计量；没有抽样时返回 None。

    t 统计量校正后，``refutation_p`` 根据这些抽样值计算。上方序列化的 theta 仍值得保存——读者需要了解效应尺度——但基于 theta 绘制
    的图不再展示 p 值所依据的分布，因为置换处理变量会增大 ``var(T_res)``，从而在算术上令所有安慰剂 theta 向零收缩。两种量分别占
    一列；若某行有 theta 却没有 t 统计量，就说明其 p 值早于这次校正，读者应能识别这一点。
    """
    draws = refutation.get("placebo_t_stats")
    if not draws:
        return None
    return json.dumps([float(value) for value in draws])


def run_resolved_causal_request(
    study: Study,
    spec: dict[str, Any],
    context: DMLResearchContext,
    *,
    supersedes: str | None = None,
):
    import math

    from case_studies.research.causal import CausalResult
    from case_studies.utils.registry.registration import (
        check_causal_supersedes,
        declare_causal_supersedes,
    )
    from case_studies.utils.registry.registration import register_causal_run as register_record
    from case_studies.utils.registry.specs import canonical_json, training_hash_from_spec

    causal_hash = training_hash_from_spec(spec)
    try:
        cached = CausalResult.open(
            study,
            causal_hash,
            include_preview=spec["execution_tier"] == "preview",
        )
    except KeyError:
        cached = None
    if cached is not None:
        if training_hash_from_spec(cached.spec) != causal_hash:
            raise ValueError(f"causal cache conflicts with {causal_hash}")
        if not cached.complete:
            # 若提供该记录，第一次不完整拟合就会成为最后一次：之后每次运行都会读取此行，且没有任何流程会重新计算缺失部分。说明缺失
            # 哪一项，才能区分“删除此行并重新拟合”和“注册表已损坏”；常见原因是反驳检验中的安慰剂重新拟合大多失败。
            raise ValueError(
                f"causal row {causal_hash} is registered but incomplete - "
                f"n_obs={cached.metrics.get('n_obs')}, "
                f"effect={cached.metrics.get('dml_effect')}, "
                f"refutation_p={cached.metrics.get('refutation_p')}, "
                f"successful_placebos={cached.metrics.get('refutation_n_successful')}. "
                "Delete the row and re-run; serving it would leave the gap permanent."
            )
        if supersedes is not None:
            # 即使不重新拟合，也必须写入该声明，因为修复就应采用这种形式。若注册表中已经存在两个未声明的身份，作者应重新登记较新的
            # 身份并指明较旧身份；这样会得到相同的 causal_hash，因此命中缓存并跳过拟合。若在此返回但不写入声明，就会静默丢弃它，
            # 使标签仍无法解析，而笔记本却报告成功。register_causal_run 负责填入该列一次，并校验收到的值。
            declare_causal_supersedes(
                study.case_study,
                causal_hash,
                supersedes_hash=supersedes,
                label=context.outcome_col,
                tier=str(spec["execution_tier"]),
                case_dir=study.storage_root(spec["execution_tier"]),
            )
        return cached

    # 应在拟合前检查，而不是拟合后。注册表中可能已经存在此标签的当前身份，且本次运行没有声明要替代它；写入时会拒绝这种情况。现在
    # 查询只需读取一次，并能得到应声明的哈希；若等到写入时才发现，就要先完成拟合和每次安慰剂重新拟合——对这种规模的面板耗时一小时，
    # 最后却只是得知注册表在第一折之前就能告知的信息。
    #
    # 状态出现的原因已改变，此处原有说明有误：它写道“只要编辑了本模块就会出现，因为 spec 保存了整个文件的哈希”。
    # `_causal_source_identity` 不再对模块求哈希，而是返回声明的 `CAUSAL_RUNNER_VERSION`，因此编辑本文件不会改变任何身份。只有
    # 手工提高该整数才会改变身份；随后所有案例研究中通过 resolver 执行的拟合都会同时改变，这使拟合前检查更重要，而不是不再重要。
    # `tests/test_causal_prefit_supersedes_check.py` 会将此逻辑与写入时规则进行比对；测试直接调用该规则，而不是重复陈述它。
    check_causal_supersedes(
        study.case_study,
        causal_hash,
        label=context.outcome_col,
        tier=str(spec["execution_tier"]),
        supersedes_hash=supersedes,
        case_dir=study.storage_root(spec["execution_tier"]),
    )
    nuisance_y = HistGradientBoostingRegressor(**context.nuisance_params)
    nuisance_t = HistGradientBoostingRegressor(**context.nuisance_params)
    thread_limit = int(
        spec["computation"].get("numerics", {}).get("thread_limit", DML_THREAD_LIMIT)
    )
    results = run_dml_analysis(
        context.analysis,
        context.treatment_col,
        context.outcome_col,
        list(context.confounder_cols),
        n_folds=context.n_folds,
        embargo=context.embargo,
        n_placebo=context.n_placebo,
        block_size=context.block_size,
        seed=context.seed,
        horizon=context.horizon,
        time_col=context.time_col,
        entity_col=context.entity_col,
        model_y=nuisance_y,
        model_t=nuisance_t,
        expected_step=context.expected_step,
        thread_limit=thread_limit,
    )
    dml = results["dml_result"]
    if not all(math.isfinite(float(dml[name])) for name in ("theta", "se_hac")):
        raise ValueError("DML fit did not produce a finite effect and HAC standard error")
    refutation = results.get("refutation", {})
    refutation_p = refutation.get("empirical_p")
    refutation_n = refutation.get("n_successful")
    case_dir = study.storage_root(spec["execution_tier"])
    register_record(
        study.case_study,
        causal_hash,
        # 本次运行要退役的身份，取自笔记本的 SUPERSEDES_CAUSAL。文件版本改变后重新拟合，会为同一标签生成第二个标准身份；读取者对
        # 一个标签只能解析到一个身份，因此 register_record 会拒绝未声明替代关系的第二个身份。
        supersedes_hash=supersedes,
        label=context.outcome_col,
        treatment=context.treatment_col,
        confounders_json=json.dumps(list(context.confounder_cols)),
        embargo=context.embargo,
        n_folds=context.n_folds,
        n_obs=int(dml["n_obs"]),
        dml_effect=float(dml["theta"]),
        dml_se_hac=float(dml["se_hac"]),
        # 该标准误来自哪种估计器。上方的 isfinite 保护条件意味着此路径只会登记稳健标准误，但记录行仍需说明它来自两种估计器中的
        # 哪一种；保护条件不能代替记录。
        covariance_type=str(dml["covariance_type"]),
        p_value_hac=float(results["p_value_hac"]),
        naive_effect=float(results["naive_effect"]),
        confounding_bias_pct=float(results["confounding_bias_pct"]),
        refutation_p=float(refutation_p) if refutation_p is not None else None,
        refutation_n_successful=int(refutation_n) if refutation_n is not None else None,
        refutation_placebo_json=_placebo_draws_json(refutation),
        refutation_placebo_t_json=_placebo_t_stats_json(refutation),
        # 置换无法移动的处理变量行占比。运行器会提示结合 p 值一起阅读该值，而警告只会在拟合执行时触发；在此路径中，恰好如上方
        # 分支所示，命中缓存时不会触发警告。登记该值后，缓存读取也能回答新运行时只能在 stdout 中得到的这个问题。
        refutation_frozen_fraction=_frozen_fraction(refutation),
        spec_json=canonical_json(spec),
        # `causal_runs.notebook` 表示生成该行的笔记本；此路径过去写入模块字符串，而 `spec_json.provenance.entry_point` 已包含该值，
        # 且所有因果笔记本共用该模块。`us_firm_characteristics` 的记录展示了结果：`register_causal_run` 的直接调用方在
        # `09_causal_dml` 下登记了 3 行，此路径又在 `case_studies.utils.causal` 下登记了 3 行，同一个笔记本因此显示为两个样本群体。
        # 请求未指定笔记本时写 NULL，因为错误名称比没有名称更糟。该值属于普通列，不属于 spec，因此不会改变 `causal_hash`。
        notebook=(spec.get("provenance") or {}).get("notebook_path"),
        started_at=results.get("started_at"),
        elapsed_s=results.get("elapsed_s"),
        case_dir=case_dir,
    )
    return CausalResult.open(
        study,
        causal_hash,
        include_preview=spec["execution_tier"] == "preview",
    )


# ---------------------------------------------------------------------------
# 注册表集成
# ---------------------------------------------------------------------------


def register_causal_run(
    case_study_id: str,
    label: str,
    results: dict,
    predictions=None,
    *,
    treatment_col: str = "",
    confounder_cols: list[str] | None = None,
    n_folds: int = 5,
    embargo: int = 0,
    time_col: str | None = None,
    block_size: int | None = None,
    n_placebo: int | None = None,
    seed: int | None = None,
    horizon: int | None = None,
    max_samples: int | None = None,
    max_symbols: int | None = None,
    development_end: str | None = None,
    config_name: str = "dml",
    notebook: str = "causal_dml",
    case_dir=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
    supersedes_hash: str | None = None,
) -> str:
    """将一次因果 DML 运行登记到专用的 `causal_runs` 表。

    因果 DML 估计处理效应，而不是横截面评分，因此单独存放在自己的表中，与预测类任务使用的 `training_runs`、`prediction_sets` 和
    `prediction_metrics` 区分开。为保持向后兼容仍接受 `predictions` 参数（逐行残差 + ATE），但不再持久化：下游没有读取者，
    重新运行案例研究笔记本才是重新生成诊断结果的标准方式。
    """
    import json

    # 为登记辅助函数设置别名，避免与本包装器同名。
    # 否则，未来若将此导入提升到模块级，下面的调用会变成无限递归。
    from case_studies.utils.registry.registration import (
        register_causal_run as _register_causal_run,
    )
    from case_studies.utils.registry.specs import (
        build_training_spec,
        canonical_json,
        training_hash_from_spec,
    )

    dml_result = results.get("dml_result", {})
    ref = results.get("refutation", {})

    causal_params = {"treatment": treatment_col, "embargo": embargo}
    if confounder_cols:
        causal_params["confounders"] = confounder_cols
    if time_col is not None:
        causal_params["time_col"] = time_col
    if block_size is not None:
        causal_params["block_size"] = block_size
    if n_placebo is not None:
        causal_params["n_placebo"] = n_placebo
    if seed is not None:
        causal_params["seed"] = seed
    if horizon is not None:
        causal_params["horizon"] = horizon
    if max_samples is not None:
        causal_params["max_samples"] = max_samples
    if max_symbols is not None:
        causal_params["max_symbols"] = max_symbols
    if development_end is not None:
        causal_params["development_end"] = development_end

    # 注意：此 spec 不包含 `identity_version`，而 `current_causal_identities` 会跳过所有缺少该字段的记录。因此，通过此包装器登记的运行
    # 虽然写入了 `causal_runs`，但无法解析到任何内容——该标签的当前身份集合为空，读取它的笔记本只是不显示结果，不会报错。
    #
    # 不能在此处直接标记版本 3 来修复：`project_training_identity` 会拒绝 payload 不是 `ml4t.resolved-spec/v1` 的版本 3 身份，
    # 而只有 `resolve_causal_request` 会生成这种 payload。应逐个将笔记本改为使用该 resolver；尚未迁移的笔记本列在
    # `tests/test_causal_rows_are_resolvable.py` 中。
    #
    # 2026-08-25 对九个注册表的实测：crypto 的 2/2 行可见，cme 的 6/6 行和 fx 的 3/3 行均由 resolver 写入；us_firm 的 0/3 行
    # 和 etfs 的 0/1 行均由包装器写入。sp500_options 的 1 行确实可见，但它是在该笔记本迁移到此包装器之前写入的，因此记录描述的是
    # 笔记本已不再采用的路径，而下一次运行会登记一条不可见记录。共有 5 个笔记本调用此函数；前两个完成迁移后，也不要删除它。

    # `case_studies/config/dml/` 仅有一个文件时，预设名称在此处是字面值。否则，声明其他预设的案例研究会记录一个命名了未实际运行配置的
    # spec，导致任何调用方都无法按名称选择该运行。默认值使所有仍使用共享预设的案例研究保持身份不变。
    spec = build_training_spec(
        "causal_dml",
        config_name,
        label,
        n_folds=n_folds,
        causal_params=causal_params,
    )
    causal_hash = training_hash_from_spec(spec)

    # 未知 p 值应保留为 NULL，而不是静默转换成 1.0。HAC p 值若下溢为恰好 0.0，表示结果高度显著；使用 ``or 1.0`` 会颠倒其含义。
    p_value_hac = results.get("p_value_hac")
    refutation_p = ref.get("empirical_p")
    refutation_n = ref.get("n_successful")

    _register_causal_run(
        case_study_id,
        causal_hash,
        label=label,
        treatment=treatment_col,
        confounders_json=json.dumps(confounder_cols or []),
        embargo=embargo,
        n_folds=n_folds,
        n_obs=int(dml_result.get("n_obs", 0)),
        dml_effect=float(dml_result.get("theta", 0.0)),
        dml_se_hac=float(dml_result.get("se_hac", 0.0)),
        covariance_type=(
            str(dml_result["covariance_type"]) if "covariance_type" in dml_result else None
        ),
        p_value_hac=float(p_value_hac) if p_value_hac is not None else None,
        naive_effect=float(results.get("naive_effect", 0.0)),
        confounding_bias_pct=float(results.get("confounding_bias_pct", 0.0)),
        refutation_p=float(refutation_p) if refutation_p is not None else None,
        refutation_n_successful=int(refutation_n) if refutation_n is not None else None,
        refutation_placebo_json=_placebo_draws_json(ref),
        refutation_placebo_t_json=_placebo_t_stats_json(ref),
        refutation_frozen_fraction=_frozen_fraction(ref),
        spec_json=canonical_json(spec),
        notebook=notebook,
        started_at=started_at or results.get("started_at"),
        elapsed_s=elapsed_s if elapsed_s is not None else results.get("elapsed_s"),
        # 本次运行要退役的因果身份。重新拟合会为同一标签生成第二个标准身份，而 `CausalResult.one` 对一个标签只会解析出一个身份，
        # 因此应在此显式声明替代链，而不是根据 `created_at` 猜测。笔记本会传入自己的 SUPERSEDES_CAUSAL 参数。
        supersedes_hash=supersedes_hash,
        case_dir=case_dir,
    )

    p_hac_display = f"{float(p_value_hac):.4f}" if p_value_hac is not None else "n/a"
    print(f"  -> registered causal_dml (causal_hash={causal_hash}, p_hac={p_hac_display})")
    return causal_hash
