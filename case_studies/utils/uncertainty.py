"""回测表现不确定性：分块 bootstrap、HAC 标准误、PSR/DSR 与配对比较。

本模块处理保存在 ``run_log/backtest/{hash}/daily_returns.parquet`` 中的日频 OOS
策略收益序列。序列级置信区间使用 stationary block bootstrap 计算；Sharpe 标准误
采用 López de Prado（2025）的闭式公式，并校正自相关、偏度和峰度；平均收益标准误
采用 Newey-West HAC。K 个变体之间的选择偏差使用库函数
:func:`deflated_sharpe_ratio`。challenger 与 baseline 的不确定性则对日收益差值执行
配对 stationary block bootstrap。

所有 bootstrap 共用同一个随机种子，保证相同调用可复现。默认
``n_boot=2000``；大规模 sweep 时可按需要调低。

块长策略
--------
``resolve_block_length(case_study, label, returns)`` 按以下顺序选择块长：

1. 若存在，使用规范配置 ``setup.yaml.labels.{label}.rebalance_step``。
2. 否则回退到 :func:`ml4t.diagnostic.evaluation.stats._optimal_block_size`。
3. 下限设为标签的远期收益期限，例如 ``ret_5d`` 至少为 5；
   ``ret_to_expiry`` 的期限可变，因此下限仍为 1。

Baseline registry
-----------------
:data:`STAGE_BASELINE` 声明各回测阶段的自然 baseline，供第 20 章配对 bootstrap
汇总使用：

- ``signal``：等权 benchmark，各案例单独登记
- ``allocation``：同一 (label, family) 的 ``signal`` leader
- ``cost_sensitivity``：不含成本的 ``signal`` leader
- ``risk_overlay``：含成本但不含 risk overlay 的 ``cost_sensitivity`` leader

signal 阶段的逐案例 baseline 保存在 :data:`SIGNAL_BASELINE_BY_CASE_STUDY`。
若 registry 中的等权 benchmark 名称不是默认值，需要在此补充映射。
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def periods_per_year_from_setup(case_study: str) -> int:
    """从案例 setup.yaml 解析每年期数。

    读取 ``case_studies/{case_study}/config/setup.yaml`` 中的
    ``evaluation.periods_per_year``。该值表示回测器实际写入的
    **daily_returns** 网格所采用的年化约定：类似 NYSE、每周 5 个交易日的市场
    为 252；每周 7 天的加密市场为 365；真正月频的 us_firm 为 12。它不是交易
    cadence 或再平衡频率。

    案例没有 setup.yaml 时抛出 FileNotFoundError；未声明
    `evaluation.periods_per_year` 时抛出 KeyError。二者都属于应在上游修复的
    编程错误，调用方不应静默吞掉。
    """
    import yaml

    from utils.paths import get_case_study_dir

    setup_path = get_case_study_dir(case_study) / "config" / "setup.yaml"
    with setup_path.open() as f:
        setup = yaml.safe_load(f)
    evaluation = setup.get("evaluation", {}) if isinstance(setup, dict) else {}
    if "periods_per_year" not in evaluation:
        raise KeyError(
            f"{setup_path} is missing evaluation.periods_per_year; add it "
            "(252 for daily 5d/wk markets, 365 for 7d/wk crypto, 12 for "
            "genuinely monthly us_firm)."
        )
    return int(evaluation["periods_per_year"])


# ---------------------------------------------------------------------------
# 块长解析
# ---------------------------------------------------------------------------


_LABEL_HORIZON_RE = re.compile(r"(\d+)\s*d\b")


def _label_horizon_floor(label: str | None) -> int:
    """尽量从标签名称推断期限天数；无法识别时返回 1。"""
    if not label:
        return 1
    match = _LABEL_HORIZON_RE.search(label)
    if match:
        return max(int(match.group(1)), 1)
    return 1


def resolve_block_length(
    case_study: str | None,
    label: str | None,
    returns: np.ndarray,
    *,
    explicit: int | None = None,
) -> int:
    """按 rebalance_step、最优块长、标签期限下限的顺序解析块长。"""
    if explicit is not None and explicit > 0:
        return int(explicit)

    rebalance_step: int | None = None
    if case_study and label:
        try:
            from case_studies.utils.backtest_loaders import get_rebalance_step

            rebalance_step = int(get_rebalance_step(case_study, label))
        except Exception:
            rebalance_step = None

    floor = _label_horizon_floor(label)

    if rebalance_step and rebalance_step > 0:
        return max(rebalance_step, floor)

    from ml4t.diagnostic.evaluation.stats import _optimal_block_size

    optimal = int(round(float(_optimal_block_size(returns))))
    return max(optimal, floor, 1)


# ---------------------------------------------------------------------------
# Baseline registry（第 20 章配对 bootstrap 汇总）
# ---------------------------------------------------------------------------


STAGE_BASELINE: dict[str, str] = {
    "signal": "equal_weight",
    "allocation": "signal_leader",
    "cost_sensitivity": "signal_leader",
    "risk_overlay": "cost_sensitivity_leader",
}


SIGNAL_BASELINE_BY_CASE_STUDY: dict[str, str] = {
    "etfs": "equal_weight",
    "nasdaq100_microstructure": "equal_weight",
    "sp500_equity_option_analytics": "equal_weight",
    "sp500_options": "equal_weight",
    "us_firm_characteristics": "equal_weight",
    "us_equities_panel": "equal_weight",
    "fx_pairs": "equal_weight",
    "crypto_perps_funding": "equal_weight",
    "cme_futures": "equal_weight",
}


# ---------------------------------------------------------------------------
# 序列级不确定性
# ---------------------------------------------------------------------------


@dataclass
class _Stats:
    sharpe: float
    sortino: float
    ann_return: float
    volatility: float
    max_drawdown: float
    calmar: float


def _sample_stats(returns: np.ndarray, periods_per_year: int) -> _Stats:
    """计算收益序列的点估计统计量。"""
    if len(returns) < 2:
        return _Stats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    sharpe = (mu / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0
    downside = returns[returns < 0]
    if len(downside) > 1:
        dsd = float(np.sqrt(np.mean(downside**2)))
        sortino = (mu / dsd * np.sqrt(periods_per_year)) if dsd > 0 else 0.0
    else:
        sortino = 0.0
    cum = np.cumprod(1.0 + returns)
    total_return = float(cum[-1] - 1.0)
    n_years = len(returns) / periods_per_year
    # 处理累计收益为负的边界情况：若策略亏损超过 100%，即累计增长值 <= 0，
    # 几何均值会成为复数。此时报告 `ann_return = -1`，表示本金完全损失
    base = 1.0 + total_return
    if n_years <= 0:
        ann_return = 0.0
    elif base <= 0.0:
        ann_return = -1.0
    else:
        ann_return = float(base ** (1.0 / n_years) - 1.0)
    vol = sd * np.sqrt(periods_per_year)
    running_max = np.maximum.accumulate(cum)
    # 避免除以零或使用负的 running_max，后者可能出现在破产后的路径中
    safe_max = np.where(running_max > 0, running_max, np.nan)
    dd = (cum - running_max) / safe_max
    max_dd_raw = float(np.nanmin(dd)) if np.any(np.isfinite(dd)) else 0.0
    max_dd = max_dd_raw if np.isfinite(max_dd_raw) else 0.0
    calmar = (ann_return / abs(max_dd)) if max_dd < 0 else 0.0
    return _Stats(sharpe, sortino, ann_return, vol, max_dd, calmar)


def _newey_west_mean_se(returns: np.ndarray, lag: int) -> float:
    """计算样本均值的 Newey-West HAC 标准误。"""
    n = len(returns)
    if n < 3:
        return float("nan")
    r = returns - np.mean(returns)
    gamma0 = float(np.dot(r, r) / n)
    s = gamma0
    for h in range(1, min(lag, n - 1) + 1):
        gamma_h = float(np.dot(r[:-h], r[h:]) / n)
        w = 1.0 - h / (lag + 1.0)
        s += 2.0 * w * gamma_h
    s = max(s, 0.0)
    return float(np.sqrt(s / n))


def _sharpe_se_lo(returns: np.ndarray, periods_per_year: int) -> float:
    """计算校正自相关、偏度和峰度的 LdP-2025 Sharpe 标准误。"""
    from ml4t.diagnostic.evaluation.stats import compute_sharpe_variance

    n = len(returns)
    if n < 4:
        return float("nan")
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    if sd == 0:
        return float("nan")
    sr = mu / sd  # 原始频率
    centered = returns - mu
    m2 = float(np.mean(centered**2))
    if m2 == 0:
        return float("nan")
    skew = float(np.mean(centered**3) / m2**1.5)
    kurt = float(np.mean(centered**4) / m2**2)  # Pearson 约定，正态分布为 3
    rho = float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
    if not np.isfinite(rho) or abs(rho) >= 0.999:
        rho = 0.0
    var = compute_sharpe_variance(
        sharpe=sr,
        n_samples=n,
        skewness=skew,
        kurtosis=kurt,
        autocorrelation=rho,
        n_trials=1,
    )
    if var <= 0 or not np.isfinite(var):
        return float("nan")
    se_native = float(np.sqrt(var))
    return se_native * np.sqrt(periods_per_year)


def _stationary_bootstrap_metrics(
    returns: np.ndarray,
    *,
    periods_per_year: int,
    block_length: int,
    n_boot: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """执行 stationary bootstrap，并返回各重采样指标数组。"""
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    rng = np.random.default_rng(seed)
    sharpes = np.empty(n_boot)
    sortinos = np.empty(n_boot)
    ann_rets = np.empty(n_boot)
    vols = np.empty(n_boot)
    max_dds = np.empty(n_boot)
    calmars = np.empty(n_boot)

    np_state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    try:
        for i in range(n_boot):
            idx = _stationary_bootstrap_indices(len(returns), float(block_length))
            sample = returns[idx]
            stats = _sample_stats(sample, periods_per_year)
            sharpes[i] = stats.sharpe
            sortinos[i] = stats.sortino
            ann_rets[i] = stats.ann_return
            vols[i] = stats.volatility
            max_dds[i] = stats.max_drawdown
            calmars[i] = stats.calmar
    finally:
        np.random.set_state(np_state)

    return {
        "sharpe": sharpes,
        "sortino": sortinos,
        "ann_return": ann_rets,
        "volatility": vols,
        "max_drawdown": max_dds,
        "calmar": calmars,
    }


def _percentile_ci(arr: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return (
        float(np.percentile(arr, 100 * alpha / 2)),
        float(np.percentile(arr, 100 * (1 - alpha / 2))),
    )


def compute_backtest_uncertainty(
    daily_returns: np.ndarray | pl.Series | pl.DataFrame,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """计算单次回测的序列级不确定性。

    返回可 upsert 到 ``backtest_metrics`` 的扁平字典：

    - ``sharpe_se_lo``：Lo / LdP-2025 闭式标准误
    - ``sharpe_ci95_lo`` / ``_hi``：block-bootstrap 百分位置信区间
    - ``sortino_ci95_lo`` / ``_hi``
    - ``ann_return_hac_se``：平均收益的年化 Newey-West HAC 标准误
    - ``ann_return_ci95_lo`` / ``_hi``
    - ``max_dd_ci95_lo`` / ``_hi``
    - ``calmar_ci95_lo`` / ``_hi``
    - ``psr_pvalue``：PSR 下的 1 - P(true SR > 0)
    - ``bootstrap_block_length``
    - ``bootstrap_n``
    """
    arr = _coerce_returns(daily_returns)
    if arr.size < 4:
        return {}

    block = resolve_block_length(case_study, label, arr, explicit=block_length)
    boot = _stationary_bootstrap_metrics(
        arr,
        periods_per_year=periods_per_year,
        block_length=block,
        n_boot=n_boot,
        seed=seed,
    )

    point = _sample_stats(arr, periods_per_year)
    sharpe_se = _sharpe_se_lo(arr, periods_per_year)

    # NW lag 至少等于 bootstrap 块长，后者约等于 rebalance step
    nw_lag = max(block - 1, int(np.floor(4 * (len(arr) / 100) ** (2 / 9))))
    mean_se_native = _newey_west_mean_se(arr, lag=nw_lag)
    ann_return_hac_se = (
        mean_se_native * periods_per_year if np.isfinite(mean_se_native) else float("nan")
    )

    # PSR
    psr_pvalue = float("nan")
    try:
        from ml4t.diagnostic.evaluation.stats import deflated_sharpe_ratio

        psr = deflated_sharpe_ratio(arr, periods_per_year=periods_per_year)
        psr_pvalue = float(psr.p_value)
    except Exception:
        psr_pvalue = float("nan")

    sh_lo, sh_hi = _percentile_ci(boot["sharpe"])
    so_lo, so_hi = _percentile_ci(boot["sortino"])
    ar_lo, ar_hi = _percentile_ci(boot["ann_return"])
    md_lo, md_hi = _percentile_ci(boot["max_drawdown"])
    cl_lo, cl_hi = _percentile_ci(boot["calmar"])

    return {
        "sharpe_se_lo": _to_float(sharpe_se),
        "sharpe_ci95_lo": _to_float(sh_lo),
        "sharpe_ci95_hi": _to_float(sh_hi),
        "sortino_ci95_lo": _to_float(so_lo),
        "sortino_ci95_hi": _to_float(so_hi),
        "ann_return_hac_se": _to_float(ann_return_hac_se),
        "ann_return_ci95_lo": _to_float(ar_lo),
        "ann_return_ci95_hi": _to_float(ar_hi),
        "max_dd_ci95_lo": _to_float(md_lo),
        "max_dd_ci95_hi": _to_float(md_hi),
        "calmar_ci95_lo": _to_float(cl_lo),
        "calmar_ci95_hi": _to_float(cl_hi),
        "psr_pvalue": _to_float(psr_pvalue),
        "bootstrap_block_length": float(block),
        "bootstrap_n": float(n_boot),
    }


# ---------------------------------------------------------------------------
# 配对不确定性：challenger 与 baseline
# ---------------------------------------------------------------------------


def compute_paired_uncertainty(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """对日收益差值执行配对 stationary bootstrap。

    两个输入必须长度相同并按日期对齐。返回可 upsert 到
    ``backtest_paired_metrics`` 的扁平字典。
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c = _coerce_returns(challenger)
    b = _coerce_returns(baseline)
    # 调用约定：输入必须预先通过 inner join 按时间戳对齐。若分别删除前导零后两数组
    # 长度不同，截断头部或尾部会造成错位，即 challenger 与 baseline 的位置 i
    # 对应不同原始时间戳。这里拒绝继续处理，不会对错位数据静默执行 bootstrap；
    # 若调用方绕过 _joint_coerce，必须自行预对齐
    if c.size != b.size:
        return {}
    if c.size < 4:
        return {}

    diff = c - b
    block = resolve_block_length(case_study, label, diff, explicit=block_length)

    point_c = _sample_stats(c, periods_per_year)
    point_b = _sample_stats(b, periods_per_year)
    sharpe_diff = point_c.sharpe - point_b.sharpe
    ret_diff = point_c.ann_return - point_b.ann_return
    max_dd_diff = point_c.max_drawdown - point_b.max_drawdown

    # 在差值序列上计算 information ratio；标准差必须高于现实下限 1bp/日，
    # 接近常数的退化差值不具备信息含量
    sd_diff = float(np.std(diff, ddof=1))
    info_ratio = (
        float(np.mean(diff) / sd_diff * np.sqrt(periods_per_year))
        if sd_diff > 1e-6
        else float("nan")
    )

    # 配对 bootstrap：两个序列使用同一组索引
    rng = np.random.default_rng(seed)
    sharpe_diffs = np.empty(n_boot)
    ret_diffs = np.empty(n_boot)
    max_dd_diffs = np.empty(n_boot)
    irs = np.empty(n_boot)
    wins = 0

    np_state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    try:
        for i in range(n_boot):
            idx = _stationary_bootstrap_indices(c.size, float(block))
            cs = _sample_stats(c[idx], periods_per_year)
            bs = _sample_stats(b[idx], periods_per_year)
            sharpe_diffs[i] = cs.sharpe - bs.sharpe
            ret_diffs[i] = cs.ann_return - bs.ann_return
            max_dd_diffs[i] = cs.max_drawdown - bs.max_drawdown
            d = c[idx] - b[idx]
            sd = float(np.std(d, ddof=1))
            irs[i] = (
                float(np.mean(d) / sd * np.sqrt(periods_per_year)) if sd > 1e-6 else float("nan")
            )
            if cs.sharpe > bs.sharpe:
                wins += 1
    finally:
        np.random.set_state(np_state)

    sd_lo, sd_hi = _percentile_ci(sharpe_diffs)
    rd_lo, rd_hi = _percentile_ci(ret_diffs)
    mdd_lo, mdd_hi = _percentile_ci(max_dd_diffs)
    ir_lo, ir_hi = _percentile_ci(irs)

    # 计算 sharpe_diff != 0 的双侧 bootstrap p-value，并以 bootstrap 均值为中心
    centered = sharpe_diffs - np.mean(sharpe_diffs)
    p_value = float(np.mean(np.abs(centered) >= abs(sharpe_diff)))

    return {
        "sharpe_diff": _to_float(sharpe_diff),
        "sharpe_diff_ci95_lo": _to_float(sd_lo),
        "sharpe_diff_ci95_hi": _to_float(sd_hi),
        "ret_diff": _to_float(ret_diff),
        "ret_diff_ci95_lo": _to_float(rd_lo),
        "ret_diff_ci95_hi": _to_float(rd_hi),
        "max_dd_diff": _to_float(max_dd_diff),
        "max_dd_diff_ci95_lo": _to_float(mdd_lo),
        "max_dd_diff_ci95_hi": _to_float(mdd_hi),
        "info_ratio": _to_float(info_ratio),
        "info_ratio_ci95_lo": _to_float(ir_lo),
        "info_ratio_ci95_hi": _to_float(ir_hi),
        "prob_challenger_wins": float(wins) / float(n_boot),
        "p_value": p_value,
        "bootstrap_block_length": float(block),
        "bootstrap_n": float(n_boot),
    }


def compute_independent_diff_uncertainty(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    periods_per_year: int = 252,
    block_length: int | None = None,
    case_study: str | None = None,
    label: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """为两个不重叠的收益序列计算独立 bootstrap 差值置信区间。

    适用于 challenger 与 baseline 来自不重叠窗口的情况，例如同一 lineage 的
    holdout 与 validation。分别在各自完整窗口内对两个序列执行 bootstrap，
    再用独立抽样结果构造差值分布。

    返回字典与 :func:`compute_paired_uncertainty` 形状相同，使 registry 调用方
    可以互换。``info_ratio`` 列为 NaN，因为窗口不重叠时不存在可用于计算比率的
    差值 *序列*。两个 bootstrap 都根据 ``(case_study, label)`` 解析块长。
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c = _coerce_returns(challenger)
    b = _coerce_returns(baseline)
    if c.size < 4 or b.size < 4:
        return {}

    # 分别解析两侧块长。不重叠窗口可能具有不同的自相关结构、波动率状态或样本量，
    # 只针对一侧调整的块长会低估或高估另一侧的 bootstrap 方差
    block_c = resolve_block_length(case_study, label, c, explicit=block_length)
    block_b = resolve_block_length(case_study, label, b, explicit=block_length)

    point_c = _sample_stats(c, periods_per_year)
    point_b = _sample_stats(b, periods_per_year)
    sharpe_diff = point_c.sharpe - point_b.sharpe
    ret_diff = point_c.ann_return - point_b.ann_return
    max_dd_diff = point_c.max_drawdown - point_b.max_drawdown

    rng = np.random.default_rng(seed)
    sharpes_c = np.empty(n_boot)
    sharpes_b = np.empty(n_boot)
    rets_c = np.empty(n_boot)
    rets_b = np.empty(n_boot)
    mdds_c = np.empty(n_boot)
    mdds_b = np.empty(n_boot)

    np_state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    try:
        for i in range(n_boot):
            idx_c = _stationary_bootstrap_indices(c.size, float(block_c))
            idx_b = _stationary_bootstrap_indices(b.size, float(block_b))
            cs = _sample_stats(c[idx_c], periods_per_year)
            bs = _sample_stats(b[idx_b], periods_per_year)
            sharpes_c[i] = cs.sharpe
            sharpes_b[i] = bs.sharpe
            rets_c[i] = cs.ann_return
            rets_b[i] = bs.ann_return
            mdds_c[i] = cs.max_drawdown
            mdds_b[i] = bs.max_drawdown
    finally:
        np.random.set_state(np_state)

    sharpe_diffs = sharpes_c - sharpes_b
    ret_diffs = rets_c - rets_b
    max_dd_diffs = mdds_c - mdds_b
    wins = float(np.sum(sharpes_c > sharpes_b))

    sd_lo, sd_hi = _percentile_ci(sharpe_diffs)
    rd_lo, rd_hi = _percentile_ci(ret_diffs)
    mdd_lo, mdd_hi = _percentile_ci(max_dd_diffs)

    centered = sharpe_diffs - np.mean(sharpe_diffs)
    p_value = float(np.mean(np.abs(centered) >= abs(sharpe_diff)))

    return {
        "sharpe_diff": _to_float(sharpe_diff),
        "sharpe_diff_ci95_lo": _to_float(sd_lo),
        "sharpe_diff_ci95_hi": _to_float(sd_hi),
        "ret_diff": _to_float(ret_diff),
        "ret_diff_ci95_lo": _to_float(rd_lo),
        "ret_diff_ci95_hi": _to_float(rd_hi),
        "max_dd_diff": _to_float(max_dd_diff),
        "max_dd_diff_ci95_lo": _to_float(mdd_lo),
        "max_dd_diff_ci95_hi": _to_float(mdd_hi),
        "info_ratio": float("nan"),
        "info_ratio_ci95_lo": float("nan"),
        "info_ratio_ci95_hi": float("nan"),
        "prob_challenger_wins": wins / float(n_boot),
        "p_value": p_value,
        # Schema 中该列只能存一个值，因此报告较大块长，使自相关处理更保守
        # n_c / n_b 提供两侧转换后的实际样本量，供调用方在不重叠路径上获得
        # 等价于准确 "n_overlap" 的信息
        "bootstrap_block_length": float(max(block_c, block_b)),
        "bootstrap_block_length_c": float(block_c),
        "bootstrap_block_length_b": float(block_b),
        "bootstrap_n": float(n_boot),
        "n_c": float(c.size),
        "n_b": float(b.size),
    }


# ---------------------------------------------------------------------------
# K 个变体的选择偏差校正（DSR + reality check + PBO + MinTRL）
# ---------------------------------------------------------------------------


def compute_selection_adjustment(
    returns_by_variant: dict[str, np.ndarray | pl.Series],
    *,
    periods_per_year: int = 252,
) -> dict[str, Any]:
    """校正 K 个候选策略之间的选择偏差，仅使用 **raw-K**。

    .. deprecated::
        该函数使用原始试验数返回
        ``dsr / dsr_pvalue / expected_max_sharpe / min_trl_periods``，不做
        Marchenko-Pastur 或 effective-rank 相关性校正。变体存在相关性时，这会
        高估试验数。推荐改用 :func:`compute_cohort_metrics`，该函数同时提供
        raw / MP / ER DSR 与 RAS，并持久化到 ``cohort_metrics`` 表。读取方应读取
        ``cohort_metrics``，例如通过
        :func:`case_studies.utils.notebook_render.selection_adjusted_leader_table`
        或 :meth:`BacktestExplorer.deflated_sharpe`，不要使用本函数重新计算。

    汇总以下指标：

    - K 个变体中最佳 leader 的 **DSR**，即对选择偏差做 Sharpe 折减
    - 零假设下的 **Expected max Sharpe**
    - **MinTRL**：leader 在 α=0.05 下达到显著性所需的期数
    - **White's reality check**：相对最佳 benchmark 的 bootstrap p-value
    - **PBO**：跨 fold 的 Probability of Backtest Overfitting。调用方必须通过
      ``returns_by_variant`` 传入逐变体、逐 fold 收益，键格式为
      ``"{variant}__fold{i}"``；没有 fold 级键时跳过
    """
    from ml4t.diagnostic.evaluation.stats import (
        compute_min_trl,
        deflated_sharpe_ratio,
    )

    # 准备序列
    arrays = {}
    for name, ret in returns_by_variant.items():
        a = _coerce_returns(ret)
        if a.size >= 4 and float(np.std(a, ddof=1)) > 1e-10:
            arrays[name] = a
    if not arrays:
        return {}

    names = list(arrays.keys())
    arr_list = [arrays[n] for n in names]
    sharpes = {n: _sample_stats(arrays[n], periods_per_year).sharpe for n in names}
    leader = max(sharpes, key=sharpes.get)

    out: dict[str, Any] = {
        "leader": leader,
        "leader_sharpe": float(sharpes[leader]),
        "k_variants": float(len(arr_list)),
    }

    # DSR
    try:
        dsr = deflated_sharpe_ratio(arr_list, periods_per_year=periods_per_year)
        out["dsr"] = float(dsr.deflated_sharpe)
        out["dsr_pvalue"] = float(dsr.p_value)
        out["expected_max_sharpe"] = float(dsr.expected_max_sharpe)
        out["min_trl_periods"] = float(dsr.min_trl)
        out["dsr_significant"] = bool(dsr.is_significant)
    except Exception:
        pass

    # 单独计算 leader 相对 SR=0 benchmark 的 MinTRL
    try:
        leader_arr = arrays[leader]
        mtrl = compute_min_trl(
            leader_arr,
            periods_per_year=periods_per_year,
        )
        out["leader_min_trl"] = float(mtrl.min_trl)
    except Exception:
        pass

    return out


def compute_reality_check(
    challenger_returns: dict[str, np.ndarray | pl.Series],
    benchmark_returns: np.ndarray | pl.Series,
    *,
    block_size: int | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """White's reality check：K 个 challenger 中是否有任一优于 benchmark。

    返回 ``{p_value, test_statistic, best_strategy, k_strategies}``。
    """
    from ml4t.diagnostic.evaluation.stats import whites_reality_check

    bench = _coerce_returns(benchmark_returns)
    names = list(challenger_returns.keys())
    arrs: list[np.ndarray] = []
    keep_names: list[str] = []
    for n in names:
        a = _coerce_returns(challenger_returns[n])
        if a.size == bench.size and float(np.std(a, ddof=1)) > 1e-10:
            arrs.append(a)
            keep_names.append(n)
    if not arrs:
        return {}
    strategies = np.column_stack(arrs)
    rc = whites_reality_check(
        returns_benchmark=bench,
        returns_strategies=strategies,
        bootstrap_samples=n_bootstrap,
        block_size=block_size,
        random_state=seed,
    )
    best_idx = int(np.argmax(np.mean(strategies - bench.reshape(-1, 1), axis=0)))
    return {
        "reality_check_pvalue": float(rc.get("p_value", float("nan"))),
        "reality_check_statistic": float(rc.get("test_statistic", float("nan"))),
        "reality_check_best": keep_names[best_idx],
        "k_strategies": float(len(keep_names)),
    }


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _coerce_returns(x: np.ndarray | pl.Series | pl.DataFrame) -> np.ndarray:
    if isinstance(x, pl.DataFrame):
        for col in ("daily_return", "ret", "return", "value"):
            if col in x.columns:
                arr = x[col].to_numpy()
                break
        else:
            arr = x[x.columns[-1]].to_numpy()
    elif isinstance(x, pl.Series):
        arr = x.to_numpy()
    else:
        arr = np.asarray(x).flatten()
    arr = arr.astype(np.float64, copy=False)
    arr = arr[np.isfinite(arr)]
    # Engine 模式 parquet 往往包含首个信号出现前各 bar 对应的前导零行。若将这些行
    # 纳入计算，会低估方差、高估有效样本量，从而扭曲不确定性估计
    if arr.size > 0:
        nonzero = np.flatnonzero(arr != 0.0)
        if nonzero.size > 0:
            arr = arr[nonzero[0] :]
    return arr


def _to_float(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(f):
        return float("nan")
    return f


def load_daily_returns(case_study: str, backtest_hash: str) -> np.ndarray | None:
    """加载指定 backtest hash 的持久化日收益；文件缺失时返回 None。"""
    from utils.paths import get_case_study_dir

    path = (
        get_case_study_dir(case_study)
        / "run_log"
        / "backtest"
        / backtest_hash
        / "daily_returns.parquet"
    )
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    return _coerce_returns(df)


def load_daily_returns_with_timestamp(case_study: str, backtest_hash: str) -> pl.DataFrame | None:
    """以 (timestamp, ret) DataFrame 加载持久化日收益。

    将 ``correlation_method`` 传给
    :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` 的 cohort
    选择统计要求各变体组成等长 N×K 矩阵。本函数保留时间戳，使调用方能在堆叠前
    按时间戳做 inner join。

    parquet 缺失时返回 ``None``。与 :func:`load_daily_returns` 不同，此处不删除
    前导零行；删除操作在跨变体对齐后执行，否则不同变体会落在不同窗口。
    """
    from utils.paths import get_case_study_dir

    path = (
        get_case_study_dir(case_study)
        / "run_log"
        / "backtest"
        / backtest_hash
        / "daily_returns.parquet"
    )
    if not path.exists():
        return None
    df = pl.read_parquet(path)
    ret_col = next(
        (c for c in ("daily_return", "ret", "return", "value") if c in df.columns),
        df.columns[-1],
    )
    if "timestamp" not in df.columns:
        return None
    return df.select(
        pl.col("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    ).drop_nulls()


def _align_variants_on_timestamp(
    returns_by_hash: dict[str, pl.DataFrame],
) -> tuple[np.ndarray, list[str]] | None:
    """按时间戳 inner join 各 hash 的收益 DataFrame，返回 (T×K 矩阵, hashes)。

    对齐后观测过少的变体会被删除。若剩余变体少于 2 个，或时间戳少于 4 个，
    则返回 ``None``。

    不同阶段和案例写出的 daily-returns parquet 在时间戳类型上并不一致：月度再平衡
    聚合使用 ``Date``，部分 engine 路径使用 ``Datetime[ms]``，其他路径使用
    ``Datetime[μs]``。polars 不允许跨类型 inner join，因此连接前将所有 DataFrame
    统一为 ``Datetime[μs]``。同时去除时区，因为这些值表示日历日再平衡标记，
    不是精确时点；连接只做键匹配。
    """
    frames: dict[str, pl.DataFrame] = {}
    for name, frame in returns_by_hash.items():
        if frame is None or frame.is_empty():
            continue
        if "timestamp" not in frame.columns or "ret" not in frame.columns:
            continue
        ts_dtype = frame.schema["timestamp"]
        ts_expr = pl.col("timestamp")
        if ts_dtype == pl.Date:
            ts_expr = ts_expr.cast(pl.Datetime("us"))
        elif isinstance(ts_dtype, pl.Datetime):
            if getattr(ts_dtype, "time_zone", None) is not None:
                ts_expr = ts_expr.dt.replace_time_zone(None)
            if getattr(ts_dtype, "time_unit", "us") != "us":
                ts_expr = ts_expr.cast(pl.Datetime("us"))
        frames[name] = frame.select(
            ts_expr.alias("timestamp"),
            pl.col("ret").cast(pl.Float64).alias(name),
        )
    if len(frames) < 2:
        return None
    names = list(frames.keys())
    joined = frames[names[0]]
    for name in names[1:]:
        joined = joined.join(frames[name], on="timestamp", how="inner")
    if joined.height < 4:
        return None
    matrix = joined.select(names).to_numpy().astype(np.float64, copy=False)
    finite_rows = np.isfinite(matrix).all(axis=1)
    matrix = matrix[finite_rows]
    if matrix.shape[0] < 4:
        return None
    return matrix, names


def compute_cohort_metrics(
    returns_by_hash: dict[str, pl.DataFrame],
    *,
    periods_per_year: float,
    baseline_returns: pl.DataFrame | np.ndarray | None = None,
    fold_returns_by_hash: dict[str, np.ndarray] | None = None,
    rademacher_n_simulations: int = 2000,
    rademacher_seed: int = 0,
) -> dict[str, Any]:
    """为一组变体计算完整的 cohort 选择偏差指标。

    返回与 ``cohort_metrics`` 表 schema 一致的扁平字典，不含由调用方添加的身份列
    ``cohort_type / stage / label / family``。对齐失败或剩余变体过少时返回空字典。

    结果中的 ``leader_hash`` 必须是 ``returns_by_hash`` 的某个字典键。约定要求这些键
    就是下游统一作为自然标识符使用的 ``backtest_runs.backtest_hash`` 字符串。
    ``cohort_metrics`` 表包含外键
    ``leader_hash REFERENCES backtest_runs(backtest_hash) NOT NULL``，因此若传入
    非 hash 字典键，例如合成变体名称或模型族标签，插入时会触发外键约束错误。
    调用方应使用 ``load_daily_returns_with_timestamp(case_study, hash)`` 构造字典，
    并以 backtest hash 为键，不要使用模型族或方法名称。

    估计量
    ------
    - 通过 :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio`
      计算不做相关性校正的 Raw-K DSR。
    - MP-K DSR (``correlation_method="marchenko_pastur"``).
    - ER-K DSR (``correlation_method="effective_rank"``).
    - Rademacher Adjusted Sharpe（RAS），即 leader Sharpe 的下界。
    - 相对 ``baseline_returns`` 的 White's Reality Check，可选。
    - 基于 ``fold_returns_by_hash`` 的 Probability of Backtest Overfitting
      （CSCV），可选。逐 fold Sharpe 矩阵会划分为全部 C(S, S/2) 个 IS/OOS
      半 fold 组合，再由库函数 :func:`compute_pbo` 处理 IS/OOS 平均 Sharpe 矩阵。

    参数
    ----
    returns_by_hash
        ``backtest_hash → pl.DataFrame[timestamp, ret]`` 映射，应使用
        :func:`load_daily_returns_with_timestamp`。字典键必须是已登记的
        ``backtest_runs.backtest_hash``，详见上方约定。
    periods_per_year
        年化期数，使用 :func:`periods_per_year_from_setup` 获取。
    baseline_returns
        若提供，则作为 Reality Check benchmark。格式应与变体 DataFrame 相同，
        或为已经对齐到变体交集的 numpy 收益数组。
    fold_returns_by_hash
        ``backtest_hash → 逐 fold Sharpe ratio（一维）`` 映射。所有变体必须具有
        相同 fold 数量。未提供时跳过。
    """
    from ml4t.diagnostic.evaluation.stats import (
        compute_min_trl,
        deflated_sharpe_ratio,
        effective_number_of_trials,
        rademacher_complexity,
        ras_sharpe_adjustment,
    )

    aligned = _align_variants_on_timestamp(returns_by_hash)
    if aligned is None:
        return {}
    matrix, names = aligned
    n_periods, k_variants = matrix.shape
    if k_variants < 2:
        return {}

    sharpes = _sharpe_per_column(matrix, periods_per_year)
    if np.all(np.isnan(sharpes)):
        return {}
    leader_idx = int(np.nanargmax(sharpes))
    leader_hash = names[leader_idx]
    leader_arr = matrix[:, leader_idx]

    out: dict[str, Any] = {
        "leader_hash": leader_hash,
        "k_variants": int(k_variants),
        "periods_per_year": float(periods_per_year),
        "leader_sharpe": float(sharpes[leader_idx]),
    }

    # 仅捕获各估计量明确列出的异常，并通过 warning 暴露。库 API 回归或输入形状
    # 退化时会输出一行提示，而不是在 registry 中静默写入 NULL
    _ESTIMATOR_ERRORS = (ValueError, TypeError, np.linalg.LinAlgError, ZeroDivisionError)

    # Leader 的 Sortino 与 MinTRL
    try:
        out["leader_sortino"] = float(_sortino(leader_arr, periods_per_year))
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"leader_sortino failed for {leader_hash}: {exc}", stacklevel=2)
        out["leader_sortino"] = None
    try:
        mtrl = compute_min_trl(leader_arr, periods_per_year=periods_per_year)
        out["leader_min_trl"] = float(mtrl.min_trl)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"leader_min_trl failed for {leader_hash}: {exc}", stacklevel=2)
        out["leader_min_trl"] = None

    # 有效试验数：MP 与 ER
    try:
        et_mp = effective_number_of_trials(matrix, method="marchenko_pastur")
        out["n_trials_effective_mp"] = float(et_mp.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_mp failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_mp"] = None
    try:
        et_er = effective_number_of_trials(matrix, method="effective_rank")
        out["n_trials_effective_er"] = float(et_er.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_er failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_er"] = None

    # DSR：raw、MP、ER；分别调用，库会按各方法正确处理 K
    arr_list = [matrix[:, i] for i in range(k_variants)]
    for suffix, kwargs in (
        ("raw", {}),
        ("mp", {"correlation_method": "marchenko_pastur"}),
        ("er", {"correlation_method": "effective_rank"}),
    ):
        try:
            if "correlation_method" in kwargs:
                dsr = deflated_sharpe_ratio(matrix, periods_per_year=periods_per_year, **kwargs)
            else:
                dsr = deflated_sharpe_ratio(arr_list, periods_per_year=periods_per_year)
            out[f"dsr_{suffix}"] = float(dsr.deflated_sharpe)
            out[f"dsr_{suffix}_pvalue"] = float(dsr.p_value)
            out[f"expected_max_sharpe_{suffix}"] = float(dsr.expected_max_sharpe)
            out[f"min_trl_periods_{suffix}"] = float(dsr.min_trl)
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"dsr_{suffix} failed for {leader_hash}: {exc}", stacklevel=2)
            out[f"dsr_{suffix}"] = None
            out[f"dsr_{suffix}_pvalue"] = None
            out[f"expected_max_sharpe_{suffix}"] = None
            out[f"min_trl_periods_{suffix}"] = None

    # RAS：leader Sharpe 的 Rademacher Adjusted Sharpe 下界
    try:
        complexity = rademacher_complexity(
            matrix,
            n_simulations=rademacher_n_simulations,
            random_state=rademacher_seed,
        )
        annualized_sharpes = sharpes  # 已年化
        ras_result = ras_sharpe_adjustment(
            annualized_sharpes,
            complexity=complexity,
            n_samples=n_periods,
            n_strategies=k_variants,
            return_result=True,
        )
        out["ras_complexity"] = float(complexity)
        out["ras_n_strategies"] = float(k_variants)
        out["ras_leader"] = float(ras_result.adjusted_values[leader_idx])
        # 库的 RASResult 不直接提供 p-value。若未来接入，可将标准化的 leader 对零
        # z-score 作为下游代理指标；当前保留 None
        out["ras_pvalue"] = None
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"ras_sharpe_adjustment failed for {leader_hash}: {exc}", stacklevel=2)
        out["ras_complexity"] = None
        out["ras_n_strategies"] = float(k_variants)
        out["ras_leader"] = None
        out["ras_pvalue"] = None

    # 相对 baseline 的 Reality Check，可选。compute_reality_check 已在本模块上方
    # 定义，不需要自导入
    out["reality_check_pvalue"] = None
    out["reality_check_statistic"] = None
    out["reality_check_k"] = None
    if baseline_returns is not None:
        try:
            challenger_returns = {name: matrix[:, i] for i, name in enumerate(names)}
            rc = compute_reality_check(challenger_returns, baseline_returns)
            if rc:
                out["reality_check_pvalue"] = float(rc.get("reality_check_pvalue", float("nan")))
                out["reality_check_statistic"] = float(
                    rc.get("reality_check_statistic", float("nan"))
                )
                out["reality_check_k"] = float(rc.get("k_strategies", k_variants))
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"reality_check failed for {leader_hash}: {exc}", stacklevel=2)

    # PBO：在逐 fold Sharpe 矩阵上执行 CSCV，可选。库函数 compute_pbo 需要一对
    # 形状为 (n_combinations, K) 的 IS/OOS Sharpe 矩阵。这里只有 OOS fold 矩阵，
    # 因此在此构造 CSCV 划分：将 fold 均衡分成 IS/OOS 两半；IS 行取 IS fold 的
    # 平均 Sharpe，OOS 行取补集 fold 的平均 Sharpe
    out["pbo"] = None
    out["pbo_n_combinations"] = None
    out["pbo_median_oos_rank"] = None
    out["pbo_mean_degradation"] = None
    out["pbo_n_folds"] = None
    if fold_returns_by_hash is not None:
        try:
            from ml4t.diagnostic.evaluation.stats import compute_pbo

            fold_names = [n for n in names if n in fold_returns_by_hash]
            if len(fold_names) >= 2:
                fold_sharpes = np.array(
                    [fold_returns_by_hash[n] for n in fold_names], dtype=np.float64
                ).T  # 形状：(n_folds, K)
                n_folds = fold_sharpes.shape[0]
                if fold_sharpes.ndim == 2 and n_folds >= 2:
                    is_perf, oos_perf = _cscv_split_pairs(fold_sharpes)
                    if is_perf.shape[0] >= 1:
                        pbo_result = compute_pbo(is_perf, oos_perf)
                        out["pbo"] = float(pbo_result.pbo)
                        out["pbo_n_combinations"] = float(pbo_result.n_combinations)
                        out["pbo_median_oos_rank"] = float(pbo_result.is_best_rank_oos_median)
                        out["pbo_mean_degradation"] = float(pbo_result.degradation_mean)
                        out["pbo_n_folds"] = float(n_folds)
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"pbo failed for {leader_hash}: {exc}", stacklevel=2)

    return out


def _cscv_split_pairs(
    fold_sharpes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """根据 (n_folds, K) 输入为 CSCV 构建 (IS, OOS) Sharpe 矩阵。

    枚举全部 ``C(n_folds, n_folds // 2)`` 个 IS 侧选择，并与其补集配对。
    对每个划分，IS 行为 IS fold 的平均 Sharpe，OOS 行为补集的平均 Sharpe。
    返回两个形状均为 ``(n_combinations, K)`` 的数组，可直接传给
    :func:`ml4t.diagnostic.evaluation.stats.compute_pbo`。

    划分规模：

    - ``n_folds`` 为偶数：IS 和 OOS 都包含 ``n_folds // 2`` 个 fold，即两半均衡的
      规范 CSCV 设置。
    - ``n_folds`` 为奇数：IS 包含 ``n_folds // 2`` 个 fold，OOS 包含
      ``n_folds - n_folds // 2`` 个 fold，比 IS 多一个，因而划分并不均衡。
      PBO 的解释仍成立，即 IS 最佳变体在 OOS 中低于中位数的过拟合概率；但 OOS
      一侧平均了更多 fold，抽样方差低于 IS。若需要严格均衡的两半，调用前应删除
      一个 fold。

    ``n_folds=1`` 时返回空数组，因为 PBO 无定义。
    """
    n_folds, _ = fold_sharpes.shape
    if n_folds < 2:
        return np.empty((0, fold_sharpes.shape[1])), np.empty((0, fold_sharpes.shape[1]))
    half = n_folds // 2
    fold_ids = np.arange(n_folds)
    is_rows = []
    oos_rows = []
    for is_idx in combinations(fold_ids, half):
        is_mask = np.zeros(n_folds, dtype=bool)
        is_mask[list(is_idx)] = True
        is_rows.append(fold_sharpes[is_mask].mean(axis=0))
        oos_rows.append(fold_sharpes[~is_mask].mean(axis=0))
    return np.asarray(is_rows), np.asarray(oos_rows)


def _sharpe_per_column(matrix: np.ndarray, periods_per_year: float) -> np.ndarray:
    """计算 (n_periods, k_variants) 矩阵中每一列的年化 Sharpe。"""
    mu = matrix.mean(axis=0)
    sigma = matrix.std(axis=0, ddof=1)
    sigma = np.where(sigma > 1e-12, sigma, np.nan)
    return mu / sigma * np.sqrt(periods_per_year)


def _sortino(arr: np.ndarray, periods_per_year: float) -> float:
    mu = float(np.mean(arr))
    downside = arr[arr < 0]
    if downside.size < 2:
        return float("nan")
    d_std = float(np.std(downside, ddof=1))
    if d_std <= 1e-12:
        return float("nan")
    return mu / d_std * float(np.sqrt(periods_per_year))


__all__ = [
    "STAGE_BASELINE",
    "SIGNAL_BASELINE_BY_CASE_STUDY",
    "resolve_block_length",
    "compute_backtest_uncertainty",
    "compute_paired_uncertainty",
    "compute_independent_diff_uncertainty",
    "compute_selection_adjustment",
    "compute_cohort_metrics",
    "load_daily_returns_with_timestamp",
    "compute_reality_check",
    "load_daily_returns",
]
