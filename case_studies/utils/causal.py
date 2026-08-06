"""供第 15 章 notebook 和案例 DML 共用的因果推断工具。

提供以下接口：
- block_permute()：保留自相关结构的分块置换
- manual_dml_timeseries()：带 embargo 的 walk-forward DML
- run_dml_analysis()：完整 DML 流水线（naive + DML + refutation）

供教学 notebook（02 至 04、07）和案例 09_causal_dml.py 使用。
"""

from __future__ import annotations

import os

# 在导入 sklearn 前固定 OpenMP 线程数。HistGradientBoostingRegressor 使用 OMP
# 并行构建直方图，浮点归约顺序会随线程而变化，因而结果不完全确定。设置
# OMP_NUM_THREADS=1 后，在相同 seed、spec 和数据下，placebo 循环可实现位级复现
os.environ.setdefault("OMP_NUM_THREADS", "1")

import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.regression.linear_model import OLS

from utils.modeling import RANDOM_SEED, seed_everything


def embargo_from_buffer(label_buffer: str) -> int:
    """将 label buffer 字符串转换为整数 embargo 期数。

    支持 pandas 的时间长度单位 D、H/h、M、T/min。返回训练集与测试集之间
    需要跳过的观测期数。

    转换内置以下 bar 频率假设：
    - D：每 `value` 天计一期，例如 "5D" 对应 5
    - H/h：将 buffer 解释为 bar 间隔，结果为一个交易日内 `value` 小时 bar 的
      数量（24 // value）；因此 "8H" 对应 3 根 bar，即在 8 小时 bar 上留出一天
      embargo
    - M：`value` 个月 × 21 个交易日
    - T/min：将 buffer 解释为 bar 间隔；假设基础数据为 15 分钟 bar，结果为
      15 分钟内的 bar 数（`value` // 15）
    """
    import re

    match = re.match(r"(\d+)(D|H|h|M|T|min)", label_buffer.strip())
    if not match:
        raise ValueError(f"Cannot parse label_buffer: {label_buffer}")
    value, unit = int(match.group(1)), match.group(2)
    return {
        "D": value,
        "H": max(1, 24 // value),
        "h": max(1, 24 // value),
        "M": value * 21,
        "T": max(1, value // 15),
        "min": max(1, value // 15),
    }[unit]


def block_permute(
    arr: np.ndarray, block_size: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """按块置换数组，以保留自相关结构。

    该处理适用于时间序列 refutation test。完全随机置换会破坏自相关结构，
    使 placebo test 过于容易通过。

    参数
    ----
    arr : array-like
        待置换数组。
    block_size : int
        需要保留的块大小。
    rng : np.random.Generator, optional
        随机数生成器，用于保证可复现性。

    返回
    ----
    np.ndarray
        完成分块置换的数组。
    """
    arr = np.asarray(arr)
    n = len(arr)
    if rng is None:
        rng = np.random.default_rng()

    n_blocks = n // block_size
    if n_blocks < 2:
        return rng.permutation(arr)

    block_indices = rng.permutation(n_blocks)

    result = []
    for idx in block_indices:
        start = idx * block_size
        result.append(arr[start : start + block_size])

    # 处理不足一个完整块的尾部样本
    remainder_start = n_blocks * block_size
    if remainder_start < n:
        result.append(arr[remainder_start:])

    return np.concatenate(result)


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
) -> dict:
    """对时序数据执行带 embargo 的 walk-forward DML。

    依据 Chernozhukov 等（2017）和 de Prado（2018）：
    1. 按时间将数据划分为 K 个 fold，而非随机划分
    2. 每个 fold 使用较早数据训练，对较晚数据预测
    3. 在训练集与测试集之间设置 embargo，防止自相关造成泄漏
    4. 使用 HAC 标准误处理残差自相关

    参数
    ----
    Y : array
        结果变量。
    T : array
        处理变量。
    X : array
        混杂变量矩阵。
    n_folds : int
        时序 fold 数量。
    embargo : int
        训练集与测试集之间的间隔期数。
    model_y, model_t : sklearn estimator, optional
        分别估计 E[Y|X] 和 E[T|X] 的 nuisance model。
    return_residuals : bool
        为 True 时，在结果字典中包含残差数组。
    hac_maxlags : int or None
        HAC（Newey-West）带宽。为 None 时使用立方根规则：
        max(1, int(n**(1/3)))。

    返回
    ----
    dict
        包含 theta、se_iid、se_hac、t_stat_iid、t_stat_hac、p_value_hac、
        n_obs、hac_maxlags。return_residuals=True 时另含 Y_res、T_res。
    """
    seed_everything(RANDOM_SEED)

    n = len(Y)

    # 初始化残差数组
    Y_res = np.full(n, np.nan)
    T_res = np.full(n, np.nan)

    fold_size = n // (n_folds + 1)

    for fold in range(n_folds):
        train_end = (fold + 1) * fold_size
        test_start = train_end + embargo
        test_end = min(test_start + fold_size, n)

        if test_end <= test_start:
            continue

        train_idx = np.arange(0, train_end)
        test_idx = np.arange(test_start, test_end)

        if len(train_idx) < 50 or len(test_idx) < 10:
            continue

        # 在训练数据上拟合 nuisance model；通过 clone 避免修改原模型
        from sklearn.base import clone

        _default_y = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
        _default_t = HistGradientBoostingRegressor(max_iter=50, max_depth=3, random_state=42)
        my = clone(model_y) if model_y is not None else _default_y
        mt = clone(model_t) if model_t is not None else _default_t

        my.fit(X[train_idx], Y[train_idx])
        mt.fit(X[train_idx], T[train_idx])

        Y_res[test_idx] = Y[test_idx] - my.predict(X[test_idx])
        T_res[test_idx] = T[test_idx] - mt.predict(X[test_idx])

    # 删除没有残差的观测
    valid = ~np.isnan(Y_res) & ~np.isnan(T_res)
    Y_v = Y_res[valid]
    T_v = T_res[valid]
    n_valid = len(Y_v)

    empty = {
        "theta": np.nan,
        "se_iid": np.nan,
        "se_hac": np.nan,
        "t_stat_iid": np.nan,
        "t_stat_hac": np.nan,
        "p_value_hac": np.nan,
        "n_obs": n_valid,
        "hac_maxlags": 0,
    }
    if n_valid < 50:
        if return_residuals:
            empty["Y_res"] = Y_res
            empty["T_res"] = T_res
        return empty

    # 最终阶段：Y_res = alpha + theta * T_res + epsilon
    # 必须包含截距项。采用 expanding window 时，各 fold 训练数据不同，
    # cross-fitting 残差的均值可能不为零
    if hac_maxlags is None:
        hac_maxlags = max(1, int(n_valid ** (1 / 3)))

    T_const = sm.add_constant(T_v)
    ols_iid = OLS(Y_v, T_const).fit()
    theta = ols_iid.params[1]

    # HC0 标准误
    se_iid = np.sqrt(ols_iid.cov_HC0[1, 1])

    # 使用随频率调整带宽的 HAC（Newey-West）标准误
    se_hac = se_iid
    try:
        ols_hac = OLS(Y_v, T_const).fit(cov_type="HAC", cov_kwds={"maxlags": hac_maxlags})
        cov = ols_hac.cov_params()
        se_hac = np.sqrt(cov.iloc[1, 1] if hasattr(cov, "iloc") else cov[1, 1])
    except Exception:
        pass  # 数值计算失败时回退到 HC0 标准误

    t_stat_hac = theta / se_hac if se_hac > 0 else np.nan
    p_value_hac = (
        2 * (1 - stats.t.cdf(abs(t_stat_hac), df=n_valid - 2))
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
        "hac_maxlags": hac_maxlags,
    }

    if return_residuals:
        result["Y_res"] = Y_res
        result["T_res"] = T_res

    return result


REFUTATION_ALPHA = 0.05


def classify_refutation(empirical_p: float) -> str:
    """按 5% 阈值给出分块置换 refutation test 的二元通过或失败结果。

    经验 placebo p-value 低于 5% 时返回 "Passes"，表示大多数 placebo 运行
    无法通过置换复现观测效应；否则返回 "Fails"。解读标签时必须同时查看原始
    `empirical_p`。
    """
    return "Passes" if empirical_p < REFUTATION_ALPHA else "Fails"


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
) -> dict:
    """执行完整 DML 分析流水线：naive OLS、DML 和 refutation test。

    参数
    ----
    df : pd.DataFrame
        已按时间排序的分析数据集。
    treatment_col : str
        处理变量列名。
    outcome_col : str
        结果变量列名。
    confounder_cols : list[str]
        混杂变量列名。
    n_folds : int
        walk-forward CV 的 fold 数量。
    embargo : int
        训练集与测试集之间的间隔期数。
    n_placebo : int
        分块置换重复次数。
    block_size : int
        置换检验的块大小。
    seed : int
        随机种子。
    hac_maxlags : int or None
        HAC 带宽。为 None 时使用立方根规则。

    返回
    ----
    dict
        完整结果，包含 naive_effect、dml_result、
        confounding_bias, confounding_bias_pct, refutation (z_score,
        empirical_p, placebo_mean, placebo_std, placebo_effects,
        refutation_class), p_value_hac, hac_maxlags, and n_obs.
    """
    # 输入校验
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

    _dml_started_at = datetime.now(UTC).isoformat()
    _dml_t0 = time.perf_counter()

    rng = np.random.default_rng(seed)

    T = df[treatment_col].values
    Y = df[outcome_col].values
    X = df[confounder_cols].values

    # 朴素 OLS
    T_const = np.column_stack([np.ones(len(T)), T])
    naive_coef = np.linalg.lstsq(T_const, Y, rcond=None)[0]
    naive_effect = naive_coef[1]

    # DML 估计
    dml = manual_dml_timeseries(
        Y,
        T,
        X,
        n_folds=n_folds,
        embargo=embargo,
        return_residuals=True,
        hac_maxlags=hac_maxlags,
    )

    # 混杂偏差
    dml_effect = dml["theta"]
    bias = naive_effect - dml_effect
    bias_pct = bias / abs(dml_effect) * 100 if dml_effect != 0 else 0.0

    # 分块置换 refutation test
    placebo_effects = []
    for _ in range(n_placebo):
        T_perm = block_permute(T, block_size, rng=rng)
        perm_result = manual_dml_timeseries(
            Y,
            T_perm,
            X,
            n_folds=min(3, n_folds),
            embargo=embargo,
        )
        if not np.isnan(perm_result["theta"]):
            placebo_effects.append(perm_result["theta"])

    refutation = {}
    if len(placebo_effects) >= 10:
        placebo_arr = np.array(placebo_effects)
        p_mean = np.mean(placebo_arr)
        p_std = np.std(placebo_arr)
        z = (dml_effect - p_mean) / p_std if p_std > 0 else np.inf
        emp_p = np.mean(np.abs(placebo_arr) >= np.abs(dml_effect))
        ref_class = classify_refutation(emp_p)
        refutation = {
            "z_score": z,
            "empirical_p": emp_p,
            "placebo_mean": p_mean,
            "placebo_std": p_std,
            "n_successful": len(placebo_effects),
            "placebo_effects": placebo_effects,
            "refutation_class": ref_class,
        }

    return {
        "naive_effect": naive_effect,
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
    """将 DML 分析结果整理为便于展示的文本。"""
    dml = results["dml_result"]
    p_hac = results.get("p_value_hac", dml.get("p_value_hac", np.nan))
    hac_lags = results.get("hac_maxlags", dml.get("hac_maxlags", "?"))
    lines = [
        "=" * 60,
        "DML ANALYSIS SUMMARY",
        "=" * 60,
        f"Observations: {results['n_obs']:,}",
        f"HAC bandwidth: {hac_lags} lags (cube-root rule)",
        "",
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
            "Refutation (block permutation):",
            f"  Z-score:      {ref['z_score']:.2f}",
            f"  Empirical p:  {ref['empirical_p']:.4f}",
            f"  Classification: {ref_class}",
            f"  Placebos:     {ref['n_successful']}",
        ]

    lines.append("=" * 60)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Registry 接入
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
    notebook: str = "causal_dml",
    case_dir=None,
    started_at: str | None = None,
    elapsed_s: float | None = None,
) -> str:
    """将因果 DML 运行登记到专用的 `causal_runs` 表。

    因果 DML 估计的是处理效应，而不是截面分数，因此使用独立数据表，与服务于
    预测模型族的 `training_runs`、`prediction_sets`、`prediction_metrics`
    分开。为保持向后兼容，函数仍接受 `predictions` 参数，即逐行残差与 ATE，
    但不再持久化：下游没有读取方，需要诊断结果时应重新运行案例 notebook。
    """
    import json

    # 为登记辅助函数设置别名，避免与当前包装函数同名。若未来重构将该导入提升
    # 到模块级而不设别名，下方调用会形成无限递归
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

    spec = build_training_spec(
        "causal_dml",
        "dml",
        label,
        n_folds=n_folds,
        causal_params=causal_params,
    )
    causal_hash = training_hash_from_spec(spec)

    # 未知 p-value 保留为 NULL，不静默转成 1.0。HAC p-value 下溢为精确的 0.0
    # 表示结果高度显著，使用 ``or 1.0`` 会完全颠倒其含义
    p_value_hac = results.get("p_value_hac")
    refutation_p = ref.get("empirical_p")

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
        p_value_hac=float(p_value_hac) if p_value_hac is not None else None,
        naive_effect=float(results.get("naive_effect", 0.0)),
        confounding_bias_pct=float(results.get("confounding_bias_pct", 0.0)),
        refutation_p=float(refutation_p) if refutation_p is not None else None,
        spec_json=canonical_json(spec),
        notebook=notebook,
        started_at=started_at or results.get("started_at"),
        elapsed_s=elapsed_s if elapsed_s is not None else results.get("elapsed_s"),
    )

    p_hac_display = f"{float(p_value_hac):.4f}" if p_value_hac is not None else "n/a"
    print(f"  -> registered causal_dml (causal_hash={causal_hash}, p_hac={p_hac_display})")
    return causal_hash
