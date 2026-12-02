"""回测表现的不确定性估计：区块自助法、HAC 标准误、PSR/DSR 和成对比较。

处理持久化在 ``run_log/backtest/{hash}/daily_returns.parquet`` 中的日频样本外策略收益序列。序列级置信区间使用平稳区块自助法计算；Sharpe 标准误采用
López de Prado（2025）的闭式公式，并校正自相关、偏度和峰度；平均收益标准误采用 Newey-West HAC。K 种变体之间的选择偏差使用库中的
:func:`deflated_sharpe_ratio` 计算。Challenger 与基准之间的不确定性则使用日收益差值的成对平稳区块自助法估计。

所有自助法共用同一个随机种子，以便相同调用可复现。默认 ``n_boot=2000``；如有需要，可在扫描时调低。

区块长度策略
-------------
``resolve_block_length(case_study, label, returns)`` 按以下规则选择区块长度：

1. 若存在 ``setup.yaml.labels.{label}.rebalance_step``，则使用该值（规范规则）。
2. 否则回退到 :func:`ml4t.diagnostic.evaluation.stats._optimal_block_size`。
3. 下限为标签的远期收益期限（``ret_5d`` → 至少 5；``ret_to_expiry`` → 下限保持 1，因为期限不固定）。

基准注册表
----------
:data:`STAGE_BASELINE` 声明各回测阶段的自然基准，供 Ch20 成对自助法汇总使用：

- ``signal`` → 等权基准（各案例研究分别登记）
- ``allocation`` → 同一 (label, family) 的 ``signal`` 阶段 leader
- ``risk_overlay`` → ``allocation`` 阶段 leader（已调整仓位、无覆盖）
- ``cost_sensitivity`` → ``risk_overlay`` 阶段 leader（已调整仓位并应用覆盖、无摩擦）

每个阶段都与前一阶段的 leader 比较，链条遵循回测阶段的顺序：调整仓位、应用风险控制，然后测量实际成本如何侵蚀胜出策略。案例研究尚未运行的阶段会跳过，
其基准则回退到最近一个有记录的更早阶段。

各案例研究 signal 阶段的基准定义在 :data:`SIGNAL_BASELINE_BY_CASE_STUDY`；若注册表中的等权基准名称不是默认值，就应在此填写。
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Final, Literal, cast

import numpy as np
import polars as pl


class EntireRegistry:
    """表示读取全部已登记行（包括已退役代际）的总体范围。"""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ENTIRE_REGISTRY"


class NoCarrier:
    """表示一种载体选择方式：不指定具体载体，改为按原始 Sharpe 重新排列候选项。"""

    __slots__ = ()

    def __repr__(self) -> str:
        return "NO_CARRIER"


ENTIRE_REGISTRY: Final = EntireRegistry()
"""要求配对和 cohort 指标的生成方基于整个注册表计算。

决定已发布数值覆盖范围的参数没有默认值，因此要求最宽范围的调用方必须明确写出意图。这正是目的所在：策略分析笔记本几乎从来不打算读取最宽范围。此前将其设为默认值时，漏传参数仍能通过类型检查、运行并生成看似合理的数值；只要注册表包含笔记本未报告的某个代次，这些数值就会出错。在此为该范围命名，也让最宽范围的调用方可以被检索出来，此前则无法做到。
"""

NO_CARRIER: Final = NoCarrier()
"""要求 ``populate_paired_metrics`` 按原始 Sharpe 为自己的候选项排序。

保留旧版排名方式，是因为固定了层级的案例研究还会按 ``resolve_canonical_rank1_lineage`` 不认识的维度筛选。这不是规范的选择方式：它按原始 Sharpe 排序，既不在共同支持区间上重新排名，也不应用解析器持有的限制。因此，能够解析血缘的调用方应传入该血缘，而不是此值。
"""

PredictionScope = Iterable[str] | EntireRegistry
"""已发布数值所依据的总体：预测哈希列表，或 :data:`ENTIRE_REGISTRY`。"""

CarrierScope = Mapping[str, Any] | NoCarrier
"""配对 #2-6 固定使用的血缘：``resolve_canonical_rank1_lineage`` 的结果，或 :data:`NO_CARRIER`。"""


def periods_per_year_from_setup(case_study: str) -> int:
    """从案例研究的 setup.yaml 解析每年期数。

    读取 case_study 对应 ``case_studies/{case_study}/config/setup.yaml`` 中的 ``evaluation.periods_per_year``。这是回测实际写出的
    **daily_returns** 网格所采用的年化约定（类似 NYSE 的每周 5 天 → 252，加密资产每周 7 天 → 365，真正月频的 us_firm → 12），不是交易频率或再平衡频率。

    若案例研究没有 setup.yaml，则抛出 FileNotFoundError；若未声明 `evaluation.periods_per_year`，则抛出 KeyError。二者都属于程序错误，调用方应在上游修复，
    而不应静默忽略。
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


PER_PERIOD_SHARPE_FIELDS: Final[tuple[str, ...]] = (
    "dsr_raw",
    "dsr_mp",
    "dsr_er",
    "expected_max_sharpe_raw",
    "expected_max_sharpe_mp",
    "expected_max_sharpe_er",
)
"""``cohort_metrics`` 中按单期存储的列，包括原假设下的预期最大 Sharpe 和折减 Sharpe（观测值减去该最大值），单位沿用 ``ml4t-diagnostic`` 的 ``deflated_sharpe_ratio`` 返回值。``leader_sharpe``、``ras_leader`` 和 ``backtest_metrics`` 中的各 Sharpe 值均按年化存储。"""


def annualize_per_period_sharpe_fields(
    row: Mapping[str, Any],
    periods_per_year: float,
    fields: Iterable[str] = PER_PERIOD_SHARPE_FIELDS,
) -> dict[str, Any]:
    """返回 ``row`` 的副本，将其中的单期 Sharpe 字段乘以 ``sqrt(periods_per_year)``。

    换算后可与年化 Sharpe 并列展示。缺失字段和 ``None`` 原样保留，p 值和其他字段也保持原值。
    """
    annualizer = float(periods_per_year) ** 0.5
    scaled = set(fields)
    return {
        key: value * annualizer if key in scaled and value is not None else value
        for key, value in row.items()
    }


# ---------------------------------------------------------------------------
# 区块长度解析器
# ---------------------------------------------------------------------------


_LABEL_HORIZON_RE = re.compile(r"(\d+)\s*d\b")


def _label_horizon_floor(label: str | None) -> int:
    """尽力从标签名称推断期限（天）；未知时返回 1。"""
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
    """解析区块长度：rebalance_step → 最优长度 → 标签期限下限。"""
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

    scale = float(np.std(returns))
    scale_floor = np.finfo(float).eps * max(1.0, abs(float(np.mean(returns))))
    if returns.size >= 10 and scale <= scale_floor:
        return max(int(returns.size ** (1 / 3)), floor, 1)

    from ml4t.diagnostic.evaluation.stats import _optimal_block_size

    optimal = int(round(float(_optimal_block_size(returns))))
    return max(optimal, floor, 1)


# ---------------------------------------------------------------------------
# 基准注册表（Ch20 成对自助法汇总）
# ---------------------------------------------------------------------------


#: 回测序列的阶段顺序。每一阶段的基准是此前最近一个
#: 有行记录的阶段的 leader。
STAGE_SEQUENCE: tuple[str, ...] = (
    "signal",
    "allocation",
    "risk_overlay",
    "cost_sensitivity",
)


#: 每个阶段引入的策略 spec 区块。``cost_sensitivity`` 没有对应项，
#: 因为它是终端阶段——成本敏感性扫描之上不会再构建其他阶段。
STAGE_CARRIER_BLOCK: dict[str, str] = {
    "signal": "signal",
    "allocation": "allocation",
    "risk_overlay": "risk",
}


def carried_blocks(stage: str) -> tuple[str, ...]:
    """返回某回测在 ``stage`` 阶段继承或引入的所有策略区块。"""
    if stage not in STAGE_SEQUENCE:
        return ()
    upto = STAGE_SEQUENCE[: STAGE_SEQUENCE.index(stage) + 1]
    return tuple(STAGE_CARRIER_BLOCK[s] for s in upto if s in STAGE_CARRIER_BLOCK)


def descends_from(challenger: dict, baseline: dict, baseline_stage: str) -> bool:
    """判断 ``challenger`` 是否是在 ``baseline`` 基础上构建的策略。

    `champion_lineage` 会在每个阶段独立选择最佳回测，因此它选出的记录可能是同级分支，而非父子关系——例如两个策略从同一 allocation carrier 分叉，
    一个添加风险覆盖，另一个扫描交易成本。若比较这两者，就会把两个无关策略的全部差值归因于链条中排在后面的阶段。

    要判定为下游策略，challenger 必须在 baseline 所携带的*完整前缀*上与它一致，而不只是匹配自身阶段引入的区块。共享预测哈希只能固定预测结果，不能固定其他内容：
    signal 阶段运行会改变 signal 方法和 ``top_k``，因此 allocation leader 可能与 signal leader 在本应固定的维度上不同。只检查一个区块就会误判为符合。
    """
    return all(challenger.get(b) == baseline.get(b) for b in carried_blocks(baseline_stage))


STAGE_BASELINE: dict[str, str] = {
    "signal": "equal_weight",
    "allocation": "signal_leader",
    "risk_overlay": "allocation_leader",
    "cost_sensitivity": "risk_overlay_leader",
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
    # 下行偏差将每个期间的短缺值平方后取平均，而非仅计算亏损期间。
    # 若改用负收益的数量作分母，指标会按 sqrt(n / n_negative) 放大；
    # 而引擎写入 `backtest_metrics.sortino` 时采用标准定义，
    # 这会使点估计与置信区间成为不同估计量：us_firm_characteristics 的验证集 rank-1 中，
    # 99 个期间有 20 个为负，已存数值为 13.876，而自助法置信区间为
    # [4.22, 9.65]，点估计落在自身区间之外，
    # 森林图因此
    # 无法绘制。
    shortfall = np.minimum(returns, 0.0)
    dsd = float(np.sqrt(np.mean(shortfall**2)))
    sortino = (mu / dsd * np.sqrt(periods_per_year)) if dsd > 0 else 0.0
    cum = np.cumprod(1.0 + returns)
    total_return = float(cum[-1] - 1.0)
    n_years = len(returns) / periods_per_year
    # 处理累计收益为负的情况：若策略亏损超过 100%（累计增长 ≤ 0），
    # 几何平均数会变成复数。
    # 此时改为报告 `ann_return = -1`（本金全部亏损）。
    base = 1.0 + total_return
    if n_years <= 0:
        ann_return = 0.0
    elif base <= 0.0:
        ann_return = -1.0
    else:
        ann_return = float(base ** (1.0 / n_years) - 1.0)
    vol = sd * np.sqrt(periods_per_year)
    running_max = np.maximum.accumulate(cum)
    # 避免除以零或运行最大值为负（破产后的路径）。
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
    """使用 LdP-2025 方法计算 Sharpe 标准误，并校正自相关、偏度和峰度。"""
    from ml4t.diagnostic.evaluation.stats import compute_sharpe_variance

    n = len(returns)
    if n < 4:
        return float("nan")
    mu = float(np.mean(returns))
    sd = float(np.std(returns, ddof=1))
    scale_floor = np.finfo(float).eps * max(1.0, abs(mu))
    if sd <= scale_floor:
        return float("nan")
    sr = mu / sd  # 原生频率
    centered = returns - mu
    m2 = float(np.mean(centered**2))
    if m2 <= scale_floor**2:
        return float("nan")
    skew = float(np.mean(centered**3) / m2**1.5)
    kurt = float(np.mean(centered**4) / m2**2)  # Pearson 约定（正态分布时为 3）
    previous = returns[:-1]
    following = returns[1:]
    if float(np.std(previous)) == 0.0 or float(np.std(following)) == 0.0:
        rho = 0.0
    else:
        rho = float(np.corrcoef(previous, following)[0, 1])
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
    """运行平稳区块自助法，并返回重抽样指标数组。"""
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    rng = np.random.default_rng(seed)
    sharpes = np.empty(n_boot)
    sortinos = np.empty(n_boot)
    ann_rets = np.empty(n_boot)
    vols = np.empty(n_boot)
    max_dds = np.empty(n_boot)
    calmars = np.empty(n_boot)

    for i in range(n_boot):
        idx = _stationary_bootstrap_indices(len(returns), float(block_length), rng)
        sample = returns[idx]
        stats = _sample_stats(sample, periods_per_year)
        sharpes[i] = stats.sharpe
        sortinos[i] = stats.sortino
        ann_rets[i] = stats.ann_return
        vols[i] = stats.volatility
        max_dds[i] = stats.max_drawdown
        calmars[i] = stats.calmar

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
    """计算单个回测的序列级不确定性。

    返回一个扁平字典，可用于 upsert 到 ``backtest_metrics``：

    - ``sharpe_se_lo``                — Lo / LdP-2025 闭式标准误
    - ``sharpe_ci95_lo`` / ``_hi``    — 区块自助法百分位置信区间
    - ``sortino_ci95_lo`` / ``_hi``
    - ``ann_return_hac_se``           — 平均收益的 Newey-West HAC 标准误（年化）
    - ``ann_return_ci95_lo`` / ``_hi``
    - ``max_dd_ci95_lo`` / ``_hi``
    - ``calmar_ci95_lo`` / ``_hi``
    - ``psr_pvalue``                  — PSR 下的 1 − P(true SR > 0)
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

    # NW 滞后阶数至少等于自助法区块长度（约为再平衡步长）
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
# 成对不确定性：challenger 与 baseline 比较
# ---------------------------------------------------------------------------


def joint_returns(
    challenger: np.ndarray | pl.Series,
    baseline: np.ndarray | pl.Series,
    *,
    challenger_overlays_baseline: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """将成对收益序列转换为满足成对自助法前置条件的形式。

    :func:`compute_paired_uncertainty` 要求两个数组长度相同，且位置 ``i`` 在两侧代表同一交易时段；若未对齐，它会拒绝该配对，而不是对错位序列执行自助法。
    分别转换两侧并不能保证对齐：``_coerce_returns`` 会移除非有限值和各序列开头的一段零收益，因此两条序列开头的非活跃长度不同时，位置对应关系会错开。提前按时间戳连接也
    无法解决，因为每侧的裁剪发生在连接之后。

    因此，两项处理要基于两条序列一次性完成：只保留两侧都为有限值的时段，再从比较开始有定义的位置起计算。

    比较从何时开始有定义取决于配对的含义，因此调用方必须说明是哪一种。challenger 开头的一段平坦收益可能有两种含义，仅看数值无法区分：

    ``challenger_overlays_baseline=False``（默认值，也用于策略与基准比较）：两条序列各自独立运行，各自从自身首次交易时段开始有效。
        策略在首个信号前有预热期，而等权基准从第一个连接后的时段起就已投资；这些行对策略而言属于样本前阶段，并非结果。
        样本从**双方**都在交易时开始；代码将其定义为两侧收益首次都非零的时段。二者的差别及保留原因见该处注释。

    ``challenger_overlays_baseline=True``（风险叠加场景）：challenger 运行在 baseline 之上，因此双方从同一时段起都有效；此时平坦的 challenger 收益代表它选择持有的仓位，
        这是该比较要测量的效应中最明显的一种。若从双方都交易的时段才开始，会恰好删除这些记录，并沿被检验的风险叠加效果向零拉近差值。样本从**任一方**开始交易时起算。

    若没有符合条件的时段，则返回两个空数组。
    """
    c = _as_return_array(challenger)
    b = _as_return_array(baseline)
    if c.size != b.size:
        raise ValueError(
            f"a paired series must arrive aligned; got {c.size} and {b.size} observations"
        )
    finite = np.isfinite(c) & np.isfinite(b)
    c, b = c[finite], b[finite]
    if c.size == 0:
        return c, b
    if challenger_overlays_baseline:
        # 任一侧开始交易就会开启样本，因此从任一序列首次出现非零值的位置开始：
        # 取两侧首次交易时段中较早的一个；若两侧都从未交易，则没有符合条件的时段。
        first_c = np.flatnonzero(c != 0.0)
        first_b = np.flatnonzero(b != 0.0)
        starts = [int(x[0]) for x in (first_c, first_b) if x.size]
        if not starts:
            return c[:0], b[:0]
        start = min(starts)
    else:
        # 从两侧同时出现非零收益的第一个时段开始。
        # 案例级生成器和 `20_strategy_synthesis/01_aggregate_synthesis.py` 自拆分后一直使用这条规则。
        # 它与上方描述的规则并不完全一致：较晚开始交易的一方，
        # 若其首个时段恰好在另一侧对应精确零收益，就会被跳过，
        # 尽管两条序列当时都处于有效状态。
        # 若修正这项差异，注册表中的每个默认配对都会发生变化，
        # 还必须重新执行第 20 章的汇总；
        # 因此此处暂时保留现状，而不在一个只负责配对比较的函数中擅自改变口径。
        both = np.flatnonzero((c != 0.0) & (b != 0.0))
        if not both.size:
            return c[:0], b[:0]
        start = int(both[0])
    return c[start:], b[start:]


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
    challenger_overlays_baseline: bool = False,
) -> dict[str, float]:
    """对日收益差值执行成对平稳区块自助法。

    输入的两个序列必须长度相同、且按日期对齐，使位置 ``i`` 在两侧都代表同一交易时段；不满足条件时会以空映射拒绝配对，而不是截断序列。
    哪些行需要删除由 :func:`joint_returns` 同时检查两侧后决定，因此调用方无需预先转换数据。
    ``challenger_overlays_baseline`` 会直接传入该函数，用于说明配对类型；设置前应先阅读其文档，因为默认值适用于策略与基准比较，却不适用于风险叠加策略与其载体的比较。

    返回可 upsert 到 ``backtest_paired_metrics`` 的扁平字典；若最后剩余的时段少于四个，则返回空映射。
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c_raw = _as_return_array(challenger)
    b_raw = _as_return_array(baseline)
    # 调用方必须保证输入的两条序列已按时间戳预先对齐，使位置 i 在两侧表示同一时段。
    # 若没有对齐，此函数无法补救，因为截断到较短序列会比较不同的时段。
    # 因此应直接拒绝。
    if c_raw.size != b_raw.size:
        return {}
    # 两条序列要一起转换，而不是分侧处理。`_coerce_returns` 会分别删除每条序列开头的零值段，
    # 而这正是风险覆盖策略会产生的结果——
    # 它会在其 carrier 交易的时段保持空仓——两数组因此会错位，
    # 上方的长度检查便拒绝了 `17_risk_management` 中的所有风险覆盖配对。
    c, b = joint_returns(c_raw, b_raw, challenger_overlays_baseline=challenger_overlays_baseline)
    if c.size < 4:
        return {}

    diff = c - b
    block = resolve_block_length(case_study, label, diff, explicit=block_length)

    point_c = _sample_stats(c, periods_per_year)
    point_b = _sample_stats(b, periods_per_year)
    sharpe_diff = point_c.sharpe - point_b.sharpe
    ret_diff = point_c.ann_return - point_b.ann_return
    max_dd_diff = point_c.max_drawdown - point_b.max_drawdown

    # 差值序列的信息比率；要求标准差超过现实下限
    # （每天 1bp），因为接近常数的退化差值不含有效信息。
    sd_diff = float(np.std(diff, ddof=1))
    info_ratio = (
        float(np.mean(diff) / sd_diff * np.sqrt(periods_per_year))
        if sd_diff > 1e-6
        else float("nan")
    )

    # 成对自助法：对两条序列应用相同索引。
    rng = np.random.default_rng(seed)
    sharpe_diffs = np.empty(n_boot)
    ret_diffs = np.empty(n_boot)
    max_dd_diffs = np.empty(n_boot)
    irs = np.empty(n_boot)
    wins = 0

    for i in range(n_boot):
        idx = _stationary_bootstrap_indices(c.size, float(block), rng)
        cs = _sample_stats(c[idx], periods_per_year)
        bs = _sample_stats(b[idx], periods_per_year)
        sharpe_diffs[i] = cs.sharpe - bs.sharpe
        ret_diffs[i] = cs.ann_return - bs.ann_return
        max_dd_diffs[i] = cs.max_drawdown - bs.max_drawdown
        d = c[idx] - b[idx]
        sd = float(np.std(d, ddof=1))
        irs[i] = float(np.mean(d) / sd * np.sqrt(periods_per_year)) if sd > 1e-6 else float("nan")
        if cs.sharpe > bs.sharpe:
            wins += 1

    sd_lo, sd_hi = _percentile_ci(sharpe_diffs)
    rd_lo, rd_hi = _percentile_ci(ret_diffs)
    mdd_lo, mdd_hi = _percentile_ci(max_dd_diffs)
    ir_lo, ir_hi = _percentile_ci(irs)

    # 以自助法均值为中心，计算 sharpe_diff != 0 的双侧自助法 p 值。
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
    """为没有共同时间戳的两条收益序列计算差值置信区间。

    用于 challenger 与 baseline 来自互不重叠的窗口时（例如同一血缘的留出集与验证集）。分别在各自窗口上对两侧执行自助抽样，再根据抽样结果构造差值分布。

    这里相互独立的是两侧的*重抽样结果*；由于两个窗口没有共同观测，必须如此处理：不存在可供重采样的差值序列，因此也无从进行配对。这并不是说两个 Sharpe 相互独立。
    它们并不独立——同一策略、同一市场因子以及跨越窗口边界的波动状态都会使其相关，不论窗口是否接壤；而下方计算也不要求它们独立。

    区间涵盖什么、不涵盖什么
    ------------------------
    在单个窗口内重抽样，相当于以该窗口已实现的收益为条件；因此每侧的区间宽度代表“给定这些收益”时的抽样噪声。该区间针对两个窗口各自总体 Sharpe 之差进行校准，
    窗口之间的依赖不会改变这一点：在高斯模拟中（每侧 n=126，400 次重复、每次抽取 400 次，两个窗口均含均值偏移项），当两窗口偏移量的相关性从 +1 经 0 到 -1 时，
    名义覆盖率为 95% 的区间实际覆盖率始终为 0.945 至 0.948。

    但该区间没有针对验证集到留出集的衰减分析通常要问的问题进行校准——策略具有一个优势，这段差距只是噪声吗？若某种市场状态对两个窗口的影响不同，就会拉开两者的 Sharpe；
    只在各自窗口内重抽样的算法看不到这一点。同一模拟对该目标的覆盖率为：两窗口偏移相同（没有需要捕获的差异）时为 0.945；偏移独立时为 0.873；偏移相反时为 0.850。
    三种情况下的平均区间宽度都是 7.82，因为区间无法针对它看不到的因素变宽。

    因此，误差只会使覆盖不足，不会导致过度覆盖；认为该区间因为忽略正协方差而更保守，是不正确的：相同的条件化处理不仅省略协方差项，也会从两个边际方差中省略该项；
    最后未覆盖的是市场状态影响中两个窗口并不共享的部分。重抽样方法本身无法修复这一点——估计该项需要建立状态如何跨窗口边界延续的模型，而不是换一种重抽样方法——因此这是解释上的限制，
    并非计算错误。对于该区间无法判定的衰减，它为稳定性提供的证据就弱于在单个窗口上计算同样的区间。

    返回结构与 :func:`compute_paired_uncertainty` 相同，便于注册表调用方互换使用。窗口不相交时没有可用于计算比率的差值*序列*，因此 ``info_ratio`` 列为 NaN。
    区块长度按两侧分别根据 ``(case_study, label)`` 解析。
    """
    from ml4t.diagnostic.evaluation.stats import _stationary_bootstrap_indices

    c = _coerce_returns(challenger)
    b = _coerce_returns(baseline)
    if c.size < 4 or b.size < 4:
        return {}

    # 两侧分别解析区块长度：不相交窗口可能具有不同的自相关结构，
    # 例如波动状态或样本量不同；
    # 因此按一侧调定的区块长度可能会低估或高估
    # 另一侧的自助法方差。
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

    for i in range(n_boot):
        idx_c = _stationary_bootstrap_indices(c.size, float(block_c), rng)
        idx_b = _stationary_bootstrap_indices(b.size, float(block_b), rng)
        cs = _sample_stats(c[idx_c], periods_per_year)
        bs = _sample_stats(b[idx_b], periods_per_year)
        sharpes_c[i] = cs.sharpe
        sharpes_b[i] = bs.sharpe
        rets_c[i] = cs.ann_return
        rets_b[i] = bs.ann_return
        mdds_c[i] = cs.max_drawdown
        mdds_b[i] = bs.max_drawdown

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
        # 架构列只能存一个值；报告较大的区块长度，
        # 使自相关处理更为保守。n_c / n_b 暴露每侧转换后的实际样本量，
        # 供不相交窗口路径中需要精确“n_overlap”对应值的调用方
        # 使用。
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
    """对 K 个候选策略进行选择偏差校正——**仅使用原始 K 值**。

    .. deprecated::
        使用原始试验次数，返回 ``dsr / dsr_pvalue / expected_max_sharpe / min_trl_periods``（不做 Marchenko-Pastur 或有效秩相关校正）；变体相关时，
        这种算法会高估试验次数。建议改用 :func:`compute_cohort_metrics`；它会计算原始 / MP / ER DSR 以及 RAS，并持久化到 ``cohort_metrics`` 表。
        调用方应读取 ``cohort_metrics``（例如通过 :func:`case_studies.utils.notebook_render.selection_adjusted_leader_table` 或 :meth:`BacktestExplorer.deflated_sharpe`），
        而不是再次调用此辅助函数计算。

    组合以下指标：

    - **DSR**：K 个候选中最优 leader 的 DSR（按选择偏差对 Sharpe 作折减）
    - **期望最大 Sharpe**：零假设下的期望最大值
    - **MinTRL**：leader 达到 α=0.05 显著性所需的期数
    - **White reality check**：相对于最佳基准的自助法 p 值
    - **PBO**：跨折的回测过拟合概率（调用方必须通过 ``returns_by_variant`` 传入各变体的逐折收益，并以 ``"{variant}__fold{i}"`` 为键）；若不存在逐折键则跳过。
    """
    from ml4t.diagnostic.evaluation.stats import (
        compute_min_trl,
        deflated_sharpe_ratio,
    )

    # 序列预处理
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
    leader = max(sharpes, key=lambda name: sharpes[name])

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

    # 单独计算 MinTRL（针对 leader，以 SR=0 为基准）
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
    benchmark_returns: np.ndarray | pl.Series | pl.DataFrame,
    *,
    block_size: int | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """White reality check：K 个 challenger 中是否有任何一个胜过基准？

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
    best_idx = _leader_index(np.mean(strategies - bench.reshape(-1, 1), axis=0), keep_names)
    return {
        "reality_check_pvalue": float(rc.get("p_value", float("nan"))),
        "reality_check_statistic": float(rc.get("test_statistic", float("nan"))),
        "reality_check_best": keep_names[best_idx],
        "k_strategies": float(len(keep_names)),
    }


# ---------------------------------------------------------------------------
# 内部辅助函数
# ---------------------------------------------------------------------------


def _leader_index(scores: np.ndarray, names: Sequence[str]) -> int:
    """返回得分最高者的索引；若并列，则返回哈希最小者的索引。

    ``argmax`` 返回第一个最大值；此处的“第一个”取决于调用方映射的构建顺序——对于群体列表，就是 SQLite 的行顺序；它由单个数据库文件的存储方式决定，而非结果本身。
    因此，注册表内容相同但插入历史不同的两个读取方可能选出不同 leader；同一批行在重建前后也可能得到不同结果。

    此数据中的精确并列并不罕见，而是由构造方式产生的。一个模型的两条回测若只在收益不依赖的 spec 字段上不同——例如从未触发的覆盖策略，或输入复现一致的重跑——
    就会生成完全相同的收益序列，Sharpe 也会精确到最后一位都一致。2026-09-07 对九个生产注册表进行测量：253 个群体中有 17 个存在并列 leader，其中 12 个群体的并列
    会决定最终报告哪个哈希。

    以哈希打破平局，是因为它是唯一属于结果本身、而非存储顺序的键；因此相同注册表内容在任何位置都会得到相同答案。NaN 不会与自身比较相等，所以 NaN 得分不会进入并列集合。
    """
    best = np.nanmax(scores)
    tied = [i for i in range(len(names)) if scores[i] == best]
    return min(tied, key=lambda i: names[i])


def _as_return_array(x: np.ndarray | pl.Series | pl.DataFrame) -> np.ndarray:
    """将收益序列转换为浮点数组，不丢弃任何行。

    此函数与 :func:`_coerce_returns` 分开，因为成对比较必须同时决定两条序列要删除哪些行；见 :func:`joint_returns`。
    """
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
    return arr.astype(np.float64, copy=False)


def _coerce_returns(x: np.ndarray | pl.Series | pl.DataFrame) -> np.ndarray:
    arr = _as_return_array(x)
    arr = arr[np.isfinite(arr)]
    # 引擎模式生成的 parquet 常包含首个信号出现之前的 bar 零收益行。
    # 纳入这些行会稀释不确定性，表现为低估方差
    # 并高估有效样本量。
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
    """读取回测哈希对应的已持久化日收益；文件缺失时返回 None。"""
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


def _normalized_timestamp(dtype) -> pl.Expr:
    """返回一个表达式，将日收益中的 ``timestamp`` 转为无时区的 ``Datetime("us")``。

    各阶段和案例研究的日收益 parquet 对该列使用了不一致的数据类型：月度再平衡聚合使用 ``Date``，某些引擎路径使用 ``Datetime[ms]``，其他路径使用 ``Datetime[us]``。
    Polars 不允许在这些类型之间连接或比较，因此任何需要并排处理两份数据框的流程都必须先规范化类型。

    此逻辑过去仅放在 :func:`_align_variants_on_timestamp` 中，因此调用方若自行连接两个数据框，就会拿到原始 dtype 并触发比较错误。将其定义为单一函数，并在加载数据框时应用，
    才能使所有调用方安全，而不只是该函数的内部调用。
    """
    expr = pl.col("timestamp")
    if dtype == pl.Date:
        return expr.cast(pl.Datetime("us"))
    if isinstance(dtype, pl.Datetime):
        if getattr(dtype, "time_zone", None) is not None:
            expr = expr.dt.replace_time_zone(None)
        if getattr(dtype, "time_unit", "us") != "us":
            expr = expr.cast(pl.Datetime("us"))
    return expr


def load_daily_returns_with_timestamp(case_study: str, backtest_hash: str) -> pl.DataFrame | None:
    """将已持久化的日收益加载为 (timestamp, ret) 数据框。

    将 ``correlation_method`` 传入 :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` 的群体选择统计，需要跨变体构造等长的 N×K 矩阵；
    此辅助函数保留 timestamp，使调用方可以先按时间戳内连接，再堆叠数据。

    若 parquet 缺失则返回 ``None``。与 :func:`load_daily_returns` 不同，此处**不会**删除开头的零值行——该操作会在跨变体对齐之后进行，否则不同变体会落在不同窗口上。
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
        _normalized_timestamp(df.schema["timestamp"]).alias("timestamp"),
        pl.col(ret_col).cast(pl.Float64).alias("ret"),
    ).drop_nulls()


def stored_cohort_members(members_json: str | None) -> list[str] | None:
    """返回已存储 ``cohort_metrics`` 行所声明其校正范围覆盖的成员。

    若该行是在成员列表持久化之前写入，则返回 ``None``；这与群体为空是不同状态：前者完全无法核验，后者则可直接验证为空。2026-09-07，整个运行集群中五个注册表的
    109 条 ``cohort_metrics`` 记录都处于第一种状态。
    """
    if members_json is None:
        return None
    members = json.loads(members_json)
    return sorted(str(member) for member in members)


def cohort_membership_diff(
    stored: Iterable[str], in_hand: Iterable[str]
) -> tuple[list[str], list[str]]:
    """返回已存储行所覆盖成员与当前组装群体之间的 ``(missing, extra)`` 差异。

    ``missing`` 是已存储、但不在读取方组装的群体中的成员；``extra`` 是当前组装了、但校正结果未覆盖的成员。两个列表均为空，表示已存储校正恰好针对当前群体。

    仅比较摘要无法完成这一工作。两个群体大小相同、但其中一个成员被替换时，摘要不同而 ``k_variants`` 相同；摘要只能证明二者有差异，无法说明差异所在——成员替换与
    筛选规则改变对摘要而言完全相同。
    """
    stored_set = {str(member) for member in stored}
    in_hand_set = {str(member) for member in in_hand}
    return sorted(stored_set - in_hand_set), sorted(in_hand_set - stored_set)


def _align_variants_on_timestamp(
    returns_by_hash: dict[str, pl.DataFrame],
) -> tuple[np.ndarray, list[str]] | None:
    """按 timestamp 对每个哈希的收益数据框做内连接；返回 (T×K 矩阵, 哈希列表)。

    对齐后观测不足的变体会被丢弃。若剩余变体少于 2 个，或时间戳少于 4 个，则返回 ``None``。

    连接前会通过 :func:`_normalized_timestamp` 规范化每个数据框，因为 polars 内连接无法匹配这些 parquet 中不一致的数据类型。
    """
    frames: dict[str, pl.DataFrame] = {}
    for name, frame in returns_by_hash.items():
        if frame is None or frame.is_empty():
            continue
        if "timestamp" not in frame.columns or "ret" not in frame.columns:
            continue
        # 加载器中已执行规范化，此处仍会再次规范化：`returns_by_hash` 可能包含调用方
        # 自行组装的数据框。共用一套辅助函数，避免两处规则发生偏离。
        ts_expr = _normalized_timestamp(frame.schema["timestamp"])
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


def _distinct_trials(
    matrix: np.ndarray, names: list[str], *, keep: int
) -> tuple[np.ndarray, list[str]]:
    """将承载相同结果序列的列折叠为一次试验。

    正则化网格若延伸到惩罚项不再产生作用的区域，多个配置会提交并产生同一结果。例如在 ``nasdaq100_microstructure``/``fwd_dir_15m`` 上，使用 L1 的 logistic
    在 C=10 与 C=100 时，log loss 精确到小数点后六位相同，稀疏度系数也相同（198 个系数中有 195 个非零）；liblinear 和 saga 两种 solver 都如此：C >= 10 时，
    惩罚项几乎不起作用，再将其减弱十倍也不会改变拟合模型。每种配置仍会各自占据一条训练记录、一个预测集和一条回测记录。

    多重检验校正要估计筛选过程有多少次机会靠运气找到较高 Sharpe。若某配置只是复现另一配置的序列，就没有增加新的机会；将它计入会夸大 K，抬高零技能群体预期达到的最大值，
    从而低估校正后的 Sharpe。

    相等判断是精确的，不需要容差：收敛到同一拟合模型的两个配置会生成逐位完全相同的预测和收益。2026-09-07 对整个运行集群进行只读扫描，发现已登记的 15,152 条回测中，
    有 375 条在相同 ``(stage, label)`` 下复现了另一条记录，最多形成六条一组（sp500_equity_option_analytics 和 us_firm_characteristics 上，从 ``ols`` 到 ``ridge_a10.0``）；
    先四舍五入到 12 位小数时仍恰好找到相同的 375 条，因此加入容差只会放宽规则，并不会多发现重复项。仅在零值符号上不同的两条序列仍视为两次试验，这会偏向多计一次实际并非独立的试验。

    ``keep`` 指定每组必须保留为代表的列——即群体 leader，使每项校正统计仍对应调用方报告的那一行。
    返回折叠后的矩阵及其名称，顺序按各组首次出现的位置排列。
    """
    groups: dict[bytes, list[int]] = {}
    for column in range(matrix.shape[1]):
        key = np.ascontiguousarray(matrix[:, column]).tobytes()
        groups.setdefault(key, []).append(column)
    representatives = [keep if keep in members else members[0] for members in groups.values()]
    return matrix[:, representatives], [names[column] for column in representatives]


def cohort_member_digest(hashes: Iterable[str]) -> str:
    """根据群体成员而非成员数量标识群体。

    结果与顺序无关，不受调用方组装群体时所用顺序影响；重复项会合并——某个哈希要么属于该群体，要么不属于。
    """
    unique = sorted(set(str(h) for h in hashes))
    return hashlib.sha256("\n".join(unique).encode()).hexdigest()


def compute_cohort_metrics(
    returns_by_hash: dict[str, pl.DataFrame],
    *,
    periods_per_year: int,
    baseline_returns: pl.DataFrame | np.ndarray | None = None,
    fold_returns_by_hash: dict[str, np.ndarray] | None = None,
    rademacher_n_simulations: int = 2000,
    rademacher_seed: int = 0,
) -> dict[str, Any]:
    """为一组变体计算完整的群体选择偏差指标。

    返回一个扁平字典，符合 ``cohort_metrics`` 表结构（不含身份列 ``cohort_type / stage / label / family``，这些由调用方补充）。若对齐失败或剩余变体太少，则返回空字典。

    结果中的 ``leader_hash`` 必须是 ``returns_by_hash`` 的一个键——这些键必须是下游统一使用的自然标识，即 ``backtest_runs.backtest_hash`` 字符串。
    ``cohort_metrics`` 表的 ``leader_hash REFERENCES backtest_runs(backtest_hash) NOT NULL`` 外键要求 leader 必须对应有效回测；若传入非哈希键（合成变体名称、模型族标签等），
    插入时会触发外键约束错误。调用方应将 ``load_daily_returns_with_timestamp(case_study, hash)`` 返回的字典按回测哈希作为键，不要使用 family 或 method 名称。

    下方的所有估计量都基于群体中*互不重复的结果序列*计算，而非提交的配置数量：正则化网格若进入惩罚项不再生效的区间，多个配置会产生同一序列；但每个配置仍各占一条训练记录、
    一个预测集和一条回测。校正的目标是估计筛选过程有多少次机会靠运气找到较高 Sharpe；重复结果并未增加机会。``k_variants`` 记录这一数量，因为笔记本会在 deflated Sharpe
    旁显示 K，而它必须与实际校正时使用的 K 一致；``k_variants_submitted`` 记录提交的配置数，``member_digest`` 仍覆盖每个已对齐成员。见 :func:`_distinct_trials`。

    估计量
    ------
    - Raw-K DSR（不校正相关性），通过 :func:`ml4t.diagnostic.evaluation.stats.deflated_sharpe_ratio` 计算。
    - MP-K DSR（``correlation_method="marchenko_pastur"``）。
    - ER-K DSR（``correlation_method="effective_rank"``）。
    - Rademacher Adjusted Sharpe（RAS）——leader Sharpe 的下界。
    - 相对 ``baseline_returns`` 的 White Reality Check（可选）。
    - 基于 ``fold_returns_by_hash`` 的回测过拟合概率（CSCV，可选）。逐折 Sharpe 矩阵会划分为所有 C(S, S/2) 个样本内/样本外半折组合；
      随后由库中的 :func:`compute_pbo` 处理样本内 / 样本外平均 Sharpe 矩阵。

    参数
    ----
    returns_by_hash
        映射 ``backtest_hash → pl.DataFrame[timestamp, ret]``（使用 :func:`load_daily_returns_with_timestamp`）。字典键**必须**是已登记的
        ``backtest_runs.backtest_hash`` 值；见上方约定。
    periods_per_year
        年化因子（使用 :func:`periods_per_year_from_setup`）。
    baseline_returns
        若提供，则用作 Reality Check 基准。布局与变体数据框相同；也可提供一个与变体交集对齐的 numpy 收益数组。
    fold_returns_by_hash
        ``backtest_hash → per-fold Sharpe ratios (1D)`` 的映射。所有变体的折数量必须相同；未提供时跳过。
    """
    from ml4t.diagnostic.evaluation.stats import (
        RASResult,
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
    leader_idx = _leader_index(sharpes, names)
    leader_hash = names[leader_idx]
    leader_arr = matrix[:, leader_idx]

    # 下方每项选择校正都基于群体中*互不重复的结果*计算，而非提交的配置数：
    # 网格进入饱和区后，多个配置会产生同一条序列；
    # 校正针对的是筛选拥有多少次尝试机会。
    # `k_variants` 和 `member_digest` 仍描述群体成员，
    # 供读者将已存校正结果与对应群体匹配。
    trial_matrix, trial_names = _distinct_trials(matrix, names, keep=leader_idx)
    k_trials = trial_matrix.shape[1]
    if k_trials < 2:
        # 对群体实际尝试的内容应用与上方 `k_variants < 2` 相同的防护。
        # 若群体中所有配置都产生同一条序列，就没有发生选择，
        # 因此无需校正，也不应报告校正值。
        # 若不加防护，就会写入半行数据：`dsr_raw` 在 K=1 时计算，
        # 得到未折减的 Sharpe；MP 和 ER 估计器会拒绝单一策略，
        # 相关列因而为 NULL，读者却可能将第一列当作校正结果。
        return {}
    trial_leader_idx = trial_names.index(leader_hash)
    trial_sharpes = _sharpe_per_column(trial_matrix, periods_per_year)

    out: dict[str, Any] = {
        "leader_hash": leader_hash,
        # 这是下方各项校正实际面对的试验数，
        # 也是 deflated Sharpe 旁应显示的 K。除非群体中有多个配置生成同一序列，
        # 否则它等于成员数；见 `_distinct_trials`。
        "k_variants": int(k_trials),
        # 群体包含的配置数。只有网格饱和时，它才会大于 `k_variants`；
        # 两个值之差说明了重复配置的数量。
        "k_variants_submitted": int(k_variants),
        # `names` 表示下方校正实际使用的群体，已剔除无法对齐的成员。
        # digest 可快速标识群体；成员列表则是读者核验所依据的事实。
        # digest 是单向摘要；
        # 单独使用它进行验证，就必须重放写入该行时生效的每条筛选规则。
        # 此处的 digest 和成员列表都由同一个 `names` 生成，
        # 因此不会描述不同群体。
        "member_digest": cohort_member_digest(names),
        "members_json": json.dumps(sorted(names)),
        "periods_per_year": float(periods_per_year),
        "leader_sharpe": float(sharpes[leader_idx]),
    }

    # 各估计器只捕获特定范围内的异常，并通过警告显式报告，
    # 使库 API 回归或退化输入形状以单行信息显现，
    # 而不是在注册表中静默留下 NULL。
    _ESTIMATOR_ERRORS = (ValueError, TypeError, np.linalg.LinAlgError, ZeroDivisionError)

    # Leader 的 Sortino + MinTRL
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

    # 有效试验数——MP 和 ER
    try:
        et_mp = effective_number_of_trials(trial_matrix, method="marchenko_pastur")
        out["n_trials_effective_mp"] = float(et_mp.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_mp failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_mp"] = None
    try:
        et_er = effective_number_of_trials(trial_matrix, method="effective_rank")
        out["n_trials_effective_er"] = float(et_er.k_eff)
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"n_trials_effective_er failed for {leader_hash}: {exc}", stacklevel=2)
        out["n_trials_effective_er"] = None

    # DSR——raw、MP、ER（三次调用；库会按各方法正确处理 K）
    arr_list = [trial_matrix[:, i] for i in range(k_trials)]
    methods: tuple[
        tuple[str, Literal["marchenko_pastur", "effective_rank"] | None],
        ...,
    ] = (
        ("raw", None),
        ("mp", "marchenko_pastur"),
        ("er", "effective_rank"),
    )
    for suffix, method in methods:
        try:
            if method is not None:
                dsr = deflated_sharpe_ratio(
                    trial_matrix,
                    periods_per_year=periods_per_year,
                    correlation_method=method,
                )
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

    # RAS 为领先配置的 Sharpe 估计 Rademacher 调整下界。
    # Paleologo（2024，步骤 8.2）以单位方差的收益序列计算单期 Sharpe 和复杂度，两项惩罚也以单期为单位。
    # 先扣除惩罚，再年化下界，与 16_strategy_simulation/13_ras_protocol 的做法一致。
    try:
        sigma = trial_matrix.std(axis=0, ddof=1)
        # 收益恒定的试验贡献全零序列，Sharpe 为 0，对上确界也没有贡献。
        standardized = np.divide(
            trial_matrix,
            sigma,
            out=np.zeros_like(trial_matrix, dtype=float),
            where=sigma > 1e-12,
        )
        complexity = rademacher_complexity(
            standardized,
            n_simulations=rademacher_n_simulations,
            random_state=rademacher_seed,
        )
        ras_result = cast(
            RASResult,
            ras_sharpe_adjustment(
                standardized.mean(axis=0),
                complexity=complexity,
                n_samples=n_periods,
                n_strategies=k_trials,
                return_result=True,
            ),
        )
        out["ras_complexity"] = float(complexity)
        out["ras_n_strategies"] = float(k_trials)
        out["ras_leader"] = float(
            ras_result.adjusted_values[trial_leader_idx] * np.sqrt(periods_per_year)
        )
        # RASResult 给出调整后的值，不提供 p 值，因此 RAS 调整没有对应的 p 值可展示。
        out["ras_pvalue"] = None
    except _ESTIMATOR_ERRORS as exc:
        warnings.warn(f"ras_sharpe_adjustment failed for {leader_hash}: {exc}", stacklevel=2)
        out["ras_complexity"] = None
        out["ras_n_strategies"] = float(k_trials)
        out["ras_leader"] = None
        out["ras_pvalue"] = None

    # 相对于基准的 Reality Check（可选）。compute_reality_check 在本模块上方定义，
    # 因此无需自导入。
    out["reality_check_pvalue"] = None
    out["reality_check_statistic"] = None
    out["reality_check_k"] = None
    if baseline_returns is not None:
        try:
            challenger_returns = {name: trial_matrix[:, i] for i, name in enumerate(trial_names)}
            rc = compute_reality_check(challenger_returns, baseline_returns)
            if rc:
                out["reality_check_pvalue"] = float(rc.get("reality_check_pvalue", float("nan")))
                out["reality_check_statistic"] = float(
                    rc.get("reality_check_statistic", float("nan"))
                )
                out["reality_check_k"] = float(rc.get("k_strategies", k_trials))
        except _ESTIMATOR_ERRORS as exc:
            warnings.warn(f"reality_check failed for {leader_hash}: {exc}", stacklevel=2)

    # PBO——基于逐折 Sharpe 矩阵执行 CSCV（可选）。库中的 compute_pbo
    # 需要一对形状为 (n_combinations, K) 的 IS/OOS Sharpe 矩阵；
    # 此处只有 OOS 折矩阵，因此本地构造 CSCV 划分：
    # 对每一种将折均衡分为 IS/OOS 两半的方式，
    # IS 行是所选 IS 折的平均 Sharpe，
    # OOS 行是其补集的平均 Sharpe。
    out["pbo"] = None
    out["pbo_n_combinations"] = None
    out["pbo_median_oos_rank"] = None
    out["pbo_mean_degradation"] = None
    out["pbo_n_folds"] = None
    if fold_returns_by_hash is not None:
        try:
            from ml4t.diagnostic.evaluation.stats import compute_pbo

            fold_names = [n for n in trial_names if n in fold_returns_by_hash]
            if len(fold_names) >= 2:
                fold_sharpes = np.array(
                    [fold_returns_by_hash[n] for n in fold_names], dtype=np.float64
                ).T  # (n_folds, K)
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
    """根据 (n_folds, K) 输入构造 CSCV 的样本内（IS）和样本外（OOS）Sharpe 矩阵。

    枚举每一种 ``C(n_folds, n_folds // 2)`` 样本内折选择，并与其补集配对。对每个划分，IS 行为所选 IS 折的平均 Sharpe，OOS 行为其余折的平均 Sharpe。
    返回两个形状均为 ``(n_combinations, K)`` 的数组，可传入 :func:`ml4t.diagnostic.evaluation.stats.compute_pbo`。

    划分规模：

    - ``n_folds`` 为偶数：IS 与 OOS 均含 ``n_folds // 2`` 个折，即标准 CSCV 的均衡分半设置。
    - ``n_folds`` 为奇数：IS 含 ``n_folds // 2`` 个折，OOS 含 ``n_folds - n_folds // 2`` 个折（多一个）；划分*不均衡*。PBO 的解释仍然成立
      （IS 表现最佳的变体在 OOS 中低于中位数的过拟合概率），但 OOS 平均了更多折，因此其抽样方差低于 IS。若调用方要求严格均衡的两半，应在调用前丢弃一个折。

    当 ``n_folds=1`` 时返回空数组，因为此时 PBO 未定义。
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
    """计算 (n_periods, k_variants) 矩阵每列的年化 Sharpe。"""
    mu = matrix.mean(axis=0)
    sigma = matrix.std(axis=0, ddof=1)
    sigma = np.where(sigma > 1e-12, sigma, np.nan)
    return mu / sigma * np.sqrt(periods_per_year)


def _sortino(arr: np.ndarray, periods_per_year: float) -> float:
    """计算群体 leader 的 Sortino 比率，口径与 `_sample_stats` 报告的相同。

    此文件过去计算过三种下行偏差：所有期间的亏损幅度、仅负收益的均方根，以及负收益围绕其自身均值的标准差。只有第一种才是引擎写入
    `backtest_metrics.sortino` 的 Sortino 比率；用另两种方式计算的 `leader_sortino` 无法与旁边显示的数值比较。
    """
    if arr.size < 2:
        return float("nan")
    mu = float(np.mean(arr))
    dsd = float(np.sqrt(np.mean(np.minimum(arr, 0.0) ** 2)))
    if dsd <= 1e-12:
        return float("nan")
    return mu / dsd * float(np.sqrt(periods_per_year))


__all__ = [
    "STAGE_BASELINE",
    "STAGE_CARRIER_BLOCK",
    "carried_blocks",
    "STAGE_SEQUENCE",
    "descends_from",
    "SIGNAL_BASELINE_BY_CASE_STUDY",
    "resolve_block_length",
    "compute_backtest_uncertainty",
    "compute_paired_uncertainty",
    "compute_independent_diff_uncertainty",
    "compute_selection_adjustment",
    "compute_cohort_metrics",
    "PER_PERIOD_SHARPE_FIELDS",
    "annualize_per_period_sharpe_fields",
    "load_daily_returns_with_timestamp",
    "compute_reality_check",
    "load_daily_returns",
]
