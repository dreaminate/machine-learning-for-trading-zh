"""回测执行核心——引擎优先，供 demo 和 sweep 笔记本共同使用。

本模块提供单一的 ``run_backtest()`` 函数，用于：
1. 通过 strategy_spec["signal"] 将预测转换为目标权重
2. 分派到引擎路径或向量化路径
3. 可选地将结果登记到 registry.db
4. 返回统一的结果对象

关键不变量是：**sweep 笔记本调用的函数与 demo 笔记本相同**。扫描流程没有单独的向量化重实现。

用法::

    from case_studies.utils.backtest_runner import run_backtest

    result = run_backtest(
        case_study="etfs",
        prediction_hash="abc123",
        strategy_spec=spec,
        prices=prices,
        predictions=predictions,
    )
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any, cast
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from case_studies.utils.backtest_loaders import (
    declared_rebalance_step,
    get_backtest_config,
)
from case_studies.utils.backtest_presets import (
    apply_calendar_session_enforcement,
    ensure_backtest_spec,
    is_backtest_spec,
    runtime_backtest_config,
    strategy_view,
)
from case_studies.utils.signals import build_target_weights_from_config
from case_studies.utils.warning_policy import warn_the_reader

# ---------------------------------------------------------------------------
# 用于 Sharpe 年化的每年周期数
# ---------------------------------------------------------------------------

# 注意：此处曾有一张 `cadence -> periods_per_year` 对照表。它造成了实际缺陷：假设每条收益观测对应一个再平衡周期，
# 但对于低频再平衡、每日按市值计价的案例研究，这一假设不成立。实测网格频率：sp500_options 和
# nasdaq100_microstructure 尽管分别采用周频批次和日内信号，仍为 252/年；月度再平衡的 etfs 也是 252/年。
# 应使用下方的 `resolve_periods_per_year` 进行年化；它会读取声明值
# `evaluation.periods_per_year`，并与当前网格进行核对。


def observed_periods_per_year(daily_returns) -> float:
    """收益数据帧的采样频率；若无法测量则返回 0.0。

    用行数除以经过的时间跨度回答的是另一个问题——数据帧覆盖自身窗口的密度——并会把中间缺失六个月的日频序列
    误读成每周两次。年化所需的是相邻观测之间的间隔，因此应基于该序列的典型间隔估算采样频率，并从计数和时间跨度中
    同时剔除远长于典型间隔的缺口。

    工作日网格的间隔为一天，跨周末则为三天，二者都在截断范围内，因此结果接近 252。每隔五个交易时段抽稀一次的
    网格，其间隔始终约为七天，结果接近 52。退市缺口或市场停牌不会拖低采样频率，而会从时间跨度中剔除。
    """
    n = len(daily_returns)
    if n <= 2:
        return 0.0
    all_ts = daily_returns["timestamp"].unique().sort()
    # `total_seconds()` 返回整秒，因此不足一秒的间隔会被截断为 0，并被下方筛选删除。此处之所以安全，是因为调用所使用的
    # 网格，而不是因为该单位本身安全：案例研究评估的最细收益网格为分钟级，因此最小真实间隔是 60 秒。若有路径开始按秒
    # 评估，这一假设就会失效；而且会静默失败——所有间隔都变为零，数组被清空，返回 0.0，随后
    # `reconcile_periods_per_year` 仍保留声明常量，却没有说明原因。届时应改用 `dt.total_nanoseconds()`，而不是放宽筛选。
    # 2026-09-10 在 03_market_microstructure/04_itch_order_lifecycle_analysis 背后的扫描中发现此问题：同一对调用将所有
    # 亚秒级订单生命周期都归零，随后整组数据被丢弃。
    gaps = all_ts.diff().drop_nulls().dt.total_seconds().to_numpy().astype(float)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return 0.0

    typical = float(np.median(gaps))
    if typical <= 0:
        return 0.0
    kept = gaps[gaps <= 5.0 * typical]
    if kept.size == 0:
        return 0.0

    span_years = float(kept.sum()) / (365.25 * 86400)
    return kept.size / span_years if span_years > 0.01 else 0.0


def reconcile_periods_per_year(declared: int, daily_returns, *, case_study: str = "") -> int:
    """除非现有数据帧与声明值明显矛盾，否则保留已声明的因子。

    已声明的 `evaluation.periods_per_year` 是权威值：它描述注册收益网格采用的口径，使用该值能使各项指标沿用流水线其余部分
    共用的整数因子。但它是案例研究常量，且有一条路径会写出与之不符的网格。向量化路径会先将预测抽稀到再平衡日期再汇总；
    因此，当 `sp500_options` 的 rebalance_step 为 5 时，日频预测网格每年约剩 74 行，而声明值为 252。

    覆盖只能向一个方向进行，因为只有抽稀会使写出的网格偏离已声明口径，而且抽稀只会让网格变粗。因此，若数据帧的频率
    *高于*声明值，并不能证明声明值错误——案例研究仍声明 252 的日内网格，只说明 setup.yaml 尚未更新；不应通过乘以 139 的
    平方根来夸大 Sharpe。此时仍使用声明值，并在日志中说明。

    粗频率一侧预留两倍余量，可使节假日和不完整年份仍采用声明值，同时依然能捕捉抽稀——抽稀按再平衡步长将网格变粗，
    因而会明显超出该余量。
    """
    import logging

    observed = observed_periods_per_year(daily_returns)
    if not observed or not declared:
        return declared or int(observed) or 252

    ratio = observed / declared
    if ratio > 2.0:
        logging.getLogger(__name__).warning(
            "%s: return grid is %.1f obs/yr, finer than the %d declared in setup.yaml. "
            "Annualizing at the declared value; declare the grid's own frequency if "
            "this case study writes intraday returns.",
            case_study or "backtest",
            observed,
            declared,
        )
        return declared
    if ratio >= 0.5:
        return declared

    logging.getLogger(__name__).warning(
        "%s: return grid is %.1f obs/yr but setup.yaml declares %d; annualizing at "
        "the observed rate. Thinning to rebalance dates is the usual cause.",
        case_study or "backtest",
        observed,
        declared,
    )
    return int(observed)


def resolve_periods_per_year(case_study: str, daily_returns) -> int:
    """为每次回测统一解析收益序列的年化因子。

    所有对已登记收益网格进行年化的路径都经过此函数，因此整体指标、逐折指标和回填结果不会对同一数据帧采用不同口径。
    """
    from case_studies.utils.uncertainty import periods_per_year_from_setup

    try:
        declared = int(periods_per_year_from_setup(case_study))
    except (FileNotFoundError, KeyError):
        declared = 0

    return reconcile_periods_per_year(declared, daily_returns, case_study=case_study)


def overall_periods_per_year(case_study: str | None, calendar: str, daily_returns) -> int:
    """计算完整窗口回测的年化口径，与生成结果的引擎无关。

    引擎路径过去会读取交易所日历；对所有股票市场都返回约 252，因此与月频案例研究相差 21 倍，也与其自身逐折指标不一致。
    现在，指定案例研究后各处都采用相同解析方式；只有调用方未指定案例研究、因而没有声明值可读时，才使用交易所日历。
    """
    if case_study:
        return resolve_periods_per_year(case_study, daily_returns)
    return calendar_periods_per_year(calendar)


# 日历名称 → exchange_calendars 的 MIC 代码
_CALENDAR_TO_XCAL: dict[str, str] = {
    "NYSE": "XNYS",
    "CME": "us_futures",
    "FX": "24/5",
    "crypto": "24/7",
}

# 日历交易时段计数缓存
_calendar_ppy_cache: dict[str, int] = {}


def calendar_periods_per_year(calendar: str) -> int:
    """使用 exchange_calendars 获取某日历每年的交易日数。

    计算 10 年窗口（2015-2024）内的平均交易时段数，并缓存结果。
    """
    if calendar in _calendar_ppy_cache:
        return _calendar_ppy_cache[calendar]

    xcal_name = _CALENDAR_TO_XCAL.get(calendar, calendar)

    try:
        import exchange_calendars as xcals

        cal = xcals.get_calendar(xcal_name)
        total = sum(
            len(cal.sessions_in_range(f"{y}-01-01", f"{y}-12-31")) for y in range(2015, 2025)
        )
        ppy = round(total / 10)
    except Exception:
        # exchange_calendars 不可用或日历未知时回退
        ppy = 252

    _calendar_ppy_cache[calendar] = ppy
    return ppy


# ---------------------------------------------------------------------------
# 通过 ml4t-diagnostic 计算投资组合指标
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 破产：账户耗尽资本时停止
# ---------------------------------------------------------------------------

# 破产路径报告什么，以及为何如此报告。
#
# 多空组合单周期内的亏损可能超过其持有资本：多头腿最大损失为 -100%，但空头腿的损失没有上限；集中做空遇到挤仓时，
# 代价可能超过账户资本。权益穿过零后继续复利，不是把同一亏损放大，而是在计算另一种量。
# 权益变为负值后，`(1 + r)` 会反转所有后续周期的符号，因此标的上涨反而会减少余额；此后的序列已不再是收益序列。
# us_firm_characteristics 注册表的实测结果（2026-09-07）：46 次已登记运行中，周期收益低于 -100%；其中最差的一次
# 报告 Sharpe 1.547、正 CAGR，但总收益为 -202.3。
#
# 引擎没有模拟债权人，因此能表达的最大亏损就是全部资本：会将导致权益穿过零的周期截断为恰好 -100%，之后每个周期均为 0.0，
# 因为已无资本继续交易。这对应问题提供的三种方案中的 "floor equity at zero"。
# 另外两种方案需要案例研究未声明的信息——保证金规则需要维持保证金要求和借款利率；若停止路径却不将权益归零，
# 则会留下一个更短的序列，并被误当成与完整序列相比表现不同。
#
# 停止路径的描述性统计仍然有明确含义：
# `total_return`、`max_drawdown` 和 `cagr` 均为 -1.0；扫描的平均回撤因此回到 [-1, 0] 范围内，而不是二十四个样本中
# 有五个破产成员时报告的 -8.15。风险调整比率则完全不能描述停止后的路径。均值与离散度的比率描述的是仍在继续的过程，
# 而此过程已经结束。因此，这些比率登记为 NULL——`BacktestExplorer.best()` 已将 `sharpe IS NOT NULL` 视为“不可排名”，
# SQL 的 `AVG` 和 `ORDER BY ... DESC` 也会自动排除 NULL。下游无需了解破产语义，也能停止为其排名。
#
# `ruin` 和 `ruin_period` 作为指标登记，而不是身份字段：它们描述运行中发生了什么，而不是请求了什么。
#
# 不可排名值使用 NaN 而非 None，这是为读取方作出的决定，而非指标本身的要求。SQLite 会将 NaN 存为 NULL，因此注册表和所有
# SQL 读取方都会看到预期的“无值”：`ORDER BY sharpe DESC` 将其排在最后，`AVG` 跳过它，十五个 `sharpe IS NOT NULL`
# 筛选会将其排除。若使用 None，笔记本格式化 `f"{sharpe:.3f}"` 时会在距离根因数个栈帧的位置引发 TypeError；NaN
# 会格式化为 `nan`，这正是这些代码应打印的内容。
#
# 代价是 polars 在降序排序时会将 NaN 排在*最前*，因此任何在写入 SQLite 前于内存中对这些字典排序的代码都必须明确规则。
# `rank_returns_on_common_support` 是唯一这样做的地方：它会先转成 null，并传入 `nulls_last=True`。
RUIN_UNRANKABLE_METRICS: tuple[str, ...] = (
    "sharpe",
    "sortino",
    "calmar",
    "omega",
    "stability",
    "tail_ratio",
)


def first_ruin_index(returns) -> int | None:
    """返回累计权益首次降至零或以下的周期索引。

    若权益始终为正，返回 ``None``。函数逐期复利计算净值，沿整条权益曲线检查破产时点。
    若某期收益等于或低于 -100%，则 ``1 + r <= 0``。无论此前盈利多少，原本为正的净值
    乘以这一因子后都会降至零或以下。对于单期亏损严格超过本金的结果，``_run_vectorized``
    会在进入此函数前拒绝该次运行。
    """
    arr = np.asarray(returns, dtype=float)
    if arr.size == 0:
        return None
    equity = np.cumprod(1.0 + arr)
    # 非有限权益表示序列已损坏，而非账户破产；若静默报告为破产，会掩盖数据损坏。此处将其排除，留给下游 `_safe` 处理。
    hit = np.flatnonzero(np.isfinite(equity) & (equity <= 0.0))
    return int(hit[0]) if hit.size else None


def apply_ruin_stop(returns) -> tuple[np.ndarray, int | None]:
    """在使账户权益归零的周期处停止收益序列。

    返回 ``(series, ruin_index)``。破产周期截断为 -1.0，此后的每个周期都设为 0.0。保持偿付能力的序列原样返回，
    ruin_index 为 ``None``。此操作具有幂等性：停止后的序列会返回相同索引且不再改变，因此调用方即使同时对收益数据帧和
    用于计算指标的数组应用此操作，也不会造成二者不一致。
    """
    arr = np.asarray(returns, dtype=float)
    index = first_ruin_index(arr)
    if index is None:
        return arr, None
    stopped = arr.copy()
    stopped[index] = -1.0
    stopped[index + 1 :] = 0.0
    return stopped, index


def stop_returns_at_ruin(
    daily_returns: pl.DataFrame, column: str = "daily_return"
) -> tuple[pl.DataFrame, int | None]:
    """对 ``[timestamp, daily_return]`` 数据帧应用 `apply_ruin_stop`。

    引擎路径还会生成权益曲线、交易日志和成交日志。这些是经纪端实际操作的原始记录，包括导致账户破产的交易，因此刻意
    保持不变：破产停止处理描述的是账户还剩多少权益可以继续复利，并不否认这些成交确实发生过。
    """
    stopped, index = apply_ruin_stop(daily_returns[column].to_numpy())
    if index is None:
        return daily_returns, None
    return daily_returns.with_columns(pl.Series(column, stopped)), index


def _apply_ruin_semantics(
    out: dict[str, float | None], ruin_period: int | None, *, uncertainty_columns: bool = True
) -> dict[str, float | None]:
    """标记 `ruin` / `ruin_period`，并在路径被停止时写入实际报告值。

    这三项描述性指标在此处直接赋值，而不是从诊断库读回。停止后的路径按构造恰好以零权益结束，因此总收益、CAGR 和最大
    回撤确定为 -1.0，而诊断库不一定会给出这些值。若路径在第一个周期就破产，回撤序列会除以为零的运行最大值，结果全为
    NaN，随后由 `_safe` 转为 0.0；单周期路径则会进入调用方的简化分支，其中所有值都是 0.0。两种情况都会报告破产，
    同时回撤值为零。
    """
    out["ruin"] = 0.0 if ruin_period is None else 1.0
    out["ruin_period"] = None if ruin_period is None else float(ruin_period)
    if ruin_period is None:
        return out
    out["total_return"] = -1.0
    out["max_drawdown"] = -1.0
    out["cagr"] = -1.0
    # 对已经终止的路径，所有用于比较路径排名的比率以及围绕这些比率绘制的置信带都没有定义。
    out.update(dict.fromkeys(RUIN_UNRANKABLE_METRICS, float("nan")))
    if uncertainty_columns:
        from case_studies.utils.registry.store import _BACKTEST_UNCERTAINTY_COLUMNS

        out.update(dict.fromkeys(_BACKTEST_UNCERTAINTY_COLUMNS, float("nan")))
    return out


def compute_portfolio_metrics(
    returns: np.ndarray,
    *,
    periods_per_year: int = 252,
    case_study: str | None = None,
    label: str | None = None,
    uncertainty: bool = True,
    uncertainty_n_boot: int = 1000,
    uncertainty_seed: int = 0,
    trim_leading_zeros: bool = False,
) -> dict[str, float | None]:
    """使用 ml4t-diagnostic 计算投资组合指标。

    使用经过验证的库实现，替代手工计算 Sharpe、回撤等指标的代码。当 ``uncertainty=True``（默认值）时，返回字典还会包含
    区块自助法置信区间、Lo/LdP-2025 Sharpe 标准误、年化收益的 Newey-West HAC 标准误和 PSR p 值；这些结果由
    :func:`case_studies.utils.uncertainty.compute_backtest_uncertainty` 计算。

    参数
    ----------
    returns : np.ndarray
        周期收益数组（日频或每次再平衡一次）。
    periods_per_year : int
        年化因子（日频为 252，周频为 52 等）。
    case_study, label : optional
        供区块长度解析器使用，以从 setup.yaml 读取 rebalance_step。
    uncertainty : bool, default True
        若为 False，则跳过自助法（供扫描内部循环使用的快速路径）。
    uncertainty_n_boot, uncertainty_seed : int
        自助法配置。
    trim_leading_zeros : bool, default False
        旧版的首个非零值之前数据剔除选项。保留它以兼容传入非规范化收益序列的调用方（例如未按规范窗口切片的原始引擎输出）。
        生产调用方（``_run_engine`` 和改造流水线）会传入 ``False``，因为它们先按规范的 (cs, label, split) 窗口切片，
        从而保留窗口开头真实的“无交易”日期，将其视为合法的零收益周期，而不是剔除掉。

    返回值
    -------
    dict[str, float | None]
        指标名 → 数值。键与现有 backtest_metrics schema 一致；当 ``uncertainty=True`` 时增加不确定性列，并增加 ``ruin`` 和
        ``ruin_period``。破产后停止的路径，其所有排名指标和不确定性列均为 ``None``；参见
        ``RUIN_UNRANKABLE_METRICS``。
    """
    from ml4t.diagnostic.evaluation import PortfolioAnalysis

    if trim_leading_zeros and len(returns) > 0:
        nonzero = np.flatnonzero(np.asarray(returns) != 0.0)
        if len(nonzero) > 0:
            returns = returns[nonzero[0] :]

    # 在任何指标计算之前，先在权益穿过零的周期处停止路径。停止路径会报告哪些指标及原因，见上方 RUIN_UNRANKABLE_METRICS。
    returns, ruin_period = apply_ruin_stop(returns)

    if len(returns) < 2:
        return _apply_ruin_semantics(
            {
                "sharpe": 0.0,
                "sortino": 0.0,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "cagr": 0.0,
                "calmar": 0.0,
                "volatility": 0.0,
                "win_rate": 0.0,
                "omega": 0.0,
                "var_95": 0.0,
                "cvar_95": 0.0,
                "stability": 0.0,
                "skewness": 0.0,
                "kurtosis": 0.0,
                "tail_ratio": 0.0,
                "n_periods": int(len(returns)),
            },
            ruin_period,
            uncertainty_columns=False,
        )

    analysis = PortfolioAnalysis(returns=returns, periods_per_year=periods_per_year)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Precision loss occurred in moment calculation",
            category=RuntimeWarning,
        )
        pm = analysis.compute_summary_stats()

    def _safe(v: float) -> float:
        """规范化指标值：处理复数、无穷值和 NaN。"""
        if isinstance(v, complex):
            v = v.real
        if not np.isfinite(v):
            return 0.0
        return float(v)

    out = {
        "sharpe": _safe(pm.sharpe_ratio),
        "sortino": _safe(pm.sortino_ratio),
        "total_return": _safe(pm.total_return),
        "max_drawdown": _safe(pm.max_drawdown),
        "cagr": _safe(pm.annual_return),
        "calmar": _safe(pm.calmar_ratio),
        "volatility": _safe(pm.annual_volatility),
        "win_rate": _safe(pm.win_rate),
        "omega": _safe(pm.omega_ratio),
        "var_95": _safe(pm.var_95),
        "cvar_95": _safe(pm.cvar_95),
        "stability": _safe(pm.stability),
        "skewness": _safe(pm.skewness),
        "kurtosis": _safe(pm.kurtosis),
        "tail_ratio": _safe(pm.tail_ratio),
        "n_periods": int(len(returns)),
    }

    out = _apply_ruin_semantics(out, ruin_period)
    if ruin_period is not None:
        return out

    if uncertainty and len(returns) >= 4:
        try:
            from case_studies.utils.uncertainty import compute_backtest_uncertainty

            unc = compute_backtest_uncertainty(
                returns,
                periods_per_year=periods_per_year,
                case_study=case_study,
                label=label,
                n_boot=uncertainty_n_boot,
                seed=uncertainty_seed,
            )
            out.update(unc)
        except Exception as exc:  # pragma: no cover - never block point estimates
            warnings.warn(
                f"compute_backtest_uncertainty failed: {exc}; point metrics returned without CIs",
                stacklevel=2,
            )

    return out


# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------


@dataclass
class BacktestRunResult:
    """引擎路径和向量化路径共用的统一结果对象。"""

    daily_returns: pl.DataFrame  # [timestamp, daily_return]
    metrics: dict[str, float]
    strategy_spec: dict
    prediction_hash: str
    backtest_hash: str | None = None
    # 仅供引擎路径使用的字段
    engine_result: Any = None  # 来自 ml4t-backtest 的 BacktestResult
    weights: pl.DataFrame | None = None
    execution_mode: str = "engine"


# ---------------------------------------------------------------------------
# 风险控制触发次数
# ---------------------------------------------------------------------------

# 这些是引擎能够构造、也因此能够计数的控制项。
# 名称对应 spec 在 `strategy.risk` 下声明的 `type` 值。
RISK_POSITION_RULE_TYPES = ("stop_loss", "trailing_stop", "time_exit")
RISK_PORTFOLIO_LIMIT_TYPES = ("max_drawdown", "daily_loss")
RISK_CONTROL_TYPES = RISK_POSITION_RULE_TYPES + RISK_PORTFOLIO_LIMIT_TYPES


class RiskTriggerLog:
    """统计每项已声明风险控制在单次回测中的触发次数。

    从未触发的风险覆盖层，过去无法与未安装的覆盖层区分，二者含义却截然相反。注册表此前只记录了 `num_trades` 和表现指标，
    没有其他信息，因此读者比较覆盖层与其所应用策略时，可以从差异推断“控制项曾触发”，却无法从指标相同推断任何结论：
    止损可能在下一次再平衡本来也会平仓时提前关闭仓位，交易次数便保持不变。`rules/notebook-standards.md` 的 C17 记录了
    这一隐患：56 条已登记的 `crypto_perps_funding/16_risk_management` 结果，其 Sharpe、回撤和交易次数与未保护组合
    逐位相同，因为配置声明控制项的结构不是引擎读取的结构，因此实际上没有安装任何控制项。

    因此，计数可以区分三种状态，而此前缺少的是第三种：

    * 未声明——每项计数均为 ``None``，表示“没有覆盖层”；
    * 已声明但从未触发——``0``；
    * 已声明且触发——记录触发次数。

    第四种状态是已声明、但无法在当前执行路径安装；它不会被记录，因为这种情况会直接拒绝运行。将一条记录命名为该路径无法应用
    的控制项，正是 C17 所述的故障。

    计数按控制项*类型*汇总，而非按每项声明分别统计：同一 spec 中的两个止损共享一个键，其触发次数会相加。当前代码树中的
    每个扫描都为每次回测声明一个控制项，因此目前没有读者会遇到这种区别。
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    def declare(self, control: str) -> None:
        """记录该控制项已安装，即使它尚未触发。"""
        self._counts.setdefault(control, 0)

    def record(self, control: str, n: int = 1) -> None:
        self._counts[control] = self._counts.get(control, 0) + n

    def as_metrics(self) -> dict[str, float | None]:
        """每种控制项类型占一个登记列，另有总计列。

        未声明任何控制项时，每列均为 ``None``，因此 NULL 表示“此处没有覆盖层”，而不是“未测量”。
        """
        if not self._counts:
            return {"risk_triggers": None} | {
                f"risk_triggers_{name}": None for name in RISK_CONTROL_TYPES
            }
        return {"risk_triggers": float(sum(self._counts.values()))} | {
            f"risk_triggers_{name}": (float(self._counts[name]) if name in self._counts else None)
            for name in RISK_CONTROL_TYPES
        }


class _CountedPositionRule:
    """委托给仓位规则，并统计其产生的退出次数。

    通过结构适配，而非继承：``ml4t.backtest.risk.PositionRule`` 是 Protocol，``RuleChain`` 是基于 ``rules`` 的普通
    dataclass，因此实现 ``evaluate`` 的包装器可以像实际规则一样参与组合。

    只统计退出操作——``EXIT_FULL`` 和 ``EXIT_PARTIAL``。``HOLD`` 和 ``ADJUST_STOP`` 不算触发：移动止损水平表示控制项已
    工作，但没有作用于持仓；若将其计数，就会把未平仓的规则报告为扫描中最活跃的规则。ml4t-backtest 0.1.3 中没有规则会返回
    ``ADJUST_STOP``，此处排除它是为之后新增的规则预留。
    """

    def __init__(self, rule, control: str, log: RiskTriggerLog) -> None:
        self._rule = rule
        self._control = control
        self._log = log
        log.declare(control)

    def evaluate(self, state):
        from ml4t.backtest.risk import ActionType

        action = self._rule.evaluate(state)
        if action.action in (ActionType.EXIT_FULL, ActionType.EXIT_PARTIAL):
            self._log.record(self._control)
        return action


def _counted_portfolio_limit(limit, control: str, log: RiskTriggerLog):
    """包装组合限额，使每次违规*过程*只计数一次。

    ``RiskManager.update`` 会在每根 bar 上重新检查所有限额并返回当前违规项，因此已暂停交易的组合在后续每根 bar 上都会再次违规。
    若全部计数，会把一次因回撤触发的交易暂停报告成数百次触发。这里只在从未违规转为违规的上升沿计数。
    """
    from ml4t.backtest.risk import PortfolioLimit

    class _CountedPortfolioLimit(PortfolioLimit):
        def __init__(self) -> None:
            self._limit = limit
            self._breached = False
            log.declare(control)

        def check(self, state):
            result = self._limit.check(state)
            breached = bool(result.breached)
            if breached and not self._breached:
                log.record(control)
            self._breached = breached
            return result

    return _CountedPortfolioLimit()


def _target_weights_by_timestamp(
    weights: pl.DataFrame,
) -> dict[date | datetime, dict[str, float]]:
    """构造按时间戳和标的排序的确定性引擎目标。"""
    duplicate_count = weights.select(pl.struct("timestamp", "symbol").is_duplicated().sum()).item()
    if duplicate_count:
        raise ValueError(
            f"Target weights contain {duplicate_count} duplicate timestamp-symbol rows"
        )
    targets: dict[date | datetime, dict[str, float]] = {}
    for row in weights.sort("timestamp", "symbol").iter_rows(named=True):
        timestamp = row["timestamp"]
        if timestamp not in targets:
            targets[timestamp] = {}
        targets[timestamp][row["symbol"]] = row["weight"]
    return targets


def _engine_timestamp(
    value: object,
    *,
    feed_is_date: bool,
    feed_timezone: str | None,
    configured_timezone: str,
) -> date | datetime:
    if feed_is_date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        raise TypeError(f"engine target timestamp must be date-like, got {type(value).__name__}")
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, date):
        timestamp = datetime.combine(value, time.min)
    else:
        raise TypeError(f"engine target timestamp must be date-like, got {type(value).__name__}")
    if feed_timezone is not None:
        zone = ZoneInfo(feed_timezone)
        return (
            timestamp.replace(tzinfo=zone)
            if timestamp.tzinfo is None
            else timestamp.astimezone(zone)
        )
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(ZoneInfo(configured_timezone)).replace(tzinfo=None)
    return timestamp


# ---------------------------------------------------------------------------
# 预计算权重（供风险扫描复用）
# ---------------------------------------------------------------------------


def precompute_weights(
    predictions: pl.DataFrame,
    strategy_spec: dict,
    prices: pl.DataFrame,
    *,
    label: str = "",
    case_study: str = "",
    prediction_hash: str | None = None,
    conformal_widths: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """根据策略 spec 计算资产配置权重，不运行引擎。

    用于避免 Ch19 风险扫描中重复计算 MVO/HRP；该扫描会将同一组配置权重与不同风险覆盖层组合测试。

    ``conformal_weighted`` 配置方法需要 ``prediction_hash``（会据此加载该预测的 conformal 区间宽度）；其他方法会忽略它。

    返回值
    -------
    pl.DataFrame
        可供 ``run_backtest(precomputed_weights=...)`` 使用的权重 [timestamp, symbol, weight]。
    """
    predictions = normalize_prediction_columns(predictions)
    strategy = strategy_view(strategy_spec)
    signal_config = strategy["signal"]
    rebal_spec = strategy.get("rebalance", {})
    # 必须在排名之前缩减，不能等到完成资产配置之后再缩减。`run_backtest` 会先缩减传入的预测，再进行排名；自带权重的调用方也必须在同一阶段缩减，
    # 否则两条路径会在同一身份下构造出不同投资组合。对已计算完成的权重再缩减，并不等同于此前缩减，甚至比不缩减更糟：
    # 若 `top_k=2` 先选出 A 和 B，再删除 B，组合就会有一半资金闲置；若先缩减，则会按预期权重选出 A 和 C。
    predictions = apply_traded_universe(predictions, prices, signal_config, case_study=case_study)
    weights = build_target_weights_from_config(predictions, signal_config)
    alloc_spec = strategy.get("allocation")
    if alloc_spec:
        cadence = strategy.get("rebalance", {}).get("cadence", "")
        weights = _apply_allocation(
            weights,
            predictions,
            prices,
            alloc_spec,
            cadence=cadence,
            label=label,
            case_study=case_study,
            prediction_hash=prediction_hash,
            conformal_widths=conformal_widths,
            rebalance_step=rebal_spec.get("step"),
        )
    return weights


# ---------------------------------------------------------------------------
# 策略 spec 构造
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 预测规范化
# ---------------------------------------------------------------------------


def normalize_prediction_columns(df: pl.DataFrame) -> pl.DataFrame:
    """将预测列规范化为标准结构 [timestamp, symbol, y_score, ...]。"""
    renames = {}

    # 时间列：date → timestamp
    if "timestamp" not in df.columns and "date" in df.columns:
        renames["date"] = "timestamp"

    # 实体列：asset/product/stock_id/entity → symbol
    if "symbol" not in df.columns:
        for col in ("asset", "product", "stock_id", "entity"):
            if col in df.columns:
                renames[col] = "symbol"
                break

    # 分数列
    if "y_score" not in df.columns:
        if "prediction" in df.columns:
            renames["prediction"] = "y_score"

    if "y_true" not in df.columns and "actual" in df.columns:
        renames["actual"] = "y_true"
    if "fold_id" not in df.columns and "fold" in df.columns:
        renames["fold"] = "fold_id"

    if renames:
        df = df.rename(renames)

    # 转换类型
    if "timestamp" in df.columns:
        ts_dtype = df.schema["timestamp"]
        if ts_dtype == pl.Date:
            df = df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        elif ts_dtype in (pl.String, pl.Utf8):
            df = df.with_columns(pl.col("timestamp").str.to_datetime().cast(pl.Datetime("us")))
        elif hasattr(ts_dtype, "time_zone") and ts_dtype.time_zone:
            df = df.with_columns(pl.col("timestamp").dt.replace_time_zone(None))

    if "symbol" in df.columns and df.schema["symbol"] != pl.String:
        df = df.with_columns(pl.col("symbol").cast(pl.String))

    return df


# 对分类标签及其连续收益对应标签之间 (timestamp, symbol) 联接缺失采用容错上限。null 比例超过 10% 表示两个标签 parquet
# 重新生成时不匹配（而非源数据稀疏），因此会升级为硬错误，而不是静默地从回测中丢弃记录。在确实存在高 null 比例的场景下，
# 调用方可以通过 ``substitute_continuous_return_for_classification`` 的 ``max_null_rate`` 参数覆盖。
_MAX_NULL_RATE = 0.10

# 标的 ID 列可能使用的 Polars 整数 dtype（例如 us_firm 的 ``stock_id``）。
# ``_align_symbol_dtype`` 用这些类型检测数值类型与字符串类型不匹配。
_INT_SYMBOL_DTYPES = (
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
)


def _align_symbol_dtype(
    target: pl.DataFrame,
    other: pl.DataFrame,
    *,
    case_study: str,
    target_side: str,
    other_side: str,
) -> pl.DataFrame:
    """将 ``other['symbol']`` 转换为 ``target['symbol'].dtype``；不兼容时明确报错。

    将包含真实股票代码（例如 ``"AAPL"``）的字符串列转换为整数时，Polars 会引发 ``InvalidOperationError``；
    错误信息既不说明案例研究，也不说明列的来源，难以诊断。此辅助函数会先检测 pl.Utf8 ↔ 整数类型不匹配，
    在转换前抛出包含上下文的错误；对于兼容情况（类型相同或同类转换）则保持原有行为。
    """
    target_dtype = target["symbol"].dtype
    other_dtype = other["symbol"].dtype
    if other_dtype == target_dtype:
        return other
    target_is_int = target_dtype in _INT_SYMBOL_DTYPES
    other_is_str = other_dtype in (pl.Utf8, pl.String)
    other_is_int = other_dtype in _INT_SYMBOL_DTYPES
    target_is_str = target_dtype in (pl.Utf8, pl.String)
    if target_is_int and other_is_str:
        # 探测转换结果：每个值都必须能解析为目标整数 dtype。
        try:
            return other.with_columns(pl.col("symbol").cast(target_dtype))
        except Exception as exc:  # noqa: BLE001 — 暴露 Polars 含糊不清的错误信息
            raise TypeError(
                f"_align_symbol_dtype: incompatible symbol representations for "
                f"case_study={case_study!r}: {target_side}.symbol is "
                f"{target_dtype} (numeric ids) but {other_side}.symbol is "
                f"{other_dtype} (likely tickers, not parseable as integer). "
                f"Underlying Polars error: {exc}"
            ) from exc
    if other_is_int and target_is_str:
        return other.with_columns(pl.col("symbol").cast(target_dtype))
    # 同类转换（例如 Int32 → Int64、Utf8 → String 别名）。
    return other.with_columns(pl.col("symbol").cast(target_dtype))


def substitute_continuous_return_for_classification(
    predictions: pl.DataFrame,
    case_study: str,
    label: str,
    *,
    max_null_rate: float = _MAX_NULL_RATE,
) -> pl.DataFrame:
    """对分类标签，将二元 y_true 替换为对应的连续收益。

    向量化回测计算 ``gross_ret = weight * y_true``。回归标签的 y_true 是前向收益；分类标签（fwd_class_*、
    fwd_dir_*）的 y_true 是二元类别指示，因此乘积只表示按仓位加权的准确率近似值，而非经济损益。这里会将 y_true
    替换为 setup.yaml::labels.classification_eval_label 中声明的连续收益。

    若 ``label`` 未注册为分类目标，则原样返回预测（即回归标签直接通过）。
    """
    if not label:
        return predictions
    from pathlib import Path as _Path

    import yaml as _yaml

    from utils import CASE_STUDIES_DIR

    setup_path = _Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml"
    if not setup_path.exists():
        return predictions
    setup = _yaml.safe_load(setup_path.read_text())
    mapping = (setup.get("labels") or {}).get("classification_eval_label") or {}
    if label not in mapping:
        return predictions

    eval_label = str(mapping[label])
    # 使用 `get_case_study_dir`，而不是 `CASE_STUDIES_DIR`。上面的 setup 文件属于配置，存放在代码仓库中；标签 parquet
    # 是生成产物，存放于 `ML4T_OUTPUT_DIR` 指定的位置，其他读取器也都从该位置解析。若从 checkout 读取，只有当产物恰好
    # 与源码放在一起时此路径才有效：在输出隔离模式下运行，会因刚生成的标签文件而触发 FileNotFoundError。
    # CI 在 `crypto_perps_funding` 13_backtest 中测得此问题：首次遇到分类标签 `fwd_dir_8h` 时，会在
    # /app/case_studies/... 下查找 `fwd_ret_8h.parquet`，但标签实际位于隔离的输出根目录。
    from utils.paths import get_case_study_dir as _case_dir

    eval_path = _case_dir(case_study) / "labels" / f"{eval_label}.parquet"
    if not eval_path.exists():
        raise FileNotFoundError(
            f"Continuous-return label {eval_label!r} expected at {eval_path} "
            f"for classification label {label!r} but not found. Required so the "
            f"vectorized backtest can compute economic P&L instead of weight × binary."
        )
    eval_df = pl.read_parquet(eval_path).select(["timestamp", "symbol", eval_label])

    # 在左连接前检查并去重 eval_df 的连接键。连续收益 parquet 中重复的 (timestamp, symbol) 行会静默扩增
    # ``predictions``，使下游 weight × y_true 产生错误但看似合理的 P&L；这正是此函数要防止的分类路径故障。
    eval_h0 = eval_df.height
    eval_h_uniq = eval_df.unique(subset=["timestamp", "symbol"]).height
    if eval_h_uniq != eval_h0:
        raise ValueError(
            f"substitute_continuous_return_for_classification: continuous-return "
            f"label parquet at {eval_path} has {eval_h0 - eval_h_uniq} duplicate "
            f"(timestamp, symbol) rows ({eval_h_uniq} unique). Re-run the upstream "
            f"label step for case_study={case_study!r} to produce a unique-keyed "
            f"parquet."
        )
    eval_df = eval_df.unique(subset=["timestamp", "symbol"], keep="first")

    # 统一连接键 dtype，使其与已规范化的 predictions 数据帧一致。
    if eval_df["timestamp"].dtype != predictions["timestamp"].dtype:
        if eval_df["timestamp"].dtype == pl.Date:
            eval_df = eval_df.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        eval_df = eval_df.cast({"timestamp": predictions["timestamp"].dtype})
    eval_df = _align_symbol_dtype(
        predictions,
        eval_df,
        case_study=case_study,
        target_side="predictions",
        other_side=f"labels/{eval_label}.parquet",
    )

    pred_h0 = predictions.height
    joined = (
        predictions.drop("y_true")
        .join(eval_df, on=["timestamp", "symbol"], how="left")
        .rename({eval_label: "y_true"})
    )
    # 校验结果高度：``left`` 连接不应产生多于传入左侧数据帧的行数。
    # 这是对上方去重断言的额外保护。
    if joined.height != pred_h0:
        raise RuntimeError(
            f"substitute_continuous_return_for_classification: left join "
            f"changed row count {pred_h0} -> {joined.height} for case_study="
            f"{case_study!r} label={label!r}. eval_df keys are not unique "
            f"on (timestamp, symbol) after dedupe — internal invariant broken."
        )

    n_null = int(joined["y_true"].null_count())
    if n_null > 0:
        n_total = joined.height
        null_rate = n_null / n_total
        # 按设计通过 ``max_null_rate`` 设置容错上限（默认 ``_MAX_NULL_RATE`` = 10%）；超过上限则抛出异常。null 比例 >10%
        # 表示分类标签 parquet 与连续收益 parquet 重新生成时不匹配，而不是源数据稀疏。
        if null_rate > max_null_rate:
            raise ValueError(
                f"substitute_continuous_return_for_classification: "
                f"{n_null}/{n_total} ({null_rate:.2%}) predictions for "
                f"classification label {label!r} have no matching {eval_label!r} "
                f"value after join on (timestamp, symbol); exceeds "
                f"max_null_rate={max_null_rate:.2%}. Null rate above "
                f"{max_null_rate:.0%} indicates a regeneration mismatch "
                f"between the classification and continuous-return label "
                f"parquets; re-run the upstream label step for {case_study!r}."
            )
        warn_the_reader(
            f"{n_null}/{n_total} ({null_rate:.4%}) predictions for classification label "
            f"{label!r} have no matching {eval_label!r} value after join on "
            f"(timestamp, symbol); dropping those rows.",
            source="substitute_continuous_return_for_classification",
            key=(case_study, label, eval_label, n_null, n_total),
        )
        joined = joined.filter(pl.col("y_true").is_not_null())
    return joined


def _apply_cost_feasible_filter(
    predictions: pl.DataFrame,
    case_study: str,
    prediction_hash: str | None,
) -> pl.DataFrame:
    """将预测限制在按拆分冻结的成本可行资产池中。

    从预测集合的注册表记录解析 split；标的列表读取自 ``setup.yaml::universe.cost_feasible.{split}``。
    若无法解析 split 或列表缺失则抛出异常——静默回退到完整资产池会改变已登记的结果。
    """
    from pathlib import Path as _Path

    import yaml as _yaml

    from case_studies.utils.cv_window import lookup_split
    from utils import CASE_STUDIES_DIR

    if not prediction_hash:
        raise ValueError(
            "universe_filter='cost_feasible' requires a prediction_hash to "
            f"resolve the split for case_study={case_study!r}; got none."
        )
    split = lookup_split(case_study, prediction_hash)
    if split not in ("validation", "holdout"):
        raise ValueError(
            f"universe_filter='cost_feasible' could not resolve split for "
            f"prediction_hash={prediction_hash!r} (case_study={case_study!r}); "
            f"lookup_split returned {split!r}. The prediction set must be "
            f"registered with a 'validation' or 'holdout' split first."
        )
    setup = _yaml.safe_load(
        (_Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml").read_text()
    )
    symbols = (((setup.get("universe") or {}).get("cost_feasible")) or {}).get(split)
    if not symbols:
        raise KeyError(
            f"setup.yaml::universe.cost_feasible.{split} missing/empty for "
            f"case_study={case_study!r}; required when "
            f"signal.universe_filter='cost_feasible'."
        )
    filtered = predictions.filter(pl.col("symbol").is_in(list(symbols)))
    if filtered.is_empty() and not predictions.is_empty():
        raise ValueError(
            f"universe_filter='cost_feasible' produced an empty frame for "
            f"case_study={case_study!r} split={split!r}: the prediction set's "
            f"symbols do not intersect the frozen cost-feasible list (e.g. a "
            f"point-in-time ticker mismatch like FB/META). Refusing to run a "
            f"zero-row backtest — same 'no silent fallback' intent as above."
        )
    return filtered


def apply_universe_filter(
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    case_study: str,
    signal_config: dict | None,
    prediction_hash: str | None = None,
) -> pl.DataFrame:
    """回测前按 spec 声明的资产池规则筛选预测。

    当 ``signal_config["universe_filter"] == "liquid"`` 时，该条件对应 sp500_options 成本级联的第 3 级：
    O'Donovan-Yu / Muravyev-Pearson HTM 成本级联会在每个再平衡日期将资产池限制为报价点差最窄的子集。分位数取自
    ``setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile``；价格帧中的点差列为 ``instr_rel_spread``。

    当 ``signal_config["universe_filter"] == "cost_feasible"`` 时（nasdaq100_microstructure），回测会将预测限制到
    ``setup.yaml::universe.cost_feasible.{validation,holdout}`` 中已提交的、按拆分冻结的标的清单。该清单表示成本可行
    资产池——按往返成本筛选出的最低交易成本标的，并严格在每个窗口之前完成测算（无前视——见
    ``build_cost_feasible_universe.py``）；split 通过 ``lookup_split`` 从预测集合的注册表记录解析。与 ``liquid`` 一样，
    回测哈希只包含过滤器*名称*，不包含解析后的标的列表。

    没有适用过滤条件时原样返回预测。此逻辑内置于 ``run_backtest``，因此所有调用方——sweep 笔记本、案例研究的 holdout
    笔记本、临时脚本——都与 sp500_options 专用流水线一样，完全由策略 spec 驱动并使用相同过滤器。
    """
    if not signal_config:
        return predictions
    uf = str(signal_config.get("universe_filter", "")).strip().lower()
    if uf in ("", "full", "none"):
        return predictions
    if uf == "cost_feasible":
        return _apply_cost_feasible_filter(predictions, case_study, prediction_hash)
    if uf != "liquid":
        raise ValueError(
            f"universe_filter={uf!r} not supported. Allowed: 'liquid', 'cost_feasible', or 'full'."
        )
    if "instr_rel_spread" not in prices.columns:
        raise ValueError(
            f"universe_filter='liquid' requires 'instr_rel_spread' on the prices "
            f"frame for case_study={case_study!r}; got columns={list(prices.columns)}."
        )
    # 有意固定使用仓库中的副本，而不是通过 get_case_study_dir/get_htm_cost_cascade 解析：liquid_quantile 并非回测 spec
    # 的一部分，因此不会进入 backtest_hash。若允许实验副本修改它，不同分位数可能会在继承的注册表中碰撞到同一个哈希。
    # 因此，若要让实验可编辑此值，必须先将其接入 strategy.signal 和哈希计算，并移除 sp500_options 的
    # 12_backtest.py 与 13_portfolio_management.py 中硬编码的 LIQUID_QUANTILE 预筛选——这是哈希身份变更，而非配置变更。
    from pathlib import Path as _Path

    import yaml as _yaml

    from utils import CASE_STUDIES_DIR

    setup = _yaml.safe_load(
        (_Path(CASE_STUDIES_DIR) / case_study / "config" / "setup.yaml").read_text()
    )
    cascade = (((setup.get("backtest") or {}).get("sweep") or {}).get("htm_cost_cascade")) or {}
    if "liquid_quantile" not in cascade:
        raise KeyError(
            f"setup.yaml::backtest.sweep.htm_cost_cascade.liquid_quantile missing for "
            f"case_study={case_study!r}; required when signal.universe_filter='liquid'."
        )
    liquid_quantile = float(cascade["liquid_quantile"])

    # 每日相对半点差分位数；并列时使用 rank('min') 打破。
    # 分组前先将 timestamp 降到日期粒度，使提供日内或未规范化日内 bar 的调用方也能按日比较排名，
    # 而不是按每根 bar 排名（与 sp500_options 专用扫描一致）。将 ``(date, symbol)`` 去重为每个
    # (date, symbol) 一行；同一天有多根 bar 时取最小半点差，从而排名分母是标的数而非 bar 数。
    half = (
        prices.select(
            pl.col("timestamp").cast(pl.Date).alias("_date"),
            pl.col("symbol"),
            (pl.col("instr_rel_spread") / 2).alias("_hs"),
        )
        .group_by(["_date", "symbol"])
        .agg(pl.col("_hs").min())
    )
    liquid_keys = (
        half.with_columns(
            (pl.col("_hs").rank("min").over("_date") / pl.col("_hs").count().over("_date")).alias(
                "_q"
            )
        )
        .filter(pl.col("_q") <= liquid_quantile)
        .select([pl.col("_date").alias("timestamp"), pl.col("symbol")])
    )
    if liquid_keys["timestamp"].dtype != predictions["timestamp"].dtype:
        # 预测时间戳通常是午夜的 Datetime("us")；从 Date 转回后，半连接键的类型才能完全一致。
        if predictions["timestamp"].dtype == pl.Datetime("us"):
            liquid_keys = liquid_keys.with_columns(pl.col("timestamp").cast(pl.Datetime("us")))
        else:
            liquid_keys = liquid_keys.cast({"timestamp": predictions["timestamp"].dtype})
    liquid_keys = _align_symbol_dtype(
        predictions,
        liquid_keys,
        case_study=case_study,
        target_side="predictions",
        other_side="prices",
    )
    return predictions.join(liquid_keys, on=["timestamp", "symbol"], how="semi")


# ---------------------------------------------------------------------------
# 回测核心函数
# ---------------------------------------------------------------------------


def resolved_allow_short_selling(
    strategy_spec: dict,
    precomputed_weights: pl.DataFrame | None = None,
) -> bool:
    """返回已解析策略 spec 所决定的账户卖空标志。

    该标志会影响身份，因此只能有一个实现：调用方在将 spec 交给 :func:`run_backtest` 前若先计算哈希，必须通过此函数
    推导该标志，否则哈希所用的 spec 会与实际运行的 spec 不同。
    """
    signal_config = strategy_view(strategy_spec)["signal"]
    allow_short = bool(
        strategy_spec["backtest_config"]["account"].get("allow_short_selling", False)
    ) or bool(signal_config.get("long_short", False))
    allow_short = allow_short or (
        str(signal_config.get("direction", "long_only")).strip().lower() == "short_only"
    )
    if precomputed_weights is not None:
        allow_short = allow_short or bool(precomputed_weights.filter(pl.col("weight") < 0).height)
    return allow_short


def _restore_ruin_nans(metrics: dict) -> dict:
    """将 SQLite 读入时把 NaN 转成的 NULL 恢复为 NaN。

    `compute_portfolio_metrics` 会将停止路径的排名指标报告为 NaN，因此笔记本格式化 `f"{sharpe:.3f}"` 时会打印 `nan`，
    而不是因 None 抛错。SQLite 会将该 NaN 存为 NULL，因此“已完成时跳过”的分支——它从注册表读取指标，而不重新计算——
    会把 None 原样传给同一行代码。于是缓存的破产运行会在相邻代码处失败，而新运行会打印前述缺陷相邻处的结果。

    仅在 `ruin` 表明 NULL 是有意写入时才恢复 NaN。其他情况下，NULL 表示指标从未计算；擅自填入 NaN 会虚构一项并未
    进行的测量。
    """
    if metrics.get("ruin") != 1.0:
        return metrics
    from case_studies.utils.registry.store import _BACKTEST_UNCERTAINTY_COLUMNS

    for name in (*RUIN_UNRANKABLE_METRICS, *_BACKTEST_UNCERTAINTY_COLUMNS):
        if name in metrics and metrics[name] is None:
            metrics[name] = float("nan")
    return metrics


def apply_traded_universe(
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    signal_config: dict | None,
    *,
    case_study: str,
) -> pl.DataFrame:
    """将 *predictions* 缩窄到 spec 声明的本次交易资产池。

     当 ``signal_config`` 未声明 ``traded_universe`` 时，原样返回预测；所有完整运行以及该键出现前写入的 spec 都属于此情况。

     声明代表对面板内容的约定，因此必须对照面板验证，而不能直接信任：此处的摘要和调用方计算哈希时使用的摘要都基于排序后的
     symbol 列表。若面板并非调用方声明的面板，就应停止运行，而不是用描述另一种投资组合的身份登记结果。该键的目的正是
     确保缩减运行不能在使用同一组预测时与完整运行得到相同哈希。

     缩窄操作本身使 ``MAX_SYMBOLS`` 能在向量化路径生效；该路径根据预测计算 ``gross_ret = weight * y_true``，不会读取
     ``prices``。在引擎路径上这几乎是无操作，因为没有价格的标的本来也无法成交；两条路径都执行缩窄，才能确保
     ``n_assets``（笔记本从面板读取它，以判断哪些 ``top_k`` 方案可行）描述的是扫描实际排名的横截面。
    """
    from case_studies.utils.backtest_presets import traded_universe_declaration

    declared = (signal_config or {}).get("traded_universe")
    if not declared:
        return predictions
    if "symbol" not in prices.columns:
        raise ValueError(
            f"{case_study}: the spec declares a traded universe but the price panel has no "
            f"'symbol' column; got columns={list(prices.columns)}"
        )
    panel = traded_universe_declaration(prices)
    if panel["digest"] != declared.get("digest"):
        raise ValueError(
            f"{case_study}: the price panel is not the universe this spec declares. "
            f"Declared {declared.get('n_symbols')} symbols "
            f"(digest {declared.get('digest')}), panel holds {panel['n_symbols']} "
            f"(digest {panel['digest']}). The declaration is part of backtest_hash, so "
            "running against a different panel would register this portfolio under "
            "another one's identity."
        )
    universe = prices.select("symbol").unique()
    if universe["symbol"].dtype != predictions["symbol"].dtype:
        universe = _align_symbol_dtype(
            predictions,
            universe,
            case_study=case_study,
            target_side="predictions",
            other_side="price panel",
        )
    return predictions.join(universe, on="symbol", how="semi")


def warn_if_the_panel_does_not_bound_the_universe(
    predictions: pl.DataFrame, prices: pl.DataFrame, *, case_study: str, label: str
) -> None:
    """当价格面板与向量化运行实际交易的资产池不一致时发出提示。

    向量化路径从预测帧计算 ``gross_ret = weight * y_true``，而 ``prices`` 只用于确定再平衡日历；无论面板包含哪些标的，
    决策日期集合都相同。因此，``load_backtest_prices_for(..., max_symbols=N)`` 只缩减价格帧，不影响其他内容；
    使用缩减后的 ``MAX_SYMBOLS`` 进行预览，得到的就是每次回测成本与生产扫描相同的生产扫描结果。实测
    us_firm_characteristics/11_backtest，2026-08-24：8 个预测 x 4 个方案，在 300 个和 3,708 个标的下的全部
    32 次回测都得到逐位相同的 Sharpe、CAGR 和回撤；用时分别为 21 s 和 19 s。

    此函数只发出警告，不采取行动；引擎无法自行作出此决策。两种可能的处理方式都试过了，但在这里都不正确：

    * **将预测缩减到面板范围**会让交易资产池决定投资组合，却不会把这一变化写入回测身份。调用方在本模块运行前就会计算
      spec 哈希——``us_firm_characteristics/11_backtest.py:273`` 会计算 ``backtest_hash_from_parts`` 并跳过哈希匹配的
      运行——因此缩减后的预览仍会读取完整资产池的结果。在 ``run_backtest`` 中记录资产池为时已晚，且标的数量本身并不代表
      资产池：``{A, B}`` 与 ``{A, C}`` 是不同的投资组合。
    * **拒绝运行**会阻止一个按当前方式合法配置的预览。CI 实测（2026-09-07）：`us_firm_characteristics` 夹具的价格面板
      有 5 个标的，而预测有 20 个标的；拒绝后有四个笔记本失败。

    要解决此问题，调用方必须在计算哈希前将交易资产池写入 spec；这需要修改笔记本。在此之前，该参数在这里不起作用，
    本函数会在出现这种情况时说明。

    这里有意将提示重复两次。调用 ``run_backtest`` 或 ``run_plumbing_test`` 的 35 个笔记本中，有 22 个会在导入时设置
    全局 ``warnings.filterwarnings("ignore")``；统计于 2026-09-07，范围为 ``case_studies/*/[0-9]*.py``：

        cme_futures                    1 of 1    fx_pairs                0 of 5
        etfs                           5 of 5    us_equities_panel       0 of 4
        nasdaq100_microstructure       5 of 5    crypto_perps_funding    1 of 5
        sp500_equity_option_analytics  5 of 5
        us_firm_characteristics        5 of 5

    五个案例研究中的所有回测笔记本都会过滤警告，两个案例研究完全不设过滤；``crypto_perps_funding`` 只过滤
    ``18_holdout_backtest.py``。因此，对七个案例研究中的五个，仅读取警告的诊断信息对读者不可见；本函数也无法知道
    当前笔记本属于七者中的哪一个。（共 195 个带编号的案例研究笔记本中，有 76 个设置了该过滤；递归 grep 还会找到一个
    归档笔记本和你正在读取的这一行，因此该数字会变成 78。）
    ``warnings`` 调用供库调用方和测试读取；print 输出能通过过滤并显示在渲染后的单元格中。它按
    (case study, label, panel width, prediction width) 每种组合只输出一次，因为扫描会对每个方案调用一次 ``run_backtest``，
    否则同一警告会重复数十次。
    """
    if "symbol" not in prices.columns or prices.is_empty() or predictions.is_empty():
        return
    priced = prices.select("symbol").unique()
    if priced["symbol"].dtype != predictions["symbol"].dtype:
        priced = _align_symbol_dtype(
            predictions,
            priced,
            case_study=case_study,
            target_side="predictions",
            other_side="price panel",
        )
    unpriced = predictions.join(priced, on="symbol", how="anti")
    if unpriced.is_empty():
        return
    message = (
        f"{case_study}/{label}: the price panel carries {priced.height} symbols and the "
        f"predictions carry {predictions['symbol'].n_unique()}, {unpriced['symbol'].n_unique()} "
        "of which it cannot price. The vectorized path takes its universe and its P&L from "
        "the predictions, so this run trades every predicted name at the full cost per "
        "backtest and the narrower panel reduces nothing. "
        "TOP_N_PREDICTIONS is the knob that reduces this stage."
    )
    warn_the_reader(
        message,
        source="warn_if_the_panel_does_not_bound_the_universe",
        # 此键的粒度比警告消息更粗；消息中的计数会随调用变化。每个 (case study, label, panel width, prediction width) 组合
        # 只对应一行，而不是扫描中的每个方案各一行。
        key=(case_study, label, priced.height, int(predictions["symbol"].n_unique())),
    )


def run_backtest(
    case_study: str,
    prediction_hash: str,
    strategy_spec: dict,
    *,
    prices: pl.DataFrame,
    predictions: pl.DataFrame,
    label: str = "",
    register: bool = True,
    initial_cash: float = 1_000_000.0,
    calendar: str = "NYSE",
    precomputed_weights: pl.DataFrame | None = None,
    funding_rates: pl.DataFrame | None = None,
    force_rebacktest: bool = False,
    resolved_spec_only: bool = False,
    contract_specs: dict | None = None,
    option_lifecycle: pl.DataFrame | None = None,
) -> BacktestRunResult:
    """回测核心流程：predictions -> weights -> engine/vectorized -> result。

    这是**所有**回测（demo、sweep 和后续章节）的唯一入口。sweep 笔记本会在循环中传入不同的 strategy_specs 调用此函数，
    而不会自行实现回测计算。

    参数
    ----------
    case_study : str
        案例研究标识符（例如 "etfs"）。
    prediction_hash : str
        正在回测的预测集合哈希。
    strategy_spec : dict
        定义身份的配置，包含 signal、execution 和 costs 区块。
    prices : pl.DataFrame
        价格数据 [timestamp, symbol, open, high, low, close, volume]。
    predictions : pl.DataFrame
        预测数据 [timestamp, symbol, y_score, y_true, ...]。
    label : str
        标签名称（向量化模式下用于抽稀）。
    register : bool
        是否将结果登记到 registry.db。
    initial_cash : float
        投资组合初始价值。
    calendar : str
        汇总日收益时使用的交易日历。
    precomputed_weights : pl.DataFrame, optional
        预先计算的资产配置权重 [timestamp, symbol, weight]。
        若提供，则跳过信号计算和资产配置，直接将这些权重传入引擎或向量化路径。适用于 Ch19 风险扫描中各风险变体共用
        同一组配置权重的情况（避免为每个变体重复运行开销较大的 MVO/HRP）。
    contract_specs : dict, optional
        每个资产的合约规格（期货乘数、tick size）。期货案例研究应传入此参数，以获得正确的 P&L 缩放。
    funding_rates : pl.DataFrame, optional
        官方的永续期货资金费结算，按持仓方向计符号。

    返回值
    -------
    BacktestRunResult
        统一结果，包含 daily_returns、metrics 和可选的 engine_result。
    """
    import time
    from datetime import UTC

    _bt_started_at = datetime.now(UTC).isoformat()
    _bt_t0 = time.perf_counter()

    # 0. 将预测列规范化为标准 schema；对于分类标签，再将二元 y_true 替换为基础连续收益，
    # 使 weight × y_true 计算出经济 P&L，而不是按仓位加权的准确率近似值（见
    # ``substitute_continuous_return_for_classification`` 文档字符串）。
    predictions = normalize_prediction_columns(predictions)
    predictions = substitute_continuous_return_for_classification(predictions, case_study, label)
    if resolved_spec_only:
        # 调用方（锁定 holdout 的生成流程）已对这个精确 spec 计算哈希，因此必须返回相同身份。在此处重新推导会重新读取
        # ensure_backtest_spec 查询的可变预设，因而无关的 setup.yaml 修改也可能静默改变锁定回测的身份。
        if not is_backtest_spec(strategy_spec):
            raise ValueError("resolved_spec_only requires an already-canonical backtest spec")
        declared = strategy_spec.get("backtest_config", {}).get("metadata", {})
        if declared.get("prediction_hash") != prediction_hash:
            raise ValueError(
                "resolved backtest specification does not declare the prediction being run"
            )
        # ensure_backtest_spec 本会从预设填入这些字段。跳过它后，缺少字段的 spec 会一直走到再平衡逻辑，才因裸 KeyError
        # 失败，且错误位置远离原因；因此在此处要求这些字段，而不是再补默认值。
        rebalance = strategy_spec.get("strategy", {}).get("rebalance") or {}
        missing = {"min_weight_change", "min_trade_value"} - set(rebalance)
        if missing:
            raise ValueError(f"resolved backtest specification omits rebalance {sorted(missing)}")
        strategy_spec = deepcopy(strategy_spec)
    else:
        strategy_spec = ensure_backtest_spec(
            case_study,
            get_backtest_config(case_study),
            strategy_spec,
            prices=prices,
            prediction_hash=prediction_hash,
            initial_cash=initial_cash,
        )
    from case_studies.utils.conformal import ensure_conformal_calibration_identity

    strategy_spec = ensure_conformal_calibration_identity(strategy_spec)
    # 从规范 spec 重新读取 initial_cash。ensure_backtest_spec 的幂等规范化分支会保留已有的 backtest_config.cash.initial
    #（通常是 setup.yaml 中的 $100K），不会用函数参数覆盖。broker 从该 spec 值启动；RiskManager 也必须用相同数值初始化
    # high-water mark，否则当函数参数默认值（$1M）与 spec（$100K）不同时，会在第 1 根 bar 上误报 90% 回撤，
    # 并在任何交易发生前就停止策略。
    initial_cash = float(strategy_spec["backtest_config"]["cash"]["initial"])
    # 步长决定哪些时点会交易，因此 spec 必须记录本次使用的步长；否则不同步长的两次运行可能得到相同哈希，第二次运行会被跳过。
    # 此字段在这里写入，而不仅在 build_backtest_spec 中写入，因为有些笔记本构造 spec 时不传 `label`，而这里始终同时拿到
    # 案例研究和标签。
    if label:
        _declared = declared_rebalance_step(case_study, label)
        if _declared is not None:
            _rb = strategy_spec.setdefault("strategy", {}).setdefault("rebalance", {})
            _rb.setdefault("step", _declared)
    strategy = strategy_view(strategy_spec)
    signal_config = strategy["signal"]
    allow_short = resolved_allow_short_selling(strategy_spec, precomputed_weights)
    strategy_spec["backtest_config"]["account"]["allow_short_selling"] = allow_short

    # 应用 spec 声明的资产池限制（例如 sp500_options 第 3 级的 “liquid” 子集）。完全由 strategy.signal.universe_filter 驱动，
    # 使专用扫描笔记本和通用 generate_holdout 共用同一代码路径。
    predictions = apply_universe_filter(
        predictions,
        prices,
        case_study,
        strategy.get("signal") or {},
        prediction_hash=prediction_hash,
    )

    # 若 spec 声明了本次运行交易的资产池，就按其执行。这会使缩减运行与使用相同预测的完整资产池运行具有不同身份，
    # 并使缩减在向量化路径中真正生效。
    # 出于与下方警告相同的原因，sp500_options HTM 路径不执行此步骤：其 `prices` 帧和预测使用不同类型的标的索引。
    _symbol_indexed_alike = not (case_study == "sp500_options" and label == "ret_to_expiry")
    if _symbol_indexed_alike:
        predictions = apply_traded_universe(
            predictions, prices, strategy.get("signal") or {}, case_study=case_study
        )

    # 价格面板未覆盖全部预测，并不会缩减向量化回测，只会让参数看起来像是缩减了——见
    # `warn_if_the_panel_does_not_bound_the_universe`。一旦 spec 声明了资产池，就无需再警告，因为上方的筛选已使面板
    # 覆盖本次运行；仍需提示的是调用方做了缩减但没有声明。
    if (
        strategy.get("rebalance", {}).get("mode") == "vectorized"
        and _symbol_indexed_alike
        and not (strategy.get("signal") or {}).get("traded_universe")
    ):
        warn_if_the_panel_does_not_bound_the_universe(
            predictions, prices, case_study=case_study, label=label
        )

    # 若 backtest_hash 已有完整产物，则跳过运行并返回缓存结果（除非 force_rebacktest）。
    if register and not force_rebacktest:
        from case_studies.utils.registry import backtest_dir as _bt_dir_fn
        from case_studies.utils.registry import backtest_run_status
        from case_studies.utils.registry.store import _case_dir, _open_registry

        _bt_status = backtest_run_status(case_study, prediction_hash, strategy_spec)
        if _bt_status.complete:
            _cached_dir = _bt_dir_fn(case_study, _bt_status.backtest_hash)
            _cached_returns = _cached_dir / "daily_returns.parquet"
            if _cached_returns.exists():
                print(f"  SKIP backtest ({_bt_status.summary()}) — reusing cached result")
                cached_df = pl.read_parquet(_cached_returns)
                # 从注册表加载缓存指标
                _db = _open_registry(_case_dir(case_study))
                try:
                    _metric_cols = [
                        r[1] for r in _db.execute("PRAGMA table_info(backtest_metrics)").fetchall()
                    ]
                    _metric_cols = [
                        c for c in _metric_cols if c not in ("backtest_hash", "computed_at")
                    ]
                    if _metric_cols:
                        _q = f"SELECT {', '.join(_metric_cols)} FROM backtest_metrics WHERE backtest_hash = ?"
                        _row = _db.execute(_q, (_bt_status.backtest_hash,)).fetchone()
                        cached_metrics = (
                            _restore_ruin_nans(dict(zip(_metric_cols, _row, strict=True)))
                            if _row
                            else {}
                        )
                    else:
                        cached_metrics = {}
                finally:
                    _db.close()
                return BacktestRunResult(
                    daily_returns=cached_df,
                    metrics=cached_metrics,
                    strategy_spec=strategy_spec,
                    prediction_hash=prediction_hash,
                    backtest_hash=_bt_status.backtest_hash,
                    engine_result=None,
                    weights=precomputed_weights,
                    execution_mode=strategy.get("rebalance", {}).get("mode", "unknown"),
                )

    rebal_spec = strategy.get("rebalance", {})

    if precomputed_weights is not None:
        # 跳过信号计算和资产配置——直接使用已提供的权重
        weights = precomputed_weights
    elif signal_config.get("method") == "slot_persistent_signal_exit":
        # 槽位选择本身就是资产配置——跳过 Ch17 配置器阶段，因为槽位机制的 `weight_per_slot` 起到简易配置器的作用。
        # 槽位机制见 case_studies/utils/slot_strategy.py，设计依据见 rules/standards 文档。
        from case_studies.utils.slot_strategy import build_persistent_slot_weights_hybrid

        slot_kwargs: dict = {}
        for required in ("long_q", "lookback_days", "bars_per_day", "max_slots", "hold_bars"):
            # 缺失值和显式 None 都在此处拒绝，使手动组装的 signal_config 在这里报错，
            # 而不是拖到更深层的 build_persistent_slot_weights_hybrid 中才抛出 TypeError。
            if signal_config.get(required) is None:
                msg = (
                    f"signal method 'slot_persistent_signal_exit' requires a "
                    f"non-null {required!r} in signal_config; got {sorted(signal_config)}"
                )
                raise KeyError(msg)
            slot_kwargs[required] = signal_config[required]
        for opt in (
            "weight_per_slot",
            "exit_signal_q",
            "take_profit",
            "stop_loss",
            "pred_freshness_max_min",
            "direction",
        ):
            if signal_config.get(opt) is not None:
                slot_kwargs[opt] = signal_config[opt]
        weights, _slot_stats = build_persistent_slot_weights_hybrid(
            predictions,
            prices,
            **slot_kwargs,
        )
    else:
        # 1. 将预测转换为目标权重
        weights = build_target_weights_from_config(predictions, signal_config)

        # 1b. 若指定了资产配置方法，则应用该方法（Ch17+）
        alloc_spec = strategy.get("allocation")
        if alloc_spec:
            weights = _apply_allocation(
                weights,
                predictions,
                prices,
                alloc_spec,
                cadence=rebal_spec.get("cadence", ""),
                label=label,
                case_study=case_study,
                prediction_hash=prediction_hash,
                rebalance_step=rebal_spec.get("step"),
            )

    # 2. 分派到引擎路径或向量化路径
    bt_cfg = strategy_spec["backtest_config"]
    commission_block = bt_cfg["commission"]
    slippage_block = bt_cfg["slippage"]
    if commission_block.get("model") == "per_share":
        cost_spec = {
            "model": "per_share_plus_spread",
            "per_share": float(commission_block["per_share"]),
            "default_half_spread_usd": float(slippage_block.get("spread", 0.0)),
            "asset_spreads": dict(slippage_block.get("spread_by_asset", {}) or {}),
            "spread_convention": slippage_block.get("spread_convention", "half_spread"),
        }
    else:
        cost_spec = {
            "model": "percentage",
            "commission_bps": float(commission_block["rate"]) * 10_000.0,
            "slippage_bps": float(slippage_block["rate"]) * 10_000.0,
        }

    if rebal_spec["mode"] == "vectorized":
        if funding_rates is not None:
            raise ValueError("vectorized backtests cannot execute funding cashflows")
        if (
            "_state_transition" in weights.columns
            and weights.filter(pl.col("_state_transition")).height
        ):
            raise ValueError("vectorized backtests cannot sequence state transitions")
        # sp500_options HTM 卖出跨式期权使用专用的多批次日度 MTM 回测路径：5 个批次重叠持仓、每批每日权利金及对冲 P&L，
        # 并计入入场价差和对冲再平衡交易成本。简单的 weights × y_true 向量化路径无法表达此策略，因为 y_true 是单个
        # 30 天收益，而不是每日 P&L 序列。
        if case_study == "sp500_options" and label == "ret_to_expiry":
            from case_studies.sp500_options._htm_backtest import OPTION_DECISION_COLUMNS

            # 卖出跨式期权 spec 表示策略决策是有类型的期权合约，但不表示这个权重帧本身就是合约。若 `run_backtest` 收到
            # 作为 `precomputed_weights` 传入的决策产物，则该产物包含执行价、到期日和两条腿的报价。若 `run_backtest`
            # 根据预测自行生成权重（Ch20 holdout retrain 就是如此），权重帧则只有 `[timestamp, symbol, weight]`，不含上述内容；
            # 仅凭 spec 声明的类型就将其传入，会让 `run_htm_daily_mtm` 因缺少十列而拒绝 holdout。检查权重帧与该函数自身所问
            # 的问题相同，因而两处不会出现判断不一致；对此情形已有 `None` 路径：它会依据 spec 中的方法和 top_k，从
            # `contract_returns.parquet` 选择批次，这与决策产物记录的选择一致。
            decision_kind = (strategy_spec.get("decision_artifact") or {}).get("kind")
            typed_decisions = decision_kind == "short_straddles" and not (
                OPTION_DECISION_COLUMNS - set(weights.columns)
            )
            result = _run_htm_daily_mtm(
                case_study=case_study,
                predictions=predictions,
                signal_config=signal_config,
                initial_cash=initial_cash,
                risk_spec=strategy.get("risk", {}),
                allocation_spec=strategy.get("allocation", {}),
                label=label,
                prediction_hash=prediction_hash,
                option_decisions=weights if typed_decisions else None,
                option_lifecycle=option_lifecycle,
                option_accounting=strategy_spec.get("options_accounting"),
            )
        else:
            result = _run_vectorized(
                weights=weights,
                predictions=predictions,
                prices=prices,
                cost_spec=cost_spec,
                cadence=rebal_spec.get("cadence", ""),
                label=label,
                case_study=case_study,
                initial_cash=initial_cash,
                risk_spec=strategy.get("risk", {}),
                prediction_hash=prediction_hash,
                rebalance_step=rebal_spec.get("step"),
            )
    else:
        result = _run_engine(
            weights=weights,
            prices=prices,
            predictions=predictions,
            strategy_spec=strategy_spec,
            rebalance_spec=rebal_spec,
            risk_spec=strategy.get("risk", {}),
            allow_short=allow_short,
            initial_cash=initial_cash,
            calendar=calendar,
            contract_specs=contract_specs,
            case_study=case_study,
            label=label,
            funding_rates=funding_rates,
        )

    # 构建指标字典
    metrics = result["metrics"]

    # 构建日收益 DataFrame
    daily_returns = result["daily_returns"]

    # 从引擎结果中提取交易日志、成交记录、权益曲线和投资组合状态
    #（向量化路径下均为 None）
    trades_df = result.get("trades_df")
    fills_df = result.get("fills_df")
    equity_df = result.get("equity_df")
    portfolio_state_df = result.get("portfolio_state_df")

    # 3. 登记结果
    backtest_hash = None
    if register:
        _refuse_an_allocation_that_produced_no_target(weights, daily_returns, strategy_spec)
        from case_studies.utils.registry import (
            compute_backtest_fold_metrics,
            register_backtest_fold_metrics,
            register_backtest_run,
        )

        _bt_elapsed_s = time.perf_counter() - _bt_t0
        backtest_hash = register_backtest_run(
            case_study,
            prediction_hash,
            strategy_spec,
            returns=daily_returns,
            trades=trades_df,
            fills=fills_df,
            equity=equity_df,
            portfolio_state=portfolio_state_df,
            weights=weights,
            metrics=metrics,
            started_at=_bt_started_at,
            elapsed_s=_bt_elapsed_s,
        )

        # 计算并登记逐折回测指标。
        # 年化应按*收益序列*的频率，而非再平衡频率计算。无论策略交易频率如何，`daily_returns` 都按每个交易时段一行记录，
        # 因此此前按日收益计算的月度再平衡策略被用 12 而不是 252 年化。Sharpe、Sortino 和波动率按因子的平方根缩放，
        # 因而会恰好低估 sqrt(252/12) = 4.583 倍。CAGR 将因子用于复利指数而非乘数，因此误差不是固定比率；Calmar
        # 又因以最大回撤作分母而继承 CAGR 的误差。total_return 和 max_drawdown 不受影响。
        # 这里使用与整体指标相同的解析器和数据帧，因此两者结果一致。
        fold_metrics = compute_backtest_fold_metrics(
            daily_returns,
            case_study,
            label=label,
            periods_per_year=resolve_periods_per_year(case_study, daily_returns),
        )
        if fold_metrics:
            register_backtest_fold_metrics(case_study, backtest_hash, fold_metrics)

    return BacktestRunResult(
        daily_returns=daily_returns,
        metrics=metrics,
        strategy_spec=strategy_spec,
        prediction_hash=prediction_hash,
        backtest_hash=backtest_hash,
        engine_result=result.get("engine_result"),
        weights=weights,
        execution_mode=rebal_spec["mode"],
    )


# ---------------------------------------------------------------------------
# 引擎路径
# ---------------------------------------------------------------------------


def _run_engine(
    weights: pl.DataFrame,
    prices: pl.DataFrame,
    predictions: pl.DataFrame,
    strategy_spec: dict,
    rebalance_spec: dict,
    risk_spec: dict,
    allow_short: bool,
    initial_cash: float,
    calendar: str,
    contract_specs: dict | None = None,
    *,
    case_study: str | None = None,
    label: str | None = None,
    funding_rates: pl.DataFrame | None = None,
) -> dict:
    """通过 ml4t-backtest Engine 运行回测。"""
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    from case_studies.utils.backtest_loaders import (
        extract_daily_returns_frame,
        infer_session_alignment,
    )

    config = runtime_backtest_config(strategy_spec)
    profile_rebalance_mode = config.rebalance_mode

    # 强制遵守交易时段——删除交易时段之外的 bar（例如 CME 周六）。即使传入原始 spec，这里也重复应用
    # ``ensure_backtest_spec`` 中相同的变更，以作双重保障，确保引擎始终看到正确的值。
    apply_calendar_session_enforcement(config, calendar)

    # 从 DataFrame 预先计算权重字典
    price_timestamp_dtype = prices.schema["timestamp"]
    feed_is_date = price_timestamp_dtype == pl.Date
    feed_timezone = (
        price_timestamp_dtype.time_zone if isinstance(price_timestamp_dtype, pl.Datetime) else None
    )
    raw_weight_dict = _target_weights_by_timestamp(weights)
    weight_dict = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        ): targets
        for timestamp, targets in raw_weight_dict.items()
    }

    # 解析按日历确定的再平衡日程，然后按 setup.yaml::labels.rebalance_step 中为标签声明的非重叠步长抽稀。
    # 与向量化路径的 thin_to_rebalance_dates() 执行相同的两步抽稀（见 backtest_loaders.thin_to_rebalance_dates）。
    # 否则，多步标签（例如 15 分钟频率下 fwd_ret_60m 且 step=4）会按 step× 频率过度再平衡。
    #
    # 日程基于规范的*预测*时间线推导，而非 weight_dict.keys()。资产配置类方法（score_weighted、HRP、MVO、
    # inverse_vol、risk_parity）会在 _apply_allocation 内通过 thin_to_rebalance_dates 预先抽稀到非重叠再平衡日；
    # 若再根据这些稀疏权重键解析日程并再次应用 gather_every(step)，就会按 step² 抽稀，交易频率也会比预期低约 step×。
    # on_data 回调本就会检查 ``timestamp in weight_dict``，没有权重的日期会跳过。
    from case_studies.utils.backtest_loaders import (
        resolve_decision_schedule,
        resolved_rebalance_step,
    )

    cadence = rebalance_spec.get("cadence", "monthly_month_end")
    all_pred_ts = pl.Series("ts", predictions["timestamp"].unique().sort().to_list())
    step = resolved_rebalance_step(rebalance_spec, case_study, label) if case_study and label else 1
    schedule_dates = resolve_decision_schedule(all_pred_ts, cadence, step, calendar)
    rebalance_schedule = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        )
        for timestamp in schedule_dates.to_list()
    }
    transition_timestamps = {
        _engine_timestamp(
            timestamp,
            feed_is_date=feed_is_date,
            feed_timezone=feed_timezone,
            configured_timezone=config.resolved_timezone,
        )
        for timestamp in (
            weights.filter(pl.col("_state_transition")).get_column("timestamp").unique().to_list()
            if "_state_transition" in weights.columns
            else []
        )
    }
    rebalance_schedule.update(transition_timestamps)
    if transition_timestamps and config.execution_mode.value != "same_bar":
        raise ValueError("state-transition sequencing requires same-bar engine execution")

    # 根据 spec 构建风险组件（Ch19）。日志记录每项已安装控制实际执行的次数，使读者能区分从未触发的覆盖层和未安装的覆盖层；
    # 见 `RiskTriggerLog`。
    trigger_log = RiskTriggerLog()
    position_rules = _build_position_rules(risk_spec, trigger_log)
    risk_manager = _build_risk_manager(risk_spec, initial_cash, trigger_log)

    # 再平衡阈值来自 setup.yaml::backtest.rebalance，并始终存在于规范的 strategy.rebalance 区块中（由
    # ensure_backtest_spec() 填充）。
    min_weight_change = float(rebalance_spec["min_weight_change"])
    min_trade_value = float(rebalance_spec["min_trade_value"])

    funding_ledger = None
    if funding_rates is not None:
        from case_studies.crypto_perps_funding.funding_backtest import FundingSettlementLedger

        funding_ledger = FundingSettlementLedger(funding_rates)

    # 构建策略
    class _PrecomputedStrategy(Strategy):
        def __init__(self):
            self._rules_set = False
            self.executor = TargetWeightExecutor(
                config=RebalanceConfig(
                    min_trade_value=min_trade_value,
                    min_weight_change=min_weight_change,
                    allow_fractional=None,  # 由 broker.share_type（配置档案）决定
                    allow_short=allow_short,
                    rebalance_mode=profile_rebalance_mode,
                )
            )

        def on_start(self, broker):
            if funding_ledger is not None:
                funding_ledger.install(broker)

        def on_data(self, timestamp, data, context, broker):
            # 在 broker 上设置仓位规则（仅在第一根 bar 设置一次）
            if not self._rules_set:
                if position_rules:
                    broker.set_position_rules(position_rules)
                self._rules_set = True

            if timestamp in transition_timestamps:
                broker.flatten_all_positions(reason="declared state transition")
                broker._process_orders()

            # 检查组合级限额（每根 bar）
            if risk_manager:
                positions = {a: p.market_value for a, p in broker.positions.items()}
                risk_results = risk_manager.update(
                    equity=broker.get_account_value(),
                    positions=positions,
                    timestamp=timestamp,
                    broker=broker,
                )
                # 有意保留两项检查：liquidate 检查捕捉 manager 已平仓、但 is_halted=False 的当前 bar；
                # is_halted 则捕捉前一根 bar 触发的停机，二者不能互相取代。
                if any(result.action == "liquidate" for result in risk_results):
                    return
                if risk_manager.is_halted:
                    return

            # 按日历确定的日程：仅在解析出的日期再平衡
            if timestamp not in rebalance_schedule:
                return

            if timestamp in weight_dict:
                targets = {a: w for a, w in weight_dict[timestamp].items() if a in data}
                if targets:
                    self.executor.execute(targets, data, broker)

    # 解析规范的 (cs, label, split) 窗口；相同组合下所有策略共用同一窗口。调用方通过 load_backtest_prices_for(cs, label, split=...)
    # 预先裁剪 `prices`，使 parquet 读取能够按 row group 过滤；引擎会断言价格范围处于规范窗口内。只有无法推导规范窗口时
    #（例如标签没有 CV 折，或 prediction_hash 是哨兵值）才回退到 predictions.min/max。
    from case_studies.utils.cv_window import canonical_window, lookup_split

    prices_ts_dtype = prices.schema["timestamp"]
    window = None
    if case_study and label:
        prediction_hash = (
            strategy_spec.get("backtest_config", {}).get("metadata", {}).get("prediction_hash")
        )
        split = lookup_split(case_study, prediction_hash) if prediction_hash else None
        if split is not None:
            window = canonical_window(case_study, label, split=split)
        # 若 split 未知（元数据中没有 prediction_hash，或拆分标签无法识别），则有意进入下方的 predictions.min/max 分支，
        # 而不是静默地将 holdout 回测错误地按 validation 窗口切片。

    if window is not None:
        win_start, win_end = window
        # 按日期部分比较，以容忍日历边界偏移（例如一月一日是假日时，parquet 从 2024-01-02 开始，而 win_start=2024-01-01）。
        # 若 prices 超出规范窗口，上界断言会触发——这表示调用方忘了预先裁剪右边界。故意不检查下界：滚动波动率配置器
        #（inverse_vol / risk_parity / hrp / mvo_ledoit_wolf）可能需要规范窗口之前的前缀历史作为预热，使首次再平衡
        # 的权重由数据决定，而非用中位数填充。无论加载范围多宽，下方都会将 daily_returns 帧切片到 [win_start, win_end]。
        prices_dates = prices["timestamp"].dt.date()
        prices_min_date = cast(date | None, prices_dates.min())
        prices_max_date = cast(date | None, prices_dates.max())
        if prices_min_date is None or prices_max_date is None:
            raise RuntimeError(
                f"Empty prices frame for cs={case_study} label={label} "
                f"split={split} — canonical window [{win_start}, {win_end}]."
            )
        if prices_max_date > win_end:
            raise AssertionError(
                f"Prices not pre-windowed for cs={case_study} label={label} "
                f"split={split}: canonical window [{win_start}, {win_end}], "
                f"prices range [{prices_min_date}, {prices_max_date}] — "
                f"upper bound exceeded. Pass end_date to load_backtest_prices() "
                f"or call load_backtest_prices_for(cs, label, split=split)."
            )
    elif predictions.height > 0:
        # 无法获取规范窗口时的回退：仍按预测时间范围切片，使带哨兵 prediction_hash 的 demo 笔记本不处理此前的历史数据。
        pred_ts = predictions["timestamp"]
        if pred_ts.dtype != prices_ts_dtype:
            pred_ts = pred_ts.cast(prices_ts_dtype)
        prices = prices.filter(
            (pl.col("timestamp") >= pred_ts.min()) & (pl.col("timestamp") <= pred_ts.max())
        )

    # 有意省略 signals_df：_PrecomputedStrategy 直接读取 weight_dict；将预测传入 bar 迭代器会浪费热路径内存。
    feed = DataFeed(prices_df=prices, feed_spec=config.feed_spec)
    strategy = _PrecomputedStrategy()
    engine = Engine.from_config(feed, strategy, config, contract_specs=contract_specs)
    engine_result = engine.run()

    funding_metrics = funding_ledger.metrics() if funding_ledger is not None else {}

    # 提取日收益
    session_aligned = infer_session_alignment(calendar)
    daily_df = extract_daily_returns_frame(
        engine_result,
        calendar=calendar,
        session_aligned=session_aligned,
    )

    # 将持久化的日收益帧切片到规范 (cs, label, split) 窗口，与上方价格裁剪使用同一窗口，因此每个
    # (cs, label, split) 的 daily_returns parquet 都覆盖相同日期，不受运行策略影响。按日期部分比较，以免午夜转换时
    # 丢弃 win_end 当天的日内 bar。
    if window is not None:
        daily_df = daily_df.filter(
            (pl.col("timestamp").dt.date() >= window[0])
            & (pl.col("timestamp").dt.date() <= window[1])
        )
    # 持久化收益路径在账户停止处终止，因此 parquet、整体指标和逐折指标描述的都是同一条序列。
    daily_df, _ = stop_returns_at_ruin(daily_df)
    returns_arr = daily_df["daily_return"].to_numpy()

    ppy = overall_periods_per_year(case_study, calendar, daily_df)
    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=ppy, trim_leading_zeros=False)
    metrics.update(funding_metrics)
    metrics.update(trigger_log.as_metrics())

    # 引擎专属指标（无法从收益推导的执行细节）
    m = engine_result.metrics
    metrics["num_trades"] = m.get("num_trades", 0)
    metrics["total_commission"] = m.get("total_commission", 0.0)
    metrics["total_slippage"] = m.get("total_slippage", 0.0)

    # avg_turnover 按目标权重定义（sum_i |Δw_i|，在日度时间线上取平均；非再平衡日为 0）。与向量化路径使用相同公式，
    # 使注册表列在两种引擎中含义一致。这里不使用引擎自身的 `m["avg_turnover"]`（名义金额/权益）；该值对杠杆产品没有上限
    #（cme_futures 的乘数会将其放大 10⁴–10⁵×），且与向量化路径写入同一列的值无法兼容。
    if weights.height > 0:
        turnover_weights = weights.with_columns(pl.lit(1).alias("_event_order"))
        if "_state_transition" in weights.columns:
            flat_states = []
            transition_timestamps = (
                weights.filter(pl.col("_state_transition"))
                .get_column("timestamp")
                .unique()
                .sort()
                .to_list()
            )
            for transition_timestamp in transition_timestamps:
                previous_state = (
                    weights.filter(pl.col("timestamp") < transition_timestamp)
                    .sort("symbol", "timestamp")
                    .group_by("symbol", maintain_order=True)
                    .last()
                )
                if previous_state.height > 0:
                    flat_states.append(
                        previous_state.with_columns(
                            pl.lit(transition_timestamp)
                            .cast(weights.schema["timestamp"])
                            .alias("timestamp"),
                            pl.lit(0.0).cast(weights.schema["weight"]).alias("weight"),
                            pl.lit(0).alias("_event_order"),
                        ).select(turnover_weights.columns)
                    )
            if flat_states:
                turnover_weights = pl.concat([turnover_weights, *flat_states])
        weights_sorted = turnover_weights.sort("symbol", "timestamp", "_event_order").with_columns(
            abs_change=(
                pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
            ).abs(),
        )
        turnover_by_ts = (
            weights_sorted.with_columns(pl.col("timestamp").cast(daily_df.schema["timestamp"]))
            .group_by("timestamp")
            .agg(turnover=pl.col("abs_change").sum())
        )
        # 对齐到日度时间线，使非再平衡日以 0 参与均值计算
        #（与向量化路径中的 port_ret.join(turnover) 相同）。
        turnover_aligned = daily_df.join(
            turnover_by_ts,
            on="timestamp",
            how="left",
        ).with_columns(pl.col("turnover").fill_null(0.0))
        mean_turnover = cast(float | None, turnover_aligned["turnover"].mean())
        metrics["avg_turnover"] = float(mean_turnover) if mean_turnover is not None else 0.0
    else:
        metrics["avg_turnover"] = 0.0

    # 提取交易日志
    trades_df = None
    if engine_result.trades:
        try:
            trades_df = engine_result.to_trades_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Trade extraction failed: %s", e)

    # 提取逐笔成交执行记录（backtest b11 起支持报价感知）
    fills_df = None
    if engine_result.fills:
        try:
            fills_df = engine_result.to_fills_dataframe()
        except Exception as e:
            import logging

            logging.getLogger(__name__).warning("Fills extraction failed: %s", e)

    # 提取权益曲线和投资组合状态（bar 级别）
    equity_df = None
    portfolio_state_df = None
    try:
        equity_df = engine_result.to_equity_dataframe()
        portfolio_state_df = engine_result.to_portfolio_state_dataframe()
    except Exception as e:
        import logging

        logging.getLogger(__name__).warning("Equity/portfolio state extraction failed: %s", e)

    return {
        "daily_returns": daily_df,
        "metrics": metrics,
        "engine_result": engine_result,
        "trades_df": trades_df,
        "fills_df": fills_df,
        "equity_df": equity_df,
        "portfolio_state_df": portfolio_state_df,
    }


# ---------------------------------------------------------------------------
# 持有至到期的日度 MTM 路径（sp500_options / ret_to_expiry）
# ---------------------------------------------------------------------------


def _run_htm_daily_mtm(
    case_study: str,
    predictions: pl.DataFrame,
    signal_config: dict,
    initial_cash: float,
    risk_spec: dict | None = None,
    allocation_spec: dict | None = None,
    label: str | None = None,
    prediction_hash: str | None = None,
    option_decisions: pl.DataFrame | None = None,
    option_lifecycle: pl.DataFrame | None = None,
    option_accounting: dict | None = None,
) -> dict:
    """持有至到期的日度 MTM 卖出跨式期权回测分派包装器。

    委托给 ``case_studies.sp500_options._htm_backtest.run_htm_daily_mtm``，该函数实现多批次日度 MTM 记账：

    - 周五建立 top-K 个卖出跨式期权头寸，距到期约 30 天。
    - 每日通过标的股票进行 delta 对冲（达到阈值时重新对冲）。
    - 到期时以现金结算（不通过市场平仓，不计平仓 bid-ask）。
    - 计入全部交易成本：每批建仓日收取期权入场价差（两条腿均计 bid-ask）；每个对冲再平衡日收取对冲交易价差和股票佣金。
    - 组合规模 = 同时持有 5 个批次，每批投入 1/5 资本（满仓）。

    入场和加权方案从 ``signal_config`` 读取（结构与向量化信号分派器相同）：``method`` + ``top_k`` / ``percentile``。

    返回值结构与 ``_run_vectorized`` 相同：``{daily_returns, metrics}``；其中 ``daily_returns`` 包含
    ``[timestamp, daily_return]`` 列，因此注册表写入路径会像处理其他回测一样处理它。
    """
    from case_studies.sp500_options._htm_backtest import run_htm_daily_mtm
    from utils import ML4T_DATA_PATH
    from utils.paths import get_case_study_dir

    # 原因与上方分类评估标签使用的路径相同：标签 parquet 是生成产物，因此从 ML4T_OUTPUT_DIR 指定的位置读取。
    # 若产物与源码同目录，两条路径解析到的位置相同；因此在生产环境中从 checkout 读取一直没有问题，而在隔离环境中始终错误。
    cs_dir = get_case_study_dir(case_study)
    labels_dir = cs_dir / "labels"
    raw_options_dir = ML4T_DATA_PATH / "equities" / "market" / "sp500" / "options_straddles_raw"

    method = str(signal_config.get("method", "equal_weight_top_k"))
    top_k = int(signal_config.get("top_k", 20))
    percentile = float(signal_config.get("percentile", 90.0))
    if risk_spec:
        raise ValueError("the specialized option path does not support risk overlays")
    # 上方已拒绝该情况，因此所有计数均为 None：这里没有安装任何控制项；NULL 会明确表示这一点，而不是让列保持未写入状态（#1051）。
    trigger_log = RiskTriggerLog()
    required_accounting = {
        "n_roll",
        "delta_hedge",
        "delta_threshold",
        "hedge_spread_bps",
        "equity_commission_per_share",
        "option_commission_per_contract",
        "option_contract_multiplier",
        "option_spread_fraction",
        "exit_at_max_days",
    }
    missing_accounting = required_accounting - set(option_accounting or {})
    if missing_accounting:
        raise ValueError(
            f"specialized option accounting is missing fields: {sorted(missing_accounting)}"
        )
    assert option_accounting is not None

    result = run_htm_daily_mtm(
        case_study=case_study,
        predictions=predictions,
        labels_dir=labels_dir,
        raw_options_dir=raw_options_dir,
        method=method,
        top_k=top_k,
        percentile=percentile,
        exit_at_max_days=option_accounting["exit_at_max_days"],
        n_roll=int(option_accounting["n_roll"]),
        delta_hedge=bool(option_accounting["delta_hedge"]),
        delta_threshold=float(option_accounting["delta_threshold"]),
        hedge_spread_bps=float(option_accounting["hedge_spread_bps"]),
        equity_commission_per_share=float(option_accounting["equity_commission_per_share"]),
        option_commission_per_contract=float(option_accounting["option_commission_per_contract"]),
        option_contract_multiplier=int(option_accounting["option_contract_multiplier"]),
        allocation_spec=allocation_spec,
        decisions=option_decisions,
        option_lifecycle=option_lifecycle,
        option_spread_fraction=float(option_accounting["option_spread_fraction"]),
        prediction_hash=prediction_hash,
        label=label,
    )
    port = result["daily_returns"]
    metrics = result["metrics"]

    # 将 port 切片到规范 (cs, label, split) 窗口，使 daily_returns 和辅助成本核算指标（cumulative_entry_cost、
    # n_rebalance_dates 等）都反映同一规范窗口。与 _run_engine 和 _run_vectorized 保持一致，否则会出现相同的 parquet 窗口漂移问题。
    # 批次字段（entry_cost_day、n_open 等）也按相同的 `date` 切片过滤，因为多批次日度 MTM 账簿每个持有日输出一行。
    sliced = False
    if prediction_hash and case_study and label:
        from case_studies.utils.cv_window import canonical_window, lookup_split

        split = lookup_split(case_study, prediction_hash)
        if split is not None:
            window = canonical_window(case_study, label, split=split)
            if window is not None:
                win_start, win_end = window
                port_filtered = port.filter(
                    (pl.col("date").cast(pl.Date) >= win_start)
                    & (pl.col("date").cast(pl.Date) <= win_end)
                )
                if port_filtered.is_empty():
                    raise RuntimeError(
                        f"Canonical window [{win_start}, {win_end}] for "
                        f"cs={case_study} label={label} split={split} produced "
                        f"empty port (HTM daily-MTM; port span "
                        f"{port['date'].min()} → {port['date'].max()})."
                    )
                if port_filtered.height != port.height:
                    sliced = True
                port = port_filtered

    # 将返回值整理为与 _run_vectorized 相同的结构，使注册表写入方无需区分路径。
    daily_returns = port.select(
        pl.col("date").cast(pl.Datetime("us")).alias("timestamp"),
        pl.col("portfolio_ret").alias("daily_return"),
    )

    # 若规范窗口切片实际删除了行，则重新计算基于收益的指标，使注册表中的 Sharpe/CAGR/volatility 等指标反映切片后的
    # daily_returns，而不是内部函数切片前的值。无论是否发生切片，下面都会根据切片后的 port 重新计算批次辅助指标
    #（cumulative_entry_cost 等）。
    if sliced:
        from case_studies.sp500_options._htm_backtest import _compute_metrics

        metrics.update(_compute_metrics(port))

    # 最后统一计算指标：用规范的 ml4t.diagnostic.PortfolioAnalysis 值替换 HTM 内部 Sharpe/Sortino 等指标，使 HTM 指标
    # 可与引擎和向量化路径比较，且包含不确定性区间（sharpe_se_lo、sharpe_ci95_lo/hi、sortino_ci95_*、ann_return_hac_se +
    # ci95、max_dd_ci95_*、calmar_ci95_*、psr_pvalue、bootstrap_block_length/n）。
    # HTM 使用 NYSE 交易时段的日度 MTM → periods_per_year = 252。基于最终的 daily_returns（切片后、应用风险覆盖后）计算，
    # 以确保持久化 parquet 和登记指标来自同一收益序列。
    # 持久化收益路径在账户停止处终止，因此 parquet、整体指标和逐折指标描述的都是同一序列。
    daily_returns, _ = stop_returns_at_ruin(daily_returns)
    returns_arr = daily_returns["daily_return"].to_numpy()
    metrics.update(
        compute_portfolio_metrics(
            returns_arr,
            periods_per_year=252,
            case_study=case_study,
            label=label,
            uncertainty=True,
        )
    )
    metrics.update(trigger_log.as_metrics())

    # 不同再平衡事件的数量（即有新批次入场的交易日数）。
    # `n_open.sum()` 统计的是批次-天数，使用单独的键保存。
    metrics["n_rebalance_dates"] = int((port["entry_cost_day"] > 0).sum())
    metrics["cohort_days_open"] = int(port["n_open"].sum())
    metrics["avg_cohorts_open"] = float(port["n_open"].mean())
    metrics["cumulative_entry_cost"] = float(port["entry_cost_day"].sum())
    metrics["cumulative_hedge_cost"] = float(port["hedge_cost_day"].sum())
    if "exit_cost_day" in port.columns:
        metrics["cumulative_exit_cost"] = float(port["exit_cost_day"].sum())

    return {
        "daily_returns": daily_returns,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 向量化路径（适用于 3 个特殊案例研究）
# ---------------------------------------------------------------------------


def _run_vectorized(
    weights: pl.DataFrame,
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    cost_spec: dict,
    cadence: str,
    label: str,
    case_study: str,
    initial_cash: float,
    risk_spec: dict | None = None,
    prediction_hash: str | None = None,
    rebalance_step: int | None = None,
) -> dict:
    """运行向量化回测（权重 × 前向收益 - 成本）。

    用于 `VECTORIZED_CASE_STUDIES` 中的案例研究：us_firm_characteristics 和 sp500_options。该集合在 2026-09-06 之前
    还包含 nasdaq100_microstructure，但没有任何配置会将其分派到这里——没有配置声明 `execution.mode`，因此由预设默认值决定，
    而 nasdaq 不在该集合中。

    成本分派支持两种模型：
      * percentage — 分数拖累 = turnover × (commission_bps + slippage_bps) / 1e4
      * per_share_plus_spread — 分数拖累 = sum_i(|Δw_i| × (per_share + half_spread_i) / price_i)，
        用于建模按股佣金和逐资产半点差滑点。上式由 |Δshares_i| × cost_per_share_i / NAV 化简而来，
        因为 |Δshares_i| = |Δw_i| × NAV / price_i，NAV 会约去。

    组合级风险覆盖层通过 ``_apply_vectorized_risk`` 事后应用。目前只支持 ``max_drawdown``，它会模拟在阈值处
    以明确滑点进行日内退出。此路径拒绝 ``daily_loss``：要实现真实的逐 bar 停止，需要 close-to-close 收益序列无法表达的
    日内持仓跟踪。仓位级规则（止损、移动止损）同样无法用于向量化模式。
    """
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    # 使用 spec 中记录的步长，使本次交易与身份声明一致。仅当 spec 写于步长纳入身份之前，才回退到 setup.yaml。
    step = rebalance_step if rebalance_step is not None else get_rebalance_step(case_study, label)
    thinned = thin_to_rebalance_dates(predictions, cadence=cadence, step=step)

    # 在抽稀后的预测上重新计算权重
    #（此前权重基于完整预测计算，因此需要重新计算，或筛选到抽稀后的时间戳）
    rebalance_dates = thinned["timestamp"].unique()
    # 使用半连接筛选，避免 Polars is_in 精度不匹配
    rebal_df = pl.DataFrame({"timestamp": rebalance_dates})
    if rebal_df["timestamp"].dtype != weights["timestamp"].dtype:
        rebal_df = rebal_df.cast({"timestamp": weights["timestamp"].dtype})
    weights_thinned = weights.join(rebal_df, on="timestamp", how="semi")

    # 连接前统一时间戳 dtype
    thinned_sel = thinned.select(["timestamp", "symbol", "y_true"])
    if weights_thinned["timestamp"].dtype != thinned_sel["timestamp"].dtype:
        thinned_sel = thinned_sel.cast({"timestamp": weights_thinned["timestamp"].dtype})

    # 将权重与前向收益连接。
    #
    # 使用左连接而非内连接，然后拒绝缺失情况。内连接会丢弃缺少结果行的已选仓位，进而造成三种后果：连接后不会重新归一化
    # 权重，因此 `gross_ret` 会按原始权重汇总保留仓位的贡献——被丢弃的标的被当成收益恰好为零，这相当于为无人能定价的
    # 仓位断言了一个结果，而不是明确将其排除。`n_positions` 统计保留的仓位，因此唯一能显示损失的诊断也会把减少后的数量误报为预期数量。换手率则
    # 从下方的 `weights_thinned` 计算，其中仍包含已丢弃的标的，所以该仓位支付了成本，却没有带来收益。
    #
    # 若改为重新归一化，就等于使用选择之后的数据筛选已选仓位：“选择步骤无偏”与“已实现结果无偏”是不同的主张；这种做法满足
    # 前者，却违反后者。因此必须停止运行。零权重不属于仓位，可以豁免，因为其结果不会改变这里的任何数值。
    bt = weights_thinned.join(
        thinned_sel,
        on=["timestamp", "symbol"],
        how="left",
    )
    unpriceable = bt.filter(
        (pl.col("weight") != 0.0) & (pl.col("y_true").is_null() | ~pl.col("y_true").is_finite())
    )
    if not unpriceable.is_empty():
        sample = unpriceable.sort("timestamp", "symbol").head(5)
        named = ", ".join(
            f"{row['symbol']}@{row['timestamp']}" for row in sample.iter_rows(named=True)
        )
        raise ValueError(
            f"{case_study}/{label}: {unpriceable.height} of {bt.height} selected positions have "
            f"no usable outcome, across {unpriceable['timestamp'].n_unique()} rebalance dates "
            f"(first: {named}). Marking them at zero return asserts a result for a position "
            "nobody could price, and they would still pay turnover. Supply the missing outcome "
            "rows, or exclude these names before the weights are computed so the selection and "
            "the realized result are drawn from the same set."
        )
    bt = bt.filter(pl.col("y_true").is_not_null())

    # 每周期投资组合收益
    port_ret = (
        bt.group_by("timestamp")
        .agg(
            gross_ret=(pl.col("weight") * pl.col("y_true")).sum(),
            n_positions=pl.len(),
        )
        .sort("timestamp")
    )

    # 计算每个标的的权重变化并汇总换手率，用于诊断
    weights_sorted = weights_thinned.sort("timestamp", "symbol").with_columns(
        abs_change=(
            pl.col("weight") - pl.col("weight").shift(1).over("symbol").fill_null(0.0)
        ).abs(),
    )
    turnover = weights_sorted.group_by("timestamp").agg(turnover=pl.col("abs_change").sum())

    port_ret = port_ret.join(turnover, on="timestamp", how="left").with_columns(
        pl.col("turnover").fill_null(0.0)
    )

    # 应用成本——根据 cost_spec.model 分派
    cost_model = cost_spec.get("model", "percentage")
    if cost_model == "per_share_plus_spread":
        per_share = float(cost_spec["per_share"])
        default_hs = float(cost_spec.get("default_half_spread_usd", 0.0))
        asset_spreads = cost_spec.get("asset_spreads", {}) or {}

        if "close" in prices.columns:
            price_col = "close"
        elif "mid" in prices.columns:
            price_col = "mid"
        else:
            raise ValueError(
                "per_share_plus_spread cost model requires a 'close' or 'mid' "
                f"column on the prices frame; got columns={list(prices.columns)}"
            )
        prices_sel = prices.select(["timestamp", "symbol", pl.col(price_col).alias("_px")])
        if prices_sel["timestamp"].dtype != weights_sorted["timestamp"].dtype:
            prices_sel = prices_sel.cast({"timestamp": weights_sorted["timestamp"].dtype})

        wc_priced = weights_sorted.join(prices_sel, on=["timestamp", "symbol"], how="left")
        # 每个资产的半点差映射；未列出的标的使用默认值
        if asset_spreads:
            wc_priced = wc_priced.with_columns(
                _hs=pl.col("symbol").replace_strict(
                    asset_spreads, default=default_hs, return_dtype=pl.Float64
                )
            )
        else:
            wc_priced = wc_priced.with_columns(_hs=pl.lit(default_hs, dtype=pl.Float64))

        # 每周期分数成本拖累：sum_i(|Δw_i| × (per_share + hs_i) / price_i)
        # 跳过 price 为 null 的行（该标的不在 prices 帧中）；这些行的贡献为 0。
        cost_drag = (
            wc_priced.with_columns(
                _drag=pl.when(pl.col("_px").is_not_null() & (pl.col("_px") > 0))
                .then(pl.col("abs_change") * (per_share + pl.col("_hs")) / pl.col("_px"))
                .otherwise(0.0)
            )
            .group_by("timestamp")
            .agg(cost_drag=pl.col("_drag").sum())
        )
        port_ret = port_ret.join(cost_drag, on="timestamp", how="left").with_columns(
            pl.col("cost_drag").fill_null(0.0),
            net_ret=pl.col("gross_ret") - pl.col("cost_drag"),
        )
    else:
        cost_rate = (
            float(cost_spec.get("commission_bps", 0.0)) + float(cost_spec.get("slippage_bps", 0.0))
        ) / 10_000
        port_ret = port_ret.with_columns(
            net_ret=pl.col("gross_ret") - pl.col("turnover") * cost_rate,
        )

    # 将 port_ret 切片到规范 (cs, label, split) 窗口，使同一组合下的每个策略都生成覆盖相同日期的 daily_returns parquet，
    # 不受各自预测日期范围影响。与 _run_engine 第 740-786 行及第 805-816 行的切片一致。否则，向量化 daily_returns 会随
    # 预测窗口左右边界漂移，导致不同配置之间无法公平比较。切片在风险覆盖层之前执行，因此回撤保护器只会因规范窗口内的
    # 损失触发，不会受规范窗口之前的陈旧回撤影响。
    if prediction_hash and case_study and label:
        from case_studies.utils.cv_window import canonical_window, lookup_split

        split = lookup_split(case_study, prediction_hash)
        if split is not None:
            window = canonical_window(case_study, label, split=split)
            if window is not None:
                win_start, win_end = window
                port_ret_filtered = port_ret.filter(
                    (pl.col("timestamp").cast(pl.Date) >= win_start)
                    & (pl.col("timestamp").cast(pl.Date) <= win_end)
                )
                if port_ret_filtered.is_empty():
                    raise RuntimeError(
                        f"Canonical window [{win_start}, {win_end}] for "
                        f"cs={case_study} label={label} split={split} produced "
                        f"empty port_ret (vectorized path; port_ret span "
                        f"{port_ret['timestamp'].min()} → {port_ret['timestamp'].max()})."
                    )
                port_ret = port_ret_filtered

    # 这条路径的计算可能给出单期损失超过账户本金的结果。
    #
    # 上面的 `gross_ret` 只计算 `sum(weight * y_true)`。
    # 两次再平衡之间没有经纪商、保证金或持仓状态，因此乘积中的空头亏损没有上限。
    # 权重为 -1/5 的空头遇到 +8.44 的一个月前向收益时，贡献约为 -1.69，账面会记作损失 169%。
    # 走到这里的配置都声明 `account.allow_leverage: false` 并设有空头维持保证金（us_firm_characteristics 中为 0.3）。
    # 经纪商本会在月内平仓，而 `_run_vectorized` 不读取 `backtest_config.account`。
    #
    # 2026-11-03 实测，在通过此路径运行多空策略的 us_firm_characteristics 中，登记的 2,620 次回测里有 46 次出现单月收益低于 -100%，最差为 -168.9%。
    # `fwd_ret_1m` 面板中，收益超过 +100% 的有 1,723 条，超过 +500% 的有 20 条。
    # 只要排名前五的空头选中这类股票，就可能出现这种损失。
    # 另四个多空案例 cme_futures、crypto_perps_funding、nasdaq100_microstructure 和 us_equities_panel 均采用 `mode: engine`。
    # 引擎会平仓，因此这四个案例都没有出现单期收益低于 -100% 的情况。
    #
    # 遇到这种结果时中止运行。
    # 直接把亏损封顶在 -100% 就等于引入强平模型，而该路径没有用以确定强平成交价的期内持仓状态。
    # 照录这一结果则会承认无法由这些持仓产生的收益。
    # 全额投资的纯多头组合以其持仓中最差的收益为下界。
    broke_the_account = port_ret.filter(pl.col("gross_ret") < -1.0)
    if not broke_the_account.is_empty():
        worst = (
            bt.join(broke_the_account.select("timestamp"), on="timestamp", how="semi")
            .with_columns(contribution=pl.col("weight") * pl.col("y_true"))
            .sort("contribution")
            .head(3)
        )
        named = ", ".join(
            f"{row['symbol']}@{row['timestamp']} weight={row['weight']:+.4f} "
            f"y_true={row['y_true']:+.4f} -> {row['contribution']:+.4f}"
            for row in worst.iter_rows(named=True)
        )
        worst_period = float(broke_the_account["gross_ret"].min())
        raise ValueError(
            f"{case_study}/{label}: {broke_the_account.height} of {port_ret.height} periods "
            f"lose more than the whole account, worst {worst_period:.4f}. The largest "
            f"contributions are {named}. This path computes sum(weight * y_true) with no "
            "broker between rebalance dates, so a short position's loss is unbounded, while "
            "the account spec forbids leverage and sets a short maintenance margin the "
            "position would have been closed against. Bound the short leg, or run this "
            "configuration on the engine path, which holds the positions it prices."
        )

    # 在已计算的收益序列上应用组合层面的风险控制。
    trigger_log = RiskTriggerLog()
    if risk_spec:
        port_ret = _apply_vectorized_risk(port_ret, risk_spec, trigger_log)

    # 日收益 DataFrame
    daily_returns = port_ret.select(
        pl.col("timestamp"),
        pl.col("net_ret").alias("daily_return"),
    )

    # 持久化收益路径在账户停止处终止，因此 parquet、整体指标和逐折指标描述的都是同一序列。
    daily_returns, _ = stop_returns_at_ruin(daily_returns)

    # 通过 ml4t-diagnostic 计算投资组合指标
    returns_arr = daily_returns["daily_return"].to_numpy()
    n = len(returns_arr)

    # 按本函数写出的网格频率年化；它既不等同于再平衡频率，也不总是声明值。此路径会先将预测抽稀到再平衡日期，因此网格可能
    # 比登记口径更粗。`resolve_periods_per_year` 会处理这一差异；`run_backtest` 也会在同一数据帧上调用它计算逐折指标，
    # 所以整体与逐折年化不会不一致。
    periods_per_year = resolve_periods_per_year(case_study, daily_returns)

    metrics = compute_portfolio_metrics(returns_arr, periods_per_year=periods_per_year or 252)

    # 向量化路径专属指标（无法仅从收益推导）
    avg_turnover = cast(float, port_ret["turnover"].mean()) if n > 0 else 0.0
    metrics["avg_turnover"] = avg_turnover
    metrics["n_periods"] = n
    metrics.update(trigger_log.as_metrics())

    return {
        "daily_returns": daily_returns,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 向量化风险覆盖层（Ch19）——仅支持组合级限额
# ---------------------------------------------------------------------------


def _apply_vectorized_risk(
    port_ret: pl.DataFrame, risk_spec: dict, log: RiskTriggerLog | None = None
) -> pl.DataFrame:
    """对 close-to-close 收益序列应用组合级风险限额。

    用于向量化和 HTM 分派路径（us_firm_characteristics、sp500_options/ret_to_expiry）。引擎路径的案例研究通过
    ``_build_risk_manager`` 使用 ``ml4t.backtest.risk.RiskManager``，不会进入此函数。

    支持的限额：
        ``max_drawdown``：模拟回撤达到阈值时进行日内退出。找到累计回撤首次越过 ``-threshold`` 的收盘点；
        将该 bar 的收益替换为从前一收盘点跌至 ``peak * (1 - threshold) * (1 - breach_slippage)`` 的权益变动；
        此后每个 bar 均设为零。``breach_slippage`` 默认值为 50 bps；可通过 ``risk_spec['breach_slippage']`` 配置。

    拒绝支持并抛出 ``ValueError`` 的限额：
        ``daily_loss``：向量化的 close-to-close 序列若不使用前视信息，就无法实现逐 bar 的日损失停机；若将触发 bar 的
        亏损清零，同时保留所有盈利 bar，Sharpe 会趋于无穷大。应使用 ``max_drawdown``，或将案例研究移至引擎路径
        （该路径通过 ``ml4t.backtest.risk`` 提供正确的 ``DailyLossLimit`` 逐次更新停机语义）。
    """
    # 在此声明的仓位规则不会在该路径安装——close-to-close 序列无法表达 bar 内止损——因此运行会以一个实际上未执行的止损
    # 身份登记。这属于 `rules/notebook-standards.md` C17 所述问题；此处不会让它静默登记，而是直接停止。
    position_rules = risk_spec.get("position_rules", [])
    if position_rules:
        declared = ", ".join(str(rc.get("name", rc.get("type"))) for rc in position_rules)
        raise ValueError(
            f"position rules ({declared}) cannot be applied on the vectorized path: an "
            "intrabar stop needs position tracking that a close-to-close return series "
            "does not carry. Registering the run anyway would name a result for a control "
            "that never ran. Move the case study to the engine path, or sweep "
            "portfolio-level limits here instead."
        )

    limits = risk_spec.get("portfolio_limits", [])
    if not limits:
        return port_ret

    dd_threshold = None
    for lc in limits:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            dd_threshold = lc["threshold"]
            if log is not None:
                log.declare("max_drawdown")
        elif ltype == "daily_loss":
            raise ValueError(
                "daily_loss portfolio limit is not supported on the "
                "vectorized/HTM path: the only honest implementation needs "
                "intraday position tracking (engine path's "
                "ml4t.backtest.risk.DailyLossLimit). Drop it from the sweep "
                "config or move the case study to the engine path."
            )

    returns = port_ret["net_ret"].to_numpy().copy()

    if dd_threshold is not None:
        breach_slippage = float(risk_spec.get("breach_slippage", 0.005))
        cum = np.cumprod(1 + returns)
        peak = np.maximum.accumulate(cum)
        drawdowns = cum / peak - 1.0
        breach_idx = np.where(drawdowns < -abs(dd_threshold))[0]
        if len(breach_idx) > 0:
            i = int(breach_idx[0])
            prior_eq = float(cum[i - 1]) if i > 0 else 1.0
            # 按 peak * (1 - threshold) 退出，并在退出时计入 breach_slippage。
            # 退出时权益 = peak[i] * (1 - threshold) * (1 - slip)。
            exit_eq = float(peak[i]) * (1.0 - abs(dd_threshold)) * (1.0 - breach_slippage)
            returns[i] = exit_eq / prior_eq - 1.0
            returns[i + 1 :] = 0.0
            # 至多触发一次：风控断路器将组合平仓，并将之后每根 bar 的值设为零。
            if log is not None:
                log.record("max_drawdown")

    return port_ret.with_columns(pl.Series("net_ret", returns))


# ---------------------------------------------------------------------------
# 资产配置分派（Ch17）
# ---------------------------------------------------------------------------


def _apply_allocation(
    weights: pl.DataFrame,
    predictions: pl.DataFrame,
    prices: pl.DataFrame,
    alloc_spec: dict,
    *,
    cadence: str = "",
    label: str = "",
    case_study: str = "",
    prediction_hash: str | None = None,
    conformal_widths: pl.DataFrame | None = None,
    rebalance_step: int | None = None,
) -> pl.DataFrame:
    """使用资产配置方法对信号权重进行后处理。

    根据 alloc_spec["method"] 分派到 utils.allocation 中的相应函数。
    信号权重决定资产**选取**（哪些资产进入组合）；资产配置方法决定**仓位规模**（每项资产获得多少权重）。
    """
    method = alloc_spec.get("method", "equal_weight")
    top_k = int(alloc_spec.get("top_k", weights["symbol"].n_unique()))
    long_short = bool(alloc_spec.get("long_short", False))

    if method == "equal_weight":
        return weights

    from case_studies.utils.allocation import (
        _cap_weights,
        compute_conformal_weights,
        compute_hrp_weights,
        compute_inverse_vol_weights,
        compute_mvo_weights,
        compute_risk_parity_weights,
    )

    # 连接前统一 timestamp 和 symbol 的 dtype。us_firm 预测中的 symbol 是 UInt32（stock_id），而价格使用 String；若不转换，
    # 下游对 symbol 执行 is_in/join 会静默返回空结果。symbol 转换经由 ``_align_symbol_dtype`` 处理，因此真实的 ticker 与 ID
    # 不匹配会附带案例研究上下文报错，而不是只抛出含义不清的 Polars ``InvalidOperationError``。
    ts_dtype = weights["timestamp"].dtype
    if predictions["timestamp"].dtype != ts_dtype:
        predictions = predictions.cast({"timestamp": ts_dtype})
    predictions = _align_symbol_dtype(
        weights,
        predictions,
        case_study=case_study,
        target_side="weights",
        other_side="predictions",
    )
    if prices["timestamp"].dtype != ts_dtype:
        prices = prices.cast({"timestamp": ts_dtype})
    prices = _align_symbol_dtype(
        weights,
        prices,
        case_study=case_study,
        target_side="weights",
        other_side="prices",
    )

    # 将预测筛选为信号步骤选出的资产
    selected_keys = weights.select(["timestamp", "symbol"]).unique()
    filtered_preds = predictions.join(selected_keys, on=["timestamp", "symbol"], how="inner")

    # 资产配置只对实际再平衡日期有意义。若不按频率抽稀，即使引擎只按周频或月频再平衡，基于协方差的配置器也会在每个
    # 预测时间戳重复求解同一个优化问题。
    from case_studies.utils.backtest_loaders import get_rebalance_step, thin_to_rebalance_dates

    if not case_study or not label:
        raise ValueError(
            "_apply_allocation requires both case_study and label to look up "
            "labels.rebalance_step from setup.yaml. Pass them from the caller."
        )
    # 以 spec 记录的步长为准；仅当旧 spec 尚无此键时才读取 setup.yaml。
    step = rebalance_step if rebalance_step is not None else get_rebalance_step(case_study, label)
    rebal_preds = thin_to_rebalance_dates(filtered_preds, cadence=cadence, step=step)

    # 最大权重上限——在所有基于协方差的配置器运行后应用
    max_weight = float(alloc_spec.get("max_weight", 0.0))

    if method == "score_weighted":
        from case_studies.utils.signals import build_target_weights

        result = build_target_weights(
            rebal_preds,
            method="score_weighted_top_k",
            top_k=top_k,
            long_short=long_short,
        )
        if max_weight > 0:
            result = _cap_weights(result, max_weight)
        return result

    if method == "conformal_weighted":
        if not prediction_hash:
            raise ValueError(
                "conformal_weighted allocation requires prediction_hash; "
                "caller must pass it through _apply_allocation."
            )
        from case_studies.utils.conformal import (
            CALIBRATION_VERSION,
            DEFAULT_ALPHA,
            DEFAULT_MIN_CALIBRATION_N,
            load_conformal_widths,
        )

        alpha = float(alloc_spec.get("alpha", DEFAULT_ALPHA))
        min_calibration_n = int(alloc_spec.get("min_calibration_n", DEFAULT_MIN_CALIBRATION_N))
        # 默认值必须与常量保持一致。若在此固定字符串，升级版本后此分支仍会请求生成器已不再产出的区间宽度，
        # 并在新产物上报错 "no widths for calibration_version"。
        calibration_version = str(alloc_spec.get("calibration_version", CALIBRATION_VERSION))
        widths = conformal_widths
        if widths is None:
            widths = load_conformal_widths(
                case_study,
                prediction_hash,
                alpha=alpha,
                min_calibration_n=min_calibration_n,
                calibration_version=calibration_version,
                label=label or None,
            )
        # Conformal 区间宽度按 predictions.parquet 中保存的时间戳作为键，这些时间戳保留原时区；`normalize_prediction_columns`
        # 已将预测侧转换为无时区类型。此处需将其统一为权重侧 dtype（如上方预测与价格连接时所做），否则所有预测带时区的案例研究
        #（例如 crypto_perps_funding）都会在连接时触发 SchemaError。
        if widths["timestamp"].dtype != ts_dtype:
            widths = widths.cast({"timestamp": ts_dtype})
        supported_timestamps = widths.select("timestamp").unique()
        rebal_preds = rebal_preds.join(supported_timestamps, on="timestamp", how="inner")
        if rebal_preds.is_empty():
            raise ValueError(
                "conformal_weighted: no prediction timestamps have prior-only calibration"
            )
        floor_q = float(alloc_spec.get("floor_quantile", 0.01))
        result = compute_conformal_weights(
            rebal_preds,
            widths,
            top_k,
            long_short=long_short,
            floor_quantile=floor_q,
        )
        if max_weight > 0:
            result = _cap_weights(result, max_weight)
        return result

    vol_window = int(alloc_spec.get("vol_window", alloc_spec.get("lookback", 63)))

    if method == "inverse_vol":
        result = compute_inverse_vol_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    elif method == "risk_parity":
        result = compute_risk_parity_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    elif method in ("mvo", "mvo_ledoit_wolf"):
        lookback = int(alloc_spec.get("lookback", 126))
        mvo_max_weight = max_weight if max_weight > 0 else 1.0
        result = compute_mvo_weights(
            rebal_preds,
            prices,
            top_k,
            lookback=lookback,
            max_weight=mvo_max_weight,
            long_short=long_short,
        )
    elif method == "hrp":
        result = compute_hrp_weights(
            rebal_preds, prices, top_k, vol_window=vol_window, long_short=long_short
        )
    else:
        import logging

        logging.getLogger(__name__).warning(
            "Unknown allocation method '%s', returning signal weights", method
        )
        return weights

    if max_weight > 0:
        result = _cap_weights(result, max_weight)
    return result


# ---------------------------------------------------------------------------
# 风险规则（Ch19）——引擎层集成
# ---------------------------------------------------------------------------


def _refuse_an_allocation_that_produced_no_target(
    weights: pl.DataFrame | None,
    daily_returns: pl.DataFrame | None,
    strategy_spec: dict,
) -> None:
    """若策略在任何再平衡时点都没有生成目标权重，则拒绝登记该次运行。

     在非空评估窗口中权重帧为空，不代表策略只是少量交易；这说明引擎从未收到任何交易目标，因此整个窗口内账户始终空仓，
     所有由收益计算的指标都反映这个空仓账户：`total_return` 为 0，`sharpe` 为 0.0。写入注册表后，它看起来像一个
     已尝试但没有亏损的配置；0.0 Sharpe 会排在所有负 Sharpe 候选项之上。下游也不会将其从试验计数中剔除——
     `cohort_metrics` 直接从 `backtest_runs` 列出 cohort 成员，没有零交易筛选——因此，这种缺失会被当成一次试验，
     与旁边每个真实候选项竞争。

     实测案例是 `fx_pairs` 的 `mvo_ledoit_wolf` 在 `top_k=2` 时：`compute_mvo_weights` 因横截面仅有两个标的，
     跳过了全部 2,063 次再平衡，返回只有 schema 的空帧。

     **检查依据是权重帧，而不是交易次数。** 一次运行的 `num_trades == 0` 但权重帧非空，是另一种原因不同的情况，而且至少有一种
     情形完全合理：CI 夹具的面板若只有一根或四根 bar，就可能有目标权重，却没有后续 bar 可供 `next_bar` 执行成交。
     仅因交易次数拒绝运行，曾导致 `test_research_contract_execution` 和 `test_cme_futures_research` 中的十一个夹具回测被停止，
     这是错误判断——这些夹具并没有问题。

     空收益序列是另一种失败，应由上游使用其自身诊断处理；此处不处理。
    """
    if weights is None or weights.height > 0:
        return
    if daily_returns is None or daily_returns.height == 0:
        return
    strategy = strategy_spec.get("strategy", strategy_spec)
    raise ValueError(
        "the strategy produced no target weight at any rebalance, over "
        f"{daily_returns.height} periods, so this run is refused rather than registered as a "
        f"Sharpe of 0.0: signal={strategy.get('signal')} "
        f"allocation={strategy.get('allocation')} rebalance={strategy.get('rebalance')}. "
        "A run with no target never opened a position and measured nothing; fix the allocator "
        "or the selection that emptied the weight frame."
    )


def _build_position_rules(risk_spec: dict, log: RiskTriggerLog | None = None):
    """根据风险 spec 创建 ml4t-backtest PositionRule 对象。

    支持：stop_loss、trailing_stop、time_exit。
    返回 RuleChain（多条规则）或单条规则；也可能返回 None。

    ``type`` 未知时，过去会沿 if 链继续执行而不添加任何规则；因此 spec 虽然声明了控制项，却没有生成规则，并会产生不同的身份哈希，
    还会登记一条以从未运行的控制项命名的记录——``rules/notebook-standards.md`` 的 C17 将这类情况归纳为一类问题。现在会直接拒绝。
    """
    rules_config = risk_spec.get("position_rules", [])
    if not rules_config:
        return None

    from ml4t.backtest.risk import RuleChain, StopLoss, TimeExit, TrailingStop

    rules = []
    for rc in rules_config:
        rtype = rc["type"]
        if rtype == "stop_loss":
            rule = StopLoss(pct=rc["threshold"])
        elif rtype == "trailing_stop":
            rule = TrailingStop(pct=rc["threshold"])
        elif rtype == "time_exit":
            rule = TimeExit(max_bars=rc["bars"])
        else:
            raise ValueError(
                f"unknown position rule type {rtype!r} in strategy.risk.position_rules; "
                f"the engine builds {sorted(RISK_POSITION_RULE_TYPES)}. A type it does not "
                "recognize installs nothing, and the run would register under a distinct "
                f"identity named {rc.get('name', rtype)!r} for a control that never ran."
            )
        rules.append(_CountedPositionRule(rule, rtype, log) if log is not None else rule)

    if not rules:
        return None
    return RuleChain(rules) if len(rules) > 1 else rules[0]


def _build_risk_manager(risk_spec: dict, initial_cash: float, log: RiskTriggerLog | None = None):
    """根据风险 spec 创建包含组合级限额的 RiskManager。

    支持：max_drawdown、daily_loss。
    返回初始化后的 RiskManager，或 None。

    对未知 ``type`` 的处理与 ``_build_position_rules`` 相同：直接拒绝。
    """
    limits_config = risk_spec.get("portfolio_limits", [])
    if not limits_config:
        return None

    from ml4t.backtest.risk import DailyLossLimit, MaxDrawdownLimit, RiskManager

    limits = []
    for lc in limits_config:
        ltype = lc["type"]
        if ltype == "max_drawdown":
            limit = MaxDrawdownLimit(max_drawdown=lc["threshold"])
        elif ltype == "daily_loss":
            limit = DailyLossLimit(max_daily_loss_pct=lc["threshold"])
        else:
            raise ValueError(
                f"unknown portfolio limit type {ltype!r} in strategy.risk.portfolio_limits; "
                f"the engine builds {sorted(RISK_PORTFOLIO_LIMIT_TYPES)}. A type it does not "
                "recognize installs nothing, and the run would register under a distinct "
                f"identity named {lc.get('name', ltype)!r} for a control that never ran."
            )
        limits.append(_counted_portfolio_limit(limit, ltype, log) if log is not None else limit)

    if not limits:
        return None
    rm = RiskManager(limits=limits)
    rm.initialize(initial_cash)
    return rm


# ---------------------------------------------------------------------------
# 便捷工具：运行随机信号流水线连通性检查
# ---------------------------------------------------------------------------


def run_plumbing_test(
    case_study: str,
    prices: pl.DataFrame,
    strategy_spec: dict,
    *,
    predictions: pl.DataFrame | None = None,
    label: str | None = None,
    n_assets: int | None = None,
    top_k: int = 20,
    seed: int = 42,
    initial_cash: float = 1_000_000.0,
    calendar: str = "NYSE",
    contract_specs: dict | None = None,
) -> float:
    """使用随机信号运行回测并返回 Sharpe 比率（应接近 0）。

    用于验证回测流水线不会从随机输入中产生虚假 alpha。
    """
    backtest_config = get_backtest_config(case_study)
    strategy_spec = ensure_backtest_spec(
        case_study,
        backtest_config,
        strategy_spec,
        prices=prices,
        prediction_hash="plumbing_test",
        initial_cash=initial_cash,
    )
    strategy = strategy_view(strategy_spec)
    rebal_spec = strategy.get("rebalance", {})

    if rebal_spec["mode"] == "vectorized":
        prediction_hash = "plumbing_test"
        label = label or backtest_config.primary_label
        if predictions is None:
            from case_studies.utils.registry import load_prediction_index, read_predictions

            prediction_index = load_prediction_index(
                case_study,
                label=label,
                split="validation",
            )
            if prediction_index.is_empty():
                raise ValueError(
                    f"Vectorized plumbing test found no validation predictions for "
                    f"{case_study}/{label}"
                )
            prediction_hash = prediction_index.row(0, named=True)["prediction_hash"]
            predictions = read_predictions(case_study, prediction_hash)

        random_predictions = normalize_prediction_columns(predictions)
        rng = np.random.default_rng(seed)
        random_predictions = random_predictions.with_columns(
            pl.Series("y_score", rng.standard_normal(random_predictions.height))
        )
        result = run_backtest(
            case_study,
            prediction_hash,
            strategy_spec,
            prices=prices,
            predictions=random_predictions,
            label=label,
            register=False,
            initial_cash=initial_cash,
            calendar=calendar,
            contract_specs=contract_specs,
        )
        sharpe = result.metrics["sharpe"]
        if sharpe is None or math.isnan(sharpe):
            # 引擎会停止耗尽资本的路径，且不登记其 Sharpe，因此没有可与容差比较的数值。这里要报告的并不是随机信号本身，
            # 而是会让一个没有 alpha 的组合破产的配置；此流水线检查的目的就是暴露这种情况，并在此处明确报告，
            # 而不是隔了多个调用栈帧才抛出 TypeError。
            raise ValueError(
                f"{case_study}/{label}: the random-signal plumbing run went bankrupt "
                f"at period {result.metrics.get('ruin_period')} of "
                f"{result.metrics.get('n_periods')}, so it has no Sharpe to test. A "
                "no-edge signal that loses the whole account points at the sizing or "
                "the short leg, not at the signal."
            )
        return float(sharpe)

    # 引擎流水线连通性检查
    from ml4t.backtest import DataFeed, Engine, RebalanceConfig, Strategy, TargetWeightExecutor

    config = runtime_backtest_config(strategy_spec)
    signal_config = strategy["signal"]
    long_short = bool(signal_config.get("long_short", False))
    signal_direction = str(signal_config.get("direction", "long_only")).strip().lower()
    allow_short = long_short or signal_direction == "short_only"

    # 随机信号使用的日历感知再平衡日程
    from case_studies.utils.backtest_loaders import resolve_rebalance_timestamps

    cadence = rebal_spec.get("cadence", "monthly_month_end")
    price_ts = prices["timestamp"].unique().sort()
    plumbing_schedule = set(resolve_rebalance_timestamps(price_ts, cadence, calendar).to_list())

    asset_list = sorted(prices["symbol"].unique().to_list())
    k = min(top_k, len(asset_list))
    rng = np.random.default_rng(seed)

    class _RandomStrategy(Strategy):
        def __init__(self):
            self.executor = TargetWeightExecutor(
                config=RebalanceConfig(
                    min_trade_value=100.0,
                    min_weight_change=0.005,
                    allow_fractional=None,  # 由 broker.share_type（配置档案）决定
                    allow_short=allow_short,
                )
            )

        def on_data(self, timestamp, data, context, broker):
            if timestamp not in plumbing_schedule:
                return

            available = [a for a in asset_list if a in data]
            if not available:
                return

            if signal_direction == "short_only":
                selected = rng.choice(available, size=min(k, len(available)), replace=False)
                weight = -1.0 / len(selected)
                targets = {a: weight for a in selected}
            elif long_short:
                side_k = min(k, len(available) // 2)
                if side_k == 0:
                    return
                selected = rng.choice(available, size=side_k * 2, replace=False).tolist()
                longs = selected[:side_k]
                shorts = selected[side_k:]
                long_weight = 1.0 / len(longs)
                short_weight = -1.0 / len(shorts)
                targets = {a: long_weight for a in longs}
                targets.update({a: short_weight for a in shorts})
            else:
                selected = rng.choice(available, size=min(k, len(available)), replace=False)
                weight = 1.0 / len(selected)
                targets = {a: weight for a in selected}

            self.executor.execute(targets, data, broker)

    feed = DataFeed(prices_df=prices, feed_spec=config.feed_spec)
    strategy = _RandomStrategy()
    engine = Engine.from_config(feed, strategy, config, contract_specs=contract_specs)
    result = engine.run()

    return result.metrics.get("sharpe", 0.0)
